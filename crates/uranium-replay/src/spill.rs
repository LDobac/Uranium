use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use uranium_proto::GameInfo;

use crate::shard::{CopyFn, COPY_RETRIES, GameMeta, ShardGame, ShardHeader, Step, publish, temp_path};

const SPILL_ZSTD_LEVEL: i32 = 1;

#[derive(Debug)]
pub struct SpillFile(PathBuf);

impl SpillFile {
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for SpillFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

pub struct StepSpill {
    enc: zstd::stream::Encoder<'static, BufWriter<std::fs::File>>,
    file: SpillFile,
    steps: usize,
    bytes: u64,
}

impl StepSpill {
    pub fn create(path: PathBuf) -> Result<Self> {
        let file = std::fs::File::create(&path).with_context(|| format!("creating {} (047-R7 step spill)", path.display()))?;
        let file_guard = SpillFile(path);
        Ok(Self { enc: zstd::stream::Encoder::new(BufWriter::new(file), SPILL_ZSTD_LEVEL)?, file: file_guard, steps: 0, bytes: 0 })
    }

    pub fn push(&mut self, step: &Step) -> Result<()> {
        let b = postcard::to_stdvec(step).context("encoding a step")?;
        self.enc.write_all(&b)?;
        self.steps += 1;
        self.bytes += b.len() as u64;
        Ok(())
    }

    pub fn finish(self) -> Result<(SpillFile, usize, u64)> {
        let StepSpill { enc, file, steps, bytes } = self;
        enc.finish()?.flush()?;
        Ok((file, steps, bytes))
    }
}

#[derive(Debug)]
pub struct SpilledGame {
    pub meta: GameMeta,
    pub game_info: GameInfo,
    pub steps: usize,
    pub step_bytes: u64,
    pub file: SpillFile,
}

fn size<T: serde::Serialize>(v: &T) -> usize {
    postcard::experimental::serialized_size(v).unwrap_or(0)
}

impl SpilledGame {
    pub fn serialized_size(&self) -> usize {
        size(&self.meta) + size(&self.game_info) + size(&self.steps) + self.step_bytes as usize
    }

    pub fn read(&self) -> Result<ShardGame> {
        let mut r = zstd::stream::Decoder::new(std::fs::File::open(self.file.path())?)?;
        let mut bytes = Vec::with_capacity(self.step_bytes as usize);
        std::io::copy(&mut r, &mut bytes)?;
        let mut rest = bytes.as_slice();
        let mut steps = Vec::with_capacity(self.steps);
        for _ in 0..self.steps {
            let (s, r): (Step, &[u8]) = postcard::take_from_bytes(rest).context("decoding a spilled step")?;
            steps.push(s);
            rest = r;
        }
        anyhow::ensure!(rest.is_empty(), "{}: {} bytes after the last step", self.file.path().display(), rest.len());
        Ok(ShardGame { meta: self.meta.clone(), game_info: self.game_info.clone(), steps })
    }
}

pub fn write_spilled(path: &Path, games: &[SpilledGame]) -> Result<u64> {
    let tmp = temp_path(path);
    let file = std::fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
    let mut enc = zstd::stream::Encoder::new(BufWriter::new(file), crate::shard::ZSTD_LEVEL)?;
    enc.include_checksum(true)?;
    enc.write_all(&postcard::to_stdvec(&ShardHeader::default())?)?;
    enc.write_all(&postcard::to_stdvec(&games.len())?)?;
    for g in games {
        enc.write_all(&postcard::to_stdvec(&g.meta)?)?;
        enc.write_all(&postcard::to_stdvec(&g.game_info)?)?;
        enc.write_all(&postcard::to_stdvec(&g.steps)?)?;
        let mut r = zstd::stream::Decoder::new(BufReader::new(std::fs::File::open(g.file.path()).with_context(|| format!("opening {}", g.file.path().display()))?))?;
        let n = std::io::copy(&mut r, &mut enc)?;
        anyhow::ensure!(n == g.step_bytes, "{}: {n} step bytes, {} written (047-R7)", g.file.path().display(), g.step_bytes);
    }
    enc.finish()?.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    std::fs::rename(&tmp, path)?;
    Ok(std::fs::metadata(path)?.len())
}

pub struct SpillShardWriter {
    dir: PathBuf,
    staging: PathBuf,
    next_index: u32,
    target_bytes: usize,
    pending: Vec<SpilledGame>,
    pending_bytes: usize,
    pub written: Vec<(PathBuf, u64)>,
    pub copy: CopyFn,
    pub retries: u32,
    failed: Option<PathBuf>,
}

impl SpillShardWriter {
    pub fn new(dir: PathBuf, staging: PathBuf, first_index: u32, target_bytes: usize) -> Result<Self> {
        std::fs::create_dir_all(&dir)?;
        std::fs::create_dir_all(&staging).with_context(|| format!("creating {} (040-R17 staging)", staging.display()))?;
        Ok(Self { dir, staging, next_index: first_index, target_bytes, pending: Vec::new(), pending_bytes: 0, written: Vec::new(), copy: |from, to| std::fs::copy(from, to), retries: COPY_RETRIES, failed: None })
    }

    pub fn add(&mut self, game: SpilledGame) -> Result<()> {
        self.check()?;
        self.pending_bytes += game.serialized_size();
        self.pending.push(game);
        if self.pending_bytes >= self.target_bytes {
            self.flush()?;
        }
        Ok(())
    }

    fn check(&self) -> Result<()> {
        match &self.failed {
            Some(local) => bail!("040-R17: an earlier shard failed verification (local copy {}); no more shards are written", local.display()),
            None => Ok(()),
        }
    }

    pub fn flush(&mut self) -> Result<()> {
        self.check()?;
        if self.pending.is_empty() {
            return Ok(());
        }
        let name = format!("shard_{:05}.bin.zst", self.next_index);
        self.next_index += 1;
        self.pending_bytes = 0;
        let path = self.dir.join(&name);
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let local = self.staging.join(format!("{}-{stamp}-{name}", std::process::id()));
        let games = std::mem::take(&mut self.pending);
        let res = write_spilled(&local, &games).and_then(|n| publish(&local, &path, self.copy, self.retries).map(|_| n));
        drop(games);
        match res {
            Ok(n) => {
                self.written.push((path, n));
                Ok(())
            }
            Err(e) => {
                self.failed = Some(local);
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shard::ShardWriter;
    use crate::shard::tests::game;

    fn spill(dir: &Path, g: &ShardGame, n: usize) -> SpilledGame {
        let mut s = StepSpill::create(dir.join(format!("g{n}.steps.zst"))).unwrap();
        for st in &g.steps {
            s.push(st).unwrap();
        }
        let (file, steps, step_bytes) = s.finish().unwrap();
        SpilledGame { meta: g.meta.clone(), game_info: g.game_info.clone(), steps, step_bytes, file }
    }

    fn files(dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir).unwrap().flatten().map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap())).collect();
        v.sort();
        v
    }

    #[test]
    fn spilled_shards_equal_whole_shards_047_r7_ac5() {
        let dir = std::env::temp_dir().join(format!("uranium-spill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("spill")).unwrap();
        let mut games: Vec<ShardGame> = (1..=5).map(game).collect();
        for (k, g) in games.iter_mut().enumerate() {
            for (i, s) in g.steps.iter_mut().enumerate() {
                s.raw_frame.units = (0..(k * 40 + i) as u32).map(|id| uranium_proto::UnitState { id, unit_type: 7, ..Default::default() }).collect();
                s.raw_frame.events = vec![uranium_proto::GameEvent::UnitCreated(i as u32); i % 2];
            }
            let extra = g.steps[0].clone();
            g.steps.extend(std::iter::repeat_n(extra, 40 * k));
        }
        let one = postcard::experimental::serialized_size(&games[2]).unwrap();
        for target in [1, one, 3 * one, usize::MAX] {
            let whole_dir = dir.join(format!("whole-{target}"));
            let spill_dir = dir.join(format!("spilled-{target}"));
            let mut whole = ShardWriter::new(whole_dir.clone(), dir.join("l1"), 4, target).unwrap();
            let mut spilled = SpillShardWriter::new(spill_dir.clone(), dir.join("l2"), 4, target).unwrap();
            for (n, g) in games.iter().enumerate() {
                let s = spill(&dir.join("spill"), g, n);
                assert_eq!(s.serialized_size(), postcard::experimental::serialized_size(g).unwrap());
                assert_eq!(&s.read().unwrap(), g);
                whole.add(g.clone()).unwrap();
                spilled.add(s).unwrap();
                assert_eq!(whole.written.len(), spilled.written.len(), "same packing");
            }
            whole.flush().unwrap();
            spilled.flush().unwrap();
            assert_eq!(files(&whole_dir), files(&spill_dir), "same shard bytes (target {target})");
            assert_eq!(whole.written.iter().map(|w| w.1).collect::<Vec<_>>(), spilled.written.iter().map(|w| w.1).collect::<Vec<_>>());
            for (name, _) in files(&spill_dir) {
                assert_eq!(crate::shard::read(&spill_dir.join(&name)).unwrap(), crate::shard::read(&whole_dir.join(&name)).unwrap());
            }
        }
        assert!(std::fs::read_dir(dir.join("spill")).unwrap().next().is_none(), "spill files removed after the flush");
        let s = spill(&dir.join("spill"), &games[0], 9);
        let path = s.file.path().to_path_buf();
        drop(SpillShardWriter::new(dir.join("x"), dir.join("l3"), 0, usize::MAX).map(|mut w| w.add(s)).unwrap());
        assert!(!path.exists(), "an unflushed spill is removed with its writer");
        let mut s = StepSpill::create(dir.join("spill").join("x.steps.zst")).unwrap();
        s.push(&games[0].steps[0]).unwrap();
        let path = dir.join("spill").join("x.steps.zst");
        assert!(path.exists());
        drop(s);
        assert!(!path.exists(), "a spill dropped on a failure path is removed");
        let (file, _, _) = { let mut s = StepSpill::create(path.clone()).unwrap(); s.push(&games[0].steps[0]).unwrap(); s.finish().unwrap() };
        assert!(path.exists());
        drop(file);
        assert!(!path.exists());
        std::fs::remove_dir_all(&dir).ok();
    }
}
