use std::io::{Cursor, Read};
use std::sync::{Arc, Mutex};
use anyhow::{Context, Result, bail, ensure};
use serde::de::DeserializeOwned;
use uranium_env::features::Strategy;
use uranium_proto::GameInfo;
use crate::shard::{GameMeta, MIN_SCHEMA_VERSION, SCHEMA_VERSION, ShardGame, Step, StepV6};
use super::{HasMeta, ZAcc};

const INFLATE_CHUNK: usize = 1 << 18;

pub(crate) struct Inflate {
    dec: zstd::stream::read::Decoder<'static, Cursor<Arc<[u8]>>>,
    buf: Vec<u8>,
    start: usize,
    end: usize,
    base: u64,
    eof: bool,
}

impl Inflate {
    pub(crate) fn new(bytes: Arc<[u8]>) -> Result<Self> {
        let dec = zstd::stream::read::Decoder::with_buffer(Cursor::new(bytes)).context("opening the shard zstd stream")?;
        Ok(Self { dec, buf: vec![0; INFLATE_CHUNK], start: 0, end: 0, base: 0, eof: false })
    }

    pub(crate) fn offset(&self) -> u64 {
        self.base + self.start as u64
    }

    #[cfg(feature = "testkit")]
    fn capacity(&self) -> usize {
        self.buf.len()
    }

    fn fill(&mut self) -> Result<bool> {
        if self.eof {
            return Ok(false);
        }
        if self.start > 0 {
            self.buf.copy_within(self.start..self.end, 0);
            self.base += self.start as u64;
            self.end -= self.start;
            self.start = 0;
        }
        if self.end == self.buf.len() {
            self.buf.resize(self.buf.len() * 2, 0);
        }
        let n = self.dec.read(&mut self.buf[self.end..]).context("decompressing shard")?;
        if n == 0 {
            self.eof = true;
            return Ok(false);
        }
        self.end += n;
        Ok(true)
    }

    pub(crate) fn take<T: DeserializeOwned>(&mut self) -> Result<T> {
        loop {
            let r = postcard::take_from_bytes::<T>(&self.buf[self.start..self.end]).map(|(v, rest)| (v, rest.len()));
            match r {
                Ok((v, left)) => {
                    self.start = self.end - left;
                    return Ok(v);
                }
                Err(postcard::Error::DeserializeUnexpectedEnd) if !self.eof => {
                    self.fill()?;
                }
                Err(e) => return Err(anyhow::Error::new(e).context("decoding shard")),
            }
        }
    }

    pub(crate) fn skip_to(&mut self, offset: u64) -> Result<()> {
        ensure!(offset >= self.offset(), "shard stream at byte {} cannot go back to {offset}", self.offset());
        loop {
            let need = offset - self.offset();
            let have = (self.end - self.start) as u64;
            if need <= have {
                self.start += need as usize;
                return Ok(());
            }
            self.start = self.end;
            ensure!(self.fill()?, "the shard ends before byte {offset}");
        }
    }

    pub(crate) fn step(&mut self, schema: u32) -> Result<Step> {
        if schema >= 7 { self.take::<Step>() } else { Ok(self.take::<StepV6>()?.into()) }
    }

    fn drain(&mut self) -> Result<()> {
        self.start = self.end;
        while self.fill()? {
            self.start = self.end;
        }
        Ok(())
    }
}

pub(crate) struct IndexedGame {
    pub meta: GameMeta,
    pub game_info: GameInfo,
    pub steps: usize,
    pub privileged_none: usize,
    offset: u64,
    len: usize,
    z: Option<Strategy>,
    frames: Option<Vec<u32>>,
}

impl HasMeta for IndexedGame {
    fn meta(&self) -> &GameMeta {
        &self.meta
    }
}

pub(crate) struct FileIndex {
    pub bytes: Arc<[u8]>,
    pub schema: u32,
    pub games: Vec<IndexedGame>,
    pub pool: Pool,
}

pub(crate) fn index_file(bytes: Arc<[u8]>, keep_frames: bool, z: bool) -> Result<FileIndex> {
    let mut inf = Inflate::new(bytes.clone())?;
    let schema: u32 = inf.take().context("decoding shard header")?;
    ensure!((MIN_SCHEMA_VERSION..=SCHEMA_VERSION).contains(&schema), "shard schema {schema} != {SCHEMA_VERSION} (schemas {MIN_SCHEMA_VERSION}..{SCHEMA_VERSION} are read)");
    for _ in 0..if schema == 5 { 2 } else { 3 } {
        inf.take::<u32>().context("decoding shard header")?;
    }
    let n: usize = inf.take()?;
    let mut games = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        let meta: GameMeta = inf.take()?;
        let game_info: GameInfo = inf.take()?;
        let steps: usize = inf.take()?;
        let offset = inf.offset();
        let mut z = z.then(|| ZAcc::new(game_info.self_player));
        let mut frames = Vec::new();
        let mut privileged_none = 0;
        for _ in 0..steps {
            let s = inf.step(schema)?;
            privileged_none += s.privileged.is_none() as usize;
            if let Some(z) = z.as_mut() {
                z.push(&s);
            }
            if keep_frames {
                frames.push(s.raw_frame.frame);
            }
        }
        let frames = keep_frames.then_some(frames);
        games.push(IndexedGame { meta, game_info, steps, privileged_none, offset, len: steps, z: z.map(ZAcc::finish), frames });
    }
    inf.drain()?;
    Ok(FileIndex { bytes, schema, games, pool: Pool::default() })
}

const POOL_DECODERS: usize = 8;

#[derive(Default)]
pub(crate) struct Parked {
    closed: bool,
    decoders: Vec<Inflate>,
}

pub(crate) type Pool = Arc<Mutex<Parked>>;

pub(crate) fn close_pool(pool: &Pool) {
    let mut p = pool.lock().expect("decoder pool");
    p.closed = true;
    p.decoders.clear();
}

fn open_at(bytes: &Arc<[u8]>, pool: &Pool, offset: u64) -> Result<Inflate> {
    let parked = {
        let mut p = pool.lock().expect("decoder pool");
        let best = p.decoders.iter().enumerate().filter(|(_, i)| i.offset() <= offset).max_by_key(|(_, i)| i.offset()).map(|(k, _)| k);
        best.map(|k| p.decoders.swap_remove(k))
    };
    let mut inf = match parked {
        Some(i) => i,
        None => Inflate::new(bytes.clone())?,
    };
    inf.skip_to(offset)?;
    Ok(inf)
}

fn park(pool: &Pool, inf: Inflate) {
    let mut p = pool.lock().expect("decoder pool");
    if p.closed {
        return;
    }
    p.decoders.push(inf);
    if p.decoders.len() > POOL_DECODERS {
        let low = p.decoders.iter().enumerate().min_by_key(|(_, i)| i.offset()).map(|(k, _)| k).expect("a parked decoder");
        p.decoders.swap_remove(low);
    }
}

impl FileIndex {
    pub(crate) fn handle(&self, g: IndexedGame) -> GameHandle {
        let feed = Feed::Stream { bytes: self.bytes.clone(), schema: self.schema, offset: g.offset, inf: None, pool: self.pool.clone() };
        GameHandle { meta: g.meta, game_info: g.game_info, len: g.len, given: 0, z: g.z, frames: g.frames, feed }
    }
}

enum Feed {
    Memory(std::vec::IntoIter<Step>),
    Stream { bytes: Arc<[u8]>, schema: u32, offset: u64, inf: Option<Inflate>, pool: Pool },
}

pub struct GameHandle {
    pub meta: GameMeta,
    pub game_info: GameInfo,
    len: usize,
    given: usize,
    z: Option<Strategy>,
    frames: Option<Vec<u32>>,
    feed: Feed,
}

impl From<ShardGame> for GameHandle {
    fn from(g: ShardGame) -> Self {
        Self { meta: g.meta, game_info: g.game_info, len: g.steps.len(), given: 0, z: None, frames: None, feed: Feed::Memory(g.steps.into_iter()) }
    }
}

impl std::fmt::Debug for GameHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GameHandle").field("replay_sha256", &self.meta.replay_sha256).field("len", &self.len).field("given", &self.given).finish()
    }
}

impl HasMeta for GameHandle {
    fn meta(&self) -> &GameMeta {
        &self.meta
    }
}

impl GameHandle {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn cut(&mut self, until: u32) -> Result<()> {
        ensure!(self.given == 0, "{}: cut after the first step", self.meta.replay_sha256);
        if let Some(frames) = &mut self.frames {
            let keep = frames.partition_point(|&x| x < until).max(1).min(self.len);
            frames.truncate(keep);
            self.len = keep;
            self.z = None;
            return Ok(());
        }
        let Feed::Memory(steps) = &mut self.feed else { bail!("{}: a streamed game is cut only when its source keeps frames", self.meta.replay_sha256) };
        let mut v: Vec<Step> = std::mem::take(steps).collect();
        let keep = v.partition_point(|s| s.raw_frame.frame < until).max(1);
        v.truncate(keep);
        v.shrink_to_fit();
        self.len = v.len();
        self.z = None;
        self.feed = Feed::Memory(v.into_iter());
        Ok(())
    }

    pub fn strategy(&mut self) -> Result<Strategy> {
        if let Some(z) = &self.z {
            return Ok(z.clone());
        }
        ensure!(self.given == 0, "{}: the strategy of a game is read before its first step", self.meta.replay_sha256);
        let mut acc = ZAcc::new(self.game_info.self_player);
        match &self.feed {
            Feed::Memory(steps) => steps.as_slice().iter().take(self.len).for_each(|s| acc.push(s)),
            Feed::Stream { bytes, schema, offset, pool, .. } => {
                let mut inf = open_at(bytes, pool, *offset)?;
                for _ in 0..self.len {
                    acc.push(&inf.step(*schema)?);
                }
                park(pool, inf);
            }
        }
        let z = acc.finish();
        self.z = Some(z.clone());
        Ok(z)
    }

    pub fn next_step(&mut self) -> Result<Option<Step>> {
        if self.given >= self.len {
            return Ok(None);
        }
        let s = match &mut self.feed {
            Feed::Memory(steps) => match steps.next() {
                Some(s) => s,
                None => bail!("the game ended after {} of {} steps", self.given, self.len),
            },
            Feed::Stream { bytes, schema, offset, inf, pool } => {
                if inf.is_none() {
                    *inf = Some(open_at(bytes, pool, *offset)?);
                }
                inf.as_mut().expect("an open stream").step(*schema)?
            }
        };
        self.given += 1;
        if self.given == self.len
            && let Feed::Stream { inf: Some(inf), pool, .. } = std::mem::replace(&mut self.feed, Feed::Memory(Vec::new().into_iter()))
        {
            park(&pool, inf);
        }
        Ok(Some(s))
    }

    #[cfg(feature = "testkit")]
    pub fn buffered_bytes(&self) -> usize {
        match &self.feed {
            Feed::Memory(_) => 0,
            Feed::Stream { inf, .. } => inf.as_ref().map_or(0, Inflate::capacity),
        }
    }

    pub fn into_game(mut self) -> Result<ShardGame> {
        let mut steps = Vec::with_capacity(self.len - self.given);
        while let Some(s) = self.next_step()? {
            steps.push(s);
        }
        Ok(ShardGame { meta: self.meta, game_info: self.game_info, steps })
    }
}
