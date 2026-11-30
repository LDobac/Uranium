use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;
use sha2::{Digest, Sha256};
use uranium_data::bc::{Batch, BcConfig, DataConfig, FeedState, Feeder, HeadWeights, Prefetch, ValueWeights, epoch_table};
use uranium_data::data::{TrainStep, GameStream, MapStore, ShardSource, StepSource, VecSource, scan_files};
use uranium_data::eval::{EvalSelection, EvalStream};
mod reference;
use uranium_data::shard::{self, GameMeta, Shard, ShardGame, ShardHeader};
use uranium_data::split::{Selection, Split, Subsample, split_of};
use uranium_data::testkit;
use uranium_env::features::augment::Sym;
use uranium_env::features::{Masks, ObsTensors, Observation};
use uranium_env::features::label::Label;
use uranium_proto::{GameInfo, PrivilegedSummary, RawFrame};

fn maps() -> Arc<MapStore> {
    Arc::new(MapStore::synthetic())
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("uranium-window-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn retag(mut g: ShardGame, tag: u32) -> ShardGame {
    g.meta.replay_sha256 = format!("{tag:064x}");
    g
}

fn long(len: usize, tag: u32, src: &str) -> ShardGame {
    let mut g = testkit::game();
    let base = g.steps.clone();
    g.steps = (0..len)
        .map(|k| {
            let mut s = base[k % base.len()].clone();
            let f = if k % 4 == 2 { (k as u32 - 1) * 8 + 1 } else { k as u32 * 8 };
            s.raw_frame.frame = f;
            s.action_label.frame = f;
            s.raw_frame.self_state.minerals = 400 + (k % 97) as i32;
            if k % 5 == 3 {
                s.privileged = None;
            }
            s
        })
        .collect();
    g.meta.src = src.into();
    retag(g, tag)
}

fn mixed_games() -> Vec<ShardGame> {
    let mut v: Vec<ShardGame> = testkit::varied_games();
    v.extend(testkit::race_games().into_iter().take(6).enumerate().map(|(i, g)| retag(g, 100 + i as u32)));
    v.extend(testkit::chain_games().into_iter().take(8).enumerate().map(|(i, g)| retag(g, 200 + i as u32)));
    v.push(long(120, 300, "botgen"));
    v.push(retag(testkit::game_len(0, 0), 301));
    v.push(long(60, 302, "personal"));
    v.push(retag(testkit::game_with_invalid(40, 9), 303));
    v.push(long(1, 304, "botgen"));
    v.push(retag(testkit::game_len(0, 0), 305));
    v
}

fn memory_games() -> Vec<ShardGame> {
    testkit::distill_games()
        .into_iter()
        .enumerate()
        .map(|(i, mut g)| {
            g.meta.src = "dagger".into();
            g.meta.stage = "S1".into();
            retag(g, 400 + i as u32)
        })
        .collect()
}

#[derive(Serialize)]
struct StepV6 {
    raw_frame: RawFrame,
    privileged: Option<PrivilegedSummary>,
    action_label: Label,
}

#[derive(Serialize)]
struct GameV6 {
    meta: GameMeta,
    game_info: GameInfo,
    steps: Vec<StepV6>,
}

fn v6(g: &ShardGame) -> GameV6 {
    GameV6 { meta: g.meta.clone(), game_info: g.game_info.clone(), steps: g.steps.iter().map(|s| StepV6 { raw_frame: s.raw_frame.clone(), privileged: s.privileged.clone(), action_label: s.action_label.clone() }).collect() }
}

fn write_old(path: &Path, schema: u32, games: &[ShardGame]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let games: Vec<GameV6> = games.iter().map(v6).collect();
    let bytes = if schema == 5 { postcard::to_stdvec(&((5u32, 0u32, 1u32), games)) } else { postcard::to_stdvec(&((6u32, 0u32, 1u32, 1u32), games)) }.unwrap();
    std::fs::write(path, zstd::encode_all(bytes.as_slice(), 3).unwrap()).unwrap();
}

fn dataset(tag: &str) -> PathBuf {
    let root = tmp(tag);
    let games = mixed_games();
    let (a, b) = games.split_at(games.len() / 2);
    testkit::write_shards(&root.join("human"), a, 5).unwrap();
    testkit::write_shards(&root.join("botgen"), b, 7).unwrap();
    testkit::write_shards(&root.join("dagger"), &memory_games(), 6).unwrap();
    let old: Vec<ShardGame> = mixed_games().into_iter().enumerate().map(|(i, g)| retag(g, 500 + i as u32)).collect();
    write_old(&root.join("old").join("p0").join("shard_00000.bin.zst"), 5, &old[..6]);
    write_old(&root.join("old").join("p1").join("shard_00000.bin.zst"), 6, &old[old.len() - 8..]);
    std::fs::create_dir_all(root.join("old").join("p2")).unwrap();
    shard::write(&root.join("old").join("p2").join("shard_00000.bin.zst"), &Shard { header: ShardHeader::default(), games: vec![] }).unwrap();
    root
}

fn dirs(root: &Path) -> Vec<PathBuf> {
    ["human", "botgen", "dagger", "old"].iter().map(|d| root.join(d)).collect()
}

fn cfg(lanes: usize, seq_len: usize) -> BcConfig {
    BcConfig {
        lanes,
        seq_len,
        micro_lanes: 0,
        grad_checkpointing: false,
        pad_entities: 0,
        lr: 3e-3,
        min_lr: 3e-3,
        warmup_steps: 1,
        total_steps: 100,
        steps: Default::default(),
        weight_decay: 0.0,
        grad_clip: 1.0,
        s2_lr_scale: 0.1,
        heads: HeadWeights { action: 1.0, delay: 0.5, queued: 0.2, selected: 1.0, target_unit: 1.0, target_loc: 1.0 },
        value: ValueWeights { win: 0.5, win_open: None },
        data: DataConfig { z_drop: 0.3, augment: true, seed: 7, checkpoint_every: 1000, checkpoint_minutes: 0, enemy_race_mask: 0.4, subsample: None, chain_start_sources: Some(vec!["botgen".into(), "dagger".into()]) },
        keep_checkpoints: None,
        aux: None,
        monitor: None,
        train: None,
    }
}

struct Hash(Sha256);

impl std::fmt::Write for Hash {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.update(s.as_bytes());
        Ok(())
    }
}

fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    const { assert!(cfg!(target_endian = "little")) };
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn full() -> bool {
    !cfg!(debug_assertions)
}

fn step_bits(h: &mut Hash, s: &TrainStep) {
    use std::fmt::Write;
    let TrainStep { obs, label, privileged, has_privileged, weight, frame, surrender_rule } = s;
    let Observation { obs: t, masks, entity_ids, map_size, transposed } = obs;
    let ObsTensors { n, entity_cat, entity_cont, entity_cell, entity_pos, spatial, scalar, scalar_cat, z_build, z_units, z_present } = t;
    let Masks { type_mask, unit_cap, loc_class_mask, is_building } = masks;
    let f = |h: &mut Hash, v: &[f32]| {
        h.0.update((v.len() as u64).to_le_bytes());
        h.0.update(as_bytes(v));
    };
    let i = |h: &mut Hash, v: &[i32]| {
        h.0.update((v.len() as u64).to_le_bytes());
        h.0.update(as_bytes(v));
    };
    let b = |h: &mut Hash, v: &[bool]| {
        h.0.update((v.len() as u64).to_le_bytes());
        h.0.update(as_bytes(v));
    };
    i(h, entity_cat);
    f(h, entity_cont);
    i(h, entity_cell);
    f(h, entity_pos);
    f(h, spatial);
    f(h, scalar);
    i(h, scalar_cat);
    i(h, z_build);
    f(h, z_units);
    b(h, type_mask);
    b(h, unit_cap);
    b(h, loc_class_mask);
    b(h, is_building);
    f(h, &privileged.summary);
    f(h, &[*weight]);
    write!(h, "{n}{z_present}{entity_ids:?}{map_size:?}{transposed}{label:?}{has_privileged}{frame}{surrender_rule};").unwrap();
}

fn key(b: &Batch, c: &BcConfig) -> String {
    use std::fmt::Write;
    let mut h = Hash(Sha256::new());
    for chunk in &b.chunks {
        write!(h, "lane{};", chunk.len()).unwrap();
        chunk.iter().for_each(|s| step_bits(&mut h, s));
    }
    write!(h, "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{}", b.fresh, b.results, b.value_weights, b.enemy_races, b.game_ids, b.game_keys, b.perspective_slots, serde_json::to_string(&b.state).unwrap()).unwrap();
    if b.chunks.iter().any(|x| !x.is_empty()) {
        let lanes = b.lanes();
        write!(h, "{:?}{:?}", b.label_extras(0..lanes, c.seq_len), b.lane_steps()).unwrap();
        if !b.planes.is_empty() {
            write!(h, "{}", b.group(0..lanes, c.seq_len, c.pad_entities, 8).digest()).unwrap();
        }
    }
    h.0.finalize().iter().map(|x| format!("{x:02x}")).collect()
}

#[derive(Clone)]
struct Run {
    cfg: BcConfig,
    dirs: Vec<PathBuf>,
    sel: Selection,
    ahead: usize,
    prefetch: usize,
    pack: bool,
    skip_empty: bool,
    threads: usize,
}

impl Run {
    fn new(root: &Path, cfg: BcConfig) -> Self {
        Self { cfg, dirs: dirs(root), sel: Selection::S1, ahead: 0, prefetch: 0, pack: false, skip_empty: false, threads: 1 }
    }

    fn source(&self) -> ShardSource {
        let src = ShardSource::from_dirs(&self.dirs).unwrap().select(self.sel).subsample(self.cfg.data.subsample.clone(), self.cfg.data.seed).shuffled(self.cfg.data.seed);
        let src = if self.skip_empty {
            let scan = uranium_data::data::check_maps(&src, Some(self.sel), &MapStore::synthetic()).unwrap();
            src.skip_empty(&scan)
        } else {
            src
        };
        src.read_ahead(self.ahead)
    }

    fn feeder(&self) -> Feeder {
        let mut f = Feeder::new(&self.cfg).with_maps(maps());
        f.set_pack(self.pack);
        f.set_threads(self.threads);
        f
    }

    fn new_loader(&self, n: usize, from: Option<&FeedState>) -> Vec<(String, FeedState)> {
        let mut f = self.feeder();
        let mut src = self.source();
        if let Some(st) = from {
            f.restore(st, &mut src).unwrap();
        }
        let mut p = Prefetch::start(f, src, self.prefetch);
        let mut out = Vec::new();
        while out.len() < n {
            let Some(b) = p.next().unwrap() else { break };
            out.push((key(&b, &self.cfg), b.state.clone()));
        }
        out
    }

    fn ref_source(&self) -> reference::ShardSource {
        let src = reference::ShardSource::from_dirs(&self.dirs).unwrap().select(self.sel).subsample(self.cfg.data.subsample.clone(), self.cfg.data.seed).shuffled(self.cfg.data.seed);
        if self.skip_empty {
            let scan = reference::scan_files(src.files()).unwrap();
            src.skip_empty(&scan)
        } else {
            src
        }
    }

    fn reference(&self, n: usize) -> Vec<(String, FeedState)> {
        self.reference_from(n, None)
    }

    fn reference_from(&self, n: usize, from: Option<&FeedState>) -> Vec<(String, FeedState)> {
        let mut f = reference::Feeder::new(&self.cfg).with_maps(maps());
        f.set_pack(self.pack);
        f.set_threads(self.threads);
        let mut src = self.ref_source();
        if let Some(st) = from {
            f.restore(st, &mut src).unwrap();
        }
        let mut out = Vec::new();
        while out.len() < n {
            let Some(b) = f.next_batch_from(&mut src).unwrap() else { break };
            out.push((key(&b, &self.cfg), b.state.clone()));
        }
        out
    }
}

fn same(a: &[(String, FeedState)], b: &[(String, FeedState)], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: batch count");
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(x.0 == y.0, "{what}: batch {k} differs");
        assert_eq!(x.1, y.1, "{what}: FeedState {k}");
    }
}

#[test]
fn window_loader_batches_match_the_reference_041_ac9() {
    let root = dataset("batches");
    let sub = Subsample { fraction: 0.6, keep_sources: vec!["dagger".into()], fraction_by_race: None, fraction_by_source: None };
    let mut cases: Vec<(String, Run)> = Vec::new();
    for (lanes, seq) in [(1, 3), (3, 4), (2, 128), (6, 5)] {
        cases.push((format!("lanes {lanes} seq {seq}"), Run::new(&root, cfg(lanes, seq))));
    }
    let base = Run::new(&root, cfg(3, 4));
    let with = |what: &str, f: &dyn Fn(&mut Run)| {
        let mut r = base.clone();
        f(&mut r);
        (what.to_string(), r)
    };
    cases.push(with("z on, no augment, no mask, no chain", &|r| {
        r.cfg.data.z_drop = 0.0;
        r.cfg.data.augment = false;
        r.cfg.data.enemy_race_mask = 0.0;
        r.cfg.data.chain_start_sources = None;
    }));
    cases.push(with("z off, chain start botgen only", &|r| {
        r.cfg.data.z_drop = 1.0;
        r.cfg.data.chain_start_sources = Some(vec!["botgen".into()]);
    }));
    cases.push(with("subsample, seed 11", &|r| {
        r.cfg.data.subsample = Some(sub.clone());
        r.cfg.data.seed = 11;
    }));
    cases.push(with("select S2", &|r| r.sel = Selection::S2));
    cases.push(with("select val", &|r| r.sel = Selection::Only(Split::Val)));
    cases.push(with("file ahead 1, skip_empty", &|r| {
        r.ahead = 1;
        r.skip_empty = true;
    }));
    cases.push(with("file ahead 2, prefetch 2", &|r| {
        r.ahead = 2;
        r.prefetch = 2;
    }));
    cases.push(with("pack, prefetch, ahead, threads 3", &|r| {
        r.pack = true;
        r.prefetch = 2;
        r.ahead = 3;
        r.threads = 3;
    }));
    if !full() {
        cases.retain(|(what, _)| what == "pack, prefetch, ahead, threads 3");
    }
    let n = if full() { 10_000 } else { 6 };
    for (what, r) in &cases {
        let want = r.reference(n);
        assert!(!want.is_empty() || matches!(r.sel, Selection::S2 | Selection::Only(_)), "{what}: no batches");
        same(&r.new_loader(n, None), &want, what);
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn window_loader_resume_matches_the_reference_041_ac9() {
    let root = dataset("resume");
    let configs: &[(usize, usize, usize)] = if full() { &[(3, 4, 0), (2, 16, 2)] } else { &[(2, 16, 1)] };
    let n = if full() { 10_000 } else { 5 };
    for &(lanes, seq, ahead) in configs {
        let mut r = Run::new(&root, cfg(lanes, seq));
        r.ahead = ahead;
        let want = r.reference(n);
        let got = r.new_loader(n, None);
        same(&got, &want, &format!("lanes {lanes} seq {seq}"));
        assert!(want.len() >= 5, "lanes {lanes} seq {seq}: {} batches", want.len());
        let points = if full() { vec![0, want.len() / 3, want.len() - 2] } else { vec![1] };
        for at in points {
            let what = format!("lanes {lanes} seq {seq} ahead {ahead} resume after {at}");
            let st = &want[at].1;
            let resumed = r.reference_from(n, Some(st));
            if full() {
                assert_eq!(resumed.len(), want.len() - at - 1, "{what}: the reference resumes to the same end");
            }
            same(&r.new_loader(n, Some(&got[at].1)), &resumed, &what);
            same(&r.new_loader(n, Some(st)), &resumed, &format!("{what}, state saved by the reference"));
        }
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn window_loader_epoch_and_scan_match_the_reference_041_ac9() {
    let root = dataset("epoch");
    let r = Run::new(&root, cfg(3, 4));
    let src = r.source();
    assert_eq!(scan_files(src.files()).unwrap(), reference::scan_files(src.files()).unwrap());
    let configs: &[(usize, usize)] = if full() { &[(3, 4), (2, 16)] } else { &[] };
    for &(lanes, seq) in configs {
        let r = Run::new(&root, cfg(lanes, seq));
        let t = epoch_table(&r.dirs, &r.cfg).unwrap();
        assert_eq!(t.s1.updates as usize, r.reference(10_000).len(), "lanes {lanes} seq {seq}");
    }
    std::fs::remove_dir_all(&root).ok();
}

fn eval_run(root: &Path, c: &BcConfig, sel: EvalSelection, chain: bool, new: bool) -> (Vec<String>, String) {
    let t = c.seq_len;
    let open = |b: &Batch| -> Vec<f32> { (0..b.lanes() * t).map(|i| ((b.chunks[i / t].get(i % t).map_or(0, |s| s.frame) + i as u32) % 7) as f32 / 3.0 - 1.0).collect() };
    let mut out = Vec::new();
    if new {
        let mut s = EvalStream::new(&dirs(root), c, sel, Some(maps()), true).unwrap();
        if chain {
            s = s.with_chain_start(vec!["botgen".into()]).unwrap();
        }
        while let Some(b) = s.next().unwrap() {
            s.decide(&b, 0..b.lanes(), t, &open(&b));
            out.push(key(&b, c));
        }
        let fin = s.finish();
        (out, format!("{fin:?} {}", s.games()))
    } else {
        let mut s = reference::EvalStream::new(&dirs(root), c, sel, Some(maps()), true).unwrap();
        if chain {
            s = s.with_chain_start(vec!["botgen".into()]).unwrap();
        }
        while let Some(b) = s.next().unwrap() {
            s.decide(&b, 0..b.lanes(), t, &open(&b));
            out.push(key(&b, c));
        }
        let fin = s.finish();
        (out, format!("{fin:?} {}", s.games()))
    }
}

#[test]
fn window_loader_eval_stream_matches_the_reference_041_ac9() {
    let root = dataset("eval");
    let cases = [
        (Split::Train, None, None, 3, 4, false),
        (Split::Train, None, Some(60), 2, 16, true),
        (Split::Train, Some(5), Some(60), 3, 4, false),
        (Split::Train, Some(1000), Some(60), 2, 16, true),
        (Split::Train, Some(1000), Some(1), 3, 4, false),
        (Split::Train, Some(1000), Some(900), 2, 16, false),
        (Split::Val, Some(1000), None, 2, 16, false),
        (Split::Val, None, Some(900), 3, 4, true),
    ];
    for (split, games, until, lanes, seq, chain) in cases.into_iter().filter(|c| full() || (c.1 == Some(5) && c.2 == Some(60))) {
        let c = cfg(lanes, seq);
        let sel = EvalSelection { split, games, seed: 3, until_frame: until };
        let what = format!("{split:?} games {games:?} until {until:?} lanes {lanes} seq {seq} chain {chain}");
        let want = eval_run(&root, &c, sel, chain, false);
        assert!(!want.0.is_empty() || split != Split::Train, "{what}: no batches");
        assert_eq!(eval_run(&root, &c, sel, chain, true), want, "{what}");
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn window_loader_in_memory_sources_match_the_reference_041_ac9() {
    let games: Vec<ShardGame> = mixed_games().into_iter().chain(memory_games()).chain(testkit::distill_games()).collect();
    let configs: &[(usize, usize, bool)] = if full() { &[(2, 4, true), (3, 7, false), (1, 64, true)] } else { &[(3, 7, false)] };
    let games: Vec<ShardGame> = if full() { games } else { games.into_iter().rev().take(10).collect() };
    for &(lanes, seq, drain) in configs {
        let c = cfg(lanes, seq);
        let mut a = Feeder::new(&c).with_maps(maps());
        a.drain = drain;
        let mut b = reference::Feeder::new(&c).with_maps(maps());
        b.drain = drain;
        let mut sa = VecSource(games.clone().into());
        let mut sb = reference::VecSource(games.clone().into());
        let mut n = 0;
        loop {
            let x = a.next_batch(&mut sa, None).unwrap();
            let y = b.next_batch(&mut sb, None).unwrap();
            assert_eq!(x.is_some(), y.is_some(), "lanes {lanes} seq {seq} batch {n}");
            let (Some(x), Some(y)) = (x, y) else { break };
            assert!(key(&x, &c) == key(&y, &c), "lanes {lanes} seq {seq} batch {n}");
            n += 1;
            if !full() && n == 6 {
                break;
            }
        }
        assert!(n > 3);
    }
}

#[test]
fn game_stream_window_does_not_grow_with_the_game_041_r32() {
    let root = tmp("window");
    let mut peak = Vec::new();
    for len in [40usize, 1200] {
        let dir = root.join(format!("len{len}")).join("p0");
        std::fs::create_dir_all(&dir).unwrap();
        shard::write(&dir.join("shard_00000.bin.zst"), &Shard { header: ShardHeader::default(), games: vec![long(len, 7, "botgen"), long(len / 2, 8, "botgen")] }).unwrap();
        let mut src = ShardSource::new(&root.join(format!("len{len}"))).unwrap();
        let mut most = (0usize, 0usize);
        while let Some(h) = src.next_game().unwrap() {
            let n = h.len();
            let mut s = GameStream::open(h, true, Sym::IDENTITY, &MapStore::synthetic()).unwrap().with_chain_start(&["botgen".to_string()]);
            let mut seen = 0;
            while s.remaining() > 0 {
                let (chunk, _) = s.next_chunk(16).unwrap();
                seen += chunk.len();
                assert!(chunk.len() <= 16);
                assert!(s.remaining() == 0 || s.buffered_bytes() > 0, "a streamed game in progress holds a decoder");
                most = (most.0.max(s.held_steps()), most.1.max(s.buffered_bytes()));
            }
            assert_eq!(seen, n);
            assert_eq!(s.buffered_bytes(), 0, "a finished game drops its stream");
        }
        peak.push(most);
    }
    assert!(peak.iter().all(|&(steps, bytes)| steps <= 1 && bytes > 0), "{peak:?}");
    assert_eq!(peak[0], peak[1], "the same window for a 40-step and a 1200-step game");
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn streamed_games_keep_split_order_and_z_041_r32() {
    let root = dataset("z");
    let src = ShardSource::from_dirs(&dirs(&root)).unwrap().shuffled(5);
    let old = reference::ShardSource::from_dirs(&dirs(&root)).unwrap().shuffled(5);
    let mut new = src;
    let mut old = old;
    let mut n = 0;
    loop {
        let a = new.next_game().unwrap();
        let b = reference::StepSource::next_game(&mut old).unwrap();
        let (Some(mut a), Some(b)) = (a, b) else {
            assert!(new.next_game().unwrap().is_none() && reference::StepSource::next_game(&mut old).unwrap().is_none());
            break;
        };
        assert_eq!(new.last_id(), reference::StepSource::last_id(&old));
        assert_eq!(split_of(&a.meta), split_of(&b.meta));
        assert_eq!(a.strategy().unwrap(), reference::replay_z(&b));
        assert_eq!(a.into_game().unwrap(), b);
        n += 1;
    }
    assert!(n > 30);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
#[ignore]
fn real_shards_match_the_reference_041_ac9() {
    let Some(d) = std::env::var_os("URANIUM_AC9_SHARDS") else {
        eprintln!("041-AC9 real shards: URANIUM_AC9_SHARDS is not set, so nothing was compared (skipped)");
        return;
    };
    let dirs: Vec<PathBuf> = std::env::split_paths(&d).collect();
    let batches: usize = std::env::var("URANIUM_AC9_BATCHES").ok().and_then(|v| v.parse().ok()).unwrap_or(50);
    for (lanes, seq) in [(4, 64), (2, 128)] {
        let mut r = Run { dirs: dirs.clone(), ..Run::new(Path::new("."), cfg(lanes, seq)) };
        r.ahead = 1;
        let want = r.reference(batches);
        same(&r.new_loader(batches, None), &want, &format!("lanes {lanes} seq {seq}"));
        let at = want.len() / 2;
        same(&r.new_loader(batches, Some(&want[at].1)), &r.reference_from(batches, Some(&want[at].1)), "resume");
    }
}
