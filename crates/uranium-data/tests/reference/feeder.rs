use std::sync::Arc;
use anyhow::Result;
use uranium_env::features::augment::Sym;
use uranium_data::bc::{Batch, BcConfig, FeedState, LaneState, feed_threads};
use uranium_data::data::{GameId, MapStore, Rng, SourcePos};
use uranium_data::pack::Planes;
use super::{GameStream, ShardSource, StepSource};

struct Lane {
    game: Option<GameStream>,
    id: Option<GameId>,
    fresh: bool,
}

impl Lane {
    fn empty() -> Self {
        Self { game: None, id: None, fresh: true }
    }
}

pub struct Feeder {
    lanes: Vec<Lane>,
    rng: Rng,
    seq_len: usize,
    z_drop: f64,
    augment: bool,
    race_mask: f64,
    seed: u64,
    games: usize,
    invalid_labels: usize,
    no_result_games: usize,
    files: String,
    pub drain: bool,
    maps: Arc<MapStore>,
    pack: bool,
    threads: usize,
    chain_start: Vec<String>,
}

impl Feeder {
    pub fn new(cfg: &BcConfig) -> Self {
        Self {
            lanes: (0..cfg.lanes).map(|_| Lane::empty()).collect(),
            rng: Rng::new(cfg.data.seed),
            seq_len: cfg.seq_len,
            z_drop: cfg.data.z_drop,
            augment: cfg.data.augment,
            race_mask: cfg.data.enemy_race_mask,
            seed: cfg.data.seed,
            games: 0,
            invalid_labels: 0,
            no_result_games: 0,
            files: String::new(),
            drain: false,
            maps: Arc::new(MapStore::from_env()),
            pack: false,
            threads: feed_threads(),
            chain_start: cfg.data.chain_start_sources.clone().unwrap_or_default(),
        }
    }

    pub fn set_chain_start(&mut self, sources: Vec<String>) {
        self.chain_start = sources;
    }

    pub fn set_pack(&mut self, pack: bool) {
        self.pack = pack;
    }

    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    pub fn with_maps(mut self, maps: Arc<MapStore>) -> Self {
        self.maps = maps;
        self
    }

    pub fn set_maps(&mut self, maps: Arc<MapStore>) {
        self.maps = maps;
    }

    fn refill(&mut self, src: &mut dyn StepSource) -> Result<bool> {
        for i in 0..self.lanes.len() {
            if self.lanes[i].game.as_ref().is_some_and(|g| g.remaining() > 0) {
                continue;
            }
            let game = loop {
                let Some(game) = src.next_game()? else {
                    if self.drain {
                        return Ok(self.lanes.iter().any(|l| l.game.is_some()));
                    }
                    return Ok(false);
                };
                if !game.steps.is_empty() {
                    break game;
                }
            };
            let z_present = self.rng.unit() >= self.z_drop;
            let sym = if self.augment { Sym::augment()[(self.rng.next() % 4) as usize] } else { Sym::IDENTITY };
            self.games += 1;
            let g = GameStream::new(game, z_present, sym, &self.maps)?.with_race_mask(self.race_mask, self.seed).with_chain_start(&self.chain_start);
            self.no_result_games += (g.value_weight == 0.0) as usize;
            self.lanes[i] = Lane { game: Some(g), id: src.last_id(), fresh: true };
        }
        Ok(true)
    }

    pub fn next_batch(&mut self, src: &mut dyn StepSource, pos: Option<SourcePos>) -> Result<Option<Batch>> {
        if !self.refill(src)? {
            return Ok(None);
        }
        let mut chunks = Vec::with_capacity(self.lanes.len());
        let mut fresh = Vec::with_capacity(self.lanes.len());
        let mut results = Vec::with_capacity(self.lanes.len());
        let mut value_weights = Vec::with_capacity(self.lanes.len());
        let mut enemy_races = Vec::with_capacity(self.lanes.len());
        let mut game_ids = Vec::with_capacity(self.lanes.len());
        let mut game_keys = Vec::with_capacity(self.lanes.len());
        let mut perspective_slots = Vec::with_capacity(self.lanes.len());
        let mut planes = Vec::new();
        let (seq_len, pack) = (self.seq_len, self.pack);
        let made = par_lanes(&mut self.lanes, self.threads, |lane| {
            lane.game.as_mut().map(|g| {
                let (mut chunk, invalid) = g.next_chunk(seq_len);
                let p: Vec<Planes> = if pack { chunk.iter_mut().map(|s| Planes::take(&mut s.obs)).collect() } else { Vec::new() };
                (chunk, invalid, p)
            })
        });
        for (lane, made) in self.lanes.iter_mut().zip(made) {
            let (Some(g), Some((chunk, invalid, p))) = (lane.game.as_mut(), made) else {
                if self.pack {
                    planes.push(Vec::new());
                }
                chunks.push(Vec::new());
                fresh.push(true);
                results.push(0.0);
                value_weights.push(0.0);
                enemy_races.push(String::new());
                game_ids.push(String::new());
                game_keys.push(None);
                perspective_slots.push(0);
                continue;
            };
            self.invalid_labels += invalid;
            if self.pack {
                planes.push(p);
            }
            chunks.push(chunk);
            fresh.push(lane.fresh);
            results.push(g.result);
            value_weights.push(g.value_weight);
            enemy_races.push(g.enemy_race().to_string());
            game_ids.push(g.replay_sha256().to_string());
            game_keys.push(lane.id);
            perspective_slots.push(g.perspective_slot());
            lane.fresh = false;
            if g.remaining() == 0 {
                lane.game = None;
                lane.id = None;
            }
        }
        Ok(Some(Batch { chunks, planes, fresh, results, value_weights, enemy_races, game_ids, game_keys, perspective_slots, state: self.state(pos) }))
    }

    pub fn next_batch_from(&mut self, src: &mut ShardSource) -> Result<Option<Batch>> {
        if self.files.is_empty() {
            self.files = src.fingerprint();
        }
        let b = self.next_batch(src, None)?;
        Ok(b.map(|mut b| {
            b.state.source = Some(src.position());
            b.state.files = self.files.clone();
            b
        }))
    }

    pub fn state(&self, pos: Option<SourcePos>) -> FeedState {
        let lanes = self
            .lanes
            .iter()
            .map(|l| {
                let (g, id) = (l.game.as_ref()?, l.id?);
                Some(LaneState { id, pos: g.pos(), z_present: g.z_present(), sym: Sym::augment().iter().position(|s| *s == g.sym()).unwrap_or(0) as u8 })
            })
            .collect();
        FeedState {
            lanes,
            source: pos,
            rng: self.rng.state(),
            games: self.games,
            invalid_labels: self.invalid_labels,
            files: self.files.clone(),
            no_result_games: self.no_result_games,
        }
    }

    pub fn restore(&mut self, st: &FeedState, src: &mut ShardSource) -> Result<()> {
        if !st.files.is_empty() {
            let here = src.fingerprint();
            anyhow::ensure!(
                st.files == here,
                "the checkpoint's data position is for another shard list ({} here {}): pass the same datasets, selection and seed (061-R10)",
                st.files,
                here
            );
            self.files = here;
        }
        self.rng = Rng::from_state(st.rng);
        self.games = st.games;
        self.invalid_labels = st.invalid_labels;
        self.no_result_games = st.no_result_games;
        let saved: Vec<&LaneState> = st.lanes.iter().flatten().collect();
        let ids: Vec<GameId> = saved.iter().map(|s| s.id).collect();
        let mut games = src.games(&ids)?.into_iter();
        for (lane, saved) in self.lanes.iter_mut().zip(st.lanes.iter().chain(std::iter::repeat(&None))) {
            *lane = Lane::empty();
            let Some(s) = saved else { continue };
            let game = games.next().expect("one game per saved lane");
            let mut g = GameStream::new(game, s.z_present, Sym::augment()[s.sym as usize % 4], &self.maps)?.with_race_mask(self.race_mask, self.seed).with_chain_start(&self.chain_start);
            g.advance_to(s.pos);
            if g.remaining() > 0 {
                *lane = Lane { game: Some(g), id: Some(s.id), fresh: true };
            }
        }
        if let Some(p) = st.source {
            src.seek(p)?;
        }
        Ok(())
    }
}

fn par_lanes<T: Send>(lanes: &mut [Lane], threads: usize, f: impl Fn(&mut Lane) -> T + Sync) -> Vec<T> {
    let threads = threads.clamp(1, lanes.len().max(1));
    if threads == 1 {
        return lanes.iter_mut().map(&f).collect();
    }
    let per = lanes.len().div_ceil(threads);
    std::thread::scope(|s| {
        let hs: Vec<_> = lanes.chunks_mut(per).map(|run| s.spawn(|| run.iter_mut().map(&f).collect::<Vec<T>>())).collect();
        hs.into_iter().flat_map(|h| h.join().expect("feeder lane thread panicked")).collect()
    })
}

