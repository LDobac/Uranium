use std::collections::HashSet;
use anyhow::Result;
use uranium_env::features::augment::{Sym, transform_target_loc, transform_with_starts};
use uranium_env::features::extract::{action_table, dims};
use uranium_env::features::*;
use uranium_env::features::label::{LabelWalker, UNKNOWN_REASON};
use uranium_data::shard::ShardGame;
use uranium_env::maps::family_index;
use uranium_data::data::{TrainStep, GameSeq, MapStore, value_weight, enemy_race_masked, chained_step};

pub struct GameStream {
    game: ShardGame,
    walker: LabelWalker,
    z: Option<Strategy>,
    sym: Sym,
    pos: usize,
    zero_priv: PrivilegedTensors,
    pub result: f32,
    pub value_weight: f32,
    chain_start: bool,
    chain_from: usize,
    pending_events: Vec<uranium_proto::GameEvent>,
}

impl GameStream {
    pub fn new(game: ShardGame, z_present: bool, sym: Sym, maps: &MapStore) -> Result<Self> {
        let walker = LabelWalker::new(&game.game_info, family_index(&game.meta.map_family), maps.get(&game.meta.map_hash)?.as_deref(), game.meta.enemy_random)?;
        let z = z_present.then(|| replay_z(&game));
        let zero_priv = PrivilegedTensors { summary: vec![0.0; dims().privileged()] };
        let result = game.meta.result as f32;
        let value_weight = value_weight(&game.meta);
        Ok(Self { game, walker, z, sym, pos: 0, zero_priv, result, value_weight, chain_start: false, chain_from: 0, pending_events: Vec::new() })
    }

    pub fn with_chain_start(mut self, sources: &[String]) -> Self {
        debug_assert_eq!(self.pos, 0, "chain-start rule after the first step");
        self.chain_start = sources.contains(&self.game.meta.src);
        self
    }

    pub fn with_race_mask(mut self, ratio: f64, seed: u64) -> Self {
        debug_assert_eq!(self.pos, 0, "race mask after the first step");
        if enemy_race_masked(&self.game.meta.replay_sha256, seed, ratio) {
            self.walker.mem.enemy_race = uranium_proto::Race::Unknown;
        }
        self
    }

    pub fn enemy_race(&self) -> &'static str {
        use uranium_proto::Race;
        match self.game.game_info.players.iter().find(|p| p.is_enemy).map(|p| p.race) {
            Some(Race::Terran) => "terran",
            Some(Race::Protoss) => "protoss",
            Some(Race::Zerg) => "zerg",
            Some(Race::Random) => "random",
            _ => "unknown",
        }
    }

    pub fn replay_sha256(&self) -> &str {
        &self.game.meta.replay_sha256
    }

    pub fn perspective_slot(&self) -> u8 {
        self.game.meta.perspective_slot
    }

    pub fn remaining(&self) -> usize {
        self.game.steps.len() - self.pos
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn sym(&self) -> Sym {
        self.sym
    }

    pub fn z_present(&self) -> bool {
        self.z.is_some()
    }

    pub fn advance_to(&mut self, pos: usize) {
        while self.pos < pos.min(self.game.steps.len()) {
            let n = (pos - self.pos).min(64);
            self.next_chunk(n);
        }
    }

    pub fn next_chunk(&mut self, n: usize) -> (Vec<TrainStep>, usize) {
        let end = self.pos.saturating_add(n).min(self.game.steps.len());
        let mut steps = Vec::with_capacity(end - self.pos);
        let mut invalid = 0;
        for i in self.pos..end {
            let s = &self.game.steps[i];
            let chained = self.chain_start && chained_step(&self.game.steps, i);
            let owned: Option<uranium_proto::RawFrame>;
            let obs_step = if chained {
                self.pending_events.extend(s.raw_frame.events.iter().cloned());
                let c = &self.game.steps[self.chain_from];
                owned = Some(uranium_proto::RawFrame { events: Vec::new(), ..c.raw_frame.clone() });
                c
            } else {
                self.chain_from = i;
                owned = (!self.pending_events.is_empty()).then(|| {
                    let mut events = std::mem::take(&mut self.pending_events);
                    events.extend(s.raw_frame.events.iter().cloned());
                    uranium_proto::RawFrame { events, ..s.raw_frame.clone() }
                });
                s
            };
            let frame = owned.as_ref().unwrap_or(&s.raw_frame);
            let (o, mut label, why) = self.walker.step_with_memory(frame, &s.action_label, self.z.as_ref(), s.memory_action.as_deref());
            let surrender_rule = uranium_match::surrender::rule_holds(frame, &self.walker.mem);
            let ok = why.is_none();
            invalid += (!ok && why != Some(UNKNOWN_REASON)) as usize;
            let o = if self.sym == Sym::IDENTITY {
                o
            } else {
                if let Some(t) = label.target_loc {
                    label.target_loc = Some(transform_target_loc(label.action, t, o.map_size, o.transposed, self.sym));
                }
                transform_with_starts(&o, self.sym, &self.walker.map.start_locations)
            };
            let privileged = obs_step.privileged.as_ref().map_or_else(|| self.zero_priv.clone(), privileged);
            let has_privileged = obs_step.privileged.is_some();
            steps.push(TrainStep { obs: o, label, privileged, has_privileged, weight: if ok { 1.0 } else { 0.0 }, frame: frame.frame, surrender_rule });
        }
        self.pos = end;
        (steps, invalid)
    }
}

pub fn prepare(game: &ShardGame, z_present: bool, sym: Sym, maps: &MapStore) -> Result<GameSeq> {
    let mut stream = GameStream::new(game.clone(), z_present, sym, maps)?;
    let (steps, invalid_labels) = stream.next_chunk(usize::MAX);
    Ok(GameSeq { steps, result: stream.result, invalid_labels })
}

pub fn replay_z(game: &ShardGame) -> Strategy {
    let table = action_table();
    let build: Vec<u16> = game
        .steps
        .iter()
        .map(|s| s.action_label.action)
        .filter(|&a| table.actions.get(a as usize).is_some_and(|x| matches!(x.command.as_str(), "Build" | "BuildAddon" | "Train" | "Research" | "Upgrade")))
        .take(20)
        .collect();
    let d = dims();
    let me = game.game_info.self_player;
    let mut seen: HashSet<u32> = HashSet::new();
    let mut counts = vec![0f32; d.z_units()];
    for s in &game.steps {
        for u in s.raw_frame.units.iter().filter(|u| u.owner == me) {
            if let Some(i) = d.terran_types.iter().position(|&t| t == u.unit_type) {
                if seen.insert(u.id) {
                    counts[i] += 1.0;
                }
            }
        }
    }
    let total: f32 = counts.iter().sum();
    if total > 0.0 {
        counts.iter_mut().for_each(|c| *c /= total);
    }
    Strategy { build, units: counts }
}
