#![allow(dead_code)]

use std::collections::VecDeque;
use anyhow::Result;
use uranium_data::data::GameId;
use uranium_data::shard::ShardGame;

mod chosen;
mod eval;
mod feeder;
mod scan;
mod source;
mod stream;

pub use chosen::{ChosenGames, cut_game};
pub use eval::EvalStream;
pub use feeder::Feeder;
pub use scan::scan_files;
pub use source::ShardSource;
pub use stream::{GameStream, replay_z};

pub trait StepSource {
    fn next_game(&mut self) -> Result<Option<ShardGame>>;

    fn last_id(&self) -> Option<GameId> {
        None
    }
}

pub struct VecSource(pub VecDeque<ShardGame>);

impl StepSource for VecSource {
    fn next_game(&mut self) -> Result<Option<ShardGame>> {
        Ok(self.0.pop_front())
    }
}
