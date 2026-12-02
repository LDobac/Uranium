use std::collections::{BTreeMap, HashMap};

use anyhow::Result;
use serde::Serialize;
use uranium_env::actions::Action;
use uranium_proto::UnitState;

use crate::label::{Own, Units};

pub const IRON_DEDUPE_D1: &str = "d1";
pub const POS_TOLERANCE: f64 = 32.0;
pub const SCV_MOVE_FRAMES: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IronDedupe {
    #[default]
    Off,
    D1,
}

impl IronDedupe {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "off" => Ok(Self::Off),
            IRON_DEDUPE_D1 => Ok(Self::D1),
            _ => anyhow::bail!("--iron-dedupe {s}: one of off, {IRON_DEDUPE_D1} (040-R26 6)"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::D1 => IRON_DEDUPE_D1,
        }
    }

    pub fn record_tag(self) -> Option<&'static str> {
        (self != Self::Off).then(|| self.name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitOrder {
    pub order: u16,
    pub target: Option<u32>,
    pub pos: Option<(u16, u16)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    Own,
    Enemy,
    Neutral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seen {
    pub unit_type: u16,
    pub owner: Owner,
}

#[derive(Debug, Clone, Default)]
pub struct FrameUnits {
    pub own: HashMap<u32, Own>,
    pub orders: HashMap<u32, UnitOrder>,
    pub seen: HashMap<u32, Seen>,
}

impl FrameUnits {
    pub fn new(units: &[UnitState], me: u8, with_state: bool) -> Self {
        let own = units.iter().filter(|u| u.owner == me).map(|u| (u.id, Own::from_state(u))).collect();
        if !with_state {
            return Self { own, ..Default::default() };
        }
        let orders = units.iter().filter(|u| u.owner == me).map(|u| (u.id, UnitOrder { order: u.order, target: u.order_target, pos: u.order_pos })).collect();
        let owner = |o: u8| if o == me { Owner::Own } else if o < 8 { Owner::Enemy } else { Owner::Neutral };
        let seen = units.iter().map(|u| (u.id, Seen { unit_type: u.unit_type, owner: owner(u.owner) })).collect();
        Self { own, orders, seen }
    }
}

impl Units for FrameUnits {
    fn own(&self, tag: u32) -> Option<Own> {
        self.own.get(&tag).copied()
    }

    fn order(&self, tag: u32) -> Option<UnitOrder> {
        self.orders.get(&tag).copied()
    }

    fn seen(&self, tag: u32) -> Option<Seen> {
        self.seen.get(&tag).copied()
    }
}

#[derive(Serialize, Debug, Clone, Default, PartialEq, Eq)]
pub struct DedupeStats {
    pub rule: String,
    pub commands: u32,
    pub kept: u32,
    pub dropped: u32,
    pub by_reason: BTreeMap<String, u32>,
    pub by_action: BTreeMap<String, u32>,
}

struct Ids {
    scv: u16,
    refinery: u16,
    command_center: u16,
    minerals: [u16; 3],
    harvest_minerals: Vec<u16>,
    harvest_gas: Vec<u16>,
    harvesting: Vec<u16>,
    returning: Vec<u16>,
    idle: Vec<u16>,
    hold: u16,
    move_: u16,
    follow: u16,
    repair: Vec<u16>,
}

fn ids() -> &'static Ids {
    static I: std::sync::OnceLock<Ids> = std::sync::OnceLock::new();
    I.get_or_init(|| {
        let t = uranium_env::types::TypeTables::get();
        let unit = |n: &str| t.unit_by_name(n).unwrap_or_else(|| panic!("unit type {n}")).id as u16;
        let order = |n: &str| uranium_env::types::order_id(n).unwrap_or_else(|| panic!("order {n}"));
        let orders = |ns: &[&str]| ns.iter().map(|n| order(n)).collect::<Vec<_>>();
        Ids {
            scv: unit("Terran_SCV"),
            refinery: unit("Terran_Refinery"),
            command_center: unit("Terran_Command_Center"),
            minerals: [unit("Resource_Mineral_Field"), unit("Resource_Mineral_Field_Type_2"), unit("Resource_Mineral_Field_Type_3")],
            harvest_minerals: orders(&["Harvest1", "MoveToMinerals", "WaitForMinerals", "MiningMinerals"]),
            harvest_gas: orders(&["Harvest1", "MoveToGas", "WaitForGas", "HarvestGas"]),
            harvesting: orders(&["Harvest1", "Harvest2", "MoveToGas", "WaitForGas", "HarvestGas", "ReturnGas", "MoveToMinerals", "WaitForMinerals", "MiningMinerals", "Harvest3", "Harvest4", "ReturnMinerals"]),
            returning: orders(&["ReturnGas", "ReturnMinerals"]),
            idle: orders(&["Stop", "Guard", "PlayerGuard", "Nothing"]),
            hold: order("HoldPosition"),
            move_: order("Move"),
            follow: order("Follow"),
            repair: orders(&["Repair", "MoveToRepair"]),
        }
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    Pos,
    None,
    Mineral,
    Refinery,
    OwnCc,
    Own,
    Neutral,
    Enemy,
}

fn target_class<U: Units>(tag: Option<u32>, pos: Option<(u16, u16)>, u: &U) -> Target {
    let Some(tag) = tag else { return if pos.is_some() { Target::Pos } else { Target::None } };
    let i = ids();
    let Some(s) = u.seen(tag) else { return Target::Neutral };
    if i.minerals.contains(&s.unit_type) {
        return Target::Mineral;
    }
    match s.owner {
        Owner::Own if s.unit_type == i.refinery => Target::Refinery,
        Owner::Own if s.unit_type == i.command_center => Target::OwnCc,
        Owner::Own => Target::Own,
        Owner::Enemy => Target::Enemy,
        Owner::Neutral => Target::Neutral,
    }
}

fn near(a: Option<(u16, u16)>, b: Option<(u16, u16)>, tol: f64) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => (a.0 as f64 - b.0 as f64).hypot(a.1 as f64 - b.1 as f64) <= tol,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy)]
struct Last {
    action: u16,
    tag: Option<u32>,
    pos: Option<(u16, u16)>,
    frame: u32,
}

pub(crate) struct Command<'a> {
    pub frame: u32,
    pub action: Option<u16>,
    pub spec: Option<&'a Action>,
    pub queued: bool,
    pub tag: Option<u32>,
    pub pos: Option<(u16, u16)>,
}

pub(crate) struct Dedupe {
    last: HashMap<u32, Last>,
    stats: DedupeStats,
}

impl Dedupe {
    pub(crate) fn new(rule: IronDedupe) -> Option<Self> {
        (rule != IronDedupe::Off).then(|| Self { last: HashMap::new(), stats: DedupeStats { rule: rule.name().to_string(), ..Default::default() } })
    }

    pub(crate) fn stats(self) -> DedupeStats {
        self.stats
    }

    pub(crate) fn decide<U: Units>(&mut self, c: &Command, selection: &[u32], selected: bool, u: &U) -> bool {
        let reason = self.reason(c, selection, selected, u);
        let action = c.action.unwrap_or(crate::label::UNKNOWN_ACTION);
        for &t in selection {
            self.last.insert(t, Last { action, tag: c.tag, pos: c.pos, frame: c.frame });
        }
        self.stats.commands += 1;
        match reason {
            Some(r) => {
                self.stats.dropped += 1;
                *self.stats.by_reason.entry(r.to_string()).or_default() += 1;
                *self.stats.by_action.entry(c.spec.map_or_else(String::new, |a| a.name.clone())).or_default() += 1;
                true
            }
            None => {
                self.stats.kept += 1;
                false
            }
        }
    }

    fn reason<U: Units>(&self, c: &Command, selection: &[u32], selected: bool, u: &U) -> Option<&'static str> {
        let (Some(action), Some(a)) = (c.action, c.spec) else { return None };
        if c.queued || !selected || selection.is_empty() || !(a.group == "move" || a.group == "worker") {
            return None;
        }
        let tc = target_class(c.tag, c.pos, u);
        let name = a.name.as_str();
        if name == "Attack_Unit" || name == "Attack_Pos" || (name == "Smart_Unit" && tc == Target::Enemy) {
            return None;
        }
        if self.repeat(action, c, selection) {
            return Some("repeat");
        }
        if selection.iter().all(|&t| state_same(name, c, tc, u.order(t), u.own(t).map(|o| o.unit_type))) {
            return Some("state");
        }
        let i = ids();
        let all_scv = selection.iter().all(|&t| u.own(t).is_some_and(|o| o.unit_type == i.scv));
        if !all_scv {
            return None;
        }
        let harvest_cmd = (matches!(name, "Smart_Unit" | "Gather_Unit") && matches!(tc, Target::Mineral | Target::Refinery)) || name == "ReturnCargo";
        if harvest_cmd && selection.iter().all(|&t| u.order(t).is_some_and(|o| i.harvesting.contains(&o.order))) {
            return Some("harvest");
        }
        if name == "Move_Pos" && selection.iter().all(|t| self.last.get(t).is_some_and(|l| l.action == action && c.frame.saturating_sub(l.frame) <= SCV_MOVE_FRAMES)) {
            return Some("scv_move8");
        }
        None
    }

    fn repeat(&self, action: u16, c: &Command, selection: &[u32]) -> bool {
        if c.tag.is_none() && c.pos.is_none() {
            return false;
        }
        selection.iter().all(|t| {
            self.last.get(t).is_some_and(|l| l.action == action && l.tag == c.tag && (c.tag.is_some() || (l.pos.is_some() && near(l.pos, c.pos, 0.0))))
        })
    }
}

fn state_same(name: &str, c: &Command, tc: Target, o: Option<UnitOrder>, unit_type: Option<u16>) -> bool {
    let Some(o) = o else { return false };
    let i = ids();
    let scv = unit_type == Some(i.scv);
    match (name, tc) {
        ("Smart_Unit" | "Gather_Unit", Target::Mineral) => scv && i.harvest_minerals.contains(&o.order) && o.target == c.tag,
        ("Smart_Unit" | "Gather_Unit", Target::Refinery) => scv && i.harvest_gas.contains(&o.order) && o.target == c.tag,
        ("ReturnCargo", _) => i.returning.contains(&o.order),
        ("Move_Pos" | "Smart_Pos", _) => o.order == i.move_ && near(o.pos, c.pos, POS_TOLERANCE),
        ("Stop", _) => i.idle.contains(&o.order),
        ("Hold", _) => o.order == i.hold,
        ("Repair_Unit", _) | ("Smart_Unit", Target::Own | Target::OwnCc) => i.repair.contains(&o.order) && o.target == c.tag,
        ("Move_Unit", _) => (o.order == i.move_ || o.order == i.follow) && o.target == c.tag,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::{Cmd, op};
    use crate::label::{Label, Labeler, Steps};

    const SCV_A: u32 = 10;
    const SCV_B: u32 = 11;
    const MARINE: u32 = 20;
    const CC: u32 = 30;
    const MINERAL: u32 = 100;
    const MINERAL_2: u32 = 101;
    const LING: u32 = 200;

    fn unit(n: &str) -> u16 {
        uranium_env::types::TypeTables::get().unit_by_name(n).unwrap().id as u16
    }

    fn order(n: &str) -> u16 {
        uranium_env::types::order_id(n).unwrap()
    }

    type OrderAt<'a> = (u32, &'a str, Option<u32>, Option<(u16, u16)>);

    fn frame(orders: &[OrderAt]) -> FrameUnits {
        let mut f = FrameUnits::default();
        let units = [
            (SCV_A, "Terran_SCV", Owner::Own),
            (SCV_B, "Terran_SCV", Owner::Own),
            (MARINE, "Terran_Marine", Owner::Own),
            (CC, "Terran_Command_Center", Owner::Own),
            (MINERAL, "Resource_Mineral_Field", Owner::Neutral),
            (MINERAL_2, "Resource_Mineral_Field", Owner::Neutral),
            (LING, "Zerg_Zergling", Owner::Enemy),
        ];
        for (id, ty, owner) in units {
            if owner == Owner::Own {
                f.own.insert(id, Own::of_type(unit(ty)));
                f.orders.insert(id, UnitOrder { order: order("PlayerGuard"), target: None, pos: None });
            }
            f.seen.insert(id, Seen { unit_type: unit(ty), owner });
        }
        for &(id, o, target, pos) in orders {
            f.orders.insert(id, UnitOrder { order: order(o), target, pos });
        }
        f
    }

    fn le(v: u16) -> [u8; 2] {
        v.to_le_bytes()
    }

    fn select(frame: u32, tags: &[u32]) -> Cmd {
        let mut data = vec![tags.len() as u8];
        tags.iter().for_each(|&t| data.extend(le(t as u16)));
        Cmd { frame, player: 0, op: op::SELECT, data }
    }

    fn targeted(frame: u32, order_name: &str, xy: u16, tag: u32, queued: bool) -> Cmd {
        let mut data = Vec::new();
        data.extend(le(xy));
        data.extend(le(xy));
        data.extend(le(tag as u16));
        data.extend(le(0xe4));
        data.push(order(order_name) as u8);
        data.push(queued as u8);
        Cmd { frame, player: 0, op: op::TARGETED_ORDER, data }
    }

    fn right_click(frame: u32, tag: u32) -> Cmd {
        let mut data = Vec::new();
        data.extend(le(64));
        data.extend(le(64));
        data.extend(le(tag as u16));
        data.extend(le(0xe4));
        data.push(0);
        Cmd { frame, player: 0, op: op::RIGHT_CLICK, data }
    }

    fn build(frame: u32) -> Cmd {
        let mut data = vec![30];
        data.extend(le(10));
        data.extend(le(10));
        data.extend(le(unit("Terran_Supply_Depot")));
        Cmd { frame, player: 0, op: op::BUILD, data }
    }

    fn train(frame: u32) -> Cmd {
        Cmd { frame, player: 0, op: op::TRAIN, data: le(unit("Terran_SCV")).to_vec() }
    }

    fn return_cargo(frame: u32) -> Cmd {
        Cmd { frame, player: 0, op: 0x1e, data: vec![0] }
    }

    fn mv(id: u32, xy: u16) -> OrderAt<'static> {
        (id, "Move", None, Some((xy, xy)))
    }

    fn flow() -> Vec<(Cmd, FrameUnits, Option<bool>)> {
        let none = || frame(&[]);
        vec![
            (select(10, &[SCV_A]), none(), None),
            (targeted(10, "Move", 500, 0, false), none(), Some(true)),
            (targeted(20, "Move", 500, 0, false), frame(&[mv(SCV_A, 500)]), Some(false)),
            (select(40, &[MARINE]), none(), None),
            (targeted(40, "Move", 800, 0, false), none(), Some(true)),
            (targeted(60, "Move", 900, 0, false), frame(&[mv(MARINE, 800)]), Some(true)),
            (targeted(61, "AttackUnit", 0, LING, false), frame(&[mv(MARINE, 900)]), Some(true)),
            (targeted(62, "AttackUnit", 0, LING, false), frame(&[(MARINE, "AttackUnit", Some(LING), None)]), Some(true)),
            (right_click(63, LING), frame(&[(MARINE, "AttackUnit", Some(LING), None)]), Some(true)),
            (select(70, &[SCV_A]), none(), None),
            (right_click(70, MINERAL), frame(&[(SCV_A, "MoveToMinerals", Some(MINERAL), None)]), Some(false)),
            (right_click(80, MINERAL_2), frame(&[(SCV_A, "MoveToMinerals", Some(MINERAL), None)]), Some(false)),
            (return_cargo(90), frame(&[(SCV_A, "ReturnMinerals", Some(CC), None)]), Some(false)),
            (targeted(100, "Move", 1000, 0, false), frame(&[(SCV_A, "MoveToMinerals", Some(MINERAL), None)]), Some(true)),
            (targeted(105, "Move", 1500, 0, false), frame(&[mv(SCV_A, 1000)]), Some(false)),
            (targeted(120, "Move", 2000, 0, false), frame(&[mv(SCV_A, 1000)]), Some(true)),
            (targeted(121, "Move", 2000, 0, true), frame(&[mv(SCV_A, 2000)]), Some(true)),
            (select(130, &[CC]), none(), None),
            (train(130), none(), Some(true)),
            (train(130), none(), Some(true)),
            (select(140, &[SCV_A]), none(), None),
            (build(140), none(), Some(true)),
            (build(141), none(), Some(true)),
            (select(150, &[SCV_A, SCV_B]), none(), None),
            (targeted(150, "Move", 3000, 0, false), frame(&[mv(SCV_A, 3000)]), Some(true)),
            (targeted(151, "Move", 3000, 0, false), frame(&[mv(SCV_A, 3000), mv(SCV_B, 3000)]), Some(false)),
            (select(160, &[SCV_A, MARINE]), none(), None),
            (right_click(160, MINERAL), frame(&[(SCV_A, "MoveToMinerals", Some(MINERAL), None), mv(MARINE, 900)]), Some(true)),
        ]
    }

    fn run(rule: IronDedupe) -> (Vec<Label>, crate::label::Coverage) {
        let labeler = Labeler::new().unwrap();
        let mut s = labeler.stream_with(rule);
        for (c, u, _) in flow() {
            s.feed(&c, &u);
        }
        s.finish(400, Steps::SameFrame)
    }

    fn command_labels(labels: &[Label]) -> Vec<(u32, u16)> {
        let noop = uranium_env::actions::ActionTable::load().unwrap().by_name("NoOp").unwrap().id;
        labels.iter().filter(|l| l.action != noop).map(|l| (l.frame, l.action)).collect()
    }

    #[test]
    fn d1_drops_repeats_and_keeps_production_attacks_and_queued_040_r26_6_047_ac19() {
        let (all, cov_off) = run(IronDedupe::Off);
        let (kept, cov) = run(IronDedupe::D1);
        let expected: Vec<bool> = flow().into_iter().filter_map(|(_, _, k)| k).collect();
        let all = command_labels(&all);
        assert_eq!(all.len(), expected.len(), "off keeps every command");
        let want: Vec<(u32, u16)> = all.iter().zip(&expected).filter(|(_, k)| **k).map(|(l, _)| *l).collect();
        let kept = command_labels(&kept);
        assert_eq!(kept, want);
        let stats = cov.dedupe.clone().expect("d1 stats");
        assert!(cov_off.dedupe.is_none());
        assert_eq!((stats.kept + stats.dropped, stats.commands, cov.commands, cov.labeled), (cov_off.commands, cov_off.commands, cov_off.commands, cov_off.labeled));
        assert_eq!(stats.kept as usize, kept.len());
        let reasons: Vec<(&str, u32)> = stats.by_reason.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        assert_eq!(reasons, vec![("harvest", 1), ("repeat", 2), ("scv_move8", 1), ("state", 2)]);
        assert_eq!(stats.rule, IRON_DEDUPE_D1);
        let table = uranium_env::actions::ActionTable::load().unwrap();
        let count = |labels: &[(u32, u16)], f: &dyn Fn(&Action) -> bool| labels.iter().filter(|(_, a)| f(&table.actions[*a as usize])).count();
        let protected = |a: &Action| !(a.group == "move" || a.group == "worker");
        assert_eq!(count(&kept, &protected), count(&all, &protected), "production, build and the other protected groups are all kept");
        assert_eq!(count(&kept, &protected), 4);
        let attack = |a: &Action| a.name.starts_with("Attack");
        assert_eq!(count(&kept, &attack), count(&all, &attack));
    }

    #[test]
    fn off_stream_equals_the_plain_stream_040_r26_6() {
        let labeler = Labeler::new().unwrap();
        let mut plain = labeler.stream();
        for (c, u, _) in flow() {
            plain.feed(&c, &u.own);
        }
        assert_eq!(plain.finish(400, Steps::SameFrame), run(IronDedupe::Off));
    }

    #[test]
    fn rule_names_040_r26_6() {
        assert_eq!(IronDedupe::parse("off").unwrap(), IronDedupe::Off);
        assert_eq!(IronDedupe::parse("d1").unwrap().record_tag(), Some("d1"));
        assert_eq!(IronDedupe::Off.record_tag(), None);
        assert!(IronDedupe::parse("d2").is_err());
    }
}
