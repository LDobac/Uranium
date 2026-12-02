use std::cell::RefCell;
use std::path::Path;
use anyhow::Result;
use uranium_env::features::label::{LabelValidity, LabelWalker, UNKNOWN_REASON};
use crate::dedupe::{FrameUnits, IronDedupe};
use crate::label::{Label, Labeler, Steps};
use crate::play::{PlayConfig, play_observe, play_with, slot_of};
use crate::shard::Step;
use crate::spill::StepSpill;
use crate::Replay;
use super::{View, Outcome};
use super::view::{ViewGame, ViewOptions, cut_after, judge, own_cmds, write_map_precompute};

#[derive(Debug)]
pub struct Spilled {
    pub file: crate::spill::SpillFile,
    pub steps: usize,
    pub step_bytes: u64,
    pub validity: LabelValidity,
}

pub(super) fn missing(frame: u32, built: usize, total: usize) -> String {
    format!("no observation at step frame {frame} ({built} of {total} steps built): a view is not cut short (040-R26 11)")
}

pub(super) fn frame_steps(labels: &[Label], next: &mut usize, raw: &uranium_proto::RawFrame, privileged: Option<&uranium_proto::PrivilegedSummary>, sink: &mut dyn FnMut(Step) -> Result<()>) -> std::result::Result<(), String> {
    if let Some(l) = labels.get(*next).filter(|l| l.frame < raw.frame) {
        return Err(missing(l.frame, *next, labels.len()));
    }
    let mut first = true;
    while let Some(l) = labels.get(*next).filter(|l| l.frame == raw.frame) {
        let raw_frame = if first { raw.clone() } else { uranium_proto::RawFrame { events: Vec::new(), ..raw.clone() } };
        first = false;
        sink(Step { raw_frame, privileged: privileged.cloned(), action_label: l.clone(), memory_action: None }).map_err(|e| format!("{e:#}"))?;
        *next += 1;
    }
    Ok(())
}

pub(super) struct ValidityWalk {
    walker: LabelWalker,
    pub(super) validity: LabelValidity,
}

impl ValidityWalk {
    pub(super) fn new(walker: LabelWalker) -> Self {
        Self { walker, validity: LabelValidity::default() }
    }

    pub(super) fn step(&mut self, s: &Step) {
        let (_, _, why) = self.walker.step_with_memory(&s.raw_frame, &s.action_label, None, s.memory_action.as_deref());
        let v = &mut self.validity;
        if why == Some(UNKNOWN_REASON) {
            v.unknown += 1;
            return;
        }
        v.labeled += 1;
        if let Some(r) = why {
            v.invalid += 1;
            *v.by_reason.entry(r).or_default() += 1;
        }
    }
}

pub(super) struct CmdFeed<'c, 'l, U> {
    stream: crate::label::LabelStream<'l>,
    cmds: &'c [crate::cmd::Cmd],
    next: usize,
    empty: U,
}

impl<'c, 'l, U: crate::label::Units + Default> CmdFeed<'c, 'l, U> {
    #[cfg(test)]
    pub(super) fn new(labeler: &'l Labeler, cmds: &'c [crate::cmd::Cmd]) -> Self {
        Self::with(labeler, cmds, IronDedupe::Off)
    }

    pub(super) fn with(labeler: &'l Labeler, cmds: &'c [crate::cmd::Cmd], dedupe: IronDedupe) -> Self {
        Self { stream: labeler.stream_with(dedupe), cmds, next: 0, empty: U::default() }
    }

    pub(super) fn observe(&mut self, frame: u32, own: impl FnOnce() -> U) {
        while let Some(c) = self.cmds.get(self.next).filter(|c| c.frame < frame) {
            self.stream.feed(c, &self.empty);
            self.next += 1;
        }
        if self.cmds.get(self.next).is_some_and(|c| c.frame == frame) {
            let own = own();
            while let Some(c) = self.cmds.get(self.next).filter(|c| c.frame == frame) {
                self.stream.feed(c, &own);
                self.next += 1;
            }
        }
    }

    pub(super) fn finish(mut self, end_frame: u32) -> (Vec<Label>, crate::label::Coverage) {
        for c in &self.cmds[self.next..] {
            self.stream.feed(c, &self.empty);
        }
        self.stream.finish(end_frame, Steps::SameFrame)
    }
}

pub(super) fn stream_labels(rep: &Replay, view: &View, cfg: &PlayConfig, labeler: &Labeler, dedupe: IronDedupe) -> Result<(crate::play::PlayResult, Vec<Label>, crate::label::Coverage)> {
    let me = slot_of(rep, view.perspective)?;
    let cmds = own_cmds(rep, view.perspective)?;
    let mut feed = CmdFeed::with(labeler, &cmds, dedupe);
    let a = play_with(rep, view.perspective, cfg, &[], &mut |f, _| feed.observe(f.frame, || FrameUnits::new(&f.units, me, dedupe != IronDedupe::Off)))?;
    let (labels, coverage) = feed.finish(rep.header.frames);
    Ok((a, labels, coverage))
}

pub(super) fn build_spilled_view(rep: &Replay, view: &View, cfg: &PlayConfig, labeler: &Labeler, recorded_winner: Option<u8>, o: ViewOptions, path: &Path) -> Result<std::result::Result<ViewGame, Outcome>> {
    anyhow::ensure!(o.relabel.is_none() && o.memory.is_none() && !o.distill, "the 047-R7 spilled build is for iron views only");
    let me = slot_of(rep, view.perspective)?;
    let (mut a, mut labels, coverage) = stream_labels(rep, view, cfg, labeler, o.dedupe)?;
    a.drop_time_limit_leave(o.time_limit);
    let reasons = a.desync_reasons(recorded_winner);
    if !reasons.is_empty() {
        return Ok(Err(Outcome::Desync { reasons }));
    }
    cut_after(&mut labels, o.until_frame, |l| l.frame);
    let mut frames: Vec<u32> = labels.iter().map(|l| l.frame).collect();
    frames.dedup();
    let walk: RefCell<Option<Result<ValidityWalk>>> = RefCell::new(None);
    let mut spill = StepSpill::create(path.to_path_buf())?;
    let mut next = 0;
    let mut failure: Option<String> = None;
    let mut write_failure: Option<anyhow::Error> = None;
    let res = play_observe(
        rep,
        view.perspective,
        cfg,
        &frames,
        &mut |gi| {
            let w = write_map_precompute(o.map_hash, gi, &rep.map).and_then(|pre| LabelWalker::new(gi, uranium_env::maps::family_index(o.map_family), Some(&pre), view.enemy_random)).map(ValidityWalk::new);
            *walk.borrow_mut() = Some(w);
        },
        &mut |f, p| {
            if failure.is_some() || write_failure.is_some() || frames.binary_search(&f.frame).is_err() {
                return;
            }
            let mut walk = walk.borrow_mut();
            let mut sink = |s: Step| -> Result<()> {
                if let Some(Ok(w)) = walk.as_mut() {
                    w.step(&s);
                }
                spill.push(&s).inspect_err(|e| write_failure = Some(anyhow::anyhow!("{e:#}")))
            };
            if let Err(e) = frame_steps(&labels, &mut next, f, p, &mut sink) {
                failure = Some(e);
            }
        },
    );
    let res = match res {
        Ok(r) => r,
        Err(e) => {
            drop(spill);
            return Err(e);
        }
    };
    if let Some(e) = write_failure {
        drop(spill);
        return Err(e.context("047-R7 step spill"));
    }
    if a.check_digest != res.check_digest {
        drop(spill);
        return Ok(Err(Outcome::Desync { reasons: vec![format!("replays differ: {} vs {}", a.check_digest, res.check_digest)] }));
    }
    if let Some(reason) = failure.or_else(|| labels.get(next).map(|l| missing(l.frame, next, labels.len()))) {
        drop(spill);
        return Ok(Err(Outcome::Error { reason }));
    }
    let mut res = res;
    res.drop_time_limit_leave(o.time_limit);
    let (result, result_source) = judge(&res, recorded_winner, me);
    let Some(game_info) = res.game_info else {
        drop(spill);
        return Ok(Err(Outcome::Error { reason: "bridge sent no GameInfo (AMB-040-6)".into() }));
    };
    let validity = match walk.into_inner() {
        Some(Ok(w)) => w.validity,
        Some(Err(e)) => {
            drop(spill);
            return Ok(Err(Outcome::Error { reason: format!("040-R19 label check: {e:#}") }));
        }
        None => {
            drop(spill);
            return Ok(Err(Outcome::Error { reason: "bridge sent no GameInfo (AMB-040-6)".into() }));
        }
    };
    let (file, steps, step_bytes) = spill.finish()?;
    Ok(Ok(ViewGame { steps: Vec::new(), coverage, result, result_source, game_info, repeats_dropped: None, memory: None, spilled: Some(Spilled { file, steps, step_bytes, validity }) }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use crate::label::Own;
    use super::super::view::same_frame_steps;
    use super::super::view::tests::observed;

    #[test]
    fn streamed_steps_equal_whole_view_steps_047_ac5() {
        let label = |frame, action| Label { frame, action, delay: 1, queued: false, selected: vec![3], target_unit: None, target_tile: None };
        let labels = vec![label(1, 0), label(100, 5), label(100, 6), label(100, 5), label(101, 7), label(150, 5), label(150, 5), label(400, 4)];
        let frames = [1, 37, 100, 101, 150, 200, 400, 433];
        let mut by_frame: HashMap<u32, super::super::view::Observed> = frames.iter().map(|&f| (f, observed(f))).collect();
        let mut whole = Vec::new();
        same_frame_steps(labels.clone(), &mut by_frame, &mut whole).unwrap();
        let mut streamed = Vec::new();
        let mut next = 0;
        for f in frames {
            let (raw, p) = observed(f);
            frame_steps(&labels, &mut next, &raw, p.as_ref(), &mut |s| {
                streamed.push(s);
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(next, labels.len());
        assert_eq!(streamed, whole);
        let mut next = 0;
        let mut got = Vec::new();
        let mut err = None;
        for f in [1, 100, 150, 400] {
            let (raw, p) = observed(f);
            if let Err(e) = frame_steps(&labels, &mut next, &raw, p.as_ref(), &mut |s| {
                got.push(s);
                Ok(())
            }) {
                err = Some(e);
                break;
            }
        }
        let mut by_frame: HashMap<u32, super::super::view::Observed> = [1, 100, 150, 400].iter().map(|&f| (f, observed(f))).collect();
        assert_eq!(err, same_frame_steps(labels.clone(), &mut by_frame, &mut Vec::new()).err());
        let mut next = 0;
        for f in [1, 100, 101] {
            let (raw, p) = observed(f);
            frame_steps(&labels, &mut next, &raw, p.as_ref(), &mut |_| Ok(())).unwrap();
        }
        let mut by_frame: HashMap<u32, super::super::view::Observed> = [1, 100, 101].iter().map(|&f| (f, observed(f))).collect();
        assert_eq!(Some(missing(labels[next].frame, next, labels.len())), same_frame_steps(labels.clone(), &mut by_frame, &mut Vec::new()).err(), "a label left after the last observation");
    }

    #[test]
    fn first_pass_labels_equal_whole_labels_047_ac5() {
        use crate::cmd::{Cmd, op};
        let labeler = Labeler::new().unwrap();
        let scv = |id| (id, Own::of_type(7));
        let at = |frames: &[(u32, Vec<(u32, Own)>)]| -> HashMap<u32, HashMap<u32, Own>> { frames.iter().map(|(f, u)| (*f, u.iter().cloned().collect())).collect() };
        let observed = at(&[(1, vec![scv(10)]), (20, vec![scv(10), scv(11)]), (40, vec![scv(11)]), (60, vec![scv(10), scv(11), scv(12)])]);
        let sel = |f, tags: &[u8]| {
            let mut d = vec![tags.len() as u8];
            tags.iter().for_each(|&t| d.extend([t, 0]));
            Cmd { frame: f, player: 0, op: op::SELECT, data: d }
        };
        let click = |f| Cmd { frame: f, player: 0, op: op::RIGHT_CLICK, data: vec![64, 0, 64, 0, 0, 0, 0xe4, 0, 0] };
        let cmds = vec![
            sel(0, &[10]),
            click(0),
            sel(20, &[10, 11]),
            click(20),
            click(20),
            sel(30, &[11]),
            click(30),
            sel(40, &[10, 11]),
            click(40),
            sel(60, &[10, 11, 12]),
            click(60),
            sel(70, &[12]),
            click(70),
            click(90),
        ];
        let empty = HashMap::new();
        let whole = labeler.label_with(&cmds, 100, |f| observed.get(&f).unwrap_or(&empty), Steps::SameFrame);
        let mut feed = CmdFeed::new(&labeler, &cmds);
        let mut frames: Vec<u32> = observed.keys().copied().collect();
        frames.sort_unstable();
        for f in frames {
            feed.observe(f, || observed[&f].clone());
        }
        let streamed = feed.finish(100);
        assert_eq!(streamed, whole);
        let picks: Vec<Vec<u32>> = whole.0.iter().filter(|l| l.action != 0).map(|l| l.selected.clone()).collect();
        assert_eq!(picks, vec![vec![], vec![10, 11], vec![10, 11], vec![], vec![11], vec![10, 11, 12], vec![], vec![]], "frames without an observation see no units, the rest the units of their frame");
    }

    #[test]
    fn streamed_validity_equals_the_040_r19_filter_047_ac5() {
        for invalid in [0, 3, 4, 11] {
            let g = uranium_data::testkit::game_with_invalid(20, invalid);
            let w = LabelWalker::new(&g.game_info, uranium_env::maps::family_index(&g.meta.map_family), None, g.meta.enemy_random).unwrap();
            let mut walk = ValidityWalk::new(w);
            g.steps.iter().for_each(|s| walk.step(s));
            let whole = uranium_env::features::label::label_validity_with_memory(&g.game_info, uranium_env::maps::family_index(&g.meta.map_family), None, g.meta.enemy_random, g.steps.iter().map(|s| (&s.raw_frame, &s.action_label, s.memory_action.as_deref()))).unwrap();
            assert_eq!(walk.validity, whole, "{invalid}");
            assert_eq!(walk.validity.rejected().then(|| walk.validity.filter_reason()), crate::pipeline::invalid_label_filter(&g, None).unwrap());
        }
    }

    #[test]
    #[ignore = "needs OpenBW (.env) and URANIUM_TEST_IRON_REP (optional URANIUM_TEST_IRON_UNTIL, URANIUM_TEST_IRON_DEDUPE)"]
    fn spilled_iron_view_equals_the_whole_view_047_ac5() {
        use sha2::{Digest, Sha256};
        uranium_store::dotenv::load_env();
        let path = std::env::var("URANIUM_TEST_IRON_REP").expect("URANIUM_TEST_IRON_REP");
        let until_frame = std::env::var("URANIUM_TEST_IRON_UNTIL").ok().map(|v| v.parse().unwrap());
        let rep = crate::parse(&std::fs::read(&path).unwrap()).unwrap();
        let map_hash = crate::pipeline::hex(&Sha256::digest(&rep.map));
        let family = uranium_env::maps::MapFamilies::load().unwrap().classify(&rep.header.map_name, &map_hash);
        let iron = rep.header.players.iter().find(|p| p.name == crate::lobby::IRON_P0_NAME.as_bytes()).expect("p0-iron").id;
        let view = super::super::filter::filter(&rep, &family, true, true).unwrap().into_iter().find(|v| v.perspective == iron).unwrap();
        let cfg = PlayConfig::from_env(crate::play::work_dir_default().join("iron-spill-test")).unwrap();
        let labeler = Labeler::new().unwrap();
        let spill = std::env::temp_dir().join(format!("uranium-iron-spill-{}.steps.zst", std::process::id()));
        let run = |spill: Option<&Path>| {
            let vo = ViewOptions { until_frame, time_limit: Some(86_400), relabel: None, map_hash: &map_hash, memory: None, distill: false, same_frame: true, spill, map_family: &family, dedupe: std::env::var("URANIUM_TEST_IRON_DEDUPE").map_or(IronDedupe::Off, |v| IronDedupe::parse(&v).unwrap()) };
            match super::super::view::build_view(&rep, &view, &cfg, &labeler, None, vo).unwrap() {
                Ok(g) => g,
                Err(o) => panic!("{o:?}"),
            }
        };
        let whole = run(None);
        let spilled = run(Some(&spill));
        assert!(spilled.spilled.is_some() && spilled.steps.is_empty() && whole.spilled.is_none());
        assert_eq!((spilled.coverage.clone(), spilled.result, spilled.result_source), (whole.coverage.clone(), whole.result, whole.result_source));
        assert_eq!(spilled.game_info, whole.game_info);
        let meta = crate::shard::tests::game(1).meta;
        let s = spilled.spilled.expect("spilled");
        let game = crate::spill::SpilledGame { meta: meta.clone(), game_info: spilled.game_info.clone(), steps: s.steps, step_bytes: s.step_bytes, file: s.file };
        let back = game.read().unwrap();
        assert_eq!(back.steps.len(), whole.steps.len());
        assert!(back.steps == whole.steps, "the same steps");
        let pre = write_map_precompute(&map_hash, &whole.game_info, &rep.map).unwrap();
        let v = uranium_env::features::label::label_validity_with_memory(&whole.game_info, uranium_env::maps::family_index(&family), Some(&pre), view.enemy_random, whole.steps.iter().map(|s| (&s.raw_frame, &s.action_label, s.memory_action.as_deref()))).unwrap();
        assert_eq!(s.validity, v);
        assert_eq!(postcard::experimental::serialized_size(&crate::shard::ShardGame { meta, game_info: whole.game_info.clone(), steps: whole.steps.clone() }).unwrap(), game.serialized_size());
        eprintln!("{} steps, invalid {}/{} ({:.2}%), result {} ({})", whole.steps.len(), v.invalid, v.labeled, v.ratio() * 100.0, whole.result, whole.result_source);
    }
}
