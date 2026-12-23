import hashlib
import json
import shutil
import tomllib

import numpy as np
import pytest
import torch

import feat_kit as fk
from test_agent_model import batch, game, policy, save_ckpt, tiny
from uranium import feat, proto
from uranium.agent import branch as br
from uranium.agent import server as sv
from uranium.agent.model import command_msg
from uranium.agent.policies import PolicySpec, Router, act_msg, surrender_msg
from uranium.measure.scout import ScoutTracker, held
from uranium.runner import branch as rb
from uranium.runner import evaljob as J
from uranium.runner import run
from uranium.runner.plan import PlanError, expand, parse_plan
from uranium.step import STEP_FRAMES

pytestmark = pytest.mark.cpp


def fnv_ref(b: bytes) -> str:
    h = 0xcbf29ce484222325
    for x in b:
        h = ((h ^ x) * 0x100000001b3) & ((1 << 64) - 1)
    return f"{h:016x}"


def multi_act() -> bytes:
    cmds = np.zeros(3, proto.CMD)
    for k, c in enumerate(cmds):
        c["kind"], c["order"], c["queued"], c["cancel_kind"] = k, k + 1, k % 2, 3
        c["unit"], c["target_unit"], c["x"], c["y"], c["type"] = 100 + k, -1 if k else 7, 32 * k, -5, 12 + k
    cmds[0]["n_units"], cmds[0]["units_offset"] = 2, 0
    cmds[2]["n_units"], cmds[2]["units_offset"] = 1, 2
    body = np.zeros(1, proto.ACT)
    body[0]["advance_frames"], body[0]["valid_until_frame"] = 6, 99
    return proto.encode(proto.MSG_ACT, body, {"cmds": cmds, "unit_pool": np.array([5, 9, 11], np.int32)})


def test_act_log_round_trip_every_command_field_051_r2_051_ac1(tmp_path):
    cmd = {k: 0 for k in proto.CMD.names}
    cmd.update(kind=2, order=0, unit=41, target_unit=-1, x=10, y=12, type=125, n_units=2, units=[41, 43])
    msgs = [act_msg(STEP_FRAMES), command_msg(cmd), surrender_msg(), surrender_msg(b""), multi_act()]
    for m in msgs:
        d = json.loads(json.dumps(br.act_json(m)))
        assert br.act_bytes(d) == m
    d = br.act_json(multi_act())
    assert [c["units"] for c in d["cmds"]] == [[5, 9], [], [11]] and d["cmds"][0]["target_unit"] == 7 and d["valid_until_frame"] == 99
    lg = br.ActLog(tmp_path / "a.jsonl")
    f1, f2 = fk.frame(7, fk.rich_units()), fk.frame(13, fk.rich_units())
    lg.obs(f1, msgs[1], {"decision": {"action": 3, "units": [41], "rejected": False}, "forced": False})
    lg.obs(f2, msgs[0])
    lg.f.flush()
    with pytest.raises(br.BranchError, match="end line"):
        br.read_act_log(tmp_path / "a.jsonl")
    lg.end({"decisions": 1})
    lines = (tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()
    got, end = br.read_act_log(tmp_path / "a.jsonl")
    assert len(lines) == 3 and end == {"obs": 2, "decisions": 1}
    assert [g["frame"] for g in got] == [7, 13] and got[0]["digest"] == fnv_ref(f1) and got[1]["digest"] == fnv_ref(f2)
    assert br.digest(f1) == br.digest(f1) == fnv_ref(f1)


def rule_set(*extra):
    return br.parse_rules([{"name": "p1", "from_frame": 100, "to_frame": 200, "any_open": ["Build_Bunker"]}, *extra])


def mask(*names):
    m = np.zeros(len(fk.actions()), bool)
    m[0] = True
    for n in names:
        m[fk.action(n)] = True
    return m


def test_snapshot_rules_window_first_and_after_051_r3_051_ac1_051_ac8():
    s = br.Snapper(rule_set())
    assert s.step(99, mask("Build_Bunker")) == [] and s.step(100, mask()) == []
    assert s.step(106, mask("Build_Bunker")) == ["p1"] and s.step(112, mask("Build_Bunker")) == []
    s = br.Snapper(rule_set())
    assert s.step(200, mask("Build_Bunker")) == []
    two = rule_set({"name": "p2", "from_frame": 150, "to_frame": 400, "any_open": ["Build_Bunker"]})
    s = br.Snapper(two)
    assert s.step(160, mask("Build_Bunker")) == ["p1", "p2"]
    moved = rule_set({"name": "p2", "from_frame": 150, "to_frame": 1000, "any_open": ["Build_Bunker"], "after_rule": "p1", "after_s": 30})
    s = br.Snapper(moved)
    assert s.step(160, mask("Build_Bunker")) == ["p1"]
    assert s.step(160 + 30 * 24 - 6, mask("Build_Bunker")) == [] and s.step(160 + 720, mask()) == []
    assert s.step(886, mask("Build_Bunker")) == ["p2"]
    s = br.Snapper(moved)
    assert s.step(106, mask("Build_Bunker")) == ["p1"] and s.step(154, mask("Build_Bunker")) == ["p2"]
    gap = br.parse_rules([{"name": "a", "from_frame": 0, "to_frame": 1000}, {"name": "b", "from_frame": 0, "to_frame": 1000, "after_rule": "a",
                                                                             "after_s": 10, "after_gap": True}])
    s = br.Snapper(gap)
    assert s.step(6, mask()) == ["a"] and s.step(240, mask()) == [] and s.step(246, mask()) == ["b"]
    for bad in ([{"name": "x", "from_frame": 5, "to_frame": 5}], [{"name": "x", "from_frame": 0, "to_frame": 9, "after_rule": "y", "after_s": 3}],
                [{"name": "x", "from_frame": 0, "to_frame": 9, "min_open_ops": 3}], [{"name": "x", "from_frame": 0, "to_frame": 9, "bogus": 1}],
                [{"name": "a", "from_frame": 0, "to_frame": 9}, {"name": "b", "from_frame": 0, "to_frame": 9, "after_rule": "a", "after_s": 0,
                                                                  "after_gap": True}]):
        with pytest.raises(br.BranchError):
            br.parse_rules(bad)


def test_state_file_round_trip_bit_exact_051_r3_051_ac1(tmp_path):
    rng = np.random.default_rng(3)
    parts = {"g": rng.standard_normal((4, 8)).astype(np.float32), "h": np.array([np.nan, -0.0, 1e-38, 3.4e38], np.float32), "n": np.array(17.0, np.float32)}
    sha = br.write_state(tmp_path / "s.state", parts)
    assert sha == hashlib.sha256((tmp_path / "s.state").read_bytes()).hexdigest()
    back = br.read_state(tmp_path / "s.state", sha)
    assert set(back) == set(parts)
    for k in parts:
        assert back[k].shape == parts[k].shape and back[k].tobytes() == parts[k].tobytes()
    with pytest.raises(br.BranchError, match="sha256"):
        br.read_state(tmp_path / "s.state", "0" * 64)


def test_intervention_force_ban_narrow_only_051_r7_051_ac1():
    bunker, marine = fk.action("Build_Bunker"), fk.action("Train_Marine")
    f_t = 1000
    iv = br.Intervention(br.parse_alt([{"op": "force", "action": "Build_Bunker", "from_s": 0, "to_s": 0}]), f_t)
    m = iv.narrow(f_t, mask("Build_Bunker", "Train_Marine"))
    assert np.flatnonzero(m).tolist() == [bunker]
    iv.decided(bunker, True)
    assert iv.narrow(f_t + 6, mask("Build_Bunker")).sum() == 2
    assert iv.finish() == [{"op": "force", "action": "Build_Bunker", "applied": 1, "frame": f_t, "rejected": True}]
    iv = br.Intervention(br.parse_alt([{"op": "force", "action": "Train_Marine", "from_s": 0, "to_s": 0}]), f_t)
    assert (iv.narrow(f_t, mask("Build_Bunker")) == mask("Build_Bunker")).all()
    assert iv.finish()[0]["frame"] == "missed"
    iv = br.Intervention(br.parse_alt([{"op": "force", "action": "Train_Marine", "from_s": 1, "to_s": 2}]), f_t)
    iv.narrow(f_t + 23, mask("Train_Marine"))
    assert iv.rec[0]["frame"] is None
    iv.narrow(f_t + 30, mask())
    assert np.flatnonzero(iv.narrow(f_t + 36, mask("Train_Marine"))).tolist() == [marine]
    assert iv.narrow(f_t + 42, mask("Train_Marine")).sum() == 2 and iv.finish()[0]["frame"] == f_t + 36
    iv = br.Intervention(br.parse_alt([{"op": "force", "action": "Train_Marine", "from_s": 0, "to_s": 1}]), f_t)
    iv.narrow(f_t + 6, mask())
    iv.narrow(f_t + 24, mask("Train_Marine"))
    assert iv.finish()[0]["frame"] == "missed"
    iv = br.Intervention(br.parse_alt([{"op": "ban", "action": "Build_Bunker", "from_s": 0, "to_s": 90}]), f_t)
    for fr, want in ((f_t, False), (f_t + 90 * 24 - 6, False), (f_t + 90 * 24, True)):
        m = iv.narrow(fr, mask("Build_Bunker"))
        assert bool(m[bunker]) == want and m[0]
    assert iv.narrow(f_t + 6, mask()).tolist() == mask().tolist()
    assert iv.finish()[0]["applied"] == 3
    with pytest.raises(br.BranchError, match="NoOp"):
        br.parse_alt([{"op": "ban", "action": "NoOp", "from_s": 0, "to_s": 9}])


class Feed:
    def __init__(self, ck, cfg: dict | None, **kw):
        self.p = policy(ck, **kw)
        self.r = Router({"model": self.p})
        self.g = game(1)
        self.r.route(7, 1, PolicySpec(kind="model", sampling="argmax", branch=json.dumps(cfg) if cfg else ""))
        self.g.game_id, self.g.player_index = 7, 1
        self.r.start(self.g)

    def step(self, k: int, msg: bytes | None = None) -> bytes:
        f = batch([self.g], k)[0]
        if msg is not None:
            f = sv.Frame(self.g, f.frame, msg, None)
        return self.r.act([f])[0]

    def end(self) -> dict:
        return self.r.end(self.g, sv.Result(7, 1, True))


def trunk(tmp_path, ck, steps: int, at: int):
    cfg = {"game": 3, "acts": str(tmp_path / "acts"), "states": str(tmp_path / "states"),
           "snapshots": [{"name": "t", "from_frame": 1 + STEP_FRAMES * at, "to_frame": 10_000}]}
    t = Feed(ck, cfg)
    outs = [t.step(k) for k in range(steps)]
    rec = t.end()
    lines, end = br.read_act_log(tmp_path / "acts" / "g3-a0-p1.jsonl")
    return outs, rec, lines, end


def line_for(tmp_path, lines, at, alt, verify):
    s = lines[at]
    return {"game": 1, "line": {"point": "x#t", "alt": "a", "repeat": 1, "i_t": at, "f_t": s["frame"], "state_sha256": s["state_sha256"], "rules": alt},
            "trunk_acts": str(tmp_path / "acts" / "g3-a0-p1.jsonl"), "state": str(tmp_path / "states" / f"{s['state']}.state"), "horizon": 400,
            "verify_state": verify, "acts": str(tmp_path / "bacts")}


def test_forced_prefix_then_restore_051_r5_r6_r2_051_ac1_051_ac4(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny(4))
    outs, rec, lines, end = trunk(tmp_path, ck, 8, 4)
    assert [x["i"] for x in lines] == list(range(8)) and end["obs"] == 8 and end["players_index"] == 1
    assert end["policy"] == rec["policy_version"] and end["checkpoint_sha256"] == rec["checkpoint_sha256"]
    snap = [x for x in lines if "state" in x]
    assert [x["i"] for x in snap] == [4] and snap[0]["snapshots"] == ["t"] and snap[0]["policy_top"]
    tops = snap[0]["policy_top"]
    assert {a for a, _ in tops} == set(snap[0]["type_mask"]) and [p for _, p in tops] == sorted((p for _, p in tops), reverse=True)
    assert rec["trunk"]["snapshots"][0]["state_sha256"] == snap[0]["state_sha256"] and set(rec["model"]) >= {"scv_min_1m", "scv_8m"}
    for x, o in zip(lines, outs):
        assert br.act_bytes(x["act"]) == o and x["decision"] is not None and x["forced"] is False
    alt = [{"op": "force", "action": "NoOp", "from_s": 0, "to_s": 0}]
    b = Feed(ck, line_for(tmp_path, lines, 4, alt, True))
    got = [b.step(k) for k in range(8)]
    assert got[:4] == outs[:4]
    brec = b.end()["branch"]
    assert brec["valid"] and brec["invalid"] is None and brec["prefix"] == {"obs": 4, "match": 4}
    assert brec["state_check"]["bit_equal"] and brec["restore_check"] is True
    assert brec["intervention"][0]["frame"] == lines[4]["frame"] and brec["intervention"][0]["applied"] == 1
    assert br.act_json(got[4])["cmds"] == []
    blines, _ = br.read_act_log(tmp_path / "bacts" / "g1-a0-p1.jsonl")
    assert all(x["forced"] for x in blines[:4]) and not any(x["forced"] for x in blines[4:])
    assert [x["digest"] for x in blines] == [x["digest"] for x in lines]
    assert blines[4]["decision"]["action"] == 0


def test_forced_prefix_mismatch_invalid_and_silent_leave_051_r5(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny(4))
    outs, _, lines, _ = trunk(tmp_path, ck, 6, 4)
    b = Feed(ck, line_for(tmp_path, lines, 4, [], False))
    assert b.step(0) == outs[0]
    bad = b.step(1, fk.frame(1 + STEP_FRAMES, fk.rich_units(), False))
    assert bad == surrender_msg(b"")
    rec = b.end()["branch"]
    assert rec["valid"] is False and rec["invalid"]["reason"] == "digest" and rec["invalid"]["i"] == 1 and rec["prefix"] == {"obs": 2, "match": 1}
    b = Feed(ck, line_for(tmp_path, lines, 4, [], False))
    b.step(0)
    assert b.step(2) == surrender_msg(b"") and b.end()["branch"]["invalid"]["reason"] == "frame"


def test_bad_state_file_invalid_051_r6(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny(4))
    _, _, lines, _ = trunk(tmp_path, ck, 6, 2)
    cfg = line_for(tmp_path, lines, 2, [], False)
    cfg["line"]["state_sha256"] = "0" * 64
    b = Feed(ck, cfg)
    assert [b.step(k) for k in range(3)][2] == surrender_msg(b"")
    assert b.end()["branch"]["invalid"]["reason"] == "state"


def test_set_state_round_trip_and_restored_output_051_r4_051_ac2(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny(6))
    a, c, z = policy(ck), policy(ck), policy(ck)
    ga = [game(1), game(2)]
    for p in (a, c, z):
        for g in ga:
            p.start(g)
    for k in range(4):
        for p in (a, c, z):
            p.act(batch(ga, k))
    keep, other = a.state(1), c.state(2)
    c._reset_slot(c.sessions[1].slot)
    assert not all(c.state(1)[k].tobytes() == keep[k].tobytes() for k in keep)
    back = c.set_state(1, keep)
    assert all(back[k].tobytes() == keep[k].tobytes() for k in keep)
    assert all(c.state(2)[k].tobytes() == other[k].tobytes() for k in other)
    z._reset_slot(z.sessions[1].slot)
    for p in (a, c, z):
        p.act(batch(ga, 4))
    assert a.last["head_logp"].numpy().tobytes() == c.last["head_logp"].numpy().tobytes()
    assert a.last["head_logp"][0].numpy().tobytes() != z.last["head_logp"][0].numpy().tobytes()
    wrong = dict(keep)
    wrong["g"] = np.zeros((3,), np.float32)
    with pytest.raises(ValueError, match="051-R4"):
        c.set_state(1, wrong)


def test_branch_plan_load_checks_020_r22(tmp_path):
    text = ('name = "b"\nseeds = [11, 12]\nbranches = "l.jsonl"\nact_log = true\n[[matchup]]\nmap = "fighting_spirit"\ngames = 2\n'
            'p0 = { kind = "model", checkpoint = "c/ckpt-1", sample = "stochastic" }\np1 = { kind = "oss", name = "ZZZKBot", race = "zerg" }\n')
    (tmp_path / "p.toml").write_text(text, encoding="utf-8")
    plan = parse_plan(tomllib.loads(text))
    jobs = expand(plan, "")

    def lines(*rows):
        (tmp_path / "l.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def ln(seed, m="FightingSpirit", opp="oss:ZZZKBot"):
        return {"trunk": {"seed": seed, "map": m, "opponent": opp, "acts": {"p0": "/x"}}, "rules": [], "state": "/s", "state_sha256": "0" * 64, "horizon": 1,
                "i_t": 0}

    lines(ln(11))
    with pytest.raises(br.BranchError, match="1 lines for 2 games"):
        rb.BranchConfig.load(plan, tmp_path / "p.toml", tmp_path, jobs)
    for bad in (ln(13), ln(12, "CircuitBreaker"), ln(12, opp="oss:Iron")):
        lines(ln(11), bad)
        with pytest.raises(br.BranchError, match="differs from the plan game"):
            rb.BranchConfig.load(plan, tmp_path / "p.toml", tmp_path, jobs)
    lines(ln(11), ln(12))
    cfg = rb.BranchConfig.load(plan, tmp_path / "p.toml", tmp_path, jobs)
    d = json.loads(cfg.spec(jobs[1], 0))
    assert d["game"] == 2 and d["line"]["trunk"]["seed"] == 12 and d["verify_state"] is False and d["acts"].endswith("acts")
    assert json.loads(cfg.spec(jobs[1], 1)) == {"game": 2, "attempt": 0, "acts": d["acts"]}
    with pytest.raises(PlanError, match="verify_state"):
        parse_plan(tomllib.loads(text.replace('branches = "l.jsonl"', "verify_state = true")))


def test_scout_tracker_boundaries_050_r7_050_ac3():
    info = fk.game_info(starts=((10, 10), (80, 80)))
    t = ScoutTracker.for_game(info)

    def fr(n, scvs, extra=()):
        b = fk.Builder()
        for k in range(scvs):
            b.add(fk.SELF, "Terran_SCV", (12 + k, 12))
        b.add(fk.SELF, "Terran_SCV", (30, 30), flags=fk.CONSTRUCTING)
        for owner, name, tile in extra:
            b.add(owner, name, tile)
        return fk.frame(n, b)

    t.step(fr(1439, 2))
    assert t.record()["scv_min_1m"] is None
    t.step(fr(1440, 5, [(fk.ENEMY, "Zerg_Drone", (50, 50))]))
    t.step(fr(5760, 7, [(fk.ENEMY, "Zerg_Zergling", (50, 50)), (fk.ENEMY, "Zerg_Hatchery", (82, 82))]))
    t.step(fr(11519, 3, [(fk.SELF, "Terran_Bunker", (20, 20))]))
    r = t.record(fr(11520, 9))
    assert r["scv_min_1m"] == 3 and r["scv_4m"] == 7 and r["scv_8m"] == 9 and r["army_s"] == 240.0 and r["scout_main_s"] == 240.0
    assert r["bunker_s"] == 11519 / 24 and r["barracks_s"] is None and r["scout_types_4m"] == 1 and list(r) == list(rb_keys())
    assert held(r, None, 13000) == (False, True) and held(r, True, 5000) == (False, True) and held(r, False, 5000) == (False, False)


def rb_keys():
    from uranium.measure.scout import KEYS

    return KEYS


CK = "ck/run/ckpt-1"


def fake_job(root, per_cell=1):
    job = rb.init(root / "job", CK, "ZZZKBot", per_cell, 2, False)
    stage = rb.trunk_plan(job)
    return job, stage


def ledger(job, stage, games, results):
    si = job.eval_stages().index(f"{stage}/plan.toml")
    for name, rows in (("games", games), ("results", results)):
        p = job.dir / name / "h.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            for r in rows:
                hid = J.hostd_id(si, r["game_id"], 0)
                extra = {"hostd_id": hid, "stage": stage, "matchup": 0} if name == "games" else {}
                f.write(json.dumps({**r, "game_id": hid, **extra}) + "\n")


def fake_trunk(job, stage, sha="c" * 64, break_game=None):
    sd = job.dir / stage
    info = job.info(stage)
    bunker, marine = fk.action("Build_Bunker"), fk.action("Train_Marine")
    games, results = [], []
    for k, g in enumerate(info["games"], 1):
        hid = k
        games.append({"game_id": k, "hostd_id": hid, "seed": g["seed"], "outcome": "Finished", "opponent": "ZZZKBot@abc"})
        (sd / "replays").mkdir(parents=True, exist_ok=True)
        (sd / "replays" / f"g{k}.rep").write_bytes(b"rep%d" % g["n"])
        results.append({"game_id": hid, "player_index": 0, "policy": "model", "won": None, "end_frame": 11568, "reason": "TimeLimitDraw",
                        "model": {"scv_min_1m": 6, "scv_8m": 10}, "branch": None})
        lines = []
        for i, (fr, rules) in enumerate(((3300, ["b1-p1"]), (4100, ["b1-p2"]))):
            sid = f"g{k}-a0-o{i}"
            sha_s = br.write_state(sd / "states" / f"{sid}.state", {"g": np.full(3, k, np.float32)})
            if break_game == (k, "state") and i == 1:
                (sd / "states" / f"{sid}.state").write_bytes(b"x")
            tm = [0, bunker] + ([marine] if k % 2 else [])
            lines.append({"i": i, "frame": fr, "digest": "%016x" % (k * 10 + i), "act": br.act_json(act_msg(6)), "decision": {"action": 0, "units": [],
                          "rejected": False}, "forced": False, "state": sid, "state_sha256": sha_s, "snapshots": rules, "type_mask": tm,
                          "scalar": [1.0, 2.0], "policy_top": [[0, 0.9], [bunker, 0.1]]})
        end = {"end": {"obs": 2, "decisions": 2, "policy": "ckpt-1@cccc:stochastic", "checkpoint_sha256": sha, "git": "g",
                       "feature_schema": feat.SCHEMA_VERSION, "action_schema": feat.ACTION_SCHEMA_VERSION}}
        if break_game == (k, "acts"):
            end = None
        (sd / "acts").mkdir(parents=True, exist_ok=True)
        (sd / "acts" / f"g{k}-a0-p0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines + ([end] if end else [])), encoding="utf-8")
    ledger(job, stage, games, results)


def test_trunk_plan_cells_seed_block_051_r17(tmp_path, monkeypatch):
    monkeypatch.delenv("URANIUM_SHARED_DIR", raising=False)
    job, stage = fake_job(tmp_path, 3)
    info = job.info(stage)
    cells = {}
    for g in info["games"]:
        cells[(g["map"], g["start"])] = cells.get((g["map"], g["start"]), 0) + 1
        assert g["seed"] == rb.seed_of(g["n"], rb.seeds.load_ranges(rb.seeds.DEFAULT_TABLE)) and g["n"] < rb.SAMPLE_FIRST
    assert cells == {(m, s): 3 for m in rb.MAP_KEYS for s in rb.STARTS}
    plan = run.load_plan(job.dir / stage / "plan.toml")
    assert plan.games() == 12 and plan.act_log and plan.save_replay and plan.concede and plan.max_frames == 11568
    assert [m.map for m in plan.matchups] == list(rb.MAP_KEYS) and plan.all_seeds() == [g["seed"] for g in info["games"]]
    assert plan.snapshots == rb.B1_RULES and all(m.p1.kind == "oss" and m.p1.name == "ZZZKBot" for m in plan.matchups)
    other = rb.init(tmp_path / "j2", CK, "ZZZKBot", 3, 2, False)
    rb.trunk_plan(other)
    assert (other.dir / "trunk-s1/plan.toml").read_text(encoding="utf-8").replace("j2", "job") == (job.dir / stage / "plan.toml").read_text(encoding="utf-8")
    s = rb.init(tmp_path / "s", CK, "ZZZKBot", 10, 4, True)
    rb.trunk_plan(s)
    assert [g["n"] for g in s.info("trunk-s1")["games"]] == [991, 992]


def test_points_branch_plan_deterministic_and_checks_051_r10_051_ac1(tmp_path, monkeypatch):
    monkeypatch.delenv("URANIUM_SHARED_DIR", raising=False)
    job, stage = fake_job(tmp_path)
    fake_trunk(job, stage)
    shutil.copytree(job.dir, tmp_path / "copy")
    out1 = rb.branch_plan(job)
    lines = rb.jsonl(job.dir / out1 / rb.LINES)
    plan = run.load_plan(job.dir / out1 / "plan.toml")
    assert plan.games() == len(lines) and plan.all_seeds() == [x["trunk"]["seed"] for x in lines]
    assert [x["repeat"] for x in lines] == sorted(x["repeat"] for x in lines)
    dropped = job.info(out1)["dropped"]
    assert {d["alt"] for d in dropped} == {"force-Train_Marine"} and len(lines) == 2 * (8 * 4 - len(dropped))
    pts = rb.jsonl(job.dir / rb.POINTS)
    assert all(p["valid"] and p["selected"] for p in pts) and {p["rule"] for p in pts} == {"b1-p1", "b1-p2"}
    c = rb.Job.load(tmp_path / "copy")
    rb.branch_plan(c)
    for name in ("plan.toml", rb.LINES):
        assert (c.dir / out1 / name).read_bytes().replace(b"copy", b"job") == (job.dir / out1 / name).read_bytes()


@pytest.mark.parametrize("brk, why", [((1, "acts"), "act log"), ((2, "state"), "sha256 differs"), (None, "checkpoint_sha256")])
def test_points_refusals_051_r10(tmp_path, monkeypatch, brk, why):
    monkeypatch.delenv("URANIUM_SHARED_DIR", raising=False)
    job, stage = fake_job(tmp_path)
    fake_trunk(job, stage, break_game=brk)
    if brk is None:
        acts = job.dir / stage / "acts" / "g3-a0-p0.jsonl"
        acts.write_text(acts.read_text(encoding="utf-8").replace("c" * 64, "d" * 64), encoding="utf-8")
    r = rb.points(job)
    bad = [p for p in r["points"] if not p["valid"]]
    assert bad and all(why in p["skip_reason"] for p in bad)
    assert sum(r["shortage"].values()) == 1
    with pytest.raises(br.BranchError, match="short of trunks"):
        rb.branch_plan(job)
    nxt = rb.trunk_plan(job)
    assert nxt == "trunk-s2" and len(job.info(nxt)["games"]) == 1
    assert job.info(nxt)["games"][0]["n"] not in {g["n"] for g in job.info(stage)["games"]}


def test_opponent_select_order_ignored_051_ac5():
    a = bytes([3, 5, 0, 2, 0, 9, 0])
    b = bytes([3, 9, 0, 5, 0, 2, 0])
    assert rb.select_set(0x09, a) == rb.select_set(0x09, b) and rb.select_set(0x0A, a) == rb.select_set(0x0A, b)
    assert rb.select_set(0x63, bytes([2, 7, 0, 0, 0, 1, 0, 0, 0])) == bytes([2, 1, 0, 0, 0, 7, 0, 0, 0])
    assert rb.select_set(0x14, a) == a and rb.select_set(0x09, bytes([2, 5, 0, 2, 0])) != rb.select_set(0x09, bytes([2, 5, 0, 3, 0]))
    x = [(10, 9, rb.select_set(0x09, a)), (20, 20, b"\x01")]
    y = [(10, 9, rb.select_set(0x09, b)), (24, 20, b"\x01")]
    assert rb.first_diff(x, y) == 20


def fake_branch(job, stage, ours: dict):
    sd = job.dir / stage
    lines = rb.jsonl(sd / rb.LINES)
    games, results = [], []
    (sd / "acts").mkdir(parents=True, exist_ok=True)
    for k, ln in enumerate(lines, 1):
        games.append({"game_id": k, "hostd_id": k, "seed": ln["trunk"]["seed"], "outcome": "Finished", "opponent": ln["opponent_id"]})
        inv = ours.get(k)
        rec = {"valid": inv is None, "invalid": inv, "prefix": {"obs": ln["i_t"], "match": ln["i_t"] if inv is None else ln["i_t"] - 1},
               "restore_check": True, "state_check": None, "intervention": [], "samples": [], "dilution": None}
        results.append({"game_id": k, "player_index": 0, "policy": "model", "won": None, "end_frame": 2000, "reason": "TimeLimitDraw",
                        "model": {"scv_min_1m": 6}, "branch": rec})
        end = {"end": {"obs": 0, "policy": ln["policy"], "checkpoint_sha256": ln["checkpoint_sha256"], "git": "g"}}
        (sd / "acts" / f"g{k}-a0-p0.jsonl").write_text(json.dumps(end) + "\n", encoding="utf-8")
    ledger(job, stage, games, results)
    return lines


def test_prefix_validity_by_our_digests_only_amb_051_10_051_ac5(tmp_path, monkeypatch):
    monkeypatch.delenv("URANIUM_SHARED_DIR", raising=False)
    job, stage = fake_job(tmp_path)
    fake_trunk(job, stage)
    bstage = rb.branch_plan(job)
    ours = {3: {"reason": "digest", "side": "own", "frame": 4100}}
    lines = fake_branch(job, bstage, ours)

    def opp(trunk_rep, branch_rep, f_t):
        k = int(branch_rep.stem[1:])
        if k == 2:
            raise ValueError("bad replay")
        return {"source": "replay", "match": k != 1, "first_diff_frame": f_t - 100 if k == 1 else None}

    monkeypatch.setattr(rb, "opponent_prefix_replay", opp)
    res = rb.collect(job)
    rows = rb.jsonl(job.dir / rb.BRANCHES)
    assert len(rows) == len(lines) > 3 and res["valid"] == len(lines) - 1 and res["invalid"] == {"digest": 1}
    assert rows[0]["valid"] and rows[0]["prefix"]["opponent_match"] is False and rows[0]["prefix"]["opponent_first_diff_frame"] == lines[0]["f_t"] - 100
    assert rows[1]["valid"] and rows[1]["prefix"]["opponent_match"] is None and "bad replay" in rows[1]["prefix"]["opponent_detail"]
    assert not rows[2]["valid"] and rows[2]["invalid"] == ours[3] and rows[2]["prefix"]["match"] == rows[2]["prefix"]["obs"] - 1
    assert all(r["valid"] and r["prefix"]["opponent_match"] is True for r in rows[3:])


def capture(p) -> list:
    seen = []
    orig = p.forward

    def fwd(obs, state, temp, lengths=None):
        seen.append({k: getattr(obs, k).clone() for k in ("type_mask", "unit_cap", "loc_class_mask", "scalar", "entity_cat")})
        return orig(obs, state, temp, lengths)

    p.forward = fwd
    return seen


def test_restore_without_verify_and_narrow_only_051_r6_051_r7_051_ac1(tmp_path):
    ck = save_ckpt(tmp_path / "c", tiny(4))
    outs, _, lines, _ = trunk(tmp_path, ck, 8, 4)
    chosen = lines[4]["decision"]["action"]
    alt = [{"op": "force", "action": br.action_name(chosen), "from_s": 0, "to_s": 0}]
    b, plain = Feed(ck, line_for(tmp_path, lines, 4, alt, False)), Feed(ck, None)
    seen_b, seen_p = capture(b.p), capture(plain.p)
    got = [b.step(k) for k in range(8)]
    ref = [plain.step(k) for k in range(8)]
    rec = b.end()["branch"]
    assert rec["valid"] and rec["restored"] and rec["restore_check"] is True and rec["state_check"] is None
    assert rec["prefix"] == {"obs": 4, "match": 4} and rec["intervention"][0]["applied"] == 1 and rec["intervention"][0]["frame"] == lines[4]["frame"]
    assert got == outs == ref
    assert len(seen_b) == 4 and len(seen_p) == 8
    assert np.flatnonzero(seen_b[0]["type_mask"][0].numpy()).tolist() == [chosen] and seen_p[4]["type_mask"][0, chosen]
    assert seen_p[4]["type_mask"][0].sum() > 1
    for x, y in zip(seen_b, seen_p[4:]):
        for k in ("unit_cap", "loc_class_mask", "scalar", "entity_cat"):
            assert torch.equal(x[k], y[k]), k
    for x, y in zip(seen_b[1:], seen_p[5:]):
        assert torch.equal(x["type_mask"], y["type_mask"])


def test_stage_left_out_of_job_list_added_on_rerun_051_r17_020_r15(tmp_path, monkeypatch):
    monkeypatch.delenv("URANIUM_SHARED_DIR", raising=False)
    real = rb.Job.add_eval_stage

    def cut(self, stage):
        raise OSError("interrupted")

    job = rb.init(tmp_path / "job", CK, "ZZZKBot", 1, 2, False)
    monkeypatch.setattr(rb.Job, "add_eval_stage", cut)
    with pytest.raises(OSError):
        rb.trunk_plan(job)
    monkeypatch.setattr(rb.Job, "add_eval_stage", real)
    assert job.stages("trunk") == ["trunk-s1"] and job.eval_stages() == []
    assert rb.trunk_plan(job) == "trunk-s1" and job.eval_stages() == ["trunk-s1/plan.toml"]
    ref = rb.init(tmp_path / "ref", CK, "ZZZKBot", 1, 2, False)
    rb.trunk_plan(ref)
    assert (job.dir / rb.EVAL_FILE).read_bytes() == (ref.dir / rb.EVAL_FILE).read_bytes()
    fake_trunk(job, "trunk-s1")
    monkeypatch.setattr(rb.Job, "add_eval_stage", cut)
    with pytest.raises(OSError):
        rb.branch_plan(job)
    monkeypatch.setattr(rb.Job, "add_eval_stage", real)
    assert rb.branch_plan(job) == "branch-s1" and job.eval_stages() == ["trunk-s1/plan.toml", "branch-s1/plan.toml"]
    with pytest.raises(br.BranchError, match="already planned"):
        rb.branch_plan(job)
