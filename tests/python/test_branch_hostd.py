import json
import os
import socket

import pytest

from test_agent_model import save_ckpt, tiny
from uranium.agent import branch as br
from uranium.runner import branch as rb
from uranium.runner import evalworker as W
from uranium.runner import run
from uranium.runner.plan import HostEntry
from uranium.storage.config import StorageConfig
from uranium.storage.stop import StopState

HOSTD_KEY = "URANIUM_TEST_HOSTD"
HOSTD = os.environ.get(HOSTD_KEY, "")

pytestmark = [pytest.mark.cpp, pytest.mark.skipif(not HOSTD, reason=f"needs a hostd on this machine: set {HOSTD_KEY}=<addr> (051-AC3)")]

OPPONENTS = ({"kind": "t0", "race": "zerg", "build": "zerg_rush"}, {"kind": "oss", "name": "zzzkbot", "race": "zerg"})


def free_addr() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{s.getsockname()[1]}"


def toml_side(d: dict) -> str:
    return "{ " + ", ".join(f"{k} = {json.dumps(v)}" for k, v in d.items()) + " }"


def run_once(plan_text: str, out, agent: dict) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.toml").write_text(plan_text, encoding="utf-8")
    assert run.run_plan(out / "plan.toml", out, [HostEntry(HOSTD)], agent, install_signals=False) == 0
    return rb.jsonl(out / "games.jsonl")


def compare_logs(out, a: int, b: int, players: list[int], replay: bool, other=None) -> None:
    out_b = other or out
    for p in players:
        la, ea = br.read_act_log(out / "acts" / br.act_log_name(a, 0, p))
        lb, eb = br.read_act_log(out_b / "acts" / br.act_log_name(b, 0, p))
        assert len(la) == len(lb) and ea["end_frame"] == eb["end_frame"]
        assert [(x["frame"], x["digest"], x["act"]) for x in la] == [(y["frame"], y["digest"], y["act"]) for y in lb]
    if replay:
        assert rb.replay_cmds(out / "replays" / f"g{a}.rep") == rb.replay_cmds(out_b / "replays" / f"g{b}.rep")


ZZZ_OURS = "ZZZKBot commands part from frame 3265; our digests part in 15 of 140 same-seed pairs (Linux host, 2026-12-15): AMB-051-10"


@pytest.mark.parametrize("opp, players, replay", [(OPPONENTS[0], [0, 1], True),
                                                  pytest.param(OPPONENTS[1], [0], False, marks=pytest.mark.xfail(strict=False, reason=ZZZ_OURS))])
def test_t0_same_seed_games_match_051_ac3_051_r2_amb_051_10(tmp_path, opp, players, replay):
    seed = rb.seed_of(rb.SAMPLE_FIRST + 9, rb.seeds.load_ranges(rb.seeds.DEFAULT_TABLE))
    parts = ['name = "branch-ac3-t0"', "save_replay = true", "act_log = true", "max_frames = 6000", f"seeds = [{seed}, {seed}]", "",
             "[[matchup]]", 'map = "fighting_spirit"', "games = 2", 'p0 = { kind = "t0", race = "terran" }', f"p1 = {toml_side(opp)}"]
    out = tmp_path / "t0"
    games = run_once("\n".join(parts) + "\n", out, {"listen": free_addr()})
    assert [g["outcome"] for g in games] == ["Finished"] * 2
    compare_logs(out, 1, 2, players, replay)


@pytest.mark.host_env
def test_t0_same_through_model_server_and_builtin_020_r15(tmp_path):
    ck = str(save_ckpt(tmp_path / "ck" / "ckpt-1", tiny(4)).resolve())
    seed = rb.seed_of(rb.SAMPLE_FIRST + 8, rb.seeds.load_ranges(rb.seeds.DEFAULT_TABLE))
    parts = ['name = "t0-via-servers"', "save_replay = true", "act_log = true", "max_frames = 6000", f"seeds = [{seed}]", "",
             "[[matchup]]", 'map = "fighting_spirit"', "games = 1", 'p0 = { kind = "t0", race = "terran" }',
             f"p1 = {toml_side(OPPONENTS[0])}"]
    text = "\n".join(parts) + "\n"
    builtin = tmp_path / "builtin"
    assert [g["outcome"] for g in run_once(text, builtin, {"listen": free_addr()})] == ["Finished"]
    addr = free_addr()
    inf = W.start_infer(ck, addr, addr, "cpu", 7, tmp_path / "infer.log", 1)
    try:
        assert inf.warmup["shapes"] > 0
        served = tmp_path / "served"
        assert [g["outcome"] for g in run_once(text, served, {"addr": inf.addr, "control": inf.server.control})] == ["Finished"]
    finally:
        inf.close()
    compare_logs(builtin, 1, 1, [0, 1], True, other=served)


def play_job(tmp_path, job) -> None:
    cfg = StorageConfig(tmp_path / "share", tmp_path / "cache", "h", heartbeat_every=0.5, stale_after=600.0)
    w = W.EvalWorker(job.dir, cfg, 0, "cpu", None, StopState(), tick=0.2, every=2.0, infer={"listen": free_addr()})
    try:
        while w.wait_lease() == "lease":
            assert w.dispatch() == "done"
    finally:
        w.close()


@pytest.mark.host_env
def test_model_trunk_forced_branch_prefix_eval_job_051_ac3_051_ac5_051_r14(tmp_path, monkeypatch):
    monkeypatch.delenv("URANIUM_SHARED_DIR", raising=False)
    (tmp_path / "share").mkdir()
    ck = str(save_ckpt(tmp_path / "ck" / "ckpt-1", tiny(4)).resolve())
    hosts = tmp_path / "hosts.toml"
    hosts.write_text(f'[[host]]\naddr = "{HOSTD}"\n', encoding="utf-8")
    job = rb.init(tmp_path / "job", ck, "zzzkbot", 1, 1, True, hosts)
    job.cfg.update(horizon=2400, rules=[{"name": "p1", "from_frame": 480, "to_frame": 1440},
                                        {"name": "p2", "from_frame": 720, "to_frame": 1440, "after_rule": "p1", "after_s": 10}],
                   alts=[{"name": "none", "rules": []}, {"name": "force-NoOp", "rules": [{"op": "force", "action": "NoOp", "from_s": 0, "to_s": 0}]}])
    (job.dir / rb.JOB_FILE).write_text(json.dumps(job.cfg), encoding="utf-8")
    rb.trunk_plan(job)
    play_job(tmp_path, job)
    pts = rb.points(job)["points"]
    assert len(pts) == 4 and all(p["valid"] for p in pts), [p.get("skip_reason") for p in pts]
    rb.branch_plan(job, verify_first=1)
    play_job(tmp_path, job)
    res = rb.collect(job)
    rows = rb.jsonl(job.dir / rb.BRANCHES)
    assert res["games"] == 8 and res["valid"] == 8, [r["invalid"] for r in rows]
    for r in rows:
        assert r["prefix"]["obs"] == r["prefix"]["match"] > 0 and r["prefix"]["opponent_match"] is True
        assert r["restore_check"] is True and r["checkpoint_sha256"] and r["game"]["attempt"] == 0
        assert r["game"]["backend"] == "cpu" and r["game"]["precision"] == "f32" and r["game"]["infer_seed"]
    assert all(g["infer_warmup_s"] >= 0 for st in ("trunk-s1", "branch-s1") for g in rb.jsonl(job.dir / st / "games.jsonl"))
    assert rows[0]["state_check"]["max_diff"] < 1e-3 and all(r["state_check"] is None for r in rows[1:])
