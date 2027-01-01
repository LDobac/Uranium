import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from uranium.fsutil import torn_file
from uranium.hostd import game, server
from uranium.hostd.config import Config
from uranium.runner import agent as ag
from uranium.runner import plan as P
from uranium.runner import report, run

ROOT = Path(__file__).resolve().parents[2]

PLAN = """name = "oss-t"
seed_base = 500
save_replay = true

[[matchup]]
map = "both"
games = 6
p0 = { kind = "oss", name = "ub", race = "protoss" }
p1 = { kind = "oss", name = "zz", race = "zerg" }

[[matchup]]
map = "circuit_breaker"
games = 4
p0 = { kind = "oss", name = "zz", race = "zerg" }
p1 = { kind = "oss", name = "ub", race = "protoss" }
"""


def fake_game(delay: float):
    def play(cfg, platform, spec, stop):
        end = time.monotonic() + delay
        while time.monotonic() < end:
            if stop():
                return game.Result(spec.game_id, "Stopped")
            time.sleep(0.01)
        outcome = "Timeout" if spec.seed % 5 == 0 else "Finished"
        return game.Result(spec.game_id, outcome, "", [0, 0], 1, f"rep{spec.seed}".encode() if spec.save_replay and outcome == "Finished" else None)

    return play


def start_hostd(tmp_path: Path, delay: float, max_games: int = 2):
    cfg = Config(listen="127.0.0.1:0", bwapi_dir=tmp_path, bridge_lib=tmp_path, data_dir=tmp_path, maps_dir=tmp_path, max_games=max_games,
                 work_dir=tmp_path / "w", oss_bots_dir=None)
    h = server.Host(cfg, None, fake_game(delay))
    srv = server.listen("127.0.0.1:0")

    def accept():
        while True:
            try:
                sock, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=server.Connection(h, sock).serve, daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    return srv, f"127.0.0.1:{srv.getsockname()[1]}"


def final(out: Path) -> dict[int, dict]:
    recs = run.read_records(out / "games.jsonl")
    return {g: r for g, r in run.latest(recs).items() if run.is_final(r)}


def test_020_r23_plan_runs_records_and_summary(tmp_path):
    srv, addr = start_hostd(tmp_path, 0.02)
    pf = tmp_path / "p.toml"
    pf.write_text(PLAN, encoding="utf-8")
    out = tmp_path / "out"
    assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 0
    f = final(out)
    assert sorted(f) == list(range(1, 11))
    assert {r["seed"] for r in f.values()} == set(range(501, 511))
    assert f[5]["outcome"] == "Timeout" and f[1]["outcome"] == "Finished" and f[1]["p1_kind"] == "oss:zz" and f[1]["opponent"] == "zz@unknown"
    assert (out / "replays" / "g1.rep").read_bytes() == b"rep501" and not (out / "replays" / "g5.rep").exists()
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "| 0 | ub (protoss) | zz (zerg) `zz@unknown` | FightingSpirit | 3 |" in md and "no session" in md
    assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 0
    assert len(run.read_records(out / "games.jsonl")) == 10
    other = tmp_path / "q.toml"
    other.write_text(PLAN.replace("seed_base = 500", "seed_base = 7"), encoding="utf-8")
    with pytest.raises(run.RunError, match="another plan"):
        run.run_plan(other, out, [P.HostEntry(addr)], install_signals=False)
    srv.close()


T0_PLAN = """name = "t0-t"
seed_base = 700

[[matchup]]
map = "fighting_spirit"
games = 4
p0 = { kind = "t0", race = "terran", build = "terran_react" }
p1 = { kind = "oss", name = "zz", race = "zerg" }
"""


def bridge_game(skip_seed: int):
    from test_agent_server import _bridge

    def play(cfg, platform, spec, stop):
        out = {}
        for i, p in enumerate(spec.players):
            if p.kind == "bridge" and spec.seed != skip_seed:
                _bridge(p.agent_addr, spec.game_id, i, 3, out)
        return game.Result(spec.game_id, "Finished", "", [0, 0], 1, None)

    return play


class SpecTag:
    def __init__(self):
        from uranium.agent.policies import RandomPolicy

        self.inner = RandomPolicy(seed=1)
        self.specs = {}

    def start(self, g):
        self.specs[g.game_id] = g.spec
        self.inner.start(g)

    def act(self, batch):
        return self.inner.act(batch)

    def end(self, g, r):
        return {"policy": "tag", "t0_build": g.spec.build}


@pytest.mark.cpp
def test_020_r11_r4_t0_routes_and_bridge_never_connected(tmp_path, monkeypatch):
    from uranium.runner import agent as ag

    tag = SpecTag()
    real = ag.LocalAgent.__init__

    def init(self, listen, results, public=None, policies=None):
        real(self, "127.0.0.1:0", results, None, {"t0": tag})

    monkeypatch.setattr(ag.LocalAgent, "__init__", init)
    monkeypatch.setattr(ag, "SESSION_WAIT_S", 1.0)
    cfg = Config(listen="127.0.0.1:0", bwapi_dir=tmp_path, bridge_lib=tmp_path, data_dir=tmp_path, maps_dir=tmp_path, max_games=2,
                 work_dir=tmp_path / "w", oss_bots_dir=None)
    h = server.Host(cfg, None, bridge_game(702))
    srv = server.listen("127.0.0.1:0")

    def accept():
        while True:
            try:
                sock, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=server.Connection(h, sock).serve, daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    addr = f"127.0.0.1:{srv.getsockname()[1]}"
    pf = tmp_path / "p.toml"
    pf.write_text(T0_PLAN, encoding="utf-8")
    out = tmp_path / "out"
    assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 1
    f = final(out)
    assert sorted(f) == [1, 3, 4]
    recs = run.read_records(out / "games.jsonl")
    lost = [r for r in recs if r["game_id"] == 2]
    assert lost[0]["outcome"] == "Aborted" and lost[0]["detail"] == "bridge never connected (0 of 1 sessions)"
    assert {s.build for s in tag.specs.values()} == {"terran_react"} and {s.seed for s in tag.specs.values()} == {701, 703, 704}
    h.run_game = bridge_game(-1)
    assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 0
    again = [r for r in run.read_records(out / "games.jsonl") if r["game_id"] == 2]
    assert [r["hostd_id"] for r in again] == [2, 10_000_002] and again[-1]["outcome"] == "Finished"
    sessions = report.lines(out / "results.jsonl")
    assert sorted(s["game_id"] for s in sessions) == [1, 3, 4, 10_000_002]
    assert "| 4 |" in (out / "summary.md").read_text(encoding="utf-8")
    srv.close()


def test_020_r11_model_plans_need_inference(tmp_path):
    pf = tmp_path / "p.toml"
    pf.write_text(PLAN.replace('p0 = { kind = "oss", name = "ub", race = "protoss" }', 'p0 = { kind = "model", checkpoint = "x/ckpt-1" }'), encoding="utf-8")
    with pytest.raises(run.RunError, match="evaluation job"):
        run.run_plan(pf, tmp_path / "o", [], install_signals=False)


def test_020_r23_retry_outcomes_rerun():
    assert run.is_final({"outcome": "Finished"}) and run.is_final({"outcome": "Timeout"}) and run.is_final({"outcome": "Aborted", "detail": "crash"})
    assert not run.is_final({"outcome": "Stopped"})
    assert not run.is_final({"outcome": "Aborted", "detail": "hostd lost: eof"})
    assert not run.is_final({"outcome": "Aborted", "detail": "bridge never connected (1 of 2 sessions)"})


def test_020_ac9_kill_and_resume_equals_uninterrupted(tmp_path):
    srv, addr = start_hostd(tmp_path, 0.4)
    pf = tmp_path / "p.toml"
    pf.write_text(PLAN, encoding="utf-8")
    full, cut = tmp_path / "full", tmp_path / "cut"
    assert run.run_plan(pf, full, [P.HostEntry(addr)], install_signals=False) == 0
    env = {**os.environ, "URANIUM_ENV_FILE": os.devnull, "PYTHONPATH": str(ROOT / "python")}
    cmd = [sys.executable, "-m", "uranium", "run", "--plan", str(pf), "--out", str(cut), "--host", addr]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    end = time.monotonic() + 60
    while time.monotonic() < end and len(run.read_records(cut / "games.jsonl")) < 3:
        time.sleep(0.05)
    proc.kill()
    proc.wait(30)
    partial = final(cut)
    assert 0 < len(partial) < 10
    time.sleep(1.0)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    a, b = final(full), final(cut)
    assert sorted(a) == sorted(b) == list(range(1, 11))
    assert {g: (x["seed"], x["outcome"]) for g, x in a.items()} == {g: (x["seed"], x["outcome"]) for g, x in b.items()}
    for g, x in partial.items():
        assert b[g] == x
    recs = run.read_records(cut / "games.jsonl")
    assert len([x for x in recs if run.is_final(x)]) == 10
    pl = P.load_plan(pf)
    assert report.markdown(pl, report.summarize(pl, run.read_records(full / "games.jsonl"), [])) == \
        report.markdown(pl, report.summarize(pl, run.read_records(cut / "games.jsonl"), []))
    srv.close()


def test_020_r13_judge():
    win = lambda slot, w, f, reason="Elimination", idx=None: {"slot": slot, "winner": w, "end_frame": f, "reason": reason, "player_index": idx}
    assert report.judge([]).kind == "no_session"
    v = report.judge([win(0, 0, 9000), win(1, 1, 9100)])
    assert (v.kind, v.winner, v.disagree) == ("win", 1, True)
    v = report.judge([win(0, 0, 9000), win(1, 1, 9000)])
    assert v.winner == 0
    assert report.judge([win(0, 0, 9000, "Surrender"), win(1, 1, 9100, "Surrender")]).kind == "dropped"
    assert report.judge([win(0, 1, 9000, "Surrender"), win(1, 1, 9100, "Surrender")]).kind == "win"
    assert report.judge([win(0, None, 86400), win(1, None, 86400)]).kind == "draw"
    assert report.judge([win(0, 0, 100)]).kind == "suspect"
    assert report.wilson(0, 0) == (0.0, 100.0)
    lo, hi = report.wilson(50, 100)
    assert 40 < lo < 41 and 59 < hi < 60


def test_020_r13_summary_counts_sessions(tmp_path):
    pl = P.parse_plan({"name": "s", "matchup": [{"map": "fighting_spirit", "games": 3, "p0": {"kind": "oss", "name": "a", "race": "zerg"},
                                                  "p1": {"kind": "oss", "name": "b", "race": "zerg"}}]})
    games = [{"game_id": g, "matchup": 0, "map": "FightingSpirit", "outcome": "Finished", "opponent": "b@1"} for g in (1, 2, 3)]
    s = lambda g, slot, w, f, idx, reason="Elimination": {"game_id": g, "slot": slot, "winner": w, "end_frame": f, "reason": reason, "player_index": idx}
    sessions = [s(1, 0, 0, 5000, 0), s(1, 1, 0, 5000, 1), s(2, 0, 1, 6000, 0), s(2, 1, 0, 6100, 1), s(3, 0, 0, 7000, 0, "Surrender"),
                s(3, 1, 1, 7000, 1, "Surrender")]
    rows = report.summarize(pl, games, sessions)
    r = rows[(0, "FightingSpirit")]
    assert (r.p0, r.p1, r.dropped, r.disagree) == (2, 0, 1, 2)
    assert "| 0 | a (zerg) | b (zerg) `b@1` | FightingSpirit | 3 |" in report.markdown(pl, rows)


@pytest.mark.parametrize("bridge_index", [0, 1])
def test_020_r13_summary_counts_oss_wins(tmp_path, bridge_index):
    bridge = {"kind": "t0", "race": "terran"}
    oss = {"kind": "oss", "name": "zz", "race": "zerg"}
    sides = (bridge, oss) if bridge_index == 0 else (oss, bridge)
    pl = P.parse_plan({"name": "s", "matchup": [{"map": "fighting_spirit", "games": 4,
                                                "p0": sides[0], "p1": sides[1]}]})
    games = [
        {"game_id": gid, "matchup": 0, "map": "FightingSpirit", "outcome": outcome}
        for gid, outcome in enumerate(("Finished", "Finished", "Finished", "Timeout"), 1)
    ]
    sessions = [
        {"game_id": gid, "slot": slot, "winner": winner, "end_frame": 5000,
         "reason": reason, "player_index": bridge_index}
        for gid, (slot, winner, reason) in enumerate((
            (1, 0, "Surrender"), (0, 0, "Elimination"),
            (1, None, "TimeLimitDraw"), (0, 1, "Elimination"),
        ), 1)
    ]
    for name, records in (("games", games), ("results", sessions)):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8",
        )
    for g, session, winner in zip(games[:2], sessions[:2], (1 - bridge_index, bridge_index), strict=True):
        row, = report.summarize(pl, [g], [session]).values()
        assert (row.p0, row.p1, row.undecided) == (int(winner == 0), int(winner == 1), 0)
    md = report.write(tmp_path, pl)
    assert "| 4 | Finished 3, Timeout 1 | 1 | 1 | 1 | 33% [6, 79] | 0 |" in md


def test_020_r13_local_agent_waits_for_ended_sessions(tmp_path):
    a = ag.LocalAgent("127.0.0.1:0", tmp_path / "results.jsonl")
    try:
        threading.Timer(0.3, lambda: a.router.finished(5, {"game_id": 5})).start()
        t = time.monotonic()
        assert a.results(5, 1) == [] and 0.2 < time.monotonic() - t < 10 and a.router.results(5) == []
        assert a.results(6, 0) == []
    finally:
        a.close()


def t0_session(gid, won, **kw):
    react = kw.pop("react", None)
    keys = {"scv_min_1m": None, "bunker_s": None, "scv_8m": None, **{k: kw.pop(k) for k in ("scv_min_1m", "bunker_s", "scv_8m", "metrics_error") if k in kw}}
    return {"game_id": gid, "slot": 0, "won": won, "t0_build": "terran_react", "end_frame": 12_000, "scripted": {**keys, "react": react}, **kw}


def test_050_ac4_summary_t0_terran_sessions():
    react = lambda rule, expand, **rules: {"rush_rule": rule, "expand_s": expand, "rules_s": rules}
    games = [{"game_id": i, "matchup": m, "map": "fs", "outcome": "Finished"} for i, m in ((1, 0), (2, 0), (3, 1), (4, 1), (5, 2), (6, 2), (7, 3))]
    games.append({"game_id": 8, "matchup": 3, "map": "fs", "outcome": "Aborted"})
    sessions = [
        t0_session(1, True, scv_min_1m=9, bunker_s=150.0, scv_8m=18, react=react("pool_start", None, pool_start=130.0, army=200.0)),
        t0_session(2, False, scv_min_1m=4, bunker_s=230.0, scv_8m=15, react=react("army", 170.0, army=220.0)),
        {"game_id": 2, "slot": 1, "won": True, "t0_build": "zerg_rush"},
        t0_session(3, True, scv_min_1m=9, end_frame=10_000, react=react(None, 200.0)),
        t0_session(4, False, scv_min_1m=2, end_frame=8_000, react=react(None, None)),
        t0_session(5, False, scv_min_1m=8, bunker_s=200.0, scv_8m=10, react=react("one_base", None, one_base=190.0)),
        t0_session(6, False, scv_min_1m=8, bunker_s=180.0, scv_8m=7, react=react("one_base", None, one_base=190.0)),
        t0_session(7, True, metrics_error="x", end_frame=5_000, react=react("army", 100.0, army=90.0)),
        t0_session(8, True, scv_min_1m=9),
        t0_session(7, None, scv_min_1m=9, end_frame=None),
    ]
    md = report.t0_markdown(report.t0_terran(games, sessions))
    assert "| 0 | terran_react | fs | 2 | 1 | 1 | 2 | 1 | 1 | 1 | 1 / 2 / 2 / 2 (0) | 16 | army 1, pool_start 1 | 170 | 0 |" in md
    assert "| 1 | terran_react | fs | 2 | 1 | 1 | 0 | 0 | 0 | 1 | 1 / 1 / 1 / 2 (1) | - | none 2 | 200 | 0 |" in md
    assert "| 2 | terran_react | fs | 2 | 2 | 0 | 2 | 1 | 2 | 0 | 0 / 0 / 1 / 2 (0) | 8 | one_base 2 | - | 0 |" in md
    assert "| 3 | terran_react | fs | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 / 0 / 0 / 0 (0) | - | - | - | 1 |" in md
    assert report.t0_markdown(report.t0_terran(games, sessions[2:3])) == ""


def test_010_ac6_summary_counts_visibility_violations():
    pl = P.parse_plan({"name": "s", "matchup": [{"map": "fighting_spirit", "games": 2, "p0": {"kind": "t0", "race": "terran"},
                                                  "p1": {"kind": "t0", "race": "zerg"}}]})
    games = [{"game_id": g, "matchup": 0, "map": "fs", "outcome": "Finished"} for g in (1, 2)]
    s = lambda g, slot, **kw: {"game_id": g, "slot": slot, "winner": 0, "end_frame": 5000, "reason": "Elimination", "player_index": slot, **kw}
    row = lambda ss: report.markdown(pl, report.summarize(pl, games, ss)).splitlines()[4]
    assert row([s(1, 0, visibility_violations=0), s(1, 1, visibility_violations=2), s(2, 0, visibility_violations=1)]).endswith("| 3 |")
    assert row([s(1, 0, visibility_violations=0)]).endswith("| 0 |") and row([s(1, 0)]).endswith("| - |")


def test_020_r4_quarantine_rejection_runs_again_bad_spec_is_final():
    assert not run.is_final({"outcome": "Rejected", "detail": "configuration quarantined after 3 aborts: x"})
    assert run.is_final({"outcome": "Rejected", "detail": "bad game spec: map"})
    pl = P.parse_plan({"name": "s", "matchup": [{"map": "fighting_spirit", "games": 2, "p0": {"kind": "oss", "name": "a", "race": "zerg"},
                                                  "p1": {"kind": "oss", "name": "b", "race": "zerg"}}]})
    games = [{"game_id": 1, "matchup": 0, "map": "FightingSpirit", "outcome": "Rejected", "detail": "configuration quarantined after 3 aborts: x"},
             {"game_id": 2, "matchup": 0, "map": "FightingSpirit", "outcome": "Rejected", "detail": "bad game spec: map"}]
    assert "Rejected 1, Rejected-quarantine 1" in report.markdown(pl, report.summarize(pl, games, []))


def test_020_r11_agent_without_control_is_an_error(tmp_path):
    pf = tmp_path / "p.toml"
    pf.write_text(T0_PLAN, encoding="utf-8")
    with pytest.raises(run.RunError, match="--agent-control"):
        run.run_plan(pf, tmp_path / "o", [], {"addr": "127.0.0.1:1"}, install_signals=False)
    assert run.main(["--plan", str(pf), "--agent", "127.0.0.1:1", "--host", "127.0.0.1:1"]) == 2


def test_020_r4_remote_server_reports_started_sessions():
    import json as js

    from uranium.agent.control import handle
    from uranium.agent.policies import PolicySpec, Router

    class P:
        def start(self, g):
            pass

    r = Router({"t0": P()})
    from uranium.agent.server import Game

    r.start(Game(session=1, game_id=10_000_003, slot=0, mode=0, info=b"", player_index=0))
    ask = lambda pop: handle(r, js.dumps({"op": "sessions", "game_id": 10_000_003, "pop": pop}).encode())
    assert ask(False) == {"ok": True, "sessions": 1} and ask(True)["sessions"] == 1 and ask(True)["sessions"] == 0
    assert run.never_connected(0, 1) == "bridge never connected (0 of 1 sessions)" and run.never_connected(2, 2) is None


def test_020_r11_route_clears_stale_records_of_reused_hid():
    from uranium.agent.policies import PolicySpec, Router

    r = Router({"t0": object()})
    r.started[7] = 2
    r.finished(7, {"game_id": 7, "slot": 0, "policy": "stale"})
    r.finished(8, {"game_id": 8, "slot": 0})
    r.route(7, 0, PolicySpec())
    assert r.sessions(7, pop=False) == 0 and r.results(7, pop=False) == [] and len(r.results(8, pop=False)) == 1


def test_020_r11_old_inference_server_without_results_op_stops_run(tmp_path, monkeypatch):
    from uranium.agent import control as C
    from uranium.agent.policies import Router
    from uranium.runner import agent as ag

    real = C.handle

    def old(router, line):
        if json.loads(line).get("op") == "results":
            return {"ok": False, "error": "unknown op 'results'"}
        return real(router, line)

    monkeypatch.setattr(C, "handle", old)
    ctl = C.Control(Router({"t0": object()}), "127.0.0.1:0")
    pf = tmp_path / "p.toml"
    pf.write_text(T0_PLAN, encoding="utf-8")
    try:
        with pytest.raises(ag.OldServer, match="no session results op"):
            ag.RemoteAgent("127.0.0.1:1", ctl.addr)
        with pytest.raises(run.RunError, match="no session results op"):
            run.run_plan(pf, tmp_path / "o", [P.HostEntry("127.0.0.1:1")], {"addr": "127.0.0.1:1", "control": ctl.addr}, install_signals=False)
        assert run.main(["--plan", str(pf), "--out", str(tmp_path / "o2"), "--agent", "127.0.0.1:1", "--agent-control", ctl.addr,
                         "--host", "127.0.0.1:1"]) == 2
    finally:
        ctl.close()


class Sink:
    def __init__(self):
        self.rows = []

    def write(self, r):
        self.rows.append(r)


def test_020_r13_missing_session_results_counted_after_wait(monkeypatch):
    import types

    from uranium.runner import agent as ag

    monkeypatch.setattr(ag, "SESSION_WAIT_S", 0.3)
    held = {5: [{"game_id": 5, "slot": 0}]}
    polls = []

    class Agent:
        def connected(self, game_id, want):
            return 0

        def results(self, game_id, want):
            def fetch(pop):
                polls.append(pop)
                return held.pop(game_id, []) if pop else list(held.get(game_id, []))

            return ag.wait_results(fetch, want)

    sh = types.SimpleNamespace(agent=Agent(), results=Sink(), owned=lambda: True)
    t = time.monotonic()
    assert run.session_results(sh, sh.agent, 5, 1, 2) == 1
    assert time.monotonic() - t >= 0.3 and polls.count(False) > 1 and polls[-1] is True
    assert sh.results.rows == [{"game_id": 5, "slot": 0}] and 5 not in held
    held[6] = [{"game_id": 6, "slot": 0}]
    run.drop_sessions(sh, sh.agent, 6, 2)
    assert 6 not in held and sh.results.rows[-1] == {"game_id": 6, "slot": 0}
    assert run.session_results(types.SimpleNamespace(agent=Agent(), results=None), Agent(), 7, 3, 2) == 0
    pl = P.parse_plan({"name": "s", "matchup": [{"map": "fighting_spirit", "games": 1, "p0": {"kind": "t0", "race": "terran"},
                                                  "p1": {"kind": "oss", "name": "b", "race": "zerg"}}]})
    g = {"game_id": 1, "hostd_id": 5, "matchup": 0, "map": "FightingSpirit", "outcome": "Finished", "session_results_missing": 1}
    md = report.markdown(pl, report.summarize(pl, [g], sh.results.rows[:1]))
    assert "- session results missing: 1 " in md
    assert "session results missing" not in report.markdown(pl, report.summarize(pl, [{**g, "session_results_missing": 0}], sh.results.rows[:1]))


def test_020_r13_resumed_game_uses_only_latest_sessions_per_hid():
    from uranium.agent.policies import PolicySpec, Router

    pl = P.parse_plan({"name": "s", "matchup": [{"map": "fighting_spirit", "games": 3, "p0": {"kind": "t0", "race": "terran"},
                                                  "p1": {"kind": "t0", "race": "zerg"}}]})
    router = Router({"t0": object()})

    def s(g, slot, w):
        return {"game_id": g, "slot": slot, "winner": w, "end_frame": 5000, "reason": "Elimination", "player_index": slot}

    def attempt(g, *recs):
        router.route(g, 0, PolicySpec())
        router.route(g, 1, PolicySpec())
        time.sleep(0.002)
        for rec in recs:
            router.finished(g, rec)
        return list(recs)

    old1 = attempt(1, s(1, 0, 1), s(1, 1, 1))
    old3 = attempt(3, s(3, 1, 1))
    new1 = attempt(1, s(1, 1, 0), s(1, 0, 0))
    two = attempt(2, s(2, 0, 0), s(2, 1, 0))
    new3 = attempt(3, s(3, 0, 0), s(3, 1, 0))
    assert old1[0]["routed_ns"] == old1[1]["routed_ns"] < new1[0]["routed_ns"] == new1[1]["routed_ns"]
    sessions = old1 + old3 + two[:1] + new1 + new3 + two[1:]
    latest = report.latest_sessions(sessions)
    assert latest[1] == new1 and latest[2] == two and latest[3] == new3
    games = [{"game_id": g, "matchup": 0, "map": "FightingSpirit", "outcome": "Finished"} for g in (1, 2, 3)]
    r, = report.summarize(pl, games, sessions).values()
    assert (r.p0, r.p1, r.disagree) == (3, 0, 0)
    legacy = [{k: v for k, v in x.items() if k != "routed_ns"} for x in old1 + new1]
    assert report.latest_sessions(legacy)[1] == legacy


def test_020_r13_rejected_sessions_do_not_end_the_wait(monkeypatch):
    import types

    from uranium.runner import agent as ag

    monkeypatch.setattr(ag, "SESSION_WAIT_S", 0.3)
    rejected = {"game_id": 9, "slot": 1, "reason": "Rejected", "start_error": "Unrouted: no route"}
    failed = {"game_id": 9, "slot": 1, "reason": "Disconnected", "start_error": "ValueError: x"}
    real = {"game_id": 9, "slot": 0, "reason": "Elimination", "winner": 0}
    assert not ag.began(rejected) and not ag.began(failed) and ag.began(real)
    held = [rejected, failed]
    later = threading.Timer(0.1, lambda: held.append(real))

    class Agent:
        def results(self, game_id, want):
            return ag.wait_results(lambda pop: list(held), want)

    sh = types.SimpleNamespace(agent=Agent(), results=Sink(), owned=lambda: True)
    later.start()
    t = time.monotonic()
    assert run.session_results(sh, sh.agent, 9, 1, 1) == 0
    assert time.monotonic() - t < 0.3 and sh.results.rows == [rejected, failed, real]
    held.remove(real)
    sh.results.rows.clear()
    assert run.session_results(sh, sh.agent, 9, 1, 1) == 1 and sh.results.rows == [rejected, failed]


@pytest.mark.cpp
def test_020_r11_r13_remote_server_session_results_in_run_output(tmp_path, monkeypatch):
    from uranium.agent import server as sv
    from uranium.agent.control import Control
    from uranium.agent.policies import Router
    from uranium.runner import agent as ag

    monkeypatch.setattr(ag, "SESSION_WAIT_S", 5.0)
    router = Router({"t0": SpecTag()}, require_route=True)
    router.started[1] = 2
    router.finished(1, {"game_id": 1, "slot": 0, "player_index": 0, "policy": "stale", "winner": 1, "end_frame": 9999})
    ctl = Control(router, "127.0.0.1:0")
    s = sv.Server()
    agent_addr = s.listen("127.0.0.1:0")
    serve = sv.Serve(s, router)
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            serve.step(100)

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    cfg = Config(listen="127.0.0.1:0", bwapi_dir=tmp_path, bridge_lib=tmp_path, data_dir=tmp_path, maps_dir=tmp_path, max_games=2,
                 work_dir=tmp_path / "w", oss_bots_dir=None)
    h = server.Host(cfg, None, bridge_game(-1))
    srv = server.listen("127.0.0.1:0")

    def accept():
        while True:
            try:
                sock, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=server.Connection(h, sock).serve, daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    pf = tmp_path / "p.toml"
    pf.write_text(T0_PLAN, encoding="utf-8")
    out = tmp_path / "out"
    try:
        assert run.run_plan(pf, out, [P.HostEntry(f"127.0.0.1:{srv.getsockname()[1]}")], {"addr": agent_addr, "control": ctl.addr},
                            install_signals=False) == 0
    finally:
        stop.set()
        th.join()
        s.close()
        ctl.close()
        srv.close()
    sessions = report.lines(out / "results.jsonl")
    assert sorted(x["game_id"] for x in sessions) == [1, 2, 3, 4] and all(x["policy"] == "tag" for x in sessions)
    rows = report.summarize(P.load_plan(pf), run.read_records(out / "games.jsonl"), sessions)
    assert sum(r.games for r in rows.values()) == 4 and sum(r.no_session for r in rows.values()) == 0
    assert dict(router.ended) == {}


LIMIT_PLAN = """name = "limit"
seed_base = 900
bot_host_games = { big = 1 }

[[matchup]]
map = "both"
games = 5
p0 = { kind = "oss", name = "ub", race = "protoss" }
p1 = { kind = "oss", name = "big", race = "zerg" }

[[matchup]]
map = "both"
games = 7
p0 = { kind = "oss", name = "ub", race = "protoss" }
p1 = { kind = "oss", name = "zz", race = "zerg" }
"""


def counting_game(delay: float, log: list, stop_after: int | None = None, hit: threading.Event | None = None):
    lock = threading.Lock()
    live: dict[int, bool] = {}

    def play(cfg, platform, spec, stop):
        big = any(p.bot == "big" for p in spec.players)
        with lock:
            live[spec.game_id] = big
            log.append((spec.game_id % run.ATTEMPT_STRIDE, big, sum(live.values()), len(live)))
            if stop_after is not None and len(log) >= stop_after:
                hit.set()
        end = time.monotonic() + delay
        res = "Finished"
        while time.monotonic() < end:
            if stop():
                res = "Stopped"
                break
            time.sleep(0.005)
        with lock:
            live.pop(spec.game_id)
        return game.Result(spec.game_id, res, "", [0, 0], 1, None)

    return play


def limit_hostd(tmp_path: Path, monkeypatch, play, max_games: int = 3):
    monkeypatch.setattr(sys.modules[__name__], "fake_game", lambda delay: play)
    return start_hostd(tmp_path, 0.0, max_games)


def test_020_r15_bot_limit_fills_other_slots_and_finishes_every_game(tmp_path, monkeypatch):
    seen: list = []
    srv, addr = limit_hostd(tmp_path, monkeypatch, counting_game(0.05, seen))
    pf = tmp_path / "p.toml"
    pf.write_text(LIMIT_PLAN, encoding="utf-8")
    assert run.run_plan(pf, tmp_path / "out", [P.HostEntry(addr)], install_signals=False) == 0
    f = final(tmp_path / "out")
    assert {g: r["seed"] for g, r in f.items()} == {n: 900 + n for n in range(1, 13)}
    assert max(b for _, _, b, _ in seen) == 1, "at most one game of the limited bot"
    assert max(n for _, _, _, n in seen) == 3, "the other slots play the next bots"
    assert sorted(g for g, *_ in seen) == list(range(1, 13))
    srv.close()


def test_020_r23_bot_limit_and_order_hold_after_a_stop(tmp_path, monkeypatch):
    seen: list = []
    hit = threading.Event()
    srv, addr = limit_hostd(tmp_path, monkeypatch, counting_game(0.05, seen, 6, hit))
    pf, out = tmp_path / "p.toml", tmp_path / "out"
    pf.write_text(LIMIT_PLAN, encoding="utf-8")
    run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False, stop=hit)
    kept = {g: r for g, r in final(out).items()}
    assert 0 < len(kept) < 12
    n = len(seen)
    assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 0
    f = final(out)
    assert sorted(f) == list(range(1, 13)) and all(f[g] == r for g, r in kept.items())
    again = [g for g, *_ in seen[n:]]
    assert sorted(again) == sorted(set(range(1, 13)) - set(kept)), "no finished game is played again"
    assert max(b for _, _, b, _ in seen) == 1
    srv.close()


def test_020_r23_resume_keeps_the_start_order(tmp_path, monkeypatch):
    seen: list = []
    hit = threading.Event()
    srv, addr = limit_hostd(tmp_path, monkeypatch, counting_game(0.02, seen, 5, hit), 1)
    pf, out = tmp_path / "p.toml", tmp_path / "out"
    pf.write_text(LIMIT_PLAN, encoding="utf-8")
    run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False, stop=hit)
    kept, n = set(final(out)), len(seen)
    assert 0 < len(kept) < 12
    assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 0
    order = P.start_order(P.load_plan(pf))
    assert [g for g, *_ in seen[:n]] == order[:n]
    assert [g for g, *_ in seen[n:]] == [g for g in order if g not in kept]
    srv.close()


def test_020_r15_queue_counts_per_host_and_frees_on_requeue():
    pl = P.parse_plan({"name": "q", "bot_host_games": {"big": 1}, "matchup": [
        {"map": "both", "games": 3, "p0": {"kind": "oss", "name": "ub", "race": "zerg"}, "p1": {"kind": "oss", "name": "big", "race": "zerg"}}]})
    q = run.Queue(P.expand(pl, ""), pl.bot_host_games)
    a, b = q.next("A"), q.next("B")
    assert (a.spec.game_id, b.spec.game_id) == (1, 2)
    got: list = []
    t = threading.Thread(target=lambda: got.append(q.next("A")), daemon=True)
    t.start()
    t.join(0.4)
    assert t.is_alive(), "waits instead of leaving the slot"
    q.release(b)
    t.join(0.4)
    assert t.is_alive(), "a free place on another host does not count"
    q.requeue(a)
    t.join(5)
    assert got[0].spec.game_id == 1 and q.left() == 1
    waiting = threading.Thread(target=lambda: got.append(q.next("A")), daemon=True)
    waiting.start()
    q.stopping.set()
    waiting.join(5)
    assert got[1] is None


class StuckHostd:
    def __init__(self, tmp_path: Path, play, at: str | None = None, max_games: int = 1, pause: float = 60):
        self.gate = threading.Event()
        self.conns = []
        cfg = Config(listen="127.0.0.1:0", bwapi_dir=tmp_path, bridge_lib=tmp_path, data_dir=tmp_path, maps_dir=tmp_path, max_games=max_games,
                     work_dir=tmp_path / "w", oss_bots_dir=None)
        host, me = server.Host(cfg, None, play), self

        class Conn(server.Connection):
            began = False

            def handle(self, m):
                if m.kind == at:
                    me.gate.wait(pause)
                return super().handle(m)

            def send(self, m):
                if at == "mute" and m.kind == "finished":
                    return
                if at == "game" and self.began:
                    me.gate.wait(60)
                self.began |= m.kind == "started"
                super().send(m)

        self.srv = server.listen("127.0.0.1:0")
        self.addr = f"127.0.0.1:{self.srv.getsockname()[1]}"

        def accept():
            while True:
                try:
                    sock, _ = self.srv.accept()
                except OSError:
                    return
                c = Conn(host, sock)
                self.conns.append(threading.Thread(target=c.serve, daemon=True))
                self.conns[-1].start()

        threading.Thread(target=accept, daemon=True).start()

    def close(self):
        self.gate.set()
        self.srv.close()


def short_waits(monkeypatch):
    monkeypatch.setattr(run, "CONNECT_TIMEOUT_S", 1.0)
    monkeypatch.setattr(run, "HOSTD_PING_S", 0.1, raising=False)
    monkeypatch.setattr(run, "HOSTD_SILENT_S", 0.6, raising=False)


def within(seconds: float, fn):
    got = []
    t = threading.Thread(target=lambda: got.append(fn()), daemon=True)
    t.start()
    t.join(seconds)
    assert got, f"still waiting after {seconds} s"
    return got[0]


def small_plan(tmp_path: Path, games: int, head: str = "") -> Path:
    pf = tmp_path / "small.toml"
    pf.write_text(PLAN.split("[[matchup]]")[0] + head + "\n[[matchup]]" + PLAN.split("[[matchup]]")[1].replace("games = 6", f"games = {games}"), encoding="utf-8")
    return pf


def test_020_r23_hostd_that_never_answers_the_handshake_is_skipped(tmp_path, monkeypatch):
    short_waits(monkeypatch)
    bad = StuckHostd(tmp_path / "a", fake_game(0.01), "hello")
    srv, good = start_hostd(tmp_path / "b", 0.01)
    try:
        hosts = [P.HostEntry(bad.addr), P.HostEntry(good)]
        assert within(30, lambda: run.run_plan(small_plan(tmp_path, 4), tmp_path / "out", hosts, install_signals=False)) == 0
        assert {r["host"] for r in final(tmp_path / "out").values()} == {good}
    finally:
        bad.close()
        srv.close()


@pytest.mark.parametrize("at, said", [("start_game", "hostd lost: timed out"), ("game", "hostd lost: no answer for 0.6 s"),
                                      ("mute", "hostd lost: no game result 0.6 s after its wall clock limit of 1 s")])
def test_020_r15_r23_silent_hostd_game_is_lost_and_played_again_with_its_seed(tmp_path, monkeypatch, at, said):
    short_waits(monkeypatch)
    bad = StuckHostd(tmp_path / "a", fake_game(0.01), at)
    srv, good = start_hostd(tmp_path / "b", 0.01)
    pf, out = small_plan(tmp_path, 3, "wall_timeout_s = 1\n"), tmp_path / "out"
    try:
        assert within(30, lambda: run.run_plan(pf, out, [P.HostEntry(bad.addr)], install_signals=False)) == 1
        first = run.read_records(out / "games.jsonl")
        assert [(r["outcome"], r["detail"]) for r in first] == [("Aborted", said)] and not run.is_final(first[0])
        bad.gate.set()
        assert within(30, lambda: run.run_plan(pf, out, [P.HostEntry(good)], install_signals=False)) == 0
        recs = run.read_records(out / "games.jsonl")
        again = [r for r in recs if r["game_id"] == first[0]["game_id"]]
        assert [r["seed"] for r in again] == [first[0]["seed"]] * 2 and [r["hostd_id"] // run.ATTEMPT_STRIDE for r in again] == [0, 1]
        assert sorted(r["seed"] for r in recs if run.is_final(r)) == [501, 502, 503]
    finally:
        bad.close()
        srv.close()


@pytest.mark.parametrize("at", ["list_capabilities", "start_game"])
def test_020_r3_hostd_that_answers_after_the_connect_limit_keeps_its_games(tmp_path, monkeypatch, at):
    monkeypatch.setattr(run, "CONNECT_TIMEOUT_S", 0.5)
    slow = StuckHostd(tmp_path / "a", fake_game(0.01), at, pause=1.5)
    try:
        assert within(60, lambda: run.run_plan(small_plan(tmp_path, 3), tmp_path / "out", [P.HostEntry(slow.addr)], install_signals=False)) == 0
        recs = run.read_records(tmp_path / "out" / "games.jsonl")
        assert [(r["outcome"], r["hostd_id"]) for r in recs] == [("Finished", n) for n in (1, 2, 3)]
    finally:
        slow.close()


def test_020_r3_long_games_on_a_live_hostd_are_not_cut(tmp_path, monkeypatch):
    short_waits(monkeypatch)
    srv, addr = start_hostd(tmp_path, 1.5, max_games=1)
    try:
        assert within(60, lambda: run.run_plan(small_plan(tmp_path, 3), tmp_path / "out", [P.HostEntry(addr)], install_signals=False)) == 0
        assert [r["outcome"] for r in run.read_records(tmp_path / "out" / "games.jsonl")] == ["Finished"] * 3
    finally:
        srv.close()


def test_020_r1_late_status_answer_is_not_read_as_the_next_start_answer(tmp_path, monkeypatch):
    srv, addr = start_hostd(tmp_path, 0.01, max_games=1)
    real = run.HostConn.wait_finished

    def wait(self, *a):
        m = real(self, *a)
        self.send(run.Message("status"))
        return m

    monkeypatch.setattr(run.HostConn, "wait_finished", wait)
    try:
        assert within(30, lambda: run.run_plan(small_plan(tmp_path, 3), tmp_path / "out", [P.HostEntry(addr)], install_signals=False)) == 0
        assert len(run.read_records(tmp_path / "out" / "games.jsonl")) == 3
    finally:
        srv.close()


@pytest.mark.cpp
def test_020_r23_late_result_of_a_lost_try_is_not_counted(tmp_path, monkeypatch):
    from test_agent_server import _bridge

    from uranium.runner import agent as ag

    short_waits(monkeypatch)
    real = ag.LocalAgent.__init__
    monkeypatch.setattr(ag.LocalAgent, "__init__", lambda self, listen, results, public=None, policies=None:
                        real(self, "127.0.0.1:0", results, None, {"t0": SpecTag()}))
    out = tmp_path / "out"
    late = threading.Event()
    wait_for = {"lost": True}

    def bridge(spec):
        _bridge(spec.players[0].agent_addr, spec.game_id, 0, 3, {})
        return game.Result(spec.game_id, "Finished", "", [0, 0], 1, f"rep{spec.game_id}".encode())

    def old_play(cfg, platform, spec, stop):
        bad.gate.wait(60)
        r = bridge(spec)
        late.set()
        return r

    def good_play(cfg, platform, spec, stop):
        end = time.monotonic() + 30
        while wait_for["lost"] and time.monotonic() < end and not any("hostd lost" in (r["detail"] or "") for r in run.read_records(out / "games.jsonl")):
            time.sleep(0.02)
        bad.gate.set()
        late.wait(30)
        return bridge(spec)

    bad = StuckHostd(tmp_path / "a", old_play, "game")
    good = StuckHostd(tmp_path / "b", good_play)
    pf = tmp_path / "p.toml"
    pf.write_text(T0_PLAN.replace("games = 4", "games = 2").replace("seed_base = 700", "seed_base = 700\nsave_replay = true"), encoding="utf-8")
    try:
        assert within(60, lambda: run.run_plan(pf, out, [P.HostEntry(bad.addr), P.HostEntry(good.addr)], install_signals=False)) == 1
        lost = next(r for r in run.read_records(out / "games.jsonl") if r["outcome"] == "Aborted")
        n = lost["game_id"]
        assert late.is_set() and n in [s["game_id"] for s in report.lines(out / "results.jsonl")], "the lost try did end and report its session"
        assert sorted(final(out)) == [3 - n] and not (out / "replays" / f"g{n}.rep").exists()
        wait_for["lost"] = False
        assert within(60, lambda: run.run_plan(pf, out, [P.HostEntry(good.addr)], install_signals=False)) == 0
        recs = run.read_records(out / "games.jsonl")
        assert sorted(r["game_id"] for r in recs if run.is_final(r)) == [1, 2] and len(recs) == 3
        assert (out / "replays" / f"g{n}.rep").read_bytes() == f"rep{run.hostd_id(n, 1)}".encode()
        pl = P.load_plan(pf)
        row, = report.summarize(pl, recs, report.lines(out / "results.jsonl")).values()
        assert row.games == 2 and len(row.minutes) == 2 and row.disagree == 0
    finally:
        bad.close()
        good.close()


def folder_game(seen: list):
    def play(cfg, platform, spec, stop):
        work = cfg.work_dir / f"g{spec.game_id}"
        work.mkdir(parents=True)
        (work / "launcher.log").write_text(f"seed {spec.seed}", encoding="utf-8")
        seen.append(spec.game_id)
        return game.Result(spec.game_id, "Finished", "", [0, 0], 1, None)

    return play


def cut_last_line(path: Path, keep) -> tuple[bytes, bytes]:
    data = path.read_bytes()
    start = data[:-1].rfind(b"\n") + 1
    n = keep(len(data) - start)
    path.write_bytes(data[:start + n])
    return data[:start], data[start:start + n]


@pytest.mark.parametrize("keep", [lambda n: 1, lambda n: n // 2, lambda n: n - 2], ids=["first-byte", "middle", "last-brace"])
def test_020_r23_game_whose_record_was_cut_is_played_again_beside_its_old_logs(tmp_path, monkeypatch, keep):
    from uranium.shard.teacher import last_lines

    seen: list = []
    srv, addr = limit_hostd(tmp_path, monkeypatch, folder_game(seen), 1)
    pf, out, games = small_plan(tmp_path, 4), tmp_path / "out", tmp_path / "out" / "games.jsonl"
    assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 0
    want = {g: (r["seed"], r["outcome"]) for g, r in final(out).items()}
    fragments = b""
    for again in (1, 2):
        last = run.read_records(games)[-1]["game_id"]
        old = {p: p.read_bytes() for p in (tmp_path / "w").glob("g*/launcher.log")}
        n = len(seen)
        whole, part = cut_last_line(games, keep)
        fragments += part + b"\n"
        assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 0
        assert seen[n:] == [run.hostd_id(last, again)], "only the cut game, under a new number"
        assert len(set(seen)) == len(seen) and all(p.read_bytes() == b for p, b in old.items())
        assert games.read_bytes().startswith(whole) and torn_file(games).read_bytes() == fragments
        assert {g: (r["seed"], r["outcome"]) for g, r in final(out).items()} == want
        assert {g: (r["seed"], r["outcome"]) for g, r in last_lines(games, False).items()} == want
    srv.close()


def test_020_r23_record_that_lost_only_its_newline_is_not_played_again(tmp_path, monkeypatch):
    seen: list = []
    srv, addr = limit_hostd(tmp_path, monkeypatch, folder_game(seen), 1)
    pf, out, games = small_plan(tmp_path, 3), tmp_path / "out", tmp_path / "out" / "games.jsonl"
    assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 0
    data = games.read_bytes()
    games.write_bytes(data[:-1])
    assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 0
    assert games.read_bytes() == data and len(seen) == 3 and not torn_file(games).exists()
    srv.close()


def test_020_r23_cut_session_result_moves_the_next_games_to_new_numbers(tmp_path, monkeypatch):
    seen: list = []
    srv, addr = limit_hostd(tmp_path, monkeypatch, folder_game(seen), 1)
    pf, out, games = small_plan(tmp_path, 2), tmp_path / "out", tmp_path / "out" / "games.jsonl"
    assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 0
    last = run.read_records(games)[-1]["game_id"]
    data = games.read_bytes()
    games.write_bytes(data[:data[:-1].rfind(b"\n") + 1])
    (out / "results.jsonl").write_bytes(b'{"game_id": ')
    assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False) == 0
    assert seen[2:] == [run.hostd_id(last, 1)] and torn_file(out / "results.jsonl").read_bytes() == b'{"game_id": \n'
    assert (out / "results.jsonl").read_bytes() == b""
    srv.close()
