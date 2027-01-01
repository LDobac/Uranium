import json
import threading

import numpy as np
import pytest

from uranium import proto
from uranium import transport as tr
from uranium.agent import server as sv
from uranium.agent import sessionlog as sl
from uranium.agent.policies import PolicySpec, RandomPolicy, Router, act_msg
from uranium.agent.recorder import Recorder
from uranium.measure.scout import KEYS
from uranium.measure.session import SessionMetrics

pytestmark = pytest.mark.cpp

EXTRA = {"commands", "failed_commands", "failed_commands_by", "unit_rejections", "unit_rejections_by", "visibility_violations", "final_frame"}


def event(kind: int, unit: int, x: int, y: int = -1, unit_type: int = 0xFFFF, command: int = 0) -> np.ndarray:
    e = np.zeros(1, proto.EVENT)
    e[0]["kind"], e[0]["unit"], e[0]["x"], e[0]["y"], e[0]["unit_type"], e[0]["command"] = kind, unit, x, y, unit_type, command
    return e


def failed(i: int, error: int) -> np.ndarray:
    return event(proto.EV_CMD_FAILED, i, error)


def rejected(i: int, unit: int, unit_type: int | None, command: int = 14, error: int = 10) -> np.ndarray:
    return event(proto.EV_UNIT_REJECTED, unit, i, error, 0xFFFF if unit_type is None else unit_type, command)


def frame(f: int, events=(), units: np.ndarray | None = None, vis: np.ndarray | None = None) -> bytes:
    body = np.zeros(1, proto.RAW_FRAME)
    body[0]["frame"], body[0]["width_tiles"], body[0]["height_tiles"] = f, 64, 64
    return proto.encode(proto.MSG_RAW_FRAME, body, {"events": np.concatenate(events) if len(events) else None, "units": units,
                                                    "visibility": None if vis is None else proto.pack_bits(vis)})


def cmd(kind: int, **kw) -> np.ndarray:
    c = np.zeros(1, proto.CMD)
    c[0]["kind"] = kind
    for k in ("unit", "target_unit", "x", "y"):
        c[0][k] = -1
    for k, v in kw.items():
        c[0][k] = v
    return c


def act(*cmds) -> bytes:
    return act_msg(6, np.concatenate(cmds), np.array([5, 6], np.int32))


ATTACK = dict(order=proto.ORD_ATTACK, n_units=2, target_unit=99)


def test_031_r10_unit_rejections_counted_by_kind_with_lines():
    log = sl.SessionLog(12, 1, 0)
    log.frame(frame(90))
    log.acted(act(cmd(proto.CMD_UNIT, **ATTACK), cmd(proto.CMD_BUILD, unit=7, type=109, x=3, y=4)))
    log.frame(frame(96, [failed(1, 10), rejected(0, 5, 0), rejected(0, 6, 0), rejected(1, 7, None)]))
    r = log.record()
    assert (r["commands"], r["unit_rejections"], r["unit_rejections_by"]) == (2, 3, {"14/0/10": 2, "14/none/10": 1})
    rows = [json.loads(x) for x in log.lines]
    assert list(rows[0]) == ["game_id", "slot", "frame", "cmd_index", "order", "unit", "unit_type", "command", "error"]
    assert rows[0] == {"game_id": 12, "slot": 1, "frame": 96, "cmd_index": 0, "order": {"Attack": {"Unit": 99}}, "unit": 5, "unit_type": 0,
                       "command": 14, "error": 10}
    assert rows[2]["order"] is None and rows[2]["unit_type"] is None


def test_031_r10_failed_commands_by_kind_type_and_error():
    log = sl.SessionLog(1, 0, 0)
    log.acted(act(cmd(proto.CMD_BUILD, type=109), cmd(proto.CMD_BUILD_ADDON, type=120), cmd(proto.CMD_TRAIN, type=7),
                  cmd(proto.CMD_CANCEL, cancel_kind=proto.CANCEL_TRAIN), cmd(proto.CMD_SET_RALLY), cmd(proto.CMD_UNIT, order=proto.ORD_RETURN_CARGO),
                  cmd(proto.CMD_RESEARCH, type=3)))
    log.frame(frame(6, [failed(0, 12), failed(1, 3), failed(2, 23), failed(2, 23), failed(3, 1), failed(4, 2), failed(5, 9), failed(6, 4), failed(9, 5)]))
    r = log.record()
    assert r["failed_commands"] == 9 and r["unit_rejections"] == 0 and log.lines == []
    assert r["failed_commands_by"] == {"Build/109/12": 1, "BuildAddon/120/3": 1, "Cancel/Train/1": 1, "Research/3/4": 1, "SetRally/none/2": 1,
                                       "Train/7/23": 2, "Unit/ReturnCargo/9": 1, "none/none/5": 1}


def test_031_r10_final_frame_counts_against_the_last_act():
    log = sl.SessionLog(1, 0, 0)
    log.acted(act(cmd(proto.CMD_UNIT, **ATTACK)))
    log.finish(frame(50, [rejected(0, 5, 0)]))
    assert log.record()["unit_rejections"] == 1 and json.loads(log.lines[0])["frame"] == 50 and log.record()["final_frame"] == [50, 0, 1]
    log = sl.SessionLog(1, 0, 0)
    log.finish(None)
    assert log.record()["final_frame"] is None


@pytest.mark.parametrize("kw, want", [
    (dict(order=proto.ORD_MOVE, x=5, y=6), {"Move": {"Pos": [5, 6]}}),
    (dict(order=proto.ORD_RIGHT_CLICK, target_unit=3633), {"RightClick": {"Unit": 3633}}),
    (dict(order=proto.ORD_PATROL, x=5, y=6), {"Patrol": [5, 6]}),
    (dict(order=proto.ORD_LAND, x=5, y=6), {"Land": [5, 6]}),
    (dict(order=proto.ORD_GATHER, target_unit=3643), {"Gather": 3643}),
    (dict(order=proto.ORD_UNLOAD_ALL), {"UnloadAll": None}),
    (dict(order=proto.ORD_UNLOAD_ALL, x=5, y=6), {"UnloadAll": [5, 6]}),
    (dict(order=proto.ORD_USE_TECH, type=1), {"UseTech": {"tech": 1, "target": None}}),
    (dict(order=proto.ORD_USE_TECH, type=1, target_unit=4), {"UseTech": {"tech": 1, "target": {"Unit": 4}}}),
    (dict(order=proto.ORD_RETURN_CARGO), "ReturnCargo"),
    (dict(order=proto.ORD_UNLOAD, target_unit=8), {"Unload": 8}),
])
def test_031_r10_order_text_keeps_the_old_shape(kw, want):
    assert sl.order_json(cmd(proto.CMD_UNIT, **kw)[0]) == want
    assert len(sl.ORDERS) == proto.ORD_UNLOAD + 1 and len(sl.KINDS) == proto.CMD_SET_RALLY + 1 and len(sl.CANCELS) == proto.CANCEL_MORPH + 1


def test_010_ac6_visibility_violations():
    vis = np.zeros(64 * 64, np.uint8)
    vis[10 * 64 + 10] = 1
    at = lambda tx, ty: (tx * 32 + 16, ty * 32 + 16)  # noqa: E731
    cases = [(0, 0, at(40, 40), 0), (11, 0, at(40, 40), 0), (1, 0, at(10, 10), 0), (1, 0, at(11, 11), 0), (1, 0, at(12, 10), 1),
             (1, 106, at(12, 10), 0), (1, 0, (12, 10 * 32 + 16), 1), (1, 0, at(40, 40), 1), (1, 0, at(63, 63), 1)]
    for owner, ty, (x, y), want in cases:
        u = np.zeros(1, proto.UNIT)
        u[0]["owner"], u[0]["type"], u[0]["x"], u[0]["y"] = owner, ty, x, y
        assert sl.visibility_violations(frame(1, units=u, vis=vis), 0) == want, (owner, ty, x, y)
    edge = np.zeros(64 * 64, np.uint8)
    edge[10 * 64 + 1] = 1
    u = np.zeros(1, proto.UNIT)
    u["owner"], u["x"], u["y"] = 1, 12, 10 * 32 + 16
    assert sl.visibility_violations(frame(1, units=u, vis=edge), 0) == 0
    u = np.zeros(3, proto.UNIT)
    u["owner"], u["x"], u["y"] = 1, *at(10, 10)
    u["flags"] = [proto.FLAG_CLOAKED, proto.FLAG_CLOAKED | proto.FLAG_DETECTED, proto.FLAG_BURROWED]
    assert sl.visibility_violations(frame(1, units=u, vis=vis), 0) == 2


def test_031_r10_detail_file_place(tmp_path):
    assert sl.detail_path(tmp_path / "run" / "results.jsonl") == tmp_path / "run" / "unit_rejections.jsonl"
    assert sl.detail_path(tmp_path / "results" / "results.jsonl") == tmp_path / "results" / "unit_rejections.jsonl"
    for name in ("h.jsonl", "h.infer.jsonl"):
        assert sl.detail_path(tmp_path / "job" / "results" / name) == tmp_path / "job" / "results" / "unit_rejections" / "h.jsonl"
    res = tmp_path / "job" / "results" / "h.jsonl"
    sl.append_details(res, [])
    assert not (tmp_path / "job").exists()
    sl.append_details(res, ['{"a":1}'])
    p = sl.detail_path(res)
    with open(p, "ab") as f:
        f.write(b'{"torn')
    sl.append_details(res, ['{"b":2}', '{"c":3}'])
    assert p.read_bytes() == b'{"a":1}\n{"torn\n{"b":2}\n{"c":3}\n'


def test_log_failure_is_recorded_and_does_not_raise():
    log = sl.SessionLog(1, 0, 0)
    log.frame(b"short")
    log.frame(frame(1))
    assert "session_log_error" in log.record()


class Fixed:
    def __init__(self, reply):
        self.reply = reply

    def start(self, game):
        pass

    def act(self, batch):
        return [self.reply for _ in batch]

    def wants_metrics(self, game):
        return True

    def end(self, game, result):
        return {"policy": "fixed", "model": result.metrics}


def _bridge(addr: str, gid: int, frames: list[bytes], final: bytes | None, info: bytes):
    with tr.connect(addr, 5000) as c:
        c.send(tr.hello(gid, 0))
        c.send(info)
        for f in frames:
            c.send(f)
            c.recv(5000)
        if final is not None:
            end = np.zeros(1, proto.GAME_END)
            end[0]["frame"], end[0]["winner"] = 20, 0
            c.send(proto.encode(proto.MSG_GAME_END, end, {"final_frame": np.frombuffer(final, np.uint8)}))


def _info() -> bytes:
    body = np.zeros(1, proto.GAME_INFO)
    body[0]["width_tiles"], body[0]["height_tiles"] = 64, 64
    players = np.zeros(2, proto.PLAYER)
    players["id"], players["is_self"], players["is_enemy"], players["race"] = [0, 1], [1, 0], [0, 1], [1, 2]
    return proto.encode(proto.MSG_GAME_INFO, body, {"players": players})


def _frames() -> list[bytes]:
    return [frame(0), frame(6, [rejected(0, 5, 0), failed(0, 10)]), frame(12)]


def _play(policy, final, results=None, router=None):
    frames = _frames()
    with sv.Server() as s:
        addr = s.listen("127.0.0.1:0")
        t = threading.Thread(target=_bridge, args=(addr, 31, frames, final, _info()))
        t.start()
        serve = sv.Serve(s, router or policy, results=None if results is None else str(results))
        out = serve.run(games=1)
        t.join()
        serve.close()
    return out[0]


@pytest.mark.parametrize("ended", [True, False])
def test_031_r10_served_session_writes_row_and_detail_file(tmp_path, ended):
    p = Fixed(act(cmd(proto.CMD_UNIT, **ATTACK)))
    res = tmp_path / "results.jsonl"
    r = _play(p, frame(18, [rejected(0, 6, 0)]) if ended else None, res)
    row = json.loads(res.read_text())
    assert row == json.loads(json.dumps(r.record())) and EXTRA <= set(row) and sl.DETAIL_KEY not in row
    n = 2 if ended else 1
    assert (row["commands"], row["failed_commands"], row["unit_rejections"], row["unit_rejections_by"]) == (3, 1, n, {"14/0/10": n})
    lines = [json.loads(x) for x in (tmp_path / "unit_rejections.jsonl").read_text().splitlines()]
    assert [(x["frame"], x["unit"]) for x in lines] == [(6, 5), (18, 6)][:n]
    assert row["final_frame"] == ([18, 0, 1] if ended else None)
    want = SessionMetrics.for_game(_info())
    for m in _frames():
        want.step(m)
    assert row["model"] == json.loads(json.dumps(want.record(frame(18) if ended else None)))


def test_031_r10_remote_server_lines_reach_the_writer(tmp_path):
    import types

    from uranium.runner import run

    router = Router({"t0": Fixed(act(cmd(proto.CMD_UNIT, **ATTACK)))}, default=PolicySpec())
    r = _play(None, frame(18), router=router)
    recs = router.results(31, pop=False)
    assert len(recs[0][sl.DETAIL_KEY]) == 1 and sl.DETAIL_KEY not in r.record()
    agent = types.SimpleNamespace(remote=True, results=lambda hid, got: [dict(x) for x in recs])
    sh = types.SimpleNamespace(results=run.Recorder(tmp_path / "results" / "h.infer.jsonl"), owned=lambda: True)
    assert run.session_results(sh, agent, 31, 1, 1) == 0
    sh.results.close()
    row = json.loads((tmp_path / "results" / "h.infer.jsonl").read_text())
    assert sl.DETAIL_KEY not in row and row["unit_rejections"] == 1
    assert json.loads((tmp_path / "results" / "unit_rejections" / "h.jsonl").read_text())["unit"] == 5


def test_020_r13_local_rows_keep_the_attempt_stamp_with_rejections(tmp_path):
    router = Router({"t0": Fixed(act(cmd(proto.CMD_UNIT, **ATTACK)))})
    router.route(31, 0, PolicySpec())
    res = tmp_path / "results.jsonl"
    _play(None, frame(18), res, router)
    row = json.loads(res.read_text())
    assert row["unit_rejections"] == 1 and row["routed_ns"] == router.routed[31] and sl.DETAIL_KEY not in row
    assert router.results(31)[0]["routed_ns"] == row["routed_ns"]


def test_031_r10_detail_write_failure_keeps_the_session_row(tmp_path, capsys):
    (tmp_path / "unit_rejections.jsonl").mkdir()
    res = tmp_path / "results.jsonl"
    _play(Fixed(act(cmd(proto.CMD_UNIT, **ATTACK))), frame(18), res)
    assert json.loads(res.read_text())["unit_rejections"] == 1 and "not written" in capsys.readouterr().err


def test_050_r8_teacher_times_in_seconds():
    from uranium.agent.policies import in_seconds

    assert in_seconds(None) is None
    assert in_seconds({"rule_frames": {"army": 24, "gas": None}}) == {"rules_s": {"army": 1.0, "gas": None}}
    assert in_seconds({"main_frame": 48, "rush_frame": None, "rush_rule": "army", "defences": 1}) == {"main_s": 2.0, "rush_s": None, "rush_rule": "army",
                                                                                                    "defences": 1}


def test_recording_leaves_every_reply_unchanged():
    def replies(on: bool) -> list[bytes]:
        got = []
        units = np.zeros(6, proto.UNIT)
        units["id"] = np.arange(6) + 1

        def bridge(addr):
            with tr.connect(addr, 5000) as c:
                c.send(tr.hello(4, 0))
                c.send(_info())
                for i in range(20):
                    c.send(frame(6 * i, [rejected(0, 1, 0)], units=units))
                    got.append(bytes(c.recv(5000)))

        with sv.Server() as s:
            t = threading.Thread(target=bridge, args=(s.listen("127.0.0.1:0"),))
            t.start()
            serve = sv.Serve(s, RandomPolicy(seed=2, p_cmd=1.0), record=on)
            rec = serve.run(games=1)[0].record()
            t.join()
            serve.close()
        assert rec.get("unit_rejections") == (20 if on else None)
        return got

    assert replies(True) == replies(False)


def test_050_r7_scout_keys_are_the_shared_ones():
    m = SessionMetrics.for_game(_info())
    m.step(frame(6))
    assert list(m.record(frame(12))) == [*KEYS, "ops", "rush_combat"]
    m.step(b"short")
    assert "metrics_error" in m.record()


def test_recorder_keeps_sessions_apart_and_survives_its_own_death(capfd):
    r = Recorder()
    for s in (1, 2):
        r.start(s, 30 + s, 0, 0, _info(), s == 2)
    a = act(cmd(proto.CMD_UNIT, **ATTACK))
    r.frames([(1, frame(0), a), (2, frame(0), None), (9, frame(0), a)])
    r.frames([(1, frame(6, [rejected(0, 5, 0)]), a)])
    log, lines, metrics = r.finish(1, frame(12, [rejected(0, 6, 0)]))
    assert (log["commands"], log["unit_rejections"], metrics) == (2, 2, None) and [json.loads(x)["game_id"] for x in lines] == [31, 31]
    child = r.proc
    child.kill()
    child.wait()
    log, lines, metrics = r.finish(2, None)
    assert "session_log_error" in log and lines == [] and metrics == {"metrics_error": "session recorder stopped"} and "recorder stopped" in capfd.readouterr().err
    r.start(3, 33, 0, 0, _info(), True)
    r.frames([(3, frame(0), a)])
    log, _, metrics = r.finish(3, None)
    assert log["commands"] == 1 and list(metrics) == [*KEYS, "ops", "rush_combat"] and r.proc is not child
    child = r.proc
    r.close()
    assert child.returncode == 0 and "session_log_error" in r.finish(3, None)[0]


def test_recorder_child_leaves_when_its_server_is_dropped():
    r = Recorder()
    r.start(1, 1, 0, 0, _info(), False)
    child = r.proc
    del r
    assert child.wait(20) == 0


def test_recorder_reports_a_session_it_could_not_start():
    r = Recorder()
    r.start(1, 1, 0, 0, b"bad", True)
    r.frames([(1, frame(0), None)])
    log, _, metrics = r.finish(1, None)
    assert "session_log_error" in log and "metrics_error" in metrics
    r.close()


def test_recorder_that_hangs_costs_little_and_loses_no_row(monkeypatch, capfd):
    import time

    from uranium.agent import recorder as rc
    from uranium.runner.agent import SESSION_WAIT_S

    assert rc.FINISH_S + 5 < SESSION_WAIT_S / 2
    monkeypatch.setattr(rc, "FINISH_S", 0.5)
    real = rc.subprocess.Popen
    monkeypatch.setattr(rc.subprocess, "Popen", lambda args, **kw: real([args[0], "-c", "import time; time.sleep(60)"], **kw))
    t = time.monotonic()
    r = _play(Fixed(act(cmd(proto.CMD_UNIT, **ATTACK))), frame(18)).record()
    assert r["won"] is True and r["session_log_error"] == "session recorder stopped" and r["model"] == {"metrics_error": "session recorder stopped"}
    assert time.monotonic() - t < 10
    rec = Recorder()
    monkeypatch.setattr(rc, "QUEUE_BYTES", 2000)
    rec.start(1, 1, 0, 0, _info(), True)
    for i in range(20000):
        rec.frames([(1, frame(6), None)])
        if rec.proc is None:
            break
    assert rec.proc is None and rec.finish(1, None)[2] == {"metrics_error": "session recorder too slow"}


def test_lost_metrics_are_not_counted_as_not_held():
    from uranium.measure.eval_common import metrics_missing
    from uranium.runner.branch import metrics_of, session_invalid

    m = metrics_of({"model": {"metrics_error": "x"}, "won": True, "end_frame": 100})
    assert m["held_s"] is None and m["held_8m"] is None
    assert metrics_missing([{"metrics_error": "x"}, {}]) == {"metrics_missing": 1} and metrics_missing([{}]) == {}
    assert session_invalid({"model": {"metrics_error": "x"}}, {}) == {"reason": "missing_input", "detail": "session metrics lost: x"}
    assert session_invalid({"model": {"scv_8m": 1}}, {}) is None and session_invalid({"model": None}, {}) is None
    assert session_invalid({"model": {"metrics_error": "x"}}, {"restore_check": False})["reason"] == "state"
    assert session_invalid({"act_error": "y", "model": {"metrics_error": "x"}}, {})["detail"] == "model act error: y"
    assert session_invalid({"model": {"metrics_error": "x"}}, {"invalid": {"reason": "state"}}) == {"reason": "state"}
