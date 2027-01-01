import itertools
import json
import os
import threading
import time

import numpy as np
import pytest

from uranium import proto
from uranium import transport as tr
from uranium.agent import server as sv
from uranium.agent.policies import RandomPolicy, act_msg
from uranium.fsutil import torn_file

pytestmark = pytest.mark.cpp

_names = itertools.count()


def _addr(kind: str) -> str:
    return "127.0.0.1:0" if kind == "tcp" else f"ag{os.getpid()}_{next(_names)}"


def _info(self_player: int, races=(1, 2)) -> bytes:
    body = np.zeros(1, proto.GAME_INFO)
    body[0]["width_tiles"], body[0]["height_tiles"], body[0]["self_player"] = 64, 64, self_player
    players = np.zeros(2, proto.PLAYER)
    players["id"] = [0, 1]
    players["is_self"] = [self_player == 0, self_player == 1]
    players["is_enemy"] = [self_player != 0, self_player != 1]
    players["race"] = list(races)
    body[0]["map_name"] = b"Test Map"
    body[0]["map_hash"] = np.arange(32, dtype=np.uint8)
    return proto.encode(proto.MSG_GAME_INFO, body, {"players": players})


def _frame(frame: int, owner: int, n_units: int = 5) -> bytes:
    body = np.zeros(1, proto.RAW_FRAME)
    body[0]["frame"], body[0]["width_tiles"], body[0]["height_tiles"] = frame, 64, 64
    units = np.zeros(n_units, proto.UNIT)
    units["id"] = np.arange(n_units) + 10
    units["owner"] = owner
    units["x"], units["y"] = 100, 200
    return proto.encode(proto.MSG_RAW_FRAME, body, {"units": units})


def _priv(frame: int) -> bytes:
    body = np.zeros(1, proto.PRIVILEGED)
    body[0]["frame"] = frame
    return proto.encode(proto.MSG_PRIVILEGED, body)


def _end(frame: int, winner: int) -> bytes:
    body = np.zeros(1, proto.GAME_END)
    body[0]["frame"], body[0]["winner"], body[0]["reason"] = frame, winner, 0
    body[0]["has_stats"], body[0]["game_frames"], body[0]["observations"] = 1, frame, 3
    body[0]["game_time_ms"], body[0]["agent_wait_ms"], body[0]["serialize_us_p99"] = 12.5, 3.0, 40.0
    return proto.encode(proto.MSG_GAME_END, body)


def _bridge(addr: str, game_id: int, slot: int, steps: int, out: dict, priv: bool = False, end: bool = True, version: int | None = None):
    acts = []
    with tr.connect(addr, 5000) as c:
        kw = {} if version is None else {"protocol_version": version}
        c.send(tr.hello(game_id, slot, **kw))
        if version is not None:
            try:
                c.recv(3000)
            except tr.TransportError as e:
                out[(game_id, slot)] = e.code
            return
        c.send(_info(slot))
        f = 0
        for _ in range(steps):
            if priv:
                c.send(_priv(f))
            c.send(_frame(f, slot))
            a = c.recv(5000)
            kind, body, arrays = proto.decode(a)
            assert kind == proto.MSG_ACT
            acts.append(a)
            f += int(body["advance_frames"])
        if end:
            c.send(_end(f, slot))
    out[(game_id, slot)] = acts


def _serve(kind: str, n_games: int, steps: int, policy=None, **kw):
    with sv.Server() as s:
        addr = s.listen(_addr(kind))
        out = {}
        threads = [threading.Thread(target=_bridge, args=(addr, 7, slot, steps, out), kwargs=kw) for slot in range(n_games)]
        for t in threads:
            t.start()
        results = sv.Serve(s, policy or RandomPolicy(seed=3)).run(games=n_games)
        for t in threads:
            t.join()
        return out, results, s.stats()


@pytest.mark.parametrize("kind", ["tcp", "shm"])
def test_round_trip_many_games_062_r2_010_r9(kind):
    out, results, stats = _serve(kind, 3, 20)
    assert sorted((r.game_id, r.slot) for r in results) == [(7, 0), (7, 1), (7, 2)]
    assert all(r.ended and r.frames == 20 for r in results)
    for r in results:
        _, body, _ = proto.decode(r.end)
        assert int(body["winner"]) == r.slot
    assert all(len(v) == 20 for v in out.values())
    assert stats["frames"] == stats["replies"] == 60 and stats["accepted"] == 3 and stats["live_sessions"] == 0


def test_tcp_and_shm_listeners_together_010_r1():
    with sv.Server() as s:
        a_tcp, a_shm = s.listen(_addr("tcp")), s.listen(_addr("shm"))
        out = {}
        ts = [threading.Thread(target=_bridge, args=(a, 1, i, 5, out)) for i, a in enumerate((a_tcp, a_shm))]
        for t in ts:
            t.start()
        results = sv.Serve(s, RandomPolicy()).run(games=2)
        for t in ts:
            t.join()
    assert len(results) == 2 and all(r.ended for r in results)


class _Record:
    def __init__(self):
        self.batches = []
        self.privs = []

    def start(self, game):
        pass

    def end(self, game, result):
        pass

    def act(self, batch):
        self.batches.append(len(batch))
        self.privs += [f.priv is not None and proto.decode(f.priv)[1]["frame"] == f.frame for f in batch]
        return [act_msg(8) for _ in batch]


def test_batches_frames_from_games_062_r2():
    rec = _Record()
    with sv.Server() as s:
        addr = s.listen(_addr("shm"))
        out = {}
        ts = [threading.Thread(target=_bridge, args=(addr, 2, i, 10, out)) for i in range(4)]
        for t in ts:
            t.start()
        results = sv.Serve(s, rec, min_frames=4, wait_ms=3000).run(games=4)
        for t in ts:
            t.join()
        stats = s.stats()
    assert len(results) == 4
    assert max(rec.batches) == 4 and stats["max_batch"] == 4
    assert sum(rec.batches) == 40


def test_privileged_attached_to_its_frame_010_r10():
    rec = _Record()
    with sv.Server() as s:
        addr = s.listen(_addr("tcp"))
        out = {}
        t = threading.Thread(target=_bridge, args=(addr, 3, 0, 6, out), kwargs={"priv": True})
        t.start()
        sv.Serve(s, rec).run(games=1)
        t.join()
    assert rec.privs == [True] * 6


def test_rejects_old_protocol_version_010_r2():
    with sv.Server() as s:
        addr = s.listen(_addr("tcp"))
        out = {}
        t = threading.Thread(target=_bridge, args=(addr, 4, 0, 0, out), kwargs={"version": tr.PROTOCOL_VERSION - 1})
        t.start()
        serve = sv.Serve(s, RandomPolicy())
        results = []
        while not results:
            results += serve.step(500)
        t.join()
        stats = s.stats()
    assert results[0].ended is False and results[0].started is False and results[0].error == tr.ProtocolError(-3).code
    assert results[0].record()["reason"] == "Rejected"
    assert stats["rejected"] == 1
    assert out[(4, 0)] in (tr.PEER_GONE, tr.IO)


@pytest.mark.parametrize("kind", ["tcp", "shm"])
def test_peer_gone_without_game_end_010_r12(kind):
    with sv.Server() as s:
        addr = s.listen(_addr(kind))
        out = {}
        t = threading.Thread(target=_bridge, args=(addr, 5, 0, 3, out), kwargs={"end": False})
        t.start()
        results = sv.Serve(s, RandomPolicy()).run(games=1)
        t.join()
    assert results[0].ended is False and results[0].frames == 3
    assert results[0].error in (tr.PEER_GONE, tr.IO)


def test_random_policy_same_seed_same_acts_062_r2():
    a, _, _ = _serve("shm", 2, 30, RandomPolicy(seed=11))
    b, _, _ = _serve("tcp", 2, 30, RandomPolicy(seed=11))
    c, _, _ = _serve("shm", 2, 30, RandomPolicy(seed=12))
    assert a == b
    assert a != c
    n_cmds = sum(len(proto.decode(m)[2]["cmds"]) for v in a.values() for m in v)
    assert 0 < n_cmds < 60
    for v in a.values():
        for m in v:
            _, body, arr = proto.decode(m)
            assert int(body["advance_frames"]) == 8
            for cmd in arr["cmds"]:
                ids = arr["unit_pool"][cmd["units_offset"]:cmd["units_offset"] + cmd["n_units"]]
                assert 1 <= len(ids) <= 12 and set(ids["v"] if ids.dtype.names else ids) <= set(range(10, 15))


def test_digest_same_messages_same_hash_011_ac4():
    def run():
        with sv.Server() as s:
            addr = s.listen(_addr("shm"))
            out = {}
            t = threading.Thread(target=_bridge, args=(addr, 9, 0, 5, out))
            t.start()
            r = sv.Serve(s, RandomPolicy(), digest=True).run(games=1)
            t.join()
        return r[0].digest

    a, b = run(), run()
    assert a == b and len(a) == 64


@pytest.mark.parametrize("name,slot,want", [("uranium-p1", 0, 1), ("p0-T0-Terran", 1, 0), ("p12-core", 0, 12), ("Player", 1, 1), ("", 0, 0)])
def test_player_index_from_name_020_r11_020_r16(name, slot, want):
    body = np.zeros(1, proto.GAME_INFO)
    players = np.zeros(2, proto.PLAYER)
    players["id"] = [0, 1]
    players["is_self"] = [slot == 0, slot == 1]
    players["name"][slot] = name.encode()
    assert sv.player_index(proto.encode(proto.MSG_GAME_INFO, body, {"players": players}), slot) == want


LOG = {"failed_commands": 0, "failed_commands_by": {}, "unit_rejections": 0, "unit_rejections_by": {}, "visibility_violations": 0, "final_frame": None}


def test_results_jsonl_fields_020_r11(tmp_path):
    import json

    path = tmp_path / "results.jsonl"
    with sv.Server() as s:
        addr = s.listen(_addr("shm"))
        out = {}
        ts = [threading.Thread(target=_bridge, args=(addr, 11, i, 3, out), kwargs={"end": i == 0}) for i in range(2)]
        for t in ts:
            t.start()
        sv.Serve(s, RandomPolicy(), results=str(path)).run(games=2)
        for t in ts:
            t.join()
    rows = sorted((json.loads(l) for l in path.read_text().splitlines()), key=lambda r: r["slot"])
    assert [r["slot"] for r in rows] == [0, 1]
    m = {"map": "Test Map", "map_hash": bytes(range(32)).hex()}
    assert rows[0] | {"frame_digest": ""} == {"game_id": 11, "slot": 0, "player_index": 0, **m, "self_race": "Terran",
                                             "enemy_race": "Protoss", "enemy_race_lobby": "Protoss", "winner": 0, "won": True, "reason": "Elimination",
                                             "end_frame": 24, "observations": 3, "error": 0, "frame_digest": "",
                                             "stats": {"game_frames": 24, "observations": 3, "game_time_ms": 12.5, "agent_wait_ms": 3.0,
                                                       "serialize_us_p99": 40.0}, "policy": "random", **LOG, "commands": sum(len(proto.decode(a)[2]["cmds"]) for a in out[(11, 0)])}
    assert rows[1]["reason"] == "Disconnected" and rows[1]["winner"] is None and rows[1]["end_frame"] is None
    assert rows[1] | m == rows[1] and rows[1]["self_race"] == "Protoss" and rows[1]["won"] is None and rows[1]["stats"] is None


class _Tag:
    def __init__(self, tag):
        self.tag = tag
        self.seen = []

    def start(self, game):
        self.seen.append((game.game_id, game.player_index, game.spec.build))

    def act(self, batch):
        return [act_msg(self.tag) for _ in batch]

    def end(self, game, result):
        return {"policy": f"tag{self.tag}"}


def test_router_routes_by_game_and_index_default_t0_020_r11():
    from uranium.agent.policies import PolicySpec, Router

    a, b = _Tag(4), _Tag(6)
    router = Router({"t0": a, "model": b}, PolicySpec(kind="t0", build="standard"))
    router.route(21, 1, PolicySpec(kind="model", build="x"))
    with sv.Server() as s:
        addr = s.listen(_addr("shm"))
        out = {}
        ts = [threading.Thread(target=_bridge, args=(addr, 21, i, 4, out)) for i in range(2)]
        for t in ts:
            t.start()
        results = sv.Serve(s, router).run(games=2)
        for t in ts:
            t.join()
    assert a.seen == [(21, 0, "standard")] and b.seen == [(21, 1, "x")]
    assert {r.slot: r.record()["policy"] for r in results} == {0: "tag4", 1: "tag6"}
    assert [int(proto.decode(m)[1]["advance_frames"]) for m in out[(21, 0)]] == [4] * 4
    assert [int(proto.decode(m)[1]["advance_frames"]) for m in out[(21, 1)]] == [6] * 4
    assert router.table == {}


class _Bots:
    def __init__(self, fail_slot=None):
        self.bots = {}
        self.fail_slot = fail_slot

    def start(self, game):
        if game.slot == self.fail_slot:
            raise RuntimeError("no bot")
        self.bots[game.session] = game.slot

    def act(self, batch):
        return [act_msg(8) for f in batch if self.bots[f.game.session] is not None]

    def end(self, game, result):
        del self.bots[game.session]
        return {"policy": "bots"}


@pytest.mark.parametrize("kind", ["tcp", "shm"])
def test_frame_then_gone_in_one_batch_skips_act_062_r2(kind):
    pol = _Bots()
    with sv.Server() as s:
        with tr.connect(s.listen(_addr(kind)), 5000) as c:
            c.send(tr.hello(31, 0), 5000)
            c.send(_info(0), 5000)
            c.send(_frame(0, 0), 5000)
        deadline = time.monotonic() + 10
        while True:
            st = s.stats()
            if st["frames"] == 1 and st["accepted"] == 1 and st["live_sessions"] == 0:
                break
            assert time.monotonic() < deadline, st
            time.sleep(0.01)
        serve = sv.Serve(s, pol, min_frames=8, wait_ms=3000)
        results = serve.step(timeout_ms=1000)
    assert len(results) == 1 and results[0].ended is False and results[0].frames == 0
    assert results[0].record()["reason"] == "Disconnected" and results[0].record()["policy"] == "bots"
    assert pol.bots == {}


def test_policy_start_error_fails_only_that_session_062_r2():
    pol = _Bots(fail_slot=1)
    with sv.Server() as s:
        addr = s.listen(_addr("shm"))
        out = {}
        ts = [threading.Thread(target=_bridge_quiet, args=(addr, 32, i, 5, out)) for i in range(2)]
        for t in ts:
            t.start()
        results = sv.Serve(s, pol).run(games=2)
        for t in ts:
            t.join()
    by = {r.slot: r.record() for r in results}
    assert by[0]["reason"] == "Elimination" and by[0]["observations"] == 5
    assert by[1]["reason"] == "Disconnected" and by[1]["start_error"] == "RuntimeError: no bot" and by[1]["observations"] == 0
    assert by[1]["error"] == sv.ERR_KICKED and len(out[(32, 0)]) == 5 and (32, 1) not in out


class _ActFails:
    def __init__(self, fail_slot: int, at: int):
        self.fail_slot, self.at = fail_slot, at
        self.n = {}

    def start(self, game):
        self.n[game.session] = 0

    def act(self, batch):
        out = []
        for f in batch:
            self.n[f.game.session] += 1
            fail = f.game.slot == self.fail_slot and self.n[f.game.session] == self.at
            out.append(None if fail else act_msg(8))
        return out

    def end(self, game, result):
        return {"policy": "fails", "acts": self.n.pop(game.session)}


def test_policy_act_error_ends_only_that_session_062_r2():
    pol = _ActFails(fail_slot=1, at=3)
    with sv.Server() as s:
        addr = s.listen(_addr("shm"))
        out = {}
        ts = [threading.Thread(target=_bridge_quiet, args=(addr, 33, i, 5, out)) for i in range(2)]
        for t in ts:
            t.start()
        serve = sv.Serve(s, pol)
        results = serve.run(games=2)
        for t in ts:
            t.join()
    by = {r.slot: r.record() for r in results}
    assert by[0]["reason"] == "Elimination" and by[0]["observations"] == 5 and by[0]["acts"] == 5
    assert by[1]["error"] == sv.ERR_KICKED and by[1]["observations"] == 2 and by[1]["acts"] == 3 and by[1]["policy"] == "fails"
    assert len(out[(33, 0)]) == 5 and serve.kicked == set() and pol.n == {}


def _bridge_quiet(addr, game_id, slot, steps, out):
    try:
        _bridge(addr, game_id, slot, steps, out)
    except (tr.TransportError, AssertionError):
        pass


def test_realtime_privileged_is_rejected_010_r10():
    def bridge(addr):
        with tr.connect(addr, 5000) as c:
            c.send(tr.hello(33, 0, mode=tr.MODE_REALTIME))
            c.send(_info(0))
            c.send(_priv(0))
            try:
                c.recv(5000)
            except tr.TransportError:
                pass

    with sv.Server() as s:
        addr = s.listen(_addr("tcp"))
        t = threading.Thread(target=bridge, args=(addr,))
        t.start()
        results = sv.Serve(s, RandomPolicy()).run(games=1)
        t.join()
    assert results[0].ended is False and results[0].error == sv.ERR_STATE


def test_control_route_and_required_route_020_r11():
    from uranium.agent.control import Client, Control
    from uranium.agent.policies import PolicySpec, Router

    a, b = _Tag(4), _Tag(6)
    router = Router({"t0": a, "model": b}, require_route=True)
    ctl = Control(router, "127.0.0.1:0")
    try:
        with Client(ctl.addr) as c:
            assert c.call({"op": "ping"}) == {"ok": True}
            c.route(41, 0, PolicySpec(kind="model", build="old"))
            c.route(41, 0, PolicySpec(kind="model", build="new", surrender=True))
            assert c.call({"op": "route", "game_id": 41, "index": 1, "spec": {"kind": "x"}})["ok"] is False
            assert c.call({"op": "route", "game_id": 41, "index": 1, "spec": {"bogus": 1}})["ok"] is False
            assert c.call({"op": "nope"})["ok"] is False
            assert c.call({"op": "route"})["ok"] is False
            assert c.call([1, 2])["ok"] is False
            assert c.call({"op": "route", "game_id": 41, "index": 1, "spec": {"kind": "model", "seed": "x"}})["ok"] is False
            assert c.call({"op": "route", "game_id": 41, "index": 1, "spec": {"kind": "model", "surrender": 1}})["ok"] is False
            assert c.call({"op": "route", "game_id": 41, "index": 1, "spec": "model"})["ok"] is False
        with sv.Server() as s:
            addr = s.listen(_addr("shm"))
            out = {}
            ts = [threading.Thread(target=_bridge_quiet, args=(addr, 41, i, 3, out)) for i in range(2)]
            for t in ts:
                t.start()
            serve = sv.Serve(s, router)
            results = []
            while len(results) < 2:
                results += serve.step(500)
            for t in ts:
                t.join()
    finally:
        ctl.close()
    by = {r.slot: r.record() for r in results}
    assert b.seen == [(41, 0, "new")] and a.seen == []
    assert by[0]["reason"] == "Elimination" and by[0]["policy"] == "tag6"
    assert by[1]["reason"] == "Rejected" and by[1]["start_error"].startswith("Unrouted") and by[1]["error"] == sv.ERR_KICKED
    assert sum(r.started for r in results) == 1
    assert router.table == {}


def test_control_checks_t0_build_names_020_r11():
    from uranium.agent.control import Client, Control
    from uranium.agent.policies import PolicySpec, Router

    router = Router({"t0": _Tag(4)})
    ctl = Control(router, "127.0.0.1:0")
    try:
        with Client(ctl.addr) as c:
            c.route(42, 0, PolicySpec(kind="t0", build="terran_tp"))
            assert c.call({"op": "route", "game_id": 42, "index": 1, "spec": {"kind": "t0", "build": "nope"}})["ok"] is False
    finally:
        ctl.close()
    assert list(router.table) == [(42, 0)]


def test_test_policies_never_surrender_010_r13():
    out, _, _ = _serve("shm", 2, 30, RandomPolicy(seed=5, p_cmd=1.0))
    for v in out.values():
        for m in v:
            _, body, arr = proto.decode(m)
            assert int(body["surrender"]) == 0 and len(arr["surrender_chat"]) == 0


def test_session_records_feed_the_run_summary_020_r13_020_r10():
    from uranium.runner import report

    rs = [sv.Result(5, slot, True, _end(1000 + slot, 1), player_index=1 - slot, info=_info(slot)).record() for slot in range(2)]
    v = report.judge(rs)
    assert (v.kind, v.winner, v.end_frame, v.disagree) == ("win", 1, 1001, False)
    assert report.p0_won(rs, v) is True
    assert [r["won"] for r in rs] == [False, True]
    assert all(r["stats"]["serialize_us_p99"] == 40.0 and r["stats"]["game_time_ms"] == 12.5 for r in rs)


def test_enemy_race_revealed_for_random_lobby_and_read_by_measure_tables_020_r5():
    import json

    from uranium import tables as ut
    from uranium.measure import tables as mt

    zergling = next(int(u["id"]) for u in ut.units().values() if u["name"] == "Zerg_Zergling")
    out = {}

    def bridge(addr, races, enemy_type):
        with tr.connect(addr, 5000) as c:
            c.send(tr.hello(21, 0))
            c.send(_info(0, races))
            for f, seen in ((0, False), (8, True)):
                body = np.zeros(1, proto.RAW_FRAME)
                body[0]["frame"], body[0]["width_tiles"], body[0]["height_tiles"] = f, 64, 64
                units = np.zeros(2 if seen else 1, proto.UNIT)
                units["id"] = [10, 11][:len(units)]
                units["owner"] = [0, 1][:len(units)]
                units["type"] = [0, enemy_type][:len(units)]
                c.send(proto.encode(proto.MSG_RAW_FRAME, body, {"units": units}))
                c.recv(5000)
            c.send(_end(16, 0))

    for races, want in (((1, 6), "Zerg"), ((1, 2), "Protoss")):
        with sv.Server() as s:
            addr = s.listen(_addr("shm"))
            t = threading.Thread(target=bridge, args=(addr, races, zergling))
            t.start()
            r = sv.Serve(s, RandomPolicy(p_cmd=0.0)).run(games=1)[0].record()
            t.join()
        assert r["enemy_race"] == want and r["enemy_race_lobby"] == ("Random" if races[1] == 6 else "Protoss")
        assert mt._matchup(json.loads(json.dumps(r))) == f"Tv{want[0]}"


def test_control_session_results_020_r11_020_r13(monkeypatch):
    import json

    from uranium.agent import policies as pol
    from uranium.agent.control import Client, Control
    from uranium.agent.policies import Router

    router = Router({"t0": _Tag(4)})
    ctl = Control(router, "127.0.0.1:0")
    try:
        with sv.Server() as s:
            addr = s.listen(_addr("shm"))
            out = {}
            ts = [threading.Thread(target=_bridge_quiet, args=(addr, 52, i, 3, out)) for i in range(2)]
            for t in ts:
                t.start()
            serve = sv.Serve(s, router)
            results = []
            while len(results) < 2:
                results += serve.step(500)
            for t in ts:
                t.join()
        with Client(ctl.addr) as c:
            assert c.results(53) == []
            got = c.results(52, pop=False)
            want = sorted(json.dumps(r.record(), sort_keys=True) for r in results)
            assert sorted(json.dumps(r, sort_keys=True) for r in got) == want
            assert len(c.results(52)) == 2 and c.results(52) == []
    finally:
        ctl.close()
    monkeypatch.setattr(pol, "RESULTS_KEEP", 2)
    for gid in (1, 2, 3):
        router.finished(gid, {"game_id": gid})
    assert router.results(1) == [] and router.results(3) == [{"game_id": 3}] and list(router.ended) == [2]


def test_session_results_go_on_after_a_cut_line_020_r23(tmp_path):
    p = tmp_path / "h.jsonl"
    p.write_bytes(b'{"game_id":1}\n{"game_id":2,"wo')
    with sv.Server() as s:
        out = {}
        t = threading.Thread(target=_bridge, args=(s.listen(_addr("tcp")), 7, 0, 3, out))
        t.start()
        sv.Serve(s, RandomPolicy(seed=3), results=str(p)).run(games=1)
        t.join()
    assert [json.loads(x)["game_id"] for x in p.read_bytes().splitlines()] == [1, 7]
    assert torn_file(p).read_bytes() == b'{"game_id":2,"wo\n'
