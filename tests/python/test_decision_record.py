import hashlib
import json
import threading
import types

import numpy as np
import pytest

from test_shard_feed import MOVE, STEPS, _write_game, teacher_blob, teacher_raws
from test_shard_trainfeed import _chunk_obs, _feed_rows, _host, _opt, _reference
from uranium import cpp, decisions, feat, label, proto, wmlabel
from uranium import shard as sh
from uranium.agent import control as ac
from uranium.agent import policies
from uranium.agent.policies import PolicySpec, Router
from uranium.runner import run
from uranium.shard import loader as ld
from uranium.shard.publish import verified_files
from uranium.shard.trainfeed import ROW_VALID, TrainFeed

pytestmark = pytest.mark.cpp

MAX_FRAMES = 1800
NO_LOGP = bytes(4 * decisions.HEADS)


def _log(rows, step_frames: int = 6) -> decisions.DecisionLog:
    d = decisions.DecisionLog(step_frames, 0)
    for frame, action, status, units, target, loc in rows:
        d.add(frame, action, False, status, units, target, loc, (7, 7, 7), NO_LOGP)
    return d


def _rows(skip=()) -> list:
    return [(1 + 6 * s, MOVE if s % 3 == 1 else 0, "bad_location" if s == 4 else "ok", [2 + s % 2, 4] if s % 3 == 1 else [], -1,
             (20 + s) * feat.MAP + 30 if s % 3 == 1 else -1) for s in range(STEPS) if s not in skip]


def _with_record(folder, rows, **kw):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / sh.INDEX).write_bytes(sh.index_header(sh.RECORD_VERSION))
    _write_game(folder, 1, record=_log(rows).pack(), **kw)


def test_record_round_trip_and_refusals_048_r6():
    d = decisions.DecisionLog(6, 0)
    d.add(1, 3, True, "ok", [9, 4], 12, -1, ((1 << 64) - 5, 6, 7), np.arange(5, dtype="<f4").tobytes())
    d.add(13, 0, False, "type_masked", [], -1, 130, (0, 1, 2), NO_LOGP)
    r = decisions.Record(d.pack())
    assert (r.n, r.step.tolist(), r.frame.tolist(), r.action.tolist(), r.queued.tolist(), r.status.tolist()) == (2, [0, 2], [1, 13], [3, 0], [1, 0], [0, 2])
    assert r.units(0).tolist() == [9, 4] and r.units(1).tolist() == [] and r.target.tolist() == [12, -1] and r.loc.tolist() == [-1, 130]
    assert r.digest.tolist() == [[(1 << 64) - 5, 6, 7], [0, 1, 2]] and r.logp[0].tolist() == [0, 1, 2, 3, 4] and r.value.size == 0
    st = r.label_steps(4, 6)
    assert st["kind"].tolist() == [label.KIND_CMD, label.KIND_UNKNOWN_ONLY, label.KIND_NOOP, label.KIND_UNKNOWN_ONLY]
    assert st["obs_step"].tolist() == [0, 1, 2, 3] and int(st[2]["target_tile"]) == 1 << 16 | 2
    with pytest.raises(decisions.RecordError, match="step length"):
        r.label_steps(4, 12)
    for rows in ([(2, 0, "ok", [], -1, -1)], [(7, 0, "ok", [], -1, -1), (1, 0, "ok", [], -1, -1)]):
        with pytest.raises(decisions.RecordError, match="in order"):
            decisions.Record(_log(rows).pack())
    assert decisions.Record(_log([]).pack()).n == 0
    cols = cpp.shard_unpack(d.pack())
    with pytest.raises(decisions.RecordError, match="columns"):
        decisions.Record(cpp.shard_pack({k: v for k, v in cols.items() if k != "r.loc"}, 9))
    with pytest.raises(decisions.RecordError, match="length"):
        decisions.Record(cpp.shard_pack({**cols, "r.loc": b""}, 9))


def test_record_of_an_older_format_is_refused_by_its_version_048_r6(monkeypatch):
    monkeypatch.setattr(decisions, "VERSION", 1)
    blob = _log(_rows()).pack()
    monkeypatch.undo()
    with pytest.raises(decisions.RecordError, match="this build reads version 2"):
        decisions.Record(blob)


def test_record_must_match_the_replay_observations_048_r6():
    r = decisions.Record(_log([(1, 0, "ok", [], -1, -1), (13, 0, "ok", [], -1, -1)]).pack())
    steps = lambda *own: np.array([(x, 7, 7) for x in own], np.uint64)
    assert r.check(steps(7, 0, 7)) == {"enemy_order_differs": 0, "enemy_state_differs": 0}
    assert r.check(np.array([(7, 7, 8), (0, 0, 0), (7, 9, 9)], np.uint64)) == {"enemy_order_differs": 2, "enemy_state_differs": 1}
    with pytest.raises(decisions.RecordError, match="first at frame 13"):
        r.check(steps(7, 7, 8))
    with pytest.raises(decisions.RecordError, match="2 steps"):
        r.check(steps(7, 7))


@pytest.mark.parametrize("teacher", [False, True])
def test_record_is_the_model_action_and_bc_label_stays_048_r6_r7(tmp_path, teacher):
    col = teacher_blob(teacher_raws()) if teacher else None
    _write_game(tmp_path / "plain", 1, teacher_col=col)
    _with_record(tmp_path / "rec", _rows(skip=(6,)), teacher_col=col)
    plain, rec = _feed_rows(tmp_path / "plain"), _feed_rows(tmp_path / "rec")
    assert plain.keys() == rec.keys() and len(rec) == STEPS
    assert rec == _reference(ld.catalog([tmp_path / "rec"]), 6)
    for k, v in rec.items():
        s, h = k[1], _host(v[1])
        assert v[8] == plain[k][8] and v[9] == plain[k][9] and v[5] == plain[k][5] and v[4] == s
        if s == 6:
            assert int(h["action"]) == 0 and label.REASONS[int(h["reason"])] == "unknown"
        elif s % 3 == 1:
            assert int(h["action"]) == MOVE and int(h["target_loc"]) == (20 + s) * feat.MAP + 30 and int(h["n_selected"]) == 2
        else:
            assert int(h["action"]) == 0
    assert any(rec[k][0] != plain[k][0] for k in rec)


def test_world_model_actions_come_from_the_record_048_r6(tmp_path):
    _write_game(tmp_path / "plain", 1)
    _with_record(tmp_path / "rec", _rows(skip=(6, 7)))
    moves = [s for s in range(STEPS) if s % 3 == 1 and s != 7]
    with wmlabel.Context() as ctx:
        def of(name):
            r = sh.Reader(tmp_path / name)
            g = wmlabel.game_from_shard(ctx, r, r.entries[0], self_state=True)
            n = g.n_steps
            return g.labels(), wmlabel.targets(ctx, [g], np.zeros(n, np.uint32), np.arange(n, dtype=np.uint32))

        labels, rec = of("rec")
        _, plain = of("plain")
    n = len(labels)
    assert labels.tobytes() == decisions.Record(_log(_rows(skip=(6, 7))).pack()).label_steps(n, 6).tobytes()
    cell = {s: (20 + s) // 16 * 8 + 30 // 16 for s in moves if s < n}
    assert rec["act_cell"].tolist() == [cell.get(t, wmlabel.COARSE_NONE) for t in range(n)]
    for i, k in enumerate(wmlabel.SUMMARIES):
        for t in range(n):
            inside = [c for s, c in cell.items() if t <= s < t + k]
            want = np.bincount(inside, minlength=wmlabel.COARSE)
            assert rec["sum_cell"][t, i].tolist() == want.tolist()
            assert rec["sum_count"][t, i].sum() == rec["sum_count"][t, i, MOVE] == len(inside)
    acts = {"act_cell", "sum_count", "sum_cell"}
    assert all(rec[k].tobytes() == plain[k].tobytes() for k in rec.keys() - acts)
    assert all(rec[k].tobytes() != plain[k].tobytes() for k in acts)


def test_record_step_length_must_match_048_r6(tmp_path):
    _with_record(tmp_path / "rec", _rows())
    with pytest.raises(Exception, match="step length"):
        _feed_rows(tmp_path / "rec", 12)


def test_index_version_three_only_with_records_048_r6(tmp_path):
    _write_game(tmp_path / "v2", 1)
    assert sh.read_version(tmp_path / "v2") == 2 and not (tmp_path / "v2" / sh.RECORD).exists()
    with pytest.raises(sh.ShardError, match="no decision record"):
        _write_game(tmp_path / "v2", 2, record=_log(_rows()).pack())
    with pytest.raises(sh.ShardError, match="index version 2"):
        sh.BundleFolder(tmp_path / "v2", sh.RECORD_VERSION)
    _with_record(tmp_path / "v3", _rows())
    _write_game(tmp_path / "v3", 2)
    r = sh.Reader(tmp_path / "v3")
    assert [e.version for e in r.entries] == [3, 3] and r.record(r.entries[0]) == _log(_rows()).pack() and r.record(r.entries[1]) is None
    rels = [p.relative_to(tmp_path) for p in (tmp_path / "v3").iterdir() if p.name != sh.LOCK]
    assert set(verified_files(tmp_path, rels, 2)) == {f"v3/{n}" for n in (sh.INDEX, *sh.DATA_FILES_V3)}
    b = bytearray((tmp_path / "v3" / sh.RECORD).read_bytes())
    b[-3] ^= 0xFF
    (tmp_path / "v3" / sh.RECORD).write_bytes(b)
    with pytest.raises(sh.ShardError, match=sh.RECORD):
        verified_files(tmp_path, rels, 2)


def test_record_append_cut_and_resumed_equals_unbroken_048_r15(tmp_path):
    for g in ("cut", "whole"):
        _with_record(tmp_path / g, _rows())
    (tmp_path / "cut" / sh.INDEX).write_bytes(sh.index_header(3))
    with sh.BundleFolder(tmp_path / "cut") as f:
        assert f.entries == [] and f.ends[sh.RECORD] == 0
    _write_game(tmp_path / "cut", 1, record=_log(_rows()).pack())
    for n in (sh.INDEX, *sh.DATA_FILES_V3):
        assert (tmp_path / "cut" / n).read_bytes() == (tmp_path / "whole" / n).read_bytes(), n


def _shared(tmp_path, results) -> types.SimpleNamespace:
    return types.SimpleNamespace(results=results, owned=lambda: True, replays=tmp_path / "replays", records_at=None)


def test_record_reaches_the_runner_folder_048_r6(tmp_path):
    blob = _log(_rows()).pack()
    router = Router({})
    row = {"game_id": 7, "player_index": 0, decisions.KEY: decisions.info(blob, STEPS)}
    c = ac.Control(router, "127.0.0.1:0")
    try:
        with ac.Client(c.addr) as client:
            for hid in (7, run.hostd_id(7, 2)):
                router.finished(hid, {**row, "game_id": hid}, None, blob)
                sh_ = _shared(tmp_path, run.Recorder(tmp_path / "results.jsonl"))
                agent = types.SimpleNamespace(remote=True, results=lambda h, got: client.results(h))
                assert run.session_results(sh_, agent, hid, 7, 1) == 0
                sh_.results.close()
    finally:
        c.close()
    assert sorted(p.name for p in (tmp_path / "records").iterdir()) == ["g7-a2-p0.urd", "g7-p0.urd"]
    assert all(p.read_bytes() == blob for p in (tmp_path / "records").iterdir())
    rows = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [r["game_id"] for r in rows] == [7, run.hostd_id(7, 2)] and all(decisions.BLOB_KEY not in r and r[decisions.KEY] == row[decisions.KEY] for r in rows)
    (tmp_path / "games.jsonl").write_text(json.dumps({"game_id": 7, "hostd_id": run.hostd_id(7, 2)}) + "\n")
    got = decisions.Records(tmp_path)
    assert got.read(7) == blob
    with pytest.raises(decisions.RecordError, match="game 8"):
        got.read(8)
    (tmp_path / "records" / "g7-a2-p0.urd").write_bytes(blob[:-1])
    with pytest.raises(decisions.RecordError, match="sha256"):
        got.read(7)


def test_unwritten_record_keeps_the_session_048_r6(tmp_path, monkeypatch):
    blob = _log(_rows()).pack()
    row = {"game_id": 7, "player_index": 0, decisions.KEY: decisions.info(blob, STEPS)}
    monkeypatch.setattr(run, "KEEP_PAUSE_S", 0.0)
    tries, real = [], run.write_durable

    def write(path, data, fails):
        tries.append(path)
        if len(tries) <= fails:
            raise OSError("drive gone")
        real(path, data)

    for name, rows, fails, kept in (("back", {**row, decisions.BLOB_KEY: blob}, 2, True), ("gone", {**row, decisions.BLOB_KEY: blob}, 99, False),
                                    ("dropped", row, 0, False)):
        tries.clear()
        monkeypatch.setattr(run, "write_durable", lambda p, d, fails=fails: write(p, d, fails))
        s = _shared(tmp_path / name, run.Recorder(tmp_path / name / "results.jsonl"))
        assert run.session_results(s, types.SimpleNamespace(remote=True, results=lambda h, got: [dict(rows)]), 7, 7, 1) == 0
        s.results.close()
        got, = [json.loads(x) for x in (tmp_path / name / "results.jsonl").read_text().splitlines()]
        assert (decisions.KEY in got) == kept == (tmp_path / name / "records" / "g7-p0.urd").exists()
    assert not tries


def test_record_retry_stops_when_the_lock_is_lost_048_r6(tmp_path, monkeypatch):
    blob = _log(_rows()).pack()
    monkeypatch.setattr(run, "KEEP_PAUSE_S", 0.0)
    tries = []

    def write(path, data):
        tries.append(path)
        raise OSError("drive gone")

    monkeypatch.setattr(run, "write_durable", write)
    s = _shared(tmp_path, run.Recorder(tmp_path / "results.jsonl"))
    s.owned = lambda: not tries
    row = {"game_id": 7, "player_index": 0, decisions.KEY: decisions.info(blob, STEPS), decisions.BLOB_KEY: blob}
    assert run.session_results(s, types.SimpleNamespace(remote=True, results=lambda h, got: [row]), 7, 7, 1) == 0
    s.results.close()
    assert len(tries) == 1 and (tmp_path / "results.jsonl").read_bytes() == b""


def test_peeking_at_results_leaves_the_record_out_048_r6():
    router = Router({})
    router.finished(7, {"game_id": 7}, None, b"12345")
    ask = lambda pop: ac.handle(router, json.dumps({"op": "results", "game_id": 7, "pop": pop}).encode())["results"]
    assert ask(False) == [{"game_id": 7}]
    assert decisions.BLOB_KEY in ask(True)[0] and ask(True) == []


def test_build_refuses_a_round_with_some_records_048_r6(tmp_path, monkeypatch, capsys):
    from uranium.shard import build as B

    monkeypatch.setattr(B.PlayConfig, "from_env", lambda: None)
    (tmp_path / "games.jsonl").write_text("".join(json.dumps({"game_id": g, "hostd_id": g}) + "\n" for g in (1, 2)))
    (tmp_path / "results.jsonl").write_text(json.dumps({"game_id": 1, "player_index": 0, decisions.KEY: {}}) + "\n")
    r = decisions.Records(tmp_path)
    assert r.missing([1]) == [] and r.missing([1, 2, 3]) == [2, 3]
    lst = tmp_path / "list.tsv"
    lst.write_text("".join(f"self\treplays/g{g}.rep\t{str(g) * 64}\t0\n" for g in (1, 2)))
    with pytest.raises(SystemExit):
        B.main(["--manifest", str(lst), "--root", str(tmp_path), "--out", str(tmp_path / "out"), "--work", str(tmp_path / "w"), "--records", str(tmp_path)])
    assert "1 of 2 games have no decision record, first game 2" in capsys.readouterr().err and not (tmp_path / "out").exists()
    lst.write_text(f"self\treplays/other.rep\t{'1' * 64}\t0\n")
    with pytest.raises(SystemExit):
        B.main(["--manifest", str(lst), "--root", str(tmp_path), "--out", str(tmp_path / "out"), "--work", str(tmp_path / "w"), "--records", str(tmp_path)])
    assert "not a g<n>.rep game" in capsys.readouterr().err


def test_untaken_records_are_bounded_048_r6(monkeypatch, capsys):
    monkeypatch.setattr(policies, "BLOB_BYTES_KEEP", 10)
    router = Router({})
    for g in (1, 2, 3):
        router.finished(g, {"game_id": g}, None, b"12345")
    assert router.results(1) == [{"game_id": 1}] and decisions.BLOB_KEY in router.results(2)[0] and decisions.BLOB_KEY in router.results(3)[0]
    assert "game 1 dropped" in capsys.readouterr().err


def _obs_sha(arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


class Seen:
    def __init__(self, policy):
        self.policy, self.write, self.obs, self.parts = policy, policy.fb.write, {}, {}
        policy.fb.write = self

    def __call__(self, feats, frames):
        fb = self.policy.fb
        k = fb.slot
        rc = self.write(feats, frames)
        assert len(feats) == 1 and not rc.any()
        arrays = {n: (fb.extra[k] if n in fb.extra[k] else fb.views[k])[n][0] for n in feat.OBS_ARRAYS}
        frame = int(fb.recs[k][0]["frame"])
        self.obs[frame] = _obs_sha(arrays.values())
        self.parts[frame] = {n: arrays[n].copy() for n in ("entity_cat", "entity_cont", "scalar", "scalar_cat", "type_mask", "entity_id")}
        return rc


def _model_game(tmp_path, hcfg, race):
    from test_agent_model import save_ckpt, tiny
    from uranium.agent import server as sv
    from uranium.agent.model import ModelPolicy
    from uranium.agent.policies import T0Policy
    from uranium.hostd import game as hgame
    from uranium.hostd.control import GameSpec, PlayerSpec
    from uranium.hostd.platform import native

    model = ModelPolicy(str(save_ckpt(tmp_path / "ck", tiny(3))), "cpu", "f32", sample="stochastic")
    seen = Seen(model)
    router = Router({"model": model, "t0": T0Policy()})
    router.route(1, 0, PolicySpec(kind="model", surrender=True))
    router.route(1, 1, PolicySpec(kind="t0"))
    with sv.Server() as server:
        addr = server.listen("127.0.0.1:0")
        serve = sv.Serve(server, router)
        ended: list = []
        stop = threading.Event()

        def loop():
            while not stop.is_set() and len(ended) < 2:
                ended.extend(serve.step(200))

        th = threading.Thread(target=loop, daemon=True)
        th.start()
        spec = GameSpec(1, "FightingSpirit", [PlayerSpec("Terran", "bridge", addr), PlayerSpec(race, "bridge", addr)], seed=7,
                        max_frames=MAX_FRAMES, save_replay=True, wall_timeout_s=600)
        try:
            r = hgame.run(hcfg, native(hcfg.port_base, 1), spec, lambda: False)
            th.join(30)
        finally:
            stop.set()
            th.join()
            serve.close()
    assert r.outcome == "Finished", r.reason
    return seen, router.results(1), r.replay, next(e for e in ended if e.player_index == 0).info


@pytest.mark.host_env
@pytest.mark.parametrize("race", ["Terran", "Zerg", "Protoss"])
def test_live_model_inputs_equal_training_inputs_048_r6(tmp_path, monkeypatch, race):
    from uranium import env as uenv
    from uranium import maps
    from uranium import replay as rp
    from uranium.hostd.config import Config, ConfigError
    from uranium.shard import build as B
    from uranium.shard import teacher as T

    uenv.load()
    try:
        hcfg = Config.from_env(log=lambda *_: None)
        B.PlayConfig.from_env()
    except (ConfigError, sh.ShardError) as e:
        pytest.skip(f"no game host environment: {e}")
    if race == "Protoss":
        monkeypatch.setattr(policies.Collapse, "step", lambda self, frame, supply: frame >= 1500)
    hcfg.work_dir = tmp_path / "hostd"
    hcfg.replay_dir = None
    seen, rows, rep, info = _model_game(tmp_path, hcfg, race)

    rd = tmp_path / "round"
    (rd / "replays").mkdir(parents=True)
    (rd / "replays" / "g1.rep").write_bytes(rep)
    agent = types.SimpleNamespace(remote=True, results=lambda h, got: rows)
    s = _shared(rd, run.Recorder(rd / "results.jsonl"))
    assert run.session_results(s, agent, 1, 1, 2) == 0
    s.results.close()
    (rd / "games.jsonl").write_text(json.dumps({"game_id": 1, "hostd_id": 1, "outcome": "Finished"}) + "\n")
    me = next(p for p, _ in rp.parse(rep).active_players() if p.name.rstrip(b"\0").endswith(b"p0"))
    lst = tmp_path / "list.tsv"
    lst.write_text(T.manifest_line({"src": "self", "rel": "round/replays/g1.rep", "sha256": hashlib.sha256(rep).hexdigest(), "player_id": me.id,
                                    "time_limit": rp.parse(rep).header.frames, "teacher": "", "plan": ""}), encoding="utf-8")

    def build(name, *extra, guard=None):
        return B.main(["--manifest", str(lst), "--root", str(tmp_path), "--out", str(tmp_path / name / "out"), "--work", str(tmp_path / name / "w"),
                       "--publish", str(tmp_path / name / "pub"), "--stop-on-error", "--check-rate", "0", *extra], guard=guard)

    calls = []

    def lost_at_publish():
        calls.append(1)
        return len(calls) < 2

    rec_arg = ("--records", str(rd))
    assert build("old") == 0 and build("whole", *rec_arg) == 0
    old, whole, cut = (tmp_path / n / "pub" for n in ("old", "whole", "cut"))
    names = sorted(p.name for p in whole.iterdir())
    assert sh.RECORD in names
    if race == "Terran":
        assert build("cut", *rec_arg, guard=lost_at_publish) == 3 and build("cut", *rec_arg) == 0
        assert names == sorted(p.name for p in cut.iterdir())
        assert all((cut / n).read_bytes() == (whole / n).read_bytes() for n in names)
    assert sh.read_version(old) == 2 and sh.read_version(whole) == 3
    for n in (sh.GRID, sh.MID, sh.CMD, sh.EVENT):
        assert (old / n).read_bytes() == (whole / n).read_bytes()

    rd_ = sh.Reader(whole)
    rec = decisions.Record(rd_.record(rd_.entries[0]))
    row = next(r for r in rows if r["player_index"] == 0)
    assert rec.n == row["decisions"] == row[decisions.KEY]["decisions"] == rd_.meta(rd_.entries[0])["record"]["decisions"]
    assert int((rec.status != 0).sum()) == sum(row["exec_rejected"].values()) and row["failed_commands"] + row["unit_rejections"] > 0
    assert rec.frame.tolist() == sorted(seen.obs)

    pre = maps.for_session(info).pre

    def trained(folder):
        out, parts = {}, {}
        with TrainFeed.fixed(ld.catalog([folder]), 1, 8, pre_of=lambda meta: pre, opt=_opt(6, enemy=False)) as tf:
            for c in tf:
                for t in range(8):
                    if int(c.rows[0, t]["flags"]) & ROW_VALID:
                        f = int(c.rows[0, t]["frame"])
                        out[f] = hashlib.sha256(_chunk_obs(c.self_obs, t)).hexdigest()
                        parts[f] = {n: np.array(c.self_obs[n][t]) for n in seen.parts[1]}
                c.release()
        return out, parts

    def differing(parts):
        return {n: k for n in seen.parts[1] if (k := sum(f in parts and parts[f][n].tobytes() != v[n].tobytes() for f, v in seen.parts.items()))}

    new_obs, new_parts = trained(whole)
    assert set(seen.obs) <= set(new_obs) and all(f > max(seen.obs) for f in new_obs.keys() - seen.obs.keys())
    assert rows[0]["reason"] == ("Surrender" if race == "Protoss" else rows[0]["reason"])
    assert differing(new_parts) == {}
    assert all(new_obs[f] == v for f, v in seen.obs.items())
    old_obs, old_parts = trained(old)
    assert differing(old_parts) and any(old_obs[f] != v for f, v in seen.obs.items())


def test_message_digest_is_the_units_array_048_r6():
    from test_session_log import frame

    units = np.random.default_rng(4).integers(0, 256, (40, proto.UNIT.itemsize), dtype=np.uint8).reshape(-1).view(proto.UNIT)
    units["owner"] = np.arange(40) % 2
    got = [decisions.message_digest(frame(7, units=units), me) for me in range(3)]
    assert got == [decisions.units_digest(units, me) for me in range(3)] and len(set(got)) == 3 and got[2][0] == 0
    assert decisions.message_digest(frame(7), 0) == (0, 0, 0)


def test_units_digest_sees_every_field_and_order_of_own_units_048_r6():
    u = np.random.default_rng(3).integers(0, 256, (40, proto.UNIT.itemsize), dtype=np.uint8)
    owner = proto.UNIT.fields["owner"][1]
    u[:, owner] = 1
    u[20:, owner] = 0
    of = lambda a: decisions.units_digest(a.reshape(-1).view(proto.UNIT), 1)
    base = of(u)
    order = {at + i for dt, at in (proto.UNIT.fields[n][:2] for n in ("order", "order_target", "order_x", "order_y", "flags")) for i in range(dt.itemsize)}
    assert proto.UNIT.itemsize % 8 == 0 and decisions.units_digest(np.zeros(0, proto.UNIT), 0) == (0, 0, 0)
    for at in range(proto.UNIT.itemsize):
        v = u.copy()
        v[17, at] ^= 1
        assert of(v)[0] != base[0] and (at == owner or of(v)[1:] == base[1:])
        v = u.copy()
        v[30, at] ^= 2
        assert [x != y for x, y in zip(of(v), base)] == [False, at not in order, at in order]
    assert of(u[::-1].copy()) != base and of(u[1:].copy())[0] != base[0] and of(u[:-1].copy())[0] == base[0] and of(u[:-1].copy())[1] != base[1]
    assert decisions.units_digest(np.zeros(1, proto.UNIT), 0) != decisions.units_digest(np.zeros(2, proto.UNIT), 0)
