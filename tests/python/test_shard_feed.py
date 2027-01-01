import base64
import hashlib
from pathlib import Path

import numpy as np
import pytest

import feat_kit as kit
from shard_kit import make_meta
from feat_kit import ENEMY, SELF, Builder
from uranium import cpp, feat, label, proto
from uranium import shard as sh
from uranium.replay.select import Raw
from uranium.shard import feed
from uranium.shard import loader as ld
from uranium.shard.build import cmd_blob

pytestmark = pytest.mark.cpp

W, H = kit.W, kit.H
ARENA = 8 << 20
MOVE = kit.action("Move_Pos")
STEPS = 14


def _z(a: np.ndarray) -> str:
    return base64.b64encode(cpp.zstd_compress(np.asarray(a, np.uint8).tobytes(), 3)).decode()


def _meta(gi_msg: bytes, sha: str) -> dict:
    _, body, arr = proto.decode(gi_msg)
    w, h = int(body["width_tiles"]), int(body["height_tiles"])
    players = [{"id": int(p["id"]), "race": int(p["race"]), "is_self": bool(p["is_self"]), "is_enemy": bool(p["is_enemy"]),
                "start": [int(p["start_x"]), int(p["start_y"])], "name": bytes(p["name"]).split(b"\0")[0].decode()} for p in arr["players"]]
    gi = {"map_name": "synthetic", "width": w, "height": h, "walkable_zstd_b64": _z(proto.unpack_bits(arr["walkable"], w * h * 16)),
          "buildable_zstd_b64": _z(proto.unpack_bits(arr["buildable"], w * h)), "ground_height_zstd_b64": _z(arr["ground_height"]),
          "start_locations": [[int(t["x"]), int(t["y"])] for t in arr["start_locations"]], "players": players}
    return {"src": "test", "rep_sha256": sha, "map_hash": hashlib.sha256(b"map").hexdigest(), "map_family": "other", "game_info": gi}


def _live(n: int, units, killed: int, events=None) -> bytes:
    _, body, arr = proto.decode(kit.frame(n, units, events=events))
    arrays = {k: np.array(v) for k, v in arr.items()}
    arrays["killed_counts"] = np.full(sh.UNIT_TYPES, killed, "<u2")
    arrays["dead_counts"] = np.arange(sh.UNIT_TYPES, dtype="<u2")
    return proto.encode(proto.MSG_RAW_FRAME, np.array(body), arrays)


def _shard_obs(msg: bytes) -> sh.Obs:
    _, body, arr = proto.decode(msg)
    priv = np.zeros(1, proto.PLAYER_STATE)
    priv["minerals"] = 77
    comp = np.array([(kit.ty("Zerg_Zergling"), 3)], proto.TYPE_COUNT)
    return sh.Obs(int(body["frame"]), np.array([body["self_state"]], proto.PLAYER_STATE), np.array([body["self_score"]], proto.PLAYER_SCORE),
                  np.array(arr["killed_counts"]), np.array(arr["dead_counts"]), np.array(arr["units"], proto.UNIT),
                  np.array(arr["effects"], proto.EFFECT), arr["visibility"].tobytes(), arr["explored"].tobytes(), arr["creep"].tobytes(),
                  priv, comp, np.zeros(0, proto.TYPE_COUNT))


def _units(f: int) -> Builder:
    b = Builder()
    b.add(SELF, "Terran_Command_Center", (10, 10))
    for i in range(3):
        b.add(SELF, "Terran_Marine", (18 + (f // 12) % 5, 18 + i))
    b.add(SELF, "Terran_SCV", (16, 16))
    if f < 40:
        b.add(ENEMY, "Zerg_Zergling", (24, 24))
    b.add(ENEMY, "Zerg_Hatchery", (80, 80))
    return b


def _tensors(o: feat.Obs) -> bytes:
    return b"".join(np.ascontiguousarray(v).tobytes() for v in o.tensors().values())


def test_messages_equal_live_features_030_r1_048_r4():
    gi = kit.game_info()
    meta = _meta(gi, "ab" * 32)
    with feat.Features() as live, feat.Features() as conv:
        live.begin(gi, replay_labels=True)
        conv.begin(feed.game_info_msg(meta), replay_labels=True)
        for k in range(6):
            msg = _live(1 + 6 * k, _units(1 + 6 * k), k)
            o = _shard_obs(msg)
            again = feed.raw_frame_msg(o, np.zeros(0, proto.EVENT), W, H)
            a, b = proto.decode(msg)[2], proto.decode(again)[2]
            for name in ("units", "effects", "visibility", "explored", "creep", "killed_counts", "dead_counts"):
                assert a[name].tobytes() == b[name].tobytes(), name
            assert _tensors(live.step(msg)) == _tensors(conv.step(again))
        _, body, arr = proto.decode(feed.privileged_msg(o))
        assert int(body["enemy"]["minerals"]) == 77 and arr["completed"].tobytes() == o.completed.tobytes()


def test_enemy_view_game_info_swaps_players_048_r4():
    meta = _meta(kit.game_info(), "cd" * 32)
    _, b0, a0 = proto.decode(feed.game_info_msg(meta, feed.SELF))
    _, b1, a1 = proto.decode(feed.game_info_msg(meta, feed.ENEMY))
    assert int(b0["self_player"]) == SELF and int(b1["self_player"]) == ENEMY
    assert list(a1["players"]["is_self"]) == list(a0["players"]["is_enemy"])
    bad = dict(meta, map_hash="00")
    with pytest.raises(sh.ShardError, match="map_hash"):
        feed.game_info_msg(bad)
    with pytest.raises(sh.ShardError, match="game_info"):
        feed.game_info_msg({"rep_sha256": "x"})


def _event_blob(rows) -> bytes:
    cols = {"e.frame": "<u4", "e.view": "u1", "e.kind": "u1", "e.command": "u1", "e.unit_type": "<u2", "e.unit": "<i4", "e.x": "<i4", "e.y": "<i4"}
    keys = list(cols)
    return cpp.shard_pack({k: np.array([r[i] for r in rows], cols[k]).tobytes() for i, k in enumerate(keys)}, 9)


def test_event_window_live_order_048_r4():
    rows = [(1, 0, 1, 0, 0xFFFF, 9, -1, -1), (3, 0, 1, 0, 0xFFFF, 5, -1, -1), (3, 1, 1, 0, 0xFFFF, 4, -1, -1), (5, 0, 0, 0, 0xFFFF, 7, -1, -1),
            (7, 0, 1, 0, 0xFFFF, 2, -1, -1), (7, 0, 2, 0, 0xFFFF, -1, -1, -1), (8, 0, 1, 0, 0xFFFF, 1, -1, -1)]
    ev = feed.Events(_event_blob(rows))
    w = ev.window(0, 1, 7)
    assert [(int(e["kind"]), int(e["unit"])) for e in w] == [(0, 7), (1, 2), (1, 5)]
    assert [int(e["unit"]) for e in ev.window(0, -1, 1)] == [9]
    assert [int(e["unit"]) for e in ev.window(1, 1, 7)] == [4]
    assert ev.window(1, 7, 13).size == 0


def teacher_raws(sel=(3, 4), frames=(8, 20, 32, 44, 56)) -> list:
    return [Raw(f, 0x14, MOVE, False, list(sel), -1, 1000 + 32 * k, 480, bytes(3)) for k, f in enumerate(frames)]


def teacher_busy_raws() -> list:
    attack = kit.action("Attack_Unit")
    return [Raw(20, 0x14, MOVE, False, [2], -1, 900, 480, bytes(3)), Raw(20, 0x14, MOVE, False, [3], -1, 930, 480, bytes(3)),
            Raw(21, 0x14, MOVE, False, [3], -1, 960, 480, bytes(3)), Raw(33, 0x14, MOVE, False, [2], -1, 1000, 480, bytes(3)),
            Raw(34, 0x14, MOVE, False, [4], -1, 1040, 480, bytes(3)), Raw(35, 0x14, attack, False, [3], 7, 0xFFFF, 0xFFFF, bytes(3))]


def teacher_dense_raws(steps: int, s: int = 6) -> list:
    return [Raw(2 + s * k, 0x14, MOVE, False, [2 + j], -1, 640 + 32 * (k % 10), 320 + 32 * j, bytes(3))
            for k in range(1, steps - 4, 3) for j in range(3)]


def teacher_blob(raws, repeats=(19, 43)) -> bytes:
    cols = cpp.shard_unpack(cmd_blob(raws))
    cols[sh.TEACHER_REPEAT] = np.asarray(repeats, "<u4").tobytes()
    return cpp.shard_pack(cols, 9)


def _write_game(folder, seed: int, sel=(2, 3), crowd: bool = False, cmds=None, teacher_col=None, v1: bool = False, key: bytes | None = None,
                record: bytes = b"", **extra):
    if v1 and not (Path(folder) / sh.INDEX).exists():
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / sh.INDEX).write_bytes(sh.index_header(1))
    gi = kit.game_info()
    sha = hashlib.sha256(bytes([seed]) if key is None else key).hexdigest()
    obs = []
    last = 1 + 6 * (STEPS - 1) + 2 * (seed % 3)
    for f in range(1, last + 1, 2):
        own = _shard_obs(_live(f, _units(f), f // 6))
        opp = _shard_obs(_live(f, _units(f + seed), 1))
        obs.append((own.to_bytes(), opp.to_bytes()))
    enc = cpp.ShardEncoder(9)
    for s, o in obs:
        enc.push(s, o)
    bundles = enc.finish()
    enc.close()
    raws = [Raw(7 + 12 * k, 0x14, MOVE, False, list(sel), -1, 640 + 32 * k, 320, bytes(3)) for k in range(5)]
    if crowd:
        raws = sorted(raws + [Raw(8, 0x14, MOVE, False, [k + 2], -1, 100 + 64 * k, 320, bytes(3)) for k in range(3)], key=lambda r: r.frame)
    if cmds is not None:
        raws = list(cmds)
    ev = _event_blob([(41, 0, 1, 0, 0xFFFF, 6, -1, -1), (41, 1, 1, 0, 0xFFFF, 6, -1, -1)])
    meta = make_meta(bytes.fromhex(sha), 0, 1, STEPS, **_meta(gi, sha), observations=len(obs), last_frame=last, bc_apm_low=False, bc_short=False)
    meta.update(extra)
    with sh.BundleFolder(folder) as bf:
        bf.append(sh.PerspectiveData(bytes.fromhex(sha), 0, 1, STEPS, bundles, cmd_blob(raws), ev, meta, teacher_col or b"", record))


def _digest(rows) -> list:
    out = []
    for lane, t, r in rows:
        e = hashlib.sha256(_tensors(r.enemy)).hexdigest() if r.enemy is not None else None
        out.append((r.item.key, r.step, hashlib.sha256(_tensors(r.obs)).hexdigest(), r.label.tobytes(), e,
                    None if r.privileged is None else r.privileged.tobytes(), r.obs_step, hashlib.sha256(_tensors(r.label_obs)).hexdigest(),
                    r.bc_weight, r.bc_excluded))
    return out


def _opt(s=6, **kw):
    return feed.Options(step_frames=s, enemy=True, privileged=True, **kw)


def _run(items, s, state=None, stop=None, steps=4, collect=False, **kw):
    fd = feed.BatchFeed(opt=_opt(s, **kw))
    got = []
    L = ld.ShardLoader.resume(items, state, ARENA, depth=1) if state else ld.ShardLoader.create(items, 5, 2, steps, ARENA, depth=1, step_frames=s)
    with L:
        n = 0
        for b in L:
            got += _digest(list(fd.rows(b))) if collect else _digest(fd.rows(b))
            b.release()
            n += 1
            if stop is not None and n == stop:
                st = L.state()
                break
        else:
            st = None
    fd.close()
    return got, st


@pytest.mark.parametrize("s", [6, 12, 8, 4])
def test_batches_to_features_and_labels_resume_041_r40_048_r1_r10(tmp_path, s):
    for g in (1, 2, 3):
        _write_game(tmp_path / "f", g)
    items = ld.catalog([tmp_path / "f"])
    full, _ = _run(items, s)
    assert len(full) == sum(it.steps(s) for it in items) and {k[0] for k in full} == {it.key for it in items}
    assert sorted({k[1] for k in full}) == list(range(max(it.steps(s) for it in items)))
    head, st = _run(items, s, stop=2)
    tail, _ = _run(items, s, state=st)
    assert head + tail == full
    with pytest.raises(sh.ShardError, match="step length"):
        _run(items, 6 if s != 6 else 12, state=st)
    with feat.Features() as fe:
        r = sh.Reader(tmp_path / "f")
        e = r.entries[0]
        fe.begin(feed.game_info_msg(r.meta(e)), replay_labels=True)
        want, _ = label.steps(fe, label.Commands.from_blob(r.cmd(e)), ld.Item(tmp_path / "f", e, r.meta(e)).steps(s), step_frames=s)
    rows = sorted((k for k in full if k[0] == e.key), key=lambda k: k[1])
    assert any(int(x["action"]) == MOVE for x in want)
    assert len(rows) == len(want)


def test_rows_stay_valid_when_a_batch_is_collected_048_r10(tmp_path):
    for g in (1, 2, 3):
        _write_game(tmp_path / "f", g, crowd=True)
    items = ld.catalog([tmp_path / "f"])
    now, _ = _run(items, 6, steps=8)
    kept, _ = _run(items, 6, steps=8, collect=True)
    assert kept == now


def test_row_obs_step_is_the_label_observation_048_r12(tmp_path):
    _write_game(tmp_path / "f", 1, crowd=True)
    items = ld.catalog([tmp_path / "f"])
    fd = feed.BatchFeed(opt=_opt())
    rows = []
    with ld.ShardLoader.create(items, 5, 1, 32, ARENA, depth=1) as L:
        for b in L:
            rows += [r for _, _, r in fd.rows(b)]
            b.release()
    fd.close()
    by = {r.step: r for r in rows}
    deferred = [r for r in rows if r.obs_step != r.step]
    assert deferred and all(r.obs_step < r.step for r in deferred)
    for r in rows:
        assert r.frame == 1 + 6 * r.step and r.obs.frame == r.frame and r.label_obs.frame == 1 + 6 * r.obs_step
        assert _tensors(r.label_obs) == _tensors(by[r.obs_step].obs)
        assert (r.label_obs is r.obs) == (r.obs_step == r.step)
    assert any(_tensors(r.obs) != _tensors(r.label_obs) for r in deferred)


def _weights(folder, train=False, **kw):
    items = ld.catalog([folder])
    fd = feed.BatchFeed(opt=feed.Options(**kw))
    out = []
    with ld.ShardLoader.create(items, 5, 1, 32, ARENA, depth=1, step_frames=fd.step_frames) as L:
        for b in L:
            out += [(r.step, r.frame, r.bc_weight, int(r.label["weight"]), r.bc_excluded) if not train else (r.step, r.train, r.bc_weight)
                    for _, _, r in fd.rows(b)]
            b.release()
    fd.close()
    return out


def test_cutoff_and_teacher_drop_reach_rows_040_r21_048_r7_r10(tmp_path):
    _write_game(tmp_path / "f", 1, src="botgen", teacher="terran_react")
    _write_game(tmp_path / "t", 2, src="botgen", teacher="terran_tp")
    for folder, want in ((tmp_path / "f", 11_520), (tmp_path / "t", 14_400)):
        it = ld.catalog([folder])[0]
        vf = feed.ViewFeed(it, None)
        assert vf.cutoff == want
        vf.close()
    tiny = {"terran_react": 37, "terran_tp": 49}
    for folder, cut in ((tmp_path / "f", 37), (tmp_path / "t", 49)):
        rows = _weights(folder, cutoff_of=lambda m: tiny[m["teacher"]])
        assert [w for _, _, w, _, _ in rows] == [1 if f < cut else 0 for _, f, _, _, _ in rows]
    base = _weights(tmp_path / "f")
    assert all(w == 1 for _, _, w, _, _ in base)
    cut = _weights(tmp_path / "f", cutoff_of=lambda m: 37)
    assert [w for _, f, w, _, _ in cut] == [1 if f < 37 else 0 for _, f, _, _, _ in cut]
    _write_game(tmp_path / "d", 3, teacher_col=teacher_blob(teacher_raws(), repeats=(19,)))
    drop = _weights(tmp_path / "d")
    assert [w for s, _, w, _, _ in drop] == [0 if s == 3 else 1 for s, _, _, _, _ in drop]
    assert all(lw == 1 for _, _, _, lw, _ in drop)


def test_bc_exclusion_marks_every_row_040_r19_r30_048_r10(tmp_path):
    _write_game(tmp_path / "a", 1, bc_excluded="old_model_world_only")
    rows = _weights(tmp_path / "a")
    assert all(w == 0 and x == ("old_model_world_only",) for _, _, w, _, x in rows)
    assert any(lw == 1 for _, _, _, lw, _ in rows)
    _write_game(tmp_path / "b", 2, sel=(999,))
    rows = _weights(tmp_path / "b")
    assert all(w == 0 and feed.INVALID_RATIO in x for _, _, w, _, x in rows)
    assert all(x == () for *_, x in _weights(tmp_path / "b", validity_prepass=False))


def test_enemy_race_mask_share_and_fixed_041_r8_030_r11():
    shas = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(4000)]
    m = [feed.enemy_race_masked(h, 1, 0.05) for h in shas]
    assert 0.035 < sum(m) / len(m) < 0.065
    assert m == [feed.enemy_race_masked(h, 1, 0.05) for h in shas]
    assert m != [feed.enemy_race_masked(h, 2, 0.05) for h in shas]
    assert not any(feed.enemy_race_masked(h, 1, 0.0) for h in shas)


def test_event_order_is_the_bridge_rule_010_r4():
    ev = np.zeros(7, proto.EVENT)
    rows = [(6, 3, 9), (5, -1, 40), (1, 7, 0), (7, 2, 5), (6, 1, 12), (5, -1, 10), (0, -1, 0)]
    for i, (k, u, x) in enumerate(rows):
        ev[i]["kind"], ev[i]["unit"], ev[i]["x"], ev[i]["y"] = k, u, x, 0
    n = cpp.load().ur_events_sort(cpp._ptr(ev), ev.size)
    got = [(int(e["kind"]), int(e["unit"]), int(e["x"])) for e in ev[:n]]
    assert got == [(1, 7, 0), (5, -1, 10), (5, -1, 40), (6, 1, 12), (6, 3, 9), (7, 2, 5)]


def test_branch_rows_before_the_decision_step_not_trained_040_r5(tmp_path):
    trunk = hashlib.sha256(b"trunk").hexdigest()
    _write_game(tmp_path / "f", 1, src="branch", trunk=trunk, branch_frame=20)
    first = ld.branch_first_step({"branch_frame": 20}, 6)
    assert first == 3
    rows = _weights(tmp_path / "f", train=True)
    assert [(s, tr) for s, tr, _ in rows] == [(s, s >= first) for s, _, _ in rows]
    assert all(w == 0 for s, _, w in rows if s < first) and any(w == 1 for s, _, w in rows if s >= first)
    for s in (12, 8):
        rows = _weights(tmp_path / "f", train=True, step_frames=s)
        f = ld.branch_first_step({"branch_frame": 20}, s)
        assert [tr for _, tr, _ in rows] == [k >= f for k, _, _ in rows]


def test_enemy_race_mask_matches_old_rust_values_030_r11():
    a = "2b29ca298aa9f0493b0a3d73be7c9956e594c01e2526c9248d3ec88dc8782681"
    fixed = [("0" * 64, 1, 0.37850404358068623), (a, 1, 0.6099879912927021), (a, 7, 0.7548367545105485),
             ("79be9e03bd0d8c6bc5c0b39783303b3667133055b4fc7b747235d39b43d2984d", 1, 0.4715614642894811),
             ("f" * 64, 12345678901234, 0.16522983633576194)]
    for h, seed, want in fixed:
        assert feed.game_unit(h, seed, feed.RACE_MASK_SALT) == want
    shas = [format(i * 0x9E3779B97F4A7C15, "064x") for i in range(2000)]
    masked = [h for h in shas if feed.enemy_race_masked(h, 1, 0.05)]
    assert len(masked) == 107 and masked[0] == "00000000000000000000000000000000000000000000000e36fbefaa6fb125e3"
