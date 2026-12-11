import ctypes
import hashlib
import json
import sys

import numpy as np
import pytest

import feat_kit as kit
from feat_kit import ENEMY, SELF
from uranium import cpp, feat, label, proto, tables
from uranium import shard as sh
from uranium import wmlabel as wl
from uranium.shard.feed import Events, raw_frame_msg

pytestmark = pytest.mark.cpp

CROSS = cpp.ROOT / "tests" / "fixtures" / "wmlabel_cross_062_ac2.json"
W = H = 64
S = 6
ATTACK_FRAME, STARTING_ATTACK = 1 << 16, 1 << 17
MOVE, ATTACK_U, TRAIN, BUILD_RAX, STOP = (kit.action(n) for n in ("Move_Pos", "Attack_Unit", "Train_Marine", "Build_Barracks", "Stop"))
OP_BUILD = tables.replay_orders()["build"]["opcode"]
EV_ENGAGE, EV_ARRIVE, EV_COMPLETE, EV_LOAD = range(4)


@pytest.fixture(scope="module")
def ctx():
    with wl.Context() as c:
        yield c


def game_info(size=(W, H), starts=((2, 2), (50, 50)), blocked=()) -> bytes:
    w, h = size
    walk = np.ones((h * 4, w * 4), np.uint8)
    for x, y in blocked:
        walk[y * 4:(y + 1) * 4, x * 4:(x + 1) * 4] = 0
    players = np.zeros(2, proto.PLAYER)
    players[0] = (SELF, 1, 1, 0, starts[0][0], starts[0][1], b"a")
    players[1] = (ENEMY, 0, 0, 1, starts[1][0], starts[1][1], b"b")
    body = np.zeros(1, proto.GAME_INFO)
    body[0]["map_name"] = b"synthetic"
    body[0]["width_tiles"], body[0]["height_tiles"], body[0]["self_player"] = w, h, SELF
    arrays = {"players": players, "walkable": proto.pack_bits(walk.reshape(-1)), "buildable": proto.pack_bits(np.ones(w * h, np.uint8)),
              "ground_height": np.zeros(w * h, np.uint8), "start_locations": np.array(list(starts), proto.TILE)}
    return proto.encode(proto.MSG_GAME_INFO, body, arrays)


def unit(uid: int, owner: int, name: str, px: int, py: int, flags: int = kit.COMPLETED, **kw) -> np.ndarray:
    t = kit.utype(name)
    u = np.zeros(1, proto.UNIT)
    u["id"], u["owner"], u["type"], u["x"], u["y"] = uid, owner, t["id"], px, py
    u["hp"], u["shield"] = min(t["max_hp"], 65535), t["max_shields"]
    u["order"] = kit.order("None")
    for k in proto.UNIT_ID_FIELDS:
        u[k] = -1
    u["order_x"] = u["order_y"] = -1
    u["flags"] = flags
    u["build_queue"] = kit.ty("None")
    for k, v in kw.items():
        u[k] = v
    return u


def obs(frame: int, units, size=(W, H), state=None, priv=None, completed=(), producing=(), vis: bytes | None = None) -> bytes:
    w, h = size
    g = (w * h + 7) // 8
    vis = b"\xff" * g if vis is None else vis
    us = np.concatenate(units) if len(units) else np.zeros(0, proto.UNIT)
    us = us[np.argsort(us["id"], kind="stable")]
    st = np.zeros(1, proto.PLAYER_STATE) if state is None else state
    pv = np.zeros(1, proto.PLAYER_STATE) if priv is None else priv
    tc = lambda rows: np.array(list(rows), proto.TYPE_COUNT) if rows else np.zeros(0, proto.TYPE_COUNT)
    z = np.zeros(sh.UNIT_TYPES, "<u2")
    return sh.Obs(frame, st, np.zeros(1, proto.PLAYER_SCORE), z, z.copy(), us, np.zeros(0, proto.EFFECT), vis, b"\xff" * g, bytes(g), pv,
                  tc(completed), tc(producing)).to_bytes()


def frames(last: int, fn) -> list:
    return [fn(f) for f in range(1, last + 1, 2)]


EVENT_COLS = (("frame", "<u4"), ("view", "u1"), ("kind", "u1"), ("command", "u1"), ("unit_type", "<u2"), ("unit", "<i4"), ("x", "<i4"),
              ("y", "<i4"))


def event_blob(rows=()) -> bytes:
    return cpp.shard_pack({f"e.{k}": np.array([r[i] for r in rows], dt).tobytes() for i, (k, dt) in enumerate(EVENT_COLS)}, 9)


def make(ctx, timeline, n_steps, cmds=(), *, gi=None, pre=None, result=wl.RESULT_WIN, term_known=True, self_state=False, events=None):
    g = wl.Game(ctx, gi or game_info(), label.Commands.from_rows(list(cmds)), n_steps, result=result, term_known=term_known, pre=pre,
                events=event_blob() if events is None else events, self_state=self_state)
    for s, o in timeline:
        g.push_obs(s, o)
    return g.finish()


def rows(ctx, g, n=None, sym=0, self_=False, **kw):
    n = g.n_steps if n is None else n
    want = [k for k in wl.OUT_FIELDS if self_ or k not in wl.SELF_OUTPUTS]
    return wl.targets(ctx, [g], np.zeros(n, np.uint32), np.arange(n, dtype=np.uint32), np.full(n, sym, np.uint32), want=want, **kw)


def bits_at(g) -> dict:
    f, b = g.frame_events()
    return {int(x): int(y) for x, y in zip(f, b) if y}


def in_interval(frame: int, t: int, k: int) -> bool:
    return 1 + S * t < frame <= 1 + S * (t + k)


def test_layout_matches_062_ac1():
    assert wl.layout_mismatches() == []


def test_dims(ctx):
    d = ctx.dims
    assert (d["privileged"], d["self_scalar"], d["self_visible"], d["self_map"], d["actions"]) == (383, 449, 134, 1664, 101)
    assert d["distance"] == (1, 8, 32) and d["summary"] == (8, 32)


def test_engage_both_views_and_intervals_035_ac2(ctx):
    def at(f):
        me = unit(1, SELF, "Terran_Marine", 320, 320)
        ling = unit(2, ENEMY, "Zerg_Zergling", 340, 320)
        buddy = unit(3, SELF, "Terran_Marine", 300, 320)
        if f == 31:
            me["flags"] |= ATTACK_FRAME
            me["order_target"] = 2
        if f == 33:
            me["flags"] |= ATTACK_FRAME
            me["order_target"] = 3
        if f == 35:
            me["order_target"] = 2
        own = obs(f, [me, ling, buddy])
        if f == 61:
            ling["flags"] |= STARTING_ATTACK
            ling["order_target"] = 1
        return own, obs(f, [me, ling])

    g = make(ctx, frames(121, at), 21)
    assert bits_at(g) == {31: 0x11, 61: 0x11}
    out = rows(ctx, g)
    for t in range(21):
        for d, k in enumerate(wl.DISTANCES):
            want = in_interval(31, t, k) or in_interval(61, t, k)
            assert out["event"][t, d, EV_ENGAGE] == want, (t, k)
        assert out["opp_event"][t, EV_ENGAGE] == (1 + S * t >= 31)


def test_engage_uses_order_target_not_move_target_035_ac2(ctx):
    def at(f):
        me = unit(1, SELF, "Terran_Marine", 320, 320)
        ling = unit(2, ENEMY, "Zerg_Zergling", 340, 320)
        if f == 31:
            me["flags"] |= ATTACK_FRAME
            me["target"] = 2
        return obs(f, [me, ling]), obs(f, [ling])

    assert bits_at(make(ctx, frames(61, at), 11)) == {}


def test_engage_excludes_repair_and_gather_035_ac2(ctx):
    def at(f):
        scv = unit(1, SELF, "Terran_SCV", 320, 320, flags=kit.COMPLETED | (ATTACK_FRAME if f in (21, 41) else 0))
        scv["order_target"] = 3 if f == 21 else 4
        bunker = unit(3, SELF, "Terran_Bunker", 360, 320)
        mineral = unit(4, 11, "Resource_Mineral_Field", 400, 320)
        ling = unit(5, ENEMY, "Zerg_Zergling", 600, 600)
        return obs(f, [scv, bunker, mineral, ling]), obs(f, [ling])

    assert bits_at(make(ctx, frames(61, at), 11)) == {}


def pre_with(bases):
    return feat.Precompute(base_locs=[tuple(b) for b in bases])


def test_regions_ground_distance_natural(ctx):
    wall = [(8, y) for y in range(0, 40)]
    gi = game_info(starts=((2, 2), (50, 50)), blocked=wall)
    pre = pre_with([(2, 2), (50, 50), (14, 2), (2, 24), (44, 50)])
    g = make(ctx, frames(7, lambda f: (obs(f, []), obs(f, []))), 2, gi=gi, pre=pre)
    r = g.regions()
    assert r["main_x"] == (2 * 32 + 64, 50 * 32 + 64) and r["main_y"] == (2 * 32 + 48, 50 * 32 + 48)
    assert r["has_natural"] == (1, 1)
    assert (r["natural_x"][0], r["natural_y"][0]) == (2 * 32 + 64, 24 * 32 + 48)
    assert (r["natural_x"][1], r["natural_y"][1]) == (44 * 32 + 64, 50 * 32 + 48)
    g = make(ctx, frames(7, lambda f: (obs(f, []), obs(f, []))), 2, gi=game_info(starts=((2, 2), (50, 50))), pre=pre)
    assert (g.regions()["natural_x"][0], g.regions()["natural_y"][0]) == (14 * 32 + 64, 2 * 32 + 48)
    g = make(ctx, frames(7, lambda f: (obs(f, []), obs(f, []))), 2)
    assert g.regions()["has_natural"] == (0, 0) and g.regions()["has_main"] == (1, 1)


def test_arrival_rules_035_ac2(ctx):
    pre = pre_with([(2, 2), (50, 50), (2, 24), (44, 50)])
    nat = (2 * 32 + 64, 24 * 32 + 48)
    far = (30 * 32, 30 * 32)

    def at(f):
        ling_pos = nat if 43 <= f < 61 or f >= 81 else far
        opp = [unit(10, ENEMY, "Zerg_Zergling", ling_pos[0] + 380, ling_pos[1]),
               unit(11, ENEMY, "Zerg_Drone", 128, 112),
               unit(12, ENEMY, "Zerg_Mutalisk", 128, 112),
               unit(13, ENEMY, "Terran_Marine", 130, 112, loaded_in=14),
               unit(14, ENEMY, "Terran_Dropship", 130, 112),
               unit(15, ENEMY, "Zerg_Spawning_Pool", 140, 140)]
        mine = unit(20, SELF, "Terran_Marine", 50 * 32 + 64 + 100 if f >= 101 else 600, 50 * 32 + 48)
        return obs(f, [mine]), obs(f, opp + [mine])

    g = make(ctx, frames(121, at), 21, pre=pre)
    assert bits_at(g) == {43: 1 << EV_ARRIVE, 81: 1 << EV_ARRIVE, 101: 1 << (4 + EV_ARRIVE)}
    out = rows(ctx, g)
    assert [t for t in range(21) if out["event"][t, 0, EV_ARRIVE]] == [6, 13]
    assert [t for t in range(21) if out["opp_event"][t, EV_ARRIVE]] == list(range(17, 21))


def test_arrival_present_at_start_is_not_an_event(ctx):
    def at(f):
        return obs(f, []), obs(f, [unit(10, ENEMY, "Zerg_Zergling", 128, 112)])

    assert bits_at(make(ctx, frames(31, at), 6)) == {}


def test_completion_and_load_035_ac2(ctx):
    def at(f):
        own = [unit(5, SELF, "Terran_Barracks", 400, 400, flags=kit.COMPLETED if f >= 51 else 0),
               unit(6, SELF, "Terran_Command_Center", 200, 200),
               unit(7, SELF, "Terran_Comsat_Station", 260, 200, flags=kit.COMPLETED if f >= 71 else kit.CONSTRUCTING),
               unit(8, SELF, "Terran_Marine", 300, 300, flags=kit.COMPLETED if f >= 21 else 0),
               unit(30, SELF, "Terran_Bunker", 500, 500),
               unit(31, SELF, "Terran_Marine", 500, 500, loaded_in=30 if f >= 91 else -1),
               unit(32, SELF, "Terran_Marine", 500, 500, flags=kit.COMPLETED | (kit.LOADED if f >= 95 else 0))]
        if f >= 81:
            own.append(unit(9, SELF, "Terran_Supply_Depot", 600, 600))
        opp = [unit(40, ENEMY, "Zerg_Spawning_Pool", 1500, 1500, flags=kit.COMPLETED if f >= 111 else 0)]
        return obs(f, own), obs(f, opp)

    g = make(ctx, frames(121, at), 21)
    assert bits_at(g) == {51: 1 << EV_COMPLETE, 71: 1 << EV_COMPLETE, 91: 1 << EV_LOAD, 95: 1 << EV_LOAD, 111: 1 << (4 + EV_COMPLETE)}
    out = rows(ctx, g)
    assert [t for t in range(21) if out["opp_event"][t, EV_COMPLETE]] == list(range(19, 21))


def test_opponent_events_exclude_future_036_ac2(ctx):
    def at(f, late):
        opp = [unit(40, ENEMY, "Zerg_Spawning_Pool", 1500, 1500, flags=kit.COMPLETED if f >= late else 0)]
        return obs(f, []), obs(f, opp)

    a = rows(ctx, make(ctx, frames(121, lambda f: at(f, 61)), 21))["opp_event"]
    b = rows(ctx, make(ctx, frames(121, lambda f: at(f, 115)), 21))["opp_event"]
    assert np.array_equal(a[:10], b[:10])
    assert a[:, EV_COMPLETE].tolist() == [int(1 + S * t >= 61) for t in range(21)]


def test_termination_valid_result_masks_035_r9(ctx):
    tl = frames(121, lambda f: (obs(f, []), obs(f, [])))
    out = rows(ctx, make(ctx, tl, 21, result=wl.RESULT_LOSS, term_known=False))
    for t in range(21):
        for d, k in enumerate(wl.DISTANCES):
            assert out["valid"][t, d] == (t + k <= 20)
            assert out["term"][t, d] == (t < 20 <= t + k)
    assert set(out["term_mask"].tolist()) == {0} and set(out["result"].tolist()) == {wl.RESULT_LOSS}
    tl2 = frames(125, lambda f: (obs(f, []), obs(f, [])))
    assert rows(ctx, make(ctx, tl2, 21))["term"][19].tolist() == [1, 1, 1]


def test_outcome_from_meta():
    assert wl.outcome({"end_reason": "surrender", "result": 1}) == (wl.RESULT_WIN, True)
    assert wl.outcome({"end_reason": "natural", "result": -1}) == (wl.RESULT_LOSS, True)
    assert wl.outcome({"end_reason": "time_limit", "result": 0}) == (wl.RESULT_NONE, False)
    assert wl.outcome({"end_reason": "time_limit", "result": 1}) == (wl.RESULT_NONE, False)
    assert wl.outcome({"end_reason": "unknown", "result": 0}) == (wl.RESULT_NONE, False)
    assert wl.outcome({"end_reason": "natural", "result": 0}) == (wl.RESULT_DRAW, True)
    assert wl.outcome({"end_reason": "natural", "result": 2}) == (wl.RESULT_NONE, True)


def test_time_limit_masks_result_and_term_k452(ctx):
    result, term_known = wl.outcome({"end_reason": "time_limit", "result": 0})
    tl = frames(31, lambda f: (obs(f, []), obs(f, [])))
    out = rows(ctx, make(ctx, tl, 6, result=result, term_known=term_known))
    assert set(out["result"].tolist()) == {255} and set(out["term_mask"].tolist()) == {0}


def test_privileged_raw_layout(ctx):
    obs_t = tables.observed()

    def at(f):
        pv = np.zeros(1, proto.PLAYER_STATE)
        pv["minerals"], pv["gas"], pv["supply_used"], pv["supply_total"] = f, -5, 30, 900
        pv["upgrades"][0, 3] = 2
        pv["tech"] = 1 << 5
        return obs(f, [], priv=pv, completed=[(obs_t[1], 3)], producing=[(obs_t[2], f % 7)]), obs(f, [])

    out = rows(ctx, make(ctx, frames(61, at), 11))
    for t in range(11):
        p = out["priv"][t]
        f = 1 + S * t
        assert p[:5].tolist() == [f, 0, 30, 900, 400]
        assert p[5 + 3] == 2 and p[5 + 63 + 5] == 1 and p[5:5 + 63].sum() == 2 and p[68:115].sum() == 1
        assert p[tables.priv_col(obs_t[1])] == 3 and p[tables.priv_col(obs_t[2], True)] == f % 7
        assert p[115:].sum() == 3 + f % 7


def test_bins_int_and_neighbor_split(ctx):
    tb = wl.BinTable([wl.BIN_INT, wl.BIN_REPS], [4, 3], [[], [0.0, 10.0, 30.0]])
    v = np.array([[-2, -1], [1, 0], [3, 5], [9, 10], [2.5, 20], [3, 30], [3, 99]], np.float32)
    b, w = tb.bin(v)
    assert b[:, 0].tolist() == [0, 1, 3, 3, 2, 3, 3] and w[:, 0].tolist() == [0] * 7
    assert b[:, 1].tolist() == [0, 0, 0, 1, 1, 2, 2]
    assert np.allclose(w[:, 1], [0, 0, 0.5, 0, 0.5, 0, 0])
    with pytest.raises(wl.WmError, match="increasing"):
        wl.BinTable([wl.BIN_REPS], [2], [[1.0, 1.0]]).bin(np.zeros((1, 1)))
    tl = frames(13, lambda f: (obs(f, []), obs(f, [])))
    with pytest.raises(wl.WmError, match="383"):
        rows(ctx, make(ctx, tl, 3), priv_bins=tb)


def test_priv_bins_in_batch_match_bin_call(ctx):
    n = ctx.dims["privileged"]
    tb = wl.BinTable([wl.BIN_REPS] * 2 + [wl.BIN_INT] * (n - 2), [3] * 2 + [5] * (n - 2), [[0.0, 50.0, 200.0]] * 2 + [[]] * (n - 2))

    def at(f):
        pv = np.zeros(1, proto.PLAYER_STATE)
        pv["minerals"], pv["gas"] = 7 * f, 3 * f
        return obs(f, [], priv=pv), obs(f, [])

    out = rows(ctx, make(ctx, frames(61, at), 11), priv_bins=tb)
    b, w = tb.bin(out["priv"].astype(np.float32))
    assert np.array_equal(b, out["priv_bin"]) and np.array_equal(w, out["priv_w"])


def cell(tx, ty):
    return (ty // 16) * 8 + tx // 16


def test_action_summary_original_time_048_ac9(ctx):
    sel = [1]
    cmds = [{"frame": f, "action": TRAIN, "sel": [5], "target": -1, "x": 0xFFFF, "y": 0xFFFF, "queued": 0, "op": 0} for f in (7, 9, 11)]
    cmds += [{"frame": 31, "action": MOVE, "sel": sel, "target": -1, "x": 40 * 32 + 5, "y": 3 * 32, "queued": 1, "op": 0},
             {"frame": 37, "action": ATTACK_U, "sel": sel, "target": 2, "x": 0, "y": 0, "queued": 0, "op": 0},
             {"frame": 43, "action": BUILD_RAX, "sel": [3], "target": -1, "x": 20, "y": 33, "queued": 0, "op": OP_BUILD}]

    def at(f):
        u = [unit(1, SELF, "Terran_Marine", 320, 320), unit(2, ENEMY, "Zerg_Zergling", 1100 if f < 40 else 30, 900),
             unit(3, SELF, "Terran_SCV", 200, 200), unit(5, SELF, "Terran_Barracks", 400, 400)]
        return obs(f, u), obs(f, [])

    g = make(ctx, frames(121, at), 21, cmds)
    lab = g.labels()
    emitted = [(i, int(s["action"]), int(s["obs_step"])) for i, s in enumerate(lab) if s["kind"] == label.KIND_CMD]
    assert emitted == [(1, TRAIN, 1), (2, TRAIN, 1), (3, TRAIN, 1), (5, MOVE, 5), (6, ATTACK_U, 6), (7, BUILD_RAX, 7)]
    for sym in (0, feat.FLIP_X, feat.FLIP_Y, feat.FLIP_X | feat.FLIP_Y):
        out = rows(ctx, g, sym=sym)
        fx = (lambda x, fw: W - x - fw) if sym & feat.FLIP_X else (lambda x, fw: x)
        fy = (lambda y, fh: H - y - fh) if sym & feat.FLIP_Y else (lambda y, fh: y)
        px = (lambda x: W * 32 - x) if sym & feat.FLIP_X else (lambda x: x)
        py = (lambda y: H * 32 - y) if sym & feat.FLIP_Y else (lambda y: y)
        c_move = cell(fx(40, 1), fy(3, 1))
        c_att = cell(min(px(1100) // 32, W - 1), min(py(900) // 32, H - 1))
        c_rax = cell(fx(20, 4), fy(33, 3))
        assert out["act_cell"].tolist() == [64, 64, 64, 64, 64, c_move, c_att, c_rax] + [64] * 13
        for t in range(21):
            for s_, k in enumerate(wl.SUMMARIES):
                cnt, cel = out["sum_count"][t, s_], out["sum_cell"][t, s_]
                want = [(a, c) for (st, a, o), c in zip(emitted, [64, 64, 64, c_move, c_att, c_rax]) if t <= o < t + k]
                assert cnt.sum() == len(want) and cel.sum() == len(want)
                for a in {a for a, _ in want}:
                    assert cnt[a] == sum(1 for x, _ in want if x == a)
                for c in {c for _, c in want}:
                    assert cel[c] == sum(1 for _, x in want if x == c)


def test_coarse_cell_none_where_feed_target_loc_is_none_035_r8(ctx):
    cmds = [{"frame": 31, "action": BUILD_RAX, "sel": [3], "target": -1, "x": W - 2, "y": 10, "queued": 0, "op": OP_BUILD},
            {"frame": 37, "action": MOVE, "sel": [1], "target": -1, "x": W * 32 + 40, "y": 3 * 32, "queued": 0, "op": 0},
            {"frame": 43, "action": BUILD_RAX, "sel": [3], "target": -1, "x": W - 4, "y": H - 3, "queued": 0, "op": OP_BUILD}]
    tl = frames(61, lambda f: (obs(f, [unit(1, SELF, "Terran_Marine", 320, 320), unit(3, SELF, "Terran_SCV", 200, 200)]), obs(f, [])))
    g = make(ctx, tl, 11, cmds)
    assert [int(s["obs_step"]) for s in g.labels() if s["kind"] == label.KIND_CMD] == [5, 6, 7]
    for sym in (0, feat.FLIP_X, feat.FLIP_Y, feat.FLIP_X | feat.FLIP_Y):
        got = rows(ctx, g, sym=sym)["act_cell"][5:8].tolist()
        edge = cell(W - 2, 10) if sym == 0 else wl.COARSE_NONE
        assert got == [edge, wl.COARSE_NONE, cell(0 if sym & feat.FLIP_X else W - 4, 0 if sym & feat.FLIP_Y else H - 3)], sym


def test_deferred_command_counts_at_original_step_048_ac9(ctx):
    cmds = [{"frame": f, "action": TRAIN, "sel": [5], "target": -1, "x": 0xFFFF, "y": 0xFFFF, "queued": 0, "op": 0} for f in (7, 8, 9, 10)]
    tl = frames(61, lambda f: (obs(f, [unit(5, SELF, "Terran_Barracks", 400, 400)]), obs(f, [])))
    g = make(ctx, tl, 11, cmds)
    out = rows(ctx, g)
    assert [int(s["obs_step"]) for s in g.labels() if s["kind"] == label.KIND_CMD] == [1, 1, 1, 1]
    assert out["sum_count"][1, 0, TRAIN] == 4 and out["sum_count"][2, 0, TRAIN] == 0 and out["sum_count"][0, 0, TRAIN] == 4


def test_push_order_and_mid_required(ctx):
    events = cpp.shard_pack({f"e.{k}": b"" for k in ("frame", "view", "kind", "command", "unit_type", "unit", "x", "y")}, 9)
    g = wl.Game(ctx, game_info(), label.Commands.from_rows([]), 3, result=0, term_known=True, events=events)
    g.push_obs(obs(1, []), obs(1, []))
    with pytest.raises(wl.WmError, match="expected 3"):
        g.push_obs(obs(7, []), obs(7, []))
    g2 = wl.Game(ctx, game_info(), label.Commands.from_rows([]), 3, result=0, term_known=True)
    for f in (1, 3, 5, 7):
        g2.push_obs(obs(f, []), obs(f, []))
    with pytest.raises(wl.WmError, match="never pushed"):
        g2.finish()


def ref_self_scalars(frame: int, st, units, max_seen: dict) -> list:
    p = st[0]
    out = [frame, frame, max(int(p["minerals"]), 0), max(int(p["gas"]), 0), int(p["supply_used"]), int(p["supply_total"]),
           min(400, int(p["supply_total"]))]
    out += [int(x) for x in p["upgrades"]]
    out += [(int(p["tech"]) >> i) & 1 for i in range(47)] + [(int(p["researching"]) >> i) & 1 for i in range(47)]
    out += [(int(p["upgrading"]) >> i) & 1 for i in range(63)]
    own = [u for u in units if int(u["owner"]) == SELF]
    for ty in tables.terran():
        done = sum(1 for u in own if int(u["type"]) == ty and int(u["flags"]) & kit.COMPLETED)
        making = sum(1 for u in own if int(u["type"]) == ty and not int(u["flags"]) & kit.COMPLETED)
        making += sum(int(q) == ty for u in own for q in u["build_queue"])
        out += [done, making]
    out += [max_seen.get(ty, 0) for ty in tables.observed()]
    return out


def test_self_state_independent_reference_035_ac2(ctx):
    obs_t = tables.observed()
    ling, pool = kit.ty("Zerg_Zergling"), kit.ty("Zerg_Spawning_Pool")
    marine = kit.ty("Terran_Marine")
    left = proto.pack_bits(np.array([[1 if x < 32 else 0 for x in range(W)] for _ in range(H)], np.uint8).reshape(-1))

    def units_at(f):
        st = np.zeros(1, proto.PLAYER_STATE)
        st["minerals"], st["gas"], st["supply_used"], st["supply_total"] = 50 + f, -3, 8, 900
        st["upgrades"][0, 1] = 1
        st["tech"], st["researching"], st["upgrading"] = 1 << 4, 1 << 3, 1 << 60
        rax = unit(4, SELF, "Terran_Barracks", 20 * 32 + 64, 10 * 32 + 48)
        rax["build_queue"][0, :2] = marine
        u = [unit(1, SELF, "Terran_Command_Center", 2 * 32 + 64, 2 * 32 + 48), unit(2, SELF, "Terran_Marine", 400, 400),
             unit(3, SELF, "Terran_Marine", 420, 400, flags=0), rax]
        if f >= 31:
            u += [unit(10, ENEMY, "Zerg_Zergling", 300, 900), unit(11, ENEMY, "Zerg_Zergling", 320, 900)]
        if f >= 61:
            u = u[:-1]
        if f < 31:
            u.append(unit(20, ENEMY, "Zerg_Spawning_Pool", 40 * 32 + 48, 40 * 32 + 32))
        return st, u

    def at(f):
        st, u = units_at(f)
        return obs(f, u, state=st, vis=left.tobytes() if f >= 31 else None), obs(f, [])

    tl = frames(91, at)
    destroy = event_blob([(20, 1, 1, 0, pool, 20, 0, 0), (50, 0, 1, 0, pool, 20, 0, 0)])
    g = make(ctx, tl, 16, self_state=True, events=destroy)
    out = rows(ctx, g, self_=True)
    kept = rows(ctx, make(ctx, tl, 16, self_state=True), self_=True)
    fe = feat.Features()
    fe.begin(game_info(), None, 0, replay_labels=True)
    ev = Events(destroy)
    max_seen = {}
    for t in range(16):
        f = 1 + S * t
        st, u = units_at(f)
        u = np.concatenate(u)
        for ty in {int(x["type"]) for x in u if int(x["owner"]) == ENEMY}:
            max_seen[ty] = max(max_seen.get(ty, 0), sum(1 for x in u if int(x["owner"]) == ENEMY and int(x["type"]) == ty))
        assert out["self_scalar"][t].tolist() == ref_self_scalars(f, st, u, max_seen)
        vis_want = np.zeros(len(obs_t), np.uint16)
        for x in u:
            if int(x["owner"]) == ENEMY:
                vis_want[obs_t.index(int(x["type"]))] += 1
        assert np.array_equal(out["self_visible"][t], vis_want)
        mp = out["self_map"][t]
        assert mp[9].tolist() == [[1.0] * 4 + [0.0] * 4] * 4 + [[0.0] * 8] * 4
        assert mp[10].tolist() == [[1.0] * 4 + [0.0] * 4] * 4 + [[0.0] * 8] * 4 if f < 31 else [[1.0] * 2 + [0.0] * 6] * 4 + [[0.0] * 8] * 4
        assert mp[14][0, 0] == np.float32(12 / 256) and mp[14][0, 1] == np.float32(12 / 256) and mp[14][1, 0] == 0
        remembered = f < 55
        assert (mp[15][2, 2] > 0) == remembered and (kept["self_map"][t][15][2, 2] > 0)
        own = sh.parse_obs(tl[3 * t][0])[0]
        o = fe.step(raw_frame_msg(own, ev.window(0, f - S if t else -1, f), W, H))
        sc, vi, m2 = wl.self_state(ctx, fe, o)
        assert np.array_equal(sc, out["self_scalar"][t]) and np.array_equal(vi, out["self_visible"][t])
        assert np.array_equal(m2, mp) and np.array_equal(o.type_mask, out["self_mask"][t])
    fe.close()
    with pytest.raises(wl.WmError, match="augmented"):
        rows(ctx, g, sym=feat.FLIP_X, self_=True)
    with pytest.raises(wl.WmError, match="without self state"):
        rows(ctx, make(ctx, tl, 16), self_=True)


def test_arrival_radius_boundary_035_ac2(ctx):
    def at(dx):
        return lambda f: (obs(f, []), obs(f, [unit(10, ENEMY, "Zerg_Zergling", 128 + dx if f >= 21 else 1500, 112)]))

    assert bits_at(make(ctx, frames(61, at(384)), 11)) == {21: 1 << EV_ARRIVE}
    assert bits_at(make(ctx, frames(61, at(385)), 11)) == {}


def test_opponent_arrival_uses_own_sight_036(ctx):
    def at(f):
        mine = unit(20, SELF, "Terran_Marine", 50 * 32 + 64 + 100, 50 * 32 + 48)
        return obs(f, [mine] if f >= 41 else []), obs(f, [mine])

    assert bits_at(make(ctx, frames(61, at), 11)) == {41: 1 << (4 + EV_ARRIVE)}


def test_unknown_game_flags_rejected(ctx):
    gi = np.frombuffer(game_info(), np.uint8)
    rec = label.Commands.from_rows([]).rec()
    spec = np.zeros(1, wl.GAME_SPEC)
    spec[0]["game_info"], spec[0]["game_info_len"], spec[0]["cmds"] = gi.ctypes.data, gi.size, rec.ctypes.data
    spec[0]["step_frames"], spec[0]["n_steps"], spec[0]["flags"], spec[0]["result"] = wl.STEP_FRAMES, 3, 2, wl.RESULT_WIN
    h = ctypes.c_void_p()
    with pytest.raises(wl.WmError, match="unknown game flags"):
        wl._check(wl.lib().ur_wm_game_new(ctx.handle, wl._ptr(spec), ctypes.byref(h)), "ur_wm_game_new")


def test_events_past_last_step_035_r9(ctx):
    def at(f):
        return obs(f, [unit(5, SELF, "Terran_Barracks", 400, 400, flags=kit.COMPLETED if f >= 123 else 0)]), obs(f, [])

    g = make(ctx, frames(125, at), 21)
    assert bits_at(g) == {123: 1 << EV_COMPLETE}
    out = rows(ctx, g)
    assert out["event"][20, :, EV_COMPLETE].tolist() == [1, 1, 1] and out["valid"][20].tolist() == [0, 0, 0]
    assert out["event"][19, :, EV_COMPLETE].tolist() == [0, 1, 1] and out["event"][12, :, EV_COMPLETE].tolist() == [0, 0, 1]


def test_missing_unit_target_cell_is_none_035(ctx):
    cmds = [{"frame": 7, "action": ATTACK_U, "sel": [1], "target": 99, "x": 0, "y": 0, "queued": 0, "op": 0}]
    tl = frames(31, lambda f: (obs(f, [unit(1, SELF, "Terran_Marine", 320, 320)]), obs(f, [])))
    out = rows(ctx, make(ctx, tl, 6, cmds), sym=feat.FLIP_X)
    assert out["act_cell"][1] == wl.COARSE_NONE and out["sum_cell"][0, 0, wl.COARSE_NONE] == 1 and out["sum_count"][0, 0, ATTACK_U] == 1


def test_int_bins_nan_and_huge(ctx):
    tb = wl.BinTable([wl.BIN_INT, wl.BIN_REPS], [5, 3], [[], [0.0, 1.0, 2.0]])
    v = np.array([[np.nan, np.nan], [np.inf, np.inf], [-np.inf, -np.inf], [1e30, 3e38], [4.99, 1.5]], np.float32)
    b, w = tb.bin(v)
    assert b.tolist() == [[0, 0], [4, 2], [0, 0], [4, 2], [4, 1]] and w[:, 0].tolist() == [0] * 5 and w[4, 1] == np.float32(0.5)


def test_self_bins_cover_all_columns(ctx):
    d = ctx.dims
    tb = wl.BinTable([wl.BIN_INT] * (d["self_scalar"] + d["self_visible"]) + [wl.BIN_REPS] * d["self_map"],
                     [64] * (d["self_scalar"] + d["self_visible"]) + [16] * d["self_map"],
                     [[]] * (d["self_scalar"] + d["self_visible"]) + [[(i + 0.5) / 16 for i in range(16)]] * d["self_map"])
    tl = frames(31, lambda f: (obs(f, [unit(1, SELF, "Terran_Command_Center", 128, 112)]), obs(f, [])))
    out = rows(ctx, make(ctx, tl, 6, self_state=True), self_=True, self_bins=tb)
    vals = np.concatenate([out["self_scalar"].astype(np.float32), out["self_visible"].astype(np.float32), out["self_map"].reshape(6, -1)], 1)
    b, w = tb.bin(vals)
    assert np.array_equal(b, out["self_bin"]) and np.array_equal(w, out["self_w"])


OPP_FIELDS = ("id", "owner", "type", "x", "y", "flags", "order_target", "loaded_in")


def reduced_opp(frame: int, units) -> bytes:
    out = []
    for u in units:
        r = np.zeros(1, proto.UNIT)
        for k in OPP_FIELDS:
            r[k] = u[k]
        out.append(r)
    g = (W * H + 7) // 8
    return obs(frame, out, vis=bytes(g))


def random_game(ctx, seed: int, reduce_opp: bool = False):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 60))
    last = 1 + S * (n - 1) + 2 * int(rng.integers(0, 3))
    ids_self, ids_opp = list(range(1, 12)), list(range(100, 112))
    names_s = ["Terran_Marine", "Terran_SCV", "Terran_Barracks", "Terran_Bunker", "Terran_Supply_Depot"]
    names_o = ["Zerg_Zergling", "Zerg_Drone", "Zerg_Hatchery", "Zerg_Mutalisk", "Zerg_Spawning_Pool"]
    kind_s = {i: names_s[int(rng.integers(0, 5))] for i in ids_self}
    kind_o = {i: names_o[int(rng.integers(0, 5))] for i in ids_opp}
    tl = []
    for f in range(1, last + 1, 2):
        def mk(i, owner, name):
            u = unit(i, owner, name, int(rng.integers(0, W * 32)), int(rng.integers(0, H * 32)),
                     flags=int(rng.choice([0, kit.COMPLETED, kit.COMPLETED | ATTACK_FRAME, kit.COMPLETED | kit.LOADED])))
            u["order_target"] = int(rng.choice(ids_self + ids_opp + [-1]))
            u["target"] = int(rng.choice(ids_self + ids_opp + [-1]))
            return u
        s_units = [mk(i, SELF, kind_s[i]) for i in ids_self if rng.random() < 0.8]
        o_units = [mk(i, ENEMY, kind_o[i]) for i in ids_opp if rng.random() < 0.8]
        pv = np.zeros(1, proto.PLAYER_STATE)
        pv["minerals"], pv["gas"], pv["supply_total"] = int(rng.integers(0, 5000)), int(rng.integers(0, 3000)), int(rng.integers(0, 800))
        pv["upgrades"] = rng.integers(0, 4, (1, 63))
        tl.append((obs(f, s_units + o_units[::3], priv=pv, completed=[(tables.observed()[int(rng.integers(0, 50))], int(rng.integers(0, 9)))]),
                   reduced_opp(f, o_units + s_units[::2]) if reduce_opp else obs(f, o_units + s_units[::2])))
    acts = [MOVE, ATTACK_U, TRAIN, STOP]
    cmds = sorted(({"frame": int(rng.integers(0, last)), "action": acts[int(rng.integers(0, 4))], "sel": [int(rng.choice(ids_self))],
                    "target": int(rng.choice(ids_opp)), "x": int(rng.integers(0, W * 32)), "y": int(rng.integers(0, H * 32)), "queued": 0,
                    "op": 0} for _ in range(int(rng.integers(0, 40)))), key=lambda c: c["frame"])
    pre = pre_with([(2, 2), (50, 50), (2, 24), (44, 50)])
    return make(ctx, tl, n, cmds, pre=pre, self_state=True, result=int(rng.integers(0, 3)), term_known=bool(rng.integers(0, 2)))


def all_rows(ctx, games, threads=1):
    gi = np.concatenate([np.full(g.n_steps, i, np.uint32) for i, g in enumerate(games)])
    st = np.concatenate([np.arange(g.n_steps, dtype=np.uint32) for g in games])
    d = ctx.dims
    pb = wl.BinTable([wl.BIN_REPS] * 5 + [wl.BIN_INT] * (d["privileged"] - 5), [8] * 5 + [4] * (d["privileged"] - 5),
                     [[float(2 ** i) for i in range(8)]] * 5 + [[]] * (d["privileged"] - 5))
    want = [k for k in wl.OUT_FIELDS if k not in ("self_bin", "self_w")]
    return wl.targets(ctx, games, gi, st, None, want=want, priv_bins=pb, threads=threads)


def test_reduced_enemy_view_gives_same_targets_048_ac11(ctx):
    for s in range(6):
        g = random_game(ctx, 200 + s)
        full = all_rows(ctx, [g])
        r = random_game(ctx, 200 + s, reduce_opp=True)
        part = all_rows(ctx, [r])
        assert full.keys() == part.keys()
        for k in full:
            assert np.array_equal(full[k], part[k]), (s, k)
        assert g.frame_events()[1].tobytes() == r.frame_events()[1].tobytes()


def test_deterministic_twice_and_threads(ctx):
    a = all_rows(ctx, [random_game(ctx, s) for s in range(6)], threads=1)
    b = all_rows(ctx, [random_game(ctx, s) for s in range(6)], threads=4)
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def cross_outputs(ctx) -> dict:
    out = {}
    for s in range(12):
        g = random_game(ctx, 100 + s)
        r = all_rows(ctx, [g], threads=2)
        h = hashlib.sha256()
        for k in sorted(r):
            h.update(k.encode())
            h.update(r[k].tobytes())
        f, b = g.frame_events()
        h.update(f.tobytes())
        h.update(b.tobytes())
        h.update(json.dumps(g.regions(), sort_keys=True).encode())
        out[f"game/{s}"] = h.hexdigest()
    d = ctx.dims
    tb = wl.BinTable([wl.BIN_REPS] * 3, [64] * 3, [[float(np.float32(np.expm1(i / 6.0))) for i in range(64)]] * 3)
    v = np.random.default_rng(7).random((5000, 3), np.float32) * 20000
    b, w = tb.bin(v, threads=3)
    out["bin"] = hashlib.sha256(b.tobytes() + w.tobytes()).hexdigest()
    return out


def test_cross_digest_062_ac2(ctx):
    assert cross_outputs(ctx) == json.loads(CROSS.read_text())


def test_game_from_shard_reads_mid(ctx, tmp_path):
    from shard_kit import perspective
    tl = frames(1 + S * 9 + 4, lambda f: (obs(f, [unit(5, SELF, "Terran_Barracks", 400, 400, flags=kit.COMPLETED if f >= 29 else 0)]),
                                           obs(f, [])))
    enc = cpp.ShardEncoder(9)
    for s, o in tl:
        enc.push(s, o)
    bundles = enc.finish()
    enc.close()
    d = perspective(b"\x05" * 32, 0, 1, 10, bundles, end_reason="natural", result=1, last_frame=1 + S * 9 + 4)
    d.meta["game_info"]["players"][0]["start"] = [2, 2]
    with sh.BundleFolder(tmp_path) as bf:
        bf.append(d)
    r = sh.Reader(tmp_path)
    g = wl.game_from_shard(ctx, r, r.entries[0])
    assert bits_at(g) == {29: 1 << EV_COMPLETE} and g.n_steps == 10
    out = rows(ctx, g)
    assert out["result"].tolist() == [wl.RESULT_WIN] * 10 and out["term_mask"].tolist() == [1] * 10
    assert [t for t in range(10) if out["event"][t, 0, EV_COMPLETE]] == [4]


if __name__ == "__main__" and "--write" in sys.argv:
    with wl.Context() as c:
        CROSS.write_text(json.dumps(cross_outputs(c), indent=1) + "\n")
