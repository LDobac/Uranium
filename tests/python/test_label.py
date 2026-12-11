import hashlib
import json
import sys

import numpy as np
import pytest

import feat_kit as kit
import label_ref
from feat_kit import ENEMY, SELF, Builder
from uranium import feat, label, tables

pytestmark = pytest.mark.cpp

CROSS = feat.cpp.ROOT / "tests" / "fixtures" / "label_cross_062_ac2.json"
MOVE, ATTACK_U, SMART_P, SMART_U, TRAIN, BUILD = (kit.action(n) for n in ("Move_Pos", "Attack_Unit", "Smart_Pos", "Smart_Unit", "Train_Marine",
                                                                         "Build_Barracks"))
RALLY_P, RALLY_U, UNLOAD, STOP = (kit.action(n) for n in ("SetRally_Pos", "SetRally_Unit", "Unload_Unit", "Stop"))
U = label.UNKNOWN_ACTION
OP_BUILD = tables.replay_orders()["build"]["opcode"]


@pytest.fixture(scope="module")
def fx():
    with feat.Features() as f:
        yield f


def cmd(frame, action, sel=(), target=-1, x=0xFFFF, y=0xFFFF, queued=0, op=0):
    return {"frame": frame, "action": action, "sel": list(sel), "target": target, "x": x, "y": y, "queued": queued, "op": op}


def run(fx, rows, n_steps=40, **kw):
    return label.steps(fx, label.Commands.from_rows(rows), n_steps, **kw)


def emitted(st):
    return [(i, int(s["action"]), int(s["obs_step"]), int(s["delay"])) for i, s in enumerate(st) if s["kind"] == label.KIND_CMD]


def test_layout_matches_062_ac1():
    assert label.layout_mismatches() == []


def test_step_alignment_048_ac2(fx):
    st, c = run(fx, [cmd(0, TRAIN), cmd(7, TRAIN)], 4)
    assert emitted(st) == [(0, TRAIN, 0, 0), (1, TRAIN, 1, 0)]
    for f, s in ((0, 0), (1, 0), (6, 0), (7, 1), (12, 1), (13, 2)):
        st, _ = run(fx, [cmd(f, TRAIN)], 4)
        assert emitted(st) == [(s, TRAIN, s, 0)], f


def test_one_per_step_fifo_defer_and_cap_048_ac4(fx):
    st, c = run(fx, [cmd(7, TRAIN)] * 7, 20)
    assert emitted(st) == [(s, TRAIN, 1, s - 1) for s in range(1, 6)]
    assert (c["emitted"], c["cap"], c["overwrite"], c["delay_hist"]) == (5, 2, 0, [1, 1, 1, 1, 1])
    st, c = run(fx, [cmd(7, TRAIN)] * 3, 2)
    assert (c["emitted"], c["end"]) == (1, 2)


def test_overwrite_rules_048_ac4(fx):
    st, c = run(fx, [cmd(7, MOVE, [1], x=64, y=64), cmd(8, MOVE, [1], x=96, y=96)])
    assert c["overwrite"] == 1 and emitted(st) == [(1, MOVE, 1, 0)] and st[1]["cmd_frame"] == 8
    st, c = run(fx, [cmd(7, MOVE, [1], x=64, y=64), cmd(8, MOVE, [1], x=96, y=96, queued=1)])
    assert c["overwrite"] == 0 and c["emitted"] == 2
    st, c = run(fx, [cmd(7, MOVE, [1, 2], x=64, y=64), cmd(8, MOVE, [2, 1], x=96, y=96)])
    assert c["overwrite"] == 1
    st, c = run(fx, [cmd(7, MOVE, [1, 2], x=64, y=64), cmd(8, MOVE, [1], x=96, y=96)])
    assert c["overwrite"] == 0
    st, c = run(fx, [cmd(7, MOVE, [1], x=64, y=64), cmd(8, RALLY_P, [1], x=96, y=96)])
    assert c["overwrite"] == 0
    st, c = run(fx, [cmd(7, TRAIN), cmd(8, TRAIN)])
    assert c["overwrite"] == 0 and c["emitted"] == 2
    st, c = run(fx, [cmd(7, MOVE, [1], x=64, y=64), cmd(8, STOP, [1])])
    assert c["overwrite"] == 1 and emitted(st) == [(1, STOP, 1, 0)]
    st, c = run(fx, [cmd(7, MOVE, [1], x=64, y=64), cmd(13, MOVE, [1], x=96, y=96)])
    assert c["overwrite"] == 0 and emitted(st) == [(1, MOVE, 1, 0), (2, MOVE, 2, 0)]
    st, c = run(fx, [cmd(7, TRAIN), cmd(7, TRAIN), cmd(13, MOVE, [1], x=64, y=64), cmd(14, MOVE, [1], x=96, y=96)])
    assert c["overwrite"] == 1 and emitted(st) == [(1, TRAIN, 1, 0), (2, TRAIN, 1, 1), (3, MOVE, 2, 1)]


def test_unknown_and_noop_048_ac4(fx):
    st, c = run(fx, [cmd(7, U), cmd(7, TRAIN), cmd(13, U), cmd(19, TRAIN)], 5)
    assert (c["unknown"], c["known"], c["emitted"]) == (2, 2, 2)
    assert [int(s["kind"]) for s in st] == [label.KIND_NOOP, label.KIND_CMD, label.KIND_UNKNOWN_ONLY, label.KIND_CMD, label.KIND_NOOP]
    assert (c["noop_steps"], c["unknown_only_steps"]) == (2, 1)


def test_branch_first_command_in_training_range_040_r5(fx):
    from uranium.shard import loader as ld
    for d in (2, 3):
        for f_t in range(3448, 3460):
            start = ld.branch_first_step({"branch_frame": f_t, "record_delay": d}, 6)
            st, _ = run(fx, [cmd(f_t - 9 + d, TRAIN), cmd(f_t + d, TRAIN)], start + 6)
            forced, branch = emitted(st)
            assert forced[0] < start <= branch[0] == branch[2], (d, f_t)


def test_cutoff_and_teacher_drop_048_ac4(fx):
    for cut in (11520, 14400):
        n = cut // 6 + 3
        st, c = run(fx, [cmd(cut - 30, TRAIN), cmd(cut + 5, TRAIN)], n, cutoff_frame=cut)
        first = next(k for k in range(n) if 1 + 6 * k >= cut)
        assert all(st[k]["drop"] == 0 for k in range(first)) and all(st[k]["drop"] & label.DROP_CUTOFF for k in range(first, n))
        assert c["cutoff_steps"] == n - first and c["emitted"] == 2
    td = np.zeros(6, np.uint8)
    td[2] = 1
    st, c = run(fx, [cmd(13, TRAIN)], 6, teacher_drop=td)
    assert st[2]["drop"] == label.DROP_TEACHER_REPEAT and c["teacher_drop_steps"] == 1


def test_grouping_twelve_048_ac5(fx):
    st, c = run(fx, [cmd(7, MOVE, [i], x=64, y=64) for i in range(1, 31)], 10)
    assert c["groups"] == 3 and [int(s["n_raw"]) for s in st if s["kind"] == 1] == [12, 12, 6]
    assert [int(s["n_sel"]) for s in st if s["kind"] == 1] == [12, 12, 6]
    st, c = run(fx, [cmd(7, MOVE, [1], x=64, y=64), cmd(7, MOVE, [2], x=96, y=64)], 10)
    assert c["groups"] == 2
    st, c = run(fx, [cmd(7, MOVE, [1], x=64, y=64), cmd(7, STOP, [3]), cmd(7, MOVE, [2], x=64, y=64)], 10)
    assert c["groups"] == 3
    st, c = run(fx, [cmd(7, MOVE, [1], x=64, y=64), cmd(8, MOVE, [2], x=64, y=64)], 10)
    assert c["groups"] == 2
    st, c = run(fx, [cmd(7, MOVE, [1], x=64, y=64), cmd(7, MOVE, [2], x=64, y=64, queued=1)], 10)
    assert c["groups"] == 2
    st, c = run(fx, [cmd(7, TRAIN), cmd(7, TRAIN)], 10)
    assert c["groups"] == 2
    rows = [cmd(7, SMART_P, [1], x=640, y=640), cmd(7, RALLY_P, [50], x=640, y=640), cmd(7, SMART_P, [2], x=640, y=640),
            cmd(7, RALLY_P, [51], x=641, y=650)]
    st, c = run(fx, rows, 10)
    assert c["groups"] == 1 and st[1]["action"] == SMART_P and list(st[1]["sel"][:4]) == [1, 50, 2, 51] and st[1]["n_raw"] == 4
    st, c = run(fx, [cmd(7, RALLY_U, [50], target=9), cmd(7, SMART_U, [1], target=9)], 10)
    assert c["groups"] == 1 and st[1]["action"] == RALLY_U
    st, c = run(fx, [cmd(7, SMART_U, [1], target=9), cmd(7, RALLY_P, [50], x=64, y=64)], 10)
    assert c["groups"] == 2


def world():
    b = Builder()
    m = [b.add(SELF, "Terran_Marine", (18, 18 + i)) for i in range(3)]
    scv = b.add(SELF, "Terran_SCV", (16, 16))
    rax = b.add(SELF, "Terran_Barracks", (20, 10))
    rax2 = b.add(SELF, "Terran_Barracks", (20, 30))
    ship = b.add(SELF, "Terran_Dropship", (22, 20))
    inside = b.add(SELF, "Terran_Marine", (22, 20), loaded_in=ship, flags=kit.COMPLETED | kit.LOADED)
    zl = b.add(ENEMY, "Zerg_Zergling", (24, 24))
    return b, {"m": m, "scv": scv, "rax": rax, "rax2": rax2, "ship": ship, "inside": inside, "zl": zl}


def observe(fx, b, n=7, replay_labels=False):
    fx.begin(kit.game_info(), replay_labels=replay_labels)
    raw = kit.frame(n, b)
    return fx.step(raw), raw


def one(fx, rows, step):
    st, _ = run(fx, rows, 10)
    return st[step]


def resolve(fx, o, s, raw=None):
    h = label.resolve(fx, o, s, raw)
    return label.REASONS[int(h["reason"])], h


def eid(o, ids):
    return sorted(int(np.flatnonzero(o.entity_id[:o.n] == i)[0]) for i in ids)


def test_resolve_unseen_units_048_ac4_r10_7(fx):
    b, u = world()
    o, raw = observe(fx, b)
    why, h = resolve(fx, o, one(fx, [cmd(7, MOVE, [u["m"][0], u["m"][1], 9999], x=640, y=640)], 1), raw)
    assert why == "valid" and h["weight"] == 1 and list(h["selected"][:h["n_selected"]]) == eid(o, u["m"][:2])
    assert sorted(h["acting"][:h["n_acting"]]) == sorted(u["m"][:2])
    why, h = resolve(fx, o, one(fx, [cmd(7, MOVE, [9998, 9999], x=640, y=640)], 1), raw)
    assert why == "select_not_visible" and h["weight"] == 0
    why, h = resolve(fx, o, one(fx, [cmd(7, MOVE, [], x=640, y=640)], 1), raw)
    assert why == "select_empty" and h["weight"] == 0


def test_resolve_noop_unknown_cutoff_031_ac3(fx):
    b, u = world()
    st, _ = run(fx, [cmd(7, U)], 3, cutoff_frame=13)
    why, h = resolve(fx, observe(fx, b, 1)[0], st[0])
    assert why == "valid" and h["weight"] == 1 and h["action"] == 0 and h["record_action"] == 0
    why, h = resolve(fx, observe(fx, b, 7)[0], st[1])
    assert why == "unknown" and h["weight"] == 0 and h["record_action"] == 0 and h["n_acting"] == 0
    why, h = resolve(fx, observe(fx, b, 13)[0], st[2])
    assert why == "valid" and h["weight"] == 0


def test_resolve_mixed_group_invalid_048_ac5(fx):
    b, u = world()
    o, raw = observe(fx, b)
    st, c = run(fx, [cmd(7, SMART_P, [u["m"][0]], x=640, y=640), cmd(7, RALLY_P, [u["rax"]], x=640, y=640), cmd(13, TRAIN)], 4)
    assert c["groups"] == 2 and st[1]["kind"] == 1 and st[2]["action"] == TRAIN
    why, h = resolve(fx, o, st[1], raw)
    assert why == "select_building" and h["weight"] == 0
    st, c = run(fx, [cmd(7, RALLY_P, [u["rax"]], x=640, y=640), cmd(7, RALLY_P, [u["rax2"]], x=640, y=640)], 4)
    assert c["groups"] == 1
    why, h = resolve(fx, o, st[1], raw)
    assert why == "select_building" and h["weight"] == 0


def test_resolve_select_cap_and_target_041_r11(fx):
    b, u = world()
    o, raw = observe(fx, b)
    why, h = resolve(fx, o, one(fx, [cmd(7, ATTACK_U, [u["m"][0], u["scv"]], target=u["zl"])], 1), raw)
    assert why == "valid" and h["target_unit"] == eid(o, [u["zl"]])[0]
    why, h = resolve(fx, o, one(fx, [cmd(7, ATTACK_U, [u["rax"]], target=u["zl"])], 1), raw)
    assert why == "select_cap" and h["weight"] == 0
    why, h = resolve(fx, o, one(fx, [cmd(7, ATTACK_U, [u["m"][0]], target=12345)], 1), raw)
    assert why == "target_unit_missing"
    why, h = resolve(fx, o, one(fx, [cmd(7, UNLOAD, [u["ship"]], target=u["inside"])], 1), raw)
    assert why == "valid", why
    why, h = resolve(fx, o, one(fx, [cmd(7, UNLOAD, [u["ship"]], target=u["m"][0])], 1), raw)
    assert why in ("target_not_in_transport", "target_unit_cap")


def test_deferred_label_uses_original_obs_048_ac9(fx):
    b, u = world()
    st, c = run(fx, [cmd(7, TRAIN), cmd(7, TRAIN), cmd(8, MOVE, [u["m"][0]], x=640, y=640)], 4)
    assert emitted(st) == [(1, TRAIN, 1, 0), (2, TRAIN, 1, 1), (3, MOVE, 1, 2)]
    assert st[3]["cmd_frame"] == 8 and st[3]["obs_step"] == 1


def test_validity_threshold_040_r19(fx):
    b, u = world()
    o, raw = observe(fx, b)
    v = label.Validity()
    good = one(fx, [cmd(7, MOVE, [u["m"][0]], x=640, y=640)], 1)
    bad = one(fx, [cmd(7, MOVE, [9999], x=640, y=640)], 1)
    for s in [good] * 4:
        v.add(s, label.resolve(fx, o, s))
    v.add(bad, label.resolve(fx, o, bad))
    assert (v.labeled, v.invalid, v.bc_excluded) == (5, 1, True)
    v.add(good, label.resolve(fx, o, good))
    assert v.bc_excluded is False and v.by_reason() == {"select_not_visible": 1}
    st, _ = run(fx, [cmd(7, U)], 3, cutoff_frame=13)
    v2 = label.Validity()
    for k, s in enumerate(st):
        v2.add(s, label.resolve(fx, observe(fx, b, 1 + 6 * k)[0], s))
    assert (v2.labeled, v2.unknown) == (1, 1)


def test_view_raw_from_shard_cmd_column_048_r4(fx, tmp_path):
    from test_shard_format import _perspective
    from uranium import shard as sh
    from uranium.replay.select import Raw
    from uranium.shard.build import cmd_blob
    raws = [Raw(7, 0x14, MOVE, False, [3, 4], -1, 640, 320, bytes(3)), Raw(7, 0x14, MOVE, False, [5], -1, 640, 320, b""),
            Raw(9, OP_BUILD, BUILD, False, [], -1, 20, 30, bytes([1, 2])), Raw(13, 0x2F, U, False, [], -1, 0xFFFF, 0xFFFF, b"")]
    d, obs = _perspective(3, 6)
    d.cmd = cmd_blob(raws)
    with sh.BundleFolder(tmp_path) as bf:
        bf.append(d)
    r = sh.Reader(tmp_path)
    v = label.view_raw(fx, r, r.entries[0])
    assert v.commands.n == 4 and v.counts["groups"] == 2 and v.counts["unknown"] == 1
    assert emitted(v.labels) == [(1, MOVE, 1, 0), (2, BUILD, 1, 1)]
    assert v.labels[1]["target_tile"] == (10 << 16) | 20 and v.labels[2]["target_tile"] == (30 << 16) | 20
    assert v.labels[2]["cmd_frame"] == 9 and list(v.labels[1]["sel"][:3]) == [3, 4, 5]
    assert "e.frame" in v.events
    grid = [o for o in obs if sh.is_grid_frame(sh.parse_obs(o[0])[0].frame)]
    assert [o.to_bytes() for o in v.self_obs] == [o[0] for o in grid] and len(v.self_obs) == 6
    assert [o.to_bytes() for o in v.enemy_obs] == [o[1] for o in grid]
    assert [p["frame"] for p in v.privileged] == [1 + 6 * k for k in range(6)]
    assert all(p["state"].tobytes() == o.priv.tobytes() for p, o in zip(v.privileged, v.self_obs))
    assert any(a.units.tobytes() != b.units.tobytes() for a, b in zip(v.self_obs, v.enemy_obs))
    assert any(p["state"].tobytes() != o.state.tobytes() for p, o in zip(v.privileged, v.self_obs))
    vm = label.view_raw(fx, r, r.entries[0], mid=True)
    assert [o.to_bytes() for o in vm.self_obs] == [o[0] for o in obs] and [o.to_bytes() for o in vm.enemy_obs] == [o[1] for o in obs]


def test_lengths_outside_u32_rejected_048_r10(fx):
    cmds = label.Commands.from_rows([cmd(7, TRAIN)])
    for n, cut in ((-1, 0), (2**32, 0), (4, -1), (4, 2**32)):
        with pytest.raises(label.LabelError, match="out of range"):
            label.steps(fx, cmds, n, cut)


def test_commands_columns_checked_before_native_048_r10(fx):
    cmds = label.Commands.from_rows([cmd(7, MOVE, [1], x=64, y=64), cmd(13, TRAIN)])
    with pytest.raises(ValueError):
        cmds.cols["c.frame"][0] = 99
    cols = cmds.cols
    cols["c.action"] = np.zeros(1, "<u2")
    assert cmds.cols["c.action"].size == 2
    bad = dict(cmds.cols)
    bad["c.action"] = np.zeros(1, "<u2")
    with pytest.raises(label.LabelError, match="length"):
        label.Commands(bad)
    bad = dict(cmds.cols)
    bad["c.frame"] = np.zeros(2, "<u8")
    with pytest.raises(label.LabelError, match="bad column"):
        label.Commands(bad)
    bad = dict(cmds.cols)
    bad["c.sel"] = np.zeros(0, "<i4")
    with pytest.raises(label.LabelError, match="c.sel"):
        label.Commands(bad)


def test_rally_raw_queued_kept_048_r11(fx):
    b, u = world()
    rows = [cmd(7, RALLY_P, [u["rax"]], x=640, y=640), cmd(7, RALLY_P, [u["rax2"]], x=640, y=640, queued=1)]
    st, c = run(fx, rows, 4)
    assert c["groups"] == 2 and c["emitted"] == 2
    o, raw = observe(fx, b)
    assert [resolve(fx, o, st[1], raw)[1]["weight"], int(st[1]["n_raw"])] == [1, 1]
    st, c = run(fx, [cmd(7, RALLY_P, [u["rax"]], x=640, y=640), cmd(8, RALLY_P, [u["rax"]], x=960, y=640, queued=1)], 4)
    assert c["overwrite"] == 0 and c["emitted"] == 2
    st, c = run(fx, [cmd(7, RALLY_P, [u["rax"]], x=640, y=640), cmd(8, RALLY_P, [u["rax"]], x=960, y=640)], 4)
    assert c["overwrite"] == 1 and emitted(st) == [(1, RALLY_P, 1, 0)] and st[1]["cmd_frame"] == 8
    st, c = run(fx, [cmd(7, SMART_P, [1], x=640, y=640), cmd(7, RALLY_P, [50], x=640, y=640, queued=1)], 4)
    assert c["groups"] == 2
    st, c = run(fx, [cmd(7, TRAIN, [50]), cmd(7, TRAIN, [51], queued=1)], 4)
    assert c["groups"] == 2


def test_unknown_only_step_takes_pending_048_r10_6(fx):
    st, c = run(fx, [cmd(7, TRAIN), cmd(7, TRAIN), cmd(13, U)], 5)
    assert [int(s["kind"]) for s in st] == [label.KIND_NOOP, label.KIND_CMD, label.KIND_CMD, label.KIND_NOOP, label.KIND_NOOP]
    assert emitted(st) == [(1, TRAIN, 1, 0), (2, TRAIN, 1, 1)] and c["unknown_only_steps"] == 0 and c["noop_steps"] == 3
    st, c = run(fx, [cmd(7, TRAIN)] * 6 + [cmd(13, U)], 10)
    assert emitted(st) == [(k, TRAIN, 1, k - 1) for k in range(1, 6)] and c["cap"] == 1
    st, c = run(fx, [cmd(7, TRAIN), cmd(19, U)], 5)
    assert int(st[3]["kind"]) == label.KIND_UNKNOWN_ONLY and c["unknown_only_steps"] == 1
    b, u = world()
    st, _ = run(fx, [cmd(7, TRAIN, [u["rax"]]), cmd(7, TRAIN, [u["rax"]]), cmd(13, U)], 4)
    fx.begin(kit.game_info())
    lb = label.Labeler(fx, st)
    hosts = [lb.push(kit.frame(1 + 6 * k, b))[1] for k in range(4)]
    assert [label.REASONS[int(h["reason"])] for h in hosts] == ["valid"] * 4
    assert [int(h["weight"]) for h in hosts] == [1, 1, 1, 1] and int(hosts[2]["record_action"]) == TRAIN


def test_labeler_uses_original_obs_048_ac9(fx):
    b, u = world()
    gone = Builder()
    for x in b.units:
        if int(x["id"]) != u["m"][0]:
            gone.units.append(x.copy())
    st, c = run(fx, [cmd(7, TRAIN, [u["rax"]]), cmd(7, TRAIN, [u["rax"]]), cmd(8, MOVE, [u["m"][0]], x=640, y=640)], 4)
    assert emitted(st)[-1] == (3, MOVE, 1, 2)
    fx.begin(kit.game_info())
    v = label.Validity()
    lb = label.Labeler(fx, st, v)
    frames = [kit.frame(1, b), kit.frame(7, b), kit.frame(13, gone), kit.frame(19, gone)]
    snap = None
    for k, raw in enumerate(frames):
        o, h = lb.push(raw)
        if k == 1:
            snap = {n: a.copy() for n, a in o.tensors().items()}
    assert o.frame == 7 and all(np.array_equal(snap[n], a) for n, a in o.tensors().items())
    assert label.REASONS[int(h["reason"])] == "valid" and h["weight"] == 1 and list(h["acting"][:h["n_acting"]]) == [u["m"][0]]
    later = lb.obs_of(3)
    with pytest.raises(label.LabelError, match="not step"):
        label.resolve(fx, later, st[3])
    moved = st[3].copy()
    moved["obs_step"] = 3
    assert resolve(fx, later, moved)[0] == "select_not_visible"
    with pytest.raises(label.LabelError, match="not kept"):
        lb.obs_of(4)
    with pytest.raises(label.LabelError, match="more frames"):
        lb.push(kit.frame(25, gone))
    assert v.labeled == 4


def test_target_outside_map_040_r19(fx):
    b, u = world()
    o, raw = observe(fx, b)
    why, h = resolve(fx, o, one(fx, [cmd(7, MOVE, [u["m"][0]], x=4096, y=512)], 1), raw)
    assert why == "target_loc" and h["weight"] == 0 and h["target_loc"] == -1
    why, h = resolve(fx, o, one(fx, [cmd(7, MOVE, [u["m"][0]], x=0, y=544)], 1), raw)
    assert why == "valid" and h["target_loc"] == 17 * feat.MAP
    why, h = resolve(fx, o, one(fx, [cmd(7, MOVE, [u["m"][0]], x=kit.W * 32, y=0)], 1), raw)
    assert why == "target_loc"


def test_unknown_action_id_records_noop_040_r19(fx):
    b, u = world()
    st, _ = run(fx, [cmd(7, 65534, [u["m"][0]]), cmd(13, MOVE, [u["m"][0]], x=640, y=640)], 3)
    assert int(st[1]["action"]) == 65534
    fx.begin(kit.game_info())
    v = label.Validity()
    lb = label.Labeler(fx, st, v)
    hosts = [lb.push(kit.frame(1 + 6 * k, b))[1] for k in range(3)]
    assert label.REASONS[int(hosts[1]["reason"])] == "unknown_action" and hosts[1]["weight"] == 0
    assert int(hosts[1]["record_action"]) == 0 and int(hosts[1]["n_acting"]) == 0
    assert label.REASONS[int(hosts[2]["reason"])] == "valid"
    assert v.by_reason() == {"unknown_action": 1} and v.labeled == 3


def test_tile_coords_from_table_013_r1(fx):
    assert list(label.tile_coord_ops()) == [tables.replay_orders()["build"]["opcode"]]
    st, _ = run(fx, [cmd(7, BUILD, [1], x=20, y=30, op=OP_BUILD), cmd(13, BUILD, [1], x=20 * 32, y=30 * 32, op=0)], 4)
    assert st[1]["target_tile"] == st[2]["target_tile"] == (30 << 16) | 20


def test_replay_label_mask_tank_transition_040_r19(fx):
    b = Builder()
    tank = b.add(SELF, "Terran_Siege_Tank_Tank_Mode", (18, 18), order=kit.order("Sieging"))
    b.add(SELF, "Terran_Marine", (24, 24))
    s = one(fx, [cmd(7, MOVE, [tank], x=640, y=640)], 1)
    o, raw = observe(fx, b)
    assert resolve(fx, o, s, raw)[0] == "select_cap"
    o, raw = observe(fx, b, replay_labels=True)
    assert resolve(fx, o, s, raw)[0] == "valid"


def random_rows(rng, n, frames):
    acts = [MOVE, SMART_P, RALLY_P, STOP, TRAIN, BUILD, ATTACK_U, SMART_U, U]
    rows, f = [], 0
    for _ in range(n):
        f += int(rng.choice([0, 0, 0, 1, 2, 5, 9]))
        a = int(rng.choice(acts))
        sel = sorted(set(int(x) for x in rng.integers(1, 8, size=int(rng.integers(0, 4)))))
        rows.append(cmd(min(f, frames), a, sel, target=int(rng.integers(-1, 3)), x=int(rng.integers(0, 3)) * 32,
                        y=int(rng.integers(0, 2)) * 32, queued=int(rng.random() < 0.2), op=OP_BUILD if a == BUILD else 0))
    return rows


def compare_ref(fx, rows, n_steps, step_frames=label.STEP_FRAMES):
    st, c = run(fx, rows, n_steps, step_frames=step_frames)
    ref = label_ref.label(rows, n_steps, step_frames)
    for k in ("groups", "unknown", "known", "emitted", "overwrite", "cap", "end", "overwrite_raw", "cap_raw", "end_raw"):
        assert c[k] == ref[k], k
    for s, r in zip(st, ref["steps"]):
        assert (int(s["kind"]), int(s["action"]), int(s["obs_step"]), int(s["delay"]), int(s["n_raw"])) == \
               (r["kind"], r["action"], r["obs_step"], r["delay"], r["n_raw"])
        assert list(s["sel"][:s["n_sel"]]) == r["sel"]


def test_rules_match_reference_random_048_r10(fx):
    rng = np.random.default_rng(20261205)
    for _ in range(200):
        rows = random_rows(rng, int(rng.integers(0, 80)), 300)
        compare_ref(fx, rows, int(rng.integers(1, 60)))


def test_step_length_parameter_048_ac10(fx, tmp_path):
    for s in (8, 12):
        for f in (0, 1, s, s + 1, 2 * s, 2 * s + 1, 3 * s - 1):
            st, _ = run(fx, [cmd(f, TRAIN)], 6, step_frames=s)
            k = 0 if f == 0 else (f - 1) // s
            assert emitted(st) == [(k, TRAIN, k, 0)], (s, f)
        cut = 11520
        n = cut // s + 3
        st, c = run(fx, [cmd(cut - 30, TRAIN)], n, cutoff_frame=cut, step_frames=s)
        first = next(k for k in range(n) if 1 + s * k >= cut)
        assert c["cutoff_steps"] == n - first and all(st[k]["drop"] & label.DROP_CUTOFF for k in range(first, n))
        rng = np.random.default_rng(s)
        for _ in range(50):
            compare_ref(fx, random_rows(rng, int(rng.integers(0, 80)), 300), int(rng.integers(1, 60)), s)
    for bad in (0, 7):
        with pytest.raises(ValueError):
            run(fx, [cmd(7, TRAIN)], 4, step_frames=bad)
    from test_shard_format import _perspective
    from uranium import shard as sh
    from uranium.replay.select import Raw
    from uranium.shard.build import cmd_blob
    d, obs = _perspective(3, 9)
    d.cmd = cmd_blob([Raw(7, 0x14, MOVE, False, [3, 4], -1, 640, 320, bytes(3))])
    with sh.BundleFolder(tmp_path) as bf:
        bf.append(d)
    r = sh.Reader(tmp_path)
    last = sh.parse_obs(obs[-1][0])[0].frame
    for s in (8, 12):
        v = label.view_raw(fx, r, r.entries[0], mid=True, step_frames=s)
        assert len(v.labels) == (last - 1) // s + 1
    assert len(label.view_raw(fx, r, r.entries[0], step_frames=12).labels) == (9 - 1) // 2 + 1
    with pytest.raises(sh.ShardError):
        label.view_raw(fx, r, r.entries[0], step_frames=8)


def cross_outputs(fx) -> dict:
    out = {}
    rng = np.random.default_rng(62)
    h = hashlib.sha256()
    for _ in range(50):
        rows = random_rows(rng, int(rng.integers(0, 120)), 600)
        st, c = run(fx, rows, 120, cutoff_frame=500)
        h.update(st.tobytes())
        h.update(json.dumps(c, sort_keys=True).encode())
    out["steps"] = h.hexdigest()
    b, u = world()
    o, raw = observe(fx, b)
    h = hashlib.sha256()
    ids = [*u["m"], u["scv"], u["rax"], u["rax2"], u["ship"], u["inside"], u["zl"], 9999]
    for a in range(len(kit.actions())):
        for k in range(len(ids)):
            s = one(fx, [cmd(7, a, ids[k:k + 3], target=ids[(k + 5) % len(ids)], x=640 + 32 * k, y=640, op=OP_BUILD if a == BUILD else 0)], 1)
            h.update(label.resolve(fx, o, s, raw).tobytes())
    out["resolve"] = h.hexdigest()
    return out


def test_cross_digest_062_ac2(fx):
    want = json.loads(CROSS.read_text())
    assert cross_outputs(fx) == want


if __name__ == "__main__" and "--write" in sys.argv:
    with feat.Features() as f:
        CROSS.write_text(json.dumps(cross_outputs(f), indent=1) + "\n")
