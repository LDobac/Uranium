import hashlib
import json
import sys

import numpy as np
import pytest

import feat_kit as kit
import label_ref
from feat_kit import ENEMY, SELF, Builder
from uranium import feat, label

pytestmark = pytest.mark.cpp

CROSS = feat.cpp.ROOT / "tests" / "fixtures" / "label_cross_062_ac2.json"
MOVE, ATTACK_U, SMART_P, SMART_U, TRAIN, BUILD = (kit.action(n) for n in ("Move_Pos", "Attack_Unit", "Smart_Pos", "Smart_Unit", "Train_Marine",
                                                                         "Build_Barracks"))
RALLY_P, RALLY_U, UNLOAD, STOP = (kit.action(n) for n in ("SetRally_Pos", "SetRally_Unit", "Unload_Unit", "Stop"))
U = label.UNKNOWN_ACTION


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


def observe(fx, b, n=10):
    fx.begin(kit.game_info())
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
    o, raw = observe(fx, b)
    st, _ = run(fx, [cmd(7, U)], 3, cutoff_frame=13)
    why, h = resolve(fx, o, st[0])
    assert why == "valid" and h["weight"] == 1 and h["action"] == 0 and h["record_action"] == 0
    why, h = resolve(fx, o, st[1])
    assert why == "unknown" and h["weight"] == 0 and h["record_action"] == 0 and h["n_acting"] == 0
    why, h = resolve(fx, o, st[2])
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
    for s in st:
        v2.add(s, label.resolve(fx, o, s))
    assert (v2.labeled, v2.unknown) == (1, 1)


def test_view_raw_from_shard_cmd_column_048_r4(fx, tmp_path):
    from test_shard_format import _perspective
    from uranium import shard as sh
    from uranium.replay.select import Raw
    from uranium.shard.build import cmd_blob
    raws = [Raw(7, 0x14, MOVE, False, [3, 4], -1, 640, 320, bytes(3)), Raw(7, 0x14, MOVE, False, [5], -1, 640, 320, b""),
            Raw(9, 0x0C, BUILD, False, [], -1, 20, 30, bytes([1, 2])), Raw(13, 0x2F, U, False, [], -1, 0xFFFF, 0xFFFF, b"")]
    d = _perspective(3, 6)[0]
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


def random_rows(rng, n, frames):
    acts = [MOVE, SMART_P, RALLY_P, STOP, TRAIN, BUILD, ATTACK_U, SMART_U, U]
    rows, f = [], 0
    for _ in range(n):
        f += int(rng.choice([0, 0, 0, 1, 2, 5, 9]))
        a = int(rng.choice(acts))
        sel = sorted(set(int(x) for x in rng.integers(1, 8, size=int(rng.integers(0, 4)))))
        rows.append(cmd(min(f, frames), a, sel, target=int(rng.integers(-1, 3)), x=int(rng.integers(0, 3)) * 32,
                        y=int(rng.integers(0, 2)) * 32, queued=int(rng.random() < 0.2), op=0x0C if a == BUILD else 0))
    return rows


def compare_ref(fx, rows, n_steps):
    st, c = run(fx, rows, n_steps)
    ref = label_ref.label(rows, n_steps)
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
            s = one(fx, [cmd(7, a, ids[k:k + 3], target=ids[(k + 5) % len(ids)], x=640 + 32 * k, y=640, op=0x0C if a == BUILD else 0)], 1)
            h.update(label.resolve(fx, o, s, raw).tobytes())
    out["resolve"] = h.hexdigest()
    return out


def test_cross_digest_062_ac2(fx):
    want = json.loads(CROSS.read_text())
    assert cross_outputs(fx) == want


if __name__ == "__main__" and "--write" in sys.argv:
    with feat.Features() as f:
        CROSS.write_text(json.dumps(cross_outputs(f), indent=1) + "\n")
