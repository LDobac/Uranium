import hashlib
import json
import struct
import time

import numpy as np
import pytest

from uranium import proto, tables
from uranium.agent.policies import act_msg
from uranium.replay import cmd as rcmd
from uranium.replay import header
from uranium.shard import relabel as R

ME, ENEMY = 0, 1


class Killed(RuntimeError):
    pass


def _units(rows):
    a = np.zeros(len(rows), proto.UNIT)
    for i, (uid, owner, name, x, y) in enumerate(rows):
        a[i]["id"], a[i]["owner"], a[i]["type"], a[i]["x"], a[i]["y"] = uid, owner, tables.unit_id(name), x, y
        a[i]["loaded_in"], a[i]["flags"] = -1, R.FLAG_COMPLETED
    return a


def _act(cmds):
    c = np.zeros(len(cmds), proto.CMD)
    pool = []
    for i, d in enumerate(cmds):
        units = d.pop("units", [])
        c[i]["unit"], c[i]["target_unit"], c[i]["x"], c[i]["y"] = -1, -1, -1, -1
        for k, v in d.items():
            c[i][k] = v
        c[i]["units_offset"], c[i]["n_units"] = len(pool), len(units)
        pool += units
    return act_msg(8, c, np.asarray(pool, "<i4"))


UNITS = _units([(10, ME, "Terran_SCV", 100, 100), (11, ME, "Terran_Marine", 120, 100), (12, ME, "Terran_Barracks", 300, 200),
                (13, ME, "Terran_Command_Center", 500, 500), (20, ENEMY, "Zerg_Zergling", 400, 300)])


def _order(name):
    return tables.order_id(name)


def test_unit_commands_become_replay_select_and_order_041_r22():
    a = _act([{"kind": proto.CMD_UNIT, "order": proto.ORD_MOVE, "x": 640, "y": 320, "units": [10, 11, 12, 20]},
              {"kind": proto.CMD_UNIT, "order": proto.ORD_ATTACK, "target_unit": 20, "units": [11]}])
    out = R.act_to_replay(a, UNITS, ME)
    sel = [s for s, _ in out]
    assert sel[0] == (rcmd.SELECT, bytes([1]) + struct.pack("<H", 12))
    assert sel[1] == (rcmd.SELECT, bytes([2]) + struct.pack("<HH", 10, 11))
    assert out[1][1] == (rcmd.TARGETED_ORDER, struct.pack("<HHHH", 640, 320, 0, R.NO_TYPE) + bytes([_order("Move"), 0]))
    assert out[2][1] == (rcmd.TARGETED_ORDER, struct.pack("<HHHH", 400, 300, 20, R.NO_TYPE) + bytes([_order("Attack1"), 0]))
    assert len(out) == 3


def test_unit_command_split_by_12_in_pool_order_011_r20():
    rows = [(100 + i, ME, "Terran_Marine", 50 + i, 60) for i in range(26)] + [(12, ME, "Terran_Barracks", 300, 200)]
    units = _units(rows)
    pool = [125, 124] + [100 + i for i in range(24)] + [101, 12]
    a = _act([{"kind": proto.CMD_UNIT, "order": proto.ORD_MOVE, "x": 640, "y": 320, "units": pool}])
    out = R.act_to_replay(a, units, ME)
    sels = [list(struct.unpack(f"<{s[1][0]}H", s[1][1:])) for s, _ in out]
    assert sels == [[12], [125, 124] + list(range(100, 110)), list(range(110, 122)), [122, 123]]
    assert len({c for _, c in out[1:]}) == 1
    tr, _, _ = R.teacher_commands([R.Decision(1, a, units)], ME, 3, record_delay=3)
    assert [len(r.selected) for r in tr.raws] == [1, 12, 12, 2]
    assert sorted(i for r in tr.raws for i in r.selected) == sorted(set(pool))


def _sels(out):
    return [list(struct.unpack(f"<{s[1][0]}H", s[1][1:])) for s, _ in out]


def test_unit_command_groups_by_unit_command_and_grouped_check_011_r20():
    rows = [(30, ME, "Terran_Marine", 10, 10), (31, ME, "Terran_Dropship", 20, 10), (32, ME, "Terran_Marine", 30, 10),
            (33, ME, "Terran_Medic", 40, 10), (34, ME, "Terran_Siege_Tank_Siege_Mode", 50, 10), (35, ME, "Terran_Marine", 60, 10),
            (36, ME, "Terran_Marine", 70, 10), (37, ME, "Terran_Vulture", 80, 10), (38, ME, "Terran_SCV", 90, 10),
            (40, ENEMY, "Zerg_Mutalisk", 400, 300), (41, ENEMY, "Zerg_Zergling", 500, 300)]
    units = _units(rows)
    units[5]["flags"] = 0
    units[6]["flags"] |= proto.FLAG_LOADED
    units[8]["order"] = tables.order_id("ConstructingBuilding")
    move, amove, follow = _order("Move"), _order("AttackMove"), _order("Follow")
    a = _act([{"kind": proto.CMD_UNIT, "order": proto.ORD_ATTACK, "x": 640, "y": 320, "units": [30, 31, 32, 33, 34, 35, 36]}])
    out = R.act_to_replay(a, units, ME)
    assert _sels(out) == [[30, 32, 33, 34], [31]]
    assert [c[1][-2] for _, c in out] == [amove, move]
    a = _act([{"kind": proto.CMD_UNIT, "order": proto.ORD_MOVE, "x": 640, "y": 320, "units": [30, 34]}])
    assert _sels(R.act_to_replay(a, units, ME)) == [[30]]
    a = _act([{"kind": proto.CMD_UNIT, "order": proto.ORD_ATTACK, "target_unit": 41, "units": [30, 38, 34]}])
    assert _sels(R.act_to_replay(a, units, ME)) == [[30, 34]]
    a = _act([{"kind": proto.CMD_UNIT, "order": proto.ORD_RIGHT_CLICK, "target_unit": 40, "units": [30, 33, 37]}])
    out = R.act_to_replay(a, units, ME)
    assert _sels(out) == [[30], [33], [37]]
    assert out[0][1][0] == rcmd.RIGHT_CLICK
    assert out[1][1] == (rcmd.TARGETED_ORDER, struct.pack("<HHHH", 400, 300, 0, R.NO_TYPE) + bytes([amove, 0]))
    assert out[2][1] == (rcmd.TARGETED_ORDER, struct.pack("<HHHH", 400, 300, 40, R.NO_TYPE) + bytes([follow, 0]))


def test_never_grouped_commands_issued_one_by_one_in_pool_order_011_r20():
    units = _units([(50, ME, "Terran_Dropship", 100, 100), (51, ME, "Terran_Bunker", 200, 100), (52, ME, "Terran_Dropship", 300, 100),
                    (53, ME, "Terran_Marine", 100, 100)])
    units[3]["flags"] |= proto.FLAG_LOADED
    units[3]["loaded_in"] = 50
    a = _act([{"kind": proto.CMD_UNIT, "order": proto.ORD_UNLOAD_ALL, "units": [52, 51, 50]}])
    out = R.act_to_replay(a, units, ME)
    assert _sels(out) == [[52], [51], [50]]
    assert out[1][1] == (0x28, b"\0")
    assert out[0][1] == (rcmd.TARGETED_ORDER, struct.pack("<HHHH", 300, 100, 0, R.NO_TYPE) + bytes([_order("MoveUnload"), 0]))
    a = _act([{"kind": proto.CMD_UNIT, "order": proto.ORD_UNLOAD_ALL, "x": 640, "y": 320, "units": [52, 50]}])
    assert _sels(R.act_to_replay(a, units, ME)) == [[52, 50]]


def test_split_by_12_after_excluded_units_011_r20():
    rows = [(200 + i, ME, "Terran_Marine", 10 + i, 10) for i in range(16)]
    units = _units(rows)
    units[1]["flags"] = 0
    units[6]["flags"] |= proto.FLAG_LOADED
    units[13]["flags"] = 0
    a = _act([{"kind": proto.CMD_UNIT, "order": proto.ORD_MOVE, "x": 640, "y": 320, "units": [215] + [200 + i for i in range(15)]}])
    kept = [215] + [200 + i for i in range(15) if i not in (1, 6, 13)]
    assert _sels(R.act_to_replay(a, units, ME)) == [kept[:12], kept[12:]]


def test_build_train_research_rally_cancel_041_r22():
    depot, marine = tables.unit_id("Terran_Supply_Depot"), tables.unit_id("Terran_Marine")
    a = _act([{"kind": proto.CMD_BUILD, "unit": 10, "type": depot, "x": 30, "y": 40},
              {"kind": proto.CMD_TRAIN, "unit": 12, "type": marine},
              {"kind": proto.CMD_SET_RALLY, "unit": 12, "x": 800, "y": 900},
              {"kind": proto.CMD_CANCEL, "unit": 12, "cancel_kind": proto.CANCEL_TRAIN},
              {"kind": proto.CMD_TRAIN, "unit": 20, "type": marine}])
    out = R.act_to_replay(a, UNITS, ME)
    assert [c for _, c in out] == [
        (rcmd.BUILD, bytes([_order("PlaceBuilding")]) + struct.pack("<HHH", 30, 40, depot)),
        (rcmd.TRAIN, struct.pack("<H", marine)),
        (rcmd.TARGETED_ORDER, struct.pack("<HHHH", 800, 900, 0, R.NO_TYPE) + bytes([_order("RallyPointTile"), 0])),
        (rcmd.CANCEL_TRAIN, struct.pack("<H", R.LAST_SLOT))]
    assert all(s == (rcmd.SELECT, bytes([1]) + struct.pack("<H", u)) for (s, _), u in zip(out, (10, 12, 12, 12)))


def test_stim_and_unmodeled_tech_041_r22():
    stim = next(t["id"] for t in tables.rows("tech_types") if t["name"] == "Stim_Packs")
    a = _act([{"kind": proto.CMD_UNIT, "order": proto.ORD_USE_TECH, "type": stim, "units": [11]},
              {"kind": proto.CMD_UNIT, "order": proto.ORD_USE_TECH, "type": stim, "x": 5, "y": 5, "units": [11]}])
    assert [c for _, c in R.act_to_replay(a, UNITS, ME)] == [(0x36, b""), (R.UNMODELED_OP, b"")]


def test_tracker_labels_and_repeat_window_048_r7():
    a = _act([{"kind": proto.CMD_UNIT, "order": proto.ORD_MOVE, "x": 640, "y": 320, "units": [11]}])
    idle = act_msg(8)
    ds = [R.Decision(1, a, UNITS), R.Decision(9, idle, None), R.Decision(17, a, UNITS), R.Decision(41, a, UNITS)]
    tr, repeats, n = R.teacher_commands(ds, ME, 3, record_delay=2)
    assert n == 3
    assert repeats == [19]
    assert [(r.frame, r.action, r.selected, r.x, r.y) for r in tr.raws] == [(3, tables.action_id("Move_Pos"), [11], 640, 320),
                                                                             (43, tables.action_id("Move_Pos"), [11], 640, 320)]
    cols, rep = R.read_teacher(R.teacher_blob(tr, repeats))
    assert rep.tolist() == [19]
    assert np.frombuffer(cols["c.frame"], "<u4").tolist() == [3, 43]
    assert set(cols) == {"c.frame", "c.op", "c.action", "c.n_sel", "c.sel", "c.target", "c.x", "c.y", "c.queued", "c.unknown", "c.raw_len",
                         "c.raw"}


def test_measured_alignment_constants_022_r9_011_r24():
    assert (R.SHIFT, R.RECORD_DELAY, R.REPEAT_WINDOW) == (0, 3, 32)


def test_teacher_by_enemy_race_022_r2_041_r22():
    assert R.pick_teacher("", header.RACE_ZERG)[0] == "terran_react"
    assert R.pick_teacher("", header.RACE_PROTOSS)[0] == "terran_tp"
    assert R.pick_teacher("", header.RACE_TERRAN)[0] == "terran_tp"
    assert R.pick_teacher("", header.RACE_RANDOM)[0] is None
    assert R.pick_teacher("terran_tp", header.RACE_ZERG)[0] is None
    assert R.pick_teacher("standard", header.RACE_ZERG)[0] is None
    assert R.pick_teacher("terran_react", header.RACE_ZERG)[0] == "terran_react"


def _rows(tmp_path, n):
    rows = []
    for i in range(n):
        data = f"game{i}".encode()
        (tmp_path / "in").mkdir(exist_ok=True)
        (tmp_path / "in" / f"g{i}.rep").write_bytes(data)
        rows.append(R.Row("self", f"g{i}.rep", hashlib.sha256(data).hexdigest(), 0))
    return rows


def _fake(kill_at=None, calls=None, delay=0.0):
    def f(data, row, cfg, work, *a, **k):
        if calls is not None:
            calls.append(row.key)
        if kill_at is not None and row.key == kill_at:
            raise Killed
        time.sleep(delay)
        if data.endswith(b"3"):
            return {"status": "filtered", "why": "random enemy"}
        return {"status": "written", "blob": b"blob-" + data, "meta": {"rep_sha256": row.sha, "n": len(data)}}

    return f


def _snapshot(out):
    files = {p.relative_to(out).as_posix(): p.read_bytes() for p in (out / "games").rglob("*") if p.is_file()}
    return files, (out / R.DONE).read_bytes()


def test_resume_per_game_after_kill_048_r15_041_r40(tmp_path, monkeypatch):
    rows = _rows(tmp_path, 5)
    monkeypatch.setattr(R, "relabel_game", _fake())
    full = tmp_path / "full"
    R.run(rows, tmp_path / "in", full, tmp_path / "w1", None)
    want = _snapshot(full)
    assert len(want[1].splitlines()) == 5 and len(want[0]) == 8
    out = tmp_path / "resumed"
    monkeypatch.setattr(R, "relabel_game", _fake(kill_at=rows[2].key))
    with pytest.raises(Killed):
        R.run(rows, tmp_path / "in", out, tmp_path / "w2", None)
    (out / "games" / (rows[4].key + ".part")).mkdir()
    (out / "games" / rows[3].key).mkdir()
    (out / "games" / rows[3].key / "teacher.zst").write_bytes(b"half")
    with open(out / R.DONE, "ab") as fh:
        fh.write(b'{"key": "' + rows[2].key.encode())
    calls = []
    monkeypatch.setattr(R, "relabel_game", _fake(calls=calls))
    r = R.run(rows, tmp_path / "in", out, tmp_path / "w2", None)
    assert calls == [rows[2].key, rows[3].key, rows[4].key]
    assert r["done_before"] == 2 and r["left"] == 0
    assert _snapshot(out) == want
    assert [json.loads(x)["status"] for x in want[1].splitlines()].count("filtered") == 1
    many = tmp_path / "many"
    R.run(rows, tmp_path / "in", many, tmp_path / "w3", None, jobs=3)
    assert _snapshot(many) == want


def test_worker_error_stops_all_workers_048_r15(tmp_path, monkeypatch):
    rows = _rows(tmp_path, 8)
    calls = []
    monkeypatch.setattr(R, "relabel_game", _fake(kill_at=rows[0].key, calls=calls, delay=0.2))
    with pytest.raises(Killed):
        R.run(rows, tmp_path / "in", tmp_path / "o", tmp_path / "w", None, jobs=2)
    assert len(calls) <= 3


def test_sha_mismatch_refused_040_r17(tmp_path, monkeypatch):
    rows = _rows(tmp_path, 1)
    rows[0].sha = "0" * 64
    monkeypatch.setattr(R, "relabel_game", _fake())
    with pytest.raises(R.ShardError):
        R.run(rows, tmp_path / "in", tmp_path / "o", tmp_path / "w", None)


def test_list_row_teacher_column_048():
    r = R.Row.parse("dagger\traw/x/g1.rep\t" + "AB" * 32 + "\t2\t14400\t\tterran_tp\tplan.toml")
    assert (r.src, r.rel, r.sha, r.player_id, r.teacher) == ("dagger", "raw/x/g1.rep", "ab" * 32, 2, "terran_tp")
    assert R.Row.parse("self\ta.rep\t" + "c" * 64 + "\t1").teacher == ""
