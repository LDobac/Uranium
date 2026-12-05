import numpy as np

from uranium import proto, tables
from uranium.replay import cmd as op
from uranium.replay.cmd import Cmd
from uranium.replay.select import FLAG_LIFTED, FLAG_LOADED, UNKNOWN_ACTION, Tracker, own_of

ATTACK = bytes([64, 0, 96, 0, 0, 0, 0xE4, 0, 14, 0])


def c(frame, o, data):
    return Cmd(frame, 0, o, bytes(data))


def sel(tags):
    d = [len(tags)]
    for t in tags:
        d += [t, 0]
    return bytes(d)


def own(unit_type, order=0, flags=0, loaded_in=-1):
    u = np.zeros(1, proto.UNIT)[0]
    u["type"], u["order"], u["flags"], u["loaded_in"] = unit_type, order, flags, loaded_in
    return own_of(u)


def units(spec):
    return {t: own(ty) for t, ty in spec.items()}


def run(cmds, at):
    t = Tracker()
    for x in cmds:
        u = at(x.frame)
        t.feed(x, u, set(u))
    return t


def names(t):
    n = tables.action_names()
    return [("Unknown" if r.action == UNKNOWN_ACTION else n[r.action]) for r in t.raws]


def selected_of(t, name):
    a = tables.action_id(name)
    return [r.selected for r in t.raws if r.action == a]


def test_selection_hotkeys_and_rally_040_r3_r11():
    u = units({10: 0, 11: 0, 20: 111})
    cmds = [c(10, op.SELECT, sel([10, 11])), c(10, op.HOTKEY, [0, 1]), c(12, op.TARGETED_ORDER, ATTACK), c(40, op.SELECT, sel([20])),
            c(41, op.RIGHT_CLICK, [64, 0, 64, 0, 0, 0, 0xE4, 0, 0]), c(60, op.HOTKEY, [1, 1]),
            c(61, op.RIGHT_CLICK, [64, 0, 64, 0, 99, 0, 0xB0, 0, 0]), c(62, op.RIGHT_CLICK, [64, 0, 64, 0, 99, 0, 0xB0, 0, 0]),
            c(70, op.TRAIN, [0, 0]), c(71, 0x5C, [0] * 81), c(72, 0x2D, [0])]
    t = run(cmds, lambda f: u)
    assert names(t) == ["Attack_Pos", "SetRally_Pos", "Smart_Unit", "Smart_Unit", "Train_Marine", "Unknown"]
    smart = next(r for r in t.raws if r.action == tables.action_id("Smart_Unit"))
    assert (smart.selected, smart.target) == ([10, 11], 99)
    attack = t.raws[0]
    assert (attack.x, attack.y, attack.op, attack.data) == (64, 96, op.TARGETED_ORDER, ATTACK)
    assert selected_of(t, "Train_Marine") == [[]]
    unknown = t.raws[-1]
    assert (unknown.selected, unknown.target) == ([], -1)
    assert (t.cov.commands, t.cov.unknown, t.cov.unknown_ops) == (6, 1, {0x2D: 1})


def test_dead_units_leave_selection_and_groups_040_r3():
    alive = units({t: 0 for t in range(1, 13)})
    later = dict(alive)
    del later[2]
    later[13] = own(0)
    cmds = [c(10, op.SELECT, sel(list(range(1, 13)))), c(10, op.HOTKEY, [0, 1]), c(50, op.HOTKEY, [1, 1]), c(51, op.TARGETED_ORDER, ATTACK),
            c(60, op.SELECT_ADD, sel([13])), c(61, op.TARGETED_ORDER, ATTACK)]
    t = run(cmds, lambda f: alive if f < 50 else later)
    expect = [1, 12, *range(3, 12)]
    assert selected_of(t, "Attack_Pos") == [expect, expect + [13]]


def test_selection_follows_game_admission_040_r3():
    many = units({1: 0, 2: 0, 3: tables.unit_id("Terran_Barracks"), 4: tables.unit_id("Terran_Supply_Depot"), **{t: 0 for t in range(20, 31)}})
    twelve = list(range(20, 31)) + [1]
    cmds = [c(10, op.SELECT, sel([1, 3, 2])), c(11, op.TARGETED_ORDER, ATTACK), c(20, op.SELECT, sel([3, 4, 1])), c(21, op.TARGETED_ORDER, ATTACK),
            c(30, op.SELECT, sel(twelve)), c(31, op.SELECT_REMOVE, sel([20])), c(32, op.SELECT_ADD, sel([2, 21])),
            c(33, op.TARGETED_ORDER, ATTACK)]
    t = run(cmds, lambda f: many)
    assert selected_of(t, "Attack_Pos") == [[1, 2], [3, 1], [*range(21, 31), 1]]


def test_hotkey_groups_follow_game_rules_040_r3():
    scv = tables.unit_id("Terran_SCV")
    gas = tables.order_id("HarvestGas")
    before = {1: own(scv), 2: own(scv), 3: own(tables.unit_id("Terran_Barracks"))}
    later = {**before, 2: own(scv, order=gas)}
    loaded = {**later, 1: own(scv, flags=FLAG_LOADED)}
    cmds = [c(10, op.SELECT, sel([3])), c(10, op.HOTKEY, [0, 4]), c(11, op.SELECT, sel([1, 2])), c(11, op.HOTKEY, [2, 4]),
            c(12, op.HOTKEY, [0, 1]), c(13, op.HOTKEY, [1, 4]), c(14, op.RIGHT_CLICK, [64, 0, 64, 0, 0, 0, 0xE4, 0, 0]),
            c(50, op.SELECT, sel([1, 2])), c(51, op.TARGETED_ORDER, ATTACK), c(60, op.HOTKEY, [1, 1]), c(61, op.TARGETED_ORDER, ATTACK),
            c(80, op.HOTKEY, [1, 1]), c(81, op.TARGETED_ORDER, ATTACK)]
    t = run(cmds, lambda f: before if f < 50 else later if f < 80 else loaded)
    assert selected_of(t, "SetRally_Pos") == [[3]]
    assert selected_of(t, "Attack_Pos") == [[1], [1], []]


def test_lifted_building_right_click_moves_040_r11():
    b = tables.unit_id("Terran_Barracks")
    landed, lifted = {3: own(b)}, {3: own(b, flags=FLAG_LIFTED)}
    cmds = [c(10, op.SELECT, sel([3])), c(11, op.RIGHT_CLICK, [64, 0, 64, 0, 0, 0, 0xE4, 0, 0]), c(50, op.RIGHT_CLICK, [96, 0, 64, 0, 0, 0, 0xE4, 0, 0])]
    t = run(cmds, lambda f: landed if f < 50 else lifted)
    assert names(t) == ["SetRally_Pos", "Smart_Pos"]


def test_hotkey_add_overflow_spills_into_next_group_040_r3():
    t = Tracker()
    t.groups = {3: list(range(1, 13)), 4: [50, 51]}
    t.selection = [13]
    u = units({x: 0 for x in [*range(1, 14), 50, 51]})
    t._hotkey_add(3, u.get)
    assert (len(t.groups[3]), t.groups[4]) == (12, [13, 51])


def test_invalid_selection_counts_unseen_tags_040_r8():
    t = Tracker()
    t.feed(c(1, op.SELECT, sel([5, 6])), {5: own(0)}, {5, 6})
    t.feed(c(2, op.SELECT, sel([5, 7])), {5: own(0)}, {5, 6})
    assert (t.cov.select_cmds, t.cov.invalid_select_cmds) == (2, 1)
