import json
from dataclasses import asdict, replace

import numpy as np

from uranium.feat import Precompute
from uranium.measure import ops as O
from uranium.measure.ops import CARRYING, COMPLETED, CONSTRUCTING, IDLE, LIFTED, LOADED, TRAINING, FieldCheck, Obs, OpsTracker, Unit

ME, ENEMY = 0, 1
OURS, THEIRS = (10, 10), (100, 100)
START = (336, 336)
CC_POS = (1024, 1008)
FIELD_POS = (1312, 1008)
FIELD_ID = 900


def unit(uid, owner, name, pos, completed=True):
    return Unit(uid, owner, O.type_id(name), pos, COMPLETED if completed else 0)


def w(u, flag):
    return replace(u, flags=u.flags | flag)


def ordered(u, name, target=None):
    return replace(u, order=O.order(name), order_target=target)


def frame(f, units, dead=(), st=(0, 0, 0, 0)):
    return Obs(f, list(units), list(dead), *st)


def pre(fields, base_locs):
    return Precompute(list(base_locs), [], [], [(O.type_id("Resource_Mineral_Field"), p[0], p[1], a) for p, a in fields])


def tracker():
    return OpsTracker(ME, [ENEMY], OURS, pre([(FIELD_POS, 1500)], [(30, 30), (60, 60)]))


def cc():
    return unit(1, ME, "Terran_Command_Center", CC_POS)


def field(amount=1500):
    return replace(unit(FIELD_ID, 11, "Resource_Mineral_Field", FIELD_POS), resources=amount)


def scv(uid, order_name, target, carrying):
    u = ordered(unit(uid, ME, "Terran_SCV", (1200, 1008)), order_name, target)
    return w(u, CARRYING) if carrying else u


def ling(uid, pos):
    return unit(uid, ENEMY, "Zerg_Zergling", pos)


def test_052_r2_deliveries_by_last_gather_target():
    t = tracker()
    ref = unit(50, ME, "Terran_Refinery", (900, 900))
    base = [cc(), field(), ref]
    t.step(frame(100, base + [scv(10, "MiningMinerals", FIELD_ID, False), scv(11, "HarvestGas", 50, False)]))
    t.step(frame(200, base + [scv(10, "ReturnMinerals", 1, True), scv(11, "ReturnGas", 1, True)]))
    t.step(frame(300, base + [scv(10, "MoveToMinerals", FIELD_ID, False), scv(11, "MoveToGas", 50, False)]))
    assert (t.ops().mined, t.ops().gas) == (8, 8)
    t.step(frame(400, base + [scv(10, "ReturnMinerals", 1, True)]))
    t.step(frame(500, base + [scv(10, "ReturnMinerals", 1, True)]))
    t.step(frame(600, base + [scv(10, "MiningMinerals", FIELD_ID, False)]))
    assert t.ops().mined == 16
    t.step(frame(700, base + [scv(11, "ReturnGas", 1, True)]))
    t.step(frame(800, base + [scv(11, "MiningMinerals", FIELD_ID, False)]))
    assert (t.ops().mined, t.ops().gas) == (16, 16)
    t.step(frame(14_400, base + [scv(10, "ReturnMinerals", 1, True)]))
    t.step(frame(14_408, base + [scv(10, "MiningMinerals", FIELD_ID, False)]))
    assert t.ops().mined == 16 and t.ops().end_s == 600.0
    t = tracker()
    enemy = lambda c: replace(scv(20, "ReturnMinerals", 2, c), owner=ENEMY)
    unborn = lambda c: replace(scv(21, "ReturnMinerals", 2, c), flags=scv(21, "ReturnMinerals", 2, c).flags & ~COMPLETED)
    t.step(frame(100, [enemy(True), unborn(True)]))
    t.step(frame(200, [enemy(False), unborn(False)]))
    assert t.ops().mined == 0


def test_052_r2_income_windows_and_short_games():
    def trip(t, at, n):
        def all_(carry):
            return [scv(10, "ReturnMinerals" if carry else "MiningMinerals", FIELD_ID, carry) if i == 0 else scv(100 + i, "MiningMinerals", FIELD_ID, False)
                    for i in range(n)]
        t.step(frame(at - 1, [cc(), field()] + all_(True)))
        t.step(frame(at, [cc(), field()] + all_(False)))

    t = tracker()
    trip(t, 4_320, 10)
    trip(t, 4_330, 10)
    trip(t, 5_760, 10)
    m = t.ops()
    assert (m.inc_4m, m.inc_6m, m.inc_scv_4m, m.mined) == (16.0, None, 1.6, 24)
    t = tracker()
    trip(t, 5_000, 4)
    t.step(frame(5_759, [cc()]))
    m = t.ops()
    assert (m.inc_4m, m.inc_scv_4m, m.end_s) == (None, None, 5_759 / 24)
    t = tracker()
    t.step(frame(4_320, []))
    t.step(frame(5_040, [scv(100 + i, "MiningMinerals", None, False) for i in range(10)]))
    t.step(frame(5_760, [scv(100 + i, "MiningMinerals", None, False) for i in range(20)]))
    assert (t.ops().inc_4m, t.ops().inc_scv_4m) == (0.0, 0.0) and t.inc_scv[0] == 15 * 1_440
    t = tracker()
    t.step(frame(5_760, []))
    assert (t.ops().inc_4m, t.ops().inc_scv_4m) == (0.0, None)


def test_052_r2_mineral_line_buildings():
    def one(b, cc_pos):
        t = tracker()
        t.step(frame(240, [replace(cc(), pos=cc_pos), field(), b]))
        return t.ops().mline_bldg_n, t.ops().mline_bldg_s

    depot = lambda tx, ty, done=True: unit(5, ME, "Terran_Supply_Depot", (tx * 32 + 48, ty * 32 + 32), done)
    assert one(depot(35, 29), CC_POS) == (1, 10.0)
    assert one(depot(35, 29), (1024, 1009)) == (0, 0.0)
    assert one(depot(35, 33), CC_POS)[0] == 0
    assert one(depot(35, 32, False), CC_POS)[0] == 1
    assert one(depot(42, 31), CC_POS)[0] == 0
    assert one(unit(6, ME, "Terran_Bunker", (36 * 32 + 48, 31 * 32 + 32)), CC_POS)[0] == 1
    assert one(unit(7, ME, "Terran_Refinery", (36 * 32 + 64, 31 * 32 + 32)), CC_POS)[0] == 0
    assert one(unit(8, ME, "Terran_Comsat_Station", (36 * 32 + 32, 31 * 32 + 32)), CC_POS)[0] == 0
    assert one(w(unit(9, ME, "Terran_Barracks", (36 * 32 + 64, 31 * 32 + 48)), LIFTED), CC_POS)[0] == 0
    assert one(unit(9, ME, "Terran_Barracks", (36 * 32 + 64, 31 * 32 + 48)), CC_POS)[0] == 1
    t = tracker()
    for f in (240, 480, 720):
        t.step(frame(f, [cc(), field(), depot(35, 31), replace(depot(35, 32), id=77, owner=ENEMY)]))
    assert (t.ops().mline_bldg_n, t.ops().mline_bldg_s) == (1, 30.0)
    t = tracker()
    t.step(frame(240, [w(cc(), LIFTED), field(), depot(35, 31)]))
    assert t.ops().mline_bldg_n == 0


def test_052_r2_lifted_cc_and_stranded_scvs():
    t = tracker()
    miners = lambda: [scv(10, "MiningMinerals", FIELD_ID, False), scv(11, "MoveToMinerals", FIELD_ID, False)]
    t.step(frame(240, [cc(), field()] + miners()))
    assert (t.ops().cc_lift_s, t.ops().stranded_scv_s) == (0.0, 0.0)
    t.step(frame(480, [w(cc(), LIFTED), field()] + miners()))
    assert (t.ops().cc_lift_s, t.ops().stranded_scv_s) == (10.0, 20.0)
    t.step(frame(720, [w(cc(), LIFTED), field(), scv(10, "ReturnMinerals", 1, True), scv(12, "ReturnMinerals", 1, True)]))
    assert t.ops().stranded_scv_s == 30.0
    moved = lambda dx: replace(cc(), pos=(FIELD_POS[0] - dx, FIELD_POS[1]))
    t.step(frame(960, [moved(384), field()] + miners()))
    assert t.ops().stranded_scv_s == 30.0
    t.step(frame(1_200, [moved(385), field()] + miners()))
    assert t.ops().stranded_scv_s == 50.0


def test_052_r2_idle_and_oversaturation():
    fields = [((1312, 880 + 32 * i), 1500) for i in range(8)]
    t = OpsTracker(ME, [ENEMY], OURS, pre(fields, []))
    seen = lambda am: [replace(unit(900 + i, 11, "Resource_Mineral_Field", fields[i][0]), resources=a) for i, a in enumerate(am)]
    workers = lambda n: [scv(10 + i, "MiningMinerals", 900 + i % 8, False) for i in range(n)]
    t.step(frame(24, [cc()] + seen([1500] * 8) + workers(24)))
    assert t.ops().oversat_scv_s == 0.0
    t.step(frame(48, [cc()] + seen([1500] * 8) + workers(25)))
    assert t.ops().oversat_scv_s == 1.0
    t.step(frame(72, [cc()] + seen([1500] * 7 + [0]) + workers(24)))
    assert t.ops().oversat_scv_s == 4.0
    t.step(frame(96, [cc()] + workers(24)))
    assert t.ops().oversat_scv_s == 7.0
    t.step(frame(120, [cc()] + workers(24), dead=[906]))
    assert t.ops().oversat_scv_s == 13.0
    t = tracker()
    idle = w(unit(10, ME, "Terran_SCV", (500, 500)), IDLE)
    loaded = replace(w(unit(11, ME, "Terran_SCV", (500, 500)), IDLE | LOADED), loaded_in=99)
    t.step(frame(48, [idle, loaded, unit(12, ME, "Terran_SCV", (500, 500)), w(unit(13, ENEMY, "Terran_SCV", (500, 500)), IDLE)]))
    assert t.ops().idle_scv_s == 2.0


def test_052_r3_supply_block():
    rax = lambda: unit(3, ME, "Terran_Barracks", (2000, 2000))

    def blocked(st, units):
        t = tracker()
        t.step(frame(24, units, st=st))
        return t.ops().sblock_s == 1.0

    assert blocked((50, 0, 20, 20), [rax()])
    assert not blocked((49, 0, 20, 20), [rax()])
    assert not blocked((50, 0, 18, 20), [rax()])
    assert not blocked((500, 0, 400, 400), [rax()])
    assert blocked((500, 0, 398, 398), [rax()])
    for fl in (TRAINING, LIFTED, CONSTRUCTING):
        assert not blocked((500, 0, 20, 20), [w(rax(), fl)])
    assert not blocked((500, 0, 20, 20), [unit(3, ME, "Terran_Barracks", (2000, 2000), False)])
    assert not blocked((500, 0, 20, 20), [replace(rax(), build_queue=(O.type_id("Terran_Marine"),) + (O.NO_TYPE,) * 4)])
    assert blocked((500, 0, 20, 20), [rax(), unit(4, ME, "Terran_Supply_Depot", (2200, 2000), False)])
    fac = unit(5, ME, "Terran_Factory", (2000, 2200))
    assert blocked((75, 0, 18, 20), [fac]) and not blocked((74, 0, 18, 20), [fac])
    port = unit(6, ME, "Terran_Starport", (2000, 2400))
    assert blocked((150, 100, 18, 20), [port]) and not blocked((150, 99, 18, 20), [port])
    assert blocked((50, 0, 20, 20), [cc()])
    t = tracker()
    for f, used in ((24, 18), (48, 20), (72, 20), (96, 18), (120, 20)):
        t.step(frame(f, [rax()], st=(100, 0, used, 20)))
    m = t.ops()
    assert (m.sblock_n, m.sblock_first_s, m.sblock_s) == (2, 2.0, 3.0)


def test_052_r4_float_thresholds_and_cc_exception():
    def run(units):
        t = tracker()
        t.step(frame(24, units, st=(1000, 300, 0, 0)))
        return t.ops().float_min_rs, t.ops().float_gas_rs

    assert run([]) == (600.0, 100.0)
    assert run([cc(), w(unit(3, ME, "Terran_Barracks", (2000, 2000)), LIFTED), unit(5, ME, "Terran_Factory", (2000, 2200))]) == (450.0, 50.0)
    assert run([unit(5, ME, "Terran_Factory", (2000, 2200), False)]) == (600.0, 100.0)
    placer = lambda pos: replace(ordered(unit(10, ME, "Terran_SCV", (500, 500)), "PlaceBuilding"), order_pos=pos)
    assert run([placer((1984 + 96, 1968))]) == (0.0, 100.0)
    assert run([placer((1984 + 97, 1968))])[0] == 600.0
    assert run([cc(), placer(CC_POS)])[0] == 550.0
    assert run([replace(placer((1984, 1968)), order=O.order("Move"))])[0] == 600.0


def test_052_r5_rush_entry_boundaries():
    def entered(f, u):
        t = tracker()
        t.step(frame(f, [u]))
        r = t.rush_combat()
        return None if r is None else r.in_s

    assert entered(7_199, ling(50, (START[0] + 384, START[1]))) == 7_199 / 24
    assert entered(7_199, ling(50, (START[0] + 385, START[1]))) is None
    assert entered(7_200, ling(50, START)) is None
    for name in ("Zerg_Mutalisk", "Zerg_Drone", "Zerg_Sunken_Colony"):
        assert entered(100, unit(50, ENEMY, name, START)) is None
    assert entered(100, unit(50, 11, "Zerg_Zergling", START)) is None
    t = tracker()
    t.step(frame(100, []))
    assert t.rush_combat() is None


def test_052_r5_rush_pull_losses_and_kills():
    attacker = lambda uid, name: ordered(unit(uid, ME, "Terran_SCV", START), name, 60)
    t = tracker()
    t.step(frame(2_000, [attacker(10, "AttackUnit"), ling(60, START), ling(61, START), unit(62, ENEMY, "Zerg_Drone", START)]))
    t.step(frame(2_100, [attacker(10, "AttackUnit"), attacker(11, "Attack1"), ling(60, START)]))
    assert t.play_until(14_400) == 14_400 and t.play_until(3_000) == 4_160
    t.step(frame(2_400, [attacker(10, "AttackUnit"), attacker(11, "AttackMove"), attacker(12, "AttackFixedRange"),
                         ordered(unit(13, ME, "Terran_SCV", START), "Move")], dead=[60, 62, 11]))
    t.step(frame(2_500, [attacker(10, "Attack2")], dead=[12, 13, 999]))
    t.step(frame(4_161, [attacker(i, "Attack1") for i in range(20, 30)], dead=[10, 61]))
    r = t.rush_combat()
    assert r.in_s == 2_000 / 24
    assert (r.enemy_max, r.pull_s, r.pull_max, r.scv_move_max) == (2, 400 / 24, 3, 1)
    assert (r.scv_lost, r.kills) == (3, 1)
    t = tracker()
    t.step(frame(2_900, [unit(10, ME, "Terran_SCV", START)]))
    t.step(frame(3_000, [ling(60, START)], dead=[10]))
    assert t.rush_combat().scv_lost == 0


def test_052_r5_rush_bunker():
    bunker = lambda done: unit(30, ME, "Terran_Bunker", (400, 400), done)

    def marine(uid, loaded):
        u = unit(uid, ME, "Terran_Marine", (400, 400))
        return replace(w(u, LOADED), loaded_in=30) if loaded else u

    t = tracker()
    t.step(frame(3_000, [ling(60, START), bunker(True), marine(40, False)]))
    t.step(frame(3_240, [bunker(True), marine(40, False), marine(41, False)]))
    t.step(frame(3_480, [bunker(True), marine(40, True), marine(41, True)]))
    t.step(frame(3_720, [bunker(True), marine(40, True), marine(41, False)]))
    r = t.rush_combat()
    assert (r.bunker_load_s, r.bunker_marines_max, r.bunker_empty_s) == (20.0, 2, 10.0)
    t = tracker()
    t.step(frame(2_000, [bunker(True), marine(40, False)]))
    t.step(frame(3_000, [ling(60, START), bunker(True), marine(40, True)]))
    assert t.rush_combat().bunker_load_s == 0.0
    t = tracker()
    t.step(frame(2_000, [bunker(True), marine(40, True)]))
    t.step(frame(3_000, [ling(60, START), bunker(True), marine(40, False)]))
    t.step(frame(3_480, [bunker(True), marine(40, True)]))
    assert t.rush_combat().bunker_load_s == 20.0
    t = tracker()
    t.step(frame(3_000, [ling(60, START), bunker(False), marine(40, False)]))
    t.step(frame(3_240, [bunker(False), marine(40, False)]))
    r = t.rush_combat()
    assert (r.bunker_load_s, r.bunker_empty_s, r.bunker_marines_max) == (None, 0.0, 0)


def test_052_r5_rush_focus_hhi():
    at = lambda uid, tgt: ordered(unit(uid, ME, "Terran_Marine", START), "AttackUnit", tgt)

    def run(obs):
        t = tracker()
        for i, units in enumerate(obs):
            t.step(frame(3_000 + 24 * i, [ling(60, START), ling(61, START)] + units))
        r = t.rush_combat()
        return r.focus_hhi, r.focus_obs

    assert run([[at(1, 60), at(2, 60)]]) == (1.0, 1)
    assert run([[at(1, 60), at(2, 61)]]) == (0.5, 1)
    assert run([[at(1, 60), at(2, 60)], [at(1, 60), at(2, 61)]]) == (0.75, 2)
    assert run([[at(1, 60)], [at(1, 60), at(2, 999)], [ordered(at(1, 60), "Attack1", 60), at(2, 60)]]) == (None, 0)


def test_052_ac2_field_check():
    t = tracker()
    far = lambda a: replace(unit(901, 11, "Resource_Mineral_Field", (3000, 3000)), resources=a)
    theirs = lambda: replace(unit(902, 11, "Resource_Mineral_Field", (3000, 3200)), resources=1200)
    scout = lambda: scv(12, "MoveToMinerals", 902, False)
    gas = lambda: scv(13, "ReturnGas", 1, True)
    t.step(frame(100, [cc(), field(1500), scv(10, "MiningMinerals", FIELD_ID, False), scout(), theirs()]))
    t.step(frame(200, [cc(), field(1492), scv(10, "ReturnMinerals", 1, True), scout(), theirs()]))
    t.step(frame(300, [cc(), field(1484), scv(10, "MiningMinerals", FIELD_ID, False), scv(11, "MiningMinerals", 901, False), far(300), scout(),
                       scv(13, "HarvestGas", None, False)]))
    t.step(frame(400, [cc(), field(1476), scv(10, "ReturnMinerals", 1, True), scv(11, "ReturnMinerals", 1, True), far(292), scout(), gas()]))
    t.step(frame(500, [cc(), field(1476), scv(10, "ReturnMinerals", 1, True), scv(11, "MiningMinerals", 901, False), far(284), scout(), gas()]))
    assert t.ops().mined == 16
    want = FieldCheck(24, 2, 1, 4, 4, 1, 0)
    assert t.field_check() == want
    t.step(frame(14_400, [field(1476)]))
    t.step(frame(14_408, [cc(), field(1000), scv(10, "MiningMinerals", FIELD_ID, False)]))
    assert t.field_check() == want


def test_052_ac2_field_check_mined_out_and_lost_cargo():
    t = OpsTracker(ME, [ENEMY], OURS, pre([(FIELD_POS, 16), ((1312, 1104), 1500)], [(30, 30), (60, 60)]))
    t.step(frame(100, [cc(), field(16), scv(10, "MiningMinerals", FIELD_ID, False)]))
    t.step(frame(200, [cc(), field(8), scv(10, "ReturnMinerals", 1, True)]))
    t.step(frame(300, [cc(), scv(10, "MiningMinerals", FIELD_ID, False), scv(11, "HarvestGas", None, False)]))
    assert t.field_check() == FieldCheck(8, 1, 0, 2, 2, 0, 0)
    t.step(frame(400, [cc(), scv(10, "ReturnMinerals", 1, True), scv(11, "ReturnGas", 1, True)], dead=[FIELD_ID]))
    t.step(frame(500, [cc()], dead=[10, 11]))
    assert t.ops().mined == 8
    assert t.field_check() == FieldCheck(16, 1, 0, 0, 2, 0, 8)


def test_052_r1_window_end_repeat_and_deaths():
    rax = unit(3, ME, "Terran_Barracks", (2000, 2000))
    depot = unit(5, ME, "Terran_Supply_Depot", (35 * 32 + 48, 31 * 32 + 32))
    t = tracker()
    t.step(frame(14_400, [cc(), field()], st=(100, 0, 18, 20)))
    t.step(frame(14_424, [cc(), field(), rax, depot], st=(100, 0, 20, 20)))
    m = t.ops()
    assert (m.sblock_n, m.sblock_first_s, m.sblock_s, m.mline_bldg_n, m.mline_bldg_s) == (0, None, 0.0, 0, 0.0)
    at = lambda uid, tgt: ordered(unit(uid, ME, "Terran_Marine", START), "AttackUnit", tgt)
    t = tracker()
    obs = lambda: frame(3_000, [ling(60, START), ling(61, START), at(1, 60), at(2, 61)])
    t.step(obs())
    t.step(obs())
    assert t.rush_combat().focus_obs == 1
    t = tracker()
    t.step(frame(3_000, [ling(60, START), unit(61, ENEMY, "Zerg_Mutalisk", START), scv(10, "ReturnMinerals", 1, True)]))
    t.step(frame(3_024, [], dead=[61, 10]))
    r = t.rush_combat()
    assert (r.kills, r.scv_lost, t.ops().mined) == (1, 1, 0)


def test_052_r2_shared_field_belongs_to_the_nearer_base():
    t = tracker()
    far = replace(cc(), id=2, pos=(1601, 1008))
    t.step(frame(24, [cc(), far, field()] + [scv(10 + i, "MiningMinerals", FIELD_ID, False) for i in range(4)]))
    assert t.ops().oversat_scv_s == 1.0


def test_052_ac1_integrals_ignore_observation_spacing():
    def world(f):
        phase = (max(f - 1, 0) // 960) % 4
        units = [w(cc(), LIFTED) if phase == 1 else cc(), field(), unit(3, ME, "Terran_Barracks", (2000, 2000)),
                 unit(6, ME, "Terran_Bunker", (36 * 32 + 48, 31 * 32 + 32))]
        units += [w(scv(10, "MiningMinerals", FIELD_ID, False), IDLE) if i == 0 else scv(10 + i, "MiningMinerals", FIELD_ID, False) for i in range(4 + phase)]
        if 2_880 <= f < 5_040:
            units.append(ling(60, START))
        if f > 2_880:
            units.append(unit(40, ME, "Terran_Marine", (400, 400)))
        return frame(f, units, st=(300 + 100 * phase, 250, 20 if phase == 2 else 10, 20))

    def run(step):
        t = tracker()
        f = 0
        while f <= 15_360:
            t.step(world(f))
            f += step
        return t.ops(), t.rush_combat().bunker_empty_s

    a, ea = run(96)
    for step in (8, 24):
        b, eb = run(step)
        for k in ("mline_bldg_s", "cc_lift_s", "idle_scv_s", "stranded_scv_s", "sblock_s", "float_min_rs", "float_gas_rs", "oversat_scv_s"):
            assert getattr(a, k) == getattr(b, k), (k, step)
        assert ea == eb
        assert (a.inc_scv_4m, a.inc_scv_10m, a.end_s, a.sblock_n) == (b.inc_scv_4m, b.inc_scv_10m, b.end_s, b.sblock_n)
    assert a.cc_lift_s > 0 and a.sblock_s > 0 and a.float_min_rs > 0 and a.mline_bldg_s > 0 and ea > 0 and a.idle_scv_s > 0 and a.stranded_scv_s > 0
    assert a.end_s == 600.0


def test_052_r6_object_keys_in_interface_order():
    assert json.dumps(asdict(tracker().ops()), separators=(",", ":")) == (
        '{"end_s":0.0,"mined":0,"gas":0,"inc_4m":null,"inc_6m":null,"inc_8m":null,"inc_10m":null,"inc_scv_4m":null,"inc_scv_6m":null,'
        '"inc_scv_8m":null,"inc_scv_10m":null,"mline_bldg_n":0,"mline_bldg_s":0.0,"cc_lift_s":0.0,"stranded_scv_s":0.0,"idle_scv_s":0.0,'
        '"oversat_scv_s":0.0,"sblock_s":0.0,"sblock_n":0,"sblock_first_s":null,"float_min_rs":0.0,"float_gas_rs":0.0}')
    assert json.dumps(asdict(O.RushCombat()), separators=(",", ":")) == (
        '{"in_s":0.0,"enemy_max":0,"pull_s":null,"pull_max":0,"scv_move_max":0,"scv_lost":0,"kills":0,"bunker_marines_max":0,'
        '"bunker_load_s":null,"bunker_empty_s":0.0,"focus_hhi":null,"focus_obs":0}')
    assert [c[1:] for c in tracker().cheapest] == [(50, 0, 2), (50, 0, 2), (75, 0, 4), (150, 100, 4)]


def test_052_r7_opsdump_counts_the_observation_past_the_window():
    from uranium.measure import opsdump as D

    obs = lambda: [frame(f, [cc(), field()] + [scv(10 + i, "MiningMinerals", FIELD_ID, False) for i in range(5)]) for f in range(1, 16_000, 2)]
    a = tracker()
    n = D.count(a, obs(), [])
    b = tracker()
    for o in obs():
        if (o.frame - 1) % 8 == 0 and o.frame <= 14_401:
            b.step(o)
    assert a.last == 14_401 and n == 1_801
    assert a.ops() == b.ops() and a.ops().end_s == 600.0 and a.ops().inc_10m == 0.0 and a.ops().inc_scv_10m == 0.0


def test_052_r6_t0_session_counts_the_final_observation():
    import numpy as np

    from uranium import proto
    from uranium.agent.policies import T0Policy
    from uranium.agent.server import Game, Result, final_frame
    from uranium.measure.scout import KEYS, ScoutTracker
    from uranium.measure.session import SessionMetrics

    class Bot:
        build = "standard"

        def react_stats(self):
            return None

        def tp_stats(self):
            return None

        def close(self):
            pass

    def raw(f):
        body = np.zeros(1, proto.RAW_FRAME)
        body[0]["frame"] = f
        return proto.encode(proto.MSG_RAW_FRAME, body, {"units": np.zeros(0, proto.UNIT)})

    pol = T0Policy(hints=None)
    pol.bots[1] = Bot()
    m = SessionMetrics(ScoutTracker(ME, [ENEMY], None, []), tracker())
    m.ops.step(frame(11_000, []))
    end = np.zeros(1, proto.GAME_END)
    end[0]["frame"], end[0]["winner"] = 11_520, 0
    msg = proto.encode(proto.MSG_GAME_END, end, {"final_frame": np.frombuffer(raw(11_520), np.uint8)})
    g = Game(session=1, game_id=1, slot=0, mode=0, info=b"")
    r = Result(1, 0, True, msg)
    assert "scripted" not in pol.end(g, r)
    pol.bots[1], r.metrics = Bot(), m.record(final_frame(r))
    out = pol.end(g, r)
    assert out["scripted"]["ops"]["end_s"] == 480.0
    assert list(out["scripted"]) == [*KEYS, "react", "ops", "rush_combat"] and out["scripted"]["react"] is None and out["scripted"]["scv_8m"] == 0


def test_052_r6_kept_mineral_line_equals_a_fresh_one():
    rng = np.random.default_rng(4)
    kept, fresh = tracker(), tracker()
    used = 0
    for i in range(60):
        units = [cc()] if rng.random() < 0.8 else []
        units += [field(int(a)) for a in rng.integers(0, 2, 1) * 1500]
        units.append(unit(5, ME, "Terran_Supply_Depot", (int(rng.integers(30, 40)) * 32, int(rng.integers(28, 36)) * 32)))
        fresh.line_key = None
        for t in (kept, fresh):
            t.step(frame(6 * (i + 1), units))
        used += bool(kept.line)
        assert kept.line == fresh.line and kept.record() == fresh.record()
    assert used > 10
