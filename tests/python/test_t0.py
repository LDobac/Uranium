import ctypes
import json
import sys
import tomllib
from functools import cache

import numpy as np
import pytest

from uranium import cpp, proto, t0

pytestmark = pytest.mark.cpp

ROOT = t0.cpp.ROOT
GOLDEN = 0x99C9CDDBF89E4AC5
OURS, THEIRS, NATURAL = (10, 10), (110, 110), (10, 26)
HINTS = dict(base_locs=[OURS, THEIRS, NATURAL, (60, 60)], chokes=[(24, 10), (10, 40), (100, 100)])
CC, BARRACKS, DEPOT, BUNKER, SCV, MARINE = 106, 111, 109, 125, 7, 0
HATCHERY, SPAWNING_POOL, ZERGLING = 131, 142, 37
COMPLETED, IDLE, CARRYING = 1, 1 << 10, 1 << 8
RACE_IDS = {"zerg": 0, "terran": 1, "protoss": 2, "random": 6}
ORDERS = ("Move", "Attack", "Patrol", "Hold", "Stop", "RightClick", "Siege", "Unsiege", "Cloak", "Decloak", "Burrow", "Unburrow", "Lift",
          "Land", "Load", "UnloadAll", "Repair", "Gather", "ReturnCargo", "UseTech", "Unload")
CANCELS = ("Construction", "Train", "Research", "Upgrade", "Addon", "Morph")


@cache
def _t0_test_lib() -> ctypes.CDLL:
    name = "uranium_t0_test.dll" if sys.platform == "win32" else "liburanium_t0_test.so"
    path = cpp.lib_path().parent / name
    if not path.is_file():
        raise cpp.NativeError(f"T0 test library not found: {path}")
    lb = ctypes.CDLL(str(path))
    u32, i32, u64, cp = ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_char_p
    for fn, res, args in (("ur_t0_golden_digest", u64, [i32]), ("ur_t0_selftest_count", u32, []), ("ur_t0_selftest_name", cp, [u32]),
                          ("ur_t0_selftest_run", i32, [u32, cp, u64])):
        f = getattr(lb, fn)
        f.restype = res
        f.argtypes = args
    return lb


def golden_digest(via_messages: bool = False) -> int:
    return _t0_test_lib().ur_t0_golden_digest(1 if via_messages else 0)


def selftests() -> list[str]:
    lb = _t0_test_lib()
    return [lb.ur_t0_selftest_name(i).decode() for i in range(lb.ur_t0_selftest_count())]


def run_selftest(name: str) -> str | None:
    lb = _t0_test_lib()
    msg = ctypes.create_string_buffer(4096)
    r = lb.ur_t0_selftest_run(selftests().index(name), msg, len(msg))
    return None if r == 0 else msg.value.decode(errors="replace")


def _selftest_names() -> list[str]:
    try:
        return selftests()
    except Exception:
        return ["library_not_built"]


def _table(name: str) -> dict[int, dict]:
    with open(ROOT / "tables" / f"{name}.toml", "rb") as f:
        return {r["id"]: r for r in tomllib.load(f)["rows"]}


def game_info(enemy: str = "zerg", me: str = "terran") -> bytes:
    players = np.zeros(2, proto.PLAYER)
    players[0] = (0, RACE_IDS[me], 1, 0, OURS[0], OURS[1], b"a")
    players[1] = (1, RACE_IDS[enemy], 0, 1, proto.ID_NONE, proto.ID_NONE, b"b")
    body = np.zeros(1, proto.GAME_INFO)
    body[0]["map_name"] = b"t"
    body[0]["width_tiles"], body[0]["height_tiles"], body[0]["self_player"] = 128, 128, 0
    return proto.encode(proto.MSG_GAME_INFO, body, {
        "players": players,
        "walkable": proto.pack_bits(np.ones(512 * 512, np.uint8)),
        "buildable": proto.pack_bits(np.ones(128 * 128, np.uint8)),
        "ground_height": np.zeros(128 * 128, np.uint8),
        "start_locations": np.array([OURS, THEIRS], proto.TILE),
    })


def depot_center(t):
    return t[0] * 32 + 64, t[1] * 32 + 48


def home():
    return depot_center(OURS)


def unit(uid, ty, pos, owner=0, hp=40, flags=COMPLETED | IDLE):
    return dict(id=uid, owner=owner, type=ty, x=pos[0], y=pos[1], hp=hp, flags=flags)


def raw_frame(n: int, units: list[dict], minerals: int, supply_used: int, supply_total: int = 60) -> bytes:
    recs = np.zeros(len(units), proto.UNIT)
    for name in proto.UNIT_ID_FIELDS + ("order_x", "order_y"):
        recs[name] = proto.ID_NONE
    recs["build_queue"] = proto.UNIT_TYPE_NONE
    recs["build_type"] = proto.UNIT_TYPE_NONE
    recs["rally_x"] = recs["rally_y"] = proto.POS_NONE
    for i, u in enumerate(units):
        for k, v in u.items():
            recs[i][k] = v
    body = np.zeros(1, proto.RAW_FRAME)
    body[0]["frame"], body[0]["width_tiles"], body[0]["height_tiles"] = n, 128, 128
    body[0]["self_state"]["minerals"] = minerals
    body[0]["self_state"]["supply_used"] = supply_used
    body[0]["self_state"]["supply_total"] = supply_total
    return proto.encode(proto.MSG_RAW_FRAME, body, {
        "units": recs,
        "visibility": proto.pack_bits(np.ones(128 * 128, np.uint8)),
        "explored": proto.pack_bits(np.zeros(128 * 128, np.uint8)),
        "creep": proto.pack_bits(np.zeros(128 * 128, np.uint8)),
    })


def base(scvs: int, step: int = 10) -> list[dict]:
    h = home()
    v = [unit(1, CC, h), unit(2, BARRACKS, (h[0] + 200, h[1] + 160)), unit(3, 176, (h[0] - 200, h[1]), owner=11),
         unit(6, DEPOT, (h[0] - 48, h[1] - 160)), unit(7, DEPOT, (h[0] + 80, h[1] - 160))]
    return v + [unit(100 + i, SCV, (h[0] - 100, h[1] + step * i)) for i in range(scvs)]


def golden_units(n: int) -> tuple[list[dict], int]:
    h = home()
    scvs = min(4 + n // 300, 22)
    if n < 1600:
        u = [unit(1, CC, h), unit(3, 176, (h[0] - 200, h[1]), owner=11)]
        u += [unit(100 + i, SCV, (h[0] - 100, h[1] + 4 * i)) for i in range(scvs)]
    else:
        u = base(scvs)
    if 2800 <= n < 3100:
        m = depot_center(THEIRS)
        u += [unit(80, HATCHERY, m, owner=1), unit(81, SPAWNING_POOL, (m[0] + 160, m[1]), owner=1)]
    if 4000 <= n < 5000:
        u.append(unit(60, BUNKER, (h[0] + 160, h[1] + 64), hp=250))
        u += [unit(200 + i, MARINE, (h[0] + 40, h[1] + 100 + 8 * i)) for i in range(6)]
        u += [unit(90 + i, ZERGLING, (h[0] + 160 + 10 * i, h[1] + 128), owner=1) for i in range(4)]
    if n % 96 == 0:
        for x in [x for x in u if x["type"] == SCV][:2]:
            x["flags"] = COMPLETED | IDLE | CARRYING
    return u, scvs


def _target(c) -> str:
    if c["target_unit"] != proto.ID_NONE:
        return f"Unit({int(c['target_unit'])})"
    return f"Pos(({int(c['x'])}, {int(c['y'])}))"


def _order(c) -> str:
    name = ORDERS[int(c["order"])]
    if name in ("Move", "Attack", "RightClick"):
        return f"{name}({_target(c)})"
    if name in ("Patrol", "Land"):
        return f"{name}(({int(c['x'])}, {int(c['y'])}))"
    if name in ("Load", "Repair", "Gather", "Unload"):
        return f"{name}({int(c['target_unit'])})"
    if name == "UnloadAll":
        return "UnloadAll(None)" if c["x"] == proto.ID_NONE else f"UnloadAll(Some(({int(c['x'])}, {int(c['y'])})))"
    if name == "UseTech":
        t = "None" if c["target_unit"] == proto.ID_NONE and c["x"] == proto.ID_NONE else f"Some({_target(c)})"
        return f"UseTech {{ tech: {int(c['type'])}, target: {t} }}"
    return name


def act_debug(act_msg: bytes) -> str:
    kind, _, arrays = proto.decode(act_msg)
    assert kind == proto.MSG_ACT
    pool = arrays["unit_pool"]
    out = []
    for c in arrays["cmds"]:
        k, u, ty = int(c["kind"]), int(c["unit"]), int(c["type"])
        if k == 0:
            off, n = int(c["units_offset"]), int(c["n_units"])
            ids = ", ".join(str(int(x)) for x in pool[off:off + n])
            out.append(f"Unit {{ units: [{ids}], order: {_order(c)}, queued: {'true' if c['queued'] else 'false'} }}")
        elif k == 1:
            out.append(f"Build {{ worker: {u}, unit_type: {ty}, tile: ({int(c['x'])}, {int(c['y'])}) }}")
        elif k == 2:
            out.append(f"BuildAddon {{ building: {u}, unit_type: {ty} }}")
        elif k == 3:
            out.append(f"Train {{ building: {u}, unit_type: {ty} }}")
        elif k == 4:
            out.append(f"Morph {{ unit: {u}, unit_type: {ty} }}")
        elif k == 5:
            out.append(f"Research {{ building: {u}, tech: {ty} }}")
        elif k == 6:
            out.append(f"Upgrade {{ building: {u}, upgrade: {ty} }}")
        elif k == 7:
            out.append(f"Cancel {{ unit: {u}, kind: {CANCELS[int(c['cancel_kind'])]} }}")
        else:
            out.append(f"SetRally {{ building: {u}, target: {_target(c)} }}")
    return "[" + ", ".join(out) + "]"


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def test_terran_react_golden_digest_021_ac4():
    assert golden_digest() == GOLDEN
    assert golden_digest(via_messages=True) == GOLDEN


def test_terran_react_golden_digest_through_the_c_api_062_ac3():
    lines = []
    with t0.T0Bot(game_info(), "terran_react", **HINTS) as bot:
        assert bot.build == "terran_react"
        for n in range(8, 7201, 8):
            u, scvs = golden_units(n)
            lines.append(f"{n} {act_debug(bot.act(raw_frame(n, u, 120 + n % 400, 2 * scvs)))}")
    assert fnv1a64("\n".join(lines).encode()) == GOLDEN


@pytest.mark.parametrize("name", _selftest_names())
def test_cpp_selftest_062_r8(name):
    assert run_selftest(name) is None


def test_selftests_cover_the_rust_suites_062_r8():
    names = selftests()
    assert len(names) == len(set(names)) >= 70
    assert all(any(tag in n for tag in ("_021_", "_022_", "_041_", "_050_", "_062_")) for n in names)


def test_t0_layout_matches_dtypes_062_r5():
    assert t0.layout_mismatches() == []


def test_unit_and_order_ids_match_the_tables_013_r1():
    units = {r["name"]: i for i, r in _table("unit_types").items()}
    techs = {r["name"]: i for i, r in _table("tech_types").items()}
    orders = {r["name"]: i for i, r in _table("order_types").items()}
    tables = {"unit": units, "tech": techs, "order": orders}
    consts = t0.constants()
    assert consts
    for key, value in consts.items():
        kind, name = key.split(":", 1)
        assert tables[kind].get(name) == value, key


def test_type_bits_match_the_unit_table_013_r1():
    rows = _table("unit_types")
    races = {"Zerg": 1, "Terran": 2, "Protoss": 3}
    for i in range(proto.UNIT_TYPE_NONE + 6):
        r = rows.get(i)
        bits = t0.type_bits(i)
        if r is None:
            assert bits & (t0.TYPE_KNOWN | t0.TYPE_ARMY | t0.TYPE_FLYER) == 0, i
            continue
        f = set(r["flags"])
        army = not ("Worker" in f or "Building" in f or r["name"].startswith("Spell_")
                    or r["name"] in ("Zerg_Larva", "Zerg_Egg", "Zerg_Lurker_Egg", "Zerg_Cocoon", "Zerg_Overlord"))
        assert bits & t0.TYPE_KNOWN, r["name"]
        assert bool(bits & t0.TYPE_ARMY) == army, r["name"]
        assert bool(bits & t0.TYPE_FLYER) == ("Flyer" in f), r["name"]
        assert (bits >> t0.TYPE_RACE_SHIFT) & 3 == races.get(r["race"], 0), r["name"]
        if r["name"].startswith(("Terran_", "Zerg_", "Protoss_")):
            assert bool(bits & 128) == ("Building" in f), r["name"]
    assert t0.type_bits(len(rows)) == 0


def test_builds_and_hints_021_r8():
    assert t0.builds() == ["standard", "zerg_rush", "terran_drop", "protoss_dt", "zerg_muta", "terran_react", "terran_tp"]
    assert [t0.needs_map_hints(b) for b in t0.builds()] == [False] * 5 + [True] * 2
    with pytest.raises(t0.T0Error):
        t0.build_id("nope")


def test_act_message_and_react_stats_021_r8():
    with t0.T0Bot(game_info(), "terran_react", **HINTS) as bot:
        msg = bot.act(raw_frame(100, base(4), 0, 8))
        kind, body, _ = proto.decode(msg)
        assert kind == proto.MSG_ACT
        assert (int(body["advance_frames"]), int(body["valid_until_frame"]), int(body["surrender"])) == (8, 0xFFFFFFFF, 0)
        assert bot.tp_stats() is None
        assert bot.react_stats() == {
            "main_frame": None, "rush_frame": None, "rush_rule": None, "defences": 0, "macro_frame": None, "expand_frame": None,
            "branch": "macro", "pool_start_frame": None, "pool_seen_frame": None, "lings_max": 0, "contact_frame": None,
            "bunker_frame": None, "rule_frames": {},
        }
        u = base(12) + [unit(90, ZERGLING, depot_center((60, 60)), owner=1), unit(91, ZERGLING, depot_center((60, 60)), owner=1)]
        bot.act(raw_frame(2008, u, 100, 24))
        s = bot.react_stats()
        assert (s["branch"], s["rush_rule"], s["rush_frame"], s["defences"], s["rule_frames"]) == ("defence", "lings", 2008, 1, {"lings": 2008})


def test_lobby_race_picks_the_teacher_022_r2():
    for race, tp in (("zerg", False), ("terran", True), ("protoss", True), ("random", True)):
        with t0.T0Bot(game_info(race), "terran_tp", **HINTS) as bot:
            assert bot.build == ("terran_tp" if tp else "terran_react")
            bot.act(raw_frame(100, base(4), 0, 8))
            assert (bot.tp_stats() is not None, bot.react_stats() is not None) == (tp, not tp)
    with t0.T0Bot(game_info("protoss"), "terran_tp", **HINTS) as bot:
        bot.act(raw_frame(100, base(4), 0, 8))
        assert bot.tp_stats()["rule_frames"] == {} and bot.tp_stats()["branch"] == "macro"


def test_standard_builds_run_without_hints_021_r1():
    for build in t0.builds():
        with t0.T0Bot(game_info(), build) as bot:
            for n in range(8, 400, 8):
                kind, _, arrays = proto.decode(bot.act(raw_frame(n, base(6), 400, 12)))
                assert kind == proto.MSG_ACT
                assert all(int(c["n_units"]) <= 12 for c in arrays["cmds"])


def test_same_messages_same_acts_062_r7():
    def run():
        with t0.T0Bot(game_info(), "terran_react", **HINTS) as bot:
            return [bot.act(raw_frame(n, *golden_units(n)[:1], 300, 24)) for n in range(1600, 4200, 8)]
    assert run() == run()


def test_bad_messages_are_rejected_062_r5():
    with pytest.raises(t0.T0Error):
        t0.T0Bot(b"\0" * 16, "terran_react")
    with pytest.raises(t0.T0Error):
        t0.T0Bot(raw_frame(8, [], 0, 0), "terran_react")
    with t0.T0Bot(game_info(), "terran_react") as bot:
        with pytest.raises(t0.T0Error):
            bot.act(game_info())


CROSS = ROOT / "tests" / "fixtures" / "t0_cross_062_ac2.json"
CROSS_RACES = ("terran", "protoss", "zerg")


RACE_TYPES = {
    "terran": {CC: CC, SCV: SCV, BARRACKS: BARRACKS, DEPOT: DEPOT, MARINE: MARINE, BUNKER: BUNKER},
    "protoss": {CC: 154, SCV: 64, BARRACKS: 160, DEPOT: 156, MARINE: 65, BUNKER: 162},
    "zerg": {CC: HATCHERY, SCV: 41, BARRACKS: SPAWNING_POOL, DEPOT: 42, MARINE: ZERGLING, BUNKER: 146},
}
ENEMY_TYPES = {
    "zerg": {HATCHERY: HATCHERY, SPAWNING_POOL: SPAWNING_POOL, ZERGLING: ZERGLING},
    "protoss": {HATCHERY: 154, SPAWNING_POOL: 160, ZERGLING: 65},
    "terran": {HATCHERY: CC, SPAWNING_POOL: BARRACKS, ZERGLING: MARINE},
}


def cross_units(n: int, me: str, enemy: str) -> tuple[list[dict], int]:
    u, scvs = golden_units(n)
    for x in u:
        x["type"] = (RACE_TYPES[me] if x["owner"] == 0 else ENEMY_TYPES[enemy] if x["owner"] == 1 else {}).get(x["type"], x["type"])
    if me == "zerg":
        h = home()
        u += [unit(300 + i, 35, (h[0] - 20 + 8 * i, h[1] + 40)) for i in range(3)]
    return u, scvs


def cross_digest(build: str, me: str, enemy: str) -> str:
    h = 0xCBF29CE484222325
    with t0.T0Bot(game_info(enemy, me), build, **HINTS) as bot:
        for n in range(8, 7201, 8):
            u, scvs = cross_units(n, me, enemy)
            for b in bot.act(raw_frame(n, u, 120 + n % 400, 2 * scvs)):
                h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def cross_table() -> dict[str, str]:
    return {f"{b}/{m}/{e}": cross_digest(b, m, e) for b in t0.builds() for m in CROSS_RACES for e in CROSS_RACES}


def test_cross_compiler_act_digests_062_ac2():
    want = json.loads(CROSS.read_text(encoding="utf-8"))
    assert len(want) == 63
    assert cross_table() == want


def test_production_library_has_no_test_entry_points_062_r8():
    lb = cpp.load()
    assert not any(hasattr(lb, n) for n in ("ur_t0_golden_digest", "ur_t0_selftest_count", "ur_t0_selftest_run"))


SIM = ROOT / "tests" / "fixtures" / "t0_sim_062_ac2.json"


def sim_digest(key: str) -> tuple[str, int]:
    import t0_sim

    build, me, enemy, kw = t0_sim.SCENARIOS[key]
    lines = []
    surrenders = 0

    def on(n, sim, units, act):
        nonlocal surrenders
        _, body, _ = proto.decode(act)
        surrenders += int(body["surrender"])
        lines.append(f"{n} {act_debug(act)}")

    with t0.T0Bot(game_info(enemy, me), build, **HINTS) as bot:
        t0_sim.run(bot, t0_sim.Sim(me, enemy, **kw), on)
    return f"{fnv1a64(chr(10).join(lines).encode()):016x}", surrenders


def _sim_keys() -> list[str]:
    try:
        return sorted(json.loads(SIM.read_text(encoding="utf-8")))
    except OSError:
        return ["fixture_missing"]


@pytest.mark.parametrize("key", _sim_keys())
def test_simulated_game_digests_062_ac2_021_ac4(key):
    want = json.loads(SIM.read_text(encoding="utf-8"))
    assert len(want) == 65
    got, surrenders = sim_digest(key)
    assert got == want[key]
    assert surrenders == 0
