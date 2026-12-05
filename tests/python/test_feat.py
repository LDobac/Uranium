import hashlib
import json
import shutil
import time

import numpy as np
import pytest

import feat_kit as kit
from feat_kit import ENEMY, H, NEUTRAL, SELF, W, Builder
from uranium import feat, proto, tables

pytestmark = pytest.mark.cpp

CAPS = ("can_move", "can_attack", "is_worker", "can_be_loaded", "is_transport_loaded", "can_stim", "can_siege", "can_unsiege", "can_cloak",
        "can_decloak", "can_lay_mine", "can_cast_lockdown", "can_cast_nuke", "can_heal", "can_cast_restoration", "can_cast_flare",
        "can_cast_matrix", "can_cast_emp", "can_cast_irradiate", "can_cast_yamato", "can_lift", "can_land_noncc", "can_land_cc", "can_rally",
        "addon_capable_cc", "addon_capable_factory", "addon_capable_starport", "addon_capable_scifac", "can_cancel_construction",
        "can_cancel_train", "can_cancel_research", "can_cancel_upgrade", "can_cancel_addon", "attackable_enemy", "any_unit", "own_unit",
        "target_resource", "repairable", "lockdownable", "healable", "restorable", "flarable", "irradiatable", "matrixable",
        "yamato_target", "loadable_transport", "can_right_click_unit", "loaded_unit", "can_stop", "can_unload_pos")
LOCS = ("any", "walkable", "buildable_4x3", "buildable_3x2", "buildable_2x2", "cc_slot", "refinery_slot", "landable_4x3")
CH_START, CH_VISIBLE, CH_LAST_SEEN, CH_ENEMY_GROUND, CH_STORM, CH_SWARM, CH_WEB = 5, 10, 12, 18, 20, 21, 22
CROSS = feat.cpp.ROOT / "tests" / "fixtures" / "feat_cross_062_ac2.json"


@pytest.fixture
def fx():
    with feat.Features() as f:
        yield f


def observe(f: feat.Features, techs: bool, units=None, **kw) -> feat.Obs:
    f.begin(kit.game_info())
    return f.step(kit.frame(100, units if units is not None else kit.rich_units(), techs, **kw))


def cap(o: feat.Obs, i: int, name: str) -> bool:
    return bool(o.unit_cap[i, CAPS.index(name)])


def cap_rows(o: feat.Obs, name: str) -> list[int]:
    return [i for i in range(o.n) if cap(o, i, name)]


def index_of(o: feat.Obs, uid: int) -> int:
    hits = [i for i in range(o.n) if int(o.entity_id[i]) == uid]
    assert hits, f"entity {uid} missing"
    return hits[0]


def valid_args(o: feat.Obs, a: dict) -> dict | None:
    if not o.type_mask[a["id"]]:
        return None
    sel = []
    if a["uses_select"]:
        own = [i for i in cap_rows(o, a["select_cap"]) if o.entity_cat[i, 1] == 0]
        if not own:
            return None
        sel = [own[0]]
    tu, tl = -1, -1
    if a["target"] == "unit":
        rows = [i for i in cap_rows(o, a["target_cap"]) if i not in sel]
        if not rows:
            return None
        tu = rows[0]
    if a["target"] == "loc":
        tiles = np.flatnonzero(o.loc_class_mask[LOCS.index(a["loc_class"])].reshape(-1))
        if tiles.size == 0:
            return None
        tl = int(tiles[0])
    return {"selected": sel, "target_unit": tu, "target_loc": tl}


def digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def obs_digest(o: feat.Obs) -> str:
    return digest(*(getattr(o, k) for k in feat.OBS_ARRAYS), np.array([o.n, o.frame, *o.map_size, int(o.last_action_unknown)], np.int64))


def test_feat_layout_matches_dtypes_062_ac1():
    assert feat.layout_mismatches() == []


def test_dims_schema_8_030_r5(fx):
    d = fx.dims
    assert (d["schema_version"], d["action_schema_version"], d["n_max"]) == (8, 2, 512)
    assert (d["entity_cat"], d["entity_cont"], d["spatial"], d["caps"], d["loc_classes"]) == (4, 76, 26, 50, 8)
    assert d["actions"] == len(kit.actions()) == 101
    terran, observed = d["terran_types"], d["observed_types"]
    assert observed == len(tables.observed())
    assert d["scalar"] == 2 + 5 + 63 + 47 + 47 + 63 + 2 * terran + observed + 101
    assert d["privileged"] == 5 + 63 + 47 + 2 * observed
    assert d["map_precompute_version"] == feat.PRECOMPUTE_VERSION


def test_tables_load_and_reject_broken_034_ac1(tmp_path):
    with feat.Features() as f:
        assert f.dims["actions"] == 101
    text = (feat.TABLES_DIR / "actions.toml").read_text(encoding="utf-8")
    broken = {
        "gap": text.replace("id = 100\n", "id = 102\n", 1),
        "cap": text.replace('select_cap = "can_move"', 'select_cap = "can_fly"', 1),
        "loc": text.replace('loc_class = "walkable"', 'loc_class = "swimmable"', 1),
        "command": text.replace('command = "UnitMove"', 'command = "UnitTeleport"', 1),
    }
    for name, t in broken.items():
        assert t != text, name
        d = tmp_path / name
        shutil.copytree(feat.TABLES_DIR, d)
        (d / "actions.toml").write_text(t, encoding="utf-8")
        with pytest.raises(feat.FeatError):
            feat.Features(d)


def test_every_action_has_arguments_when_allowed_034_ac2(fx):
    covered = set()
    for techs in (True, False):
        o = observe(fx, techs)
        for a in kit.actions():
            if not o.type_mask[a["id"]]:
                continue
            covered.add(a["name"])
            if a["uses_select"]:
                assert any(o.entity_cat[i, 1] == 0 for i in cap_rows(o, a["select_cap"])), a["name"]
            if a["target"] == "unit":
                assert cap_rows(o, a["target_cap"]), a["name"]
            if a["target"] == "loc":
                assert o.loc_class_mask[LOCS.index(a["loc_class"])].any(), a["name"]
    assert covered == {a["name"] for a in kit.actions()}


def test_allowed_actions_execute_to_one_command_031_r3(fx):
    kinds = {"Build": 1, "BuildAddon": 2, "Train": 3, "Research": 5, "Upgrade": 6, "Cancel": 7, "SetRally": 8}
    for techs in (True, False):
        o = observe(fx, techs)
        for a in kit.actions():
            args = valid_args(o, a)
            if args is None:
                continue
            r, cmd = fx.execute(a["id"], **args)
            assert r == "ok", (a["name"], r)
            if a["id"] == 0:
                assert cmd is None
                continue
            assert cmd["kind"] == kinds.get(a["command"], 0), a["name"]
            assert 1 <= len(cmd["units"]) <= a["max_select"] or a["executor"] != "none"


def test_hidden_enemies_do_not_leak_030_ac2(fx):
    fx.begin(kit.game_info())
    b = Builder()
    b.add(SELF, "Terran_SCV", (10, 10))
    ling = b.add(ENEMY, "Zerg_Zergling", (40, 40))
    hatch = b.add(ENEMY, "Zerg_Hatchery", (60, 60))
    fx.step(kit.frame(10, b))
    own = [u for u in b.units if u["owner"] == SELF]
    hidden = lambda x, y: ~((x >= 30) & (x < 90) & (y >= 30) & (y < 90))
    o = fx.step(kit.frame(20, own, visible=hidden))
    ids = [int(i) for i in o.entity_id[:o.n]]
    assert ling not in ids
    i = index_of(o, hatch)
    assert o.entity_cont[i, 72] == 1.0
    assert abs(o.entity_cont[i, 73] - 10.0 / 2048.0) < 1e-7
    assert not o.spatial[CH_ENEMY_GROUND].any()
    assert o.spatial[CH_VISIBLE, 40, 40] == 0.0
    assert cap(o, i, "attackable_enemy") and cap(o, i, "any_unit")
    seen = o.scalar[227 + 2 * fx.dims["terran_types"]:][:fx.dims["observed_types"]]
    observed = tables.observed()
    assert seen[observed.index(kit.ty("Zerg_Zergling"))] == np.float32(np.log1p(1.0) / 4)
    assert seen[observed.index(kit.ty("Zerg_Hatchery"))] == np.float32(np.log1p(1.0) / 4)
    assert np.count_nonzero(seen) == 2
    b2 = Builder()
    b2.add(SELF, "Terran_SCV", (10, 10))
    o = fx.step(kit.frame(30, b2))
    assert hatch not in [int(i) for i in o.entity_id[:o.n]]


def test_effects_outside_vision_do_not_leak_030_ac2(fx):
    fx.begin(kit.game_info())
    b = Builder()
    b.add(SELF, "Terran_SCV", (10, 10))
    b.add(NEUTRAL, "Spell_Dark_Swarm", (50, 50))
    b.add(NEUTRAL, "Spell_Disruption_Web", (52, 20))
    storm = np.zeros(2, proto.EFFECT)
    storm[0] = (157, 60 * 32 + 16, 60 * 32 + 16, 0, 10, 1, -1, -1, 0, 0, 0, 0, 0, (0, 0, 0))
    storm[1] = (157, 10 * 32 + 16, 30 * 32 + 16, 0, 10, 1, -1, -1, 0, 0, 0, 0, 0, (0, 0, 0))
    vis = lambda x, y: x < 40
    o = fx.step(kit.frame(10, b, visible=vis, effects=storm))
    assert not o.spatial[CH_SWARM].any() and not o.spatial[CH_WEB].any()
    assert o.spatial[CH_STORM, 30, 10] == 1.0 and o.spatial[CH_STORM, 60, 60] == 0.0
    assert o.spatial[CH_STORM, :, 40:].sum() == 0
    o = fx.step(kit.frame(16, b, effects=storm))
    assert o.spatial[CH_SWARM, 50, 50] == 1.0 and o.spatial[CH_WEB, 20, 52] == 1.0
    assert o.spatial[CH_STORM, 60, 60] == 1.0
    spell_ids = [u["id"] for u in b.units if u["owner"] == NEUTRAL]
    assert not set(spell_ids) & {int(i) for i in o.entity_id[:o.n]}


def test_hazard_radii_030_e1(fx):
    fx.begin(kit.game_info())
    b = Builder()
    b.add(NEUTRAL, "Spell_Dark_Swarm", (50, 50))
    b.add(NEUTRAL, "Spell_Disruption_Web", (20, 70))
    o = fx.step(kit.frame(10, b))
    for c, (cx, cy), r in ((CH_SWARM, (50 * 32 + 16, 50 * 32 + 16), 80), (CH_WEB, (20 * 32 + 16, 70 * 32 + 16), 60)):
        want = np.zeros((128, 128), np.float32)
        for ty in range(H):
            for tx in range(W):
                dx = min(max(cx, tx * 32), tx * 32 + 31) - cx
                dy = min(max(cy, ty * 32), ty * 32 + 31) - cy
                want[ty, tx] = dx * dx + dy * dy <= r * r
        assert np.array_equal(o.spatial[c], want), c


def test_last_seen_age_is_a_scouting_record_030(fx):
    fx.begin(kit.game_info())
    fx.step(kit.frame(100, [], visible=lambda x, y: x < 40))
    o = fx.step(kit.frame(2500, [], visible=lambda x, y: x < 10))
    age = o.spatial[CH_LAST_SEEN]
    assert age[5, 5] == 0.0
    assert abs(age[5, 20] - np.log1p(2400.0) / np.log1p(86400.0)) < 1e-6
    assert age[5, 60] == 1.0 and age[120, 120] == 0.0


CORNERS = ((10, 10), (W - 14, 10), (10, H - 13), (W - 14, H - 13))


def test_symmetry_round_trip_030_ac4(fx):
    fx.begin(kit.game_info(starts=CORNERS))
    o = fx.step(kit.frame(100, kit.rich_units(), True))
    for sym in feat.TRAINING_SYMMETRIES:
        t = fx.augment(o, sym)
        if sym:
            assert not np.array_equal(t.spatial, o.spatial)
            assert not np.array_equal(t.entity_pos[:o.n], o.entity_pos[:o.n])
        back = fx.augment(t, sym)
        assert obs_digest(back) == obs_digest(o), sym
        for a in kit.actions():
            if a["target"] != "loc":
                continue
            for tile in (0, 5 * 128 + 7, 40 * 128 + 33, 90 * 128 + 3):
                fwd = fx.augment_loc(a["id"], tile, (W, H), sym)
                assert fx.augment_loc(a["id"], fwd, (W, H), sym) == tile
        for x, y, fw, fh in ((0, 0, 4, 3), (10, 20, 2, 2), (W - 4, H - 3, 4, 3)):
            nx, ny = feat.augment_rect((W, H), sym, x, y, fw, fh)
            assert feat.augment_rect((W, H), sym, nx, ny, fw, fh) == (x, y)
        build = next(a["id"] for a in kit.actions() if a["loc_class"] == "buildable_4x3")
        with pytest.raises(feat.FeatError, match="bad map"):
            fx.augment_loc(build, 90 * 128 + W - 2, (W, H), sym)
        px, py = feat.augment_pixel((W, H), sym, 100.0, 3000.0)
        assert feat.augment_pixel((W, H), sym, px, py) == (100.0, 3000.0)
        g = np.random.default_rng(sym).random((3, 128, 128), dtype=np.float32)
        g[:, H:, :] = 0
        g[:, :, W:] = 0
        assert np.array_equal(feat.augment_grid((W, H), sym, feat.augment_grid((W, H), sym, g)), g)


def test_augment_needs_the_same_game_030_r4(fx):
    o = observe(fx, True)
    with feat.Features() as g:
        with pytest.raises(feat.FeatError, match="bad state"):
            g.augment(o, feat.FLIP_X)
        g.begin(kit.game_info(size=(64, 64)))
        with pytest.raises(feat.FeatError, match="bad map"):
            g.augment(o, feat.FLIP_X)


def test_in_place_augment_matches_copy_030_r4(fx):
    o = observe(fx, True)
    want = fx.augment(o, feat.FLIP_X | feat.FLIP_Y)
    fx.augment(o, feat.FLIP_X | feat.FLIP_Y, out=o)
    assert obs_digest(o) == obs_digest(want)


def test_training_flips_keep_footprints_and_start_loc_030_ac6(fx):
    corners = ((4, 4), (W - 8, 4), (4, H - 7), (W - 8, H - 7))
    fx.begin(kit.game_info(starts=corners))
    fx.step(kit.frame(100, kit.rich_units(), True))
    o = fx.step(kit.frame(106, kit.rich_units(), True))
    assert o.scalar_cat[2] == 0
    l43 = LOCS.index("buildable_4x3")
    for k, sym in enumerate(feat.TRAINING_SYMMETRIES):
        t = fx.augment(o, sym)
        assert t.map_size == (W, H)
        assert t.scalar_cat[2] == k
        assert obs_digest(t) == obs_digest(fx.augment(o, sym))
        nx, ny = feat.augment_rect((W, H), sym, corners[0][0], corners[0][1], 4, 3)
        assert (nx, ny) == corners[k]
        assert t.spatial[CH_START, ny:ny + 3, nx:nx + 4].all()
        for y, x in zip(*np.nonzero(o.loc_class_mask[l43])):
            mx, my = feat.augment_rect((W, H), sym, int(x), int(y), 4, 3)
            assert t.loc_class_mask[l43, my, mx]
        assert t.loc_class_mask[l43].sum() == o.loc_class_mask[l43].sum()


def privileged_msg() -> bytes:
    body = np.zeros(1, proto.PRIVILEGED)
    body[0]["frame"] = 4321
    e = body[0]["enemy"]
    e["minerals"], e["gas"], e["supply_used"], e["supply_total"] = 1234, 567, 77, 134
    e["upgrades"][:5] = (1, 2, 3, 0, 1)
    e["tech"] = 0x5A5A5
    obs = tables.observed()
    completed = np.array([(t, (k * 7) % 40 + 1) for k, t in enumerate(obs[::3])], proto.TYPE_COUNT)
    in_production = np.array([(t, k % 5 + 1) for k, t in enumerate(obs[1::4])], proto.TYPE_COUNT)
    return proto.encode(proto.MSG_PRIVILEGED, body, {"completed": completed, "in_production": in_production})


def chk_sample() -> bytes:
    mineral, geyser, marine = kit.ty("Resource_Mineral_Field"), kit.ty("Resource_Vespene_Geyser"), kit.ty("Terran_Marine")
    recs = b""
    for k in range(9):
        r = bytearray(36)
        t = (mineral, geyser, marine)[k % 3]
        r[4:6], r[6:8], r[8:10] = (100 + 37 * k).to_bytes(2, "little"), (900 - 41 * k).to_bytes(2, "little"), t.to_bytes(2, "little")
        r[14:16], r[20:24] = (0x10 if k % 2 else 0x2).to_bytes(2, "little"), (1500 + k).to_bytes(4, "little")
        recs += bytes(r)
    return b"VER \x02\x00\x00\x00\xcd\x00UNIT" + len(recs).to_bytes(4, "little") + recs


def test_obs_and_privileged_are_separate_types_030_ac5(fx):
    assert not {"privileged", "summary", "enemy"} & set(feat.OBS.names)
    fx.begin(kit.game_info())
    body = np.zeros(1, proto.PRIVILEGED)
    body[0]["frame"] = 7
    body[0]["enemy"]["minerals"], body[0]["enemy"]["supply_used"] = 400, 20
    ling = kit.ty("Zerg_Zergling")
    counts = np.array([(ling, 6)], proto.TYPE_COUNT)
    p = fx.privileged(proto.encode(proto.MSG_PRIVILEGED, body, {"completed": counts, "in_production": counts[:0]}))
    assert p.shape == (fx.dims["privileged"],)
    assert abs(p[0] - np.log1p(400) / 10) < 1e-6 and abs(p[2] - 20 / 400) < 1e-7
    j = tables.observed().index(ling)
    assert abs(p[115 + 2 * j] - np.log1p(6) / 4) < 1e-6 and p[116 + 2 * j] == 0
    with pytest.raises(feat.FeatError):
        fx.privileged(kit.frame(1, []))


def test_extraction_is_deterministic_030_r1():
    with feat.Features() as a, feat.Features() as b:
        assert obs_digest(observe(a, True)) == obs_digest(observe(b, True))


def test_small_entity_buffer_rejected_030_r7(fx):
    fx.begin(kit.game_info())
    with pytest.raises(feat.FeatError, match="buffer too small"):
        fx.step(kit.frame(1, []), out=fx.obs(511))


def big_units() -> Builder:
    b = kit.rich_units()
    i = 0
    while len(b.units) < 560:
        owner = SELF if i % 2 == 0 else ENEMY
        b.add(owner, "Terran_Marine" if owner == SELF else "Zerg_Zergling", (5 + i % 80, 60 + i // 80))
        i += 1
    return b


def test_extraction_512_entities_under_1ms_030_ac3(fx):
    fx.begin(kit.game_info())
    msg = kit.frame(1000, big_units(), True)
    o = fx.obs()
    fx.step(msg, o)
    assert o.n == 512
    for _ in range(10):
        fx.step(msg, o)
    best = float("inf")
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(50):
            fx.step(msg, o)
        best = min(best, (time.perf_counter() - t) * 1e3 / 50)
    assert best <= 1.0, f"{best:.3f} ms > 1 ms (030-AC3)"


def test_pick_building_shortest_queue_031_r1(fx):
    o = observe(fx, True)
    b = kit.rich_units()
    r, cmd = fx.execute(kit.action("Train_Marine"))
    assert r == "ok" and cmd["kind"] == 3
    assert b.get(cmd["unit"])["build_queue"][0] == kit.ty("None")
    r, cmd = fx.execute(kit.action("Train_SiegeTank"))
    assert r == "ok" and b.get(cmd["unit"])["has_addon"] == 1
    assert o.n > 0


def test_build_uses_nearest_free_scv_and_exact_tile_031_ac4(fx):
    o = observe(fx, True)
    tiles = np.flatnonzero(o.loc_class_mask[LOCS.index("buildable_3x2")].reshape(-1))
    tile = int(next(t for t in tiles if t % 128 > 60 and t // 128 > 20))
    r, cmd = fx.execute(kit.action("Build_SupplyDepot"), target_loc=tile)
    assert r == "ok" and cmd["kind"] == 1 and (cmd["x"], cmd["y"]) == (tile % 128, tile // 128)
    b = kit.rich_units()
    scvs = [u for u in b.units if u["type"] == kit.ty("Terran_SCV") and not u["flags"] & kit.CARRYING]
    d2 = lambda u: ((tile % 128) * 32 + 16 - int(u["x"])) ** 2 + ((tile // 128) * 32 + 16 - int(u["y"])) ** 2
    assert cmd["unit"] == min(scvs, key=lambda u: (d2(u), int(u["id"])))["id"]


def test_masked_actions_never_execute_031_ac2(fx):
    rng = np.random.default_rng(31)
    obs = {t: observe(fx, t) for t in (True, False)}
    acts = kit.actions()
    for case in range(400):
        techs = bool(case % 2)
        o = observe(fx, techs)
        a = acts[int(rng.integers(len(acts)))]
        sel = [int(x) for x in rng.integers(0, 80, int(rng.integers(0, 13)))]
        tu = int(rng.integers(0, 80)) if rng.random() < 0.8 else -1
        tl = int(rng.integers(0, feat.CELLS)) if rng.random() < 0.8 else -1
        r, cmd = fx.execute(a["id"], sel, tu, tl)
        if r != "ok":
            continue
        assert o.type_mask[a["id"]]
        if a["uses_select"]:
            assert 1 <= len(sel) <= a["max_select"]
            assert all(i < o.n and cap(o, i, a["select_cap"]) and o.entity_cat[i, 1] == 0 for i in sel)
            assert len(set(sel)) == len(sel)
        if a["target"] == "unit":
            assert cap(o, tu, a["target_cap"])
        if a["target"] == "loc":
            assert o.loc_class_mask[LOCS.index(a["loc_class"])].reshape(-1)[tl]
        assert obs_digest(o) == obs_digest(obs[techs])


def test_train_supply_short_queues_on_busy_producers_034_ac4(fx):
    marine = kit.ty("Terran_Marine")
    b = Builder()
    b.add(SELF, "Terran_Command_Center", (10, 10))
    b.add(SELF, "Terran_SCV", (16, 16))
    idle = b.add(SELF, "Terran_Barracks", (30, 10))
    two = b.add(SELF, "Terran_Barracks", (30, 20))
    one = b.add(SELF, "Terran_Barracks", (30, 30))
    full = b.add(SELF, "Terran_Barracks", (30, 40))
    b.get(two)["build_queue"][:2] = marine
    b.get(one)["build_queue"][0] = marine
    b.get(full)["build_queue"][:] = marine
    a = kit.action("Train_Marine")

    def run(units, used, total):
        fx.begin(kit.game_info())
        o = fx.step(kit.frame(10, units, supply=(used, total)))
        r, cmd = fx.execute(a)
        return bool(o.type_mask[a]), cmd["unit"] if r == "ok" else None

    assert run(b, 40, 200) == (True, idle)
    for used, total in ((200, 200), (199, 200), (400, 400), (399, 420)):
        assert run(b, used, total) == (True, one), (used, total)
    empty = [u.copy() for u in b.units if u["id"] != full]
    for u in empty:
        u["build_queue"][:] = kit.ty("None")
    assert run(empty, 200, 200) == (False, None)
    assert run(empty, 40, 200) == (True, idle)


def hide_east(x, y):
    return ~((x >= 50) & (y >= 50))


def test_remembered_enemy_building_is_attack_and_click_target_034_ac4(fx):
    fx.begin(kit.game_info())
    b = Builder()
    b.add(SELF, "Terran_Command_Center", (10, 10))
    b.add(SELF, "Terran_Marine", (16, 16))
    own = list(b.units)
    factory = b.add(ENEMY, "Terran_Factory", (60, 60))
    hatch = b.add(ENEMY, "Zerg_Hatchery", (70, 60))
    beacon = b.add(ENEMY, "Special_Zerg_Beacon", (60, 70))
    fx.step(kit.frame(10, b, True))
    o = fx.step(kit.frame(20, own, True, visible=hide_east))
    targets = CAPS[CAPS.index("attackable_enemy"):CAPS.index("can_right_click_unit")] + ("loaded_unit",)
    for uid in (factory, hatch):
        i = index_of(o, uid)
        assert o.entity_cont[i, 72] == 1.0
        for c in targets:
            assert cap(o, i, c) == (c in ("attackable_enemy", "any_unit")), (uid, c)
    i = index_of(o, beacon)
    assert not cap(o, i, "attackable_enemy") and cap(o, i, "any_unit")
    assert o.type_mask[kit.action("Attack_Unit")]


def test_remembered_enemy_building_takes_unit_commands_034_ac4(fx):
    for own_name, names in (("Terran_Marine", ("Attack_Unit", "Smart_Unit", "Move_Unit")), ("Terran_Barracks", ("SetRally_Unit",))):
        fx.begin(kit.game_info())
        b = Builder()
        me = b.add(SELF, own_name, (16, 16))
        own = list(b.units)
        factory = b.add(ENEMY, "Terran_Factory", (60, 60))
        lifted = b.add(ENEMY, "Terran_Barracks", (70, 70), flags=kit.COMPLETED | kit.LIFTED)
        fx.step(kit.frame(10, b, True))
        o = fx.step(kit.frame(20, own, True, visible=hide_east))
        fi, li, mi = index_of(o, factory), index_of(o, lifted), index_of(o, me)
        assert o.entity_cont[li, 72] == 1.0
        assert not cap(o, li, "attackable_enemy") and not cap(o, li, "any_unit")
        others = [int(o.entity_id[i]) for i in range(o.n) if cap(o, i, "any_unit") and int(o.entity_id[i]) != me]
        assert others == [factory]
        for name in names:
            assert o.type_mask[kit.action(name)], name
            r, cmd = fx.execute(kit.action(name), [mi], fi)
            assert r == "ok" and cmd["target_unit"] == factory, name
            assert fx.execute(kit.action(name), [mi], li)[0] == "bad_target", name


def test_unknown_previous_action_047_r19(fx):
    o = observe(fx, True)
    marine = index_of(o, next(u["id"] for u in kit.rich_units().units if u["type"] == kit.ty("Terran_Marine")))
    uid = int(o.entity_id[marine])
    fx.record(kit.action("Stop"), [uid])
    b = kit.rich_units()
    o = fx.step(kit.frame(106, b, True))
    tail = o.scalar[-fx.dims["actions"]:]
    assert tail[kit.action("Stop")] == 1.0 and tail.sum() == 1.0 and not o.last_action_unknown
    assert o.entity_cat[index_of(o, uid), 3] == kit.action("Stop")
    fx.record_unknown()
    o = fx.step(kit.frame(112, b, True))
    assert not o.scalar[-fx.dims["actions"]:].any() and o.last_action_unknown
    assert o.entity_cat[index_of(o, uid), 3] == kit.action("Stop")
    fx.record(0)
    o = fx.step(kit.frame(118, b, True))
    assert o.scalar[-fx.dims["actions"]] == 1.0 and not o.last_action_unknown


def two_rooms():
    w, h = 64, 32
    walk = np.zeros((h * 4, w * 4), np.uint8)
    build = np.zeros((h, w), np.uint8)
    for ty in range(h):
        for tx in range(w):
            if (2 <= ty < 30 and (2 <= tx < 28 or 36 <= tx < 62)) or (28 <= tx < 36 and 15 <= ty < 18):
                build[ty, tx] = 1
                walk[ty * 4:ty * 4 + 4, tx * 4:tx * 4 + 4] = 1
    players = np.zeros(2, proto.PLAYER)
    players[0] = (SELF, 1, 1, 0, 8, 14, b"a")
    players[1] = (ENEMY, 0, 0, 1, -1, -1, b"b")
    body = np.zeros(1, proto.GAME_INFO)
    body[0]["width_tiles"], body[0]["height_tiles"] = w, h
    msg = proto.encode(proto.MSG_GAME_INFO, body, {"players": players, "walkable": proto.pack_bits(walk.reshape(-1)),
                                                   "buildable": proto.pack_bits(build.reshape(-1)), "ground_height": np.zeros(w * h, np.uint8),
                                                   "start_locations": np.array([(8, 14)], proto.TILE)})
    mineral, geyser = kit.utype("Resource_Mineral_Field"), kit.utype("Resource_Vespene_Geyser")
    res = [(mineral["id"], 58 * 32 + mineral["dimensions"][0], (8 + k * 2) * 32 + mineral["dimensions"][1], 1500) for k in range(6)]
    res.append((geyser["id"], 50 * 32 + geyser["dimensions"][0], 4 * 32 + geyser["dimensions"][1], 5000))
    return msg, res


def test_map_precompute_finds_base_choke_wall_031(fx, tmp_path):
    msg, res = two_rooms()
    p = fx.map_precompute(msg, res)
    assert (8, 14) in p.base_locs
    base = next(b for b in p.base_locs if b != (8, 14))
    assert 44 <= base[0] < 58 and 4 <= base[1] < 26 and base[0] + 4 + 3 <= 58
    assert p.chokes and all(26 <= x < 38 and 14 <= y < 19 for x, y in p.chokes)
    assert p.wall_candidates
    assert fx.map_precompute(msg, res) == p
    assert p.resources == res and p.version == feat.PRECOMPUTE_VERSION
    path = tmp_path / "m.toml"
    feat.write_precompute(path, p)
    assert feat.read_precompute(path) == p
    feat.write_resources(tmp_path / "m.resources.toml", "x.scx", "ab" * 32, res)
    assert feat.read_resources(tmp_path / "m.resources.toml") == ("ab" * 32, res)
    fx.begin(kit.game_info(size=(64, 32), starts=((8, 14), (50, 14))), pre=p)
    dark = lambda x, y: np.zeros_like(x)
    o = fx.step(kit.frame(1, [], size=(64, 32), visible=dark, explored=dark))
    assert o.spatial[6, base[1], base[0]] == 1.0 and o.spatial[7, p.chokes[0][1], p.chokes[0][0]] == 1.0
    unseen = [i for i in range(o.n) if int(o.entity_id[i]) >= 0xFFFF0000]
    assert len(unseen) == len(res) and all(o.entity_cont[i, 72] == 1.0 for i in unseen)
    assert not any(cap(o, i, "any_unit") or cap(o, i, "target_resource") for i in unseen)


def test_chk_unit_section_resources_030_r2(fx):
    mineral, geyser, marine = kit.ty("Resource_Mineral_Field"), kit.ty("Resource_Vespene_Geyser"), kit.ty("Terran_Marine")

    def rec(t, x, y, props, amount):
        r = bytearray(36)
        r[4:6], r[6:8], r[8:10] = x.to_bytes(2, "little"), y.to_bytes(2, "little"), t.to_bytes(2, "little")
        r[14:16], r[20:24] = props.to_bytes(2, "little"), amount.to_bytes(4, "little")
        return bytes(r)

    body = rec(mineral, 100, 200, 0x12, 1500) + rec(marine, 5, 5, 0x10, 9) + rec(geyser, 300, 400, 0x2, 5000)
    chk = b"VER \x02\x00\x00\x00\xcd\x00" + b"UNIT" + len(body).to_bytes(4, "little") + body
    assert fx.chk_resources(chk) == [(mineral, 100, 200, 1500), (geyser, 300, 400, 0)]
    with pytest.raises(feat.FeatError):
        fx.chk_resources(b"UNIT" + (35).to_bytes(4, "little") + bytes(35))


def remembered_resources_run(f: feat.Features) -> list[feat.Obs]:
    mineral = kit.utype("Resource_Mineral_Field")
    tiles = ((20, 30), (40, 10), (30, 20), (10, 40))
    res = [(mineral["id"], x * 32 + mineral["tile_width"] * 16, y * 32 + mineral["tile_height"] * 16, 1500) for x, y in tiles]
    f.begin(kit.game_info(), pre=feat.Precompute(resources=res))
    b = Builder()
    b.add(SELF, "Terran_SCV", (80, 80))
    b.next = 900
    for k, (x, y) in enumerate(tiles[:2]):
        b.add(NEUTRAL, "Resource_Mineral_Field", (x, y))
        b.next -= 2 + k
    near = lambda x, y: (x >= 70) | (((x == 20) | (x == 21)) & (y == 30)) | (((x == 40) | (x == 41)) & (y == 10))
    first = f.step(kit.frame(1, b, visible=near))
    later = f.step(kit.frame(7, b.units[:1], visible=lambda x, y: x >= 70), out=f.obs())
    return [first, later]


def test_remembered_resources_in_unit_id_order_030_k390(fx):
    first, later = remembered_resources_run(fx)
    ids = [int(i) for i in later.entity_id[:later.n]]
    neutral = [i for i in range(later.n) if later.entity_cat[i, 1] == 2]
    assert all(later.entity_cont[i, 72] == 1.0 for i in neutral)
    nids = [ids[i] for i in neutral]
    assert nids == [899, 900, 0xFFFF0002, 0xFFFF0003]
    assert [int(first.entity_id[i]) for i in range(first.n) if first.entity_cat[i, 1] == 2] == [899, 900, 0xFFFF0002, 0xFFFF0003]


def cross_table() -> dict[str, str]:
    out = {}
    with feat.Features() as f:
        for techs in (True, False):
            o = observe(f, techs)
            out[f"obs/rich/{int(techs)}"] = obs_digest(o)
            for sym in feat.TRAINING_SYMMETRIES[1:]:
                out[f"augment/rich/{int(techs)}/{sym}"] = obs_digest(f.augment(o, sym))
            cmds = []
            for a in kit.actions():
                args = valid_args(o, a)
                if args is not None:
                    cmds.append([a["id"], *f.execute(a["id"], **args)])
            out[f"execute/rich/{int(techs)}"] = hashlib.sha256(json.dumps(cmds, sort_keys=True).encode()).hexdigest()[:16]
        f.begin(kit.game_info())
        b = big_units()
        for n in (1, 7, 13):
            out[f"obs/big/{n}"] = obs_digest(f.step(kit.frame(n, b, n > 5, visible=lambda x, y: (x + y + n) % 7 > 1)))
        msg, res = two_rooms()
        out["mapgen/two_rooms"] = hashlib.sha256(feat.precompute_text(f.map_precompute(msg, res)).encode()).hexdigest()[:16]
        out["privileged"] = digest(f.privileged(privileged_msg()))
        for k, o in enumerate(remembered_resources_run(f)):
            out[f"obs/remembered_resources/{k}"] = obs_digest(o)
        out["chk_resources"] = hashlib.sha256(json.dumps(f.chk_resources(chk_sample())).encode()).hexdigest()[:16]
    return out


def test_cross_compiler_feature_digests_062_ac2():
    want = json.loads(CROSS.read_text(encoding="utf-8"))
    assert want["regenerate"] == "python tests/python/test_feat.py --write"
    assert cross_table() == want["digests"]


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["--write"]:
        raise SystemExit("usage: test_feat.py --write")
    CROSS.write_text(json.dumps({"regenerate": "python tests/python/test_feat.py --write", "digests": cross_table()}, indent=1, sort_keys=True)
                     + "\n", encoding="utf-8", newline="\n")
