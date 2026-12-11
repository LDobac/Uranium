import numpy as np

PROTOCOL_VERSION = 6
MSG_MAGIC = 0x4D52555A
MSG_HELLO, MSG_GAME_INFO, MSG_PRIVILEGED, MSG_RAW_FRAME, MSG_ACT, MSG_GAME_END = 1, 2, 3, 4, 5, 6
ID_NONE = -1
(CMD_UNIT, CMD_BUILD, CMD_BUILD_ADDON, CMD_TRAIN, CMD_MORPH, CMD_RESEARCH, CMD_UPGRADE, CMD_CANCEL, CMD_SET_RALLY) = range(9)
(ORD_MOVE, ORD_ATTACK, ORD_PATROL, ORD_HOLD, ORD_STOP, ORD_RIGHT_CLICK, ORD_SIEGE, ORD_UNSIEGE, ORD_CLOAK, ORD_DECLOAK, ORD_BURROW,
 ORD_UNBURROW, ORD_LIFT, ORD_LAND, ORD_LOAD, ORD_UNLOAD_ALL, ORD_REPAIR, ORD_GATHER, ORD_RETURN_CARGO, ORD_USE_TECH, ORD_UNLOAD) = range(21)
(CANCEL_CONSTRUCTION, CANCEL_TRAIN, CANCEL_RESEARCH, CANCEL_UPGRADE, CANCEL_ADDON, CANCEL_MORPH) = range(6)
(EV_CREATE, EV_DESTROY, EV_MORPH, EV_DISCOVER, EV_EVADE, EV_NUKE, EV_CMD_FAILED, EV_UNIT_REJECTED) = range(8)


def _s(fields: list) -> np.dtype:
    return np.dtype(fields, align=True)


HEADER = _s([("magic", "<u4"), ("protocol_version", "<u4"), ("kind", "<u4"), ("size", "<u4")])
ARRAY = _s([("off", "<u4"), ("n", "<u4"), ("rec_size", "<u4"), ("reserved", "<u4")])
PLAYER_STATE = _s([("minerals", "<i4"), ("gas", "<i4"), ("supply_used", "<u2"), ("supply_total", "<u2"), ("upgrades", "u1", (63,)),
                   ("reserved", "u1", (5,)), ("tech", "<u8"), ("researching", "<u8"), ("upgrading", "<u8")])
UNIT = _s([("id", "<u4"), ("owner", "u1"), ("angle", "u1"), ("type", "<u2"), ("x", "<u2"), ("y", "<u2"), ("vx", "<i2"), ("vy", "<i2"),
           ("hp", "<u2"), ("shield", "<u2"), ("energy", "<u2"), ("order", "<u2"), ("order_target", "<i4"), ("order_x", "<i4"),
           ("order_y", "<i4"), ("ground_cd", "u1"), ("air_cd", "u1"), ("spell_cd", "u1"), ("spider_mines", "u1"), ("flags", "<u4"),
           ("build_queue", "<u2", (5,)), ("remaining_train", "<u2"), ("remaining_build", "<u2"), ("remaining_research", "<u2"),
           ("resources", "<u2"), ("reserved", "<u2"), ("loaded_in", "<i4"), ("timers", "<u2", (8,)), ("blind", "u1"),
           ("parasite", "u1"), ("nuke_armed", "u1"), ("has_addon", "u1"), ("kill_count", "<u2"), ("build_type", "<u2"),
           ("secondary_order", "u1"), ("order_timer", "u1"), ("acid_spores", "u1"), ("interceptors", "u1"), ("scarabs", "u1"),
           ("reserved2", "u1"), ("rally_x", "<u2"), ("rally_y", "<u2"), ("reserved3", "<u2"), ("target", "<i4"), ("build_unit", "<i4"),
           ("addon", "<i4"), ("nydus_exit", "<i4"), ("hatchery", "<i4"), ("power_up", "<i4")])
EVENT = _s([("kind", "u1"), ("command", "u1"), ("unit_type", "<u2"), ("unit", "<i4"), ("x", "<i4"), ("y", "<i4")])
EFFECT = _s([("bullet_type", "<u2"), ("x", "<u2"), ("y", "<u2"), ("reserved", "<u2"), ("remaining", "<i4"), ("owner", "<i4"),
             ("source", "<i4"), ("target", "<i4"), ("target_x", "<u2"), ("target_y", "<u2"), ("vx", "<i2"), ("vy", "<i2"), ("angle", "u1"),
             ("reserved2", "u1", (3,))])
PLAYER_SCORE = _s([(n, "<u4") for n in ("unit_score", "kill_score", "building_score", "razing_score", "gathered_minerals", "gathered_gas",
                                        "spent_minerals", "spent_gas", "repaired_minerals", "repaired_gas")])
TYPE_COUNT = _s([("type", "<u2"), ("count", "<u2")])
PLAYER = _s([("id", "u1"), ("race", "u1"), ("is_self", "u1"), ("is_enemy", "u1"), ("start_x", "<i4"), ("start_y", "<i4"), ("name", "S32")])
CMD = _s([("kind", "u1"), ("order", "u1"), ("queued", "u1"), ("cancel_kind", "u1"), ("unit", "<i4"), ("target_unit", "<i4"),
          ("x", "<i4"), ("y", "<i4"), ("type", "<u2"), ("n_units", "<u2"), ("units_offset", "<u4")])
BYTE = np.dtype("u1")
I32 = np.dtype("<i4")
U16 = np.dtype("<u2")
TILE = _s([("x", "<u2"), ("y", "<u2")])

HELLO = _s([("header", HEADER), ("game_id", "<u8"), ("backend", "u1"), ("mode", "u1"), ("slot", "u1"), ("reserved", "u1"),
            ("game_version", "S32")])
GAME_INFO = _s([("header", HEADER), ("map_hash", "u1", (32,)), ("map_name", "S64"), ("width_tiles", "<u2"), ("height_tiles", "<u2"),
                ("self_player", "u1"), ("reserved", "u1", (3,)), ("players", ARRAY), ("walkable", ARRAY), ("buildable", ARRAY),
                ("ground_height", ARRAY), ("start_locations", ARRAY)])
PRIVILEGED = _s([("header", HEADER), ("frame", "<u4"), ("reserved", "<u4"), ("enemy", PLAYER_STATE), ("completed", ARRAY),
                 ("in_production", ARRAY)])
RAW_FRAME = _s([("header", HEADER), ("frame", "<u4"), ("width_tiles", "<u2"), ("height_tiles", "<u2"), ("self_state", PLAYER_STATE),
                ("self_score", PLAYER_SCORE), ("units", ARRAY), ("events", ARRAY), ("effects", ARRAY), ("visibility", ARRAY),
                ("explored", ARRAY), ("creep", ARRAY), ("killed_counts", ARRAY), ("dead_counts", ARRAY)])
ACT = _s([("header", HEADER), ("advance_frames", "<u4"), ("valid_until_frame", "<u4"), ("surrender", "u1"), ("reserved", "u1", (7,)),
          ("cmds", ARRAY), ("unit_pool", ARRAY), ("surrender_chat", ARRAY)])
GAME_END = _s([("header", HEADER), ("winner", "<i4"), ("frame", "<u4"), ("reason", "u1"), ("has_stats", "u1"), ("reserved", "u1", (6,)),
               ("game_frames", "<u4"), ("observations", "<u4"), ("game_time_ms", "<f8"), ("agent_wait_ms", "<f8"),
               ("serialize_us_p99", "<f8"), ("final_frame", ARRAY)])

DTYPES = {
    "UrMsgHeader": HEADER, "UrArray": ARRAY, "UrHello": HELLO, "UrPlayerStateRec": PLAYER_STATE, "UrUnitRec": UNIT, "UrEventRec": EVENT,
    "UrEffectRec": EFFECT, "UrPlayerScoreRec": PLAYER_SCORE, "UrTypeCountRec": TYPE_COUNT, "UrPlayerRec": PLAYER, "UrCmdRec": CMD, "UrGameInfoMsg": GAME_INFO,
    "UrPrivilegedMsg": PRIVILEGED, "UrRawFrameMsg": RAW_FRAME, "UrActMsg": ACT, "UrGameEndMsg": GAME_END,
}

SCHEMA = {
    MSG_HELLO: (HELLO, []),
    MSG_GAME_INFO: (GAME_INFO, [("players", PLAYER), ("walkable", BYTE), ("buildable", BYTE), ("ground_height", BYTE),
                                ("start_locations", TILE)]),
    MSG_PRIVILEGED: (PRIVILEGED, [("completed", TYPE_COUNT), ("in_production", TYPE_COUNT)]),
    MSG_RAW_FRAME: (RAW_FRAME, [("units", UNIT), ("events", EVENT), ("effects", EFFECT), ("visibility", BYTE), ("explored", BYTE),
                                ("creep", BYTE), ("killed_counts", U16), ("dead_counts", U16)]),
    MSG_ACT: (ACT, [("cmds", CMD), ("unit_pool", I32), ("surrender_chat", BYTE)]),
    MSG_GAME_END: (GAME_END, [("final_frame", BYTE)]),
}


class MessageError(ValueError):
    pass


def _rec_view(dt: np.dtype, rec_size: int) -> np.dtype:
    if rec_size == dt.itemsize:
        return dt
    if dt.names is None:
        return np.dtype({"names": ["v"], "formats": [dt], "offsets": [0], "itemsize": rec_size})
    return np.dtype({"names": list(dt.names), "formats": [dt.fields[n][0] for n in dt.names],
                     "offsets": [dt.fields[n][1] for n in dt.names], "itemsize": rec_size})


def encode(kind: int, body: np.ndarray | None = None, arrays: dict | None = None) -> bytes:
    bdt, specs = SCHEMA[kind]
    b = np.zeros(1, bdt) if body is None else np.array(body, dtype=bdt).reshape(1).copy()
    arrays = arrays or {}
    out = bytearray(bdt.itemsize)
    for name, rdt in specs:
        a = arrays.get(name)
        a = np.zeros(0, rdt) if a is None else np.ascontiguousarray(a)
        off = (len(out) + 7) & ~7
        out += bytes(off - len(out))
        if a.dtype != rdt and not (a.dtype.names and a.dtype.itemsize > rdt.itemsize):
            a = a.astype(rdt)
        rec = a.dtype.itemsize
        out += a.tobytes()
        b[0][name] = (off, len(a), rec, 0)
    b[0]["header"] = (MSG_MAGIC, PROTOCOL_VERSION, kind, len(out))
    out[:bdt.itemsize] = b.tobytes()
    return bytes(out)


def decode(msg: bytes) -> tuple[int, np.void, dict]:
    if len(msg) < HEADER.itemsize:
        raise MessageError("short message")
    h = np.frombuffer(msg, HEADER, count=1)[0]
    if h["magic"] != MSG_MAGIC or h["protocol_version"] != PROTOCOL_VERSION or h["size"] != len(msg):
        raise MessageError("bad header")
    kind = int(h["kind"])
    if kind not in SCHEMA:
        raise MessageError(f"unknown kind {kind}")
    bdt, specs = SCHEMA[kind]
    if len(msg) < bdt.itemsize:
        raise MessageError("short body")
    body = np.frombuffer(msg, bdt, count=1)[0]
    arrays = {}
    for name, rdt in specs:
        off, n, rec = int(body[name]["off"]), int(body[name]["n"]), int(body[name]["rec_size"])
        if off % 8 or off < bdt.itemsize or rec < rdt.itemsize or off + n * rec > len(msg) or body[name]["reserved"] != 0:
            raise MessageError(f"bad array {name}")
        arrays[name] = np.frombuffer(msg, _rec_view(rdt, rec), count=n, offset=off)
    return kind, body, arrays


def unpack_bits(packed: np.ndarray, n: int) -> np.ndarray:
    return np.unpackbits(np.asarray(packed, np.uint8), bitorder="little")[:n]


def pack_bits(bits: np.ndarray) -> np.ndarray:
    return np.packbits(np.asarray(bits, np.uint8) != 0, bitorder="little")


UNIT_TYPE_NONE = 228
POS_NONE = 0xFFFF
FRAME_NONE = 0xFFFFFFFF
FLAG_BURROWED = 1 << 3
FLAG_CLOAKED = 1 << 4
FLAG_DETECTED = 1 << 5
FLAG_LOADED = 1 << 9
FLAG_HALLUCINATION = 1 << 18
UNIT_ID_FIELDS = ("order_target", "loaded_in", "target", "build_unit", "addon", "nydus_exit", "hatchery", "power_up")


def _tile_visible(vis: np.ndarray, w: int, h: int, px: np.ndarray, py: np.ndarray, reach: int) -> np.ndarray:
    tx, ty = px.astype(np.int64) // 32, py.astype(np.int64) // 32
    ok = np.zeros(len(tx), bool)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            x, y = tx + dx, ty + dy
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            idx = np.where(inside, y * w + x, 0)
            ok |= inside & (vis[idx] != 0)
    return ok


def view_violations(arrays: dict, self_player: int, width: int = 0, height: int = 0) -> list[str]:
    units, effects = arrays["units"], arrays["effects"]
    ids = units["id"].astype(np.int64)
    out = []
    for name in UNIT_ID_FIELDS:
        v = units[name].astype(np.int64)
        bad = (v != ID_NONE) & ~np.isin(v, ids)
        if bad.any():
            out.append(f"unit.{name}: {int(bad.sum())} ids not in the observation")
    for name in ("source", "target"):
        v = effects[name].astype(np.int64)
        bad = (v != ID_NONE) & ~np.isin(v, ids)
        if bad.any():
            out.append(f"effect.{name}: {int(bad.sum())} ids not in the observation")
    other = units[units["owner"] != self_player]
    flags = other["flags"]
    checks = {
        "build_type": other["build_type"] != UNIT_TYPE_NONE,
        "rally": (other["rally_x"] != POS_NONE) | (other["rally_y"] != POS_NONE),
        "hallucination": (flags & FLAG_HALLUCINATION) != 0,
        "loaded": (flags & FLAG_LOADED) != 0,
        "build_queue": (other["build_queue"] != UNIT_TYPE_NONE).any(axis=1),
        "remaining_train": other["remaining_train"] != 0,
        "remaining_build": other["remaining_build"] != 0,
        "remaining_research": other["remaining_research"] != 0,
        "nuke_armed": other["nuke_armed"] != 0,
        "loaded_in": other["loaded_in"] != ID_NONE,
        "undetected_hidden": ((flags & (FLAG_CLOAKED | FLAG_BURROWED)) != 0) & ((flags & FLAG_DETECTED) == 0),
    }
    if width and height and "visibility" in arrays:
        vis = unpack_bits(arrays["visibility"], width * height)
        checks["off_vision"] = ~_tile_visible(vis, width, height, other["x"], other["y"], 2)
        ev = effects[effects["bullet_type"] != 0xFFFF]
        bad_fx = ~_tile_visible(vis, width, height, ev["x"], ev["y"], 0)
        if bad_fx.any():
            out.append(f"effect off vision: {int(bad_fx.sum())}")
        if "creep" in arrays:
            creep = unpack_bits(arrays["creep"], width * height)
            bad_creep = (creep != 0) & (vis == 0)
            if bad_creep.any():
                out.append(f"creep off vision: {int(bad_creep.sum())} tiles")
    for name, bad in checks.items():
        if bad.any():
            out.append(f"other owner {name}: {int(bad.sum())} units")
    return out
