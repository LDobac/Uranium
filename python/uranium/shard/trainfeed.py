import ctypes
import hashlib
import tomllib
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

from uranium import cpp, feat, label, maps
from uranium.step import STEP_FRAMES

from . import CMD, EVENT, GRID, MID, RECORD, TEACHER, ShardError, needs_mid
from .feed import ENEMY, SELF, enemy_race_masked, game_info_msg
from .loader import ALIGN, Item, _Buffers, bc_cutoff_frame, bc_excluded, branch_first_step, lanes_of

STATE_VERSION = 2
END, WAIT = 1, 2
ENEMY_FLAG, PRIVILEGED_FLAG, PREPASS_FLAG, COMPACT_FLAG = 1, 2, 4, 8
ROW_VALID, ROW_START, ROW_TRAIN, ROW_BC_EXCLUDED, ROW_INVALID_RATIO, ROW_ACTION_UNKNOWN = 1, 2, 4, 8, 16, 32
INVALID_UNKNOWN, INVALID_NO, INVALID_YES = 0, 1, 2
NO_FILE = NO_STATIC = 0xFFFFFFFF
FIELDS = 36
F_HEAD, F_ROWS, F_LABEL, F_SELF, F_ENEMY, F_PRIVILEGED = 0, 1, 2, 3, 16, 29
F_MAP_BITS, F_MAP_COUNT, F_MAP_AGE, F_LOC_BITS, F_STATIC, F_BC_LABEL = 30, 31, 32, 33, 34, 35
STATIC_CHANNELS, BIT_CHANNELS, COUNT_CHANNELS, COUNT_MAX, PLANE_BYTES = 10, 11, 4, 255, 2048
COMPACT_DROPS = ("spatial", "loc_class_mask")
WAIT_MS = 5
READ_RETRIES, RETRY_MS = 8, 500
READ_TRIES = 1 + READ_RETRIES

LOSS_WORLD, LOSS_BC, LOSS_ACTION_EFFECT, LOSS_OUTCOME = 1, 2, 4, 8
LOSS_RESULT = LOSS_CRITIC = LOSS_OUTCOME
OUTCOME_END_REASONS = ("natural", "surrender")
NO_ACTION_EFFECT_SOURCES = ("iron",)
SOURCES_FILE = cpp.ROOT / "config" / "sources.toml"


def load_sources(path: Path = SOURCES_FILE) -> tuple[str, ...]:
    with open(path, "rb") as f:
        codes = tomllib.load(f)["sources"]
    by = sorted((int(c), str(n)) for n, c in codes.items())
    if [c for c, _ in by] != list(range(len(by))):
        raise ValueError(f"{path}: source codes must be 0, 1, 2, ... without gaps or repeats")
    return tuple(n for _, n in by)


SOURCE_TABLE = load_sources()
UNKNOWN_SOURCES = ("iron",)
UNKNOWN_RATIO = 0.10
MEASURE_UNKNOWN_RATIO = 0.0
UNKNOWN_UNITS = ("step",)

HEAD = np.dtype([("chunk", "<u8"), ("lanes", "<u4"), ("steps", "<u4"), ("valid_rows", "<u4"), ("n_static", "<u4")], align=True)
ROW = np.dtype([("item", "<u8"), ("step", "<u4"), ("frame", "<u4"), ("obs_step", "<u4"), ("flags", "<u4"), ("loss_mask", "<u4"),
                ("n_self", "<u4"), ("n_enemy", "<u4"), ("source", "<u4"), ("map_w", "<u2"), ("map_h", "<u2"), ("bc_weight", "u1"),
                ("last_action_unknown", "u1"), ("enemy_last_action_unknown", "u1"), ("sym", "u1"), ("static_slot", "<u4"),
                ("bc_obs_step", "<u4")], align=True)
CONFIG = np.dtype([(n, "<u4") for n in ("lanes", "steps", "step_frames", "n_buffers", "prepass_threads", "ahead", "flags", "n_cap", "read_tries",
                                        "retry_ms")] +
                  [("buffer_bytes", "<u8"), ("offset", "<u8", (FIELDS,)), ("row_bytes", "<u8", (FIELDS,))], align=True)
ITEM = np.dtype([(n, "<u8") for n in ("id", "cmd_off", "cmd_len", "event_off", "event_len", "bundle_at", "teacher_off", "teacher_len", "record_off", "record_len")] +
                [(n, "<u4") for n in ("lane", "grid_file", "mid_file", "cmd_file", "event_file", "teacher_file", "record_file", "n_grid", "n_steps", "n_bundles")],
                align=True)
GAME = np.dtype([("game_info", "<u8"), ("game_info_len", "<u8"), ("enemy_game_info", "<u8"), ("enemy_game_info_len", "<u8"), ("pre", "<u8"),
                 ("map_family", "<i4"), ("cutoff_frame", "<u4"), ("first_step", "<u4"),
                 ("loss_mask", "<u4"), ("source", "<u4"), ("race_masked", "u1"), ("bc_excluded", "u1"), ("invalid", "u1"), ("unknown_all", "u1"),
                 ("sym", "u1"), ("reserved", "u1", (3,)),
                 ("unknown_threshold", "<u4"), ("unknown_key", "<u8")],
                align=True)
STATS = np.dtype([(n, "<u8") for n in ("chunks", "rows", "items", "prepass_items", "prepass_steps", "catch_up_steps", "lane_game_wait_ns",
                                       "lane_buffer_wait_ns", "consumer_wait_ns", "read_retries")], align=True)
MAP_SPEC = np.dtype([("static_channels", "u1", (STATIC_CHANNELS,)), ("bit_channels", "u1", (BIT_CHANNELS,)), ("count_channels", "u1", (COUNT_CHANNELS,)),
                     ("age_channel", "u1"), ("reserved", "u1", (6,)), ("count_table", "<f4", (COUNT_MAX + 1,))], align=True)
DTYPES = {"UrFeedHead": HEAD, "UrFeedRow": ROW, "UrFeedConfig": CONFIG, "UrFeedItem": ITEM, "UrFeedGame": GAME, "UrFeedStats": STATS,
          "UrFeedMapSpec": MAP_SPEC}

OBS_FIELDS = feat.OBS_ARRAYS


def obs_fields(dims: dict, n_cap: int) -> list[tuple[str, np.dtype, tuple]]:
    M, f32, i32, u8, u32 = feat.MAP, np.dtype("<f4"), np.dtype("<i4"), np.dtype("u1"), np.dtype("<u4")
    return [("entity_cat", i32, (n_cap, feat.ENTITY_CAT)), ("entity_cont", f32, (n_cap, feat.ENTITY_CONT)), ("entity_mask", u8, (n_cap,)),
            ("entity_cell", i32, (n_cap,)), ("entity_pos", f32, (n_cap, 2)), ("spatial", f32, (feat.SPATIAL, M, M)),
            ("scalar", f32, (dims["scalar"],)), ("scalar_cat", i32, (feat.SCALAR_CAT,)), ("type_mask", u8, (dims["actions"],)),
            ("unit_cap", u8, (n_cap, feat.CAPS)), ("loc_class_mask", u8, (feat.LOC_CLASSES, M, M)), ("entity_id", u32, (n_cap,)),
            ("is_building", u8, (n_cap,))]


def _up(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


@dataclass(frozen=True)
class Field:
    name: str
    index: int
    dtype: np.dtype
    shape: tuple
    offset: int
    row_bytes: int


@dataclass(frozen=True)
class Layout:
    lanes: int
    steps: int
    fields: dict
    bytes: int

    def of(self, name: str) -> Field:
        return self.fields[name]


def layout(dims: dict, lanes: int, steps: int, n_cap: int = feat.N_MAX, enemy: bool = False, privileged: bool = False,
           compact: bool = False) -> Layout:
    if compact and enemy:
        raise ValueError("compact rows carry no enemy-view features (K455: targets read the enemy view from the shard)")
    rows = lanes * steps
    M, u8 = feat.MAP, np.dtype("u1")
    spec = [("head", F_HEAD, HEAD, (), 1), ("rows", F_ROWS, ROW, (), rows), ("label", F_LABEL, label.HOST, (), rows),
            ("bc_label", F_BC_LABEL, label.HOST, (), rows)]
    for i, (name, dt, shape) in enumerate(obs_fields(dims, n_cap)):
        if not (compact and name in COMPACT_DROPS):
            spec.append((f"self.{name}", F_SELF + i, dt, shape, rows))
    if enemy:
        for i, (name, dt, shape) in enumerate(obs_fields(dims, n_cap)):
            spec.append((f"enemy.{name}", F_ENEMY + i, dt, shape, rows))
    if privileged:
        spec.append(("privileged", F_PRIVILEGED, np.dtype("<f4"), (dims["privileged"],), rows))
    if compact:
        spec += [("self.map_bits", F_MAP_BITS, u8, (BIT_CHANNELS, PLANE_BYTES), rows), ("self.map_count", F_MAP_COUNT, u8, (COUNT_CHANNELS, M, M), rows),
                 ("self.map_age", F_MAP_AGE, np.dtype("<f4"), (M, M), rows), ("self.loc_bits", F_LOC_BITS, u8, (feat.LOC_CLASSES, PLANE_BYTES), rows),
                 ("static", F_STATIC, u8, (STATIC_CHANNELS, PLANE_BYTES), rows)]
    out, off = {}, 0
    for name, idx, dt, shape, n in spec:
        rb = dt.itemsize * int(np.prod(shape, dtype=np.int64))
        out[name] = Field(name, idx, dt, shape, off, rb)
        off = _up(off + rb * n)
    return Layout(lanes, steps, out, off)


def loss_mask(meta: dict) -> int:
    m = LOSS_WORLD
    if not bc_excluded(meta):
        m |= LOSS_BC
    if str(meta.get("src", "")) not in NO_ACTION_EFFECT_SOURCES:
        m |= LOSS_ACTION_EFFECT
    if meta.get("end_reason") in OUTCOME_END_REASONS:
        m |= LOSS_OUTCOME
    return m


def unknown_threshold(ratio: float) -> int:
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"unknown action ratio {ratio} outside [0, 1]")
    return min(int(round(ratio * (1 << 32))), (1 << 32) - 1)


def augment_sym(meta: dict, seed: int, epoch: int) -> int:
    d = hashlib.sha256(f"augment:{int(seed)}:{int(epoch)}:{meta['rep_sha256']}:{int(meta.get('perspective', 0))}".encode()).digest()
    return feat.TRAINING_SYMMETRIES[int.from_bytes(d[:8], "little") % len(feat.TRAINING_SYMMETRIES)]


def unknown_key(meta: dict, seed: int) -> int:
    d = hashlib.sha256(f"unknown:{int(seed)}:{meta['rep_sha256']}:{int(meta.get('perspective', 0))}".encode()).digest()
    return int.from_bytes(d[:8], "little")


def order(items: list[Item], seed: int, epoch: int) -> list[Item]:
    def k(it: Item):
        h, p = it.key
        return hashlib.sha256(f"{int(seed)}:{int(epoch)}:{h}:{p}".encode()).digest(), h, p

    return sorted(items, key=k)


BC_OBS_LEAD = label.MAX_DEFER


def bc_obs_cols(rows: np.ndarray, lead: int = 0) -> tuple[np.ndarray, np.ndarray]:
    lanes, n = rows.shape
    if not 0 <= lead <= n:
        raise ValueError(f"lead {lead} outside 0..{n} columns")
    t = np.broadcast_to(np.arange(n, dtype=np.int64), (lanes, n))
    back = rows["step"].astype(np.int64) - rows["bc_obs_step"].astype(np.int64)
    src = t - back
    valid = (rows["flags"] & ROW_VALID) != 0
    inside = valid & (back >= 0) & (src >= 0)
    col = np.where(inside, src, t)
    lane = np.arange(lanes)[:, None]
    hit = inside & valid[lane, col] & (rows["item"][lane, col] == rows["item"]) & (rows["step"][lane, col] == rows["bc_obs_step"])
    return np.where(hit, col, t)[:, lead:], hit[:, lead:]


def counts_dict(rec) -> dict:
    return {n: (rec[n].tolist() if np.ndim(rec[n]) else int(rec[n])) for n in label.COUNTS.names}


def label_tally() -> dict:
    return {"games": 0, "record": {}, "teacher": {}, "rows": 0, "bc_rows": 0, "bc_deferred": 0, "bc_obs_outside": 0, "bc_reason": {}}


def add_counts(acc: dict, c: dict) -> None:
    for k, v in c.items():
        if isinstance(v, list):
            cur = acc.setdefault(k, [0] * len(v))
            acc[k] = [a + b for a, b in zip(cur, v)]
        else:
            acc[k] = acc.get(k, 0) + v


def tally_rows(by_source: dict, feed, rows: np.ndarray, bc_label: np.ndarray, sources: tuple) -> None:
    ok = (rows["flags"] & ROW_VALID) != 0
    if not ok.any():
        return
    src = rows["source"][ok]
    start = ((rows["flags"] & ROW_START) != 0)[ok]
    item = rows["item"][ok]
    reason = bc_label["reason"][ok]
    w = rows["bc_weight"][ok]
    deferred = (w > 0) & (rows["bc_obs_step"][ok] != rows["step"][ok])
    for s in np.unique(src):
        m = src == s
        t = by_source.setdefault(sources[int(s)], label_tally())
        t["rows"] += int(m.sum())
        t["bc_rows"] += int((w[m] > 0).sum())
        t["bc_deferred"] += int(deferred[m].sum())
        for r, n in zip(*np.unique(reason[m], return_counts=True)):
            name = label.REASONS[int(r)] if int(r) < len(label.REASONS) else str(int(r))
            t["bc_reason"][name] = t["bc_reason"].get(name, 0) + int(n)
        for i in item[m & start]:
            rec, tea = feed.counts(int(i))
            t["games"] += 1
            if rec is not None:
                add_counts(t["record"], rec)
            if tea is not None:
                add_counts(t["teacher"], tea)


def tally_obs_outside(by_source: dict, rows: np.ndarray, valid: np.ndarray, sources: tuple) -> None:
    _, hit = bc_obs_cols(rows, 0)
    m = valid & (rows["bc_weight"] > 0) & ~hit
    if not m.any():
        return
    for s, n in zip(*np.unique(rows["source"][m], return_counts=True)):
        t = by_source.setdefault(sources[int(s)], label_tally())
        t["bc_obs_outside"] = t.get("bc_obs_outside", 0) + int(n)


def tally_total(by_source: dict) -> dict:
    out = label_tally()
    for t in by_source.values():
        for k in ("games", "rows", "bc_rows", "bc_deferred", "bc_obs_outside"):
            out[k] += t.get(k, 0)
        add_counts(out["record"], t["record"])
        add_counts(out["teacher"], t["teacher"])
        add_counts(out["bc_reason"], t["bc_reason"])
    return out


def fingerprint(items: list[Item], step_frames: int) -> str:
    h = hashlib.sha256()
    for it in items:
        t = f":t{it.entry.teacher[1]}" if it.entry.teacher[1] else ""
        t += f":r{it.entry.record[1]}" if it.entry.record[1] else ""
        h.update(f"{it.key[0]}:{it.key[1]}:{it.entry.n_steps}:{it.steps(step_frames)}{t}\n".encode())
    return h.hexdigest()


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    if getattr(lib, "_feed_bound", False):
        return lib
    u32, i32, u64, vp = ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p
    sigs = {
        "ur_feed_last_error": (i32, [ctypes.c_char_p, u64]),
        "ur_feed_new": (vp, [ctypes.c_char_p, vp, vp, vp, u32]),
        "ur_feed_add_file": (i32, [vp, ctypes.c_char_p]),
        "ur_feed_add_items": (i32, [vp, vp, u64, vp, u64]),
        "ur_feed_seek": (i32, [vp, vp, u32]),
        "ur_feed_start": (i32, [vp]),
        "ur_feed_wanted": (i32, [vp, vp, u32]),
        "ur_feed_prepare": (i32, [vp, u64, vp]),
        "ur_feed_next": (i32, [vp, ctypes.POINTER(u32), u32]),
        "ur_feed_release": (i32, [vp, u32]),
        "ur_feed_position": (i32, [vp, vp, u32]),
        "ur_feed_validity": (i32, [vp, u64, vp]),
        "ur_feed_counts": (i32, [vp, u64, vp, vp]),
        "ur_feed_stats": (i32, [vp, vp]),
        "ur_feed_open_files": (i32, [vp, vp, vp]),
        "ur_feed_free": (None, [vp]),
        "ur_feed_map_spec": (i32, [vp]),
        "ur_feed_map_summary": (i32, [vp, vp, vp, vp, u32, vp, vp, u64, u32, u32, vp]),
        "ur_feed_layout_count": (u32, []),
        "ur_feed_layout_get": (i32, [u32, vp]),
    }
    for name, (res, args) in sigs.items():
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
    lib._feed_bound = True
    return lib


def _lib() -> ctypes.CDLL:
    return _bind(cpp.load())


def _p(a: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(a.ctypes.data)


def _check(r: int, what: str) -> int:
    if r < 0:
        b = ctypes.create_string_buffer(2048)
        _lib().ur_feed_last_error(b, len(b))
        raise cpp.NativeError(f"{what}: {b.value.decode(errors='replace')}")
    return r


def layout_mismatches() -> list[str]:
    lb = _lib()
    e = np.zeros(1, cpp.DTYPES["UrLayoutEntry"])
    bad, seen = [], {}
    for i in range(lb.ur_feed_layout_count()):
        _check(lb.ur_feed_layout_get(i, _p(e)), "ur_feed_layout_get")
        t, f = ctypes.string_at(int(e[0]["type_name"])).decode(), ctypes.string_at(int(e[0]["field_name"])).decode()
        dt = DTYPES.get(t)
        if dt is None:
            bad.append(f"{t}: no Python dtype")
            continue
        seen.setdefault(t, set()).add(f)
        if dt.itemsize != int(e[0]["type_size"]):
            bad.append(f"{t}: size C++ {int(e[0]['type_size'])} Python {dt.itemsize}")
        if f not in dt.fields:
            bad.append(f"{t}.{f}: missing in Python dtype")
            continue
        fdt, off = dt.fields[f][0], dt.fields[f][1]
        if off != int(e[0]["offset"]) or fdt.itemsize != int(e[0]["size"]):
            bad.append(f"{t}.{f}: C++ offset {int(e[0]['offset'])} size {int(e[0]['size'])}, Python offset {off} size {fdt.itemsize}")
    for t, dt in DTYPES.items():
        missing = set(dt.names) - seen.get(t, set())
        if missing:
            bad.append(f"{t}: fields missing in C++ table: {sorted(missing)}")
    return sorted(set(bad))


@dataclass
class Options:
    step_frames: int = STEP_FRAMES
    enemy: bool = False
    privileged: bool = False
    prepass: bool = True
    cutoff_of: object = bc_cutoff_frame
    race_mask: float = 0.0
    race_seed: int = 0
    n_cap: int = feat.N_MAX
    buffers: int = 3
    prepass_threads: int | None = None
    ahead: int = 2
    pinned: bool = False
    known_invalid: dict = field(default_factory=dict)
    validity_unchecked: bool = False
    sources: tuple = SOURCE_TABLE
    unknown_sources: tuple = UNKNOWN_SOURCES
    unknown_ratio: float | None = None
    unknown_unit: str = "step"
    unknown_seed: int = 0
    augment: bool = False
    augment_seed: int = 0
    compact: bool = True
    read_tries: int = READ_TRIES
    retry_ms: int = RETRY_MS


def _pre_rec(pre: feat.Precompute | None, keep: list) -> int:
    if pre is None:
        return 0
    b, c, w, r = feat._tiles(pre.base_locs), feat._tiles(pre.chokes), feat._tiles(pre.wall_candidates), feat._resources(pre.resources)
    rec = np.zeros(1, feat.MAP_PRE)
    for k, a in (("base_locs", b), ("chokes", c), ("wall_candidates", w), ("resources", r)):
        rec[0][k] = a.ctypes.data if a.size else 0
    rec[0]["n_base"], rec[0]["n_chokes"], rec[0]["n_walls"], rec[0]["n_resources"] = b.size, c.size, w.size, r.size
    keep += [b, c, w, r, rec]
    return rec.ctypes.data


class Chunk:
    def __init__(self, feed: "TrainFeed", index: int):
        self._feed = feed
        self.index = index
        self.buffer = feed._bufs.arrays[index]
        lay = feed.layout
        self.head = self._view("head", 1)[0]
        self.rows = self._view("rows").reshape(lay.lanes, lay.steps)
        self.label = self._view("label").reshape(lay.lanes, lay.steps)
        self.bc_label = self._view("bc_label").reshape(lay.lanes, lay.steps)
        self.self_obs = {n: self._view(f"self.{n}") for n in OBS_FIELDS if f"self.{n}" in lay.fields}
        self.enemy_obs = {n: self._view(f"enemy.{n}") for n in OBS_FIELDS} if feed.opt.enemy else None
        self.privileged = self._view("privileged") if feed.opt.privileged else None
        self.compact = {n: self._view(f"self.{n}") for n in ("map_bits", "map_count", "map_age", "loc_bits")} if feed.opt.compact else None
        self.static = self._view("static", int(self.head["n_static"])) if feed.opt.compact else None
        self._event = None
        self.released = False

    def map_summary(self, pick: np.ndarray, blocks: int, threads: int = 1) -> np.ndarray:
        at = np.flatnonzero(pick).astype("<u4")
        slot = np.ascontiguousarray(self.rows["static_slot"].reshape(-1)[at])
        out = np.zeros((at.size, feat.SPATIAL * blocks * blocks), np.float32)
        c = self.compact
        _check(self._feed._lib.ur_feed_map_summary(_p(c["map_bits"]), _p(c["map_count"]), _p(c["map_age"]), _p(self.static), int(self.head["n_static"]), _p(slot), _p(at),
                                                   at.size, blocks, threads, _p(out)), "feed map summary")
        return out

    def _view(self, name: str, n: int | None = None) -> np.ndarray:
        lay = self._feed.layout
        f = lay.of(name)
        n = lay.lanes * lay.steps if n is None else n
        a = self.buffer[f.offset:f.offset + f.row_bytes * n].view(f.dtype)
        return a.reshape((n,) + f.shape) if f.shape else a

    @property
    def chunk(self) -> int:
        return int(self.head["chunk"])

    @property
    def valid_rows(self) -> int:
        return int(self.head["valid_rows"])

    def item(self, lane: int, t: int) -> Item | None:
        r = self.rows[lane, t]
        return self._feed.items[int(r["item"])] if int(r["flags"]) & ROW_VALID else None

    def to(self, device, names: tuple[str, ...] | None = None, out=None) -> dict:
        import torch

        lay = self._feed.layout
        src = self._feed._bufs.tensors[self.index] if self._feed._bufs.tensors else torch.from_numpy(self.buffer)
        n = lay.lanes * lay.steps
        n_static = int(self.head["n_static"])
        extra = ("static_slot",) if self._feed.opt.compact else ()
        want = [f for name, f in lay.fields.items() if f.dtype.names is None and (names is None or name in names)]
        if names is not None and len(want) + sum(k in names for k in extra) != len(set(names)):
            raise KeyError(f"unknown or structured fields: {sorted(set(names) - {f.name for f in want} - set(extra))}")
        end = lay.of("static").offset + lay.of("static").row_bytes * n_static if self._feed.opt.compact else lay.bytes
        if out is not None:
            if names is not None or out.numel() < end or out.dtype != src.dtype:
                raise ValueError(f"out buffer: need {end} bytes for the whole chunk")
            whole = out[:end]
            whole.copy_(src[:end], non_blocking=True)
        else:
            whole = src[:end].to(device, non_blocking=True) if names is None else None
        out = {}
        for f in want:
            rows_n = n_static if f.name == "static" else n
            a, b = f.offset, f.offset + f.row_bytes * rows_n
            t = whole[a:b] if whole is not None else src[a:b].to(device, non_blocking=True)
            lead = (rows_n,) if f.name == "static" else (lay.lanes, lay.steps)
            out[f.name] = t.view(_torch_dtype(f.dtype)).view(lead + f.shape)
        if extra and (names is None or "static_slot" in names):
            slot = torch.from_numpy(self.rows["static_slot"].astype(np.int64))
            out["static_slot"] = slot.to(device, non_blocking=True)
        if any(t.device.type == "cuda" for t in out.values()):
            self._event = torch.cuda.Event()
            self._event.record()
        return out

    def release(self) -> None:
        if self.released:
            return
        if self._event is not None:
            self._event.synchronize()
        _check(self._feed._lib.ur_feed_release(self._feed._h, self.index), "feed release")
        self.released = True


def _torch_dtype(dt: np.dtype):
    import torch

    return {np.dtype("<f4"): torch.float32, np.dtype("<i4"): torch.int32, np.dtype("u1"): torch.uint8, np.dtype("<u4"): torch.uint32}[np.dtype(dt)]


class TrainFeed:
    def __init__(self, items: list[Item], lanes: int, steps: int, *, seed: int, epoch: int = 0, shuffled: bool = True, pos: list[int] | None = None,
                 pre_of=None, opt: Options | None = None):
        self._h = None
        self._lib = _lib()
        self.opt = opt or Options()
        self.items = items
        self.seed, self.epoch, self.shuffled = int(seed), int(epoch), bool(shuffled)
        self.lanes, self.steps = int(lanes), int(steps)
        self.step_frames = int(self.opt.step_frames)
        self.pre_of = pre_of
        self.sources = tuple(self.opt.sources)
        self._source = {s: i for i, s in enumerate(self.sources)}
        self.unknown_ratio = float(self.opt.unknown_ratio if self.opt.unknown_ratio is not None else
                                   UNKNOWN_RATIO if self.shuffled else MEASURE_UNKNOWN_RATIO)
        self._unknown = unknown_threshold(self.unknown_ratio)
        if self.opt.unknown_unit not in UNKNOWN_UNITS:
            raise ValueError(f"unknown action unit {self.opt.unknown_unit!r}: only {UNKNOWN_UNITS}")
        missing = sorted({str(it.meta.get("src", "")) for it in items} - set(self.sources))
        if missing:
            raise ShardError(f"sources {missing} not in the source table (add them to Options.sources)")
        if not self.opt.prepass and not self.opt.validity_unchecked:
            unchecked = [it.key for it in items if not bc_excluded(it.meta) and it.key not in self.opt.known_invalid]
            if unchecked:
                raise ShardError(f"prepass off but {len(unchecked)} games have no known validity (first {unchecked[0]}): rows would differ (040-R30)")
        with feat.Features() as fe:
            self.dims = dict(fe.dims)
        self.layout = layout(self.dims, self.lanes, self.steps, self.opt.n_cap, self.opt.enemy, self.opt.privileged, self.opt.compact)
        nb = int(self.opt.buffers)
        self._bufs = _Buffers(nb, self.layout.bytes, self.opt.pinned)
        cfg = np.zeros(1, CONFIG)
        threads = self.opt.prepass_threads if self.opt.prepass_threads is not None else self.lanes
        flags = (ENEMY_FLAG if self.opt.enemy else 0) | (PRIVILEGED_FLAG if self.opt.privileged else 0) | (PREPASS_FLAG if self.opt.prepass else 0)
        flags |= COMPACT_FLAG if self.opt.compact else 0
        c = cfg[0]
        c["lanes"], c["steps"], c["step_frames"], c["n_buffers"] = self.lanes, self.steps, self.step_frames, nb
        c["read_tries"], c["retry_ms"] = max(1, int(self.opt.read_tries)), max(0, int(self.opt.retry_ms))
        c["prepass_threads"], c["ahead"], c["flags"], c["n_cap"], c["buffer_bytes"] = threads, self.opt.ahead, flags, self.opt.n_cap, self.layout.bytes
        for f in self.layout.fields.values():
            c["offset"][f.index], c["row_bytes"][f.index] = f.offset, f.row_bytes
        ops = label.tile_coord_ops()
        h = self._lib.ur_feed_new(str(feat.TABLES_DIR).encode(), _p(cfg), ctypes.cast(self._bufs.ptrs, ctypes.c_void_p), _p(ops), ops.size)
        if not h:
            _check(-1, "feed new")
        self._h = h
        self._add_items()
        if pos is not None:
            p = np.array(pos, "<u8")
            _check(self._lib.ur_feed_seek(h, _p(p), p.size), "feed seek")
        _check(self._lib.ur_feed_start(h), "feed start")
        self._wanted = np.zeros(4 * self.lanes * (self.opt.ahead + 1), "<u8")

    def _add_items(self) -> None:
        files: dict = {}
        mid = needs_mid(self.step_frames)

        def fid(path) -> int:
            if path not in files:
                if not path.is_file():
                    raise ShardError(f"{path}: missing (step length {self.step_frames} frames reads it, 048-R8)")
                files[path] = _check(self._lib.ur_feed_add_file(self._h, str(path).encode("utf-8")), "feed file")
            return files[path]

        counts = [it.steps(self.step_frames) for it in self.items]
        recs = np.zeros(len(self.items), ITEM)
        words = []
        at = 0
        for i, (it, lane, n) in enumerate(zip(self.items, lanes_of(counts, self.lanes), counts)):
            e = it.entry
            r = recs[i]
            r["id"], r["lane"], r["n_grid"], r["n_steps"], r["n_bundles"], r["bundle_at"] = i, lane, e.n_steps, n, len(e.bundles), at
            r["grid_file"] = fid(it.folder / GRID)
            r["mid_file"] = fid(it.folder / MID) if mid else NO_FILE
            r["cmd_file"], r["cmd_off"], r["cmd_len"] = fid(it.folder / CMD), e.cmd[0], e.cmd[1]
            r["event_file"], r["event_off"], r["event_len"] = fid(it.folder / EVENT), e.event[0], e.event[1]
            r["teacher_file"], r["teacher_off"], r["teacher_len"] = (fid(it.folder / TEACHER), *e.teacher) if e.teacher[1] else (NO_FILE, 0, 0)
            r["record_file"], r["record_off"], r["record_len"] = (fid(it.folder / RECORD), *e.record) if e.record[1] else (NO_FILE, 0, 0)
            for b in e.bundles:
                words += [b.first_step, b.n_steps, b.grid_off, b.grid_len, b.mid_off, b.mid_len]
            at += 6 * len(e.bundles)
        w = np.array(words, "<u8")
        _check(self._lib.ur_feed_add_items(self._h, _p(recs), recs.size, _p(w) if w.size else None, w.size), "feed items")

    @classmethod
    def create(cls, items: list[Item], lanes: int, steps: int, *, seed: int, epoch: int = 0, **kw) -> "TrainFeed":
        return cls(order(items, seed, epoch), lanes, steps, seed=seed, epoch=epoch, shuffled=True, **kw)

    @classmethod
    def fixed(cls, items: list[Item], lanes: int, steps: int, **kw) -> "TrainFeed":
        return cls(list(items), lanes, steps, seed=0, epoch=0, shuffled=False, **kw)

    @classmethod
    def resume(cls, items: list[Item], state: dict, **kw) -> "TrainFeed":
        if state.get("version") != STATE_VERSION:
            raise ShardError(f"feed state version {state.get('version')}")
        opt = kw.get("opt") or Options()
        if int(state["step_frames"]) != int(opt.step_frames):
            raise ShardError(f"feed state: step length {state['step_frames']} frames, asked {opt.step_frames}")
        seed, epoch = int(state["seed"]), int(state["epoch"])
        ordered = order(items, seed, epoch) if state["shuffled"] else list(items)
        if fingerprint(ordered, opt.step_frames) != state["fingerprint"]:
            raise ShardError("feed state: data fingerprint differs")
        if tuple(state["sources"]) != tuple(opt.sources):
            raise ShardError("feed state: source codes differ")
        if (bool(state.get("augment", False)), int(state.get("augment_seed", 0))) != (bool(opt.augment), int(opt.augment_seed) if opt.augment else 0):
            raise ShardError("feed state: symmetry augmentation differs (035-R8)")
        f = cls(ordered, int(state["lanes"]), int(state["steps"]), seed=seed, epoch=epoch, shuffled=bool(state["shuffled"]),
                pos=list(state["pos"]), **kw)
        if f.unknown_ratio != float(state["unknown_ratio"]):
            f.close()
            raise ShardError(f"feed state: unknown action ratio {state['unknown_ratio']}, asked {f.unknown_ratio}")
        return f

    def position(self) -> list[int]:
        n = 1 + 2 * self.lanes
        p = np.zeros(n, "<u8")
        _check(self._lib.ur_feed_position(self._h, _p(p), n), "feed position")
        return [int(x) for x in p]

    def state(self) -> dict:
        return {"version": STATE_VERSION, "seed": self.seed, "epoch": self.epoch, "shuffled": self.shuffled, "lanes": self.lanes,
                "steps": self.steps, "step_frames": self.step_frames, "fingerprint": fingerprint(self.items, self.step_frames),
                "sources": list(self.sources), "unknown_ratio": self.unknown_ratio, "augment": bool(self.opt.augment),
                "augment_seed": int(self.opt.augment_seed) if self.opt.augment else 0, "pos": self.position()}

    def _game(self, i: int) -> tuple[np.ndarray, list]:
        it = self.items[i]
        meta = it.meta
        keep: list = []
        g = np.zeros(1, GAME)
        r = g[0]
        gi = np.frombuffer(game_info_msg(meta, SELF), np.uint8)
        keep.append(gi)
        r["game_info"], r["game_info_len"] = gi.ctypes.data, gi.size
        if self.opt.enemy:
            ge = np.frombuffer(game_info_msg(meta, ENEMY), np.uint8)
            keep.append(ge)
            r["enemy_game_info"], r["enemy_game_info_len"] = ge.ctypes.data, ge.size
        r["pre"] = _pre_rec(self.pre_of(meta) if self.pre_of is not None else None, keep)
        r["map_family"] = maps.family_index(str(meta.get("map_family", "")))
        r["cutoff_frame"] = int(self.opt.cutoff_of(meta)) if self.opt.cutoff_of is not None else 0
        r["first_step"] = branch_first_step(meta, self.step_frames)
        r["loss_mask"] = loss_mask(meta)
        r["source"] = self._source[str(meta.get("src", ""))]
        r["race_masked"] = enemy_race_masked(str(meta["rep_sha256"]), self.opt.race_seed, self.opt.race_mask)
        r["bc_excluded"] = bool(bc_excluded(meta))
        known = self.opt.known_invalid.get(it.key)
        r["invalid"] = INVALID_UNKNOWN if known is None else INVALID_YES if known else INVALID_NO
        r["unknown_all"] = str(meta.get("src", "")) in self.opt.unknown_sources
        r["unknown_threshold"] = self._unknown
        r["unknown_key"] = unknown_key(meta, self.opt.unknown_seed)
        r["sym"] = augment_sym(meta, self.opt.augment_seed, self.epoch) if self.opt.augment else 0
        return g, keep

    def pump(self) -> int:
        n = _check(self._lib.ur_feed_wanted(self._h, _p(self._wanted), self._wanted.size), "feed wanted")
        if n > self._wanted.size:
            self._wanted = np.zeros(n, "<u8")
            n = _check(self._lib.ur_feed_wanted(self._h, _p(self._wanted), self._wanted.size), "feed wanted")
        for i in self._wanted[:n].tolist():
            g, keep = self._game(int(i))
            _check(self._lib.ur_feed_prepare(self._h, int(i), _p(g)), "feed prepare")
        return n

    def next(self) -> Chunk | None:
        i = ctypes.c_uint32()
        while True:
            self.pump()
            r = _check(self._lib.ur_feed_next(self._h, ctypes.byref(i), WAIT_MS), "feed next")
            if r == WAIT:
                continue
            if r == END:
                return None
            return Chunk(self, i.value)

    def __iter__(self):
        while (c := self.next()) is not None:
            yield c

    def validity(self, i: int) -> tuple[int, dict]:
        v = np.zeros(1, label.VALIDITY)
        s = _check(self._lib.ur_feed_validity(self._h, i, _p(v)), "feed validity")
        return s, {k: v[0][k] for k in label.VALIDITY.names}

    def known_invalid(self) -> dict:
        out = {}
        for i, it in enumerate(self.items):
            s, _ = self.validity(i)
            if s != INVALID_UNKNOWN:
                out[it.key] = s == INVALID_YES
        return out

    def counts(self, i: int) -> tuple[dict | None, dict | None]:
        rec, tea = np.zeros(1, label.COUNTS), np.zeros(1, label.COUNTS)
        k = _check(self._lib.ur_feed_counts(self._h, i, _p(rec), _p(tea)), "feed counts")
        return (counts_dict(rec[0]) if k & 1 else None), (counts_dict(tea[0]) if k & 2 else None)

    def stats(self) -> dict:
        s = np.zeros(1, STATS)
        _check(self._lib.ur_feed_stats(self._h, _p(s)), "feed stats")
        return {k: int(s[0][k]) for k in STATS.names}

    def open_files(self) -> tuple[int, int]:
        now, peak = ctypes.c_uint64(), ctypes.c_uint64()
        _check(self._lib.ur_feed_open_files(self._h, ctypes.byref(now), ctypes.byref(peak)), "feed open files")
        return int(now.value), int(peak.value)

    def close(self) -> None:
        if self._h:
            self._lib.ur_feed_free(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        self.close()


@cache
def map_spec() -> dict:
    m = np.zeros(1, MAP_SPEC)
    _check(_lib().ur_feed_map_spec(_p(m)), "ur_feed_map_spec")
    return {k: m[0][k].copy() for k in MAP_SPEC.names if k != "reserved"} | {"age_channel": int(m[0]["age_channel"])}


def unpack_bits(b):
    import torch

    shift = torch.arange(8, dtype=torch.uint8, device=b.device)
    return ((b.unsqueeze(-1) >> shift) & 1).reshape(*b.shape[:-1], feat.MAP, feat.MAP)


_CHANNELS: dict = {}


def _channel_index(name, dev):
    import torch

    key = (name, str(dev))
    t = _CHANNELS.get(key)
    if t is None:
        t = _CHANNELS[key] = torch.as_tensor(map_spec()[name].astype(np.int64), device=dev)
    return t


def _count_table(dev):
    import torch

    key = ("count_table", str(dev))
    t = _CHANNELS.get(key)
    if t is None:
        t = _CHANNELS[key] = torch.as_tensor(map_spec()["count_table"], device=dev)
    return t


@cache
def _channel_kinds() -> tuple[list, list]:
    sp = map_spec()
    kind, at = [0] * feat.SPATIAL, [0] * feat.SPATIAL
    for k, name in enumerate(("static_channels", "bit_channels", "count_channels")):
        for i, c in enumerate(sp[name].tolist()):
            kind[c], at[c] = k, i
    kind[sp["age_channel"]] = 3
    return kind, at


def expand_spatial(map_bits, map_count, map_age, static, static_slot):
    import torch

    from uranium.kernels import load
    from uranium.kernels.feed import feed_map_on

    if feed_map_on(map_bits.device):
        lead = tuple(map_bits.shape[:-2])
        f = lambda t, k: t.reshape(-1, *t.shape[-k:]).contiguous()
        got = load("feed_map").expand(f(map_bits, 2), f(map_count, 3), f(map_age, 2), static.contiguous(), static_slot.reshape(-1).contiguous(),
                                      _count_table(map_bits.device), *_channel_kinds(), NO_STATIC)
        return got.view(lead + tuple(got.shape[1:]))
    sp = map_spec()
    dev = map_bits.device
    lead = tuple(map_bits.shape[:-2])
    out = torch.zeros(lead + (feat.SPATIAL, feat.MAP, feat.MAP), dtype=torch.float32, device=dev)
    ch = lambda k: _channel_index(k, dev)
    valid = static_slot != NO_STATIC
    if static.shape[0]:
        planes = unpack_bits(static)
        idx = torch.where(valid, static_slot, torch.zeros_like(static_slot))
        st = planes[idx].to(torch.float32)
        out[..., ch("static_channels"), :, :] = torch.where(valid[..., None, None, None], st, torch.zeros((), device=dev))
    out[..., ch("bit_channels"), :, :] = unpack_bits(map_bits).to(torch.float32)
    table = _count_table(dev)
    out[..., ch("count_channels"), :, :] = table[map_count.to(torch.int64)]
    out[..., sp["age_channel"], :, :] = map_age
    return out


def expand_loc(loc_bits):
    from uranium.kernels import load
    from uranium.kernels.feed import feed_map_on

    if feed_map_on(loc_bits.device):
        return load("feed_map").unpack(loc_bits.contiguous()).view(*loc_bits.shape[:-1], feat.MAP, feat.MAP)
    return unpack_bits(loc_bits)


def expand(t: dict, lanes: slice = slice(None), steps: slice = slice(None)) -> dict:
    g = lambda k: t[k][lanes, steps]
    return {"spatial": expand_spatial(g("self.map_bits"), g("self.map_count"), g("self.map_age"), t["static"], g("static_slot")),
            "loc_class_mask": expand_loc(g("self.loc_bits"))}


def input_bytes(dims: dict, lanes: int, steps: int, n_static: int, n_cap: int = feat.N_MAX, compact: bool = True, privileged: bool = True,
                enemy: bool = False) -> dict:
    lay = layout(dims, lanes, steps, n_cap, enemy, privileged, compact)
    n = lanes * steps
    out = {f.name: f.row_bytes * (n_static if f.name == "static" else 1 if f.name == "head" else n) for f in lay.fields.values()}
    if compact:
        out["static_slot"] = 8 * n
    return out
