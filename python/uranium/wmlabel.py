import ctypes
from functools import cache
from pathlib import Path

import numpy as np

from uranium import cpp, feat, label
from uranium.step import STEP_FRAMES

VERSION = 1
EVENTS = ("engage", "arrive", "complete", "load")
DISTANCES = (1, 8, 32)
SUMMARIES = (8, 32)
COARSE, COARSE_NONE = 65, 64
MAP_BLOCKS = 8
RESULT_WIN, RESULT_LOSS, RESULT_DRAW, RESULT_NONE = 0, 1, 2, 255
SELF_STATE = 1
BIN_INT, BIN_REPS = 0, 1
TERM_KNOWN_ENDS = ("natural", "surrender")
ERRORS = {-1: "bad argument", -2: "bad state", -3: "bad format", -4: "bad tables", -5: "feature error", -6: "label error", -7: "internal"}

DIMS = np.dtype([(n, "<u4") for n in ("version", "events", "distances", "summaries")] + [("distance", "<u4", (3,)), ("summary", "<u4", (2,))] +
                [(n, "<u4") for n in ("actions", "coarse", "privileged", "self_scalar", "self_visible", "self_map", "self_total", "reserved")],
                align=True)
GAME_SPEC = np.dtype([("game_info", "<u8"), ("game_info_len", "<u8"), ("pre", "<u8"), ("cmds", "<u8"), ("events", "<u8"), ("events_len", "<u8"),
                      ("labels", "<u8"), ("map_family", "<i4"), ("step_frames", "<u4"), ("n_steps", "<u4"), ("flags", "<u4"), ("result", "u1"),
                      ("term_known", "u1"), ("reserved", "u1", (6,))], align=True)
REGIONS = np.dtype([("main_x", "<i4", (2,)), ("main_y", "<i4", (2,)), ("natural_x", "<i4", (2,)), ("natural_y", "<i4", (2,)),
                    ("has_main", "u1", (2,)), ("has_natural", "u1", (2,)), ("self_player", "u1"), ("enemy_player", "u1"), ("map_w", "<u2"),
                    ("map_h", "<u2"), ("reserved", "<u2")], align=True)
ROW = np.dtype([("game", "<u4"), ("step", "<u4"), ("sym", "<u4"), ("reserved", "<u4")], align=True)
BIN_TABLE = np.dtype([("mode", "<u8"), ("n_bins", "<u8"), ("rep_off", "<u8"), ("reps", "<u8"), ("n_values", "<u4"), ("n_reps", "<u4")],
                     align=True)
OUT_FIELDS = ("valid", "event", "term", "term_mask", "result", "opp_event", "priv", "priv_bin", "priv_w", "act_cell", "sum_count", "sum_cell",
              "self_scalar", "self_visible", "self_map", "self_mask", "self_bin", "self_w")
OUT = np.dtype([(n, "<u8") for n in OUT_FIELDS], align=True)
DTYPES = {"UrWmDims": DIMS, "UrWmGameSpec": GAME_SPEC, "UrWmRegions": REGIONS, "UrWmRow": ROW, "UrWmBinTable": BIN_TABLE, "UrWmOut": OUT}
BIN_OUTPUTS = {"priv_bin", "priv_w", "self_bin", "self_w"}
SELF_OUTPUTS = {"self_scalar", "self_visible", "self_map", "self_mask", "self_bin", "self_w"}


class WmError(RuntimeError):
    pass


def _ptr(a: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(a.ctypes.data)


@cache
def lib() -> ctypes.CDLL:
    lb = cpp.load()
    u32, i32, i64, u64, vp, cp = ctypes.c_uint32, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_char_p
    sigs = {
        "ur_wm_last_error": (i32, [vp, u64]),
        "ur_wm_new": (i32, [cp, ctypes.POINTER(vp)]),
        "ur_wm_free": (None, [vp]),
        "ur_wm_dims": (i32, [vp, vp]),
        "ur_wm_game_new": (i32, [vp, vp, ctypes.POINTER(vp)]),
        "ur_wm_game_push_obs": (i32, [vp, vp, u64, vp, u64]),
        "ur_wm_game_push_bundle": (i32, [vp, vp, u64, vp, u64]),
        "ur_wm_game_finish": (i32, [vp]),
        "ur_wm_game_free": (None, [vp]),
        "ur_wm_game_regions": (i32, [vp, vp]),
        "ur_wm_game_frame_events": (i64, [vp, vp, vp, u64]),
        "ur_wm_game_labels": (i32, [vp, vp, u32]),
        "ur_wm_targets": (i32, [vp, vp, u32, vp, u64, vp, vp, vp, u32]),
        "ur_wm_self_state": (i32, [vp, vp, vp, vp, vp]),
        "ur_wm_bin": (i32, [vp, vp, u64, vp, vp, u32]),
        "ur_wm_layout_count": (u32, []),
        "ur_wm_layout_get": (i32, [u32, vp]),
    }
    for name, (res, args) in sigs.items():
        f = getattr(lb, name)
        f.restype = res
        f.argtypes = args
    return lb


def _check(r: int, what: str) -> int:
    if r < 0:
        buf = ctypes.create_string_buffer(1024)
        lib().ur_wm_last_error(buf, len(buf))
        raise WmError(f"{what}: {ERRORS.get(r, r)}: {buf.value.decode(errors='replace')}")
    return r


def layout_mismatches() -> list[str]:
    lb = lib()
    e = np.zeros(1, cpp.DTYPES["UrLayoutEntry"])
    bad, seen = [], {}
    for i in range(lb.ur_wm_layout_count()):
        _check(lb.ur_wm_layout_get(i, _ptr(e)), "ur_wm_layout_get")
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


def outcome(meta: dict) -> tuple[int, bool]:
    end, res = str(meta.get("end_reason", "")), int(meta.get("result", 0))
    term_known = end in TERM_KNOWN_ENDS
    if term_known and res in (1, -1, 0):
        return {1: RESULT_WIN, -1: RESULT_LOSS, 0: RESULT_DRAW}[res], term_known
    return RESULT_NONE, term_known


class Context:
    def __init__(self, tables_dir: Path | str = feat.TABLES_DIR):
        self._h = None
        h = ctypes.c_void_p()
        _check(lib().ur_wm_new(str(tables_dir).encode(), ctypes.byref(h)), f"ur_wm_new({tables_dir})")
        self._h = h.value
        d = np.zeros(1, DIMS)
        _check(lib().ur_wm_dims(self._h, _ptr(d)), "ur_wm_dims")
        self.dims = {k: (tuple(int(x) for x in d[0][k]) if d[0][k].shape else int(d[0][k])) for k in DIMS.names}

    @property
    def handle(self) -> int:
        return self._h

    def close(self) -> None:
        if self._h:
            lib().ur_wm_free(self._h)
            self._h = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def shapes(self) -> dict:
        d = self.dims
        return {"valid": (3,), "event": (3, 4), "term": (3,), "term_mask": (), "result": (), "opp_event": (4,), "priv": (d["privileged"],),
                "priv_bin": (d["privileged"],), "priv_w": (d["privileged"],), "act_cell": (), "sum_count": (2, d["actions"]),
                "sum_cell": (2, COARSE), "self_scalar": (d["self_scalar"],), "self_visible": (d["self_visible"],),
                "self_map": (feat.SPATIAL, MAP_BLOCKS, MAP_BLOCKS), "self_mask": (d["actions"],), "self_bin": (d["self_total"],),
                "self_w": (d["self_total"],)}


OUT_DTYPES = {"valid": np.uint8, "event": np.uint8, "term": np.uint8, "term_mask": np.uint8, "result": np.uint8, "opp_event": np.uint8,
              "priv": np.int32, "priv_bin": np.uint16, "priv_w": np.float32, "act_cell": np.uint8, "sum_count": np.uint16,
              "sum_cell": np.uint16, "self_scalar": np.int32, "self_visible": np.uint16, "self_map": np.float32, "self_mask": np.uint8,
              "self_bin": np.uint16, "self_w": np.float32}


def _pre_struct(pre: feat.Precompute | None):
    if pre is None:
        return None, []
    b = feat._tiles(pre.base_locs)
    rec = np.zeros(1, feat.MAP_PRE)
    rec[0]["base_locs"] = b.ctypes.data
    rec[0]["n_base"] = b.size
    keep = [b]
    for k, n, a in (("chokes", "n_chokes", feat._tiles(pre.chokes)), ("wall_candidates", "n_walls", feat._tiles(pre.wall_candidates)),
                    ("resources", "n_resources", feat._resources(pre.resources))):
        rec[0][k] = a.ctypes.data
        rec[0][n] = a.size
        keep.append(a)
    return rec, keep


class Game:
    def __init__(self, ctx: Context, game_info_msg: bytes, cmds: label.Commands, n_steps: int, *, result: int, term_known: bool,
                 step_frames: int = STEP_FRAMES, pre: feat.Precompute | None = None, events: bytes | None = None, self_state: bool = False,
                 map_family: int = 0, recorded: np.ndarray | None = None):
        self._h = None
        self.ctx = ctx
        self.n_steps = n_steps
        gi = np.frombuffer(game_info_msg, np.uint8)
        rec = cmds.rec()
        ev = np.frombuffer(events, np.uint8) if events is not None else None
        pre_rec, _keep = _pre_struct(pre)
        spec = np.zeros(1, GAME_SPEC)
        spec[0]["game_info"], spec[0]["game_info_len"] = gi.ctypes.data, gi.size
        spec[0]["pre"] = pre_rec.ctypes.data if pre_rec is not None else 0
        spec[0]["cmds"] = rec.ctypes.data
        if ev is not None:
            spec[0]["events"], spec[0]["events_len"] = ev.ctypes.data, ev.size
        if recorded is not None:
            if recorded.dtype != label.STEP or recorded.shape != (n_steps,) or not recorded.flags.c_contiguous:
                raise WmError(f"recorded steps must be {n_steps} label steps in one block")
            spec[0]["labels"] = recorded.ctypes.data
        spec[0]["map_family"], spec[0]["step_frames"], spec[0]["n_steps"] = map_family, step_frames, n_steps
        spec[0]["flags"] = SELF_STATE if self_state else 0
        spec[0]["result"], spec[0]["term_known"] = result, int(term_known)
        h = ctypes.c_void_p()
        _check(lib().ur_wm_game_new(ctx.handle, _ptr(spec), ctypes.byref(h)), "ur_wm_game_new")
        self._h = h.value

    @property
    def handle(self) -> int:
        return self._h

    def push_obs(self, own: bytes, opp: bytes) -> None:
        a, b = np.frombuffer(own, np.uint8), np.frombuffer(opp, np.uint8)
        _check(lib().ur_wm_game_push_obs(self._h, _ptr(a), a.size, _ptr(b), b.size), "ur_wm_game_push_obs")

    def push_bundle(self, grid: bytes, mid: bytes) -> None:
        a, b = np.frombuffer(grid, np.uint8), np.frombuffer(mid, np.uint8)
        _check(lib().ur_wm_game_push_bundle(self._h, _ptr(a), a.size, _ptr(b), b.size),
               "ur_wm_game_push_bundle")

    def finish(self) -> "Game":
        _check(lib().ur_wm_game_finish(self._h), "ur_wm_game_finish")
        return self

    def regions(self) -> dict:
        r = np.zeros(1, REGIONS)
        _check(lib().ur_wm_game_regions(self._h, _ptr(r)), "ur_wm_game_regions")
        return {k: (tuple(int(x) for x in r[0][k]) if r[0][k].shape else int(r[0][k])) for k in REGIONS.names if k != "reserved"}

    def frame_events(self) -> tuple[np.ndarray, np.ndarray]:
        n = _check(lib().ur_wm_game_frame_events(self._h, None, None, 0), "ur_wm_game_frame_events")
        f, b = np.zeros(n, np.uint32), np.zeros(n, np.uint8)
        _check(lib().ur_wm_game_frame_events(self._h, _ptr(f), _ptr(b), n), "ur_wm_game_frame_events")
        return f, b

    def labels(self) -> np.ndarray:
        out = np.zeros(self.n_steps, label.STEP)
        _check(lib().ur_wm_game_labels(self._h, _ptr(out), out.size), "ur_wm_game_labels")
        return out

    def close(self) -> None:
        if self._h:
            lib().ur_wm_game_free(self._h)
            self._h = None

    def __del__(self):
        self.close()


def game_from_shard(ctx: Context, reader, entry, *, meta: dict | None = None, pre: feat.Precompute | None = None, self_state: bool = False,
                    step_frames: int = STEP_FRAMES) -> Game:
    from uranium import decisions, maps
    from uranium import shard as sh
    from uranium.shard.feed import SELF, game_info_msg

    meta = reader.meta(entry) if meta is None else meta
    n = sh.train_steps(entry.n_steps, step_frames, sh.last_stored_frame(meta) if sh.needs_mid(step_frames) else None)
    result, term_known = outcome(meta)
    rec = reader.record(entry)
    g = Game(ctx, game_info_msg(meta, SELF), label.Commands.from_blob(reader.cmd(entry)), n, result=result, term_known=term_known,
             step_frames=step_frames, pre=pre, events=reader.event(entry), self_state=self_state,
             map_family=maps.family_index(str(meta.get("map_family", ""))),
             recorded=None if rec is None else decisions.Record(rec).label_steps(n, step_frames))
    for i in range(len(entry.bundles)):
        grid, mid = reader.bundle(entry, i, mid=True)
        g.push_bundle(grid, mid)
    return g.finish()


class BinTable:
    def __init__(self, modes, n_bins, reps):
        self.mode = np.ascontiguousarray(modes, np.uint8)
        self.n_bins = np.ascontiguousarray(n_bins, np.uint16)
        n = self.mode.size
        if self.n_bins.size != n or len(reps) != n:
            raise WmError("bin table columns differ in length")
        off, flat = np.zeros(n, np.uint32), []
        for v, r in enumerate(reps):
            off[v] = len(flat)
            if self.mode[v] == BIN_REPS:
                r = [float(x) for x in r]
                if len(r) != int(self.n_bins[v]):
                    raise WmError(f"value {v}: {len(r)} representatives for {int(self.n_bins[v])} bins")
                flat.extend(r)
        self.rep_off = off
        self.reps = np.asarray(flat if flat else [0.0], np.float32)
        self.rec = np.zeros(1, BIN_TABLE)
        self.rec[0]["mode"], self.rec[0]["n_bins"] = self.mode.ctypes.data, self.n_bins.ctypes.data
        self.rec[0]["rep_off"], self.rec[0]["reps"] = self.rep_off.ctypes.data, self.reps.ctypes.data
        self.rec[0]["n_values"], self.rec[0]["n_reps"] = n, len(flat)

    @property
    def n_values(self) -> int:
        return int(self.mode.size)

    def bin(self, values: np.ndarray, threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
        v = np.ascontiguousarray(values, np.float32)
        if v.shape[-1] != self.n_values:
            raise WmError(f"values have {v.shape[-1]} columns, table has {self.n_values}")
        rows = v.size // self.n_values
        b, w = np.zeros(v.shape, np.uint16), np.zeros(v.shape, np.float32)
        _check(lib().ur_wm_bin(_ptr(self.rec), _ptr(v), rows, _ptr(b), _ptr(w), threads), "ur_wm_bin")
        return b, w


def targets(ctx: Context, games: list[Game], game: np.ndarray, step: np.ndarray, sym: np.ndarray | None = None, *, want=None,
            priv_bins: BinTable | None = None, self_bins: BinTable | None = None, threads: int = 1) -> dict:
    n = int(np.size(step))
    rows = np.zeros(n, ROW)
    rows["game"], rows["step"] = np.asarray(game).reshape(-1), np.asarray(step).reshape(-1)
    if sym is not None:
        rows["sym"] = np.asarray(sym).reshape(-1)
    want = set(OUT_FIELDS if want is None else want)
    if priv_bins is None:
        want -= {"priv_bin", "priv_w"}
    if self_bins is None:
        want -= {"self_bin", "self_w"}
    shapes = ctx.shapes()
    out = {k: np.zeros((n, *shapes[k]), OUT_DTYPES[k]) for k in OUT_FIELDS if k in want}
    rec = np.zeros(1, OUT)
    for k, a in out.items():
        rec[0][k] = a.ctypes.data
    hs = (ctypes.c_void_p * max(len(games), 1))(*[g.handle for g in games])
    _check(lib().ur_wm_targets(ctx.handle, hs, len(games), _ptr(rows), n, _ptr(priv_bins.rec) if priv_bins else None,
                               _ptr(self_bins.rec) if self_bins else None, _ptr(rec), threads), "ur_wm_targets")
    return out


def self_state(ctx: Context, fe: feat.Features, obs: feat.Obs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = ctx.dims
    sc, vi = np.zeros(d["self_scalar"], np.int32), np.zeros(d["self_visible"], np.uint16)
    mp = np.zeros((feat.SPATIAL, MAP_BLOCKS, MAP_BLOCKS), np.float32)
    _check(lib().ur_wm_self_state(fe.handle, _ptr(obs.rec), _ptr(sc), _ptr(vi), _ptr(mp)), "ur_wm_self_state")
    return sc, vi, mp
