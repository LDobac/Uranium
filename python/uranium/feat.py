import ctypes
import tomllib
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

from uranium import cpp, proto

TABLES_DIR = cpp.ROOT / "tables"
SCHEMA_VERSION = 8
ACTION_SCHEMA_VERSION = 2
PRECOMPUTE_VERSION = 2
RESOURCES_VERSION = 2
MAP, CELLS, N_MAX = 128, 128 * 128, 512
ENTITY_CAT, ENTITY_CONT, SPATIAL, SCALAR_CAT, CAPS, LOC_CLASSES, MAX_SELECT = 4, 76, 26, 3, 50, 8, 12
FLIP_X, FLIP_Y = 1, 2
TRAINING_SYMMETRIES = (0, FLIP_X, FLIP_Y, FLIP_X | FLIP_Y)
BEGIN_ENEMY_RACE_MASKED, BEGIN_REPLAY_LABELS = 1, 2
ERRORS = {-1: "bad argument", -2: "bad tables", -3: "bad message", -4: "bad state", -5: "bad map", -6: "buffer too small"}
EXEC = {0: "ok", 1: "unknown_action", 2: "type_masked", 3: "bad_selection", 4: "bad_target", 5: "bad_location", 6: "no_executor_unit"}

TILE = np.dtype([("x", "<u2"), ("y", "<u2")], align=True)
MAP_RESOURCE = np.dtype([("unit_type", "<u2"), ("x", "<u2"), ("y", "<u2"), ("reserved", "<u2"), ("amount", "<u4")], align=True)
MAP_PRE = np.dtype([("base_locs", "<u8"), ("chokes", "<u8"), ("wall_candidates", "<u8"), ("resources", "<u8"), ("base_cap", "<u4"),
                    ("choke_cap", "<u4"), ("wall_cap", "<u4"), ("resource_cap", "<u4"), ("n_base", "<u4"), ("n_chokes", "<u4"),
                    ("n_walls", "<u4"), ("n_resources", "<u4")], align=True)
DIMS = np.dtype([(n, "<u4") for n in ("schema_version", "action_schema_version", "n_max", "entity_cat", "entity_cont", "spatial", "cells",
                                      "scalar", "scalar_cat", "actions", "caps", "loc_classes", "privileged", "terran_types",
                                      "observed_types", "map_precompute_version")], align=True)
OBS_ARRAYS = ("entity_cat", "entity_cont", "entity_mask", "entity_cell", "entity_pos", "spatial", "scalar", "scalar_cat", "type_mask",
              "unit_cap", "loc_class_mask", "entity_id", "is_building")
OBS = np.dtype([(n, "<u8") for n in OBS_ARRAYS] + [("n_cap", "<u4"), ("n", "<u4"), ("frame", "<u4"), ("map_w", "<u2"), ("map_h", "<u2"),
                                                   ("last_action_unknown", "u1"), ("reserved", "u1", (7,))], align=True)
PRIVILEGED = np.dtype([("summary", "<u8"), ("cap", "<u4"), ("n", "<u4"), ("frame", "<u4"), ("reserved", "<u4")], align=True)
ACTION = np.dtype([("action", "<u2"), ("queued", "u1"), ("n_selected", "u1"), ("target_unit", "<i4"), ("target_loc", "<i4"),
                   ("selected", "<u4", (MAX_SELECT,))], align=True)
COMMAND = np.dtype([("cmd", proto.CMD), ("has_cmd", "<u4"), ("n_units", "<u4"), ("units", "<i4", (MAX_SELECT,))], align=True)
DTYPES = {"UrTile": TILE, "UrMapResource": MAP_RESOURCE, "UrMapPre": MAP_PRE, "UrFeatDims": DIMS, "UrFeatObs": OBS,
          "UrFeatPrivileged": PRIVILEGED, "UrFeatAction": ACTION, "UrFeatCommand": COMMAND}


class FeatError(RuntimeError):
    pass


def _ptr(a: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(a.ctypes.data)


def _check(r: int, what: str) -> int:
    if r < 0:
        raise FeatError(f"{what}: {ERRORS.get(r, r)}")
    return r


@cache
def lib() -> ctypes.CDLL:
    lb = cpp.load()
    u16, u32, i32, u64, vp, cp, f32 = (ctypes.c_uint16, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_char_p,
                                       ctypes.c_float)
    sigs = {
        "ur_feat_new": (i32, [cp, ctypes.POINTER(vp)]),
        "ur_feat_free": (None, [vp]),
        "ur_feat_dims": (i32, [vp, vp]),
        "ur_feat_begin": (i32, [vp, vp, u64, vp, i32, u32]),
        "ur_feat_step": (i32, [vp, vp, u64, vp]),
        "ur_feat_step_batch": (i32, [vp, vp, vp, vp, vp, u32, u32]),
        "ur_feat_execute": (i32, [vp, vp, vp]),
        "ur_feat_record": (i32, [vp, u16, vp, u32]),
        "ur_feat_record_unknown": (i32, [vp]),
        "ur_feat_privileged": (i32, [vp, vp, u64, vp]),
        "ur_feat_augment": (i32, [vp, vp, vp, u32]),
        "ur_feat_augment_loc": (i32, [vp, u16, i32, u16, u16, u32]),
        "ur_feat_augment_rect": (i32, [u16, u16, u32, i32, i32, i32, i32, vp, vp]),
        "ur_feat_augment_pixel": (i32, [u16, u16, u32, f32, f32, vp, vp]),
        "ur_feat_augment_grid": (i32, [u16, u16, u32, vp, vp, u32]),
        "ur_map_chk_resources": (i32, [vp, vp, u64, vp, u32, vp]),
        "ur_map_precompute": (i32, [vp, vp, u64, vp, u32, vp]),
        "ur_feat_layout_count": (u32, []),
        "ur_feat_layout_get": (i32, [u32, vp]),
    }
    for name, (res, args) in sigs.items():
        f = getattr(lb, name)
        f.restype = res
        f.argtypes = args
    return lb


def layout_mismatches() -> list[str]:
    lb = lib()
    e = np.zeros(1, cpp.DTYPES["UrLayoutEntry"])
    bad, seen = [], {}
    for i in range(lb.ur_feat_layout_count()):
        _check(lb.ur_feat_layout_get(i, _ptr(e)), "ur_feat_layout_get")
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
class Precompute:
    base_locs: list = field(default_factory=list)
    chokes: list = field(default_factory=list)
    wall_candidates: list = field(default_factory=list)
    resources: list = field(default_factory=list)
    version: int = PRECOMPUTE_VERSION


def _tiles(v) -> np.ndarray:
    return np.array([tuple(int(c) for c in t) for t in v], TILE) if v else np.zeros(0, TILE)


def _resources(v) -> np.ndarray:
    return np.array([(int(t), int(x), int(y), 0, int(a)) for t, x, y, a in v], MAP_RESOURCE) if v else np.zeros(0, MAP_RESOURCE)


def _resource_rows(rows: list) -> list:
    return [(int(r["unit_type"]), int(r["pos"][0]), int(r["pos"][1]), int(r["amount"])) for r in rows]


def read_precompute(path: Path) -> Precompute | None:
    try:
        d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if d.get("version", 1) != PRECOMPUTE_VERSION:
        return None
    return Precompute([tuple(t) for t in d.get("base_locs", [])], [tuple(t) for t in d.get("chokes", [])],
                      [tuple(t) for t in d.get("wall_candidates", [])], _resource_rows(d.get("resources", [])), PRECOMPUTE_VERSION)


def _toml_tiles(v) -> str:
    return "[" + ", ".join(f"[{int(x)}, {int(y)}]" for x, y in v) + "]"


def _toml_resources(v) -> str:
    return "".join(f"\n[[resources]]\nunit_type = {int(t)}\npos = [{int(x)}, {int(y)}]\namount = {int(a)}\n" for t, x, y, a in v)


def precompute_text(p: Precompute) -> str:
    return (f"version = {int(p.version)}\nbase_locs = {_toml_tiles(p.base_locs)}\nchokes = {_toml_tiles(p.chokes)}\n"
            f"wall_candidates = {_toml_tiles(p.wall_candidates)}\n{_toml_resources(p.resources)}")


def write_precompute(path: Path, p: Precompute) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(precompute_text(p), encoding="utf-8", newline="\n")
    tmp.replace(path)


def read_resources(path: Path) -> tuple[str, list] | None:
    try:
        d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if d.get("version", 1) != RESOURCES_VERSION:
        return None
    return str(d.get("chk_sha256", "")), _resource_rows(d.get("resources", []))


def write_resources(path: Path, source: str, chk_sha256: str, resources: list) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    text = f"version = {RESOURCES_VERSION}\nsource = \"{source}\"\nchk_sha256 = \"{chk_sha256}\"\n{_toml_resources(resources)}"
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


class Obs:
    def __init__(self, dims: dict, n_cap: int = N_MAX):
        a, s = dims["actions"], dims["scalar"]
        self.entity_cat = np.zeros((n_cap, ENTITY_CAT), np.int32)
        self.entity_cont = np.zeros((n_cap, ENTITY_CONT), np.float32)
        self.entity_mask = np.zeros(n_cap, np.uint8)
        self.entity_cell = np.zeros(n_cap, np.int32)
        self.entity_pos = np.zeros((n_cap, 2), np.float32)
        self.spatial = np.zeros((SPATIAL, MAP, MAP), np.float32)
        self.scalar = np.zeros(s, np.float32)
        self.scalar_cat = np.zeros(SCALAR_CAT, np.int32)
        self.type_mask = np.zeros(a, np.uint8)
        self.unit_cap = np.zeros((n_cap, CAPS), np.uint8)
        self.loc_class_mask = np.zeros((LOC_CLASSES, MAP, MAP), np.uint8)
        self.entity_id = np.zeros(n_cap, np.uint32)
        self.is_building = np.zeros(n_cap, np.uint8)
        self.rec = np.zeros(1, OBS)
        for name in OBS_ARRAYS:
            self.rec[0][name] = getattr(self, name).ctypes.data
        self.rec[0]["n_cap"] = n_cap

    @property
    def n(self) -> int:
        return int(self.rec[0]["n"])

    @property
    def frame(self) -> int:
        return int(self.rec[0]["frame"])

    @property
    def map_size(self) -> tuple[int, int]:
        return int(self.rec[0]["map_w"]), int(self.rec[0]["map_h"])

    @property
    def last_action_unknown(self) -> bool:
        return bool(self.rec[0]["last_action_unknown"])

    def tensors(self) -> dict:
        n = self.n
        return {"entity_cat": self.entity_cat[:n], "entity_cont": self.entity_cont[:n], "entity_mask": self.entity_mask[:n].view(bool),
                "entity_cell": self.entity_cell[:n], "entity_pos": self.entity_pos[:n], "spatial": self.spatial, "scalar": self.scalar,
                "scalar_cat": self.scalar_cat, "type_mask": self.type_mask.view(bool), "unit_cap": self.unit_cap[:n].view(bool),
                "loc_class_mask": self.loc_class_mask.view(bool)}

    def copy_from(self, other: "Obs") -> None:
        for name in OBS_ARRAYS:
            getattr(self, name)[...] = getattr(other, name)
        for k in ("n", "frame", "map_w", "map_h", "last_action_unknown"):
            self.rec[0][k] = other.rec[0][k]


class Features:
    def __init__(self, tables_dir: Path | str = TABLES_DIR):
        self._h = None
        h = ctypes.c_void_p()
        _check(lib().ur_feat_new(str(tables_dir).encode(), ctypes.byref(h)), f"ur_feat_new({tables_dir})")
        self._h = h.value
        d = np.zeros(1, DIMS)
        _check(lib().ur_feat_dims(self._h, _ptr(d)), "ur_feat_dims")
        self.dims = {k: int(d[0][k]) for k in DIMS.names}

    def close(self) -> None:
        if self._h:
            lib().ur_feat_free(self._h)
            self._h = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def obs(self, n_cap: int = N_MAX) -> Obs:
        return Obs(self.dims, n_cap)

    def begin(self, game_info_msg: bytes, pre: Precompute | None = None, map_family: int = 0, enemy_race_masked: bool = False,
              replay_labels: bool = False) -> None:
        msg = np.frombuffer(game_info_msg, np.uint8)
        flags = (BEGIN_ENEMY_RACE_MASKED if enemy_race_masked else 0) | (BEGIN_REPLAY_LABELS if replay_labels else 0)
        if pre is None:
            _check(lib().ur_feat_begin(self._h, _ptr(msg), msg.size, None, map_family, flags), "ur_feat_begin")
            return
        b, c, w, r = _tiles(pre.base_locs), _tiles(pre.chokes), _tiles(pre.wall_candidates), _resources(pre.resources)
        rec = np.zeros(1, MAP_PRE)
        for k, a in (("base_locs", b), ("chokes", c), ("wall_candidates", w), ("resources", r)):
            rec[0][k] = a.ctypes.data
        rec[0]["n_base"], rec[0]["n_chokes"], rec[0]["n_walls"], rec[0]["n_resources"] = b.size, c.size, w.size, r.size
        _check(lib().ur_feat_begin(self._h, _ptr(msg), msg.size, _ptr(rec), map_family, flags), "ur_feat_begin")

    def step(self, raw_frame_msg: bytes, out: Obs | None = None) -> Obs:
        out = out if out is not None else self.obs()
        msg = np.frombuffer(raw_frame_msg, np.uint8)
        _check(lib().ur_feat_step(self._h, _ptr(msg), msg.size, _ptr(out.rec)), "ur_feat_step")
        return out

    @property
    def handle(self) -> int:
        return self._h

    def execute(self, action: int, selected=(), target_unit: int = -1, target_loc: int = -1, queued: bool = False) -> tuple[str, dict | None]:
        a = np.zeros(1, ACTION)
        sel = list(selected)
        a[0]["action"], a[0]["queued"], a[0]["n_selected"] = action, int(queued), len(sel)
        a[0]["target_unit"], a[0]["target_loc"] = target_unit, target_loc
        a[0]["selected"][:min(len(sel), MAX_SELECT)] = sel[:MAX_SELECT]
        out = np.zeros(1, COMMAND)
        r = _check(lib().ur_feat_execute(self._h, _ptr(a), _ptr(out)), "ur_feat_execute")
        if r != 0:
            return EXEC.get(r, str(r)), None
        if not out[0]["has_cmd"]:
            return "ok", None
        c = out[0]["cmd"]
        return "ok", {**{k: int(c[k]) for k in proto.CMD.names}, "units": [int(u) for u in out[0]["units"][:int(out[0]["n_units"])]]}

    def record(self, action: int, units=()) -> None:
        u = np.asarray(list(units), np.uint32)
        _check(lib().ur_feat_record(self._h, action, _ptr(u) if u.size else None, u.size), "ur_feat_record")

    def record_unknown(self) -> None:
        _check(lib().ur_feat_record_unknown(self._h), "ur_feat_record_unknown")

    def privileged(self, privileged_msg: bytes) -> np.ndarray:
        msg = np.frombuffer(privileged_msg, np.uint8)
        out = np.zeros(self.dims["privileged"], np.float32)
        rec = np.zeros(1, PRIVILEGED)
        rec[0]["summary"], rec[0]["cap"] = out.ctypes.data, out.size
        _check(lib().ur_feat_privileged(self._h, _ptr(msg), msg.size, _ptr(rec)), "ur_feat_privileged")
        return out[:int(rec[0]["n"])]

    def augment(self, src: Obs, sym: int, out: Obs | None = None) -> Obs:
        out = out if out is not None else self.obs(int(src.rec[0]["n_cap"]))
        _check(lib().ur_feat_augment(self._h, _ptr(src.rec), _ptr(out.rec), sym), "ur_feat_augment")
        return out

    def augment_loc(self, action: int, tile: int, map_size: tuple[int, int], sym: int) -> int:
        return _check(lib().ur_feat_augment_loc(self._h, action, tile, map_size[0], map_size[1], sym), "ur_feat_augment_loc")

    def chk_resources(self, chk: bytes) -> list:
        src = np.frombuffer(chk, np.uint8)
        n = ctypes.c_uint32()
        cap = 256
        while True:
            out = np.zeros(cap, MAP_RESOURCE)
            r = lib().ur_map_chk_resources(self._h, _ptr(src) if src.size else None, src.size, _ptr(out), cap, ctypes.byref(n))
            if r == -6 and n.value > cap:
                cap = n.value
                continue
            _check(r, "ur_map_chk_resources")
            return [(int(x["unit_type"]), int(x["x"]), int(x["y"]), int(x["amount"])) for x in out[:n.value]]

    def map_precompute(self, game_info_msg: bytes, resources: list) -> Precompute:
        msg = np.frombuffer(game_info_msg, np.uint8)
        res = _resources(resources)
        caps = [256, 256, 256, max(len(resources), 1)]
        while True:
            bufs = [np.zeros(caps[0], TILE), np.zeros(caps[1], TILE), np.zeros(caps[2], TILE), np.zeros(caps[3], MAP_RESOURCE)]
            rec = np.zeros(1, MAP_PRE)
            for k, a in zip(("base_locs", "chokes", "wall_candidates", "resources"), bufs):
                rec[0][k] = a.ctypes.data
            rec[0]["base_cap"], rec[0]["choke_cap"], rec[0]["wall_cap"], rec[0]["resource_cap"] = caps
            r = lib().ur_map_precompute(self._h, _ptr(msg), msg.size, _ptr(res) if res.size else None, res.size, _ptr(rec))
            need = [int(rec[0][k]) for k in ("n_base", "n_chokes", "n_walls", "n_resources")]
            if r == -6 and any(n > c for n, c in zip(need, caps)):
                caps = [max(n, c) for n, c in zip(need, caps)]
                continue
            _check(r, "ur_map_precompute")
            tiles = [[(int(t["x"]), int(t["y"])) for t in b[:n]] for b, n in zip(bufs[:3], need[:3])]
            out = [(int(x["unit_type"]), int(x["x"]), int(x["y"]), int(x["amount"])) for x in bufs[3][:need[3]]]
            return Precompute(tiles[0], tiles[1], tiles[2], out, PRECOMPUTE_VERSION)


def augment_rect(map_size: tuple[int, int], sym: int, x: int, y: int, fw: int, fh: int) -> tuple[int, int]:
    ox, oy = ctypes.c_int32(), ctypes.c_int32()
    _check(lib().ur_feat_augment_rect(map_size[0], map_size[1], sym, x, y, fw, fh, ctypes.byref(ox), ctypes.byref(oy)), "ur_feat_augment_rect")
    return ox.value, oy.value


def augment_pixel(map_size: tuple[int, int], sym: int, x: float, y: float) -> tuple[float, float]:
    ox, oy = ctypes.c_float(), ctypes.c_float()
    _check(lib().ur_feat_augment_pixel(map_size[0], map_size[1], sym, x, y, ctypes.byref(ox), ctypes.byref(oy)), "ur_feat_augment_pixel")
    return ox.value, oy.value


def augment_grid(map_size: tuple[int, int], sym: int, grid: np.ndarray) -> np.ndarray:
    src = np.ascontiguousarray(grid, np.float32).reshape(-1, MAP, MAP)
    out = np.empty_like(src)
    _check(lib().ur_feat_augment_grid(map_size[0], map_size[1], sym, _ptr(src), _ptr(out), src.shape[0]), "ur_feat_augment_grid")
    return out.reshape(np.shape(grid))
