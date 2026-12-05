import ctypes
from functools import cache

import numpy as np

from uranium import cpp

NONE = -1
RULES = 8
BRANCHES = ("macro", "defence")
RUSH_RULES = ("pool_start", "pool_done", "lings", "army", "drones", "one_base")
TP_RULES = ("gates", "zealots", "proxy_gate", "rax", "marines", "proxy_rax", "army")
TYPE_KNOWN, TYPE_ARMY, TYPE_FLYER, TYPE_RACE_SHIFT = 1, 2, 4, 4
ERRORS = {-1: "bad argument", -2: "bad message", -3: "unknown build", -4: "internal error"}

TILE = np.dtype([("x", "<u2"), ("y", "<u2")], align=True)
REACT_STATS = np.dtype([("main_frame", "<i4"), ("rush_frame", "<i4"), ("rush_rule", "<i4"), ("defences", "<u4"), ("macro_frame", "<i4"),
                        ("expand_frame", "<i4"), ("branch", "<u4"), ("pool_start_frame", "<i4"), ("pool_seen_frame", "<i4"),
                        ("lings_max", "<u4"), ("contact_frame", "<i4"), ("bunker_frame", "<i4"), ("rule_frames", "<i4", (RULES,))],
                       align=True)
TP_STATS = np.dtype([("main_frame", "<i4"), ("rush_frame", "<i4"), ("rush_rule", "<i4"), ("defences", "<u4"), ("macro_frame", "<i4"),
                     ("refinery_frame", "<i4"), ("factory_frame", "<i4"), ("shop_frame", "<i4"), ("siege_frame", "<i4"),
                     ("tank_frame", "<i4"), ("expand_frame", "<i4"), ("wave_frame", "<i4"), ("branch", "<u4"), ("contact_frame", "<i4"),
                     ("bunker_frame", "<i4"), ("rule_frames", "<i4", (RULES,))], align=True)
DTYPES = {"UrT0Tile": TILE, "UrT0ReactStats": REACT_STATS, "UrT0TpStats": TP_STATS}


class T0Error(RuntimeError):
    pass


def _ptr(a: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(a.ctypes.data)


@cache
def lib() -> ctypes.CDLL:
    lb = cpp.load()
    u32, i32, u64, i64, vp, cp = ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_char_p
    sigs = {
        "ur_t0_build_count": (i32, []),
        "ur_t0_build_name": (cp, [i32]),
        "ur_t0_build_from_name": (i32, [cp]),
        "ur_t0_build_needs_hints": (i32, [i32]),
        "ur_t0_new": (i32, [vp, u64, i32, vp, u32, vp, u32, ctypes.POINTER(vp)]),
        "ur_t0_free": (None, [vp]),
        "ur_t0_build": (i32, [vp]),
        "ur_t0_act": (i64, [vp, vp, u64, vp, u64]),
        "ur_t0_last_act": (i64, [vp, vp, u64]),
        "ur_t0_react_stats": (i32, [vp, vp]),
        "ur_t0_tp_stats": (i32, [vp, vp]),
        "ur_t0_layout_count": (u32, []),
        "ur_t0_layout_get": (i32, [u32, vp]),
        "ur_t0_type_bits": (u32, [u32]),
        "ur_t0_const_count": (u32, []),
        "ur_t0_const_name": (cp, [u32]),
        "ur_t0_const_value": (i32, [u32]),
        "ur_t0_golden_digest": (u64, [i32]),
        "ur_t0_selftest_count": (u32, []),
        "ur_t0_selftest_name": (cp, [u32]),
        "ur_t0_selftest_run": (i32, [u32, cp, u64]),
    }
    for name, (res, args) in sigs.items():
        f = getattr(lb, name)
        f.restype = res
        f.argtypes = args
    return lb


def builds() -> list[str]:
    lb = lib()
    return [lb.ur_t0_build_name(i).decode() for i in range(lb.ur_t0_build_count())]


def build_id(name: str) -> int:
    r = lib().ur_t0_build_from_name(name.encode())
    if r < 0:
        raise T0Error(f"unknown T0 build {name!r}")
    return r


def needs_map_hints(name: str) -> bool:
    return lib().ur_t0_build_needs_hints(build_id(name)) == 1


def _tiles(ts) -> np.ndarray:
    return np.array([tuple(t) for t in (ts or [])], TILE).reshape(-1)


def _frame(v: int) -> int | None:
    return None if v == NONE else int(v)


def _stats(rec: np.void, rules: tuple) -> dict:
    out = {}
    for k in rec.dtype.names:
        v = rec[k]
        if k == "rule_frames":
            out[k] = {rules[i]: int(f) for i, f in enumerate(v[:len(rules)]) if f != NONE}
        elif k == "rush_rule":
            out[k] = None if v == NONE else rules[int(v)]
        elif k == "branch":
            out[k] = BRANCHES[int(v)]
        elif k.endswith("_frame"):
            out[k] = _frame(int(v))
        else:
            out[k] = int(v)
    return out


class T0Bot:
    def __init__(self, game_info_msg: bytes, build: str = "standard", base_locs=None, chokes=None):
        self._h = None
        lb = lib()
        msg = np.frombuffer(game_info_msg, np.uint8)
        b, c = _tiles(base_locs), _tiles(chokes)
        h = ctypes.c_void_p()
        r = lb.ur_t0_new(_ptr(msg), msg.size, build_id(build), _ptr(b), b.size, _ptr(c), c.size, ctypes.byref(h))
        if r != 0:
            raise T0Error(f"ur_t0_new: {ERRORS.get(r, r)}")
        self._h = h.value
        self._buf = np.empty(1 << 16, np.uint8)

    def close(self) -> None:
        if self._h:
            lib().ur_t0_free(self._h)
            self._h = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def build(self) -> str:
        return builds()[lib().ur_t0_build(self._h)]

    def act(self, raw_frame_msg: bytes) -> bytes:
        lb = lib()
        msg = np.frombuffer(raw_frame_msg, np.uint8)
        n = lb.ur_t0_act(self._h, _ptr(msg), msg.size, _ptr(self._buf), self._buf.size)
        if n < 0:
            raise T0Error(f"ur_t0_act: {ERRORS.get(n, n)}")
        if n > self._buf.size:
            self._buf = np.empty(n, np.uint8)
            lb.ur_t0_last_act(self._h, _ptr(self._buf), self._buf.size)
        return self._buf[:n].tobytes()

    def react_stats(self) -> dict | None:
        a = np.zeros(1, REACT_STATS)
        return _stats(a[0], RUSH_RULES) if lib().ur_t0_react_stats(self._h, _ptr(a)) == 1 else None

    def tp_stats(self) -> dict | None:
        a = np.zeros(1, TP_STATS)
        return _stats(a[0], TP_RULES) if lib().ur_t0_tp_stats(self._h, _ptr(a)) == 1 else None


def layout_mismatches() -> list[str]:
    lb = lib()
    e = np.zeros(1, cpp.DTYPES["UrLayoutEntry"])
    bad, seen = [], {}
    for i in range(lb.ur_t0_layout_count()):
        lb.ur_t0_layout_get(i, _ptr(e))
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
    return bad


def type_bits(unit_type: int) -> int:
    return lib().ur_t0_type_bits(unit_type)


def constants() -> dict[str, int]:
    lb = lib()
    return {lb.ur_t0_const_name(i).decode(): lb.ur_t0_const_value(i) for i in range(lb.ur_t0_const_count())}


def golden_digest(via_messages: bool = False) -> int:
    return lib().ur_t0_golden_digest(1 if via_messages else 0)


def selftests() -> list[str]:
    lb = lib()
    return [lb.ur_t0_selftest_name(i).decode() for i in range(lb.ur_t0_selftest_count())]


def run_selftest(name: str) -> str | None:
    lb = lib()
    i = selftests().index(name)
    msg = ctypes.create_string_buffer(4096)
    r = lb.ur_t0_selftest_run(i, msg, len(msg))
    return None if r == 0 else msg.value.decode(errors="replace")
