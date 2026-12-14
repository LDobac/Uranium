import ctypes
import os
import sys
from functools import cache
from pathlib import Path

import numpy as np

from uranium import step

LIB_DIR_KEY = "URANIUM_CPP_LIB_DIR"
REQUIRED_KEY = "URANIUM_CPP_REQUIRED"
ZSTD_ERR_ALLOC = -(1 << 32)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIB_DIR = ROOT / "build" / "cpp" / "lib"
ABI_VERSION = 3
ZSTD_VERSION = 10507
COMPILERS = {0: "unknown", 1: "msvc", 2: "gcc", 3: "clang"}

DTYPES = {
    "UrBuildInfo": np.dtype(
        [("abi_version", "<u4"), ("zstd_version", "<u4"), ("compiler", "<u4"), ("compiler_version", "<u4"), ("pointer_size", "<u8")],
        align=True,
    ),
    "UrLayoutEntry": np.dtype(
        [("type_name", "<u8"), ("field_name", "<u8"), ("type_size", "<u8"), ("offset", "<u8"), ("size", "<u8")],
        align=True,
    ),
    "UrAgentEvent": np.dtype(
        [("session", "<u8"), ("game_id", "<u8"), ("kind", "<u4"), ("frame", "<u4"), ("error", "<i4"), ("slot", "u1"), ("mode", "u1"),
         ("backend", "u1"), ("has_priv", "u1"), ("msg_len", "<u4"), ("priv_len", "<u4")],
        align=True,
    ),
    "UrAgentStats": np.dtype(
        [("accepted", "<u8"), ("rejected", "<u8"), ("frames", "<u8"), ("replies", "<u8"), ("polls", "<u8"), ("batched_frames", "<u8"),
         ("live_sessions", "<u4"), ("max_batch", "<u4")],
        align=True,
    ),
}


class NativeError(RuntimeError):
    pass


def lib_file_name() -> str:
    return "uranium_cpp.dll" if sys.platform == "win32" else "liburanium_cpp.so"


def lib_path() -> Path:
    d = os.environ.get(LIB_DIR_KEY, "")
    return (ROOT / d if d else DEFAULT_LIB_DIR).resolve() / lib_file_name()


def _ptr(a: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(a.ctypes.data)


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    u32, i32, u64, i64, vp = ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int64, ctypes.c_void_p
    sigs = {
        "ur_abi_version": (u32, []),
        "ur_step_frames": (u32, []),
        "ur_build_info": (None, [vp]),
        "ur_layout_count": (u32, []),
        "ur_layout_get": (i32, [u32, vp]),
        "ur_zstd_bound": (u64, [u64]),
        "ur_zstd_compress": (i64, [vp, u64, vp, u64, i32]),
        "ur_zstd_decompress": (i64, [vp, u64, vp, u64]),
        "ur_pkware_explode": (i64, [vp, u64, vp, u64]),
        "ur_msg_header_init": (None, [vp, u32, u32]),
        "ur_msg_check": (i32, [vp, u64]),
        "ur_hello_check": (i32, [vp, u64]),
        "ur_msg_reencode": (i64, [vp, u64, vp, u64]),
        "ur_events_sort": (u32, [vp, u32]),
        "ur_sha256": (None, [vp, u64, vp]),
        "ur_fnv1a64": (u64, [vp, u64]),
        "ur_listen": (i32, [ctypes.c_char_p, u64, ctypes.POINTER(vp)]),
        "ur_listener_addr": (i32, [vp, ctypes.c_char_p, u64]),
        "ur_accept": (i32, [vp, i32, ctypes.POINTER(vp)]),
        "ur_listener_close": (None, [vp]),
        "ur_connect": (i32, [ctypes.c_char_p, i32, ctypes.POINTER(vp)]),
        "ur_send": (i32, [vp, vp, u32, i32]),
        "ur_recv": (i32, [vp, vp, u32, ctypes.POINTER(u32), i32]),
        "ur_conn_is_shm": (i32, [vp]),
        "ur_conn_close": (None, [vp]),
        "ur_shard_last_error": (i32, [ctypes.c_char_p, u64]),
        "ur_shard_pack": (i64, [vp, vp, vp, u32, i32, vp, u64]),
        "ur_shard_unpack_open": (i32, [vp, u64, ctypes.POINTER(vp)]),
        "ur_shard_unpack_count": (i32, [vp]),
        "ur_shard_unpack_col": (i64, [vp, u32, ctypes.c_char_p, u64, vp, u64]),
        "ur_shard_unpack_free": (None, [vp]),
        "ur_shard_enc_new": (vp, [i32]),
        "ur_shard_enc_push": (i32, [vp, vp, u64, vp, u64]),
        "ur_shard_enc_finish": (i32, [vp]),
        "ur_shard_enc_bundles": (u32, [vp]),
        "ur_shard_enc_bundle_steps": (i32, [vp, u32, ctypes.POINTER(u32), ctypes.POINTER(u32)]),
        "ur_shard_enc_bundle": (i64, [vp, u32, u32, vp, u64]),
        "ur_shard_enc_free": (None, [vp]),
        "ur_shard_dec_open": (i32, [vp, u64, vp, u64, ctypes.POINTER(vp)]),
        "ur_shard_dec_view": (i64, [vp, u32, vp, u64, ctypes.POINTER(u32)]),
        "ur_shard_dec_free": (None, [vp]),
    }
    for name, (res, args) in sigs.items():
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
    return lib


@cache
def load() -> ctypes.CDLL:
    p = lib_path()
    if not p.is_file():
        raise NativeError(f"C++ library not found: {p} (build: tools/cpp/build.sh or build.ps1, or set {LIB_DIR_KEY})")
    raw = ctypes.CDLL(str(p))
    raw.ur_abi_version.restype = ctypes.c_uint32
    raw.ur_abi_version.argtypes = []
    v = raw.ur_abi_version()
    if v != ABI_VERSION:
        raise NativeError(f"{p}: ABI version {v}, expected {ABI_VERSION}")
    lib = _bind(raw)
    s = lib.ur_step_frames()
    if s != step.STEP_FRAMES:
        raise NativeError(f"{p}: step length {s} frames, Python {step.STEP_FRAMES} (048-R1)")
    return lib


def build_info() -> dict:
    a = np.zeros(1, DTYPES["UrBuildInfo"])
    load().ur_build_info(_ptr(a))
    r = {k: int(a[0][k]) for k in a.dtype.names}
    r["compiler"] = COMPILERS.get(r["compiler"], "unknown")
    return r


def layouts() -> list[dict]:
    lib = load()
    out = []
    e = np.zeros(1, DTYPES["UrLayoutEntry"])
    for i in range(lib.ur_layout_count()):
        if lib.ur_layout_get(i, _ptr(e)) != 0:
            raise NativeError(f"ur_layout_get({i}) failed")
        out.append({
            "type": ctypes.string_at(int(e[0]["type_name"])).decode(),
            "field": ctypes.string_at(int(e[0]["field_name"])).decode(),
            "type_size": int(e[0]["type_size"]),
            "offset": int(e[0]["offset"]),
            "size": int(e[0]["size"]),
        })
    return out


def layout_mismatches(dtypes: dict[str, np.dtype] | None = None) -> list[str]:
    if dtypes is None:
        from uranium import proto

        dtypes = {**DTYPES, **proto.DTYPES}
    bad = []
    seen: dict[str, set] = {}
    for e in layouts():
        t, f = e["type"], e["field"]
        dt = dtypes.get(t)
        if dt is None:
            bad.append(f"{t}: no Python dtype")
            continue
        seen.setdefault(t, set()).add(f)
        if dt.itemsize != e["type_size"]:
            bad.append(f"{t}: size C++ {e['type_size']} Python {dt.itemsize}")
        if dt.fields is None or f not in dt.fields:
            bad.append(f"{t}.{f}: missing in Python dtype")
            continue
        fdt, off = dt.fields[f][0], dt.fields[f][1]
        if off != e["offset"] or fdt.itemsize != e["size"]:
            bad.append(f"{t}.{f}: C++ offset {e['offset']} size {e['size']}, Python offset {off} size {fdt.itemsize}")
    for t, dt in dtypes.items():
        missing = set(dt.names or ()) - seen.get(t, set())
        if missing:
            bad.append(f"{t}: fields missing in C++ table: {sorted(missing)}")
    return sorted(set(bad))


def _check(r: int, what: str) -> int:
    if r == ZSTD_ERR_ALLOC:
        raise NativeError(f"{what}: zstd context allocation failed")
    if r < 0:
        raise NativeError(f"{what}: zstd error {-r - 1}")
    return r


def zstd_compress(data: bytes, level: int) -> bytes:
    lib = load()
    src = np.frombuffer(data, np.uint8)
    dst = np.empty(lib.ur_zstd_bound(len(data)), np.uint8)
    n = _check(lib.ur_zstd_compress(_ptr(dst), dst.size, _ptr(src), src.size, level), "zstd compress")
    return dst[:n].tobytes()


def zstd_decompress(data: bytes, size: int) -> bytes:
    src = np.frombuffer(data, np.uint8)
    dst = np.empty(size, np.uint8)
    n = _check(load().ur_zstd_decompress(_ptr(dst), dst.size, _ptr(src), src.size), "zstd decompress")
    if n != size:
        raise NativeError(f"zstd decompress: {n} bytes, expected {size}")
    return dst.tobytes()


PKWARE_ERRORS = {-1: "input ended", -2: "bad header", -3: "distance too far back", -4: "output full", -5: "bad code"}


def pkware_explode(data: bytes, cap: int, expect: int | None = None) -> bytes:
    src = np.frombuffer(data, np.uint8)
    dst = np.empty(cap, np.uint8)
    n = load().ur_pkware_explode(_ptr(dst), dst.size, _ptr(src), src.size)
    if n < 0:
        raise NativeError(f"PKWare explode: {PKWARE_ERRORS.get(n, n)}")
    if expect is not None and n != expect:
        raise NativeError(f"PKWare explode: {n} bytes, expected {expect}")
    return dst[:n].tobytes()


def _shard_check(r: int, what: str) -> int:
    if r < 0:
        b = ctypes.create_string_buffer(512)
        load().ur_shard_last_error(b, len(b))
        raise NativeError(f"{what}: {b.value.decode(errors='replace')}")
    return r


def _buf(data: bytes) -> np.ndarray:
    return np.frombuffer(data, np.uint8) if data else np.zeros(1, np.uint8)


def shard_pack(cols: dict[str, bytes], level: int = 9) -> bytes:
    lib = load()
    names = [k.encode() for k in cols]
    bufs = [_buf(v) for v in cols.values()]
    n = len(names)
    name_arr = (ctypes.c_char_p * max(n, 1))(*names)
    data_arr = (ctypes.c_void_p * max(n, 1))(*[b.ctypes.data for b in bufs])
    size_arr = (ctypes.c_uint64 * max(n, 1))(*[len(v) for v in cols.values()])
    cap = 64 + sum(len(k) + 17 + lib.ur_zstd_bound(len(v)) for k, v in zip(names, cols.values()))
    out = np.empty(cap, np.uint8)
    r = _shard_check(lib.ur_shard_pack(ctypes.cast(name_arr, ctypes.c_void_p), ctypes.cast(data_arr, ctypes.c_void_p),
                                       ctypes.cast(size_arr, ctypes.c_void_p), n, level, _ptr(out), out.size), "shard pack")
    return out[:r].tobytes()


def shard_unpack(blob: bytes) -> dict[str, bytes]:
    lib = load()
    src = _buf(blob)
    h = ctypes.c_void_p()
    _shard_check(lib.ur_shard_unpack_open(_ptr(src), len(blob), ctypes.byref(h)), "shard unpack")
    try:
        out = {}
        name = ctypes.create_string_buffer(256)
        for i in range(_shard_check(lib.ur_shard_unpack_count(h), "shard unpack")):
            size = _shard_check(lib.ur_shard_unpack_col(h, i, name, 256, None, 0), "shard unpack")
            dst = np.empty(max(size, 1), np.uint8)
            _shard_check(lib.ur_shard_unpack_col(h, i, None, 0, _ptr(dst), dst.size), "shard unpack")
            out[name.value.decode()] = dst[:size].tobytes()
        return out
    finally:
        lib.ur_shard_unpack_free(h)


class ShardEncoder:
    def __init__(self, level: int = 9):
        self._lib = load()
        self._h = self._lib.ur_shard_enc_new(level)
        if not self._h:
            raise NativeError("ur_shard_enc_new failed")

    def push(self, self_obs: bytes, opp_obs: bytes) -> None:
        a, b = _buf(self_obs), _buf(opp_obs)
        _shard_check(self._lib.ur_shard_enc_push(self._h, _ptr(a), len(self_obs), _ptr(b), len(opp_obs)), "shard push")

    def finish(self) -> list[tuple[int, int, bytes, bytes]]:
        lib = self._lib
        _shard_check(lib.ur_shard_enc_finish(self._h), "shard finish")
        out = []
        for i in range(lib.ur_shard_enc_bundles(self._h)):
            first, n = ctypes.c_uint32(), ctypes.c_uint32()
            _shard_check(lib.ur_shard_enc_bundle_steps(self._h, i, ctypes.byref(first), ctypes.byref(n)), "shard bundle")
            blobs = []
            for kind in (0, 1):
                size = _shard_check(lib.ur_shard_enc_bundle(self._h, i, kind, None, 0), "shard bundle")
                dst = np.empty(max(size, 1), np.uint8)
                _shard_check(lib.ur_shard_enc_bundle(self._h, i, kind, _ptr(dst), dst.size), "shard bundle")
                blobs.append(dst[:size].tobytes())
            out.append((first.value, n.value, blobs[0], blobs[1]))
        return out

    def close(self) -> None:
        if self._h:
            self._lib.ur_shard_enc_free(self._h)
            self._h = None

    def __del__(self):
        self.close()


def shard_decode_both(grid: bytes, mid: bytes | None) -> list[tuple[bytes, int]]:
    lib = load()
    g = _buf(grid)
    m = _buf(mid) if mid is not None else None
    h = ctypes.c_void_p()
    _shard_check(lib.ur_shard_dec_open(_ptr(g), len(grid), _ptr(m) if m is not None else None, len(mid) if mid is not None else 0,
                                       ctypes.byref(h)), "shard decode")
    try:
        out = []
        for v in (0, 1):
            n = ctypes.c_uint32()
            size = _shard_check(lib.ur_shard_dec_view(h, v, None, 0, ctypes.byref(n)), "shard decode")
            dst = np.empty(max(size, 1), np.uint8)
            _shard_check(lib.ur_shard_dec_view(h, v, _ptr(dst), dst.size, ctypes.byref(n)), "shard decode")
            out.append((dst[:size].tobytes(), n.value))
        return out
    finally:
        lib.ur_shard_dec_free(h)


def shard_decode(grid: bytes, mid: bytes | None, view: int) -> tuple[bytes, int]:
    return shard_decode_both(grid, mid)[view]
