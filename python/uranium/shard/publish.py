import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from . import DATA_FILES, INDEX, ShardError
from .verify import BUNDLE_FILES, verified_files

CHUNK = 1 << 20
RETRIES = 3


def _sha_cached(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def _sha_uncached_windows(p: Path) -> str:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                                wintypes.HANDLE]
    k32.ReadFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    k32.VirtualAlloc.restype = wintypes.LPVOID
    k32.VirtualAlloc.argtypes = [wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k32.VirtualFree.argtypes = [wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.CreateFileW(str(p), 0x80000000, 1, None, 3, 0x20000000, None)
    if h == wintypes.HANDLE(-1).value:
        return _sha_cached(p)
    buf = k32.VirtualAlloc(None, CHUNK, 0x3000, 0x04)
    out = hashlib.sha256()
    try:
        n = wintypes.DWORD()
        while True:
            if not k32.ReadFile(h, buf, CHUNK, ctypes.byref(n), None):
                raise ShardError(f"{p}: uncached read failed ({ctypes.get_last_error()})")
            if n.value == 0:
                break
            out.update(ctypes.string_at(buf, n.value))
    finally:
        k32.VirtualFree(buf, 0, 0x8000)
        k32.CloseHandle(h)
    return out.hexdigest()


def _sha_uncached_linux(p: Path) -> str:
    fd = os.open(p, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    try:
        fd = os.open(p, os.O_RDONLY | os.O_DIRECT)
    except OSError:
        return _sha_cached(p)
    import mmap

    buf = mmap.mmap(-1, CHUNK)
    out = hashlib.sha256()
    try:
        while True:
            try:
                n = os.readv(fd, [buf])
            except OSError:
                os.close(fd)
                fd = -1
                return _sha_cached(p)
            if n == 0:
                break
            out.update(buf[:n])
    finally:
        if fd >= 0:
            os.close(fd)
        buf.close()
    return out.hexdigest()


def sha_from_server(p: Path) -> str:
    return _sha_uncached_windows(p) if sys.platform == "win32" else _sha_uncached_linux(p)


def publish_file(src: Path, dst: Path, want: str) -> str:
    if dst.is_file() and sha_from_server(dst) == want:
        return want
    tmp = dst.with_name(dst.name + ".tmp")
    for _ in range(RETRIES):
        with open(src, "rb") as a, open(tmp, "wb") as b:
            shutil.copyfileobj(a, b, CHUNK)
            b.flush()
            os.fsync(b.fileno())
        if sha_from_server(tmp) == want:
            os.replace(tmp, dst)
            return want
        tmp.unlink(missing_ok=True)
    raise ShardError(f"040-R17: {dst} differs after {RETRIES} copies")


PUBLISH_RECORD = "publish.json"


def publish(local: Path, shared: Path, remove_local: bool = True, record: dict | None = None,
            work: Path | None = None) -> dict[str, str]:
    verified = verified_files(local, BUNDLE_FILES, 1, work)
    shared.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in DATA_FILES:
        out[name] = publish_file(local / name, shared / name, verified[name].sha256)
    if record is not None:
        (local / PUBLISH_RECORD).write_text(json.dumps(record, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        out[PUBLISH_RECORD] = publish_file(local / PUBLISH_RECORD, shared / PUBLISH_RECORD, _sha_cached(local / PUBLISH_RECORD))
    out[INDEX] = publish_file(local / INDEX, shared / INDEX, verified[INDEX].sha256)
    if remove_local:
        shutil.rmtree(local)
    return out
