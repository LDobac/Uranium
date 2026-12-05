import os
import shutil
import sys
import time
from pathlib import Path

ALIGN = 4096
CHUNK = 4 << 20
DENIED_RETRY_SECS = 2.0
_warned = False


def retry_denied(f, *args):
    end = time.monotonic() + DENIED_RETRY_SECS
    while True:
        try:
            return f(*args)
        except PermissionError:
            if sys.platform != "win32" or time.monotonic() >= end:
                raise
            time.sleep(0.05)


def replace(src: Path, dst: Path) -> None:
    retry_denied(os.replace, src, dst)


def rmtree(p: Path) -> None:
    retry_denied(shutil.rmtree, p)


def unlink(p: Path, missing_ok: bool = False) -> None:
    retry_denied(Path(p).unlink, missing_ok)


def sync_file(path: Path) -> None:
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def _warn_fallback(path: Path) -> None:
    global _warned
    if not _warned:
        _warned = True
        from uranium.storage.config import elog

        elog(f"040-R17: warning: uncached read refused for {path} (and possibly later files); reading through the cache")


def _read_cached(path: Path, each) -> int:
    total = 0
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            each(b)
            total += len(b)
    return total


class _Refused(Exception):
    pass


def _read_windows(path: Path, each) -> int:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.ReadFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    k32.ReadFile.restype = wintypes.BOOL
    k32.VirtualAlloc.restype = wintypes.LPVOID
    k32.VirtualAlloc.argtypes = [wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k32.VirtualFree.argtypes = [wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
    if h is None or h == wintypes.HANDLE(-1).value:
        err = ctypes.get_last_error()
        if err == 87:
            raise _Refused()
        raise OSError(0, ctypes.FormatError(err), str(path), err)
    buf = k32.VirtualAlloc(None, CHUNK, 0x3000, 0x04)
    if not buf:
        k32.CloseHandle(h)
        raise MemoryError("VirtualAlloc")
    total = 0
    try:
        n = wintypes.DWORD()
        while True:
            if not k32.ReadFile(h, buf, CHUNK, ctypes.byref(n), None):
                err = ctypes.get_last_error()
                if err == 87 and total == 0:
                    raise _Refused()
                raise OSError(0, ctypes.FormatError(err), str(path), err)
            if n.value == 0:
                return total
            each(ctypes.string_at(buf, n.value))
            total += n.value
            if n.value % ALIGN != 0:
                return total
    finally:
        k32.VirtualFree(buf, 0, 0x8000)
        k32.CloseHandle(h)


def _read_linux(path: Path, each) -> int:
    import errno
    import mmap

    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError as e:
        if e.errno == errno.EINVAL:
            raise _Refused() from None
        raise
    buf = mmap.mmap(-1, CHUNK)
    total = 0
    try:
        while True:
            try:
                n = os.readv(fd, [buf])
            except InterruptedError:
                continue
            except OSError as e:
                if e.errno == errno.EINVAL and total == 0:
                    raise _Refused() from None
                raise
            if n == 0:
                return total
            each(buf[:n])
            total += n
            if n % ALIGN != 0:
                try:
                    probe = os.read(fd, 1)
                except OSError:
                    probe = b""
                if probe:
                    each(probe)
                    total += 1
                    while rest := os.read(fd, CHUNK):
                        each(rest)
                        total += len(rest)
                return total
    finally:
        os.close(fd)
        buf.close()


def read_uncached_with(path: Path, each) -> int:
    path = Path(path)
    try:
        if sys.platform == "win32":
            return _read_windows(path, each)
        if sys.platform.startswith("linux"):
            return _read_linux(path, each)
    except _Refused:
        pass
    _warn_fallback(path)
    return _read_cached(path, each)


def read_uncached(path: Path) -> bytes:
    out = bytearray()
    read_uncached_with(path, out.extend)
    return bytes(out)
