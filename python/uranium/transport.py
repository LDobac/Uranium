import ctypes

import numpy as np

from uranium import cpp, proto
from uranium.proto import MSG_HELLO, MSG_MAGIC, PROTOCOL_VERSION

BACKEND_OPENBW, BACKEND_REMASTERED = 0, 1
MODE_LOCKSTEP, MODE_REALTIME = 0, 1
MSG_ERRORS = {-1: "short", -2: "magic", -3: "protocol version", -4: "size", -5: "kind", -6: "field", -7: "array"}

OK, TIMEOUT, PEER_GONE, TOO_BIG, IO, ADDR, IN_USE, ARG, VERSION = 0, -1, -2, -3, -4, -5, -6, -7, -8
ERRORS = {TIMEOUT: "timeout", PEER_GONE: "peer gone", TOO_BIG: "too big", IO: "I/O error", ADDR: "bad address", IN_USE: "name in use", ARG: "bad argument",
          VERSION: "shared memory layout mismatch"}


class TransportError(RuntimeError):
    def __init__(self, code: int, what: str):
        super().__init__(f"{what}: {ERRORS.get(code, code)}")
        self.code = code


class ProtocolError(RuntimeError):
    def __init__(self, code: int):
        super().__init__(f"message rejected: {MSG_ERRORS.get(code, code)}")
        self.code = code


def hello(game_id: int, slot: int, backend: int = BACKEND_OPENBW, mode: int = MODE_LOCKSTEP, game_version: str = "1.16.1",
          protocol_version: int = PROTOCOL_VERSION) -> bytes:
    a = np.zeros(1, proto.HELLO)
    a[0]["header"] = (MSG_MAGIC, protocol_version, MSG_HELLO, a.dtype.itemsize)
    a[0]["game_id"], a[0]["backend"], a[0]["mode"], a[0]["slot"] = game_id, backend, mode, slot
    a[0]["game_version"] = game_version.encode()
    return a.tobytes()


def check_hello(msg: bytes) -> dict:
    src = np.frombuffer(msg, np.uint8)
    r = cpp.load().ur_hello_check(cpp._ptr(src), src.size)
    if r != 0:
        raise ProtocolError(r)
    a = np.frombuffer(msg, proto.HELLO)[0]
    return {"game_id": int(a["game_id"]), "slot": int(a["slot"]), "backend": int(a["backend"]), "mode": int(a["mode"]),
            "game_version": a["game_version"].decode()}


def _check(code: int, what: str) -> None:
    if code != OK:
        raise TransportError(code, what)


class Conn:
    def __init__(self, handle: ctypes.c_void_p):
        self._h = handle
        self._buf = np.empty(1 << 16, np.uint8)

    @property
    def is_shm(self) -> bool:
        return bool(cpp.load().ur_conn_is_shm(self._h))

    def send(self, data: bytes, timeout_ms: int = -1) -> None:
        src = np.frombuffer(data, np.uint8)
        _check(cpp.load().ur_send(self._h, cpp._ptr(src), src.size, timeout_ms), "send")

    def recv(self, timeout_ms: int = -1) -> bytes:
        n = ctypes.c_uint32(0)
        lib = cpp.load()
        for _ in range(2):
            r = lib.ur_recv(self._h, cpp._ptr(self._buf), self._buf.size, ctypes.byref(n), timeout_ms)
            if r == TOO_BIG and n.value > self._buf.size:
                self._buf = np.empty(n.value, np.uint8)
                continue
            _check(r, "recv")
            return self._buf[:n.value].tobytes()
        raise TransportError(TOO_BIG, "recv")

    def close(self) -> None:
        if self._h:
            cpp.load().ur_conn_close(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


class Listener:
    def __init__(self, addr: str, ring_bytes: int = 0):
        self._h = None
        h = ctypes.c_void_p()
        _check(cpp.load().ur_listen(addr.encode(), ring_bytes, ctypes.byref(h)), f"listen {addr}")
        self._h = h

    @property
    def addr(self) -> str:
        buf = ctypes.create_string_buffer(256)
        _check(cpp.load().ur_listener_addr(self._h, buf, len(buf)), "listener address")
        return buf.value.decode()

    def accept(self, timeout_ms: int = -1) -> Conn:
        h = ctypes.c_void_p()
        _check(cpp.load().ur_accept(self._h, timeout_ms, ctypes.byref(h)), "accept")
        return Conn(h)

    def close(self) -> None:
        if self._h:
            cpp.load().ur_listener_close(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


def connect(addr: str, timeout_ms: int = -1) -> Conn:
    h = ctypes.c_void_p()
    _check(cpp.load().ur_connect(addr.encode(), timeout_ms, ctypes.byref(h)), f"connect {addr}")
    return Conn(h)
