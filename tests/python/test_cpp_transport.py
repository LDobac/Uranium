import itertools
import os
import random
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from uranium import cpp, proto
from uranium import transport as tr

pytestmark = pytest.mark.cpp

_names = itertools.count()


def _addr(kind: str) -> str:
    return "127.0.0.1:0" if kind == "tcp" else f"t{os.getpid()}_{next(_names)}"


def _pair(kind: str, ring_bytes: int = 0):
    lst = tr.Listener(_addr(kind), ring_bytes)
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("c", lst.accept(5000)))
    t.start()
    client = tr.connect(lst.addr, 5000)
    t.join()
    return lst, client, box["c"]


def test_header_constants_match_cpp_010_r1():
    a = np.zeros(1, proto.HEADER)
    cpp.load().ur_msg_header_init(cpp._ptr(a), tr.MSG_HELLO, proto.HELLO.itemsize)
    h = np.frombuffer(tr.hello(1, 0), proto.HELLO)[0]["header"]
    assert a[0].tobytes() == h.tobytes()
    assert tuple(a[0]) == (tr.MSG_MAGIC, tr.PROTOCOL_VERSION, tr.MSG_HELLO, proto.HELLO.itemsize)


def test_hello_check_and_version_reject_010_ac2():
    assert tr.check_hello(tr.hello(77, 1, game_version="1.16.1")) == {
        "game_id": 77, "slot": 1, "backend": tr.BACKEND_OPENBW, "mode": tr.MODE_LOCKSTEP, "game_version": "1.16.1"}
    with pytest.raises(tr.ProtocolError, match="protocol version"):
        tr.check_hello(tr.hello(1, 0, protocol_version=5))
    with pytest.raises(tr.ProtocolError, match="size"):
        tr.check_hello(tr.hello(1, 0) + b"\0")
    bad = bytearray(tr.hello(1, 0))
    bad[0] ^= 1
    with pytest.raises(tr.ProtocolError, match="magic"):
        tr.check_hello(bytes(bad))
    with pytest.raises(tr.ProtocolError, match="field"):
        tr.check_hello(tr.hello(1, 0, mode=2))
    with pytest.raises(tr.ProtocolError, match="field"):
        tr.check_hello(tr.hello(1, 0, game_version="x" * 32))
    with pytest.raises(tr.ProtocolError, match="short"):
        tr.check_hello(b"\0" * 8)


@pytest.mark.parametrize("kind", ["tcp", "shm"])
def test_round_trip_both_directions_010_r1(kind):
    lst, a, b = _pair(kind)
    with lst, a, b:
        assert a.is_shm == (kind == "shm") and b.is_shm == (kind == "shm")
        rng = random.Random(1)
        msgs = [b"", b"x", rng.randbytes(65537), rng.randbytes(3 << 20)] + [rng.randbytes(rng.randrange(0, 5000)) for _ in range(200)]
        t = threading.Thread(target=lambda: [a.send(m, 5000) for m in msgs])
        t.start()
        got = [b.recv(5000) for _ in msgs]
        t.join()
        assert got == msgs
        b.send(b"reply", 1000)
        assert a.recv(1000) == b"reply"


def test_same_bytes_tcp_and_shm_010_ac10():
    msg = tr.hello(5, 1) + bytes(range(256)) * 10
    out = []
    for kind in ("tcp", "shm"):
        lst, a, b = _pair(kind)
        with lst, a, b:
            a.send(msg, 1000)
            out.append(b.recv(1000))
    assert out[0] == out[1] == msg


def test_shm_ring_wraps_many_times_062_r11():
    lst, a, b = _pair("shm", ring_bytes=64 << 10)
    with lst, a, b:
        rng = random.Random(7)
        msgs = [rng.randbytes(rng.randrange(0, 30000)) for _ in range(3000)]
        t = threading.Thread(target=lambda: [a.send(m, 5000) for m in msgs])
        t.start()
        for m in msgs:
            assert b.recv(5000) == m
        t.join()
        with pytest.raises(tr.TransportError, match="too big"):
            a.send(b"\0" * (64 << 10), 100)


@pytest.mark.parametrize("kind", ["tcp", "shm"])
def test_timeout_and_peer_close_062_r11(kind):
    lst, a, b = _pair(kind)
    with lst:
        t0 = time.monotonic()
        with pytest.raises(tr.TransportError) as e:
            b.recv(120)
        assert e.value.code == tr.TIMEOUT and time.monotonic() - t0 >= 0.1
        a.send(b"last", 1000)
        a.close()
        assert b.recv(2000) == b"last"
        with pytest.raises(tr.TransportError) as e:
            b.recv(2000)
        assert e.value.code == tr.PEER_GONE
        b.close()


CHILD = """
import sys, time
from uranium import transport as tr
c = tr.connect(sys.argv[1], 5000)
c.send(b"hi", 1000)
time.sleep(60)
"""


@pytest.mark.parametrize("kind", ["tcp", "shm"])
def test_dead_peer_detected_062_r11(kind):
    lst = tr.Listener(_addr(kind))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-c", CHILD, lst.addr], env=env)
    try:
        c = lst.accept(20000)
        assert c.recv(5000) == b"hi"
        p.kill()
        p.wait()
        t0 = time.monotonic()
        with pytest.raises(tr.TransportError) as e:
            c.recv(5000)
        assert e.value.code == tr.PEER_GONE and time.monotonic() - t0 < 2
        c.close()
    finally:
        if p.poll() is None:
            p.kill()
        lst.close()


def test_shm_name_in_use_and_stale_listener_062_r11():
    name = _addr("shm")
    lst = tr.Listener(name)
    with pytest.raises(tr.TransportError, match="name in use"):
        tr.Listener(name)
    lst.close()
    tr.Listener(name).close()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    code = "import sys,time; from uranium import transport as tr; l = tr.Listener(sys.argv[1]); print('up', flush=True); time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-c", code, name], env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "up"
        p.kill()
        p.wait()
        end = time.monotonic() + 5
        while True:
            try:
                tr.Listener(name).close()
                break
            except tr.TransportError as e:
                if e.code != tr.IN_USE or time.monotonic() > end:
                    raise
                time.sleep(0.05)
    finally:
        if p.poll() is None:
            p.kill()
    with pytest.raises(tr.TransportError, match="bad address"):
        tr.Listener("bad.name")


def test_shm_two_clients_one_listener_001_r6():
    lst = tr.Listener(_addr("shm"))
    with lst:
        c1, c2 = tr.connect(lst.addr, 2000), tr.connect(lst.addr, 2000)
        s1, s2 = lst.accept(2000), lst.accept(2000)
        c1.send(b"one", 1000)
        c2.send(b"two", 1000)
        got = {s1.recv(1000), s2.recv(1000)}
        assert got == {b"one", b"two"}
        for c in (c1, c2, s1, s2):
            c.close()
        with pytest.raises(tr.TransportError) as e:
            lst.accept(100)
        assert e.value.code == tr.TIMEOUT


def test_connect_without_listener_times_out_062_r11():
    with pytest.raises(tr.TransportError) as e:
        tr.connect(_addr("shm"), 150)
    assert e.value.code == tr.TIMEOUT


def test_shm_send_waits_for_accept_010_r1_062_r11():
    with tr.Listener(_addr("shm")) as listener, tr.connect(listener.addr, 1000) as client:
        with pytest.raises(tr.TransportError) as e:
            client.send(b"before accept", 50)
        assert e.value.code == tr.TIMEOUT
        with listener.accept(1000) as server:
            client.send(b"after accept", 1000)
            client.close()
            assert server.recv(1000) == b"after accept"
            with pytest.raises(tr.TransportError) as e:
                server.recv(1000)
            assert e.value.code == tr.PEER_GONE


def _send_result(conn, data, timeout_ms=-1):
    box = {}

    def run():
        try:
            conn.send(data, timeout_ms)
            box["rc"] = tr.OK
        except tr.TransportError as e:
            box["rc"] = e.code

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


def _recv_result(conn, timeout_ms=-1):
    box = {}

    def run():
        try:
            conn.recv(timeout_ms)
            box["rc"] = tr.OK
        except tr.TransportError as e:
            box["rc"] = e.code

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


@pytest.mark.parametrize("operation", ["send", "recv"])
def test_shm_listener_close_before_accept_ends_send_010_r1(operation):
    listener = tr.Listener(_addr("shm"))
    with tr.connect(listener.addr, 1000) as client:
        t, box = _send_result(client, b"pending") if operation == "send" else _recv_result(client)
        time.sleep(0.1)
        assert t.is_alive()
        listener.close()
        t.join(2)
        assert not t.is_alive() and box["rc"] == tr.PEER_GONE
        with pytest.raises(tr.TransportError) as e:
            client.send(b"after close", -1)
        assert e.value.code == tr.PEER_GONE


def test_shm_listener_restart_same_name_010_r1():
    name = _addr("shm")
    first = tr.Listener(name)
    old = tr.connect(name, 1000)
    first.close()
    with old, tr.Listener(name) as second:
        start = time.monotonic()
        with pytest.raises(tr.TransportError) as e:
            old.send(b"old", 5000)
        assert e.value.code == tr.PEER_GONE and time.monotonic() - start < 1
        with tr.connect(name, 1000) as client:
            t, box = _send_result(client, b"new", 5000)
            with second.accept(1000) as server:
                assert server.recv(1000) == b"new"
            t.join(2)
            assert box["rc"] == tr.OK


def test_shm_closed_unaccepted_requests_free_slots_010_r1():
    with tr.Listener(_addr("shm")) as listener:
        for _ in range(100):
            with tr.connect(listener.addr, 200) as c:
                with pytest.raises(tr.TransportError) as e:
                    c.send(b"x", 1)
                assert e.value.code == tr.TIMEOUT
        with tr.connect(listener.addr, 200) as c, listener.accept(1000) as server:
            c.send(b"last", 1000)
            assert server.recv(1000) == b"last"
            with pytest.raises(tr.TransportError) as e:
                listener.accept(50)
            assert e.value.code == tr.TIMEOUT


def test_shm_accept_wakes_waiting_send_010_r1():
    with tr.Listener(_addr("shm")) as listener:
        for i in range(20):
            with tr.connect(listener.addr, 1000) as client:
                t, box = _send_result(client, b"m%d" % i, 5000)
                time.sleep(0.01 * (i % 4))
                with listener.accept(1000) as server:
                    assert server.recv(2000) == b"m%d" % i
                t.join(2)
                assert box["rc"] == tr.OK


def test_shm_connect_racing_listener_close_never_hangs_010_r1():
    for i in range(40):
        name = _addr("shm")
        listener = tr.Listener(name)
        out = []

        def connect_and_send():
            try:
                c = tr.connect(name, 300)
            except tr.TransportError as e:
                out.append(("connect", e.code))
                return
            with c:
                try:
                    c.send(b"x", -1)
                    out.append(("send", tr.OK))
                except tr.TransportError as e:
                    out.append(("send", e.code))

        t = threading.Thread(target=connect_and_send, daemon=True)
        t.start()
        time.sleep(0.001 * (i % 5))
        listener.close()
        t.join(3)
        assert not t.is_alive()
        assert out[0] in (("connect", tr.TIMEOUT), ("connect", tr.PEER_GONE), ("send", tr.PEER_GONE))


def _accept_race(clients, per_client):
    listener = tr.Listener(_addr("shm"))
    got, errors, lock, stop = [], [], threading.Lock(), threading.Event()

    def handle(conn):
        with conn:
            try:
                m = conn.recv(5000)
                with lock:
                    got.append(m)
            except tr.TransportError as e:
                with lock:
                    errors.append(("server", e.code))

    def acceptor():
        while not stop.is_set():
            try:
                c = listener.accept(100)
            except tr.TransportError:
                continue
            threading.Thread(target=handle, args=(c,), daemon=True).start()

    def client(k):
        for i in range(per_client):
            try:
                with tr.connect(listener.addr, 5000) as c:
                    c.send(b"%d-%d" % (k, i), 5000)
            except tr.TransportError as e:
                with lock:
                    errors.append(("client", e.code))

    a = threading.Thread(target=acceptor, daemon=True)
    a.start()
    threads = [threading.Thread(target=client, args=(k,)) for k in range(clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    end = time.monotonic() + 10
    while len(got) + len(errors) < clients * per_client and time.monotonic() < end:
        time.sleep(0.05)
    stop.set()
    a.join()
    listener.close()
    want = sorted(b"%d-%d" % (k, i) for k in range(clients) for i in range(per_client))
    return {"errors": errors, "missing": len(set(want) - set(got)), "duplicates": len(got) - len(set(got))}


def test_shm_concurrent_connects_all_accepted_010_r1():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(__file__)] + sys.path))
    code = "import sys; from test_cpp_transport import _accept_race; print(_accept_race(16, 300))"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "{'errors': [], 'missing': 0, 'duplicates': 0}"


_LISTEN_SIZE = 192 + 64 * 128


def _shm_view(name, size, create):
    import mmap

    if sys.platform == "win32":
        return mmap.mmap(-1, size, tagname=f"Local\\uranium.{name}")
    path = f"/dev/shm/uranium.{name}"
    fd = os.open(path, (os.O_CREAT | os.O_EXCL | os.O_RDWR) if create else os.O_RDWR, 0o600)
    try:
        if create:
            os.ftruncate(fd, size)
        return mmap.mmap(fd, size)
    finally:
        os.close(fd)


def _fake_old_listener(name):
    import struct

    view = _shm_view(name, _LISTEN_SIZE, True)
    struct.pack_into("<IIQII", view, 0, 0x4E54534C, 1, 1 << 20, os.getpid(), 0)
    events = []
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateEventW.restype = ctypes.c_void_p
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        events = [k32.CreateEventW(None, False, False, f"Local\\uranium.{name}.e{i}") for i in range(2)]
        assert all(events)

    def close():
        for e in events:
            k32.CloseHandle(e)
        view.close()
        if sys.platform != "win32":
            os.unlink(f"/dev/shm/uranium.{name}")

    return close


def test_shm_connect_to_old_layout_listener_fails_fast_010_r1():
    name = _addr("shm")
    close = _fake_old_listener(name)
    try:
        start = time.monotonic()
        with pytest.raises(tr.TransportError) as e:
            tr.connect(name, 5000)
        assert e.value.code == tr.VERSION and time.monotonic() - start < 1
    finally:
        close()


def test_shm_old_layout_request_is_released_010_r1():
    import struct

    with tr.Listener(_addr("shm")) as listener:
        view = _shm_view(listener.addr, _LISTEN_SIZE, False)
        try:
            struct.pack_into("<I", view, 192 + 4, os.getpid())
            view[192 + 8:192 + 8 + 9] = b"oldclient"
            struct.pack_into("<I", view, 192, 1)
            with pytest.raises(tr.TransportError) as e:
                listener.accept(100)
            assert e.value.code == tr.TIMEOUT
            assert struct.unpack_from("<I", view, 192)[0] == 0
        finally:
            view.close()


def test_tcp_wire_is_zstd_shm_is_plain_062_r11():
    import socket
    import struct

    msg = tr.hello(9, 1) + bytes(range(256)) * 40
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    box = {}

    def serve():
        s, _ = srv.accept()
        hdr = s.recv(4, socket.MSG_WAITALL)
        n = struct.unpack("<I", hdr)[0]
        box["frame"] = s.recv(n, socket.MSG_WAITALL)
        z = cpp.zstd_compress(b"reply" * 10, 3)
        s.sendall(struct.pack("<I", len(z)) + z)
        s.sendall(struct.pack("<I", 5) + b"plain")
        box["sock"] = s

    t = threading.Thread(target=serve)
    t.start()
    c = tr.connect(f"127.0.0.1:{port}", 2000)
    c.send(msg, 1000)
    t.join()
    frame = box["frame"]
    assert frame[:4] == b"\x28\xb5\x2f\xfd" and len(frame) < len(msg) // 4
    assert cpp.zstd_decompress(frame, len(msg)) == msg
    assert c.recv(1000) == b"reply" * 10
    with pytest.raises(tr.TransportError) as e:
        c.recv(1000)
    assert e.value.code == tr.IO
    c.close()
    box["sock"].close()
    srv.close()
