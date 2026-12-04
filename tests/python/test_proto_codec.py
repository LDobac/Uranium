import numpy as np
import pytest

from uranium import cpp, proto

pytestmark = pytest.mark.cpp


def _reencode(msg: bytes) -> bytes:
    src = np.frombuffer(msg, np.uint8)
    out = np.empty(len(msg) + 64, np.uint8)
    n = cpp.load().ur_msg_reencode(cpp._ptr(src), src.size, cpp._ptr(out), out.size)
    assert n >= 0, n
    return out[:n].tobytes()


def _check(msg: bytes) -> int:
    src = np.frombuffer(msg, np.uint8)
    return cpp.load().ur_msg_check(cpp._ptr(src), src.size)


def _random_case(rng: np.random.Generator):
    kind = int(rng.choice(list(proto.SCHEMA)))
    bdt, specs = proto.SCHEMA[kind]
    body = np.frombuffer(rng.bytes(bdt.itemsize), bdt).copy()
    arrays = {}
    for name, rdt in specs:
        n = int(rng.integers(0, 40))
        if rdt.names and rng.random() < 0.2:
            ext = np.dtype({"names": list(rdt.names), "formats": [rdt.fields[k][0] for k in rdt.names],
                            "offsets": [rdt.fields[k][1] for k in rdt.names], "itemsize": rdt.itemsize + 8})
            arrays[name] = np.frombuffer(rng.bytes(n * ext.itemsize), ext).copy()
        else:
            arrays[name] = np.frombuffer(rng.bytes(n * rdt.itemsize), rdt).copy()
    return kind, body, arrays


def test_random_round_trip_cpp_python_010_ac1():
    rng = np.random.default_rng(20261205)
    for _ in range(10000):
        kind, body, arrays = _random_case(rng)
        msg = proto.encode(kind, body, arrays)
        assert _check(msg) == 0
        assert _reencode(msg) == msg
        k2, b2, a2 = proto.decode(msg)
        assert k2 == kind
        for name in body.dtype.names:
            if name != "header" and name not in arrays:
                assert b2[name].tobytes() == body[0][name].tobytes(), name
        for name, a in arrays.items():
            assert a2[name].tobytes() == a.tobytes(), name


def test_check_rejects_bad_arrays_010_r1():
    units = np.zeros(3, proto.UNIT)
    msg = bytearray(proto.encode(proto.MSG_RAW_FRAME, None, {"units": units, "visibility": np.ones(5, np.uint8)}))
    assert _check(bytes(msg)) == 0
    off = proto.RAW_FRAME.fields["units"][1]
    bad = bytearray(msg)
    bad[off:off + 4] = (proto.RAW_FRAME.itemsize + 4).to_bytes(4, "little")
    assert _check(bytes(bad)) == -7
    bad = bytearray(msg)
    bad[off + 4:off + 8] = (1000).to_bytes(4, "little")
    assert _check(bytes(bad)) == -7
    bad = bytearray(msg)
    bad[off + 8:off + 12] = (proto.UNIT.itemsize - 4).to_bytes(4, "little")
    assert _check(bytes(bad)) == -7
    assert _check(bytes(msg[:-1])) == -4
    with pytest.raises(proto.MessageError):
        proto.decode(bytes(msg[:-1]))


def test_bits_pack_little_endian_010_r1():
    bits = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1], np.uint8)
    packed = proto.pack_bits(bits)
    assert packed.tolist() == [1, 6]
    assert proto.unpack_bits(packed, 11).tolist() == bits.tolist()
