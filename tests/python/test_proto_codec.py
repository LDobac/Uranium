import re
from pathlib import Path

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
    msg = bytearray(proto.encode(proto.MSG_RAW_FRAME, None, {"units": units, "visibility": np.ones(5, np.uint8),
                                                             "killed_counts": np.ones(234, np.uint16)}))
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
    bad = bytearray(msg)
    bad[off + 12] = 1
    assert _check(bytes(bad)) == -7
    with pytest.raises(proto.MessageError, match="bad array units"):
        proto.decode(bytes(bad))


def test_bits_pack_little_endian_010_r1():
    bits = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1], np.uint8)
    packed = proto.pack_bits(bits)
    assert packed.tolist() == [1, 6]
    assert proto.unpack_bits(packed, 11).tolist() == bits.tolist()


def _frame_units(rows: list[dict]) -> np.ndarray:
    u = np.zeros(len(rows), proto.UNIT)
    for name in proto.UNIT_ID_FIELDS:
        u[name] = proto.ID_NONE
    u["build_type"] = proto.UNIT_TYPE_NONE
    u["build_queue"] = proto.UNIT_TYPE_NONE
    u["rally_x"] = u["rally_y"] = proto.POS_NONE
    for i, r in enumerate(rows):
        for k, v in r.items():
            u[i][k] = v
    return u


def test_view_rules_on_new_fields_048_r5_011_r5():
    effects = np.zeros(1, proto.EFFECT)
    effects["source"], effects["target"] = 1, proto.ID_NONE
    ok = {"units": _frame_units([{"id": 1, "owner": 0, "target": 2, "rally_x": 5, "rally_y": 6, "build_type": 7},
                                 {"id": 2, "owner": 1, "hatchery": 1}]), "effects": effects}
    assert proto.view_violations(ok, 0) == []
    bad_units = _frame_units([{"id": 1, "owner": 0, "target": 9}, {"id": 2, "owner": 1, "build_type": 7, "rally_x": 3,
                                                                     "flags": proto.FLAG_HALLUCINATION, "remaining_train": 4}])
    bad_units[1]["build_queue"][0] = 7
    effects["target"] = 77
    got = proto.view_violations({"units": bad_units, "effects": effects}, 0)
    assert got == ["unit.target: 1 ids not in the observation", "effect.target: 1 ids not in the observation",
                   "other owner build_type: 1 units", "other owner rally: 1 units", "other owner hallucination: 1 units",
                   "other owner build_queue: 1 units", "other owner remaining_train: 1 units"]


def test_view_rules_hidden_and_vision_011_r5():
    vis = np.zeros(64, np.uint8)
    vis[9] = 1
    creep = np.zeros(64, np.uint8)
    units = _frame_units([
        {"id": 1, "owner": 0, "x": 0, "y": 0},
        {"id": 2, "owner": 1, "x": 40, "y": 40},
        {"id": 3, "owner": 1, "x": 40, "y": 40, "flags": proto.FLAG_CLOAKED | proto.FLAG_DETECTED},
    ])
    fx = np.zeros(1, proto.EFFECT)
    fx["source"] = fx["target"] = proto.ID_NONE
    fx["x"], fx["y"] = 40, 40
    arrays = {"units": units, "effects": fx, "visibility": proto.pack_bits(vis), "creep": proto.pack_bits(creep)}
    assert proto.view_violations(arrays, 0, 8, 8) == []
    units = _frame_units([
        {"id": 2, "owner": 1, "x": 200, "y": 200, "remaining_build": 3, "remaining_research": 2, "nuke_armed": 1,
         "flags": proto.FLAG_BURROWED | proto.FLAG_LOADED},
    ])
    units[0]["loaded_in"] = 9
    fx["x"] = fx["y"] = 200
    creep[0] = 1
    arrays = {"units": units, "effects": fx, "visibility": proto.pack_bits(vis), "creep": proto.pack_bits(creep)}
    got = proto.view_violations(arrays, 0, 8, 8)
    for want in ("unit.loaded_in", "effect off vision", "creep off vision", "other owner loaded:", "other owner remaining_build",
                 "other owner remaining_research", "other owner nuke_armed", "other owner loaded_in", "other owner undetected_hidden",
                 "other owner off_vision"):
        assert any(g.startswith(want) for g in got), want


def test_python_constants_equal_proto_h_010():
    text = (Path(__file__).resolve().parents[2] / "cpp" / "include" / "uranium" / "proto.h").read_text(encoding="utf-8")
    defs = dict(re.findall(r"^#define UR_((?:EV|CMD|ORD|CANCEL)_[A-Z_]+|PROTOCOL_VERSION) (\d+)u$", text, re.M))
    assert len(defs) == 1 + 8 + 9 + 21 + 6
    assert {k: getattr(proto, k) for k in defs} == {k: int(v) for k, v in defs.items()}
