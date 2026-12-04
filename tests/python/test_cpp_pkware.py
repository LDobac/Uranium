import pytest

from uranium import cpp

pytestmark = pytest.mark.skipif(not cpp.lib_path().is_file(), reason=f"C++ library not built: {cpp.lib_path()}")

AIAI = bytes([0x00, 0x04, 0x82, 0x24, 0x25, 0x8F, 0x80, 0x7F])


def _literals(data: bytes, dict_bits: int = 6) -> bytes:
    bits = []
    for b in data:
        bits.append(0)
        bits.extend((b >> i) & 1 for i in range(8))
    bits.append(1)
    bits.extend([0, 0, 0, 0, 0, 0, 0])
    bits.extend([1] * 8)
    while len(bits) % 8:
        bits.append(0)
    out = bytearray([0, dict_bits])
    for i in range(0, len(bits), 8):
        out.append(sum(bit << k for k, bit in enumerate(bits[i:i + 8])))
    return bytes(out)


def test_explode_known_vector_062_r2():
    assert cpp.pkware_explode(AIAI, 64) == b"AIAIAIAIAIAIA"


def test_explode_literal_stream_062_r2():
    data = bytes(range(256)) * 3
    for d in (4, 5, 6):
        assert cpp.pkware_explode(_literals(data, d), len(data)) == data


def test_explode_errors_062_r2():
    with pytest.raises(cpp.NativeError, match="output full"):
        cpp.pkware_explode(AIAI, 12)
    with pytest.raises(cpp.NativeError, match="input ended"):
        cpp.pkware_explode(AIAI[:5], 64)
    with pytest.raises(cpp.NativeError, match="bad header"):
        cpp.pkware_explode(bytes([2, 4]) + AIAI[2:], 64)
    with pytest.raises(cpp.NativeError, match="bad header"):
        cpp.pkware_explode(bytes([0, 7]) + AIAI[2:], 64)
    with pytest.raises(cpp.NativeError, match="distance too far back"):
        cpp.pkware_explode(bytes([0x00, 0x04, 0x83]) + AIAI[3:], 64)
