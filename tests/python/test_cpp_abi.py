import hashlib
import sys

import numpy as np
import pytest

from uranium import cpp, proto

pytestmark = pytest.mark.cpp

ZSTD9_DIGEST = "af645bcdaf3c963d13893f25c266ec58de49110dbabbfcf3470d32111ea89372"


def _sample() -> bytes:
    i = np.arange(1 << 16, dtype=np.uint64)
    z = i * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    noise = (z ^ (z >> np.uint64(31))) >> np.uint64(58)
    run = (i // np.uint64(1000)) % np.uint64(256)
    return np.where(i % np.uint64(1000) < np.uint64(300), run, noise).astype(np.uint8).tobytes()


def test_ctypes_call_062_ac1():
    info = cpp.build_info()
    assert info["abi_version"] == cpp.ABI_VERSION
    assert info["zstd_version"] == cpp.ZSTD_VERSION
    assert info["pointer_size"] == 8
    assert info["compiler"] == ("msvc" if sys.platform == "win32" else "gcc")


def test_layout_table_matches_dtypes_062_ac1():
    assert cpp.layout_mismatches() == []
    assert {e["type"] for e in cpp.layouts()} == set(cpp.DTYPES) | set(proto.DTYPES)


def test_layout_check_reports_mismatch_062_ac1():
    shifted = {**cpp.DTYPES, **proto.DTYPES}
    shifted["UrBuildInfo"] = np.dtype(
        [("abi_version", "<u4"), ("zstd_version", "<u4"), ("compiler", "<u4"), ("pointer_size", "<u8")], align=True
    )
    bad = cpp.layout_mismatches(shifted)
    assert bad == ["UrBuildInfo.compiler_version: missing in Python dtype"]
    shifted["UrBuildInfo"] = np.dtype(
        [("abi_version", "<u4"), ("zstd_version", "<u2"), ("compiler", "<u4"), ("compiler_version", "<u4"), ("pointer_size", "<u8")],
        align=True,
    )
    bad = cpp.layout_mismatches(shifted)
    assert "UrBuildInfo.zstd_version: C++ offset 4 size 4, Python offset 4 size 2" in bad


def test_zstd_roundtrip_checksum_062_r6():
    data = _sample()
    z = cpp.zstd_compress(data, 9)
    assert z[:4] == b"\x28\xb5\x2f\xfd"
    assert z[4] & 0x04
    assert cpp.zstd_decompress(z, len(data)) == data
    assert cpp.zstd_compress(b"", 9) and cpp.zstd_decompress(cpp.zstd_compress(b"", 9), 0) == b""
    broken = bytearray(z)
    broken[-1] ^= 0xFF
    with pytest.raises(cpp.NativeError):
        cpp.zstd_decompress(bytes(broken), len(data))


def test_zstd_level9_same_bytes_all_compilers_062_ac2():
    z = cpp.zstd_compress(_sample(), 9)
    assert z == cpp.zstd_compress(_sample(), 9)
    assert hashlib.sha256(z).hexdigest() == ZSTD9_DIGEST


def test_sha256_matches_hashlib_011_r13():
    for n in (0, 1, 55, 56, 63, 64, 65, 1000, 1 << 17):
        data = _sample()[:n]
        out = np.zeros(32, np.uint8)
        src = np.frombuffer(data, np.uint8)
        cpp.load().ur_sha256(cpp._ptr(src), src.size, cpp._ptr(out))
        assert out.tobytes() == hashlib.sha256(data).digest()
