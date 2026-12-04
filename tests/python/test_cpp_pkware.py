import random

import pytest

from uranium import cpp

pytestmark = pytest.mark.cpp

AIAI = bytes([0x00, 0x04, 0x82, 0x24, 0x25, 0x8F, 0x80, 0x7F])

LIT_PACKED = [
    11, 124, 8, 7, 28, 7, 188, 13, 76, 4, 10, 8, 12, 10, 12, 10, 8, 23, 8, 9, 7, 6, 7, 8, 7, 6, 55, 8, 23, 24, 12, 11,
    7, 9, 11, 12, 6, 7, 22, 5, 7, 24, 6, 11, 9, 6, 7, 22, 7, 11, 38, 7, 9, 8, 25, 11, 8, 11, 9, 12, 8, 12, 5, 38,
    5, 38, 5, 11, 7, 5, 6, 21, 6, 10, 53, 8, 7, 24, 10, 27, 44, 253, 253, 253, 252, 252, 252, 13, 12, 45, 12, 45, 12, 61,
    12, 45, 44, 173]
LEN_PACKED = [2, 35, 36, 53, 38, 23]
DIST_PACKED = [2, 20, 53, 230, 247, 151, 248]
LEN_BASE = [3, 2, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 40, 72, 136, 264]
LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8]


def _codes(packed: list[int]) -> list[tuple[int, int]]:
    lens = [b & 15 for b in packed for _ in range((b >> 4) + 1)]
    out = [(0, 0)] * len(lens)
    code = 0
    for ln in range(1, 14):
        for s, l in enumerate(lens):
            if l == ln:
                out[s] = (code, ln)
                code += 1
        code <<= 1
    return out


LIT, LEN, DIST = _codes(LIT_PACKED), _codes(LEN_PACKED), _codes(DIST_PACKED)


class _Bits:
    def __init__(self):
        self.bits: list[int] = []

    def value(self, v: int, n: int):
        self.bits.extend((v >> i) & 1 for i in range(n))

    def code(self, c: tuple[int, int]):
        v, n = c
        self.bits.extend(((v >> i) & 1) ^ 1 for i in range(n - 1, -1, -1))

    def bytes(self) -> bytes:
        b = self.bits + [0] * (-len(self.bits) % 8)
        return bytes(sum(b[i + k] << k for k in range(8)) for i in range(0, len(b), 8))


def encode(tokens: list, coded: bool, dict_bits: int) -> bytes:
    w = _Bits()
    for t in tokens:
        if isinstance(t, int):
            w.value(0, 1)
            if coded:
                w.code(LIT[t])
            else:
                w.value(t, 8)
            continue
        n, dist = t
        sym = max(s for s in range(16) if LEN_BASE[s] <= n and (s != 0 or n >= 3) and n < LEN_BASE[s] + (1 << LEN_EXTRA[s]))
        w.value(1, 1)
        w.code(LEN[sym])
        w.value(n - LEN_BASE[sym], LEN_EXTRA[sym])
        db = 2 if n == 2 else dict_bits
        w.code(DIST[(dist - 1) >> db])
        w.value((dist - 1) & ((1 << db) - 1), db)
    w.value(1, 1)
    w.code(LEN[15])
    w.value(255, 8)
    return bytes([int(coded), dict_bits]) + w.bytes()


def expand(tokens: list) -> bytes:
    out = bytearray()
    for t in tokens:
        if isinstance(t, int):
            out.append(t)
        else:
            n, dist = t
            for _ in range(n):
                out.append(out[-dist])
    return bytes(out)


def random_tokens(rng: random.Random, dict_bits: int, count: int) -> list:
    tokens: list = [rng.randrange(256) for _ in range(4)]
    size = 4
    for _ in range(count):
        if rng.random() < 0.4:
            tokens.append(rng.randrange(256))
            size += 1
            continue
        n = rng.choice([2, 3, 9, 10, 17, 135, 136, 263, 264, 518, rng.randint(2, 518)])
        max_dist = (64 << 2) if n == 2 else (64 << dict_bits)
        dist = rng.choice([1, min(size, max_dist), rng.randint(1, min(size, max_dist))])
        tokens.append((n, dist))
        size += n
    return tokens


def test_explode_known_vector_062_r2():
    assert cpp.pkware_explode(AIAI, 64) == b"AIAIAIAIAIAIA"
    assert encode([65, 73, (11, 2)], False, 4) == AIAI


@pytest.mark.parametrize("coded", [False, True])
@pytest.mark.parametrize("dict_bits", [4, 5, 6])
def test_explode_matches_python_encoder_062_r2(coded, dict_bits):
    rng = random.Random(dict_bits * 2 + coded)
    for _ in range(20):
        tokens = random_tokens(rng, dict_bits, 300)
        want = expand(tokens)
        z = encode(tokens, coded, dict_bits)
        assert cpp.pkware_explode(z, len(want), expect=len(want)) == want


def test_explode_long_distance_and_length_two_062_r2():
    for d in (4, 5, 6):
        far = 64 << d
        tokens = [i & 0xFF for i in range(far)] + [(518, far), (2, 256), (2, 1), (264, 1)]
        want = expand(tokens)
        assert cpp.pkware_explode(encode(tokens, d == 5, d), len(want), expect=len(want)) == want


def test_explode_cap_boundary_062_r2():
    for tokens in ([1, 2, 3, (300, 3)], [1, 2, (40, 2), 9]):
        want = expand(tokens)
        z = encode(tokens, False, 6)
        assert cpp.pkware_explode(z, len(want)) == want
        with pytest.raises(cpp.NativeError, match="output full"):
            cpp.pkware_explode(z, len(want) - 1)
        with pytest.raises(cpp.NativeError, match="expected"):
            cpp.pkware_explode(z, len(want) + 5, expect=len(want) + 5)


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
        cpp.pkware_explode(encode([1, 2, (5, 3)], False, 4), 64)
