import struct
import zlib
from functools import cache

from .container import ReplayError, explode

SCENARIO_CHK = "staredit\\scenario.chk"
FILE_IMPLODE = 0x00000100
FILE_COMPRESS = 0x00000200
FILE_ENCRYPTED = 0x00010000
FILE_FIX_KEY = 0x00020000
FILE_SINGLE_UNIT = 0x01000000
FILE_EXISTS = 0x80000000
HASH_EMPTY = 0xFFFFFFFF
M32 = 0xFFFFFFFF


@cache
def crypt_table() -> tuple[int, ...]:
    t = [0] * 0x500
    seed = 0x00100001
    for i in range(0x100):
        idx = i
        for _ in range(5):
            seed = (seed * 125 + 3) % 0x2AAAAB
            hi = (seed & 0xFFFF) << 16
            seed = (seed * 125 + 3) % 0x2AAAAB
            t[idx] = hi | (seed & 0xFFFF)
            idx += 0x100
    return tuple(t)


def hash_name(name: str, kind: int) -> int:
    t = crypt_table()
    s1, s2 = 0x7FED7FED, 0xEEEEEEEE
    for c in name.encode().upper():
        s1 = t[kind * 0x100 + c] ^ ((s1 + s2) & M32)
        s2 = (c + s1 + s2 + (s2 << 5) + 3) & M32
    return s1


def decrypt(data: bytes, key: int) -> bytes:
    t = crypt_table()
    seed = 0xEEEEEEEE
    n = len(data) // 4
    words = list(struct.unpack_from(f"<{n}I", data))
    for i, w in enumerate(words):
        seed = (seed + t[0x400 + (key & 0xFF)]) & M32
        v = w ^ ((key + seed) & M32)
        key = ((((~key) << 0x15) + 0x11111111) & M32) | (key >> 0x0B)
        seed = (v + seed + (seed << 5) + 3) & M32
        words[i] = v
    return struct.pack(f"<{n}I", *words) + data[4 * n:]


def _u32(b: bytes, at: int) -> int:
    if at + 4 > len(b):
        raise ReplayError("MPQ truncated")
    return struct.unpack_from("<I", b, at)[0]


def _table(archive: bytes, base: int, pos: int, entries: int, key_name: str) -> list[tuple[int, int, int, int]]:
    start, ln = base + pos, entries * 16
    if start + ln > len(archive):
        raise ReplayError(f"{key_name} out of range")
    raw = decrypt(archive[start:start + ln], hash_name(key_name, 3))
    return [struct.unpack_from("<4I", raw, 16 * i) for i in range(entries)]


def _decompress(data: bytes, flags: int, expect: int) -> bytes:
    if len(data) >= expect:
        return data[:expect]
    if flags & FILE_IMPLODE:
        out = explode(data, expect, "MPQ implode")
    else:
        if not data:
            raise ReplayError("empty compressed sector")
        mask, body = data[0], data[1:]
        if mask == 0x02:
            try:
                out = zlib.decompress(body)
            except zlib.error as e:
                raise ReplayError(f"zlib sector: {e}") from None
        elif mask == 0x08:
            out = explode(body, expect, "MPQ implode sector")
        else:
            raise ReplayError(f"unsupported MPQ compression mask {mask:#04x}")
    out = out[:expect]
    if len(out) != expect:
        raise ReplayError(f"sector decompressed to {len(out)} bytes, expected {expect}")
    return out


def read_file(archive: bytes, name: str) -> bytes:
    base = next((i for i in range(0, len(archive) - 3, 512) if archive[i:i + 4] == b"MPQ\x1a"), None)
    if base is None:
        raise ReplayError("no MPQ header")
    h = archive[base:]
    sector = 512 << struct.unpack_from("<H", h, 14)[0]
    hashes = _table(archive, base, _u32(h, 16), _u32(h, 24), "(hash table)")
    blocks = _table(archive, base, _u32(h, 20), _u32(h, 28), "(block table)")
    if not hashes:
        raise ReplayError("empty hash table")
    n1, n2 = hash_name(name, 1), hash_name(name, 2)
    start = hash_name(name, 0) % len(hashes)
    block = None
    for i in range(len(hashes)):
        e = hashes[(start + i) % len(hashes)]
        if e[3] == HASH_EMPTY:
            break
        if e[0] == n1 and e[1] == n2 and e[3] < len(blocks):
            block = blocks[e[3]]
            break
    if block is None:
        raise ReplayError(f"{name} not in archive")
    offset, packed, size, flags = block
    if not flags & FILE_EXISTS:
        raise ReplayError(f"{name}: deleted entry")
    lo = base + offset
    if lo + packed > len(archive):
        raise ReplayError("file data out of range")
    data = archive[lo:lo + packed]
    key = hash_name(name.rsplit("\\", 1)[-1], 3)
    if flags & FILE_FIX_KEY:
        key = ((key + offset) & M32) ^ size
    encrypted = bool(flags & FILE_ENCRYPTED)
    compressed = bool(flags & (FILE_IMPLODE | FILE_COMPRESS))
    if flags & FILE_SINGLE_UNIT:
        d = decrypt(data, key) if encrypted else data
        return _decompress(d, flags, size) if compressed else d[:size]
    count = -(-size // sector)
    if compressed:
        if (count + 1) * 4 > len(data):
            raise ReplayError("sector table out of range")
        t = data[:(count + 1) * 4]
        if encrypted:
            t = decrypt(t, (key - 1) & M32)
        offsets = list(struct.unpack(f"<{count + 1}I", t))
    else:
        offsets = [min(i * sector, size) for i in range(count + 1)]
    out = bytearray()
    for i in range(count):
        if offsets[i] > offsets[i + 1] or offsets[i + 1] > len(data):
            raise ReplayError("sector out of range")
        s = data[offsets[i]:offsets[i + 1]]
        if encrypted:
            s = decrypt(s, (key + i) & M32)
        expect = min(sector, size - i * sector)
        out += _decompress(s, flags, expect) if compressed else s
    return bytes(out)
