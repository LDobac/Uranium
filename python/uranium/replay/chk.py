import struct

from .container import ReplayError

VERSIONS = {64: 63, 206: 205}


def sections(m: bytes) -> list[tuple[bytes | None, bytes]]:
    out = []
    p = 0
    while p < len(m):
        if p + 8 > len(m):
            out.append((None, m[p:]))
            break
        name = m[p:p + 4]
        n = struct.unpack_from("<i", m, p + 4)[0]
        if n < 0 or p + 8 + n > len(m):
            out.append((None, m[p:]))
            break
        out.append((name, m[p + 8:p + 8 + n]))
        p += 8 + n
    return out


def _strx_to_str(b: bytes) -> bytes:
    if len(b) < 4:
        raise ReplayError(f"STRx section of {len(b)} bytes")
    count = struct.unpack_from("<I", b, 0)[0]
    table_end = 4 + 4 * count
    if count > 0xFFFF or table_end > len(b):
        raise ReplayError(f"STRx with {count} strings does not fit")

    def string_at(i: int) -> bytes:
        off = struct.unpack_from("<I", b, 4 + 4 * i)[0]
        if off < table_end or off >= len(b):
            return b""
        s = b[off:]
        z = s.find(b"\0")
        return s if z < 0 else s[:z]

    header = 2 + 2 * count
    data = bytearray(b"\0")
    offsets = []
    seen: dict[bytes, int] = {}
    for i in range(count):
        s = string_at(i)
        if not s:
            rel = 0
        elif s in seen:
            rel = seen[s]
        else:
            rel = seen[s] = len(data)
            data += s + b"\0"
        offsets.append(header + rel)
    if header + len(data) > 0x10000 or any(o > 0xFFFF for o in offsets):
        raise ReplayError(f"STRx strings ({header + len(data)} bytes) do not fit a u16 STR")
    return struct.pack("<H", count) + b"".join(struct.pack("<H", o) for o in offsets) + bytes(data)


def _put(name: bytes, body: bytes) -> bytes:
    return name + struct.pack("<i", len(body)) + body


def to_legacy(m: bytes) -> bytes:
    secs = sections(m)
    has_strx = any(n == b"STRx" for n, _ in secs)
    has_new_ver = any(n == b"VER " and len(s) >= 2 and struct.unpack_from("<H", s)[0] in VERSIONS for n, s in secs)
    if not has_strx and not has_new_ver:
        return m
    out = bytearray()
    for n, s in secs:
        if n is None:
            out += s
        elif n == b"VER " and len(s) >= 2:
            v = struct.unpack_from("<H", s)[0]
            out += _put(n, struct.pack("<H", VERSIONS.get(v, v)) + s[2:])
        elif n == b"STRx":
            out += _put(b"STR ", _strx_to_str(s))
        elif n == b"STR " and has_strx:
            continue
        else:
            out += _put(n, s)
    return bytes(out)
