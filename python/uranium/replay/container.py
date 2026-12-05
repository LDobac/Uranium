import struct
import zlib
from dataclasses import dataclass
from enum import Enum

from uranium import cpp

HEADER_SIZE = 0x279
ID_LEGACY = 0x53526572
ID_121 = 0x53526573
CHUNK = 8192
LMTS = int.from_bytes(b"LMTS", "little")


class Format(Enum):
    LEGACY = "legacy"
    MODERN = "modern"
    MODERN_121 = "modern121"


class ReplayError(ValueError):
    pass


@dataclass
class Sections:
    format: Format
    header: bytes
    commands: bytes
    map: bytes
    unit_limit: int | None


def detect(file: bytes) -> Format:
    if len(file) < 30:
        raise ReplayError(f"file too short ({len(file)} bytes)")
    if file[12] == ord("s"):
        return Format.MODERN_121
    return Format.MODERN if file[28] == 0x78 else Format.LEGACY


def _is_zlib(d: bytes) -> bool:
    return len(d) > 4 and d[0] == 0x78 and ((d[0] << 8) | d[1]) % 31 == 0


def _inflate(d: bytes, what: str) -> bytes:
    try:
        return zlib.decompress(d)
    except zlib.error as e:
        raise ReplayError(f"{what}: {e}") from None


def explode(data: bytes, expect: int, what: str) -> bytes:
    try:
        out = cpp.pkware_explode(data, expect + CHUNK)
    except cpp.NativeError as e:
        raise ReplayError(f"{what}: {e}") from None
    return out[:expect]


class _Reader:
    def __init__(self, b: bytes, fmt: Format):
        self.b, self.pos, self.format = b, 0, fmt

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.b):
            raise ReplayError(f"truncated at {self.pos} (+{n})")
        s = self.b[self.pos:self.pos + n]
        self.pos += n
        return s

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def section(self, size: int, what: str) -> bytes:
        if size == 0:
            return b""
        crc = self.u32()
        count = self.u32()
        out = bytearray()
        for _ in range(count):
            n = self.u32()
            expect = min(size - len(out), CHUNK)
            data = self.take(n)
            if n == expect:
                out += data
            elif self.format == Format.LEGACY:
                out += explode(data, expect, f"{what}: implode chunk")
            elif _is_zlib(data):
                out += _inflate(data, f"{what}: zlib chunk")
            else:
                out += data
        if len(out) != size:
            raise ReplayError(f"{what}: section inflated to {len(out)} bytes, expected {size}")
        if crc32(bytes(out)) != crc:
            raise ReplayError(f"{what}: section checksum mismatch")
        return bytes(out)

    def section_any(self) -> bytes:
        self.u32()
        count = self.u32()
        out = bytearray()
        for _ in range(count):
            data = self.take(self.u32())
            out += _inflate(data, "zlib chunk") if _is_zlib(data) else data
        return bytes(out)

    def modern_unit_limit(self) -> int | None:
        try:
            self.section_any()
            while self.pos + 8 <= len(self.b):
                sid, raw = self.u32(), self.u32()
                start = self.pos
                if sid == LMTS:
                    d = self.section_any()
                    return struct.unpack_from("<I", d, 0x0C)[0] if len(d) >= 0x10 else None
                self.pos = start + raw
        except ReplayError:
            return None
        return None


def read(file: bytes) -> Sections:
    fmt = detect(file)
    r = _Reader(file, fmt)
    rid = struct.unpack("<I", r.section(4, "id"))[0]
    if rid not in (ID_LEGACY, ID_121):
        raise ReplayError(f"not a replay (id {rid:#x})")
    if fmt == Format.MODERN_121:
        r.u32()
    header = r.section(HEADER_SIZE, "header section")
    cmd_len = struct.unpack("<I", r.section(4, "commands length"))[0]
    commands = r.section(cmd_len, "commands section")
    map_len = struct.unpack("<I", r.section(4, "map length"))[0]
    chk = r.section(map_len, "map section")
    unit_limit = None if fmt == Format.LEGACY else r.modern_unit_limit()
    return Sections(fmt, header, commands, chk, unit_limit)


def crc32(data: bytes) -> int:
    return zlib.crc32(data) ^ 0xFFFFFFFF


def _put_section(out: bytearray, data: bytes) -> None:
    if not data:
        return
    out += struct.pack("<II", crc32(data), -(-len(data) // CHUNK))
    for i in range(0, len(data), CHUNK):
        c = data[i:i + CHUNK]
        out += struct.pack("<I", len(c)) + c


def write_legacy(header: bytes, commands: bytes, chk: bytes) -> bytes:
    out = bytearray()
    for d in (struct.pack("<I", ID_LEGACY), header, struct.pack("<I", len(commands)), commands, struct.pack("<I", len(chk)), chk):
        _put_section(out, d)
    return bytes(out)
