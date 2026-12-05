import struct
from dataclasses import dataclass
from enum import Enum

from .container import ReplayError

SELECT = 0x09
SELECT_ADD = 0x0A
SELECT_REMOVE = 0x0B
BUILD = 0x0C
HOTKEY = 0x13
RIGHT_CLICK = 0x14
TARGETED_ORDER = 0x15
TRAIN = 0x1F
CANCEL_TRAIN = 0x20
UNIT_MORPH = 0x23
UNLOAD = 0x29
LEAVE_GAME = 0x57
CHAT = 0x5C
RIGHT_CLICK_121 = 0x60
TARGETED_ORDER_121 = 0x61
UNLOAD_121 = 0x62
SELECT_121 = 0x63
SELECT_ADD_121 = 0x64
SELECT_REMOVE_121 = 0x65

LEGACY_UNIT_LIMIT = 1700

_SIZES = {
    0: (0x05, 0x08, 0x10, 0x11, 0x18, 0x19, 0x1B, 0x1C, 0x1D, 0x27, 0x2A, 0x2E, 0x31, 0x33, 0x34, 0x36, 0x38, 0x39, 0x3C,
        0x54, 0x5A, 0x5B),
    1: (0x0F, 0x1A, 0x1E, 0x21, 0x22, 0x25, 0x26, 0x28, 0x2B, 0x2C, 0x2D, 0x30, 0x32, 0x3A, 0x3B, 0x3D, 0x42, 0x43, 0x55,
        0x57),
    2: (0x0D, 0x13, 0x1F, 0x20, 0x23, 0x29, 0x35, 0x41, 0x44, 0x45),
    4: (0x0E, 0x12, 0x2F, 0x58, 0x5D, 0x62),
    5: (0x3E,),
    6: (0x37,),
    7: (0x0C, 0x3F),
    9: (0x14, 0x56),
    10: (0x15,),
    11: (0x60,),
    12: (0x48, 0x61),
    17: (0x40,),
    81: (0x5C,),
}
FIXED_SIZE = {op: n for n, ops in _SIZES.items() for op in ops}


@dataclass(frozen=True)
class Cmd:
    frame: int
    player: int
    op: int
    data: bytes


@dataclass(frozen=True)
class Block:
    frame: int
    cmds: tuple[Cmd, ...]


def parse(b: bytes) -> list[Block]:
    blocks = []
    pos, n = 0, len(b)
    while pos < n:
        if pos + 5 > n:
            raise ReplayError(f"truncated block header at {pos}")
        frame = struct.unpack_from("<I", b, pos)[0]
        end = pos + 5 + b[pos + 4]
        if end > n:
            raise ReplayError(f"block at {pos} runs past the end")
        pos += 5
        cmds = []
        while pos < end:
            if pos + 2 > end:
                raise ReplayError(f"truncated command at frame {frame}")
            player, op = b[pos], b[pos + 1]
            pos += 2
            if 0x09 <= op <= 0x0B:
                size = 1 + 2 * (b[pos] if pos < n else 0)
            elif 0x63 <= op <= 0x65:
                size = 1 + 4 * (b[pos] if pos < n else 0)
            elif op in (0x06, 0x07):
                if pos + 4 > end:
                    raise ReplayError(f"truncated save/load at frame {frame}")
                size = 4 + struct.unpack_from("<I", b, pos)[0]
            elif op in FIXED_SIZE:
                size = FIXED_SIZE[op]
            else:
                raise ReplayError(f"unknown opcode {op:#04x} at frame {frame}")
            if pos + size > end:
                raise ReplayError(f"opcode {op:#04x} at frame {frame} runs past its block")
            cmds.append(Cmd(frame, player, op, bytes(b[pos:pos + size])))
            pos += size
        blocks.append(Block(frame, tuple(cmds)))
    return blocks


class OpenBw(Enum):
    SUPPORTED = "supported"
    DROP_NO_EFFECT = "drop"
    UNHANDLED = "unhandled"


def _in(op: int, *ranges) -> bool:
    return any(lo <= op <= hi for lo, hi in ranges)


def openbw(op: int) -> OpenBw:
    if _in(op, (0x09, 0x0E), (0x12, 0x15), (0x18, 0x1C), (0x1E, 0x23), (0x25, 0x36), (0x57, 0x58), (0x5A, 0x5A), (0x5C, 0x5C)):
        return OpenBw.SUPPORTED
    if _in(op, (0x05, 0x08), (0x0F, 0x11), (0x37, 0x45), (0x48, 0x48), (0x54, 0x56), (0x5B, 0x5B), (0x5D, 0x5D)):
        return OpenBw.DROP_NO_EFFECT
    return OpenBw.UNHANDLED


def encode(blocks: list[Block]) -> bytes:
    out = bytearray()
    for blk in blocks:
        body = b"".join(bytes([c.player, c.op]) + c.data for c in blk.cmds)
        if len(body) > 255:
            raise ReplayError(f"block at frame {blk.frame} is {len(body)} bytes")
        out += struct.pack("<IB", blk.frame, len(body)) + body
    return bytes(out)


def map_tag(full: int, unit_limit: int | None) -> int:
    if full in (0, 0xFFFF):
        return full
    limit = max(unit_limit if unit_limit is not None else LEGACY_UNIT_LIMIT, LEGACY_UNIT_LIMIT)
    bits = 13 if limit > LEGACY_UNIT_LIMIT else 11
    index, recycle = full & ((1 << bits) - 1), full >> bits
    shift = limit - LEGACY_UNIT_LIMIT
    legacy = index - shift if index >= shift else index
    if legacy > LEGACY_UNIT_LIMIT:
        raise ReplayError(f"unit index {index} outside the 1.16.1 range (limit {limit})")
    return legacy | (recycle & 0x1F) << 11


def to_legacy(c: Cmd, unit_limit: int | None) -> Cmd:
    d = c.data

    def tag(a: int, padded: bool) -> bytes:
        full = struct.unpack_from("<H", d, a)[0] | (struct.unpack_from("<H", d, a + 2)[0] << 16 if padded else 0)
        return struct.pack("<H", map_tag(full, unit_limit))

    if SELECT_121 <= c.op <= SELECT_REMOVE_121 or SELECT <= c.op <= SELECT_REMOVE:
        padded = c.op >= SELECT_121
        stride = 4 if padded else 2
        data = bytes([d[0]]) + b"".join(tag(1 + stride * i, padded) for i in range(d[0]))
        op = c.op - SELECT_121 + SELECT if padded else c.op
    elif c.op in (RIGHT_CLICK_121, TARGETED_ORDER_121):
        data = d[:4] + tag(4, True) + d[8:]
        op = RIGHT_CLICK if c.op == RIGHT_CLICK_121 else TARGETED_ORDER
    elif c.op in (RIGHT_CLICK, TARGETED_ORDER):
        data, op = d[:4] + tag(4, False) + d[6:], c.op
    elif c.op == UNLOAD_121:
        data, op = tag(0, True), UNLOAD
    elif c.op in (UNLOAD, CANCEL_TRAIN):
        data, op = tag(0, False), c.op
    else:
        return c
    return Cmd(c.frame, c.player, op, data)
