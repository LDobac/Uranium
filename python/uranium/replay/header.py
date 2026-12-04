import struct
from dataclasses import dataclass, field

RACE_ZERG = 0
RACE_TERRAN = 1
RACE_PROTOSS = 2
RACE_RANDOM = 6
KIND_HUMAN = 2


@dataclass(frozen=True)
class Player:
    index: int
    slot: int
    id: int
    kind: int
    race: int
    team: int
    name: bytes = field(repr=False)


@dataclass(frozen=True)
class Header:
    frames: int
    map_width: int
    map_height: int
    game_type: int
    map_name: str
    players: tuple[Player, ...]

    def humans(self) -> list[Player]:
        return [p for p in self.players if p.kind == KIND_HUMAN]


def _cstr(b: bytes) -> bytes:
    i = b.find(b"\0")
    return b if i < 0 else b[:i]


def _cp949(b: bytes) -> str | None:
    try:
        return b.decode("cp949")
    except UnicodeDecodeError:
        return None


def decode_title(b: bytes) -> str:
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError as e:
        if e.reason == "unexpected end of data" and e.start > 0:
            return b[:e.start].decode("utf-8")
    s = _cp949(b)
    if s is None and b:
        s = _cp949(b[:-1])
    return s if s is not None else b.decode("utf-8", errors="replace")


def parse(h: bytes) -> Header:
    players = []
    for i in range(12):
        p = h[0xA1 + i * 36:0xA1 + (i + 1) * 36]
        name = _cstr(p[11:36])
        if not name:
            continue
        players.append(Player(i, struct.unpack_from("<H", p, 0)[0], p[4], p[8], p[9], p[10], name))
    return Header(
        frames=struct.unpack_from("<I", h, 1)[0],
        map_width=struct.unpack_from("<H", h, 0x34)[0],
        map_height=struct.unpack_from("<H", h, 0x36)[0],
        game_type=struct.unpack_from("<H", h, 0x3C)[0],
        map_name=decode_title(_cstr(h[0x61:0x61 + 26])),
        players=tuple(players),
    )
