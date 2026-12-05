import json
import struct
from dataclasses import dataclass, field

CONTROL_VERSION = 4
MAX_HEADER_BYTES = 1 << 20
MAX_BLOB_BYTES = 256 << 20
MAPS = {"FightingSpirit": "fighting_spirit_1.3.scx", "CircuitBreaker": "circuit_breaker_1.0.scx"}
RACES = ("Terran", "Protoss", "Zerg", "Random")
KINDS = ("bridge", "oss")


class ControlError(ValueError):
    pass


@dataclass
class PlayerSpec:
    race: str
    kind: str
    agent_addr: str = ""
    bot: str = ""
    name: str | None = None

    def to_json(self) -> dict:
        return {"race": self.race, "kind": self.kind, "agent_addr": self.agent_addr, "bot": self.bot, "name": self.name}

    @classmethod
    def from_json(cls, d) -> "PlayerSpec":
        if not isinstance(d, dict):
            raise ControlError("player must be an object")
        p = cls(race=d.get("race", ""), kind=d.get("kind", ""), agent_addr=d.get("agent_addr") or "", bot=d.get("bot") or "", name=d.get("name"))
        if p.race not in RACES:
            raise ControlError(f"race {p.race!r}")
        if p.kind not in KINDS:
            raise ControlError(f"player kind {p.kind!r}")
        if p.kind == "bridge" and not p.agent_addr:
            raise ControlError("bridge player without agent_addr")
        if p.kind == "oss" and not p.bot:
            raise ControlError("oss player without bot")
        if p.name is not None and not isinstance(p.name, str):
            raise ControlError("player name must be a string")
        return p


@dataclass
class GameSpec:
    game_id: int
    map: str
    players: list[PlayerSpec]
    seed: int | None = None
    max_frames: int = 86_400
    privileged: bool = False
    save_replay: bool = False
    wall_timeout_s: int = 1800

    def to_json(self) -> dict:
        return {"game_id": self.game_id, "map": self.map, "players": [p.to_json() for p in self.players], "seed": self.seed,
                "max_frames": self.max_frames, "privileged": self.privileged, "save_replay": self.save_replay, "wall_timeout_s": self.wall_timeout_s}

    @classmethod
    def from_json(cls, d) -> "GameSpec":
        if not isinstance(d, dict):
            raise ControlError("game spec must be an object")
        players = d.get("players")
        if not isinstance(players, list) or len(players) != 2:
            raise ControlError("game spec needs two players")
        s = cls(game_id=_uint(d.get("game_id"), "game_id", 64), map=d.get("map", ""), players=[PlayerSpec.from_json(p) for p in players],
                seed=None if d.get("seed") is None else _uint(d["seed"], "seed", 32), max_frames=_uint(d.get("max_frames", 86_400), "max_frames", 32),
                privileged=bool(d.get("privileged", False)), save_replay=bool(d.get("save_replay", False)),
                wall_timeout_s=_uint(d.get("wall_timeout_s", 1800), "wall_timeout_s", 32))
        if s.map not in MAPS:
            raise ControlError(f"map {s.map!r}")
        return s


@dataclass
class Message:
    kind: str
    body: dict = field(default_factory=dict)
    blob: bytes | None = None


def _uint(v, what: str, bits: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < (1 << bits):
        raise ControlError(f"{what} must be an unsigned {bits}-bit integer")
    return v


def encode(msg: Message) -> bytes:
    head = dict(msg.body)
    head["type"] = msg.kind
    head["blob_len"] = 0 if msg.blob is None else len(msg.blob)
    raw = json.dumps(head, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_HEADER_BYTES:
        raise ControlError(f"header of {len(raw)} bytes exceeds {MAX_HEADER_BYTES}")
    if head["blob_len"] > MAX_BLOB_BYTES:
        raise ControlError(f"blob of {head['blob_len']} bytes exceeds {MAX_BLOB_BYTES}")
    return struct.pack("<I", len(raw)) + raw + (msg.blob or b"")


def _read_exact(read, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = read(n - len(out))
        if not chunk:
            raise EOFError("connection closed")
        out += chunk
    return bytes(out)


def read_message(read) -> Message:
    (n,) = struct.unpack("<I", _read_exact(read, 4))
    if n > MAX_HEADER_BYTES:
        raise ControlError(f"header of {n} bytes exceeds {MAX_HEADER_BYTES}")
    try:
        head = json.loads(_read_exact(read, n))
    except ValueError:
        raise ControlError("header is not JSON") from None
    if not isinstance(head, dict) or not isinstance(head.get("type"), str):
        raise ControlError("header without type")
    blob_len = _uint(head.pop("blob_len", 0), "blob_len", 32)
    if blob_len > MAX_BLOB_BYTES:
        raise ControlError(f"blob of {blob_len} bytes exceeds {MAX_BLOB_BYTES}")
    kind = head.pop("type")
    blob = _read_exact(read, blob_len) if blob_len else None
    return Message(kind, head, blob)


def finished(game_id: int, outcome: str, exit_codes, wall_s: int, reason: str = "", replay: bytes | None = None) -> Message:
    return Message("finished", {"game_id": game_id, "outcome": outcome, "reason": reason, "exit_codes": list(exit_codes), "wall_s": wall_s,
                                "replay": replay is not None}, replay)
