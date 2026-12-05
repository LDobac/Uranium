from dataclasses import dataclass

from . import chk, cmd, container, header
from .container import Format, ReplayError
from .header import Header, Player

MS_PER_FRAME = 42


@dataclass(frozen=True)
class PlayerStats:
    id: int
    race: int
    cmds: int
    last_cmd_frame: int
    apm: int
    train_build: int


@dataclass
class Replay:
    format: Format
    header: Header
    raw_header: bytes
    blocks: list[cmd.Block]
    map: bytes
    unit_limit: int | None

    def cmds(self):
        for b in self.blocks:
            yield from b.cmds

    def player_stats(self) -> list[PlayerStats]:
        out = []
        for p in self.header.players:
            n = tb = last = 0
            for c in self.cmds():
                if c.player != p.id:
                    continue
                n += 1
                if c.op in (cmd.TRAIN, cmd.BUILD, cmd.UNIT_MORPH):
                    tb += 1
                if c.frame <= self.header.frames:
                    last = c.frame
            mins = last * MS_PER_FRAME / 60000.0
            apm = 0 if last == 0 else int(n / mins + 0.5)
            out.append(PlayerStats(p.id, p.race, n, last, apm, tb))
        return out

    def active_players(self) -> list[tuple[Player, PlayerStats]]:
        return [(p, s) for p, s in zip(self.header.players, self.player_stats()) if p.kind == header.KIND_HUMAN and s.train_build > 0]

    def cmddump(self, rep: str) -> dict:
        return {"rep": rep, "frames": self.header.frames, "players": [{"id": p.id, "race": p.race} for p in self.header.players],
                "cmds": [[c.frame, c.player, c.op, bytes(c.data).hex()] for c in self.cmds()]}

    def _legacy_cmds(self) -> list[cmd.Cmd]:
        ids = {p.id for p in self.header.players}
        return [cmd.to_legacy(c, self.unit_limit) for c in self.cmds() if c.player in ids]

    def to_legacy_file(self) -> bytes:
        ids = {p.id for p in self.header.players}
        blocks = []
        for b in self.blocks:
            kept = []
            for c in b.cmds:
                if c.player not in ids:
                    continue
                c = cmd.to_legacy(c, self.unit_limit)
                kind = cmd.openbw(c.op)
                if kind == cmd.OpenBw.SUPPORTED:
                    kept.append(c)
                elif kind == cmd.OpenBw.UNHANDLED:
                    raise ReplayError(f"review: opcode {c.op:#04x} at frame {c.frame} is not handled by OpenBW")
            if kept:
                blocks.append(cmd.Block(b.frame, tuple(kept)))
        return container.write_legacy(self.raw_header, cmd.encode(blocks), chk.to_legacy(self.map))

    def roundtrip_check(self) -> None:
        back = parse(self.to_legacy_file())
        if back.format != Format.LEGACY:
            raise ReplayError(f"converted file is {back.format}")
        if back.raw_header != self.raw_header:
            raise ReplayError("header changed")
        if back.map != chk.to_legacy(self.map):
            raise ReplayError("map changed")
        want = [c for c in self._legacy_cmds() if cmd.openbw(c.op) == cmd.OpenBw.SUPPORTED]
        got = list(back.cmds())
        if len(got) != len(want):
            raise ReplayError(f"{len(got)} commands after round trip, expected {len(want)}")
        for g, w in zip(got, want):
            if g != w:
                raise ReplayError(f"command differs at frame {w.frame}: {g} vs {w}")


def parse(file: bytes) -> Replay:
    s = container.read(file)
    try:
        blocks = cmd.parse(s.commands)
    except ReplayError as e:
        raise ReplayError(f"commands: {e}") from None
    return Replay(s.format, header.parse(s.header), s.header, blocks, s.map, s.unit_limit)
