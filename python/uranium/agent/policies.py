import sys
import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np

from uranium import maps, proto, t0
from uranium.agent.server import Frame, Game, Result

CMD_UNIT = 0
ORDERS = (0, 1, 3, 4)
ORD_HOLD, ORD_STOP = 3, 4
RACE_TERRAN = 1


def act_msg(advance_frames: int, cmds: np.ndarray | None = None, pool: np.ndarray | None = None) -> bytes:
    body = np.zeros(1, proto.ACT)
    body[0]["advance_frames"] = advance_frames
    body[0]["valid_until_frame"] = proto.FRAME_NONE
    return proto.encode(proto.MSG_ACT, body, {"cmds": cmds, "unit_pool": pool})


class RandomPolicy:
    def __init__(self, seed: int = 0, advance_frames: int = 8, p_cmd: float = 0.5):
        self.seed = seed
        self.advance_frames = advance_frames
        self.p_cmd = p_cmd
        self.rng: dict[int, np.random.Generator] = {}
        self.me: dict[int, int] = {}

    def start(self, game: Game) -> None:
        _, info, _ = proto.decode(game.info)
        self.me[game.session] = int(info["self_player"])
        spec = game.spec
        seed = spec.seed if spec is not None else self.seed
        self.rng[game.session] = np.random.default_rng([seed, game.game_id, game.player_index])

    def end(self, game: Game, result: Result) -> dict:
        self.rng.pop(game.session, None)
        self.me.pop(game.session, None)
        return {"policy": "random"}

    def _one(self, f: Frame) -> bytes:
        rng = self.rng[f.game.session]
        _, body, a = proto.decode(f.msg)
        units = a["units"]
        own = units[units["owner"] == self.me[f.game.session]]
        if len(own) == 0 or rng.random() >= self.p_cmd:
            return act_msg(self.advance_frames)
        k = int(rng.integers(1, min(12, len(own)) + 1))
        ids = np.sort(rng.choice(own["id"].astype(np.int32), size=k, replace=False))
        cmd = np.zeros(1, proto.CMD)
        order = int(rng.choice(ORDERS))
        cmd[0]["kind"], cmd[0]["order"], cmd[0]["n_units"], cmd[0]["units_offset"] = CMD_UNIT, order, k, 0
        cmd[0]["unit"], cmd[0]["target_unit"] = -1, -1
        if order not in (ORD_HOLD, ORD_STOP):
            cmd[0]["x"] = int(rng.integers(0, int(body["width_tiles"]) * 32))
            cmd[0]["y"] = int(rng.integers(0, int(body["height_tiles"]) * 32))
        return act_msg(self.advance_frames, cmd, ids)

    def act(self, batch: list[Frame]) -> list[bytes]:
        return [self._one(f) for f in batch]


@dataclass
class PolicySpec:
    kind: str = "t0"
    build: str = "standard"
    seed: int = 0
    name: str = ""
    surrender: bool = False
    sampling: str = ""


def self_race(info: bytes) -> int | None:
    _, _, a = proto.decode(info)
    me = [p for p in a["players"] if p["is_self"]]
    return int(me[0]["race"]) if me else None


def map_hints(game: Game) -> tuple[list, list] | None:
    m = maps.for_session(game.info)
    return None if m.pre is None else (m.pre.base_locs, m.pre.chokes)


class T0Policy:
    def __init__(self, build: str = "standard", hints: Callable[[Game], tuple[list, list] | None] | None = map_hints):
        self.build = build
        self.hints = hints
        self.bots: dict[int, t0.T0Bot] = {}
        self.warned: set[str] = set()

    def start(self, game: Game) -> None:
        spec = game.spec
        build = spec.build if spec is not None else self.build
        base_locs, chokes = None, None
        if t0.needs_map_hints(build) and self_race(game.info) == RACE_TERRAN:
            h = self.hints(game) if self.hints is not None else None
            if h is None:
                if build not in self.warned:
                    print(f"[agent] WARNING: no map hints for {build}; the teacher does not expand", file=sys.stderr, flush=True)
                    self.warned.add(build)
            else:
                base_locs, chokes = h
        self.bots[game.session] = t0.T0Bot(game.info, build, base_locs, chokes)

    def act(self, batch: list[Frame]) -> list[bytes]:
        return [self.bots[f.game.session].act(f.msg) for f in batch]

    def end(self, game: Game, result: Result) -> dict:
        bot = self.bots.pop(game.session, None)
        if bot is None:
            return {}
        out = {"policy": "t0", "t0_build": bot.build}
        r, tp = bot.react_stats(), bot.tp_stats()
        if r is not None:
            out["react"] = r
        if tp is not None:
            out["tp"] = tp
        bot.close()
        return out


class Unrouted(RuntimeError):
    rejected = True


class Router:
    def __init__(self, policies: dict, default: PolicySpec | None = None, require_route: bool = False):
        self.policies = policies
        self.default = default or PolicySpec()
        self.require_route = require_route
        self.table: dict[tuple[int, int], PolicySpec] = {}
        self.kind: dict[int, str] = {}
        self.lock = threading.Lock()

    def route(self, game_id: int, index: int, spec: PolicySpec) -> None:
        with self.lock:
            self.table[(game_id, index)] = spec

    def start(self, game: Game) -> None:
        with self.lock:
            spec = self.table.pop((game.game_id, game.player_index), None)
        if spec is None:
            if self.require_route:
                raise Unrouted(f"no route for game {game.game_id} player {game.player_index}")
            spec = self.default
        game.spec = spec
        self.kind[game.session] = spec.kind
        self.policies[spec.kind].start(game)

    def act(self, batch: list[Frame]) -> list[bytes]:
        out: list[bytes | None] = [None] * len(batch)
        groups: dict[str, list[int]] = {}
        for i, f in enumerate(batch):
            groups.setdefault(self.kind[f.game.session], []).append(i)
        for kind, idx in groups.items():
            for i, a in zip(idx, self.policies[kind].act([batch[i] for i in idx]), strict=True):
                out[i] = a
        return out

    def end(self, game: Game, result: Result) -> dict:
        kind = self.kind.pop(game.session, None)
        return self.policies[kind].end(game, result) if kind is not None else {}
