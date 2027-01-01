import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from functools import cache
from typing import Callable

import numpy as np

from uranium import decisions, maps, proto, t0
from uranium.agent.server import Frame, Game, Result
from uranium.agent.sessionlog import DETAIL_KEY

CMD_UNIT = 0
ORDERS = (0, 1, 3, 4)
ORD_HOLD, ORD_STOP = 3, 4
RACE_TERRAN = 1
FPS = 24
RESULTS_KEEP = 4096
BLOB_BYTES_KEEP = 256 << 20
COMBAT_KEYS = ("ops", "rush_combat")


def act_msg(advance_frames: int, cmds: np.ndarray | None = None, pool: np.ndarray | None = None) -> bytes:
    body = np.zeros(1, proto.ACT)
    body[0]["advance_frames"] = advance_frames
    body[0]["valid_until_frame"] = proto.FRAME_NONE
    return proto.encode(proto.MSG_ACT, body, {"cmds": cmds, "unit_pool": pool})


SURRENDER_CHAT = b"gg"


def surrender_msg(chat: bytes = SURRENDER_CHAT) -> bytes:
    body = np.zeros(1, proto.ACT)
    body[0]["advance_frames"] = 1
    body[0]["valid_until_frame"] = proto.FRAME_NONE
    body[0]["surrender"] = 1
    return proto.encode(proto.MSG_ACT, body, {"surrender_chat": np.frombuffer(chat, np.uint8)})


@dataclass(frozen=True)
class ConcedeRule:
    max_supply: int = 4
    hold_s: int = 120
    after_s: int = 180


class Collapse:
    def __init__(self, rule: ConcedeRule):
        self.rule = rule
        self.since: int | None = None

    def step(self, frame: int, supply_used: int) -> bool:
        if frame < self.rule.after_s * FPS or supply_used > 2 * self.rule.max_supply:
            self.since = None
            return False
        if self.since is None:
            self.since = frame
        return frame - self.since >= self.rule.hold_s * FPS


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
    branch: str = ""


def self_race(info: bytes) -> int | None:
    _, _, a = proto.decode(info)
    me = [p for p in a["players"] if p["is_self"]]
    return int(me[0]["race"]) if me else None


def map_hints(game: Game) -> tuple[list, list] | None:
    m = maps.for_session(game.info)
    return None if m.pre is None else (m.pre.base_locs, m.pre.chokes)


def in_seconds(stats: dict | None) -> dict | None:
    if stats is None:
        return None
    out = {}
    for k, v in stats.items():
        if k == "rule_frames":
            out["rules_s"] = {r: None if f is None else f / FPS for r, f in v.items()}
        elif k.endswith("_frame"):
            out[f"{k.removesuffix('_frame')}_s"] = None if v is None else v / FPS
        else:
            out[k] = v
    return out


class T0Policy:
    def __init__(self, build: str = "standard", hints: Callable[[Game], tuple[list, list] | None] | None = map_hints, ops: bool = True):
        self.build = build
        self.hints = hints
        self.ops = ops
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

    def wants_metrics(self, game: Game) -> bool:
        return self.ops and self_race(game.info) == RACE_TERRAN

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
        m = result.metrics if result is not None else None
        if m is not None:
            out["scripted"] = {**{k: v for k, v in m.items() if k not in COMBAT_KEYS}, "react": in_seconds(r), **{k: m[k] for k in COMBAT_KEYS if k in m}}
            if tp is not None:
                out["scripted"]["tp"] = in_seconds(tp)
        bot.close()
        return out


class Unrouted(RuntimeError):
    rejected = True


@cache
def server_git() -> str | None:
    from uranium.provenance import git_commit

    return git_commit()


class Router:
    def __init__(self, policies: dict, default: PolicySpec | None = None, require_route: bool = False, concede: ConcedeRule | None = None):
        self.policies = policies
        self.default = default or PolicySpec()
        self.require_route = require_route
        self.table: dict[tuple[int, int], PolicySpec] = {}
        self.kind: dict[int, str] = {}
        self.lock = threading.Lock()
        self.concede = concede or ConcedeRule()
        self.watch: dict[int, Collapse] = {}
        self.conceded: dict[int, int] = {}
        self.games_conceded: set[int] = set()
        self.live: dict[int, int] = {}
        self.started: dict[int, int] = {}
        self.ended: OrderedDict[int, list[dict]] = OrderedDict()
        self.routed: OrderedDict[int, int] = OrderedDict()
        self.logs: dict = {}
        self.git = server_git()

    def route(self, game_id: int, index: int, spec: PolicySpec) -> None:
        with self.lock:
            self.table[(game_id, index)] = spec
            self.started.pop(game_id, None)
            self.ended.pop(game_id, None)
            self.routed[game_id] = time.time_ns()
            self.routed.move_to_end(game_id)
            while len(self.routed) > RESULTS_KEEP:
                self.routed.popitem(last=False)

    def start(self, game: Game) -> None:
        with self.lock:
            spec = self.table.pop((game.game_id, game.player_index), None)
        if spec is None:
            if self.require_route:
                raise Unrouted(f"no route for game {game.game_id} player {game.player_index}")
            spec = self.default
        game.spec = spec
        self.kind[game.session] = spec.kind
        if spec.branch:
            self._open_log(game, spec)
        try:
            self.policies[spec.kind].start(game)
        except Exception:
            lg = self.logs.pop(game.session, None)
            if lg is not None:
                lg.close()
            raise
        if spec.surrender and spec.kind == "model":
            self.watch[game.session] = Collapse(self.concede)
        with self.lock:
            self.live[game.game_id] = self.live.get(game.game_id, 0) + 1
            self.started[game.game_id] = self.started.get(game.game_id, 0) + 1

    def sessions(self, game_id: int, pop: bool = True) -> int:
        with self.lock:
            return self.started.pop(game_id, 0) if pop else self.started.get(game_id, 0)

    def finished(self, game_id: int, rec: dict, lines: list[str] | None = None, blob: bytes | None = None) -> None:
        with self.lock:
            routed = self.routed.get(game_id)
            if routed is not None:
                rec["routed_ns"] = routed
            row = {**rec, DETAIL_KEY: lines} if lines else rec
            self.ended.setdefault(game_id, []).append({**row, decisions.BLOB_KEY: blob} if blob else row)
            self.ended.move_to_end(game_id)
            while len(self.ended) > RESULTS_KEEP:
                self.ended.popitem(last=False)
            if blob:
                self._drop_blobs()

    def _drop_blobs(self) -> None:
        held = [r for rows in self.ended.values() for r in rows if decisions.BLOB_KEY in r]
        size = sum(len(r[decisions.BLOB_KEY]) for r in held)
        for r in held:
            if size <= BLOB_BYTES_KEEP:
                return
            size -= len(r.pop(decisions.BLOB_KEY))
            print(f"[agent] WARNING: decision record of game {r.get('game_id')} dropped, nobody took its results (048-R6)", file=sys.stderr, flush=True)

    def results(self, game_id: int, pop: bool = True) -> list[dict]:
        with self.lock:
            return list(self.ended.pop(game_id, []) if pop else self.ended.get(game_id, []))

    def _collapsed(self, f: Frame) -> bool:
        s = f.game.session
        if s in self.conceded:
            return False
        c = self.watch.get(s)
        if c is None or f.game.game_id in self.games_conceded:
            return False
        _, body, _ = proto.decode(f.msg)
        frame = int(body["frame"])
        if not c.step(frame, int(body["self_state"]["supply_used"])):
            return False
        self.conceded[s] = frame
        self.games_conceded.add(f.game.game_id)
        return True

    def act(self, batch: list[Frame]) -> list[bytes]:
        out: list[bytes | None] = [None] * len(batch)
        groups: dict[str, list[int]] = {}
        for i, f in enumerate(batch):
            if self._collapsed(f):
                out[i] = surrender_msg()
                continue
            groups.setdefault(self.kind[f.game.session], []).append(i)
        for kind, idx in groups.items():
            for i, a in zip(idx, self.policies[kind].act([batch[i] for i in idx]), strict=True):
                out[i] = a
        if self.logs:
            for f, a in zip(batch, out):
                lg = self.logs.get(f.game.session)
                if lg is not None and a is not None:
                    tr = getattr(self.policies[self.kind[f.game.session]], "trace", None)
                    lg.obs(f.msg, a, tr(f.game.session) if tr is not None else None)
        return out

    def wants_metrics(self, game: Game) -> bool:
        wants = getattr(self.policies[self.kind[game.session]], "wants_metrics", None)
        return wants is not None and wants(game)

    def _open_log(self, game: Game, spec: PolicySpec) -> None:
        import json
        from pathlib import Path

        from uranium.agent.branch import ActLog, act_log_name

        cfg = json.loads(spec.branch)
        if cfg.get("acts"):
            self.logs[game.session] = ActLog(Path(cfg["acts"]) / act_log_name(cfg["game"], cfg.get("attempt", 0), game.player_index))

    def _end_log(self, game: Game, result: Result, kind: str, out: dict) -> None:
        from uranium import feat

        lg = self.logs.pop(game.session, None)
        if lg is None:
            return
        rec = result.record()
        _, info, _ = proto.decode(game.info)
        policy = out.get("policy_version") if kind == "model" else f"t0:{out.get('t0_build', game.spec.build)}"
        lg.end({"decisions": out.get("decisions", lg.decisions) if kind == "model" else None, "end_frame": rec.get("end_frame"),
                "reason": rec.get("reason"), "player": int(info["self_player"]), "players_index": game.player_index, "policy": policy,
                "checkpoint_sha256": out.get("checkpoint_sha256"), "git": self.git, "feature_schema": feat.SCHEMA_VERSION,
                "action_schema": feat.ACTION_SCHEMA_VERSION})

    def end(self, game: Game, result: Result) -> dict:
        kind = self.kind.pop(game.session, None)
        self.watch.pop(game.session, None)
        frame = self.conceded.pop(game.session, None)
        if kind is not None:
            with self.lock:
                left = self.live.get(game.game_id, 0) - 1
                if left > 0:
                    self.live[game.game_id] = left
                else:
                    self.live.pop(game.game_id, None)
                    self.games_conceded.discard(game.game_id)
        out = (self.policies[kind].end(game, result) or {}) if kind is not None else {}
        if kind is not None and game.session in self.logs:
            self._end_log(game, result, kind, out)
        if frame is not None:
            out = {**out, "conceded": {"frame": frame, "rule": "collapse (042-R14)"}}
        return out
