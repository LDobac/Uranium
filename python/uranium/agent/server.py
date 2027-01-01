import ctypes
import hashlib
import json
from dataclasses import dataclass, field
from functools import cache
from typing import Callable, Protocol

import numpy as np

from uranium import cpp
from uranium import decisions
from uranium.agent import sessionlog
from uranium.agent.recorder import Recorder
from uranium.fsutil import settle_tail
from uranium.transport import TransportError

EV_START, EV_FRAME, EV_END, EV_GONE = 1, 2, 3, 4
MSG_INFO, MSG_FRAME, MSG_PRIV, MSG_END, MSG_HELLO = 0, 1, 2, 3, 4
ERR_SESSION, ERR_STATE, ERR_EMPTY, ERR_CLOSED, ERR_KICKED = -20, -21, -22, -23, -24
AGENT_ERRORS = {ERR_SESSION: "no such session", ERR_STATE: "wrong session state", ERR_EMPTY: "no message", ERR_CLOSED: "connection closed",
                ERR_KICKED: "closed by server"}
END_REASONS = {0: "Elimination", 1: "Surrender", 2: "TimeLimitDraw", 3: "AgentTimeout", 4: "Aborted"}
RACES = {0: "Zerg", 1: "Terran", 2: "Protoss", 6: "Random", 7: "None", 8: "Unknown"}
NEUTRAL_PLAYER = 11
HIDDEN_RACES = ("Random", "Unknown")
PLAY_RACES = ("Terran", "Protoss", "Zerg")
END_STATS = ("game_frames", "observations", "game_time_ms", "agent_wait_ms", "serialize_us_p99")
EVENT = cpp.DTYPES["UrAgentEvent"]
STATS = cpp.DTYPES["UrAgentStats"]


class AgentError(RuntimeError):
    def __init__(self, code: int, what: str):
        super().__init__(f"{what}: {AGENT_ERRORS.get(code, code)}")
        self.code = code


@cache
def _lib() -> ctypes.CDLL:
    lib = cpp.load()
    u32, i32, u64, i64, vp = ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int64, ctypes.c_void_p
    sigs = {
        "ur_agent_server_new": (i32, [ctypes.POINTER(vp)]),
        "ur_agent_listen": (i32, [vp, ctypes.c_char_p, u64, ctypes.c_char_p, u64]),
        "ur_agent_poll": (i32, [vp, vp, u32, u32, i32, i32]),
        "ur_agent_msg": (i64, [vp, u64, u32, vp, u64]),
        "ur_agent_reply": (i32, [vp, u64, vp, u64, i32]),
        "ur_agent_release": (i32, [vp, u64]),
        "ur_agent_kick": (i32, [vp, u64]),
        "ur_agent_stats": (None, [vp, vp]),
        "ur_agent_server_free": (None, [vp]),
    }
    for name, (res, args) in sigs.items():
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
    return lib


def _check(code: int, what: str) -> None:
    if code == 0:
        return
    if code <= ERR_SESSION:
        raise AgentError(code, what)
    raise TransportError(code, what)


class Server:
    def __init__(self):
        self._h = None
        h = ctypes.c_void_p()
        _check(_lib().ur_agent_server_new(ctypes.byref(h)), "agent server")
        self._h = h
        self._buf = np.empty(1 << 16, np.uint8)

    def listen(self, addr: str, ring_bytes: int = 0) -> str:
        buf = ctypes.create_string_buffer(256)
        _check(_lib().ur_agent_listen(self._h, addr.encode(), ring_bytes, buf, len(buf)), f"listen {addr}")
        return buf.value.decode()

    def poll(self, cap: int = 256, min_frames: int = 1, wait_ms: int = 0, timeout_ms: int = -1) -> np.ndarray:
        ev = np.zeros(cap, EVENT)
        n = _lib().ur_agent_poll(self._h, cpp._ptr(ev), cap, min_frames, wait_ms, timeout_ms)
        _check(min(n, 0), "poll")
        return ev[:n]

    def msg(self, session: int, which: int) -> bytes:
        lib = _lib()
        for _ in range(2):
            n = lib.ur_agent_msg(self._h, session, which, cpp._ptr(self._buf), self._buf.size)
            _check(min(n, 0), "message")
            if n <= self._buf.size:
                return self._buf[:n].tobytes()
            self._buf = np.empty(n, np.uint8)
        raise AgentError(ERR_STATE, "message")

    def reply(self, session: int, act: bytes, timeout_ms: int = 60000) -> None:
        src = np.frombuffer(act, np.uint8)
        _check(_lib().ur_agent_reply(self._h, session, cpp._ptr(src), src.size, timeout_ms), "reply")

    def kick(self, session: int) -> None:
        _check(_lib().ur_agent_kick(self._h, session), "kick")

    def release(self, session: int) -> None:
        _check(_lib().ur_agent_release(self._h, session), "release")

    def stats(self) -> dict:
        a = np.zeros(1, STATS)
        _lib().ur_agent_stats(self._h, cpp._ptr(a))
        return {k: int(a[0][k]) for k in STATS.names}

    def close(self) -> None:
        if self._h:
            _lib().ur_agent_server_free(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


def name_index(name: str) -> int | None:
    if name.startswith("uranium-p"):
        rest = name[len("uranium-p"):]
        return int(rest) if rest.isdigit() else None
    if name.startswith("p") and "-" in name:
        i = name[1:].split("-", 1)[0]
        return int(i) if i.isdigit() else None
    return None


def player_index(info: bytes, slot: int) -> int:
    from uranium import proto

    _, _, a = proto.decode(info)
    me = [p for p in a["players"] if p["is_self"]]
    i = name_index(bytes(me[0]["name"]).split(b"\0", 1)[0].decode("utf-8", "replace")) if me else None
    return slot if i is None else i


@dataclass
class Game:
    session: int
    game_id: int
    slot: int
    mode: int
    info: bytes
    player_index: int = 0
    spec: object = None


@dataclass
class Frame:
    game: Game
    frame: int
    msg: bytes
    priv: bytes | None


def _race(players) -> str | None:
    return RACES.get(int(players[0]["race"]), str(int(players[0]["race"]))) if len(players) else None


def lobby_races(info: bytes) -> tuple[int, str | None]:
    from uranium import proto

    _, body, a = proto.decode(info)
    ps = a["players"]
    return int(body["self_player"]), _race(ps[ps["is_enemy"] != 0])


def revealed_race(raw_frame: bytes, me: int) -> str | None:
    from uranium import proto, tables

    _, _, a = proto.decode(raw_frame)
    units = tables.units()
    for u in a["units"]:
        if int(u["owner"]) in (me, NEUTRAL_PLAYER):
            continue
        t = units.get(int(u["type"]))
        if t is not None and t["race"] in PLAY_RACES:
            return t["race"]
    return None


@dataclass
class Result:
    game_id: int
    slot: int
    ended: bool
    end: bytes | None = None
    error: int = 0
    frames: int = 0
    digest: str = ""
    player_index: int | None = None
    started: bool = True
    extra: dict = field(default_factory=dict)
    info: bytes | None = None
    enemy_race: str | None = None
    metrics: dict | None = None

    def _map(self) -> dict:
        from uranium import maps, proto

        if self.info is None:
            return {"map": None, "map_hash": None, "self_race": None, "enemy_race": self.enemy_race, "enemy_race_lobby": None}
        _, _, a = proto.decode(self.info)
        h, name = maps.game_map(self.info)
        ps = a["players"]
        lobby = _race(ps[ps["is_enemy"] != 0])
        return {"map": name, "map_hash": h, "self_race": _race(ps[ps["is_self"] != 0]), "enemy_race": self.enemy_race or lobby,
                "enemy_race_lobby": lobby}

    def record(self) -> dict:
        from uranium import proto

        winner, reason, end_frame, stats = None, "Disconnected" if self.started else "Rejected", None, None
        if self.end is not None:
            _, b, _ = proto.decode(self.end)
            w = int(b["winner"])
            winner = w if w >= 0 else None
            reason = END_REASONS.get(int(b["reason"]), str(int(b["reason"])))
            end_frame = int(b["frame"])
            if b["has_stats"]:
                stats = {k: b[k].item() for k in END_STATS}
        won = None if winner is None else winner == self.slot
        return {"game_id": self.game_id, "slot": self.slot, "player_index": self.slot if self.player_index is None else self.player_index,
                **self._map(), "winner": winner, "won": won, "reason": reason, "end_frame": end_frame, "observations": self.frames,
                "error": self.error, "frame_digest": self.digest, "stats": stats, **self.extra}


def final_frame(result: Result | None) -> bytes | None:
    from uranium import proto

    if result is None or result.end is None:
        return None
    _, _, a = proto.decode(result.end)
    return a["final_frame"].tobytes() or None


class Policy(Protocol):
    def start(self, game: Game) -> None: ...

    def act(self, batch: list[Frame]) -> list[bytes | None]: ...

    def end(self, game: Game, result: Result) -> dict | None: ...


@dataclass
class Serve:
    server: Server
    policy: Policy
    batch: int = 256
    min_frames: int = 1
    wait_ms: int = 0
    digest: bool = False
    results: str | None = None
    games: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    hashes: dict = field(default_factory=dict)
    failed: dict = field(default_factory=dict)
    kicked: set = field(default_factory=set)
    hidden: dict = field(default_factory=dict)
    revealed: dict = field(default_factory=dict)
    record: bool = True
    recorder: Recorder = field(default_factory=Recorder)

    def __post_init__(self):
        if self.results is not None:
            settle_tail(self.results)

    def _start(self, e) -> None:
        s = int(e["session"])
        info = self.server.msg(s, MSG_INFO)
        g = Game(s, int(e["game_id"]), int(e["slot"]), int(e["mode"]), info, player_index(info, int(e["slot"])))
        self.games[s] = g
        self.counts[s] = 0
        me, lobby = lobby_races(info)
        if lobby in HIDDEN_RACES:
            self.hidden[s] = me
        if self.digest:
            self.hashes[s] = hashlib.sha256(g.info)
        try:
            self.policy.start(g)
        except Exception as ex:
            self.failed[s] = (f"{type(ex).__name__}: {ex}", getattr(ex, "rejected", False))
            self.server.kick(s)
            return
        if self.record:
            metrics = getattr(self.policy, "wants_metrics", None)
            self.recorder.start(s, g.game_id, g.slot, me, info, metrics is not None and metrics(g))

    def _finish(self, e) -> Result:
        s, kind = int(e["session"]), int(e["kind"])
        g = self.games.pop(s, None)
        end = self.server.msg(s, MSG_END) if kind == EV_END else None
        h = self.hashes.pop(s, None)
        r = Result(int(e["game_id"]), int(e["slot"]), kind == EV_END, end, int(e["error"]), self.counts.pop(s, 0),
                   h.hexdigest() if h is not None else "", g.player_index if g is not None else None, started=g is not None,
                   info=g.info if g is not None else None, enemy_race=self.revealed.pop(s, None))
        self.hidden.pop(s, None)
        self.kicked.discard(s)
        failed = self.failed.pop(s, None)
        log, lines, blob = {}, [], None
        if g is not None and failed is None:
            if self.record:
                log, lines, r.metrics = self.recorder.finish(s, final_frame(r))
            r.extra = {**(self.policy.end(g, r) or {}), **log}
            blob = r.extra.pop(decisions.BLOB_KEY, None)
        if failed is not None:
            r.extra = {"start_error": failed[0]}
            r.started = not failed[1]
        rec = r.record()
        keep = getattr(self.policy, "finished", None)
        if keep is not None:
            keep(r.game_id, rec, lines, blob)
        if self.results is not None:
            with open(self.results, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            sessionlog.append_details(self.results, lines)
        self.server.release(s)
        return r

    def step(self, timeout_ms: int = -1) -> list[Result]:
        events = self.server.poll(self.batch, self.min_frames, self.wait_ms, timeout_ms)
        ending = {int(e["session"]) for e in events if int(e["kind"]) in (EV_END, EV_GONE)}
        frames, late, acts = [], [], []
        for e in events:
            s, kind = int(e["session"]), int(e["kind"])
            if kind == EV_START:
                self._start(e)
            elif kind == EV_FRAME:
                if s in ending and s in self.games and s not in self.failed:
                    late.append((s, self.server.msg(s, MSG_FRAME), None))
                if s in ending or s in self.failed or s in self.kicked or s not in self.games:
                    continue
                priv = self.server.msg(s, MSG_PRIV) if e["has_priv"] else None
                msg = self.server.msg(s, MSG_FRAME)
                if s in self.hashes:
                    self.hashes[s].update(msg)
                if s in self.hidden:
                    r = revealed_race(msg, self.hidden[s])
                    if r is not None:
                        self.revealed[s] = r
                        del self.hidden[s]
                frames.append(Frame(self.games[s], int(e["frame"]), msg, priv))
        if frames:
            acts = self.policy.act(frames)
            for f, a in zip(frames, acts, strict=True):
                if a is None:
                    self.kicked.add(f.game.session)
                    self.server.kick(f.game.session)
                    continue
                self.counts[f.game.session] += 1
                try:
                    self.server.reply(f.game.session, a)
                except (AgentError, TransportError):
                    pass
        if self.record and (frames or late):
            self.recorder.frames([(f.game.session, f.msg, a) for f, a in zip(frames, acts)] + late)
        return [self._finish(e) for e in events if int(e["kind"]) in (EV_END, EV_GONE)]

    def close(self) -> None:
        self.recorder.close()

    def run(self, games: int | None = None, stop: Callable[[], bool] | None = None, idle_ms: int = 500) -> list[Result]:
        out = []
        while games is None or sum(r.started for r in out) < games:
            if stop is not None and stop():
                break
            out += self.step(idle_ms)
        return out

