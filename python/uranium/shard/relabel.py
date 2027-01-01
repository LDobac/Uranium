"""Teacher relabel of self/DAgger games (041-R22 ②, 048-R7, 022-R9): replay each .rep in the C++ bridge replay session, run the C++ T0
teacher as a shadow at its 8-frame decision cadence (011-R24) and write the teacher command column per perspective, resumable per game."""

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

from uranium import cpp, fsutil, maps, proto, t0, tables
from uranium import replay as rp
from uranium.replay import cmd as rcmd
from uranium.replay import header as rheader
from uranium.replay.select import MAX_SELECT, Tracker, own_of

from . import FILTER_STREAK, TEACHER_REPEAT, FilterStreak, ReplayFault, ShardError, TransientError
from .build import PlayConfig, cmd_blob, file_tag, slot_of, tree_tag

FORMAT = "relabel-v1"
SHIFT = 0
RECORD_DELAY = 3
REPEAT_WINDOW = 32
TEACHERS = {rheader.RACE_ZERG: "terran_react", rheader.RACE_TERRAN: "terran_tp", rheader.RACE_PROTOSS: "terran_tp"}
TEACHER_RACES = {"terran_react": {rheader.RACE_ZERG}, "terran_tp": {rheader.RACE_TERRAN, rheader.RACE_PROTOSS}}
NO_TYPE = 228
LAST_SLOT = 254
UNMODELED_OP = 0xFF
NONE = -1
NEUTRAL = 11
SOURCE_TAGS = ("python/uranium/shard/relabel.py", "python/uranium/replay", "python/uranium/proto.py", "python/uranium/t0.py",
               "python/uranium/maps.py", "tables", "bridge/openbw/src", "cpp/src", "cpp/include")
DONE = "done.jsonl"
LOG = "log.jsonl"


def le16(v: int) -> bytes:
    return struct.pack("<H", v & 0xFFFF)


@cache
def _ids() -> dict:
    u = tables.units()
    buildings = {i for i, r in u.items() if "Building" in r["flags"]}
    addons = {i for i, r in u.items() if "Addon" in r["flags"]}
    o = {n: tables.order_id(n) for n in ("Move", "Follow", "AttackMove", "Attack1", "TowerAttack", "Patrol", "PlaceBuilding", "PlaceAddon",
                                         "BuildingLand", "RallyPointUnit", "RallyPointTile", "Repair", "Harvest1", "MoveUnload",
                                         "PickupBunker", "PickupTransport")}
    unit = {n: tables.unit_id(n) for n in ("Terran_Bunker", "Terran_Dropship", "Protoss_Shuttle", "Zerg_Overlord", "Terran_Medic",
                                           "Terran_Siege_Tank_Siege_Mode", "Zerg_Cocoon", "Zerg_Lurker_Egg", "Zerg_Lurker", "Protoss_Carrier",
                                           "Protoss_Reaver", "Hero_Gantrithor", "Hero_Warbringer")}
    stim = next(t["id"] for t in tables.rows("tech_types") if t["name"] == "Stim_Packs")
    special = {unit[n] for n in ("Protoss_Carrier", "Protoss_Reaver", "Hero_Gantrithor", "Hero_Warbringer")}
    return {"buildings": buildings, "addons": addons, "order": o, "unit": unit, "stim": stim, "tile": {i: (r["tile_width"], r["tile_height"])
                                                                                                     for i, r in u.items()},
            "movers": {i for i, r in u.items() if "AutoAttackAndMove" in r["flags"]},
            "flyers": {i for i, r in u.items() if "Flyer" in r["flags"]},
            "critters": {i for i, r in u.items() if r["name"].startswith("Critter_")},
            "ground": {i for i, r in u.items() if r["ground_weapon"] >= 0} | special,
            "air": {i for i, r in u.items() if r["air_weapon"] >= 0} | {unit["Protoss_Carrier"], unit["Hero_Gantrithor"]},
            "constructing": tables.order_id("ConstructingBuilding")}


FLAG_COMPLETED = 1 << 0
FLAG_SIEGED = 1 << 2
FLAG_LIFTED = 1 << 6


def can_attack_unit(u, t) -> bool:
    ids = _ids()
    air = int(t["type"]) in ids["flyers"] or bool(int(t["flags"]) & FLAG_LIFTED)
    return int(u["type"]) in (ids["air"] if air else ids["ground"])


def can_attack_move(u) -> bool:
    ids = _ids()
    ut = int(u["type"])
    return ut in ids["movers"] and (ut == ids["unit"]["Terran_Medic"] or ut in ids["ground"] or ut in ids["air"])


def bridge_order(c, u, units: dict, me: int):
    k, t = int(c["order"]), int(c["target_unit"])
    ids = _ids()
    if k == proto.ORD_ATTACK and t == NONE and not can_attack_move(u) and int(u["type"]) in ids["movers"]:
        c = c.copy()
        c["order"] = proto.ORD_MOVE
    elif k == proto.ORD_RIGHT_CLICK and t != NONE and t in units:
        v = units[t]
        if int(v["owner"]) not in (me, NEUTRAL) and not can_attack_unit(u, v):
            if int(u["type"]) == ids["unit"]["Terran_Medic"] and can_attack_move(u):
                c = c.copy()
                c["order"], c["target_unit"], c["x"], c["y"] = proto.ORD_ATTACK, NONE, int(v["x"]), int(v["y"])
            elif int(u["type"]) in ids["movers"]:
                c = c.copy()
                c["order"] = proto.ORD_MOVE
    return c


def never_grouped(c) -> bool:
    k = int(c["order"])
    return k in (proto.ORD_LIFT, proto.ORD_LAND, proto.ORD_UNLOAD) or (k == proto.ORD_UNLOAD_ALL and int(c["x"]) == NONE)


def grouped(u, c) -> bool:
    ids = _ids()
    ut, f = int(u["type"]), int(u["flags"])
    if f & proto.FLAG_LOADED or not f & FLAG_COMPLETED or ut in ids["critters"]:
        return False
    k, has_t = int(c["order"]), int(c["target_unit"]) != NONE
    mover = ut in ids["movers"]
    siege = ut == ids["unit"]["Terran_Siege_Tank_Siege_Mode"]
    if k in (proto.ORD_MOVE, proto.ORD_PATROL) or (k == proto.ORD_RIGHT_CLICK and not has_t):
        return mover
    if k == proto.ORD_ATTACK and not has_t:
        return mover or ut in (ids["unit"]["Terran_Siege_Tank_Siege_Mode"], ids["unit"]["Zerg_Cocoon"], ids["unit"]["Zerg_Lurker_Egg"])
    if k == proto.ORD_ATTACK:
        burrowed = bool(f & proto.FLAG_BURROWED)
        return ((mover or siege) and burrowed == (ut == ids["unit"]["Zerg_Lurker"]) and int(u["order"]) != ids["constructing"])
    if k == proto.ORD_RIGHT_CLICK:
        return mover or siege
    return True


def targeted(order: int, x: int, y: int, tag: int, queued: bool) -> tuple[int, bytes]:
    return rcmd.TARGETED_ORDER, le16(x) + le16(y) + le16(tag) + le16(NO_TYPE) + bytes([order, int(queued)])


def right_click(x: int, y: int, tag: int, queued: bool) -> tuple[int, bytes]:
    return rcmd.RIGHT_CLICK, le16(x) + le16(y) + le16(tag) + le16(NO_TYPE) + bytes([int(queued)])


def build_op(order: int, tx: int, ty: int, unit_type: int) -> tuple[int, bytes]:
    return rcmd.BUILD, bytes([order]) + le16(tx) + le16(ty) + le16(unit_type)


def select_op(ids: list[int]) -> tuple[int, bytes]:
    return rcmd.SELECT, bytes([len(ids)]) + b"".join(le16(i) for i in ids)


def building_tile(u) -> tuple[int, int]:
    w, h = _ids()["tile"].get(int(u["type"]), (1, 1))
    x, y = int(u["x"]) - w * 16, int(u["y"]) - h * 16
    return max(x, 0) // 32, max(y, 0) // 32


def unit_order(c, q: bool, u, units: dict) -> tuple[int, bytes] | None:
    ids = _ids()
    o, b = ids["order"], ids["buildings"]
    t = int(c["target_unit"])
    has_t = t != NONE

    def at(i: int) -> tuple[int, int]:
        v = units.get(i)
        return (int(v["x"]), int(v["y"])) if v is not None else (0, 0)

    x, y = int(c["x"]), int(c["y"])
    k = int(c["order"])
    qb = bytes([int(q)])
    if k == proto.ORD_MOVE:
        return targeted(o["Follow"], *at(t), t, q) if has_t else targeted(o["Move"], x, y, 0, q)
    if k == proto.ORD_ATTACK:
        if has_t:
            return targeted(o["TowerAttack"] if int(u["type"]) in b else o["Attack1"], *at(t), t, q)
        return targeted(o["AttackMove"], x, y, 0, q)
    if k == proto.ORD_PATROL:
        return targeted(o["Patrol"], x, y, 0, q)
    if k == proto.ORD_HOLD:
        return 0x2B, qb
    if k == proto.ORD_STOP:
        return 0x1A, qb
    if k == proto.ORD_RIGHT_CLICK:
        return right_click(*at(t), t, q) if has_t else right_click(x, y, 0, q)
    simple = {proto.ORD_SIEGE: (0x26, b"\0"), proto.ORD_UNSIEGE: (0x25, b"\0"), proto.ORD_CLOAK: (0x21, b"\0"), proto.ORD_DECLOAK: (0x22, b"\0"),
              proto.ORD_BURROW: (0x2C, b"\0"), proto.ORD_UNBURROW: (0x2D, b"\0"), proto.ORD_LIFT: (0x2F, b"\0" * 4)}
    if k in simple:
        return simple[k]
    if k == proto.ORD_LAND:
        return build_op(o["BuildingLand"], x, y, int(u["type"]))
    if k == proto.ORD_LOAD:
        un = ids["unit"]
        transports = {un["Terran_Dropship"], un["Protoss_Shuttle"], un["Zerg_Overlord"]}
        ut = int(u["type"])
        if ut == un["Terran_Bunker"]:
            return targeted(o["PickupBunker"], *at(t), t, q)
        if ut in transports:
            return targeted(o["PickupTransport"], *at(t), t, q)
        tv = units.get(t)
        if tv is not None and (int(tv["type"]) == un["Terran_Bunker"] or int(tv["type"]) in transports):
            return right_click(*at(t), t, q)
        return None
    if k == proto.ORD_UNLOAD_ALL:
        if x == NONE:
            if int(u["type"]) == ids["unit"]["Terran_Bunker"]:
                return 0x28, qb
            return targeted(o["MoveUnload"], int(u["x"]), int(u["y"]), 0, q)
        return targeted(o["MoveUnload"], x, y, 0, q)
    if k == proto.ORD_REPAIR:
        return targeted(o["Repair"], *at(t), t, q)
    if k == proto.ORD_GATHER:
        return targeted(o["Harvest1"], *at(t), t, q)
    if k == proto.ORD_RETURN_CARGO:
        return 0x1E, qb
    if k == proto.ORD_UNLOAD:
        return rcmd.UNLOAD, le16(t)
    if k == proto.ORD_USE_TECH and int(c["type"]) == ids["stim"] and not has_t and x == NONE:
        return 0x36, b""
    return UNMODELED_OP, b""


def act_to_replay(act_msg: bytes, units: np.ndarray, me: int) -> list[tuple[tuple[int, bytes], tuple[int, bytes]]]:
    _, _, a = proto.decode(act_msg)
    pool = a["unit_pool"]
    by_id = {int(u["id"]): u for u in units}
    ids = _ids()
    o = ids["order"]

    def own(i: int):
        v = by_id.get(i)
        return v if v is not None and int(v["owner"]) == me else None

    out = []

    def single(i: int, cmd: tuple[int, bytes]) -> None:
        if own(i) is not None:
            out.append((select_op([i]), cmd))

    for c in a["cmds"]:
        kind = int(c["kind"])
        if kind == proto.CMD_UNIT:
            off, n = int(c["units_offset"]), int(c["n_units"])
            groups: dict = {}
            for i in dict.fromkeys(int(i) for i in pool[off:off + n]):
                u = own(i)
                if u is None:
                    continue
                cu = bridge_order(c, u, by_id, me)
                cmd = unit_order(cu, bool(c["queued"]), u, by_id)
                if cmd is None:
                    continue
                if int(u["type"]) in ids["buildings"] or never_grouped(cu):
                    out.append((select_op([i]), cmd))
                elif grouped(u, cu):
                    groups.setdefault(cmd, []).append(i)
            for cmd, g in groups.items():
                for at in range(0, len(g), MAX_SELECT):
                    out.append((select_op(g[at:at + MAX_SELECT]), cmd))
        elif kind == proto.CMD_BUILD:
            ty = int(c["type"])
            single(int(c["unit"]), build_op(o["PlaceAddon"] if ty in ids["addons"] else o["PlaceBuilding"], int(c["x"]), int(c["y"]), ty))
        elif kind == proto.CMD_BUILD_ADDON:
            b = own(int(c["unit"]))
            tx, ty = (0, 0) if b is None else building_tile(b)
            single(int(c["unit"]), build_op(o["PlaceAddon"], tx + 4, ty + 1, int(c["type"])))
        elif kind == proto.CMD_TRAIN:
            single(int(c["unit"]), (rcmd.TRAIN, le16(int(c["type"]))))
        elif kind == proto.CMD_MORPH:
            ty = int(c["type"])
            single(int(c["unit"]), (0x35 if ty in ids["buildings"] else rcmd.UNIT_MORPH, le16(ty)))
        elif kind == proto.CMD_RESEARCH:
            single(int(c["unit"]), (0x30, bytes([int(c["type"]) & 0xFF])))
        elif kind == proto.CMD_UPGRADE:
            single(int(c["unit"]), (0x32, bytes([int(c["type"]) & 0xFF])))
        elif kind == proto.CMD_CANCEL:
            u = own(int(c["unit"]))
            building = u is not None and int(u["type"]) in ids["buildings"]
            ck = int(c["cancel_kind"])
            cmd = {proto.CANCEL_CONSTRUCTION: (0x18, b""), proto.CANCEL_TRAIN: (rcmd.CANCEL_TRAIN, le16(LAST_SLOT)),
                   proto.CANCEL_RESEARCH: (0x31, b""), proto.CANCEL_UPGRADE: (0x33, b""), proto.CANCEL_ADDON: (0x34, b""),
                   proto.CANCEL_MORPH: (0x18, b"") if building else (0x19, b"")}[ck]
            single(int(c["unit"]), cmd)
        elif kind == proto.CMD_SET_RALLY:
            t = int(c["target_unit"])
            if t != NONE:
                v = by_id.get(t)
                xy = (int(v["x"]), int(v["y"])) if v is not None else (0, 0)
                single(int(c["unit"]), targeted(o["RallyPointUnit"], *xy, t, False))
            else:
                single(int(c["unit"]), targeted(o["RallyPointTile"], int(c["x"]), int(c["y"]), 0, False))
    return out


@dataclass
class Decision:
    frame: int
    act: bytes
    units: np.ndarray | None


@dataclass
class ShadowPolicy:
    teacher: str
    decisions: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    me: int = -1
    bot: object = None

    def start(self, game) -> None:
        _, body, _ = proto.decode(game.info)
        self.me = int(body["self_player"])
        base_locs, chokes = None, None
        if t0.needs_map_hints(self.teacher):
            pre = maps.for_session(game.info).pre
            if pre is None:
                raise ShardError(f"no map precompute for the {self.teacher} teacher (map hints, 021-R8)")
            base_locs, chokes = pre.base_locs, pre.chokes
        self.bot = t0.T0Bot(game.info, self.teacher, base_locs, chokes)

    def act(self, batch: list) -> list[bytes]:
        out = []
        for f in batch:
            a = self.bot.act(f.msg)
            _, _, arr = proto.decode(a)
            units = None
            if len(arr["cmds"]):
                _, _, fa = proto.decode(f.msg)
                units = fa["units"].copy()
            self.decisions.append(Decision(int(f.frame), a, units))
            out.append(a)
        return out

    def end(self, game, result) -> dict:
        if self.bot is not None:
            self.stats = {"react": self.bot.react_stats(), "tp": self.bot.tp_stats()}
            self.bot.close()
        return {}


def teacher_commands(decisions: list[Decision], me: int, player: int, record_delay: int = RECORD_DELAY,
                     window: int = REPEAT_WINDOW) -> tuple[Tracker, list[int], int]:
    tracker = Tracker()
    last_kept: dict = {}
    repeats: list[int] = []
    n = 0
    for d in decisions:
        if d.units is None:
            continue
        at = d.frame + record_delay
        own = {int(u["id"]): own_of(u) for u in d.units if int(u["owner"]) == me}
        seen = {int(u["id"]) for u in d.units}
        for sel, cmd in act_to_replay(d.act, d.units, me):
            n += 1
            key = (cmd[0], cmd[1], sel[1])
            k = last_kept.get(key)
            if k is not None and at - k < window:
                repeats.append(at)
                continue
            last_kept[key] = at
            for op, data in (sel, cmd):
                tracker.feed(rcmd.Cmd(at, player, op, data), own, seen)
    return tracker, repeats, n


def teacher_blob(tracker: Tracker, repeats: list[int]) -> bytes:
    cols = cpp.shard_unpack(cmd_blob(tracker.raws))
    cols[TEACHER_REPEAT] = np.asarray(repeats, "<u4").tobytes()
    return cpp.shard_pack(cols, 9)


def read_teacher(blob: bytes) -> tuple[dict[str, bytes], np.ndarray]:
    cols = cpp.shard_unpack(blob)
    return {k: v for k, v in cols.items() if k.startswith("c.")}, np.frombuffer(cols[TEACHER_REPEAT], "<u4")


def shadow_play(rep_file: Path, slot: int, enemy_slot: int, frames: int, work: Path, cfg: PlayConfig, policy, map_hash: str,
                shift: int = SHIFT, max_frames: int | None = None) -> dict:
    from uranium.agent import server as sv

    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    env = dict(os.environ)
    for k in ("URANIUM_PRIVILEGED", "URANIUM_BRIDGE_EXT", "URANIUM_BUILD_VIEWS"):
        env.pop(k, None)
    with sv.Server() as server:
        addr = server.listen("127.0.0.1:0")
        serve = sv.Serve(server, policy, record=False)
        env.update({
            "URANIUM_DATA_DIR": str(cfg.data_dir), "OPENBW_ENABLE_UI": "0", "BWAPI_CONFIG_AI__AI": str(cfg.bridge_lib),
            "BWAPI_CONFIG_AUTO_MENU__AUTO_MENU": "SINGLE_PLAYER", "BWAPI_CONFIG_AUTO_MENU__MAP": str(rep_file),
            "BWAPI_CONFIG_AUTO_MENU__AUTO_RESTART": "OFF", "BWAPI_CONFIG_AUTO_MENU__SAVE_REPLAY": "",
            "URANIUM_REPLAY_SESSION": "1", "URANIUM_AGENT_ADDR": addr, "URANIUM_REPLAY_PERSPECTIVE": str(slot),
            "URANIUM_REPLAY_ENEMY": str(enemy_slot), "URANIUM_REPLAY_SHIFT": str(shift), "URANIUM_REPLAY_MAP_HASH": map_hash,
            "URANIUM_MAX_FRAMES": str(max_frames if max_frames is not None else frames), "URANIUM_BUILD_OUT": str(work),
        })
        result = work / "result.json"
        ended: list = []
        stop = threading.Event()

        def loop():
            while not stop.is_set() and not ended:
                ended.extend(serve.step(200))

        th = threading.Thread(target=loop, daemon=True)
        t_start = time.monotonic()
        with open(work / "launcher.log", "wb") as log:
            child = subprocess.Popen([str(cfg.launcher)], cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            th.start()
            try:
                while child.poll() is None and not result.exists():
                    if time.monotonic() - t_start > cfg.timeout_s:
                        raise TransientError(f"replay session timed out after {cfg.timeout_s:.0f} s")
                    time.sleep(0.02)
                end = time.monotonic() + 10
                while child.poll() is None and time.monotonic() < end:
                    time.sleep(0.02)
                end = time.monotonic() + 10
                while not ended and time.monotonic() < end:
                    time.sleep(0.02)
            finally:
                stop.set()
                if child.poll() is None:
                    child.kill()
                child.wait()
                th.join()
    if not result.exists():
        raise TransientError(f"launcher exited {child.returncode} without result (log {work / 'launcher.log'})")
    r = json.loads(result.read_text())
    r["wall_s"] = time.monotonic() - t_start
    if ended and ended[0].extra.get("start_error"):
        raise ShardError(f"teacher start: {ended[0].extra['start_error']}")
    if not r["ok"]:
        raise ShardError(f"bridge: {r['error']}")
    if not ended or not ended[0].ended:
        raise TransientError("agent session did not end with the game")
    return r


@dataclass
class Row:
    src: str
    rel: str
    sha: str
    player_id: int
    teacher: str = ""

    @staticmethod
    def parse(line: str) -> "Row":
        f = line.rstrip("\r\n").split("\t")
        if len(f) < 4:
            raise ShardError(f"build list row needs src, path, sha256, player id: {line!r}")
        return Row(f[0], f[1], f[2].lower(), int(f[3]), f[6] if len(f) > 6 else "")

    @property
    def key(self) -> str:
        return f"{self.sha}_{self.player_id}"


def pick_teacher(row_teacher: str, enemy_race: int) -> tuple[str | None, str]:
    if enemy_race == rheader.RACE_RANDOM or enemy_race not in TEACHERS:
        return None, "enemy race not Zerg, Terran or Protoss (022-R2: Random games are not relabeled)"
    teacher = row_teacher or TEACHERS[enemy_race]
    if teacher not in TEACHER_RACES:
        return None, f"teacher {teacher!r} is not a relabel teacher (terran_react, terran_tp; 041-R22)"
    if enemy_race not in TEACHER_RACES[teacher]:
        return None, f"teacher {teacher} does not play this enemy race (021-R8, 022-R2)"
    return teacher, ""


def versions(cfg: PlayConfig) -> dict:
    return {"format": FORMAT, "bridge": file_tag(cfg.bridge_lib), "cpp": file_tag(cpp.lib_path()), "src": tree_tag(SOURCE_TAGS)}


def relabel_game(rep_bytes: bytes, row: Row, cfg: PlayConfig, work: Path, shift: int = SHIFT, record_delay: int = RECORD_DELAY) -> dict:
    rep = rp.parse(rep_bytes)
    active = [p for p, _ in rep.active_players()]
    if len(active) != 2 or row.player_id not in [p.id for p in active]:
        return {"status": "filtered", "why": "not 1v1 with the perspective player active (040-R30)"}
    me = next(p for p in active if p.id == row.player_id)
    enemy = next(p for p in active if p.id != row.player_id)
    if me.race != rheader.RACE_TERRAN:
        return {"status": "filtered", "why": "perspective is not Terran (040-R30)"}
    teacher, why = pick_teacher(row.teacher, enemy.race)
    if teacher is None:
        return {"status": "filtered", "why": why}
    slot, enemy_slot = slot_of(rep, me.id), slot_of(rep, enemy.id)
    work.mkdir(parents=True, exist_ok=True)
    rep_file = work / "game.rep"
    rep_file.write_bytes(rep.to_legacy_file())
    policy = ShadowPolicy(teacher)
    r = shadow_play(rep_file, slot, enemy_slot, rep.header.frames, work / "run", cfg, policy, hashlib.sha256(rep.map).hexdigest(), shift)
    tracker, repeats, n = teacher_commands(policy.decisions, policy.me, me.id, record_delay)
    meta = {"rep_sha256": row.sha, "src": row.src, "perspective": slot, "perspective_player_id": me.id, "enemy": enemy_slot,
            "teacher": teacher, "enemy_race": int(enemy.race), "decisions": len(policy.decisions),
            "decision_frames": [policy.decisions[0].frame, policy.decisions[-1].frame] if policy.decisions else None,
            "teacher_commands": n, "repeats_dropped": len(repeats), "kept": len(tracker.raws),
            "unknown": tracker.cov.unknown, "unknown_ops": {str(k): v for k, v in sorted(tracker.cov.unknown_ops.items())},
            "shift": shift, "record_delay": record_delay, "repeat_window": REPEAT_WINDOW, "end_frame": r["end_frame"],
            "game_end_frame": r["game_end_frame"], "observations": r["observations"], "stats": policy.stats, "versions": versions(cfg)}
    return {"status": "written", "blob": teacher_blob(tracker, repeats), "meta": meta, "wall_s": r["wall_s"]}


class Output:
    def __init__(self, out: Path):
        self.out = out
        self.games = out / "games"
        self.games.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def done(self) -> dict[str, dict]:
        p = self.out / DONE
        if not p.exists():
            return {}
        data = p.read_bytes()
        cut = data.rfind(b"\n") + 1
        if cut != len(data):
            with open(p, "r+b") as fh:
                fh.truncate(cut)
                fh.flush()
                os.fsync(fh.fileno())
        out = {}
        for n, line in enumerate(data[:cut].decode("utf-8").splitlines(), 1):
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                raise ShardError(f"{p}:{n}: complete line is not JSON ({e})") from None
            out[d["key"]] = d
        return out

    def settle(self) -> None:
        done = self.done()
        fsutil.write_durable(self.out / DONE, "".join(json.dumps(done[k], sort_keys=True) + "\n" for k in sorted(done)).encode("utf-8"))

    def clean(self, done: dict) -> None:
        for d in self.games.iterdir():
            if d.name not in done or not (d / "teacher.zst").is_file():
                shutil.rmtree(d, ignore_errors=True)

    def write(self, row: Row, res: dict) -> None:
        rec = {"key": row.key, "status": res["status"]}
        if res["status"] == "written":
            d = self.games / row.key
            tmp = self.games / (row.key + ".part")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir()
            fsutil.write_durable(tmp / "teacher.zst", res["blob"])
            meta = json.dumps(res["meta"], sort_keys=True).encode() + b"\n"
            fsutil.write_durable(tmp / "teacher.json", meta)
            shutil.rmtree(d, ignore_errors=True)
            tmp.rename(d)
            rec["teacher_sha256"] = hashlib.sha256(res["blob"]).hexdigest()
            rec["meta_sha256"] = hashlib.sha256(meta).hexdigest()
        else:
            rec["why"] = res["why"]
        with self.lock:
            with open(self.out / DONE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def log(self, row: Row, res: dict) -> None:
        with self.lock:
            with open(self.out / LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": row.key, "status": res["status"], "wall_s": round(res.get("wall_s", 0.0), 2),
                                     "why": res.get("why")}) + "\n")


ATTEMPTS = 3


def relabel_tries(data: bytes, row: Row, cfg: PlayConfig, work: Path, attempts: int = ATTEMPTS) -> dict:
    for n in range(1, attempts + 1):
        try:
            return relabel_game(data, row, cfg, work)
        except rp.ReplayError as e:
            return {"status": "filtered", "why": f"unplayable replay (040-R30): {e}", "fault": True}
        except ReplayFault as e:
            return {"status": "filtered", "why": f"replay fault (040-R30): {e}", "fault": True}
        except (TransientError, OSError) as e:
            if n == attempts:
                raise
            log_line(f"[relabel] {row.key}: {type(e).__name__}: {e}; retry {n + 1} of {attempts}")
    raise ShardError(f"{row.key}: no relabel result")


def log_line(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def run(rows: list[Row], root: Path, out: Path, work: Path, cfg: PlayConfig, jobs: int = 1, limit: int | None = None, guard=None,
        streak_limit: int = FILTER_STREAK) -> dict:
    out, work = out.resolve(), work.resolve()
    o = Output(out)
    done = o.done()
    o.clean(done)
    todo = [r for r in rows if r.key not in done]
    if limit is not None:
        todo = todo[:limit]
    counts: dict[str, int] = {}
    lock = threading.Lock()
    stop = threading.Event()
    it = iter(todo)
    lost = threading.Event()
    streak = FilterStreak(streak_limit)

    def owned() -> bool:
        if guard is None or guard():
            return True
        lost.set()
        stop.set()
        return False

    def record(items: list) -> None:
        for row, res in items:
            o.write(row, res)
            o.log(row, res)
            counts[res["status"]] = counts.get(res["status"], 0) + 1

    def worker(i: int) -> None:
        while not stop.is_set():
            if not owned():
                return
            with lock:
                row = next(it, None)
            if row is None:
                return
            data = (root / row.rel).read_bytes()
            if hashlib.sha256(data).hexdigest() != row.sha:
                raise ShardError(f"{row.rel}: sha256 does not match the list")
            res = relabel_tries(data, row, cfg, work / f"w{i}")
            if not owned():
                return
            with lock:
                record(streak.hold(res["why"], (row, res)) if res["status"] == "filtered" else streak.release() + [(row, res)])

    errors: list = []

    def guarded(i: int) -> None:
        try:
            worker(i)
        except BaseException as e:
            errors.append(e)
            stop.set()

    ths = [threading.Thread(target=guarded, args=(i,)) for i in range(max(1, jobs))]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if errors:
        raise errors[0]
    if lost.is_set():
        return {"done_before": len(done), "processed": counts, "left": len([r for r in rows if r.key not in o.done()]), "lost": True}
    record(streak.release())
    o.settle()
    return {"done_before": len(done), "processed": counts, "left": len([r for r in rows if r.key not in o.done()])}


def main(argv: list[str] | None = None) -> int:
    from uranium import env

    from .dagger import host_ready

    env.load()
    p = argparse.ArgumentParser(prog="python -m uranium.shard.relabel", description=__doc__)
    p.add_argument("--list", type=Path, required=True, help="build list TSV (048 Interfaces): src, path, sha256, player id, ..., teacher")
    p.add_argument("--root", type=Path, default=None, help="root of list paths (default URANIUM_SHARED_DIR)")
    p.add_argument("--out", type=Path, required=True, help="output folder: games/<sha256>_<player>/teacher.zst, done.jsonl")
    p.add_argument("--work", type=Path, required=True, help="scratch folder")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)
    root = a.root or Path(os.environ.get("URANIUM_SHARED_DIR", ""))
    rows = [Row.parse(x) for x in a.list.read_text(encoding="utf-8").splitlines() if x.strip()]
    try:
        host_ready()
    except ShardError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    r = run(rows, root, a.out, a.work, PlayConfig.from_env(), a.jobs, a.limit)
    print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
