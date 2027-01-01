"""Replay build (048): .rep -> two-view 2-frame shard bundle folder."""

import argparse
import base64
import functools
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from uranium import cpp, decisions, maps, proto
from uranium import replay as rp
from uranium.replay import cmd as rcmd
from uranium.replay import header as rheader
from uranium.replay.select import UNKNOWN_ACTION, Tracker, own_of

from . import (FILTER_STREAK, FORMAT_TAG, GRID_FRAMES, INDEX, INDEX_MAGIC, RECORD_VERSION, RESUME_HINT, BundleFolder, FilterStreak, PerspectiveData,
               ReplayFault, ShardError, TransientError, parse_obs_stream)
from . import automation
from .loader import RECORD_DELAY_OF_PROTOCOL

ROOT = Path(__file__).resolve().parents[3]
MAX_INVALID_SELECT = 0.15
LEAVER_AHEAD_RATIO = 1.5
FRAMES_PER_MINUTE = 60000.0 / rp.MS_PER_FRAME
BOT_SOURCES = ("bot", "botgen", "dagger", "distill", "iron", "branch", "probe", "self")
LENGTH_EXEMPT = ("dagger", "distill", "iron")
HUMAN_SOURCES = ("stardata", "community", "personal", "scr_ladder", "scr_public", "user")
RACES = {rheader.RACE_ZERG: "Z", rheader.RACE_TERRAN: "T", rheader.RACE_PROTOSS: "P"}
CHECK_RATE_FULL = 0.05
BRANCH_SOURCES = ("branch",)
TEST_ONLY_SOURCES = ("probe",)


def is_source(src: str, names: tuple) -> bool:
    return any(src == n or src.startswith(n + "_") or src.startswith(n + "-") for n in names)


@dataclass
class PlayConfig:
    launcher: Path
    bridge_lib: Path
    data_dir: Path
    timeout_s: float = 3600.0

    @staticmethod
    def from_env() -> "PlayConfig":
        def var(k):
            v = os.environ.get(k, "")
            if not v:
                raise ShardError(f"{k} is not set (.env)")
            return v

        bwapi = Path(var("URANIUM_BWAPI_DIR"))
        launcher = bwapi / ("bin/Release/BWAPILauncher.exe" if sys.platform == "win32" else "bin/BWAPILauncher")
        return PlayConfig(launcher, Path(var("URANIUM_BRIDGE_LIB")), Path(var("URANIUM_DATA_DIR")))

    def versions(self) -> dict:
        bwapi = self.launcher.parent
        libs = [bwapi / n for n in ("BWAPI.dll", "libBWAPI.so", "libBWAPILIB.so", "../lib/libBWAPI.so", "../lib/libBWAPILIB.so") if (bwapi / n).is_file()]
        tags = [file_tag(p) for p in libs] or [file_tag(self.launcher)]
        openbw = tags[0] if len(tags) == 1 else hashlib.sha256("".join(tags).encode()).hexdigest()[:16]
        return {"bridge": file_tag(self.bridge_lib), "openbw": openbw, "tool": FORMAT_TAG,
                "actions": text_tag(ROOT / "tables" / "actions.toml"), "replay_orders": text_tag(ROOT / "tables" / "replay_orders.toml"),
                **{k: tree_tag(v) for k, v in SOURCE_TAGS.items()}}


@functools.cache
def file_tag(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16] if Path(p).is_file() else ""


def text_tag(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16] if Path(p).is_file() else ""


SOURCE_TAGS = {
    "src_build": ("python/uranium/shard", "python/uranium/replay", "python/uranium/proto.py", "python/uranium/cpp.py",
                  "python/uranium/tables.py", "python/uranium/maps.py", "config/map_families.toml", "config/map_exclude.toml", "tables"),
    "src_bridge": ("bridge/openbw/src", "bridge/openbw/CMakeLists.txt", "cpp/src", "cpp/include", "cpp/CMakeLists.txt", "cpp/extern"),
    "src_openbw": ("tools/pins.txt", "third_party/patches"),
}


@functools.cache
def tree_tag(parts: tuple) -> str:
    h = hashlib.sha256()
    for part in parts:
        base = ROOT / part
        files = [base] if base.is_file() else [p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        for p in sorted(files, key=lambda x: x.relative_to(ROOT).as_posix()):
            h.update(p.relative_to(ROOT).as_posix().encode() + b"\0")
            h.update(hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()[:16]


def slot_of(rep: rp.Replay, player_id: int) -> int:
    for i, p in enumerate(rep.header.players):
        if p.id == player_id:
            return i
    raise ReplayFault(f"no player with id {player_id}")


def play(rep_file: Path, slot: int, enemy_slot: int, frames: int, work: Path, cfg: PlayConfig, views: str = "both", encode: bool = True,
         dump: bool = False, unit_frames=(), max_frames: int | None = None) -> dict:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    uf = work / "unit_frames.bin"
    uf.write_bytes(np.asarray(sorted(set(unit_frames)), "<u4").tobytes())
    env = dict(os.environ)
    for k in ("URANIUM_AGENT_ADDR", "URANIUM_PRIVILEGED", "URANIUM_BRIDGE_EXT"):
        env.pop(k, None)
    env.update({
        "URANIUM_DATA_DIR": str(cfg.data_dir), "OPENBW_ENABLE_UI": "0", "BWAPI_CONFIG_AI__AI": str(cfg.bridge_lib),
        "BWAPI_CONFIG_AUTO_MENU__AUTO_MENU": "SINGLE_PLAYER", "BWAPI_CONFIG_AUTO_MENU__MAP": str(rep_file),
        "BWAPI_CONFIG_AUTO_MENU__AUTO_RESTART": "OFF", "BWAPI_CONFIG_AUTO_MENU__SAVE_REPLAY": "",
        "URANIUM_REPLAY_PERSPECTIVE": str(slot), "URANIUM_REPLAY_ENEMY": str(enemy_slot),
        "URANIUM_MAX_FRAMES": str(max_frames if max_frames is not None else frames + 240), "URANIUM_BUILD_OUT": str(work),
        "URANIUM_BUILD_VIEWS": views, "URANIUM_BUILD_ENCODE": "1" if encode else "0", "URANIUM_BUILD_DUMP": "1" if dump else "0",
        "URANIUM_BUILD_UNIT_FRAMES": str(uf),
    })
    result = work / "result.json"
    t0 = time.monotonic()
    with open(work / "launcher.log", "wb") as log:
        child = subprocess.Popen([str(cfg.launcher)], cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None and not result.exists():
                if time.monotonic() - t0 > cfg.timeout_s:
                    raise TransientError(f"replay play timed out after {cfg.timeout_s:.0f} s")
                time.sleep(0.02)
            end = time.monotonic() + 10
            while child.poll() is None and time.monotonic() < end:
                time.sleep(0.02)
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
    if not result.exists():
        raise TransientError(f"launcher exited {child.returncode} without result (log {work / 'launcher.log'})")
    r = json.loads(result.read_text())
    r["wall_s"] = time.monotonic() - t0
    if not r["ok"]:
        raise ShardError(f"bridge: {r['error']}")
    return r


def read_units(path: Path) -> dict[int, tuple[np.ndarray, int, int]]:
    b = path.read_bytes()
    out, at = {}, 0
    while at < len(b):
        frame, me, enemy, n = struct.unpack_from("<IIII", b, at)
        at += 16
        units = np.frombuffer(b, proto.UNIT, n, at)
        at += units.nbytes
        out[frame] = (units, me, enemy)
    return out


def read_gameinfo(path: Path) -> tuple[dict, dict[int, bytes]]:
    b = path.read_bytes()
    w, h, n = struct.unpack_from("<HHI", b, 0)
    at = 8
    name = b[at:at + n].decode("utf-8", errors="replace")
    at += n
    walk = b[at:at + w * h * 16]
    at += w * h * 16
    build = b[at:at + w * h]
    at += w * h
    height = b[at:at + w * h]
    at += w * h
    (ns,) = struct.unpack_from("<I", b, at)
    at += 4
    starts = np.frombuffer(b, "<u2", 2 * ns, at).reshape(-1, 2).tolist()
    at += 4 * ns
    (n_players,) = struct.unpack_from("<I", b, at)
    at += 4
    players = np.frombuffer(b, proto.PLAYER, n_players, at)

    def z(v):
        return base64.b64encode(cpp.zstd_compress(v, 19)).decode()

    names = {int(p["id"]): bytes(p["name"]) for p in players}
    return {"map_name": name, "width": w, "height": h, "walkable_zstd_b64": z(walk), "buildable_zstd_b64": z(build),
            "ground_height_zstd_b64": z(height), "start_locations": starts,
            "players": [{"id": int(p["id"]), "race": int(p["race"]), "is_self": bool(p["is_self"]), "is_enemy": bool(p["is_enemy"]),
                         "start": [int(p["start_x"]), int(p["start_y"])], "name": p["name"].decode("utf-8", errors="replace")}
                        for p in players]}, names


def openbw_name(raw: bytes) -> bytes:
    return bytes(b for b in raw if b >= 21)


def own_cmds(rep: rp.Replay, player_id: int) -> list:
    out = []
    for c in rep.cmds():
        if c.player != player_id:
            continue
        c = rcmd.to_legacy(c, rep.unit_limit)
        if rcmd.openbw(c.op) == rcmd.OpenBw.SUPPORTED:
            out.append(c)
    return out


def track(cmds: list, units_at: dict, owner: int) -> Tracker:
    t = Tracker()
    cache: dict[int, tuple[dict, set]] = {}
    for c in cmds:
        if c.frame not in cache:
            u = units_at.get(c.frame)
            if u is None:
                cache[c.frame] = ({}, set())
            else:
                units = u[0]
                cache[c.frame] = ({int(x["id"]): own_of(x) for x in units if int(x["owner"]) == owner}, {int(x["id"]) for x in units})
        own, seen = cache[c.frame]
        t.feed(c, own, seen)
    return t


def cmd_blob(raws: list) -> bytes:
    names = ("c.frame", "c.op", "c.action", "c.n_sel", "c.sel", "c.target", "c.x", "c.y", "c.queued", "c.unknown", "c.raw_len", "c.raw")
    cols = {k: bytearray() for k in names}
    for r in raws:
        cols["c.frame"] += struct.pack("<I", r.frame)
        cols["c.op"] += struct.pack("<B", r.op)
        cols["c.action"] += struct.pack("<H", r.action)
        cols["c.n_sel"] += struct.pack("<H", len(r.selected))
        cols["c.sel"] += struct.pack(f"<{len(r.selected)}i", *r.selected)
        cols["c.target"] += struct.pack("<i", r.target)
        cols["c.x"] += struct.pack("<H", r.x & 0xFFFF)
        cols["c.y"] += struct.pack("<H", r.y & 0xFFFF)
        cols["c.queued"] += struct.pack("<B", int(r.queued))
        cols["c.unknown"] += struct.pack("<B", int(r.action == UNKNOWN_ACTION))
        cols["c.raw_len"] += struct.pack("<H", len(r.data))
        cols["c.raw"] += r.data
    return cpp.shard_pack({k: bytes(v) for k, v in cols.items()}, 9)


def single_select_ratio(cmds: list) -> float:
    acts = single = 0
    last = None
    for c in cmds:
        if c.op == rcmd.SELECT:
            last = c.data[0]
        elif c.op in (rcmd.SELECT_ADD, rcmd.SELECT_REMOVE, rcmd.HOTKEY):
            last = None
        elif c.op != rcmd.LEAVE_GAME and last is not None:
            acts += 1
            single += int(last == 1)
    return single / acts if acts else 0.0


@functools.cache
def _excluded() -> list:
    out = tomllib.loads((ROOT / "config" / "map_exclude.toml").read_text(encoding="utf-8")).get("map", [])
    for m in out:
        for pat in m.get("name_patterns", []):
            if maps.classify(pat) != "other":
                raise ShardError(f"map_exclude.toml: {m['name']} matches a target map family (040-R16)")
    return out


def map_excluded(chk_sha: str, title: str) -> bool:
    t = maps.clean_title(title)
    return any(chk_sha in m.get("chk_sha256", []) or any(p.lower() in t for p in m.get("name_patterns", [])) for m in _excluded())


def _leave(rep: rp.Replay, players: list[int]) -> tuple[int, int] | None:
    for c in rep.cmds():
        if c.op == rcmd.LEAVE_GAME and c.player in players:
            return c.player, c.frame
    return None


def judge(rep: rp.Replay, r: dict, me_id: int, enemy_id: int, slot: int, enemy_slot: int, units_at: dict, leave, cov,
          time_limit: int | None, recorded_winner: int | None) -> tuple[dict, list[str]]:
    frames = rep.header.frames
    timed = time_limit is not None and frames >= time_limit
    winner = None if timed or r["winner"] < 0 else r["winner"]
    leaver = None if timed or leave is None else leave[0]
    why = []
    if cov.select_cmds and cov.invalid_select_cmds / cov.select_cmds > MAX_INVALID_SELECT:
        why.append(f"invalid selections {cov.invalid_select_cmds}/{cov.select_cmds}")
    if r.get("game_end_frame", -1) < frames:
        why.append(f"ended at {r.get('game_end_frame')} before recorded frame {frames}")
    if leaver is not None and leave[1] >= 2 and (leave[1] - 1) in units_at:
        _, me_sup, en_sup = units_at[leave[1] - 1]
        lv, ot = (me_sup, en_sup) if leaver == me_id else (en_sup, me_sup)
        if ot > 0 and lv >= ot * LEAVER_AHEAD_RATIO:
            why.append(f"leaver ahead before leaving ({lv} vs {ot})")
    decided = None
    if winner is not None:
        decided = (winner, "bridge")
    elif leaver is not None:
        decided = (enemy_slot if leaver == me_id else slot, "leave")
    if recorded_winner is not None and decided is not None and recorded_winner != decided[0]:
        why.append(f"recorded winner {recorded_winner} != replayed winner {decided[0]} ({decided[1]})")
    if decided is None and recorded_winner is not None and not timed:
        decided = (recorded_winner, "recorded")
    result, source = (0, "none") if decided is None else (1 if decided[0] == slot else -1, decided[1])
    if timed:
        end = "time_limit"
    elif leaver is not None:
        end = "surrender"
    elif decided is not None:
        end = "natural"
    else:
        end = "unknown"
    return {"result": result, "result_source": source, "end_reason": end, "time_limit": time_limit}, why


@dataclass
class Row:
    src: str
    rel: str
    sha256: str
    player_id: int
    time_limit: int | None = None
    recorded_winner_id: int | None = None
    teacher: str = ""
    plan: str = ""
    trunk: str = ""
    bc_excluded: str = ""
    branch_frame: int | None = None
    record_delay: int | None = None

    @staticmethod
    def parse(line: str) -> "Row":
        c = line.rstrip("\r\n").split("\t") + [""] * 8

        def opt(x):
            return int(x) if x.strip() else None

        bc = c[9].strip()
        if any(ch.isspace() for ch in bc):
            raise ShardError(f"BC exclusion reason must be one word (048 Interfaces): {bc!r}")
        return Row(c[0], c[1], c[2], int(c[3]), opt(c[4]), opt(c[5]), c[6].strip(), c[7].strip(), c[8].strip(), bc, opt(c[10]), opt(c[11]))


STALE_FIELDS = ("format", "src")


@dataclass
class TeacherLabel:
    blob: bytes
    meta: dict
    info: dict


class TeacherLabels:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        p = self.folder / "done.jsonl"
        if not p.is_file():
            raise ShardError(f"{p} not found: relabel the list first (041-R22 ②)")
        data = p.read_bytes()
        self.done: dict[str, dict] = {}
        for n, line in enumerate(data[:data.rfind(b"\n") + 1].decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except ValueError:
                raise ShardError(f"{p}:{n}: not JSON") from None
            self.done[d["key"]] = d

    def label(self, sha_hex: str, player_id: int) -> TeacherLabel | str:
        key = f"{sha_hex.lower()}_{player_id}"
        rec = self.done.get(key)
        if rec is None:
            raise ShardError(f"perspective {key} is not relabeled in {self.folder}: relabel first (041-R22 ②)")
        if rec["status"] != "written":
            return f"relabel {rec['status']}: {rec.get('why')}"
        d = self.folder / "games" / key
        blob, meta_b = (d / "teacher.zst").read_bytes(), (d / "teacher.json").read_bytes()
        if hashlib.sha256(blob).hexdigest() != rec["teacher_sha256"] or hashlib.sha256(meta_b).hexdigest() != rec["meta_sha256"]:
            raise ShardError(f"{d}: teacher.zst or teacher.json differs from its done.jsonl sha256 (041-R22 ②)")
        meta = json.loads(meta_b)
        info = {"teacher_sha256": rec["teacher_sha256"], "meta_sha256": rec["meta_sha256"], "kept": meta["kept"],
                "repeats_dropped": meta["repeats_dropped"]}
        return TeacherLabel(blob, meta, info)

    def stale(self, keys, want: dict, fields: tuple = STALE_FIELDS) -> list[str]:
        out = []
        for key in keys:
            rec = self.done.get(key)
            if rec is None or rec["status"] != "written":
                continue
            got = json.loads((self.folder / "games" / key / "teacher.json").read_bytes()).get("versions", {})
            diff = [k for k in fields if want.get(k) != got.get(k)]
            if diff:
                out.append(f"{key} ({', '.join(diff)})")
        return out


def check_record(blob: bytes, bundles: list, me: int) -> dict:
    rec = decisions.Record(blob)
    own = [o for _, _, grid, _ in bundles for o in parse_obs_stream(cpp.shard_decode_both(grid, None)[0][0])]
    if rec.step_frames != GRID_FRAMES:
        raise ShardError(f"decisions every {rec.step_frames} frames, grid frames are every {GRID_FRAMES} (048-R6)")
    return {**decisions.info(blob, rec.n), **rec.check(np.array([decisions.units_digest(o.units, me) for o in own], np.uint64).reshape(-1, decisions.DIGESTS))}


def game_number(rel: str) -> int:
    m = re.fullmatch(r"g([0-9]+)", Path(rel).stem)
    if m is None:
        raise ShardError(f"{rel}: not a g<n>.rep game of a round, its decision record cannot be found (048-R6)")
    return int(m[1])


def build_perspective(rep_bytes: bytes, src: str, player_id: int, folder: BundleFolder, cfg: PlayConfig, work: Path,
                      check: bool, time_limit: int | None = None, recorded_winner_id: int | None = None, after_data=None,
                      teacher: str = "", plan: dict | None = None, trunk: str = "", accounts: frozenset[str] | None = None,
                      bc_excluded: str = "", branch_frame: int | None = None, record_delay: int | None = None,
                      teacher_label: "TeacherLabel | None" = None, record: bytes | None = None) -> dict:
    if teacher_label is not None and not teacher:
        raise ShardError("teacher column without a teacher kind (041-R22 ②, 048-R7)")
    if branch_frame is not None and (not is_source(src, BRANCH_SOURCES) or branch_frame < 2):
        raise ShardError(f"branch decision frame {branch_frame} needs a branch source and a frame >= 2 (040-R5, 048-R13)")
    if record_delay is not None and (branch_frame is None or record_delay not in RECORD_DELAY_OF_PROTOCOL.values()):
        raise ShardError(f"record delay {record_delay} needs a branch decision frame and a value in {sorted(set(RECORD_DELAY_OF_PROTOCOL.values()))} (048-R13)")
    if is_source(src, BRANCH_SOURCES) and not trunk:
        raise ShardError("branch game without trunk id column (040-R5, 048-R13)")
    if is_source(src, BRANCH_SOURCES) and not re.fullmatch(r"[0-9a-f]{64}", trunk):
        raise ShardError(f"trunk id is not lowercase sha256 hex: {trunk!r} (040-R5, 048-R13)")
    human = is_source(src, HUMAN_SOURCES)
    if human and accounts is None:
        raise ShardError("human source without the automation account list (040-R28)")
    sha = hashlib.sha256(rep_bytes).digest()
    if branch_frame is not None and trunk == sha.hex():
        raise ShardError("branch decision frame on a trunk game: only branch games have one (040-R5, 048-R13)")
    rep = rp.parse(rep_bytes)
    slot = slot_of(rep, player_id)
    if teacher_label is not None:
        m = teacher_label.meta
        if (m.get("rep_sha256"), m.get("perspective"), m.get("perspective_player_id"), m.get("teacher")) != (sha.hex(), slot, player_id, teacher):
            raise ShardError(f"relabel record {m.get('rep_sha256')} slot {m.get('perspective')} teacher {m.get('teacher')!r} is not this perspective "
                             f"(slot {slot}, teacher {teacher!r}; 041-R22 ②)")
    if (sha.hex(), slot) in folder.done():
        return {"status": "done"}
    active = [p for p, _ in rep.active_players()]
    stats = {s.id: s for s in rep.player_stats()}
    if len(active) != 2 or player_id not in [p.id for p in active]:
        return {"status": "filtered", "why": "not 1v1 with the perspective player active (040-R30)"}
    me = next(p for p in active if p.id == player_id)
    enemy = next(p for p in active if p.id != player_id)
    if me.race != rheader.RACE_TERRAN:
        return {"status": "filtered", "why": "perspective is not Terran (040-R30)"}
    if max(rep.header.map_width, rep.header.map_height) > 128:
        return {"status": "filtered", "why": "map axis > 128 tiles (030-R6)"}
    chk_sha = hashlib.sha256(rep.map).hexdigest()
    if map_excluded(chk_sha, rep.header.map_name):
        return {"status": "filtered", "why": "excluded map (040-R16)"}
    auto = enemy_auto = 0
    if human:
        if any(automation.account_key(p.name) in accounts for p in active):
            return {"status": "filtered", "why": "automation suspect account in the game (040-R28)"}
        judged = automation.player_judgements(rep, automation.is_ladder(src))
        none = {"hit_frames": [], "rules": []}
        me_j, enemy_j = judged.get(player_id, none), judged.get(enemy.id, none)
        auto, enemy_auto = len(me_j["hit_frames"]), len(enemy_j["hit_frames"])
        if me_j["rules"] or enemy_j["rules"]:
            raise ShardError("automation suspect player not in the account list: rescan the replays (040-R28)")
    enemy_slot = slot_of(rep, enemy.id)
    work.mkdir(parents=True, exist_ok=True)
    rep_file = work / "game.rep"
    rep_file.write_bytes(rep.to_legacy_file())
    cmds = own_cmds(rep, player_id)
    leave = _leave(rep, [p.id for p in active])
    frames_needed = {c.frame for c in cmds}
    if leave and leave[1] >= 2:
        frames_needed.add(leave[1] - 1)
    run = work / "run"
    r = play(rep_file, slot, enemy_slot, rep.header.frames, run, cfg, unit_frames=frames_needed)
    gi, names = read_gameinfo(run / "gameinfo.bin")
    if names.get(slot, b"")[:24] != openbw_name(me.name)[:24] or names.get(enemy_slot, b"")[:24] != openbw_name(enemy.name)[:24]:
        raise ReplayFault(f"player slots do not match the header: {names} vs {me.name!r}/{enemy.name!r}")
    units_at = read_units(run / "units.bin")
    tracker = track(cmds, units_at, slot)
    recorded = slot_of(rep, recorded_winner_id) if recorded_winner_id is not None else None
    res, why = judge(rep, r, player_id, enemy.id, slot, enemy_slot, units_at, leave, tracker.cov, time_limit, recorded)
    det = {"checked": check, "equal": None}
    if check:
        r2 = play(rep_file, slot, enemy_slot, rep.header.frames, work / "check", cfg, encode=False)
        keys = ("digest_s", "digest_o", "events_digest_s", "events_digest_o", "observations", "game_end_frame")
        det["equal"] = all(r[k] == r2[k] for k in keys)
        if not det["equal"]:
            why.append("nondeterministic replay (040-R8, K359)")
    if why:
        return {"status": "desync", "why": why, "wall_s": r["wall_s"]}
    family = maps.classify(rep.header.map_name, chk_sha)
    apm, enemy_apm = stats[player_id].apm, stats[enemy.id].apm
    minutes = rep.header.frames / FRAMES_PER_MINUTE
    bot = is_source(src, BOT_SOURCES)
    stage = "B" if bot else ("S2" if family in maps.TARGET_FAMILIES and apm >= 150 else "S1")
    single = single_select_ratio(cmds) if human else 0.0
    grid_all = (run / "grid.bin").read_bytes()
    mid_all = (run / "mid.bin").read_bytes()
    bundles, g, m = [], 0, 0
    for first, n, gl, ml in r["bundles"]:
        bundles.append((first, n, grid_all[g:g + gl], mid_all[m:m + ml]))
        g += gl
        m += ml
    if g != len(grid_all) or m != len(mid_all):
        raise ShardError("bundle sizes do not add up")
    meta = {
        "rep_sha256": sha.hex(), "src": src, "map_hash": chk_sha, "map_title": rep.header.map_name, "map_family": family,
        "matchup": RACES.get(me.race, "?") + "v" + RACES.get(enemy.race, "?"), "race": RACES.get(me.race, "?"),
        "enemy_race": RACES.get(enemy.race, "?"), "perspective": slot, "perspective_player_id": player_id, "enemy": enemy_slot,
        "apm": apm, "enemy_apm": enemy_apm, "frames": rep.header.frames, "game_end_frame": r["game_end_frame"],
        "last_frame": r["end_frame"], "steps": r["steps"], "observations": r["observations"], "stage": stage,
        "bc_apm_low": (not bot) and apm < 80, "bc_short": (not is_source(src, LENGTH_EXEMPT)) and minutes < 5.0,
        "automation_frames": auto, "enemy_automation_frames": enemy_auto, "single_select_ratio": round(single, 4),
        "automation_review": human and single >= 0.9, "teacher": teacher, "plan": plan or {}, "trunk": trunk or None,
        "bc_excluded": bc_excluded or None, "branch_frame": branch_frame, "record_delay": record_delay,
        "recorded_winner": recorded, "game_info": gi, "versions": cfg.versions(), "determinism": det,
        "commands": {"total": tracker.cov.commands, "unknown": tracker.cov.unknown, "select_cmds": tracker.cov.select_cmds,
                     "invalid_select_cmds": tracker.cov.invalid_select_cmds,
                     "unknown_ops": {str(k): v for k, v in sorted(tracker.cov.unknown_ops.items())},
                     "unknown_orders": {str(k): v for k, v in sorted(tracker.cov.unknown_orders.items())}},
        "events": {"self": r.get("events_s", 0), "opp": r.get("events_o", 0)}, **res,
    }
    if teacher_label is not None:
        meta["relabel"] = teacher_label.info
    if record is not None:
        meta["record"] = check_record(record, bundles, next(p["id"] for p in gi["players"] if p["is_self"]))
    d = PerspectiveData(sha, slot, enemy_slot, r["steps"], bundles, cmd_blob(tracker.raws), (run / "event.bin").read_bytes(), meta,
                        teacher_label.blob if teacher_label is not None else b"", record or b"")
    e = folder.append(d, after_data)
    size = sum(len(b[2]) + len(b[3]) for b in bundles)
    return {"status": "written", "steps": r["steps"], "bytes_obs": size, "bytes_grid": sum(len(b[2]) for b in bundles),
            "bytes_cmd": e.cmd[1], "bytes_event": e.event[1], "bytes_meta": e.meta[1], "wall_s": r["wall_s"],
            "check_wall_s": None, **({} if record is None else {"record": meta["record"]})}


def retime(meta: dict, limit: int | None) -> dict:
    old = meta.get("time_limit")
    if old is not None and meta["frames"] >= old and (limit is None or meta["frames"] < limit):
        raise ShardError(f"{meta['rep_sha256']}: lifting an applied time limit needs a new replay build (040-R21)")
    meta["time_limit"] = limit
    if limit is not None and meta["frames"] >= limit:
        meta.update({"result": 0, "result_source": "none", "end_reason": "time_limit"})
    return meta


def check_selected(sha_hex: str, rate: float) -> bool:
    if rate >= 1.0:
        return True
    return int(sha_hex[:8], 16) / 0x100000000 < rate


def duplicates(rows: list[Row]) -> dict[int, int]:
    files: dict[str, list[str]] = {}
    for r in rows:
        files.setdefault(r.src, []).append(r.rel)
    order = {src: {rel: n for n, rel in enumerate(sorted(set(v)))} for src, v in files.items()}
    first: dict[tuple[str, str], str] = {}
    for r in rows:
        k = (r.src, r.sha256.lower())
        if k not in first or order[r.src][r.rel] < order[r.src][first[k]]:
            first[k] = r.rel
    return {i: order[r.src][first[(r.src, r.sha256.lower())]] for i, r in enumerate(rows) if r.rel != first[(r.src, r.sha256.lower())]}


CONTENT_KEYS_TAG = "uranium-content-keys\t3"
CONTENT_KEYS_FILE = "content_keys_v3.tsv"
PARSER_PARTS = ("python/uranium/replay",)
IDENT_RANGES = ((0x08, 0x0C), (0x18, 0x38), (0x61, 0x7B), (0xA1, 0x251))
SAVER_OPS = (rcmd.CHAT, rcmd.LEAVE_GAME)


@dataclass(frozen=True)
class GameKey:
    ident: str
    cmd_len: int
    cmd_sha: str


def game_commands(rep: rp.Replay) -> bytes:
    return b"".join(struct.pack("<IBBH", c.frame, c.player, c.op, len(c.data)) + c.data for c in rep.cmds() if c.op not in SAVER_OPS)


def _parse(data: bytes) -> rp.Replay | None:
    try:
        return rp.parse(data)
    except (rp.ReplayError, ValueError, IndexError, KeyError, struct.error):
        return None


def game_key(data: bytes) -> GameKey | None:
    rep = _parse(data)
    return game_key_from_replay(rep) if rep is not None else None


def game_key_from_replay(rep: rp.Replay) -> GameKey:
    h = bytes(rep.raw_header)
    ident = hashlib.sha256(b"|".join(h[a:b] for a, b in IDENT_RANGES)).hexdigest()
    c = game_commands(rep)
    return GameKey(ident, len(c), hashlib.sha256(c).hexdigest())


def _read_checked(root: Path, rel: str, sha: str) -> bytes:
    try:
        data = (root / rel).read_bytes()
    except OSError as e:
        raise ShardError(f"{rel}: {type(e).__name__}: {e} (040-R20 needs every manifest file before the build)") from None
    if hashlib.sha256(data).hexdigest() != sha:
        raise ShardError(f"{rel}: sha256 differs from manifest (040-R20)")
    return data


def content_keys_tag() -> str:
    return f"{CONTENT_KEYS_TAG}\t{tree_tag(PARSER_PARTS)}"


def content_keys(rows: list[Row], root: Path, cache: Path, jobs: int = 8) -> dict[str, GameKey | None]:
    cpp.load()
    tag = content_keys_tag()
    known: dict[str, GameKey | None] = {}
    raw = cache.read_bytes() if cache.is_file() else b""
    if b"\n" in raw or not tag.encode("utf-8").startswith(raw):
        lines = raw.decode("utf-8").split("\n")
        if lines[0] != tag:
            raise ShardError(f"{cache}: not a content key table of this definition and parser ({tag!r}); use a new file (040-R20)")
        for ln in lines[1:-1]:
            c = ln.split("\t")
            if len(c) != 4 or not re.fullmatch(r"[0-9a-f]{64}", c[0]):
                continue
            if c[1:] == ["", "", ""]:
                known[c[0]] = None
            elif re.fullmatch(r"[0-9a-f]{64}", c[1]) and c[2].isdigit() and re.fullmatch(r"[0-9a-f]{64}", c[3]):
                known[c[0]] = GameKey(c[1], int(c[2]), c[3])
        if not raw.endswith(b"\n"):
            with open(cache, "ab") as f:
                f.write(b"\n")
    else:
        cache.write_text(tag + "\n", encoding="utf-8", newline="\n")
    todo = {}
    for r in rows:
        h = r.sha256.lower()
        if h not in known:
            todo.setdefault(h, r.rel)

    def one(item):
        h, rel = item
        return h, game_key(_read_checked(root, rel, h))

    with ThreadPoolExecutor(jobs) as ex, open(cache, "a", encoding="utf-8", newline="\n") as f:
        for h, k in ex.map(one, sorted(todo.items())):
            known[h] = k
            f.write(f"{h}\t{k.ident}\t{k.cmd_len}\t{k.cmd_sha}\n" if k else f"{h}\t\t\t\n")
            f.flush()
    return known


def other_copies(rows: list[Row], keys: dict[str, GameKey | None] | None = None, commands=None) -> dict[int, str]:
    keys = keys or {}
    shas = sorted({r.sha256.lower() for r in rows})
    variants: dict[str, dict[str, GameKey]] = {}
    for h in shas:
        k = keys.get(h)
        if k is not None:
            variants.setdefault(k.ident, {}).setdefault(k.cmd_sha, k)
    bot_cmds = {(keys[r.sha256.lower()].ident, keys[r.sha256.lower()].cmd_sha) for r in rows
                if keys.get(r.sha256.lower()) is not None and not is_source(r.src, HUMAN_SOURCES)}
    root_of: dict[tuple[str, str], str] = {}
    for ident, vs in variants.items():
        roots: list[GameKey] = []
        human = [v for v in vs.values() if (ident, v.cmd_sha) not in bot_cmds]
        for v in sorted(vs.values(), key=lambda k: (-k.cmd_len, k.cmd_sha)):
            got = None
            if len(human) > 1 and (ident, v.cmd_sha) not in bot_cmds:
                mine = commands(ident, v.cmd_sha)
                got = next((r for r in roots if (ident, r.cmd_sha) not in bot_cmds and commands(ident, r.cmd_sha)[:v.cmd_len] == mine), None)
            if got is None:
                roots.append(v)
                got = v
            root_of[(ident, v.cmd_sha)] = got.cmd_sha

    def game(h):
        k = keys.get(h)
        return ("file", h) if k is None else (k.ident, root_of[(k.ident, k.cmd_sha)])

    copies: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for r in rows:
        h = r.sha256.lower()
        copies.setdefault(game(h), set()).add((r.src, h))
    kept = {}
    for g, c in copies.items():
        if len(c) < 2:
            continue
        srcs = sorted({x for x, _ in c})
        held = [x for x in srcs if is_source(x, TEST_ONLY_SOURCES + BRANCH_SOURCES)]
        if held and len(srcs) > 1:
            raise ShardError(f"game {g[1]}: in sources {srcs} including test-only or branch {held}; settle which copy to keep first (040-R20)")
        kept[g] = min(c, key=lambda x: (-(keys[x[1]].cmd_len if keys.get(x[1]) else 0), x))
    out = {}
    for i, r in enumerate(rows):
        h = r.sha256.lower()
        k = kept.get(game(h))
        if k is None or k == (r.src, h):
            continue
        if k[1] == h:
            out[i] = f"duplicate game in another source (040-R20): kept in source {k[0]}"
        elif keys[h].cmd_sha == keys[k[1]].cmd_sha:
            out[i] = f"duplicate game content (040-R20): same game as {k[1]} kept in source {k[0]}"
        else:
            out[i] = f"shorter save of the same game (040-R20): commands are the start of {k[1]} kept in source {k[0]}"
    return out


def commands_reader(rows: list[Row], keys: dict[str, GameKey | None], root: Path):
    rel = {}
    for r in rows:
        h = r.sha256.lower()
        k = keys.get(h)
        if k is not None:
            rel.setdefault((k.ident, k.cmd_sha), (r.rel, h))

    @functools.cache
    def read(ident: str, cmd_sha: str) -> bytes:
        p, h = rel[(ident, cmd_sha)]
        return game_commands(rp.parse(_read_checked(root, p, h)))

    return read


def cut_torn_tail(log: Path) -> None:
    if not log.is_file():
        return
    data = log.read_bytes()
    cut = data.rfind(b"\n") + 1
    if cut != len(data):
        with open(log, "r+b") as f:
            f.truncate(cut)
            f.flush()
            os.fsync(f.fileno())


def logged_final(log: Path) -> dict[tuple[str, int], str]:
    done = {}
    if not log.is_file():
        return done
    for ln in log.read_bytes().split(b"\n"):
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        key = (d.get("rel"), d.get("perspective_player_id"))
        why = d.get("why") or ""
        if d.get("status") in ("filtered", "desync") and "040-R20" not in str(why):
            done[key] = d["status"]
        elif d.get("status") in ("written", "done"):
            done.pop(key, None)
    return done


def on_shared(p: Path) -> bool:
    s = str(p)
    if s.startswith("\\\\") or s.startswith("//"):
        return True
    shared = os.environ.get("URANIUM_SHARED_DIR", "")
    if not shared:
        return False
    try:
        p.resolve().relative_to(Path(shared).resolve())
        return True
    except (ValueError, OSError):
        return False


PER_ROW_ERRORS = (ShardError, rp.ReplayError, OSError, ValueError, KeyError, IndexError, struct.error, cpp.NativeError)
ATTEMPTS = 3


def tries(fn, attempts: int = ATTEMPTS) -> dict:
    for n in range(1, attempts + 1):
        try:
            return fn()
        except rp.ReplayError as e:
            return {"status": "filtered", "why": f"unplayable replay (040-R30): {e}", "fault": True}
        except ReplayFault as e:
            return {"status": "filtered", "why": f"replay fault (040-R30): {e}", "fault": True}
        except (TransientError, OSError) as e:
            what = f"{type(e).__name__}: {e}"
            if n == attempts:
                return {"status": "error", "why": what}
            print(f"[build] {what}; retry {n + 1} of {attempts}", file=sys.stderr, flush=True)
    raise ShardError("no row result")


def folder_stamps(out: Path, work: Path) -> tuple[bool, dict[Path, dict | None]]:
    out, work = out.resolve(), work.resolve()
    started = ((out / INDEX).is_file() and (out / INDEX).stat().st_size > len(INDEX_MAGIC) + 4) or (
        (work / "build_log.jsonl").is_file() and (work / "build_log.jsonl").stat().st_size > 0)
    stamps = {}
    for d in dict.fromkeys((out, work)):
        f = d / automation.STAMP_NAME
        stamps[d] = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
    return started, stamps


def human_entries(out: Path) -> int:
    from . import Reader

    r = Reader(out)
    return sum(1 for e in r.entries if is_source(str(r.meta(e).get("src", "")), HUMAN_SOURCES))


def lists_cutover(lists: dict, out: Path, work: Path) -> None:
    started, stamps = folder_stamps(out, work)
    for d, have in stamps.items():
        if (have is None and started) or (have is not None and have != lists):
            raise ShardError(f"{d} was built with {'another' if have else 'no recorded'} automation account list: "
                             "start a new --out and --work (040-R28)")
    for d in stamps:
        d.mkdir(parents=True, exist_ok=True)
        (d / automation.STAMP_NAME).write_text(json.dumps(lists, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None, guard=None) -> int:
    from uranium import env

    from .publish import publish

    env.load()
    p = argparse.ArgumentParser(prog="python -m uranium.shard.build", description=__doc__)
    p.add_argument("--manifest", required=True, type=Path,
                   help="TSV: src, path under --root, sha256, perspective player id, then optional: time limit frames (040-R21), "
                        "recorded winner player id (040-R8), teacher kind (040-R21), plan path under --root, trunk game id (branch games, 048-R13), "
                        "BC exclusion reason (empty = not excluded, 040-R30), branch decision live frame f_t (branch games, 040-R5, 051-R10)")
    p.add_argument("--root", type=Path, default=None, help="root of manifest paths (default URANIUM_SHARED_DIR)")
    p.add_argument("--out", required=True, type=Path, help="local bundle folder (not on the shared drive, 040-R17)")
    p.add_argument("--work", required=True, type=Path, help="local work folder")
    p.add_argument("--check-rate", type=float, default=CHECK_RATE_FULL, help="share of perspectives replayed twice (040-R8: sample 1, full 0.05)")
    p.add_argument("--part", default="0/1", help="i/n: rows whose index mod n == i (duplicates judged on the whole manifest: within a source by its sorted file list, across sources and same-game copies the longest game commands, then the first source name, then the first sha256, keeps the game; shorter saves only in human sources, 040-R20)")
    p.add_argument("--content-keys", type=Path, default=None,
                   help="sha256 to game identity header fields and game commands (no chat or leave) hash table, resumable; build it once on one host and share it (default <work>/content_keys_v3.tsv, 040-R20)")
    p.add_argument("--retry-skipped", action="store_true", help="replay rows logged as filtered or desync again")
    p.add_argument("--publish", type=Path, default=None, help="shared folder: verified copy when every row is final (040-R17)")
    p.add_argument("--allow-errors", action="store_true", help="publish without the rows that ended in error; they are listed in publish.json")
    p.add_argument("--records", type=Path, default=None,
                   help="round folder (games.jsonl, results.jsonl, records/): each row gets the decisions its model made in the game, index format 3 "
                        "(048-R6)")
    p.add_argument("--teacher", type=Path, default=None,
                   help="relabel output folder (games/<sha256>_<player>/teacher.zst, done.jsonl): rows with a teacher kind get its teacher "
                        "column (041-R22 ②, 048-R7, index format 2)")
    p.add_argument("--stop-on-error", action="store_true",
                   help=f"a replay's own fault (unreadable replay, player slots) ends the row filtered, a timeout or file error is tried "
                        f"{ATTEMPTS} times, any other error or a desync stops the build, that row unrecorded; {FILTER_STREAK} replayed rows "
                        "in a row filtered for the same reason (replay fault or filter) stop it too, unrecorded (041-R22 ②)")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)
    part, parts = (int(x) for x in a.part.split("/"))
    if not 0 <= part < parts:
        p.error("--part must be i/n with 0 <= i < n")
    if on_shared(a.out):
        p.error("--out is on the shared drive; build locally and use --publish (040-R17)")
    if a.publish is not None and (a.publish / INDEX).exists():
        p.error(f"{a.publish} already holds a published bundle folder")
    root = a.root or Path(os.environ.get("URANIUM_SHARED_DIR", ""))
    cfg = PlayConfig.from_env()
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    log = a.work / "build_log.jsonl"
    rows = [Row.parse(ln) for ln in a.manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = None
    if a.records is not None:
        try:
            records = decisions.Records(a.records)
            gone = records.missing(game_number(r.rel) for r in rows)
        except (ShardError, OSError, KeyError, ValueError) as e:
            p.error(f"{a.records}: {e}")
        if gone:
            p.error(f"{len(gone)} of {len(rows)} games have no decision record, first game {gone[0]}: a round is built with the records of all "
                    f"its games or none (048-R6)")
    accounts = scanned = lists = None
    started, stamps = folder_stamps(a.out, a.work)
    if any(is_source(r.src, HUMAN_SOURCES) for r in rows) or any(s is not None for s in stamps.values()):
        for lst in (automation.ACCOUNT_LIST, automation.SCANNED_LIST):
            if not (root / lst).is_file():
                p.error(f"{root / lst} not found: human sources need the automation lists, run python -m uranium.shard.automation (040-R28)")
        try:
            accounts, scanned, lists = automation.load_lists(root / automation.ACCOUNT_LIST, root / automation.SCANNED_LIST,
                                                             root / automation.LISTS_STAMP)
            lists_cutover(lists, a.out, a.work)
        except ShardError as e:
            p.error(str(e))
    elif started and a.out.is_dir() and human_entries(a.out):
        p.error(f"{a.out} holds human-source games built with no recorded automation account list: start a new --out and --work (040-R28)")
    dup = duplicates(rows)
    try:
        keys = content_keys(rows, root, a.content_keys or a.work / CONTENT_KEYS_FILE)
        xdup = other_copies(rows, keys, commands_reader(rows, keys, root))
    except (ShardError, cpp.NativeError) as e:
        p.error(str(e))
    teachers = None
    if a.teacher is not None:
        try:
            teachers = TeacherLabels(a.teacher)
        except (ShardError, OSError, KeyError) as e:
            p.error(str(e))
    errors: list[dict] = []
    picked = [i for i in range(len(rows)) if i % parts == part][:a.limit]
    if teachers is not None:
        from .relabel import versions

        try:
            stale = teachers.stale([f"{rows[i].sha256.lower()}_{rows[i].player_id}" for i in picked if rows[i].teacher], versions(cfg))
        except (OSError, ValueError) as e:
            p.error(f"{a.teacher}: teacher.json unreadable ({e})")
        if stale:
            p.error(f"{len(stale)} relabels were made with another relabel format or source than this build "
                    f"(first {stale[0]}): relabel again into an empty folder (041-R22 ②)")
    streak = FilterStreak()

    def emit(out: dict) -> None:
        if out["status"] == "error":
            errors.append({k: out[k] for k in ("i", "src", "rel", "sha256", "perspective_player_id", "why")})
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(json.dumps({k: out[k] for k in ("i", "src", "status", "total_s") if k in out}), flush=True)

    with BundleFolder(a.out, None if records is None else RECORD_VERSION) as folder:
        cut_torn_tail(log)
        skip = {} if a.retry_skipped else logged_final(log)
        for i in picked:
            if guard is not None and not guard():
                print(json.dumps({"stopped": "lock lost (061-R5)", "at": i}), flush=True)
                return 3
            row = rows[i]
            src, rel, sha_hex, pid = row.src, row.rel, row.sha256, row.player_id
            t0 = time.monotonic()
            played = False
            if i in xdup:
                out = {"status": "filtered", "why": xdup[i]}
            elif i in dup:
                out = {"status": "filtered", "why": f"duplicate file in this source (040-R20): same file as global index {dup[i]}"}
            elif scanned is not None and is_source(src, HUMAN_SOURCES) and sha_hex.lower() not in scanned:
                out = {"status": "error", "why": "replay not in the automation scan: run python -m uranium.shard.automation (040-R28)"}
            elif (rel, pid) in skip:
                out = {"status": "skipped", "why": f"logged {skip[(rel, pid)]} (--retry-skipped to replay)"}
            else:
                try:
                    data = (root / rel).read_bytes()
                    if hashlib.sha256(data).hexdigest() != sha_hex:
                        raise ShardError("sha256 differs from manifest")
                    if teachers is not None and is_source(src, ("dagger",)) and not row.teacher:
                        raise ShardError("DAgger row without a teacher kind (041-R22 ②)")
                    label = teachers.label(sha_hex, pid) if teachers is not None and row.teacher else None
                    if isinstance(label, str):
                        out = {"status": "filtered", "why": label}
                    else:
                        record = records.read(game_number(rel)) if records is not None else None
                        plan = {}
                        if row.plan:
                            plan = {"path": row.plan, "sha256": hashlib.sha256((root / row.plan).read_bytes()).hexdigest()}

                        def one():
                            return build_perspective(
                                data, src, pid, folder, cfg, a.work / "p", check_selected(sha_hex, a.check_rate), row.time_limit,
                                row.recorded_winner_id, teacher=row.teacher, plan=plan, trunk=row.trunk, bc_excluded=row.bc_excluded,
                                branch_frame=row.branch_frame, record_delay=row.record_delay, accounts=accounts, teacher_label=label,
                                record=record)

                        played = True
                        out = tries(one) if a.stop_on_error else one()
                except rp.ReplayError as e:
                    out = {"status": "filtered", "why": f"unplayable replay (040-R30): {e}"}
                except PER_ROW_ERRORS as e:
                    out = {"status": "error", "why": f"{type(e).__name__}: {e}"}
            out.update({"i": i, "src": src, "rel": rel, "sha256": sha_hex, "perspective_player_id": pid, "total_s": time.monotonic() - t0})
            if not a.stop_on_error:
                emit(out)
                continue
            if out["status"] == "error":
                emit(out)
                print(json.dumps({"stopped": f"row error, not a replay fault: {RESUME_HINT}", "at": i, "why": out["why"]}, ensure_ascii=False),
                      flush=True)
                return 1
            if out["status"] == "desync":
                print(json.dumps({"stopped": f"desync, not a replay fault, so the row is not recorded: {RESUME_HINT}", "at": i,
                                  "why": out["why"]}, ensure_ascii=False), flush=True)
                return 1
            try:
                counted = out.pop("fault", False) or (played and out["status"] == "filtered")
                held = streak.hold(f"{out['status']}: {out['why']}", out) if counted else streak.release() + [out]
            except ShardError as e:
                print(json.dumps({"stopped": str(e), "at": i}, ensure_ascii=False), flush=True)
                return 1
            for x in held:
                emit(x)
        for x in streak.release():
            emit(x)
    if a.publish is None:
        return 0
    if lists is None and human_entries(a.out):
        print(json.dumps({"publish": "refused", "why": "human-source games without an automation account list stamp (040-R28)"}), flush=True)
        return 1
    if (errors and not a.allow_errors) or a.limit is not None:
        print(json.dumps({"publish": "skipped", "errors": errors, "limited": a.limit is not None}, ensure_ascii=False), flush=True)
        return 1
    record = {"manifest_sha256": hashlib.sha256(a.manifest.read_bytes()).hexdigest(), "part": a.part, "rows": len(picked),
              "excluded_errors": errors, "automation_lists": lists}
    if guard is not None and not guard():
        print(json.dumps({"publish": "stopped", "why": "lock lost (061-R5)"}), flush=True)
        return 3
    try:
        publish(a.out, a.publish, record=record, work=a.work / "publish_verify", guard=guard)
    except ShardError as e:
        print(str(e), file=sys.stderr)
        return 1
    print(json.dumps({"publish": str(a.publish)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
