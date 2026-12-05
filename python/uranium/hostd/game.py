import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from uranium.hostd.config import Config, oss_module
from uranium.hostd.control import MAPS, GameSpec

PLAYER_NAME_PREFIX = "uranium-p"
MAX_PLAYER_NAME = 24
BRIDGE_EXT_VAR = "URANIUM_BRIDGE_EXT"
MAX_FRAMES_VAR = "URANIUM_MAX_FRAMES"
FIRST_READY_S = 20.0
OSS_EXIT_GRACE_S = 180
POLL_S = 0.1


@dataclass
class Result:
    game_id: int
    outcome: str
    reason: str = ""
    exit_codes: list = field(default_factory=lambda: [None, None])
    wall_s: int = 0
    replay: bytes | None = None


def bwapi_save_path(p: Path) -> str:
    s = str(p)
    return s[2:] if sys.platform == "win32" and len(s) > 1 and s[1] == ":" else s


def replay_file(spec: GameSpec, replay_dir: Path) -> Path:
    return replay_dir / f"g{spec.game_id}-s{'x' if spec.seed is None else spec.seed}-p0.rep"


def take_replay(cfg: Config, spec: GameSpec, work: Path) -> bytes | None:
    if not spec.save_replay:
        return None
    path = replay_file(spec, cfg.replay_dir or work)
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if cfg.replay_dir is None:
        path.unlink(missing_ok=True)
    return data


def player_name(spec: GameSpec, slot: int) -> str:
    name = spec.players[slot].name
    if name is None:
        return f"{PLAYER_NAME_PREFIX}{slot}"
    out = f"p{slot}-"
    for c in name:
        if len((out + c).encode("utf-8")) > MAX_PLAYER_NAME:
            break
        out += c
    return out


def is_bridge(spec: GameSpec, slot: int) -> bool:
    return spec.players[slot].kind == "bridge"


def launcher_max_frames(spec: GameSpec, slot: int) -> bool:
    return is_bridge(spec, slot) or not any(is_bridge(spec, s) for s in range(len(spec.players)))


def launcher_env(cfg: Config, spec: GameSpec, slot: int, module: Path, replay_dir: Path) -> dict:
    p = spec.players[slot]
    env = {
        "URANIUM_DATA_DIR": str(cfg.data_dir),
        "OPENBW_ENABLE_UI": "0",
        "BWAPI_CONFIG_AI__AI": str(module),
        "BWAPI_CONFIG_AUTO_MENU__AUTO_MENU": "LAN",
        "BWAPI_CONFIG_AUTO_MENU__MAP": str(cfg.maps_dir / MAPS[spec.map]),
        "BWAPI_CONFIG_AUTO_MENU__RACE": p.race,
        "BWAPI_CONFIG_AUTO_MENU__GAME_TYPE": "MELEE",
        "BWAPI_CONFIG_AUTO_MENU__WAIT_FOR_MIN_PLAYERS": "2",
        "BWAPI_CONFIG_AUTO_MENU__AUTO_RESTART": "OFF",
        "URANIUM_OPENBW_DROP_TIMEOUT_MS": str(cfg.drop_timeout_ms),
        "BWAPI_CONFIG_AUTO_MENU__SAVE_REPLAY": bwapi_save_path(replay_file(spec, replay_dir)) if spec.save_replay and slot == 0 else "",
        "URANIUM_GAME_ID": str(spec.game_id),
        "URANIUM_LAN_SLOT": str(slot),
        "BWAPI_CONFIG_AUTO_MENU__CHARACTER_NAME": player_name(spec, slot),
        "URANIUM_PRIVILEGED": "1" if spec.privileged else "0",
    }
    if launcher_max_frames(spec, slot):
        env[MAX_FRAMES_VAR] = str(spec.max_frames)
    if p.kind == "bridge":
        env["URANIUM_AGENT_ADDR"] = p.agent_addr
        env[BRIDGE_EXT_VAR] = "1"
    if spec.seed is not None:
        env["URANIUM_SEED"] = str(spec.seed)
    return env


def process_env(base: dict, cfg: Config, spec: GameSpec, slot: int, module: Path, replay_dir: Path, lan_env: dict) -> dict:
    env = dict(base)
    if not is_bridge(spec, slot):
        env.pop(BRIDGE_EXT_VAR, None)
    if not launcher_max_frames(spec, slot):
        env.pop(MAX_FRAMES_VAR, None)
    env.update(launcher_env(cfg, spec, slot, module, replay_dir))
    env.update(lan_env)
    return env


def module_for(cfg: Config, spec: GameSpec, slot: int) -> tuple[Path, Path | None]:
    p = spec.players[slot]
    if p.kind == "bridge":
        return cfg.bridge_lib, None
    d = cfg.oss_bot_dir(p.bot)
    if d is None:
        raise RuntimeError(f"unknown OSS bot `{p.bot}`")
    return oss_module(d), d / "bwapi-data"


def tail(path: Path, lines: int) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    v = [ln for ln in text.splitlines() if ln.strip()]
    return " | ".join(v[-lines:])


def config_key(spec: GameSpec) -> str:
    def p(i: int) -> str:
        pl = spec.players[i]
        return f"{pl.race}/{'bridge' if pl.kind == 'bridge' else 'oss:' + pl.bot}"

    return f"{spec.map}|{p(0)}|{p(1)}"


def run(cfg: Config, platform, spec: GameSpec, stop, base_env=None) -> Result:
    base_env = dict(os.environ if base_env is None else base_env)
    started = time.monotonic()
    work = cfg.work_dir / f"g{spec.game_id}"
    shutil.rmtree(work, ignore_errors=True)
    lan = platform.lan_setup(spec.game_id)
    children, logs, files = [], [], []
    outcome, reason = None, ""
    try:
        for slot in range(2):
            pdir = work / f"p{slot}"
            (pdir / "bwapi-data").mkdir(parents=True, exist_ok=True)
            module, data = module_for(cfg, spec, slot)
            if data is not None and data.is_dir():
                shutil.copytree(data, pdir / "bwapi-data", dirs_exist_ok=True)
            log = pdir / "launcher.log"
            f = open(log, "wb")
            files.append(f)
            env = process_env(base_env, cfg, spec, slot, module, cfg.replay_dir or work, lan.env[slot])
            children.append(platform.spawn([str(cfg.launcher())], pdir, env, f))
            logs.append(log)
            if slot == 0 and not platform.wait_first_ready(lan, FIRST_READY_S):
                raise RuntimeError(f"first launcher did not open its LAN endpoint within {FIRST_READY_S:.0f} s")
    except Exception as e:
        outcome, reason = "Aborted", f"{type(e).__name__}: {e}"
    codes = [None, None]
    done = [False, False]
    oss_exit_deadline = None
    while outcome is None:
        for i, c in enumerate(children):
            if not done[i] and c.poll() is not None:
                done[i], codes[i] = True, c.returncode
                if codes[i] == 0 and is_bridge(spec, i) and spec.players[1 - i].kind == "oss":
                    oss_exit_deadline = time.monotonic() + OSS_EXIT_GRACE_S
        if any(code not in (None, 0) for code in codes):
            outcome, reason = "Aborted", f"launcher exit codes {codes}; p0: {tail(logs[0], 3)} ; p1: {tail(logs[1], 3)}"
        elif all(done):
            outcome = "Finished"
        elif time.monotonic() - started > spec.wall_timeout_s:
            outcome = "Timeout"
        elif stop():
            outcome = "Stopped"
        elif oss_exit_deadline is not None and time.monotonic() >= oss_exit_deadline:
            outcome = "Aborted"
            reason = f"OSS launcher p{done.index(False)} did not exit within {OSS_EXIT_GRACE_S} s after bridge launcher exited"
        else:
            time.sleep(POLL_S)
    for i, c in enumerate(children):
        if done[i]:
            platform.reap(c)
        else:
            platform.kill_tree(c)
    for f in files:
        f.close()
    platform.release(lan)
    return Result(spec.game_id, outcome, reason, codes, int(time.monotonic() - started), take_replay(cfg, spec, work))
