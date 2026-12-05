"""Measure how many concurrent games this host sustains (020-R10): `python -m uranium calibrate`, resumable per step."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from uranium.fsutil import write_durable
from uranium.hostd.config import CALIBRATION_FILE
from uranium.runner import report, run
from uranium.runner.plan import HostEntry

TARGET_US = 300.0
PAIRS = (("terran", "protoss"), ("terran", "zerg"), ("protoss", "zerg"))
SEED_BASE = 50_000
HOSTD_UP_S = 20.0


@dataclass
class Step:
    games: int
    sessions: int
    aborted: int
    serialize_p99_median_us: float
    serialize_p99_max_us: float
    engine_fps_p50: float
    throughput_fps: float

    def passes(self) -> bool:
        return self.aborted == 0 and self.sessions > 0 and self.serialize_p99_median_us <= TARGET_US


def recommend(steps: list[Step]) -> int:
    best = 1
    for s in steps:
        if not s.passes():
            break
        best = s.games
    return best


def median(v: list[float]) -> float:
    if not v:
        return float("nan")
    v = sorted(v)
    return v[len(v) // 2]


def summarize(games: int, sessions: list[dict], outcomes: list[dict], wall_s: float) -> Step:
    p99, fps, frames = [], [], 0.0
    for s in sessions:
        st = s.get("stats") or {}
        if isinstance(st.get("serialize_us_p99"), (int, float)):
            p99.append(float(st["serialize_us_p99"]))
        gf, gt = st.get("game_frames"), st.get("game_time_ms")
        if isinstance(gf, (int, float)) and isinstance(gt, (int, float)) and gt > 0:
            fps.append(gf / (gt / 1e3))
        if s.get("slot") == 0 and isinstance(s.get("end_frame"), int):
            frames += s["end_frame"]
    aborted = sum(1 for g in outcomes if g.get("outcome") != "Finished")
    return Step(games, len(sessions), aborted, median(p99), max(p99, default=0.0), median(fps), frames / wall_s if wall_s > 0 else 0.0)


def step_plan(n: int, frames: int) -> str:
    total = 2 * n
    out = [f'name = "calibrate-n{n}"', f"seed_base = {SEED_BASE}", f"max_frames = {frames}", "wall_timeout_s = 600", ""]
    for i, (a, b) in enumerate(PAIRS):
        games = total // 3 + (1 if i < total % 3 else 0)
        if games:
            out += ["[[matchup]]", 'map = "both"', f"games = {games}", f'p0 = {{ kind = "t0", race = "{a}" }}', f'p1 = {{ kind = "t0", race = "{b}" }}', ""]
    return "\n".join(out)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def spawn_hostd(n: int, addr: str, d: Path) -> subprocess.Popen:
    env = dict(os.environ, URANIUM_HOSTD_LISTEN=addr, URANIUM_HOSTD_MAX_GAMES=str(n), URANIUM_HOSTD_WORK_DIR=str(d / "games"))
    log = open(d / "hostd.log", "ab")
    child = subprocess.Popen([sys.executable, "-m", "uranium", "hostd", "serve"], env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    log.close()
    end = time.monotonic() + HOSTD_UP_S
    while time.monotonic() < end:
        if child.poll() is not None:
            break
        try:
            run.capabilities(addr)
            return child
        except (OSError, run.RunError, EOFError):
            time.sleep(0.1)
    stop_hostd(child)
    raise run.RunError(f"hostd did not come up; see {d / 'hostd.log'}")


def stop_hostd(child: subprocess.Popen) -> None:
    child.kill()
    child.wait()


def table(steps: list[Step]) -> str:
    out = ["| games | sessions | aborted | bridge p99 median (us) | max (us) | engine fps p50 | throughput (frames/s) | pass |",
           "|---|---|---|---|---|---|---|---|"]
    for s in steps:
        out.append(f"| {s.games} | {s.sessions} | {s.aborted} | {s.serialize_p99_median_us:.0f} | {s.serialize_p99_max_us:.0f} | {s.engine_fps_p50:.0f} | "
                   f"{s.throughput_fps:.0f} | {'yes' if s.passes() else 'no'} |")
    return "\n".join(out) + "\n"


def calibration_toml(best: int, cores: int, frames: int, steps: list[Step]) -> str:
    out = [f"max_games = {best}", f'measured_at = "{datetime.now(timezone.utc).strftime("%Y-%m-%d")} UTC"', f"cores = {cores}",
           f'criterion = "serialize_p99_median_us <= {TARGET_US}"', f"frames_per_game = {frames}"]
    for s in steps:
        out += ["", "[[step]]"] + [f"{k} = {json.dumps(v if v == v else 0.0)}" for k, v in asdict(s).items()]
    return "\n".join(out) + "\n"


def run_step(n: int, frames: int, d: Path) -> Step:
    done = d / "step.json"
    if done.is_file():
        return Step(**json.loads(done.read_text(encoding="utf-8")))
    d.mkdir(parents=True, exist_ok=True)
    pf = d / "step.toml"
    if not pf.is_file():
        write_durable(pf, step_plan(n, frames).encode("utf-8"))
    out = d / "out"
    if out.exists():
        shutil.rmtree(out)
    addr = f"127.0.0.1:{free_port()}"
    child = spawn_hostd(n, addr, d)
    try:
        t = time.monotonic()
        left = run.run_plan(pf, out, [HostEntry(addr, n)], {"listen": "127.0.0.1:0"}, install_signals=False)
        wall = time.monotonic() - t
    finally:
        stop_hostd(child)
    games = run.read_records(out / "games.jsonl")
    step = summarize(n, report.lines(out / "results.jsonl"), games, wall)
    step.aborted += left
    write_durable(done, json.dumps(asdict(step)).encode("utf-8"))
    return step


def calibrate(cache: Path, max_games: int | None, frames: int, fresh: bool) -> int:
    cores = os.cpu_count() or 2
    top = max(1, max_games or cores)
    work = cache / "calibrate"
    if fresh and work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    meta = work / "settings.json"
    want = {"frames": frames}
    if meta.is_file() and json.loads(meta.read_text(encoding="utf-8")) != want:
        raise run.RunError(f"{work} was measured with other settings {meta.read_text(encoding='utf-8')}; use --fresh")
    write_durable(meta, json.dumps(want).encode("utf-8"))
    run.log(f"[calibrate] {cores} logical cores, trying 1..{top} concurrent games, {frames} frames per game")
    steps = []
    for n in range(1, top + 1):
        s = run_step(n, frames, work / f"n{n}")
        run.log(f"[calibrate] {n} games: bridge p99 median {s.serialize_p99_median_us:.0f}us (max {s.serialize_p99_max_us:.0f}), aborted {s.aborted}, "
                f"{s.throughput_fps:.0f} frames/s -> {'pass' if s.passes() else 'fail'}")
        steps.append(s)
        if not s.passes():
            break
    best = recommend(steps)
    if not steps[0].passes():
        run.log(f"[calibrate] warning: even 1 game misses the {TARGET_US:.0f}us target; using 1")
    path = cache / CALIBRATION_FILE
    write_durable(path, calibration_toml(best, cores, frames, steps).encode("utf-8"))
    print(table(steps))
    print(f"recommended concurrent games: {best} (written to {path})")
    print("hostd uses it on its next start unless URANIUM_HOSTD_MAX_GAMES is set.")
    return 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium calibrate", description=__doc__)
    p.add_argument("--max", type=int, help="largest concurrency to try (default: logical cores)")
    p.add_argument("--frames", type=int, default=8000, help="frame limit per game")
    p.add_argument("--fresh", action="store_true", help="drop earlier step results and measure again")
    a = p.parse_args(argv)
    cache = os.environ.get("URANIUM_CACHE_DIR", "").strip()
    if not cache:
        print("Error: URANIUM_CACHE_DIR is not set: add it to .env (see .env.example, 020-R10)", file=sys.stderr)
        return 2
    try:
        return calibrate(Path(cache), a.max, a.frames, a.fresh)
    except (run.RunError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
