"""DAgger round game generation (041-R22 ①, 041-R40, 020-R23): `python -m uranium dagger-round plan|play|merge|status|monitor`.

plan: round R plan from config/plans/dagger_round.toml (seed_base 41,000,000 + 1,000 x R, model checkpoint), seed check (050-R19), split into parts.
play: runs parts on this inference host (own hostd + inference server), one part at a time under a shared drive lock (061-R5), per-game resume (020-R23),
  a finished game that lost an agent session mid-game or has no replay or decision record is left out and the next part starts; the next play plays it again,
  3 times at most, then the round ends without it; a game over its wall-clock limit with our session unfinished is left out without another try;
  more such games than 1% of the round (at least 1) end in an error instead,
  and the next play plays each of them once more (041-R40).
merge: part records into the round folder (games.jsonl, results.jsonl, replays, summary.md, games with a lost session, no replay or no decision record left out, DONE when every game
  has a final record or was given up, redo.json when too many were given up).
monitor: inference host memory samples (MemAvailable, GPU, inference server RSS), warning under 4 GiB (041-R22 ①).
"""

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from uranium import decisions
from uranium.fsutil import write_durable
from uranium.runner import report, run, seeds
from uranium.runner.plan import HostEntry, Plan, PlanError, hosts_file, load_hosts, load_plan, parse_plan

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / "config" / "plans" / "dagger_round.toml"
SEED_ORIGIN = 41_000_000
SEED_STRIDE = 1_000
ROUNDS = 5
MAX_FRAMES = 14_400
DEFAULT_PARTS = 2
WARN_MB = 4096
SAMPLE_S = 2.0
WARN_EVERY_S = 60.0
INFER_READY_S = 900.0
INFO = "round.json"
REDO = "redo.json"
GIVE_UP_PERCENT = 1
LOST_EXIT = 3
MERGE_WAIT_STALES = 3


class RoundError(RuntimeError):
    pass


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def seed_base(r: int) -> int:
    return SEED_ORIGIN + SEED_STRIDE * r


def round_dict(template: dict, r: int, checkpoint: str) -> dict:
    d = copy.deepcopy(template)
    d["name"] = f"dagger-r{r}"
    d["seed_base"] = seed_base(r)
    for m in d.get("matchup", []):
        for side in ("p0", "p1"):
            if isinstance(m.get(side), dict) and m[side].get("kind") == "model":
                m[side]["checkpoint"] = checkpoint
    return d


def check_round(d: dict, plan: Plan, r: int, ranges: list) -> list[str]:
    errors = []
    if not 1 <= r <= ROUNDS:
        errors.append(f"round {r} outside 1..{ROUNDS} (041-R22 ⑤)")
    if "seeds" in d or plan.same_seed:
        errors.append("round template must not set seeds or same_seed (seed_base per round)")
    if plan.games() >= SEED_STRIDE:
        errors.append(f"{plan.games()} games do not fit the seed block of {SEED_STRIDE} per round")
    for i, m in enumerate(plan.matchups):
        if m.p0.kind != "model" or m.p0.sample != "stochastic":
            errors.append(f"matchup {i}: p0 must be the model with sample = \"stochastic\" (041-R38, D18)")
        if m.p1.kind == "model":
            errors.append(f"matchup {i}: p1 must not be a model")
        if m.map not in ("fighting_spirit", "circuit_breaker") or m.p1_random_ratio:
            errors.append(f"matchup {i}: needs one fixed map and no p1_random_ratio to split into parts")
    if plan.max_frames != MAX_FRAMES:
        errors.append(f"round games end at {MAX_FRAMES} frames (10 min, 041-R22 ①), plan has {plan.max_frames}")
    if not plan.concede:
        errors.append("round plans concede collapsed games (020-R18, K285)")
    if not plan.save_replay:
        errors.append("round plans keep replays for the relabel (041-R22 ②)")
    if plan.host_games is None:
        errors.append("round plans fix host_games (041-R22 ①)")
    errors += seeds.check_seeds(plan.all_seeds(), "dagger", ranges)
    return errors


def matchup_of(plan: Plan) -> list[int]:
    out = []
    for i, m in enumerate(plan.matchups):
        out += [i] * m.games
    return out


def split(d: dict, plan: Plan, parts: int) -> list[tuple[dict, list[int]]]:
    if parts < 1:
        raise RoundError("parts must be at least 1")
    out = []
    for k in range(1, parts + 1):
        ms, nums, n = [], [], 0
        for md, m in zip(d["matchup"], plan.matchups):
            mine = [n + g + 1 for g in range(m.games) if (n + g) % parts == k - 1]
            n += m.games
            if mine:
                ms.append({**md, "games": len(mine)})
                nums += mine
        part = {key: v for key, v in d.items() if key not in ("matchup", "seed_base", "name", "bot_host_games")}
        bots = {m[side].get("name") for m in ms for side in ("p0", "p1") if m[side].get("kind") == "oss"}
        limits = {b: v for b, v in d.get("bot_host_games", {}).items() if b in bots}
        if limits:
            part["bot_host_games"] = limits
        part = {"name": f"{d['name']}-p{k}", **part, "seeds": [plan.seed_of(x) for x in nums], "matchup": ms}
        out.append((part, nums))
    return out


BARE_KEY = re.compile("[A-Za-z0-9_-]+")


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k if BARE_KEY.fullmatch(k) else json.dumps(k)} = {_value(x)}" for k, x in v.items()) + " }"
    raise RoundError(f"no TOML form for {type(v).__name__}")


def plan_toml(d: dict) -> str:
    lines = [f"{k} = {_value(v)}" for k, v in d.items() if k != "matchup"]
    for m in d["matchup"]:
        lines += ["", "[[matchup]]"] + [f"{k} = {_value(v)}" for k, v in m.items()]
    return "\n".join(lines) + "\n"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def part_dir(rd: Path, k: int) -> Path:
    return rd / "parts" / f"p{k}"


def lock_name(r: int, k: int) -> str:
    return f"dagger-r{r}-p{k}"


@dataclass
class Round:
    dir: Path
    round: int
    checkpoint: str
    parts: list[list[int]]
    plan: Plan
    recorded: bool = False

    def part_plan(self, k: int) -> Path:
        return part_dir(self.dir, k) / "plan.toml"


def build(template_text: str, r: int, checkpoint: str, parts: int, ranges: list | None, check: bool = True) -> tuple[bytes, list[tuple[bytes, list[int]]], Plan]:
    try:
        template = tomllib.loads(template_text)
    except tomllib.TOMLDecodeError as e:
        raise RoundError(f"round template: {e}") from None
    d = round_dict(template, r, checkpoint)
    text = plan_toml(d)
    plan = parse_plan(tomllib.loads(text))
    if check:
        errors = check_round(d, plan, r, ranges)
        if errors:
            raise RoundError("round plan refused: " + "; ".join(errors))
    out = []
    for pd, nums in split(d, plan, parts):
        ptext = plan_toml(pd)
        pplan = parse_plan(tomllib.loads(ptext))
        if pplan.all_seeds() != [plan.seed_of(n) for n in nums]:
            raise RoundError(f"part {pd['name']}: seeds do not follow the round plan")
        out.append((ptext.encode("utf-8"), nums))
    every = sorted(n for _, nums in out for n in nums)
    if every != list(range(1, plan.games() + 1)):
        raise RoundError("parts do not cover every round game exactly once")
    return text.encode("utf-8"), out, plan


def prepare(rd: Path, r: int, checkpoint: str, parts: int, template: Path = TEMPLATE, ranges: list | None = None, check: bool = True) -> Round:
    if check and ranges is None:
        ranges = seeds.load_ranges(seeds.DEFAULT_TABLE)
    text, part_plans, plan = build(Path(template).read_text(encoding="utf-8"), r, checkpoint, parts, ranges, check)
    info_path = rd / INFO
    info = {"round": r, "checkpoint": checkpoint, "seed_base": seed_base(r), "games": plan.games(), "plan_sha256": sha256(text), "decision_records": True,
            "parts": [{"part": k, "plan_sha256": sha256(pt), "games": nums} for k, (pt, nums) in enumerate(part_plans, 1)]}
    if info_path.exists():
        held = json.loads(info_path.read_text(encoding="utf-8"))
        if held | {"decision_records": True} != info:
            raise RoundError(f"{rd} holds round {held.get('round')} with checkpoint {held.get('checkpoint')!r} and {len(held.get('parts', []))} parts; "
                             f"asked round {r} with {checkpoint!r} and {parts} parts (use another --dir)")
        return load(rd)
    rd.mkdir(parents=True, exist_ok=True)
    write_durable(rd / "plan.toml", text)
    for k, (pt, _) in enumerate(part_plans, 1):
        part_dir(rd, k).mkdir(parents=True, exist_ok=True)
        kept = part_dir(rd, k) / "plan.toml"
        if kept.exists() and kept.read_bytes() != pt:
            raise RoundError(f"{kept} holds another part plan")
        write_durable(kept, pt)
    write_durable(info_path, (json.dumps(info, indent=1) + "\n").encode("utf-8"))
    return load(rd)


def load(rd: Path) -> Round:
    path = rd / INFO
    if not path.exists():
        raise RoundError(f"{rd} has no {INFO}: run `dagger-round plan` first")
    info = json.loads(path.read_text(encoding="utf-8"))
    plan_bytes = (rd / "plan.toml").read_bytes()
    if sha256(plan_bytes) != info["plan_sha256"]:
        raise RoundError(f"{rd / 'plan.toml'} changed since the round was planned")
    for p in info["parts"]:
        pp = part_dir(rd, p["part"]) / "plan.toml"
        if sha256(pp.read_bytes()) != p["plan_sha256"]:
            raise RoundError(f"{pp} changed since the round was planned")
    return Round(rd, info["round"], info["checkpoint"], [p["games"] for p in info["parts"]], load_plan(rd / "plan.toml"),
                 bool(info.get("decision_records")))


def meminfo_available_mb(text: str) -> int | None:
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) // 1024
    return None


def status_rss_mb(text: str) -> int | None:
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) // 1024
    return None


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def drm_device() -> Path | None:
    base = Path("/sys/class/drm")
    if not base.is_dir():
        return None
    for d in sorted(base.glob("card[0-9]*/device")):
        if (d / "mem_info_vram_total").exists():
            return d
    return None


def _drm_mb(d: Path | None, name: str) -> int | None:
    if d is None:
        return None
    v = _read(d / name)
    return int(v.strip()) // 1048576 if v and v.strip().isdigit() else None


def windows_available_mb() -> int | None:
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    s = Status()
    s.dwLength = ctypes.sizeof(Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        return None
    return int(s.ullAvailPhys // 1048576)


def nvidia_free_mb() -> int | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    vals = [int(x) for x in r.stdout.split() if x.strip().isdigit()]
    return min(vals) if r.returncode == 0 and vals else None


@dataclass
class Sample:
    ts: float
    mem_avail_mb: int | None
    gpu_free_mb: int | None = None
    vram_used_mb: int | None = None
    gtt_used_mb: int | None = None
    rss_mb: int | None = None

    def low(self, warn_mb: int) -> bool:
        return any(v is not None and v < warn_mb for v in (self.mem_avail_mb, self.gpu_free_mb))


def take_sample(pid: int | None, drm: Path | None, nvidia: bool) -> Sample:
    if sys.platform == "win32":
        avail, rss = windows_available_mb(), None
    else:
        text = _read(Path("/proc/meminfo"))
        avail = meminfo_available_mb(text) if text else None
        st = _read(Path(f"/proc/{pid}/status")) if pid else None
        rss = status_rss_mb(st) if st else None
    vram_total = _drm_mb(drm, "mem_info_vram_total")
    vram_used = _drm_mb(drm, "mem_info_vram_used")
    gpu_free = nvidia_free_mb() if nvidia else None
    return Sample(time.time(), avail, gpu_free, vram_used if vram_total is not None else None, _drm_mb(drm, "mem_info_gtt_used"), rss)


COLUMNS = ("ts", "part", "mem_avail_mb", "gpu_free_mb", "vram_used_mb", "gtt_used_mb", "infer_rss_mb", "low")


def sample_line(s: Sample, part: str, warn_mb: int) -> str:
    cell = lambda v: "-" if v is None else str(v)
    return "\t".join([f"{s.ts:.0f}", part, cell(s.mem_avail_mb), cell(s.gpu_free_mb), cell(s.vram_used_mb), cell(s.gtt_used_mb), cell(s.rss_mb),
                      "1" if s.low(warn_mb) else "0"]) + "\n"


class Monitor:
    def __init__(self, path: Path, every: float = SAMPLE_S, warn_mb: int = WARN_MB, sampler=None):
        self.path, self.every, self.warn_mb = Path(path), every, warn_mb
        self.part, self.pid = "-", None
        self.sampler = sampler or (lambda: take_sample(self.pid, drm_device(), shutil.which("nvidia-smi") is not None))
        self.samples = self.low = 0
        self.min_avail: int | None = None
        self.min_gpu: int | None = None
        self.last_warn = -WARN_EVERY_S
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None

    def tick(self) -> Sample:
        s = self.sampler()
        self.samples += 1
        if s.mem_avail_mb is not None:
            self.min_avail = s.mem_avail_mb if self.min_avail is None else min(self.min_avail, s.mem_avail_mb)
        if s.gpu_free_mb is not None:
            self.min_gpu = s.gpu_free_mb if self.min_gpu is None else min(self.min_gpu, s.gpu_free_mb)
        if s.low(self.warn_mb):
            self.low += 1
            now = time.monotonic()
            if now - self.last_warn >= WARN_EVERY_S:
                self.last_warn = now
                log(f"[dagger] WARNING: inference host memory low: MemAvailable {s.mem_avail_mb} MiB, GPU free {s.gpu_free_mb} MiB, "
                    f"under {self.warn_mb} MiB; lower host_games for the next part or round (041-R22 ①, K488)")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists() or self.path.stat().st_size == 0
        with open(self.path, "a", encoding="utf-8") as f:
            if new:
                f.write("\t".join(COLUMNS) + "\n")
            f.write(sample_line(s, self.part, self.warn_mb))
        return s

    def _loop(self) -> None:
        while not self.stop.is_set():
            try:
                self.tick()
            except OSError as e:
                log(f"[dagger] memory sample not written: {e}")
            self.stop.wait(self.every)

    def start(self) -> "Monitor":
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def close(self) -> None:
        self.stop.set()
        if self.thread is not None:
            self.thread.join(10)

    def line(self) -> str:
        return f"[dagger] memory: {self.samples} samples, MemAvailable min {self.min_avail} MiB, GPU free min {self.min_gpu} MiB, {self.low} under {self.warn_mb} MiB"


def memory_table(rd: Path, warn_mb: int = WARN_MB) -> list[str]:
    files = sorted((rd / "memory").glob("*.tsv")) if (rd / "memory").is_dir() else []
    if not files:
        return []
    out = ["", f"## inference host memory (041-R22 ①: under {warn_mb} MiB lowers host_games)", "",
           "| host | samples | MemAvailable min MiB | GPU free min MiB | inference server RSS max MiB | samples under limit |", "|---|---|---|---|---|---|"]
    for f in files:
        rows = [ln.split("\t") for ln in f.read_text(encoding="utf-8", errors="replace").splitlines()[1:]]
        rows = [r for r in rows if len(r) == len(COLUMNS)]
        col = lambda i: [int(r[i]) for r in rows if r[i].isdigit()]
        mn = lambda v: str(min(v)) if v else "-"
        mx = lambda v: str(max(v)) if v else "-"
        out.append(f"| {f.stem} | {len(rows)} | {mn(col(2))} | {mn(col(3))} | {mx(col(6))} | {sum(r[7] == '1' for r in rows)} |")
    return out


def merge(rd: Path, guard=None) -> dict:
    rnd = load(rd)
    plan = rnd.plan
    owner = matchup_of(plan)
    games: dict[int, dict] = {}
    sessions: list[dict] = []
    copies: list[tuple[Path, Path]] = []
    lost: dict[int, int] = {}
    no_replay: dict[int, int] = {}
    no_record: dict[int, int] = {}
    excused: dict[int, str] = {}
    kept: dict[int, list[Path]] = {}
    merged = (rd / "DONE").exists()
    if merged:
        try:
            (rd / "games.jsonl").stat()
        except FileNotFoundError:
            raise RoundError(f"{rd} is DONE but has no games.jsonl, which names its given up games: check that the part folders still hold their records "
                             "and replays, remove the round DONE and run `dagger-round merge` again (041-R40)") from None
    held = given_up_games(rd) if merged else {}
    gave: dict[int, list[str]] = {}
    for k, nums in enumerate(rnd.parts, 1):
        pd = part_dir(rd, k)
        part_plan = load_plan(rnd.part_plan(k))
        part_records = run.read_records(pd / "games.jsonl")
        part_sessions = [s for s in report.lines(pd / "results.jsonl") if isinstance(s.get("game_id"), int)]
        last = run.last_attempt_sessions(part_sessions)
        ended, missing = run.ended_sessions(last), run.unrecorded(last, pd / "records") if rnd.recorded and not merged else {}
        broken = {g: held[n] for g, n in enumerate(nums, 1) if n in held} if merged else run.given_up(part_plan, part_records, ended, pd / "replays", missing)
        for pg, r in sorted(run.latest(part_records).items()):
            if not 1 <= pg <= len(nums):
                raise RoundError(f"part {k}: game {pg} outside its {len(nums)} games")
            n = nums[pg - 1]
            if r.get("seed") != plan.seed_of(n):
                raise RoundError(f"part {k} game {pg}: seed {r.get('seed')} is not round game {n} seed {plan.seed_of(n)}")
            attempt = int(r.get("hostd_id", pg)) // run.ATTEMPT_STRIDE
            if pg in broken:
                gave[n] = broken[pg]
                r.update({"hostd_outcome": r["outcome"], "outcome": "Aborted", "no_result": broken[pg][-1], "gave_up": broken[pg]})
            elif run.mark_lost(part_plan, r, ended) or (not merged and run.mark_aborted(part_plan, r, ended)):
                lost[n] = run.hostd_id(n, attempt)
            elif not merged and run.mark_no_replay(part_plan, r, pd / "replays"):
                no_replay[n] = run.hostd_id(n, attempt)
            elif run.mark_no_record(r, missing):
                no_record[n] = run.hostd_id(n, attempt)
            elif why := run.excused(part_plan, r, ended):
                excused[n] = r["left_out"] = why
            elif run.is_final(r) and r.get("outcome") == "Finished":
                kept[n] = [rd / "replays" / f"g{n}.rep"] if plan.save_replay else []
                if rnd.recorded:
                    model = [s for s in last if s["game_id"] == r.get("hostd_id", pg) and s.get("policy") == "model"]
                    kept[n] += [rd / "records" / decisions.file_name(n, attempt, int(s["player_index"])) for s in model]
            games[n] = {**r, "game_id": n, "hostd_id": run.hostd_id(n, attempt), "matchup": owner[n - 1], "part": k, "part_game_id": pg,
                        "part_hostd_id": r.get("hostd_id")}
            if "replay" in r:
                games[n]["part_replay"] = games[n].pop("replay")
            src = run.replay_file(pd / "replays", r)
            if run.is_final(r) and r.get("outcome") == "Finished" and src is not None and (not merged or src.exists()):
                copies.append((src, rd / "replays" / f"g{n}.rep"))
        for s in part_sessions:
            hid = s["game_id"]
            attempt, pg = divmod(hid, run.ATTEMPT_STRIDE)
            if 1 <= pg <= len(nums) and nums[pg - 1] not in gave:
                sessions.append({**s, "game_id": run.hostd_id(nums[pg - 1], attempt), "part": k, "part_hostd_id": hid})
                n = nums[pg - 1]
                if decisions.KEY in s and n in games and n not in {*lost, *no_replay, *no_record} and games[n]["hostd_id"] == run.hostd_id(n, attempt):
                    src, dst = (decisions.file_name(g, attempt, int(s["player_index"])) for g in (pg, n))
                    if (pd / "records" / src).exists():
                        copies.append((pd / "records" / src, rd / "records" / dst))
                    elif not merged:
                        raise RoundError(f"part {k} game {pg}: the sessions name a decision record but {pd / 'records' / src} is missing (048-R6)")
    limit, redo = give_up_limit(plan.games()), {} if merged else redo_games(rd)
    owed = run.owed_games(gave, redo)
    over = not merged and len(gave) > limit
    listed = {**{n: len(why) for n, why in gave.items()}, **(redo if owed else {})} if over else redo
    owed = run.owed_games(gave, listed)
    dropped = {*lost.values(), *no_replay.values(), *no_record.values()}
    sessions = [s for s in sessions if s["game_id"] not in dropped]
    check_guard(guard)
    for src, dst in copies:
        data = src.read_bytes()
        if not (dst.exists() and dst.read_bytes() == data):
            dst.parent.mkdir(parents=True, exist_ok=True)
            write_durable(dst, data)
    enc = lambda rows: "".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in rows).encode("utf-8")
    check_guard(guard)
    write_durable(rd / "games.jsonl", enc(games[n] for n in sorted(games)))
    write_durable(rd / "results.jsonl", enc(sessions))
    md = report.write(rd, plan)
    final = sorted(n for n, r in games.items() if run.is_final(r) and n not in {*lost, *no_replay, *no_record, *gave})
    want = list(range(1, plan.games() + 1))
    seeds_ok = sorted(games[n]["seed"] for n in [*final, *gave]) == sorted(plan.all_seeds())
    done = sorted([*final, *gave]) == want and seeds_ok and not owed and not over
    parts_done = [k for k in range(1, len(rnd.parts) + 1) if (part_dir(rd, k) / "DONE").exists()]
    tail = ["", f"- round {rnd.round}: {len(final)} of {plan.games()} games final, parts done {parts_done} of {len(rnd.parts)}, "
            f"checkpoint `{rnd.checkpoint}`, seeds {plan.seed_of(1)}..{plan.seed_of(plan.games())}"]
    for what, out in (("a session lost mid-game", lost), ("finished without a replay", no_replay), ("finished without its decision record", no_record)):
        if out:
            tail.append(f"- {what} (left out, played again by the next play, 041-R40): {len(out)} games: "
                        + ", ".join(f"g{n} (part {games[n]['part']}, {games[n]['hostd_id'] // run.ATTEMPT_STRIDE + 1} tries)" for n in sorted(out)))
    if gave:
        why = lambda n: ", ".join(f"{w} x{gave[n].count(w)}" for w in sorted(set(gave[n])))
        then = f"more than the limit of {limit}, not DONE, {len(owed)} to be played once more" if over else \
            f"{len(owed)} still to be played once more, the limit is {limit}" if owed else "left out for good"
        tail.append(f"- given up after {run.LOST_REDOS} more tries or at the wall-clock limit ({then}, 041-R40): {len(gave)} games: "
                    + ", ".join(f"g{n} (part {games[n]['part']}, {why(n)})" for n in sorted(gave)) + f"; by last reason: {by_reason(gave)}")
    if excused:
        tail.append(f"- left out for good without a count (041-R40): {len(excused)} games: " + ", ".join(f"g{n} ({excused[n]})" for n in sorted(excused)))
    write_durable(rd / "summary.md", (md + "\n".join(tail + memory_table(rd)) + "\n").encode("utf-8"))
    stray = unaccounted(want, games, kept, {*gave, *excused}) if done and not merged else {}
    if listed != redo:
        check_guard(guard)
        write_durable(rd / REDO, (json.dumps({str(n): listed[n] for n in sorted(listed)}) + "\n").encode("utf-8"))
    if stray:
        raise RoundError(f"round {rnd.round} is not DONE: {len(stray)} games are neither in the round nor left out for a known reason: "
                         + ", ".join(f"g{n} ({why})" for n, why in stray.items()) + " (041-R40)")
    if done:
        check_guard(guard)
        write_durable(rd / "DONE", b"")
    return {"round": rnd.round, "games": plan.games(), "final": len(final), "missing": len(want) - len(final) - len(gave), "seeds_ok": seeds_ok,
            "parts_done": parts_done, "lost": sorted(lost), "no_replay": sorted(no_replay), "no_record": sorted(no_record), "gave_up": sorted(gave), "left_out": excused,
            "give_up_limit": limit, "gave_up_by_reason": by_reason(gave), "over_limit": over, "redo_added": listed != redo,
            "to_redo": sorted(owed), "done": done}


def unaccounted(want: list[int], games: dict[int, dict], kept: dict[int, list[Path]], out: set[int]) -> dict[int, str]:
    bad = {}
    for n in want:
        if n in out:
            continue
        if n not in kept:
            r = games.get(n, {})
            bad[n] = f"{r.get('outcome', 'no record')}: {(r.get('detail') or 'no detail')[:160]}"
        elif lack := [p.name for p in kept[n] if not (p.exists() and p.stat().st_size > 0)]:
            bad[n] = f"missing {', '.join(lack)}"
    return bad


def give_up_limit(games: int) -> int:
    return max(1, games * GIVE_UP_PERCENT // 100)


def by_reason(gave: dict[int, list[str]]) -> str:
    last = [why[-1] for why in gave.values()]
    return ", ".join(f"{w} {last.count(w)}" for w in (run.SESSION_LOST, run.REPLAY_MISSING, run.RECORD_MISSING, run.WALL_LIMIT))


def redo_games(rd: Path) -> dict[int, int]:
    try:
        return {int(n): int(c) for n, c in json.loads((rd / REDO).read_text(encoding="utf-8")).items()}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, TypeError, AttributeError) as e:
        raise RoundError(f"{rd / REDO}, the given up games to play once more, cannot be read ({type(e).__name__}: {e}): if the drive is away, run again once it is "
                         "back; if the content is broken, remove the file and run `dagger-round merge`, which lists the given up games again when they are over "
                         "the limit (within the limit they are left out without another try) (041-R40)") from e


def part_redo(rnd: Round, k: int) -> dict[int, int]:
    redo = redo_games(rnd.dir)
    return {g: redo[n] for g, n in enumerate(rnd.parts[k - 1], 1) if n in redo}


def refuse_over_limit(r: dict, always: bool = False) -> None:
    if r["to_redo"] and not r["redo_added"]:
        log(f"[dagger] round {r['round']} is not finished yet: given up games still to be played once more: {r['to_redo']} (041-R40)")
    if r["redo_added"] or (always and r["over_limit"]):
        raise RoundError(f"round {r['round']} is not DONE: {len(r['gave_up'])} of {r['games']} games given up, at most {r['give_up_limit']} may be "
                         f"({r['gave_up_by_reason']}); fix the cause and run `dagger-round play` again, it keeps the finished games and plays each given up "
                         "game once more (041-R40)")


def given_up_games(rd: Path) -> dict[int, list[str]]:
    return {r["game_id"]: r["gave_up"] for r in run.read_records(rd / "games.jsonl") if r.get("gave_up")}


def check_guard(guard) -> None:
    if guard is not None and not guard():
        raise RoundError("the merge lock was taken by another host: run merge again (061-R5)")


def merge_round(cfg, rnd: Round, poll: float = 2.0) -> dict:
    from uranium.storage.lock import LockBusy

    end, said = time.monotonic() + MERGE_WAIT_STALES * cfg.stale_after, None
    while True:
        try:
            lease = acquire(cfg, f"dagger-r{rnd.round}-merge", False, True, poll)
            break
        except (LockBusy, ValueError) as e:
            if time.monotonic() >= end:
                raise RoundError(f"round not merged, its merge lock stayed busy: {e}; run `dagger-round merge` later, "
                                 f"or if no merge is running remove locks/dagger-r{rnd.round}-merge.json first") from None
            if str(e) != said:
                said = str(e)
                log(f"[dagger] waiting to merge: {e}")
            time.sleep(poll)
    fence = Fence(lease, cfg.stale_after)
    beat = Heartbeat(lease, cfg.heartbeat_every, fence.mark_lost)
    try:
        return merge(rnd.dir, fence)
    finally:
        beat.close()
        if not fence.lost.is_set():
            lease.release()


def pid_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        import ctypes

        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok) and code.value == 259
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire(cfg, name: str, take_over: bool, wait: bool, poll: float = 30.0):
    from uranium.storage.lock import NO_TAKE_OVER, Lease, LockBusy, TakeOver, peek_lock

    held = peek_lock(cfg, name)
    if held is not None and held.host == cfg.host and held.pid != os.getpid() and pid_alive(held.pid):
        raise LockBusy(f"{name} is played by pid {held.pid} on this host")
    if take_over:
        return Lease(cfg, name, TakeOver.force())
    try:
        return Lease(cfg, name, NO_TAKE_OVER)
    except LockBusy:
        if not wait:
            raise
    seen = peek_lock(cfg, name)
    log(f"[dagger] {name} is locked by {seen.host if seen else '?'}; watching its heartbeat for {cfg.stale_after:.0f} s (061-R5)")
    end = time.monotonic() + cfg.stale_after
    while time.monotonic() < end:
        time.sleep(min(poll, max(0.0, end - time.monotonic())))
        now = peek_lock(cfg, name)
        if now is None:
            return Lease(cfg, name, NO_TAKE_OVER)
        if now != seen:
            raise LockBusy(f"{name}: {now.host} (pid {now.pid}) is alive")
    return Lease(cfg, name, TakeOver.if_unchanged(seen))


class Fence:
    def __init__(self, lease, hold_s: float, pause: float = 1.0):
        self.lease, self.hold_s, self.pause = lease, hold_s, pause
        self.token = (lease.me.host, lease.me.pid, lease.me.started)
        self.lost = threading.Event()
        self.stop = threading.Event()
        self.mutex = threading.Lock()
        self.since: float | None = None
        self.said = -WARN_EVERY_S

    def mark_lost(self, holder=None, why: str | None = None) -> None:
        if not self.lost.is_set():
            who = why or (f"taken by {holder.host} (pid {holder.pid})" if holder is not None else "taken")
            log(f"[dagger] lock {self.lease.id} {who}: no new games, records of running games dropped (061-R5)")
        self.lost.set()
        self.stop.set()

    def _unreadable(self, error) -> bool:
        now = time.monotonic()
        with self.mutex:
            if self.since is None:
                self.since = now
            waited = now - self.since
            say = now - self.said >= WARN_EVERY_S
            if say:
                self.said = now
        if waited >= self.hold_s:
            self.mark_lost(why=f"unreadable for {waited:.0f} s ({error}); another host may take the part")
            return False
        if say:
            log(f"[dagger] lock {self.lease.id} unreadable ({error}): holding writes, retrying for up to {self.hold_s - waited:.0f} s")
        return True

    def __call__(self) -> bool:
        from uranium.storage.lock import LockInfo

        while not self.lost.is_set():
            try:
                held = LockInfo.parse(self.lease.path().read_bytes())
            except (OSError, ValueError) as e:
                if not self._unreadable(e):
                    return False
                time.sleep(self.pause)
                continue
            with self.mutex:
                self.since = None
            if (held.host, held.pid, held.started) != self.token:
                self.mark_lost(held)
                return False
            return True
        return False


class Heartbeat:
    def __init__(self, lease, every: float, on_lost):
        self.lease, self.every, self.on_lost = lease, every, on_lost
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        from uranium.storage.lock import Lost, Unreachable

        while not self.stop.wait(self.every):
            st = self.lease.heartbeat()
            if isinstance(st, Lost):
                self.on_lost(st.holder)
                return
            if isinstance(st, Unreachable):
                log(f"[dagger] lock {self.lease.id} heartbeat not written: {st.error}")

    def close(self) -> None:
        self.stop.set()
        self.thread.join(10)


def die_with_parent(parent: int):
    def setup() -> None:
        if sys.platform.startswith("linux"):
            import ctypes

            ctypes.CDLL(None).prctl(1, int(signal.SIGTERM), 0, 0, 0)
        if os.getppid() != parent:
            os.kill(os.getpid(), signal.SIGTERM)

    return setup


def infer_cmd(checkpoint: str, listen: str, control: str, backend: str, capacity: int) -> list[str]:
    return [sys.executable, "-m", "uranium", "agent", "--listen", listen, "--control", control, "--checkpoint", checkpoint, "--backend", backend,
            "--sample", "stochastic", "--require-route", "--capacity", str(capacity)]


class InferServer:
    def __init__(self, cmd: list[str], log_path: Path, ready_s: float = INFER_READY_S, abort=None):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log_path, "ab")
        listen = cmd[cmd.index("--listen") + 1]
        kw ={"stdout": subprocess.PIPE, "stderr": self.log, "stdin": subprocess.DEVNULL}
        self.job = None
        if sys.platform == "win32":
            from uranium import winjob

            self.proc, self.job = winjob.spawn(cmd, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP, **kw)
        else:
            self.proc = subprocess.Popen(cmd, start_new_session=True, preexec_fn=die_with_parent(os.getpid()), **kw)
        self.addr, self.control = listen, None
        self.warmup = None
        self.ready = threading.Event()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        end = time.monotonic() + ready_s
        while not self.ready.wait(0.5):
            if self.proc.poll() is not None or time.monotonic() > end:
                self.close()
                raise RoundError(f"inference server did not start (exit {self.proc.returncode}); log {log_path}")
            if abort is not None and abort():
                self.close()
                raise RoundError("inference server start cancelled")
        log(f"[dagger] inference server pid {self.proc.pid}: bridges {self.addr}, control {self.control}")

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.log.write(line)
            self.log.flush()
            if not self.ready.is_set():
                try:
                    v = json.loads(line)
                except ValueError:
                    continue
                if isinstance(v, dict) and isinstance(v.get("warmup"), dict):
                    self.warmup = v["warmup"]
                if isinstance(v, dict) and isinstance(v.get("listen"), str):
                    self.addr = v["listen"]
                if isinstance(v, dict) and isinstance(v.get("control"), str):
                    self.control = v["control"]
                    self.ready.set()

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(30)
        self.reader.join(10)
        self.log.close()
        if self.job is not None:
            self.job.close()


@dataclass
class PlayOpts:
    hosts: list[HostEntry]
    agent: dict | None = None
    infer: dict = field(default_factory=dict)
    take_over: bool = False
    wait: bool = True
    every: float = SAMPLE_S
    warn_mb: int = WARN_MB
    install_signals: bool = True


def play(cfg, rnd: Round, order: list[int], o: PlayOpts) -> int:
    rd = rnd.dir
    server: InferServer | None = None
    if o.agent is None and any(not part_done(rnd, k) for k in order):
        server = InferServer(infer_cmd(rnd.checkpoint, o.infer.get("listen", "127.0.0.1:7791"), o.infer.get("control", "127.0.0.1:7792"),
                                       o.infer.get("backend", "auto"), rnd.plan.host_games or 16),
                             rd / "logs" / f"{cfg.host}-infer-{time.strftime('%Y%m%d_%H%M%S')}.log")
    monitor = Monitor(rd / "memory" / f"{cfg.host}.tsv", o.every, o.warn_mb)
    if server is not None:
        monitor.pid = server.proc.pid
    monitor.start()
    agent = o.agent if server is None else {"addr": server.addr, "control": server.control}
    stopped = lost = False
    try:
        for k in order:
            pd = part_dir(rd, k)
            if part_done(rnd, k):
                log(f"[dagger] part {k} done")
                continue
            from uranium.storage.lock import LockBusy

            try:
                lease = acquire(cfg, lock_name(rnd.round, k), o.take_over and k == order[0], o.wait)
            except (LockBusy, ValueError) as e:
                log(f"[dagger] part {k} skipped: {e}")
                continue
            fence = Fence(lease, cfg.stale_after)
            try:
                if part_done(rnd, k):
                    continue
                beat = Heartbeat(lease, cfg.heartbeat_every, fence.mark_lost)
                monitor.part = f"p{k}"
                log(f"[dagger] round {rnd.round} part {k} on {cfg.host}: {len(rnd.parts[k - 1])} games, out {pd}")
                try:
                    rc = run.run_plan(rnd.part_plan(k), pd, o.hosts, agent, install_signals=o.install_signals, guard=fence, stop=fence.stop,
                                      redo_lost=True, recorded=rnd.recorded, redo=part_redo(rnd, k))
                finally:
                    beat.close()
                    monitor.part = "-"
                if rc == 0 and fence():
                    write_durable(pd / "DONE", b"")
                    log(f"[dagger] part {k} done")
                elif rc == 0:
                    rc = 1
            finally:
                if not fence.lost.is_set():
                    lease.release()
            if fence.lost.is_set():
                lost = True
                break
            if rc == run.ONLY_LOST_LEFT:
                log(f"[dagger] part {k}: {part_state(rnd, k)}, going on with the next part (041-R40)")
            elif rc != 0:
                stopped = True
                break
    finally:
        if server is not None:
            server.close()
        monitor.close()
        log(monitor.line())
    if lost:
        return LOST_EXIT
    if stopped or not all(all_recorded(rnd, k) for k in range(1, len(rnd.parts) + 1)):
        log("[dagger] " + status(rd, cfg).replace("\n", "; "))
        return 130 if stopped else 1
    result = merge_round(cfg, rnd)
    log(f"[dagger] round {result['round']}: {result['final']} of {result['games']} games final, {'DONE' if result['done'] else 'not done'}"
        + (f", left out for a session lost mid-game: {result['lost']}" if result["lost"] else "")
        + (f", left out without a replay: {result['no_replay']}" if result["no_replay"] else "")
        + (f", left out without a decision record: {result['no_record']}" if result["no_record"] else "")
        + (f", given up: {result['gave_up']}" if result["gave_up"] else "")
        + (f", left out with a reason: {result['left_out']}" if result["left_out"] else ""))
    refuse_over_limit(result)
    return 0 if result["done"] else 1


def part_done(rnd: Round, k: int) -> bool:
    pd = part_dir(rnd.dir, k)
    if not (pd / "DONE").exists():
        return False
    return (rnd.dir / "DONE").exists() or len(run.settled_games(load_plan(rnd.part_plan(k)), pd, True, rnd.recorded, part_redo(rnd, k))) == len(rnd.parts[k - 1])


def all_recorded(rnd: Round, k: int) -> bool:
    done, _, gave = run.lost_games(load_plan(rnd.part_plan(k)), part_dir(rnd.dir, k), rnd.recorded)
    return len(done | gave.keys()) == len(rnd.parts[k - 1])


def part_state(rnd: Round, k: int) -> str:
    nums, pd = rnd.parts[k - 1], part_dir(rnd.dir, k)
    try:
        done, why, gave = run.lost_games(load_plan(rnd.part_plan(k)), pd, rnd.recorded)
        merged = (rnd.dir / "DONE").exists()
        held = given_up_games(rnd.dir) if merged else {}
        redo = {} if merged else part_redo(rnd, k)
    except (OSError, RoundError) as e:
        return f"records unreadable: {e}"
    if merged:
        gave = {g: held[n] for g, n in enumerate(nums, 1) if n in held}
        why = {g: w for g, w in why.items() if w not in (run.REPLAY_MISSING, run.RECORD_MISSING)}
    why = {g: w for g, w in why.items() if g not in gave}
    text = f"{len(done - why.keys() - gave.keys())} of {len(nums)} final"
    for reason, said in ((run.SESSION_LOST, "for a session lost mid-game"), (run.REPLAY_MISSING, "without a replay"),
                         (run.RECORD_MISSING, "without a decision record")):
        out = sorted(nums[g - 1] for g, w in why.items() if w == reason)
        text += f", {len(out)} left out {said}: {out}" if out else ""
    text += f", {len(gave)} given up: {sorted(nums[g - 1] for g in gave)}" if gave else ""
    owed = sorted(nums[g - 1] for g in run.owed_games(gave, redo))
    return text + (f", to be played once more: {owed}" if owed else "")


def lock_state(cfg, rnd: Round, k: int) -> str:
    if cfg is None:
        return ""
    from uranium.storage.lock import peek_lock

    try:
        h = peek_lock(cfg, lock_name(rnd.round, k))
        return f", lock {h.host} pid {h.pid} heartbeat {h.heartbeat}" if h else ", no lock"
    except (OSError, ValueError) as e:
        return f", lock unreadable: {e}"


def status(rd: Path, cfg=None) -> str:
    rnd = load(rd)
    out = [f"round {rnd.round}, checkpoint {rnd.checkpoint}, {rnd.plan.games()} games, seeds {rnd.plan.seed_of(1)}..{rnd.plan.seed_of(rnd.plan.games())}"]
    for k in range(1, len(rnd.parts) + 1):
        pd = part_dir(rd, k)
        out.append(f"part {k}: {part_state(rnd, k)}{', DONE' if (pd / 'DONE').exists() else ''}{lock_state(cfg, rnd, k)}")
    out.append("round DONE" if (rd / "DONE").exists() else "round not merged complete")
    return "\n".join(out)


def round_dir(a, cfg) -> Path:
    if a.dir is not None:
        return a.dir
    if cfg is None:
        raise RoundError("--dir or URANIUM_SHARED_DIR")
    return cfg.shared / "dagger" / f"r{a.round}"


def warn_rolling(checkpoint: str, cfg) -> None:
    from uranium.storage.keep import is_kept

    if not is_kept(checkpoint, cfg.shared if cfg is not None else None):
        log(f"[dagger] WARNING: checkpoint {checkpoint} is not under half/, gate/ or promoted/ of a run: once it is pruned (061-R6) this round cannot resume; "
            "keep it first with `python -m uranium keep-gate` (061-R6)")


def storage():
    from uranium.storage.config import StorageConfig

    return StorageConfig.from_env()


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium dagger-round", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, planning: bool):
        sp.add_argument("--round", type=int, required=True)
        sp.add_argument("--dir", type=Path, help="round folder (default <URANIUM_SHARED_DIR>/dagger/r<R>)")
        if planning:
            sp.add_argument("--checkpoint", required=True, help="previous round checkpoint, URANIUM_SHARED_DIR relative (061)")
            sp.add_argument("--parts", type=int, default=DEFAULT_PARTS, help="parts, one inference host each at a time")
            sp.add_argument("--template", type=Path, default=TEMPLATE)
            sp.add_argument("--ranges", type=Path, default=seeds.DEFAULT_TABLE, help="reserved seed ranges (050-R19)")

    common(sub.add_parser("plan", help="write the round plan and its part plans"), True)
    sp = sub.add_parser("play", help="play parts on this inference host")
    common(sp, True)
    sp.add_argument("--part", type=int, action="append", default=[], help="parts in this order (default all); a part another live host holds is skipped")
    sp.add_argument("--host", action="append", default=[], help="hostd address (default --hosts or URANIUM_HOSTS_FILE)")
    sp.add_argument("--hosts", type=Path)
    sp.add_argument("--take-over", action="store_true", help="take a part another host holds now (061-R5)")
    sp.add_argument("--no-wait", action="store_true", help="skip a locked part at once instead of watching its heartbeat for 10 min")
    sp.add_argument("--agent", help="use a running inference server (bridge address) instead of starting one")
    sp.add_argument("--agent-control", help="its control address")
    sp.add_argument("--infer-listen", default="127.0.0.1:7791", help="bridge address of the started inference server")
    sp.add_argument("--infer-control", default="127.0.0.1:7792", help="control address of the started inference server")
    sp.add_argument("--backend", choices=("auto", "cuda", "rocm", "cpu"), default="auto")
    sp.add_argument("--every", type=float, default=SAMPLE_S, help="memory sample period, seconds")
    sp.add_argument("--warn-mb", type=int, default=WARN_MB)
    common(sub.add_parser("merge", help="merge part records into the round folder"), False)
    common(sub.add_parser("status", help="part progress and locks"), False)
    mp = sub.add_parser("monitor", help="sample this host's memory into a TSV")
    mp.add_argument("--out", type=Path, required=True)
    mp.add_argument("--pid", type=int, help="inference server pid for its RSS")
    mp.add_argument("--every", type=float, default=SAMPLE_S)
    mp.add_argument("--warn-mb", type=int, default=WARN_MB)
    mp.add_argument("--seconds", type=float, default=None, help="stop after this long (default: until Ctrl+C)")
    a = p.parse_args(argv)
    try:
        if a.cmd == "monitor":
            m = Monitor(a.out, a.every, a.warn_mb)
            m.pid = a.pid
            end = None if a.seconds is None else time.monotonic() + a.seconds
            try:
                while end is None or time.monotonic() < end:
                    m.tick()
                    time.sleep(a.every)
            except KeyboardInterrupt:
                pass
            log(m.line())
            return 0
        cfg = None
        try:
            cfg = storage()
        except RuntimeError:
            if a.cmd == "play":
                raise
        rd = round_dir(a, cfg)
        if a.cmd == "merge":
            result = merge(rd) if cfg is None else merge_round(cfg, load(rd))
            print(json.dumps(result))
            refuse_over_limit(result, always=True)
            return 0
        if a.cmd == "status":
            print(status(rd, cfg))
            return 0
        rnd = prepare(rd, a.round, a.checkpoint, a.parts, a.template, seeds.load_ranges(a.ranges))
        warn_rolling(rnd.checkpoint, cfg)
        if a.cmd == "plan":
            print(f"{rd}: round {rnd.round}, {rnd.plan.games()} games, seeds {rnd.plan.seed_of(1)}..{rnd.plan.seed_of(rnd.plan.games())}, "
                  f"parts {[len(x) for x in rnd.parts]} (050-R19 dagger ok)")
            return 0
        if bool(a.agent) != bool(a.agent_control):
            raise RoundError("--agent and --agent-control go together")
        hosts = [HostEntry(h) for h in a.host]
        if not hosts:
            f = a.hosts or hosts_file()
            if f is None:
                raise RoundError("no hosts: --host, --hosts or URANIUM_HOSTS_FILE (020-R6)")
            hosts = load_hosts(f)
        order = a.part or list(range(1, len(rnd.parts) + 1))
        if any(not 1 <= k <= len(rnd.parts) for k in order):
            raise RoundError(f"--part outside 1..{len(rnd.parts)}")
        agent = {"addr": a.agent, "control": a.agent_control} if a.agent else None
        o = PlayOpts(hosts, agent, {"listen": a.infer_listen, "control": a.infer_control, "backend": a.backend}, a.take_over, not a.no_wait, a.every, a.warn_mb)
        return play(cfg, rnd, order, o)
    except (RoundError, PlanError, seeds.SeedRangeError, run.RunError, OSError, RuntimeError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
