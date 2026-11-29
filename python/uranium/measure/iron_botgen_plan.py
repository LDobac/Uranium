"""Writes the Iron teacher game plans (047-R6): the 440-game plan, top-up plans for invalid games, and the run status"""

import argparse
import json
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from uranium.measure import eval_common
from uranium.measure import rush_check_plan as rcp

ROOT = Path(__file__).resolve().parents[3]
PLANS = ROOT / "config" / "plans"
STEM = "iron_botgen"
EXTRA = "extra"
IRON = ("iron", "terran")
CELLS = (
    ("ualbertabot", "terran"), ("ualbertabot", "protoss"), ("ualbertabot", "zerg"),
    ("steamhammer", "terran"), ("steamhammer", "protoss"), ("steamhammer", "zerg"),
    ("mcrave", "terran"), ("mcrave", "protoss"), ("mcrave", "zerg"),
    ("stardust", "protoss"), ("zzzkbot", "zerg"),
)
MAPS = ("fighting_spirit", "circuit_breaker")
GAMES = 20
MAX_ATTEMPTS = 40
SEEDS_PER_SLOT = 80
MAX_INVALID = 0.25
MAX_FRAMES = 86400
WALL_TIMEOUT_S = 7200
EXTRA_PARTS = range(1, SEEDS_PER_SLOT - GAMES + 1)
DONE_MARK = "summary.md"
EXIT_STOP = 2
EXIT_SHORT = 3
INSPECT_TIMEOUT_S = 300
RETRY_DETAILS = ("bridge never connected", "hostd connection lost")
N_SLOTS = len(CELLS) * len(MAPS)
assert N_SLOTS * SEEDS_PER_SLOT == len(rcp.IRON_BLOCK)

Slot = tuple[int, int]


def seed(cell: int, m: int, k: int) -> int:
    assert 0 <= cell < len(CELLS) and 0 <= m < len(MAPS) and 1 <= k <= SEEDS_PER_SLOT, (cell, m, k)
    slot = cell * len(MAPS) + m
    half = SEEDS_PER_SLOT // 2
    n = slot * half + k if k <= half else N_SLOTS * half + slot * half + (k - half)
    return rcp.splitmix64(rcp.IRON_SEED_KEY + n) >> 32


def seed_table() -> dict[int, tuple[int, int, int]]:
    t = {seed(c, m, k): (c, m, k) for c in range(len(CELLS)) for m in range(len(MAPS)) for k in range(1, SEEDS_PER_SLOT + 1)}
    assert len(t) == len(rcp.IRON_BLOCK), "Iron seeds repeat"
    assert set(t) == rcp.iron_block()
    return t


def oss(name: str, race: str) -> str:
    return f'{{ kind = "oss", name = "{name}", race = "{race}" }}'


def render(name: str, blocks: list[tuple[int, int, list[int]]]) -> tuple[str, list[int]]:
    seeds = [seed(c, m, k) for c, m, ks in blocks for k in ks]
    assert seeds and len(set(seeds)) == len(seeds), "a plan seed repeats"
    lines = [
        f'name = "{name}"',
        "save_replay = true",
        f"wall_timeout_s = {WALL_TIMEOUT_S}",
        f"max_frames = {MAX_FRAMES}",
        "seeds = [",
    ]
    for c, m, ks in blocks:
        block = [seed(c, m, k) for k in ks]
        for i in range(0, len(block), 8):
            lines.append("  " + ", ".join(str(s) for s in block[i:i + 8]) + ",")
    lines.append("]")
    for c, m, ks in blocks:
        lines += ["[[matchup]]", f'map = "{MAPS[m]}"', f"games = {len(ks)}", f"p0 = {oss(*IRON)}", f"p1 = {oss(*CELLS[c])}"]
    return "\n".join(lines) + "\n", seeds


def render_main() -> tuple[str, list[int]]:
    return render(STEM.replace("_", "-"), [(c, m, list(range(1, GAMES + 1))) for c in range(len(CELLS)) for m in range(len(MAPS))])


def is_own(path: Path) -> bool:
    return path.name.startswith(STEM) and path.suffix == ".toml"


def others(out_dir: Path) -> set[int]:
    skip = tuple(p for p in out_dir.rglob("*.toml") if is_own(p))
    return rcp.taken_seeds(out_dir, skip) | rcp.reserved_seeds(skip_iron=True)


def write(out_dir: Path, stem: str, text: str, seeds: list[int]) -> Path:
    taken = others(out_dir)
    assert not taken & rcp.iron_block(), "an Iron seed is another plan's (config/plans or a reserved block)"
    for p in out_dir.rglob("*.toml"):
        if is_own(p) and p.name != f"{stem}.toml":
            assert not rcp.plan_seeds(p) & set(seeds), f"a seed of this plan is already in {p.name}"
    out = out_dir / f"{stem}.toml"
    if out.exists():
        assert out.read_text(encoding="utf-8") == text, f"{out} exists with other games: refusing to overwrite it (games of it may be played); use another --part"
    out.write_bytes(text.encode("utf-8"))
    print(f"{out}: {len(seeds)} games, {len(taken)} other seeds disjoint")
    return out


def write_main(out_dir: Path = PLANS) -> Path:
    text, seeds = render_main()
    return write(out_dir, STEM, text, seeds)


@dataclass
class Slots:
    seeds: dict[Slot, set[int]] = field(default_factory=dict)
    valid: dict[Slot, int] = field(default_factory=dict)
    invalid: dict[Slot, int] = field(default_factory=dict)
    unplayed: dict[Slot, int] = field(default_factory=dict)
    pending: dict[Slot, int] = field(default_factory=dict)
    over: dict[Slot, int] = field(default_factory=dict)
    running: list[Path] = field(default_factory=list)

    def add(self, d: dict[Slot, int], s: Slot) -> None:
        d[s] = d.get(s, 0) + 1

    def attempts(self, s: Slot) -> int:
        return self.valid.get(s, 0) + self.invalid.get(s, 0)


def read_rows(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    if not path.is_file():
        return rows
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            assert i == len(lines) - 1, f"{path}: line {i + 1} is broken (only a last line cut while writing is skipped)"
            continue
        rows[int(r["game_id"])] = r
    return rows


def replay_frames(rep: Path) -> int:
    binary = eval_common.replay_bin()
    if not binary.exists():
        raise SystemExit(f"no {binary}: cargo build --release -p uranium-replay (or set URANIUM_REPLAY_BIN); status reads each replay's frames (047-R6 3)")
    try:
        p = subprocess.run([str(binary), "inspect", str(rep)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=INSPECT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{rep}: uranium-replay inspect did not end within {INSPECT_TIMEOUT_S} s")
    if p.returncode != 0:
        raise SystemExit(f"{rep}: uranium-replay inspect failed (exit {p.returncode}): {p.stderr.strip()}")
    try:
        return int(json.loads(p.stdout)["frames"])
    except (ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"{rep}: uranium-replay inspect printed no frames ({e}): {p.stdout.strip()[:200]} {p.stderr.strip()}")


def within_limit(rep: Path) -> bool:
    return replay_frames(rep) <= MAX_FRAMES


def not_played(row: dict) -> bool:
    detail = row.get("detail") or ""
    return row.get("outcome") == "Stopped" or any(detail.startswith(d) for d in RETRY_DETAILS)


def ended(run: Path, cut: set[Path]) -> bool:
    return (run / DONE_MARK).is_file() or run.resolve() in cut


def collect(runs: list[Path], cut: list[Path] = ()) -> Slots:
    table = seed_table()
    cut_set = {p.resolve() for p in cut}
    assert cut_set <= {r.resolve() for r in runs}, "--cut names a folder that is not in --runs"
    st = Slots()
    seen: dict[int, Path] = {}
    for run in runs:
        plan_file = run / "plan.toml"
        plan = tomllib.loads(plan_file.read_text(encoding="utf-8"))
        seeds = plan.get("seeds")
        assert seeds, f"{run}: plan without a seeds list is not an Iron plan"
        assert plan.get("max_frames") == MAX_FRAMES and plan.get("wall_timeout_s") == WALL_TIMEOUT_S and plan.get("save_replay") is True, \
            f"{run}: plan conditions differ from 047-R6 (max_frames {MAX_FRAMES}, wall_timeout_s {WALL_TIMEOUT_S}, save_replay)"
        games = [m for m in plan["matchup"] for _ in range(m["games"])]
        assert len(games) == len(seeds), f"{run}: {len(seeds)} seeds for {len(games)} games"
        done = ended(run, cut_set)
        if not done:
            st.running.append(run)
        rows = read_rows(run / "games.jsonl")
        assert set(rows) <= set(range(1, len(seeds) + 1)), f"{run}: games.jsonl has game ids outside the plan"
        plan_time = plan_file.stat().st_mtime
        for n, (m, s) in enumerate(zip(games, seeds), start=1):
            assert s in table, f"{run}: game {n} seed {s} is not an Iron seed"
            assert s not in seen, f"seed {s} is in both {seen[s]} and {run}"
            seen[s] = run
            c, mi, k = table[s]
            p0, p1 = m["p0"], m["p1"]
            assert (p0.get("kind"), p0.get("name"), p0.get("race")) == ("oss", *IRON), f"{run}: game {n} players[0] is not Iron"
            assert (p1.get("kind"), p1.get("name"), p1.get("race")) == ("oss", *CELLS[c]) and m["map"] == MAPS[mi], \
                f"{run}: game {n} seed {s} belongs to {CELLS[c]} on {MAPS[mi]}"
            slot = (c, mi)
            st.seeds.setdefault(slot, set()).add(k)
            rep = run / "replays" / f"g{n}.rep"
            if rep.is_file():
                assert rep.stat().st_mtime >= plan_time, f"{rep} is older than {plan_file}: a replay of an earlier run in this folder (use a new folder per run)"
            row = rows.get(n)
            if row is None or not_played(row):
                st.add(st.unplayed if done else st.pending, slot)
            elif row.get("outcome") == "Finished" and rep.is_file() and rep.stat().st_size > 0:
                if within_limit(rep):
                    st.add(st.valid, slot)
                else:
                    st.add(st.invalid, slot)
                    st.add(st.over, slot)
            elif row.get("outcome") == "Finished" and not done:
                st.add(st.pending, slot)
            else:
                st.add(st.invalid, slot)
    return st


@dataclass
class Status:
    attempts: int
    valid: int
    invalid: int
    unplayed: int
    pending: int
    running: int
    over: int
    stop: bool
    need: dict[Slot, int]
    short: dict[Slot, int]
    topup: list[tuple[int, int, list[int]]]


def status(st: Slots) -> Status:
    valid, invalid, unplayed, pending, over = (sum(d.values()) for d in (st.valid, st.invalid, st.unplayed, st.pending, st.over))
    attempts = valid + invalid
    final = not st.running
    stop = final and attempts > 0 and invalid > MAX_INVALID * attempts
    need, short, topup = {}, {}, []
    for c in range(len(CELLS)):
        for m in range(len(MAPS)):
            s = (c, m)
            want = GAMES - st.valid.get(s, 0)
            if want <= 0:
                continue
            need[s] = want
            gap = want - st.pending.get(s, 0)
            used = st.seeds.get(s, set())
            free = [k for k in range(1, SEEDS_PER_SLOT + 1) if k not in used]
            left = min(MAX_ATTEMPTS - st.attempts(s), len(free))
            if gap > 0 and left > 0:
                topup.append((c, m, free[:min(gap, left)]))
            if final and gap > 0 and left == 0:
                short[s] = gap
    return Status(attempts, valid, invalid, unplayed, pending, len(st.running), over, stop, need, short, topup)


def report(s: Status) -> str:
    ratio = s.invalid / s.attempts if s.attempts else 0.0
    lines = [f"attempts {s.attempts} (valid {s.valid}, invalid {s.invalid}, invalid share {ratio:.1%}, stop above {MAX_INVALID:.0%}), "
             f"not played {s.unplayed}, still running {s.pending}"]
    if s.over:
        lines.append(f"{s.over} invalid games have a replay longer than max_frames {MAX_FRAMES} (047-R6 3)")
    if s.running:
        lines.append(f"{s.running} runs not ended: progress only, no stop or short verdict (047-R12)")
    if s.stop:
        lines.append(f"STOP: invalid games are over {MAX_INVALID:.0%} of the attempts (047-R12)")
    for (c, m), n in sorted(s.need.items()):
        lines.append(f"  {CELLS[c][0]} {CELLS[c][1]} {MAPS[m]}: {n} valid games missing")
    for (c, m), n in sorted(s.short.items()):
        lines.append(f"SHORT: {CELLS[c][0]} {CELLS[c][1]} {MAPS[m]}: {n} valid games short, no attempt left ({MAX_ATTEMPTS} attempts or {SEEDS_PER_SLOT} reserved seeds used, 047-R6 4)")
    return "\n".join(lines)


def exit_code(s: Status) -> int:
    return EXIT_STOP if s.stop else EXIT_SHORT if s.short else 0


def write_topup(out_dir: Path, runs: list[Path], part: int, cut: list[Path] = ()) -> tuple[Status, Path | None]:
    assert part in EXTRA_PARTS, f"--part must be in {EXTRA_PARTS[0]}..{EXTRA_PARTS[-1]}"
    st = collect(runs, cut)
    assert not st.running, f"runs not ended (no {DONE_MARK}): {', '.join(str(r) for r in st.running)}; top up after they end, or name a run cut off for good with --cut"
    s = status(st)
    if s.stop or not s.topup:
        return s, None
    stem = f"{STEM}_{EXTRA}{part}"
    text, seeds = render(stem.replace("_", "-"), s.topup)
    return s, write(out_dir, stem, text, seeds)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="write config/plans/iron_botgen.toml (11 cells x 2 maps x 20 games)")
    p.add_argument("--out-dir", type=Path, default=PLANS, help="output folder, also scanned for seed overlap")
    for name, text in (("status", f"count valid / invalid games of the runs; exit {EXIT_STOP} = stop (invalid over 25%%), {EXIT_SHORT} = a cell is short"),
                       ("topup", f"write iron_botgen_extra<part>.toml with new seeds for the missing valid games; exit {EXIT_STOP} / {EXIT_SHORT} as status")):
        q = sub.add_parser(name, help=text)
        q.add_argument("--runs", type=Path, nargs="+", required=True,
                       help=f"run output folders (plan.toml, games.jsonl, replays/; a new folder per run) of all Iron plans so far; a run has ended when it has {DONE_MARK}")
        q.add_argument("--cut", type=Path, nargs="*", default=[], help="runs of --runs cut off for good (no summary.md): their games without a record are not played")
        if name == "topup":
            q.add_argument("--part", type=int, required=True, help="top-up number, 1 for the first top-up, 2 for the next, ...")
            q.add_argument("--out-dir", type=Path, default=PLANS, help="output folder, also scanned for seed overlap")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        write_main(a.out_dir)
        return
    if a.cmd == "status":
        s = status(collect(a.runs, a.cut))
        print(report(s))
        sys.exit(exit_code(s))
    s, out = write_topup(a.out_dir, a.runs, a.part, a.cut)
    print(report(s))
    if out is None and not s.stop:
        print("no top-up plan: every cell and map has its valid games or no attempt left")
    sys.exit(exit_code(s))
