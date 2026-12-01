"""Writes the Iron teacher game plans: the 440-game plan (047-R6), the mass generation part plans (047-R15), top-up plans for invalid games, and the run status"""

import argparse
import json
import subprocess
import sys
import tomllib
from collections.abc import Callable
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
DONE_MARK = "summary.md"
EXIT_STOP = 2
EXIT_SHORT = 3
INSPECT_TIMEOUT_S = 300
RETRY_DETAILS = ("bridge never connected", "hostd connection lost")
QUARANTINE_DETAIL = "configuration quarantined"
N_SLOTS = len(CELLS) * len(MAPS)
assert N_SLOTS * SEEDS_PER_SLOT == len(rcp.IRON_BLOCK)

MASS_STEM = "iron_mass"
MASS_CELLS = (
    ("steamhammer", "protoss"), ("steamhammer", "terran"), ("steamhammer", "zerg"),
    ("zzzkbot", "zerg"),
    ("mcrave", "protoss"), ("mcrave", "terran"), ("mcrave", "zerg"),
)
MASS_GAMES = 430
MASS_MAX_ATTEMPTS = 860
MASS_SEEDS_PER_SLOT = 1720
MASS_PARTS = 10
MASS_PART_GAMES = MASS_GAMES // MASS_PARTS
SLOT_STOP_MIN = 40
assert MASS_PART_GAMES * MASS_PARTS == MASS_GAMES
assert len(MASS_CELLS) * len(MAPS) == rcp.IRON_MASS_SLOTS and MASS_SEEDS_PER_SLOT == rcp.IRON_MASS_SEEDS_PER_SLOT

Slot = tuple[int, int]


@dataclass(frozen=True)
class Kind:
    stem: str
    label: str
    cells: tuple[tuple[str, str], ...]
    games: int
    max_attempts: int
    seeds_per_slot: int
    head: int
    seed_at: Callable[[int], int]
    block: Callable[[], set[int]]
    skip: str
    rule: str
    stop_rule: str
    mass: bool
    parts: int

    @property
    def n_slots(self) -> int:
        return len(self.cells) * len(MAPS)

    @property
    def extra_parts(self) -> range:
        return range(1, self.seeds_per_slot - self.games + 1)


BOTGEN = Kind(STEM, "Iron", CELLS, GAMES, MAX_ATTEMPTS, SEEDS_PER_SLOT, SEEDS_PER_SLOT // 2,
              lambda n: rcp.splitmix64(rcp.IRON_SEED_KEY + n) >> 32, rcp.iron_block, "skip_iron", "047-R6 4", "047-R12", False, 0)
MASS = Kind(MASS_STEM, "Iron mass", MASS_CELLS, MASS_GAMES, MASS_MAX_ATTEMPTS, MASS_SEEDS_PER_SLOT, MASS_GAMES,
            lambda n: rcp.iron_mass_seeds()[n - 1], rcp.iron_mass_block, "skip_iron_mass", "047-R15 4", "047-R15 4", True, MASS_PARTS)


def seed(cell: int, m: int, k: int, kind: Kind = BOTGEN) -> int:
    assert 0 <= cell < len(kind.cells) and 0 <= m < len(MAPS) and 1 <= k <= kind.seeds_per_slot, (cell, m, k)
    slot = cell * len(MAPS) + m
    head, tail = kind.head, kind.seeds_per_slot - kind.head
    n = slot * head + k if k <= head else kind.n_slots * head + slot * tail + (k - head)
    return kind.seed_at(n)


def seed_table(kind: Kind = BOTGEN) -> dict[int, tuple[int, int, int]]:
    t = {seed(c, m, k, kind): (c, m, k) for c in range(len(kind.cells)) for m in range(len(MAPS)) for k in range(1, kind.seeds_per_slot + 1)}
    assert len(t) == kind.n_slots * kind.seeds_per_slot, f"{kind.label} seeds repeat"
    assert set(t) == kind.block()
    return t


def oss(name: str, race: str) -> str:
    return f'{{ kind = "oss", name = "{name}", race = "{race}" }}'


def header(name: str) -> list[str]:
    return [
        f'name = "{name}"',
        "save_replay = true",
        f"wall_timeout_s = {WALL_TIMEOUT_S}",
        f"max_frames = {MAX_FRAMES}",
        "seeds = [",
    ]


def render(name: str, blocks: list[tuple[int, int, list[int]]], kind: Kind = BOTGEN) -> tuple[str, list[int]]:
    seeds = [seed(c, m, k, kind) for c, m, ks in blocks for k in ks]
    assert seeds and len(set(seeds)) == len(seeds), "a plan seed repeats"
    lines = header(name)
    for c, m, ks in blocks:
        block = [seed(c, m, k, kind) for k in ks]
        for i in range(0, len(block), 8):
            lines.append("  " + ", ".join(str(s) for s in block[i:i + 8]) + ",")
    lines.append("]")
    for c, m, ks in blocks:
        lines += ["[[matchup]]", f'map = "{MAPS[m]}"', f"games = {len(ks)}", f"p0 = {oss(*IRON)}", f"p1 = {oss(*kind.cells[c])}"]
    return "\n".join(lines) + "\n", seeds


def render_main() -> tuple[str, list[int]]:
    return render(STEM.replace("_", "-"), [(c, m, list(range(1, GAMES + 1))) for c in range(len(CELLS)) for m in range(len(MAPS))])


def part_stem(part: int) -> str:
    assert 1 <= part <= MASS_PARTS, f"part must be in 1..{MASS_PARTS}"
    return f"{MASS_STEM}_p{part:02d}"


def part_games(part: int) -> list[tuple[int, int, int]]:
    assert 1 <= part <= MASS_PARTS, f"part must be in 1..{MASS_PARTS}"
    first = (part - 1) * MASS_PART_GAMES
    return [(c, m, first + i + 1) for i in range(MASS_PART_GAMES) for c in range(len(MASS_CELLS)) for m in range(len(MAPS))]


def render_part(part: int, drop: frozenset[Slot] = frozenset()) -> tuple[str, list[int]]:
    games = [g for g in part_games(part) if g[:2] not in drop]
    assert games, f"{part_stem(part)}: every cell and map is stopped, no game left"
    seeds = [seed(c, m, k, MASS) for c, m, k in games]
    assert len(set(seeds)) == len(seeds), "a plan seed repeats"
    lines = header(part_stem(part).replace("_", "-"))
    for i in range(0, len(seeds), 8):
        lines.append("  " + ", ".join(str(s) for s in seeds[i:i + 8]) + ",")
    lines.append("]")
    for c, m, _ in games:
        lines += ["[[matchup]]", f'map = "{MAPS[m]}"', "games = 1", f"p0 = {oss(*IRON)}", f"p1 = {oss(*MASS_CELLS[c])}"]
    return "\n".join(lines) + "\n", seeds


def is_own(path: Path, kind: Kind = BOTGEN) -> bool:
    return path.name.startswith(kind.stem) and path.suffix == ".toml"


def others(out_dir: Path, kind: Kind = BOTGEN) -> set[int]:
    skip = tuple(p for p in out_dir.rglob("*.toml") if is_own(p, kind))
    return rcp.taken_seeds(out_dir, skip) | rcp.reserved_seeds(**{kind.skip: True})


TOPUP_HINT = "use another --part"
PART_HINT = "the tracked part plans stay whole; a part without the stopped cells and maps is a run plan: mass-plan --part K --runs ... --out <untracked file>"


def write(out_dir: Path, stem: str, text: str, seeds: list[int], kind: Kind = BOTGEN, hint: str = TOPUP_HINT) -> Path:
    taken = others(out_dir, kind)
    assert not taken & kind.block(), f"an {kind.label} seed is another plan's (config/plans or a reserved block)"
    for p in out_dir.rglob("*.toml"):
        if is_own(p, kind) and p.name != f"{stem}.toml":
            assert not rcp.plan_seeds(p) & set(seeds), f"a seed of this plan is already in {p.name}"
    out = out_dir / f"{stem}.toml"
    if out.exists():
        assert out.read_text(encoding="utf-8") == text, f"{out} exists with other games: refusing to overwrite it (games of it may be played); {hint}"
    out.write_bytes(text.encode("utf-8"))
    print(f"{out}: {len(seeds)} games, {len(taken)} other seeds disjoint")
    return out


def write_main(out_dir: Path = PLANS) -> Path:
    text, seeds = render_main()
    return write(out_dir, STEM, text, seeds)


def write_parts(out_dir: Path = PLANS) -> list[Path]:
    return [write(out_dir, part_stem(p), *render_part(p), MASS, PART_HINT) for p in range(1, MASS_PARTS + 1)]


def write_run_plan(part: int, out: Path, runs: list[Path] = (), cut: list[Path] = (), plans: Path = PLANS) -> tuple[Path, frozenset[Slot]]:
    assert not out.resolve().is_relative_to(plans.resolve()), f"{out}: the run plan goes outside {plans} (the tracked part plans stay whole)"
    assert runs or part == 1, (f"--part {part} needs --runs (all mass run folders so far): without them the stopped cells and maps are not known "
                               f"and the run plan would keep them ({MASS.stop_rule}); while no run has ended yet, run the tracked config/plans/{part_stem(part)}.toml")
    st = collect(runs, cut, MASS) if runs else Slots()
    assert part not in st.part_slots, (f"{part_stem(part)} is already in --runs: a part runs once (top up after every part plan has run, {MASS.rule}); "
                                       f"to run a cut-off part again from the start, leave its cut-off folder out of --runs")
    drop = frozenset(stopped_slots(st, MASS))
    text, seeds = render_part(part, drop)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode("utf-8"))
    for c, m in sorted(drop):
        print(f"{MASS_CELLS[c][0]} {MASS_CELLS[c][1]} {MAPS[m]}: stopped ({MASS.stop_rule}), left out")
    print(f"{out}: {part_stem(part)} run plan, {len(seeds)} games of {MASS_PART_GAMES * MASS.n_slots}")
    return out, drop


@dataclass
class Slots:
    seeds: dict[Slot, set[int]] = field(default_factory=dict)
    valid: dict[Slot, int] = field(default_factory=dict)
    invalid: dict[Slot, int] = field(default_factory=dict)
    unplayed: dict[Slot, int] = field(default_factory=dict)
    pending: dict[Slot, int] = field(default_factory=dict)
    over: dict[Slot, int] = field(default_factory=dict)
    running: list[Path] = field(default_factory=list)
    done_valid: dict[Slot, int] = field(default_factory=dict)
    done_invalid: dict[Slot, int] = field(default_factory=dict)
    ended: list[tuple[float, str, dict[Slot, int], dict[Slot, int]]] = field(default_factory=list)
    part_slots: dict[int, set[Slot]] = field(default_factory=dict)
    rejected: dict[Slot, int] = field(default_factory=dict)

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


def quarantined(row: dict) -> bool:
    return row.get("outcome") == "Rejected" and (row.get("detail") or "").startswith(QUARANTINE_DETAIL)


def ended(run: Path, cut: set[Path]) -> bool:
    return (run / DONE_MARK).is_file() or run.resolve() in cut


def end_time(run: Path) -> float:
    for name in (DONE_MARK, "games.jsonl", "plan.toml"):
        if (run / name).is_file():
            return (run / name).stat().st_mtime
    return 0.0


def part_of(plan: dict) -> int | None:
    name = str(plan.get("name", ""))
    prefix = MASS_STEM.replace("_", "-") + "-p"
    if name.startswith(prefix) and name[len(prefix):].isdigit():
        return int(name[len(prefix):])
    return None


STALE_HINT = ("a replay of an earlier run in this folder (use a new folder per run), "
              "or a copy that lost the modification times (copy run folders with cp -a / rsync -a)")


def collect(runs: list[Path], cut: list[Path] = (), kind: Kind = BOTGEN) -> Slots:
    table = seed_table(kind)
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
        run_valid: dict[Slot, int] = {}
        run_invalid: dict[Slot, int] = {}
        part = part_of(plan) if kind.mass else None
        if part is not None:
            assert 1 <= part <= MASS_PARTS and part not in st.part_slots, f"{run}: plan name {plan.get('name')} is not a part or the part is in --runs twice"
            assert set(seeds) <= set(render_part(part)[1]), f"{run}: plan {plan.get('name')} has seeds outside {part_stem(part)}"
            st.part_slots[part] = set()
        for n, (m, s) in enumerate(zip(games, seeds), start=1):
            assert s in table, f"{run}: game {n} seed {s} is not an {kind.label} seed"
            assert s not in seen, f"seed {s} is in both {seen[s]} and {run}"
            seen[s] = run
            c, mi, k = table[s]
            p0, p1 = m["p0"], m["p1"]
            assert (p0.get("kind"), p0.get("name"), p0.get("race")) == ("oss", *IRON), f"{run}: game {n} players[0] is not Iron"
            assert (p1.get("kind"), p1.get("name"), p1.get("race")) == ("oss", *kind.cells[c]) and m["map"] == MAPS[mi], \
                f"{run}: game {n} seed {s} belongs to {kind.cells[c]} on {MAPS[mi]}"
            slot = (c, mi)
            st.seeds.setdefault(slot, set()).add(k)
            if part is not None:
                st.part_slots[part].add(slot)
            rep = run / "replays" / f"g{n}.rep"
            if rep.is_file():
                assert rep.stat().st_mtime >= plan_time, f"{rep} is older than {plan_file}: {STALE_HINT}"
            row = rows.get(n)
            if row is None or not_played(row):
                st.add(st.unplayed if done else st.pending, slot)
            elif kind.mass and quarantined(row) and not rep.is_file():
                st.add(st.rejected, slot)
            elif row.get("outcome") == "Finished" and rep.is_file() and rep.stat().st_size > 0:
                if within_limit(rep):
                    st.add(st.valid, slot)
                    st.add(run_valid, slot)
                else:
                    st.add(st.invalid, slot)
                    st.add(st.over, slot)
                    st.add(run_invalid, slot)
            elif row.get("outcome") == "Finished" and not done:
                st.add(st.pending, slot)
            else:
                st.add(st.invalid, slot)
                st.add(run_invalid, slot)
        if done:
            for s, n in run_valid.items():
                st.done_valid[s] = st.done_valid.get(s, 0) + n
            for s, n in run_invalid.items():
                st.done_invalid[s] = st.done_invalid.get(s, 0) + n
            st.ended.append((end_time(run), str(run.resolve()), run_valid, run_invalid))
    return st


def stopped_slots(st: Slots, kind: Kind = BOTGEN) -> dict[Slot, tuple[int, int]]:
    if not kind.mass:
        return {}
    stopped: set[Slot] = set()
    valid: dict[Slot, int] = {}
    invalid: dict[Slot, int] = {}
    for _, _, run_valid, run_invalid in sorted(st.ended, key=lambda e: (e[0], e[1])):
        for s, n in run_valid.items():
            valid[s] = valid.get(s, 0) + n
        for s, n in run_invalid.items():
            invalid[s] = invalid.get(s, 0) + n
        for s in set(run_valid) | set(run_invalid):
            tried = valid.get(s, 0) + invalid.get(s, 0)
            if tried >= SLOT_STOP_MIN and invalid.get(s, 0) > MAX_INVALID * tried:
                stopped.add(s)
    every = {(c, m) for c in range(len(kind.cells)) for m in range(len(MAPS))}
    for slots in st.part_slots.values():
        stopped |= every - slots
    return {s: (invalid.get(s, 0), valid.get(s, 0) + invalid.get(s, 0)) for s in sorted(stopped)}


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
    done_attempts: int = 0
    done_invalid: int = 0
    kind: Kind = BOTGEN
    stopped: dict[Slot, tuple[int, int]] = field(default_factory=dict)
    rejected: dict[Slot, int] = field(default_factory=dict)


def status(st: Slots, kind: Kind = BOTGEN) -> Status:
    valid, invalid, unplayed, pending, over = (sum(d.values()) for d in (st.valid, st.invalid, st.unplayed, st.pending, st.over))
    attempts = valid + invalid
    final = not st.running
    done_invalid = sum(st.done_invalid.values())
    done_attempts = sum(st.done_valid.values()) + done_invalid
    if kind.mass:
        stop = done_attempts > 0 and done_invalid > MAX_INVALID * done_attempts
    else:
        stop = final and attempts > 0 and invalid > MAX_INVALID * attempts
    stopped = stopped_slots(st, kind)
    need, short, topup = {}, {}, []
    for c in range(len(kind.cells)):
        for m in range(len(MAPS)):
            s = (c, m)
            want = kind.games - st.valid.get(s, 0)
            if want <= 0:
                continue
            need[s] = want
            if s in stopped:
                continue
            gap = want - st.pending.get(s, 0)
            used = st.seeds.get(s, set())
            order = range(kind.seeds_per_slot, 0, -1) if kind.mass else range(1, kind.seeds_per_slot + 1)
            free = [k for k in order if k not in used]
            left = min(kind.max_attempts - st.attempts(s), len(free))
            if gap > 0 and left > 0:
                topup.append((c, m, free[:min(gap, left)]))
            if final and gap > 0 and left == 0:
                short[s] = gap
    return Status(attempts, valid, invalid, unplayed, pending, len(st.running), over, stop, need, short, topup, done_attempts, done_invalid, kind, stopped, dict(st.rejected))


def report(s: Status) -> str:
    kind = s.kind
    ratio = s.invalid / s.attempts if s.attempts else 0.0
    lines = [f"attempts {s.attempts} (valid {s.valid}, invalid {s.invalid}, invalid share {ratio:.1%}, stop above {MAX_INVALID:.0%}), "
             f"not played {s.unplayed}, still running {s.pending}"]
    if s.over:
        lines.append(f"{s.over} invalid games have a replay longer than max_frames {MAX_FRAMES} (047-R6 3)")
    if s.running and kind.mass:
        done_ratio = s.done_invalid / s.done_attempts if s.done_attempts else 0.0
        lines.append(f"{s.running} runs not ended (no {DONE_MARK}; a copied run folder needs it too): their games are progress only, no short verdict; the stop verdicts count ended runs only: "
                     f"attempts {s.done_attempts}, invalid {s.done_invalid}, invalid share {done_ratio:.1%} ({kind.stop_rule})")
    elif s.running:
        lines.append(f"{s.running} runs not ended: progress only, no stop or short verdict (047-R12)")
    if s.stop:
        lines.append(f"STOP: invalid games are over {MAX_INVALID:.0%} of the attempts ({kind.stop_rule})")
    for (c, m), (bad, tried) in sorted(s.stopped.items()):
        lines.append(f"CELL STOP: {kind.cells[c][0]} {kind.cells[c][1]} {MAPS[m]}: invalid {bad} of {tried} attempts in ended runs; stopped once its invalid share went over {MAX_INVALID:.0%} "
                     f"at {SLOT_STOP_MIN} attempts or more when a run ended, or left out of a part plan that ran: "
                     f"no more games in later part run plans and top-ups ({kind.stop_rule})")
    for (c, m), n in sorted(s.rejected.items()):
        lines.append(f"REJECTED: {kind.cells[c][0]} {kind.cells[c][1]} {MAPS[m]} {n}: games hostd rejected ({QUARANTINE_DETAIL}), not played: "
                     f"no attempt and not invalid, missing valid games ({kind.stop_rule})")
    for (c, m), n in sorted(s.need.items()):
        lines.append(f"  {kind.cells[c][0]} {kind.cells[c][1]} {MAPS[m]}: {n} valid games missing")
    for (c, m), n in sorted(s.short.items()):
        lines.append(f"SHORT: {kind.cells[c][0]} {kind.cells[c][1]} {MAPS[m]}: {n} valid games short, no attempt left "
                     f"({kind.max_attempts} attempts or {kind.seeds_per_slot} reserved seeds used, {kind.rule})")
    return "\n".join(lines)


def exit_code(s: Status) -> int:
    return EXIT_STOP if s.stop else EXIT_SHORT if s.short else 0


def missing_parts(st: Slots) -> list[int]:
    return [p for p in range(1, MASS_PARTS + 1) if p not in st.part_slots]


def write_topup(out_dir: Path, runs: list[Path], part: int, cut: list[Path] = (), kind: Kind = BOTGEN) -> tuple[Status, Path | None]:
    parts = kind.extra_parts
    assert part in parts, f"--part must be in {parts[0]}..{parts[-1]}"
    st = collect(runs, cut, kind)
    assert not st.running, (f"runs not ended (no {DONE_MARK}): {', '.join(str(r) for r in st.running)}; top up after they end, "
                            f"or name a run cut off for good with --cut (a copied run folder needs its {DONE_MARK} too)")
    if kind.parts:
        gone = missing_parts(st)
        assert not gone, f"part plans not in --runs: {', '.join(part_stem(p) for p in gone)}; top up after every part plan has run ({kind.rule})"
    s = status(st, kind)
    if s.stop or not s.topup:
        return s, None
    stem = f"{kind.stem}_{EXTRA}{part}"
    text, seeds = render(stem.replace("_", "-"), s.topup, kind)
    return s, write(out_dir, stem, text, seeds, kind)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="write config/plans/iron_botgen.toml (11 cells x 2 maps x 20 games)")
    p.add_argument("--out-dir", type=Path, default=PLANS, help="output folder, also scanned for seed overlap")
    p = sub.add_parser("mass-plan", help=f"write config/plans/{part_stem(1)}.toml..{part_stem(MASS_PARTS)}.toml "
                                         f"(7 cells x 2 maps x {MASS_GAMES} games in {MASS_PARTS} parts, 047-R15)")
    p.add_argument("--out-dir", type=Path, default=PLANS, help="output folder, also scanned for seed overlap")
    p.add_argument("--part", type=int, default=None,
                   help=f"write the run plan of this part (1..{MASS_PARTS}) to --out, without the cells and maps stopped in --runs (047-R15 4)")
    p.add_argument("--out", type=Path, default=None, help="--part: the run plan file, outside config/plans")
    p.add_argument("--runs", type=Path, nargs="*", default=[], help="--part: all mass run folders so far (the copied raw folders), needed from part 2 on, without part K")
    p.add_argument("--cut", type=Path, nargs="*", default=[], help="--part: runs of --runs cut off for good (no summary.md)")
    for prefix, kind in (("", BOTGEN), ("mass-", MASS)):
        for name, text in (("status", f"count valid / invalid games of the runs; exit {EXIT_STOP} = stop (invalid over 25%%), {EXIT_SHORT} = a cell is short"),
                           ("topup", f"write {kind.stem}_extra<part>.toml with new seeds for the missing valid games; exit {EXIT_STOP} / {EXIT_SHORT} as status")):
            q = sub.add_parser(prefix + name, help=text)
            q.add_argument("--runs", type=Path, nargs="+", required=True,
                           help=f"run output folders (plan.toml, games.jsonl, replays/; a new folder per run) of all {kind.label} plans so far; a run has ended when it has {DONE_MARK}")
            q.add_argument("--cut", type=Path, nargs="*", default=[], help="runs of --runs cut off for good (no summary.md): their games without a record are not played")
            if name == "topup":
                q.add_argument("--part", type=int, required=True, help="top-up number, 1 for the first top-up, 2 for the next, ...")
                q.add_argument("--out-dir", type=Path, default=PLANS, help="output folder, also scanned for seed overlap")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        write_main(a.out_dir)
        return
    if a.cmd == "mass-plan":
        if a.part is None:
            assert a.out is None and not a.runs and not a.cut, "--out / --runs / --cut go with --part"
            write_parts(a.out_dir)
        else:
            assert a.out is not None, "--part needs --out (the run plan file, outside config/plans)"
            assert 1 <= a.part <= MASS_PARTS, f"--part must be in 1..{MASS_PARTS}"
            write_run_plan(a.part, a.out, a.runs, a.cut, a.out_dir)
        return
    kind = MASS if a.cmd.startswith("mass-") else BOTGEN
    if a.cmd.endswith("status"):
        s = status(collect(a.runs, a.cut, kind), kind)
        print(report(s))
        sys.exit(exit_code(s))
    s, out = write_topup(a.out_dir, a.runs, a.part, a.cut, kind)
    print(report(s))
    if out is None and not s.stop:
        print("no top-up plan: every cell and map has its valid games or no attempt left")
    sys.exit(exit_code(s))
