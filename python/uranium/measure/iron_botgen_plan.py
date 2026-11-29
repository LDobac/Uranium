"""Writes the Iron teacher game plans (047-R6): the 440-game plan, top-up plans for invalid games, and the run status"""

import argparse
import json
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from uranium.measure import rush_check_plan as rcp

ROOT = Path(__file__).resolve().parents[3]
PLANS = ROOT / "config" / "plans"
STEM = "iron_botgen"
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
MAX_INVALID = 0.25
MAX_FRAMES = 86400
WALL_TIMEOUT_S = 7200
TOPUP_PARTS = range(1, MAX_ATTEMPTS - GAMES + 1)
assert len(CELLS) * len(MAPS) * MAX_ATTEMPTS == len(rcp.IRON_BLOCK)

Slot = tuple[int, int]


def seed(cell: int, m: int, k: int) -> int:
    assert 0 <= cell < len(CELLS) and 0 <= m < len(MAPS) and 1 <= k <= MAX_ATTEMPTS, (cell, m, k)
    return rcp.splitmix64(rcp.IRON_SEED_KEY + (cell * len(MAPS) + m) * MAX_ATTEMPTS + k) >> 32


def seed_table() -> dict[int, tuple[int, int, int]]:
    t = {seed(c, m, k): (c, m, k) for c in range(len(CELLS)) for m in range(len(MAPS)) for k in range(1, MAX_ATTEMPTS + 1)}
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
    attempts: dict[Slot, set[int]] = field(default_factory=dict)
    valid: dict[Slot, int] = field(default_factory=dict)
    invalid: dict[Slot, int] = field(default_factory=dict)
    pending: dict[Slot, int] = field(default_factory=dict)

    def add(self, d: dict[Slot, int], s: Slot) -> None:
        d[s] = d.get(s, 0) + 1

    def totals(self) -> tuple[int, int, int, int]:
        v, i, p = (sum(d.values()) for d in (self.valid, self.invalid, self.pending))
        return v + i, v, i, p


def read_rows(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[int(r["game_id"])] = r
    return rows


def is_valid(run: Path, n: int, row: dict) -> bool:
    rep = run / "replays" / f"g{n}.rep"
    return row.get("outcome") == "Finished" and rep.is_file() and rep.stat().st_size > 0


def collect(runs: list[Path]) -> Slots:
    table = seed_table()
    st = Slots()
    seen: dict[int, Path] = {}
    for run in runs:
        plan = tomllib.loads((run / "plan.toml").read_text(encoding="utf-8"))
        seeds = plan.get("seeds")
        assert seeds, f"{run}: plan without a seeds list is not an Iron plan"
        assert plan.get("max_frames") == MAX_FRAMES and plan.get("wall_timeout_s") == WALL_TIMEOUT_S and plan.get("save_replay") is True, \
            f"{run}: plan conditions differ from 047-R6 (max_frames {MAX_FRAMES}, wall_timeout_s {WALL_TIMEOUT_S}, save_replay)"
        games = [m for m in plan["matchup"] for _ in range(m["games"])]
        assert len(games) == len(seeds), f"{run}: {len(seeds)} seeds for {len(games)} games"
        rows = read_rows(run / "games.jsonl")
        assert set(rows) <= set(range(1, len(seeds) + 1)), f"{run}: games.jsonl has game ids outside the plan"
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
            st.attempts.setdefault(slot, set()).add(k)
            row = rows.get(n)
            if row is None:
                st.add(st.pending, slot)
            elif is_valid(run, n, row):
                st.add(st.valid, slot)
            else:
                st.add(st.invalid, slot)
    return st


@dataclass
class Status:
    attempts: int
    valid: int
    invalid: int
    pending: int
    stop: bool
    need: dict[Slot, int]
    short: dict[Slot, int]
    topup: list[tuple[int, int, list[int]]]


def status(st: Slots) -> Status:
    attempts, valid, invalid, pending = st.totals()
    stop = attempts > 0 and invalid > MAX_INVALID * attempts
    need, short, topup = {}, {}, []
    for c in range(len(CELLS)):
        for m in range(len(MAPS)):
            s = (c, m)
            used = st.attempts.get(s, set())
            have = st.valid.get(s, 0) + st.pending.get(s, 0)
            want = GAMES - st.valid.get(s, 0)
            if want <= 0:
                continue
            need[s] = want
            free = [k for k in range(1, MAX_ATTEMPTS + 1) if k not in used]
            gap = GAMES - have
            if gap > 0 and free:
                topup.append((c, m, free[:gap]))
            if gap > len(free):
                short[s] = gap - len(free)
    return Status(attempts, valid, invalid, pending, stop, need, short, topup)


def report(s: Status) -> str:
    ratio = s.invalid / s.attempts if s.attempts else 0.0
    lines = [f"attempts {s.attempts} (valid {s.valid}, invalid {s.invalid}, invalid share {ratio:.1%}, stop above {MAX_INVALID:.0%}), not played {s.pending}"]
    if s.stop:
        lines.append(f"STOP: invalid games are over {MAX_INVALID:.0%} of the attempts (047-R12)")
    for (c, m), n in sorted(s.need.items()):
        lines.append(f"  {CELLS[c][0]} {CELLS[c][1]} {MAPS[m]}: {n} valid games missing")
    for (c, m), n in sorted(s.short.items()):
        lines.append(f"SHORT: {CELLS[c][0]} {CELLS[c][1]} {MAPS[m]}: {n} games short after {MAX_ATTEMPTS} attempts (047-R6 4)")
    return "\n".join(lines)


def write_topup(out_dir: Path, runs: list[Path], part: int) -> tuple[Status, Path | None]:
    assert part in TOPUP_PARTS, f"--part must be in {TOPUP_PARTS[0]}..{TOPUP_PARTS[-1]}"
    s = status(collect(runs))
    assert s.pending == 0, f"{s.pending} games of the given runs are not played yet: top up after the runs end"
    if s.stop or not s.topup:
        return s, None
    stem = f"{STEM}_x{part}"
    text, seeds = render(stem.replace("_", "-"), s.topup)
    return s, write(out_dir, stem, text, seeds)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="write config/plans/iron_botgen.toml (11 cells x 2 maps x 20 games)")
    p.add_argument("--out-dir", type=Path, default=PLANS, help="output folder, also scanned for seed overlap")
    for name, text in (("status", "count valid / invalid games of the runs, the 25%% stop rule and the short cells"),
                       ("topup", "write iron_botgen_x<part>.toml with new seeds for the missing valid games")):
        q = sub.add_parser(name, help=text)
        q.add_argument("--runs", type=Path, nargs="+", required=True, help="run output folders (plan.toml, games.jsonl, replays/) of all Iron plans so far")
        if name == "topup":
            q.add_argument("--part", type=int, required=True, help="top-up number, 1 for the first top-up, 2 for the next, ...")
            q.add_argument("--out-dir", type=Path, default=PLANS, help="output folder, also scanned for seed overlap")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        write_main(a.out_dir)
        return
    if a.cmd == "status":
        s = status(collect(a.runs))
        print(report(s))
        sys.exit(2 if s.stop else 0)
    s, out = write_topup(a.out_dir, a.runs, a.part)
    print(report(s))
    if s.stop:
        sys.exit(2)
    if out is None:
        print("no top-up plan: every cell and map has its valid games or is short after its attempts")
