"""Writes the teacher check and teacher botgen game plans and keeps the reserved seed blocks"""

import argparse
import functools
import tomllib
from pathlib import Path

from uranium import _core

ROOT = Path(__file__).resolve().parents[3]
TEACHER_OUT = ROOT / "config" / "plans" / "teacher_check.toml"
TEACHER = '{ kind = "t0", race = "terran", build = "terran_react" }'
TEACHER_MAX_FRAMES = 14400
OPPONENTS = (
    ("T0 zerg_rush", '{ kind = "t0", race = "zerg", build = "zerg_rush" }'),
    ("ualbertabot12poollings", '{ kind = "oss", name = "ualbertabot12poollings", race = "zerg" }'),
)
MAPS = ("fighting_spirit", "circuit_breaker")
GAMES = 32
FIRST_SEED = 45001

BOTGEN_RUSH = (
    ("T0 zerg_rush", '{ kind = "t0", race = "zerg", build = "zerg_rush" }'),
    ("ualbertabot12poollings", '{ kind = "oss", name = "ualbertabot12poollings", race = "zerg" }'),
    ("ualbertabot9pool10lings", '{ kind = "oss", name = "ualbertabot9pool10lings", race = "zerg" }'),
    ("ualbertabot9poolhydra", '{ kind = "oss", name = "ualbertabot9poolhydra", race = "zerg" }'),
)
BOTGEN_MACRO = (
    ("ualbertabot2hatchhydra", '{ kind = "oss", name = "ualbertabot2hatchhydra", race = "zerg" }'),
    ("ualbertabot3hatchmuta", '{ kind = "oss", name = "ualbertabot3hatchmuta", race = "zerg" }'),
    ("steamhammer2hatchmuta", '{ kind = "oss", name = "steamhammer2hatchmuta", race = "zerg" }'),
    ("T0 zerg_muta", '{ kind = "t0", race = "zerg", build = "zerg_muta" }'),
    ("T0 zerg standard", '{ kind = "t0", race = "zerg" }'),
)
BOTGEN_RUSH_GAMES = 200
BOTGEN_MACRO_GAMES = 40
BOTGEN_SEED_KEY = 60000
CHECK_SEED_RANGES = ((46000, 40), (47000, 10))


def splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def botgen_seeds(first: int, count: int) -> list[int]:
    return [splitmix64(BOTGEN_SEED_KEY + n) >> 32 for n in range(first, first + count)]


def render_botgen(name: str, opponents, games: int, seeds: list[int]) -> str:
    lines = [
        f'name = "{name}"',
        "save_replay = true",
        "wall_timeout_s = 7200",
        f"max_frames = {TEACHER_MAX_FRAMES}",
        "seeds = [",
    ]
    k = 0
    for opp, _ in opponents:
        for m in MAPS:
            block = seeds[k:k + games]
            for i in range(0, games, 8):
                lines.append("  " + ", ".join(str(s) for s in block[i:i + 8]) + ",")
            k += games
    assert k == len(seeds)
    lines.append("]")
    for _, p1 in opponents:
        for m in MAPS:
            lines += ["[[matchup]]", f'map = "{m}"', f"games = {games}", f"p0 = {TEACHER}", f"p1 = {p1}"]
    return "\n".join(lines) + "\n"


def write_botgen(out_dir: Path) -> None:
    n_rush = len(BOTGEN_RUSH) * len(MAPS) * BOTGEN_RUSH_GAMES
    n_macro = len(BOTGEN_MACRO) * len(MAPS) * BOTGEN_MACRO_GAMES
    rush = botgen_seeds(1, n_rush)
    macro = botgen_seeds(n_rush + 1, n_macro)
    taken = set(_core.rush_check_seeds(len(OPPONENTS) * len(MAPS), FIRST_SEED))
    for base, count in CHECK_SEED_RANGES:
        taken.update(range(base + 1, base + count + 1))
    assert len(set(rush + macro)) == n_rush + n_macro, "botgen seeds repeat"
    assert not taken & set(rush + macro), "a botgen seed is a check plan seed"
    for name, opps, games, seeds in (
        ("teacher-botgen-rush", BOTGEN_RUSH, BOTGEN_RUSH_GAMES, rush),
        ("teacher-botgen-macro", BOTGEN_MACRO, BOTGEN_MACRO_GAMES, macro),
    ):
        out = out_dir / (name.replace("-", "_") + ".toml")
        out.write_bytes(render_botgen(name, opps, games, seeds).encode("utf-8"))
        hits = sum(_core.start_slots(s, 0)[2] for s in seeds)
        print(f"{out}: {len(seeds)} games, first-target hit {hits} ({hits / len(seeds):.1%}, natural 1/3)")


def plan_seeds(path: Path) -> set[int]:
    p = tomllib.loads(path.read_text(encoding="utf-8"))
    if "seeds" in p:
        return set(p["seeds"])
    base = p.get("seed_base", 1000)
    if p.get("same_seed", False):
        return {base}
    total = sum(m.get("games", 0) for m in p.get("matchup", []))
    return set(range(base + 1, base + total + 1))


def write_botgen_extra(out_dir: Path, first: int, name: str) -> None:
    n_prev = (len(BOTGEN_RUSH) * BOTGEN_RUSH_GAMES + len(BOTGEN_MACRO) * BOTGEN_MACRO_GAMES) * len(MAPS)
    assert first > n_prev, f"--first-game must be after the first two botgen plans (> {n_prev})"
    n = len(BOTGEN_MACRO) * len(MAPS) * BOTGEN_MACRO_GAMES
    seeds = botgen_seeds(first, n)
    out = out_dir / (name.replace("-", "_") + ".toml")
    assert len(set(seeds)) == n, "botgen seeds repeat"
    taken = set(botgen_seeds(1, n_prev)) | set(_core.rush_check_seeds(len(OPPONENTS) * len(MAPS), FIRST_SEED))
    for base, count in CHECK_SEED_RANGES:
        taken.update(range(base + 1, base + count + 1))
    for other in sorted(out_dir.glob("*.toml")):
        if other.resolve() != out.resolve():
            taken |= plan_seeds(other)
    assert not taken & set(seeds), "a seed of this plan is another plan's (botgen or check)"
    text = render_botgen(name, BOTGEN_MACRO, BOTGEN_MACRO_GAMES, seeds)
    out.write_bytes(text.encode("utf-8"))
    hits = sum(_core.start_slots(s, 0)[2] for s in seeds)
    print(f"{out}: {n} games, first-target hit {hits} ({hits / n:.1%}, natural 1/3), {len(taken)} other seeds disjoint")


DAGGER_SEED_KEY = 70000
DAGGER_ROUND_STRIDE = 600


DISTILL_SEED_KEY = 80000
DISTILL_ROUND_STRIDE = 600
DISTILL_EXTRA_BASE = 100000
DISTILL_EXTRA_ROUND = 10000
DISTILL_ROUNDS_RESERVED = 10
assert DISTILL_ROUNDS_RESERVED * DISTILL_ROUND_STRIDE < DISTILL_EXTRA_BASE


def generated_seeds() -> set[int]:
    n_prev = (len(BOTGEN_RUSH) * BOTGEN_RUSH_GAMES + len(BOTGEN_MACRO) * BOTGEN_MACRO_GAMES) * len(MAPS)
    taken = set(botgen_seeds(1, n_prev + 400)) | set(_core.rush_check_seeds(len(OPPONENTS) * len(MAPS), FIRST_SEED))
    for base, count in CHECK_SEED_RANGES:
        taken.update(range(base + 1, base + count + 1))
    return taken


def taken_seeds(out_dir: Path, skip: tuple[Path, ...]) -> set[int]:
    taken = generated_seeds()
    skip = tuple(p.resolve() for p in skip)
    for other in sorted(out_dir.rglob("*.toml")):
        if other.resolve() not in skip and not is_m2b_copy(other):
            taken |= plan_seeds(other)
    return taken


def _seed_list(path: Path) -> list[int] | None:
    return tomllib.loads(path.read_text(encoding="utf-8")).get("seeds")


def is_m2b_copy(path: Path) -> bool:
    if "_m2b_" not in path.name:
        return False
    orig = path.with_name(path.name.replace("_m2b_", "_m2_", 1))
    if not orig.is_file():
        return False
    a, b = _seed_list(orig), _seed_list(path)
    return a is not None and a == b


TP_TEACHER = '{ kind = "t0", race = "terran", build = "terran_tp" }'
TP_T0 = (
    ("T0 protoss", '{ kind = "t0", race = "protoss" }'),
    ("T0 terran", '{ kind = "t0", race = "terran" }'),
)
TP_T1 = (
    ("ualbertabot protoss", '{ kind = "oss", name = "ualbertabot", race = "protoss" }'),
    ("stardust", '{ kind = "oss", name = "stardust", race = "protoss" }'),
    ("ualbertabot terran", '{ kind = "oss", name = "ualbertabot", race = "terran" }'),
    ("iron", '{ kind = "oss", name = "iron", race = "terran" }'),
)
TP_CHECK_T0_GAMES = 32
TP_CHECK_T1_GAMES = 10
TP_CHECK_MAX_FRAMES = 86400
TP_BOTGEN_T0_GAMES = 150
TP_BOTGEN_T1_GAMES = 25
TP_SEED_KEY = 1_000_000
TP_CHECK_FIRST = 1
TP_BOTGEN_FIRST = 1001
TP_DEV_SEEDS = range(77001, 77265)
TP_DEV_TUNE = range(5001, 5133)


def tp_dev_seeds() -> set[int]:
    return set(TP_DEV_SEEDS) | {splitmix64(TP_SEED_KEY + n) >> 32 for n in TP_DEV_TUNE}
RESERVED_ROUNDS = 10
TP_EXTRA_BASE = 10000
TP_EXTRA_PART = 1000
TP_EXTRA_PARTS = 10
TP_EXTRA_RACE_UNIT = 16
TP_EXTRA_MAX = TP_EXTRA_PART // TP_EXTRA_RACE_UNIT * TP_EXTRA_RACE_UNIT
TP_EXTRA_RACES = {"P": "protoss", "T": "terran"}


def tp_race(p1: str) -> str:
    return next(k for k, race in TP_EXTRA_RACES.items() if f'race = "{race}"' in p1)


def tp_blocks(check: bool, extra: dict[str, int] | None = None) -> list[tuple[str, str, str, int]]:
    t0, t1 = (TP_CHECK_T0_GAMES, TP_CHECK_T1_GAMES) if check else (TP_BOTGEN_T0_GAMES, TP_BOTGEN_T1_GAMES)
    blocks = [(o, p1, m, g) for opps, g in ((TP_T0, t0), (TP_T1, t1)) for o, p1 in opps for m in MAPS]
    if extra:
        assert not check, "a top-up is of the botgen plan"
        assert set(extra) <= set(TP_EXTRA_RACES), f"top-up races are {sorted(TP_EXTRA_RACES)}"
        for r, n in extra.items():
            assert n >= 0 and n % TP_EXTRA_RACE_UNIT == 0, \
                f"--extra-{r.lower()} must be a multiple of {TP_EXTRA_RACE_UNIT} (the race's 022-R12 ratio exactly); round it up"
        total = sum(extra.values())
        assert 0 < total <= TP_EXTRA_MAX, f"--extra-p + --extra-t must be in {TP_EXTRA_RACE_UNIT}..{TP_EXTRA_MAX} (one part's seed block); split it over --part runs"
        full = {r: sum(g for _, p1, _, g in blocks if tp_race(p1) == r) for r in TP_EXTRA_RACES}
        blocks = [(o, p1, m, g * extra.get(tp_race(p1), 0) // full[tp_race(p1)]) for o, p1, m, g in blocks]
        blocks = [b for b in blocks if b[3] > 0]
        assert sum(b[3] for b in blocks) == total
    return blocks


def tp_first(check: bool, extra: dict[str, int] | None = None, part: int = 1) -> int:
    if extra:
        assert 1 <= part <= TP_EXTRA_PARTS, f"--part must be in 1..{TP_EXTRA_PARTS} (the botgen top-up seed blocks)"
        return TP_EXTRA_BASE + (part - 1) * TP_EXTRA_PART + 1
    return TP_CHECK_FIRST if check else TP_BOTGEN_FIRST


def tp_seeds(check: bool, extra: dict[str, int] | None = None, part: int = 1) -> tuple[int, list[int]]:
    first = tp_first(check, extra, part)
    n = sum(g for *_, g in tp_blocks(check, extra))
    return first, [splitmix64(TP_SEED_KEY + k) >> 32 for k in range(first, first + n)]


def tp_extra_block(part: int) -> set[int]:
    first = tp_first(False, {"P": TP_EXTRA_RACE_UNIT}, part)
    return {splitmix64(TP_SEED_KEY + k) >> 32 for k in range(first, first + TP_EXTRA_PART)}


EXPLORE_SEED_KEY = 7_000_000
EXPLORE_BLOCK = range(1, 10_101)


def explore_block() -> set[int]:
    return {splitmix64(EXPLORE_SEED_KEY + k) >> 32 for k in EXPLORE_BLOCK}


BRANCH_B2_SEED_KEY = 9_000_000
BRANCH_B2_BLOCK = range(1, 1001)


def branch_b2_seed(n: int) -> int:
    assert n in BRANCH_B2_BLOCK, f"B2 trunk game number {n} is outside the B2 seed block {BRANCH_B2_BLOCK[0]}..{BRANCH_B2_BLOCK[-1]}"
    return splitmix64(BRANCH_B2_SEED_KEY + n) >> 32


def branch_b2_block() -> set[int]:
    return {branch_b2_seed(k) for k in BRANCH_B2_BLOCK}


IRON_SEED_KEY = 12_000_000
IRON_BLOCK = range(1, 1761)
T1_CEILING_SEED_KEY = 11_000_000
T1_CEILING_BLOCK = range(1, 2221)


def iron_block() -> set[int]:
    return {splitmix64(IRON_SEED_KEY + k) >> 32 for k in IRON_BLOCK}


def t1_ceiling_block() -> set[int]:
    return {splitmix64(T1_CEILING_SEED_KEY + k) >> 32 for k in T1_CEILING_BLOCK}


IRON_MASS_SEED_KEY = 13_000_000
IRON_MASS_SLOTS = 14
IRON_MASS_SEEDS_PER_SLOT = 1720
IRON_MASS_SIZE = IRON_MASS_SLOTS * IRON_MASS_SEEDS_PER_SLOT
IRON_MASS_SKIP = (4865, 16972, 20701)


def iron_mass_skip_set() -> set[int]:
    return reserved_seeds(skip_iron_mass=True) | generated_seeds() | set(tp_seeds(True)[1]) | set(tp_seeds(False)[1])


def iron_mass_walk(skip: set[int] | None = None) -> tuple[tuple[int, ...], tuple[int, ...]]:
    seeds: list[int] = []
    skipped: list[int] = []
    seen: set[int] = set()
    n = 0
    while len(seeds) < IRON_MASS_SIZE:
        n += 1
        s = splitmix64(IRON_MASS_SEED_KEY + n) >> 32
        if (n in IRON_MASS_SKIP if skip is None else s in skip) or s in seen:
            skipped.append(n)
            continue
        seen.add(s)
        seeds.append(s)
    return tuple(seeds), tuple(skipped)


@functools.cache
def iron_mass_seeds() -> tuple[int, ...]:
    seeds, skipped = iron_mass_walk()
    assert skipped == IRON_MASS_SKIP, "the Iron mass seed block repeats a value: it must stay fixed (047-R15)"
    return seeds


def iron_mass_block() -> set[int]:
    return set(iron_mass_seeds())


def reserved_seeds(skip_teacher_round: bool = False, skip_tp_extra_part: int | None = None, skip_teacher_round_z: bool = False,
                   skip_explore: bool = False, skip_branch_b2: bool = False, skip_iron: bool = False, skip_iron_mass: bool = False) -> set[int]:
    n = RESERVED_ROUNDS * DAGGER_ROUND_STRIDE
    s = {splitmix64(DAGGER_SEED_KEY + k) >> 32 for k in range(1, n + 1)}
    s |= {splitmix64(DISTILL_SEED_KEY + k) >> 32 for k in range(1, DISTILL_ROUNDS_RESERVED * DISTILL_ROUND_STRIDE + 1)}
    top = range(DISTILL_EXTRA_BASE + 1, DISTILL_EXTRA_BASE + DISTILL_ROUNDS_RESERVED * DISTILL_EXTRA_ROUND + 1)
    s |= {splitmix64(DISTILL_SEED_KEY + k) >> 32 for k in top}
    if not skip_teacher_round:
        s |= {splitmix64(TEACHER_ROUND_SEED_KEY + k) >> 32 for k in TEACHER_ROUND_BLOCK}
    if not skip_teacher_round_z:
        s |= teacher_round_z_block()
    for part in range(1, TP_EXTRA_PARTS + 1):
        if part != skip_tp_extra_part:
            s |= tp_extra_block(part)
    if not skip_explore:
        s |= explore_block()
    if not skip_branch_b2:
        s |= branch_b2_block()
    if not skip_iron:
        s |= iron_block()
    if not skip_iron_mass:
        s |= iron_mass_block()
    return s | tp_dev_seeds() | t1_ceiling_block()


def render_tp(check: bool, name: str, extra: dict[str, int] | None = None, part: int = 1) -> tuple[str, list[int]]:
    blocks = tp_blocks(check, extra)
    _, seeds = tp_seeds(check, extra, part)
    n = len(seeds)
    assert len(set(seeds)) == n, "022 teacher seeds repeat"
    for c in (True, False):
        if extra or c != check:
            assert not set(seeds) & set(tp_seeds(c)[1]), "the 022 check, botgen and top-up plans share a seed"
    max_frames = TP_CHECK_MAX_FRAMES if check else TEACHER_MAX_FRAMES
    lines = [
        f'name = "{name}"',
        "save_replay = true",
        "wall_timeout_s = 7200",
        f"max_frames = {max_frames}",
        "seeds = [",
    ]
    k = 0
    for opp, _, m, games in blocks:
        block = seeds[k:k + games]
        for i in range(0, games, 8):
            lines.append("  " + ", ".join(str(s) for s in block[i:i + 8]) + ",")
        k += games
    lines.append("]")
    for _, p1, m, games in blocks:
        lines += ["[[matchup]]", f'map = "{m}"', f"games = {games}", f"p0 = {TP_TEACHER}", f"p1 = {p1}"]
    return "\n".join(lines) + "\n", seeds


def write_tp(out_dir: Path, check: bool, out: Path | None = None, extra: dict[str, int] | None = None, part: int = 1) -> Path:
    if extra:
        stem = f"teacher_botgen_tp_x{part}"
    else:
        stem = "teacher_tp_check" if check else "teacher_botgen_tp"
    own = out_dir / f"{stem}.toml"
    out = out or own
    text, seeds = render_tp(check, stem.replace("_", "-"), extra, part)
    taken = taken_seeds(out_dir, (out, own)) | reserved_seeds(skip_tp_extra_part=part if extra else None)
    assert not taken & set(seeds), "a seed of this plan is another plan's (botgen, check, dagger, distill, protocol or development)"
    if extra:
        want = tomllib.loads(text)
        for f in {out.resolve(), own.resolve()}:
            if f.exists():
                have = tomllib.loads(f.read_text(encoding="utf-8"))
                assert plan_seeds(f) == set(seeds) and have.get("seeds") == want["seeds"], \
                    f"{f} exists with other seeds: refusing to overwrite it (games of it may be played); use another --part / --out"
                assert have.get("matchup") == want["matchup"], \
                    f"{f} exists with other matchups (another --extra-p / --extra-t split): refusing to overwrite it (games of it may be played); use another --part / --out"
    out.write_bytes(text.encode("utf-8"))
    hits = sum(_core.start_slots(s, 0)[2] for s in seeds)
    print(f"{out}: {len(seeds)} games, first-target hit {hits} ({hits / len(seeds):.1%}, natural 1/3), {len(taken)} other seeds disjoint")
    return out


TEACHER_ROUND_SEED_KEY = 3_000_000
TEACHER_ROUND_BLOCK = range(1, 601)
TEACHER_ROUND_Z_SEED_KEY = 5_000_000
TEACHER_ROUND_Z_BLOCK = range(1, 3001)


def teacher_round_z_block() -> set[int]:
    return {splitmix64(TEACHER_ROUND_Z_SEED_KEY + k) >> 32 for k in TEACHER_ROUND_Z_BLOCK}


def render(name: str) -> str:
    blocks = len(OPPONENTS) * len(MAPS)
    seeds = _core.rush_check_seeds(blocks, FIRST_SEED)
    assert len(seeds) == blocks * GAMES
    lines = [
        f'name = "{name}"',
        "save_replay = true",
        "wall_timeout_s = 7200",
        f"max_frames = {TEACHER_MAX_FRAMES}",
        "seeds = [",
    ]
    k = 0
    for opp, _ in OPPONENTS:
        for m in MAPS:
            block = seeds[k:k + GAMES]
            for i in range(0, GAMES, 8):
                lines.append("  " + ", ".join(str(s) for s in block[i:i + 8]) + ",")
            k += GAMES
    lines.append("]")
    for _, p1 in OPPONENTS:
        for m in MAPS:
            lines += [
                "[[matchup]]",
                f'map = "{m}"',
                f"games = {GAMES}",
                f"p0 = {TEACHER}",
                f"p1 = {p1}",
            ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default=None, help="plan name (the evaluation stage name; default teacher-check)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--botgen", action="store_true", help="write the two teacher botgen plans")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "config" / "plans", help="--botgen / --teacher-tp / --botgen-tp output folder, also scanned for seed overlap")
    ap.add_argument("--first-game", type=int, default=None,
                    help="--botgen: write one more macro plan from this botgen game number (> 2,000) instead")
    ap.add_argument("--extra-p", type=int, default=0,
                    help="--botgen-tp: N more teacher botgen games against Protoss (a multiple of 16)")
    ap.add_argument("--extra-t", type=int, default=0,
                    help="--botgen-tp: M more teacher botgen games against Terran (multiple of 16; N + M <= 992 per --part)")
    ap.add_argument("--part", type=int, default=None,
                    help="top-up part 1..10, a new one per top-up (own seed block); required with --extra-p/-t")
    ap.add_argument("--teacher-tp", action="store_true", help="write the check plan of the terran_tp teacher (config/plans/teacher_tp_check.toml)")
    ap.add_argument("--botgen-tp", action="store_true", help="write the botgen plan of the terran_tp teacher (config/plans/teacher_botgen_tp.toml)")
    a = ap.parse_args(argv)
    if a.teacher_tp or a.botgen_tp:
        assert not (a.teacher_tp and a.botgen_tp), "--teacher-tp and --botgen-tp are separate plans"
        assert not (a.botgen or a.first_game is not None or a.name), "--teacher-tp / --botgen-tp take only --out-dir / --out (--botgen-tp also --extra-p / --extra-t / --part)"
        topup = bool(a.extra_p or a.extra_t)
        assert a.botgen_tp or not (topup or a.part is not None), "--extra-p / --extra-t / --part are for --botgen-tp, not --teacher-tp"
        assert topup == (a.part is not None), "--botgen-tp --extra-p N / --extra-t M needs --part K (1 for the first top-up, 2 for the next, ...) and --part needs a count"
        extra = {r: n for r, n in (("P", a.extra_p), ("T", a.extra_t)) if n} if topup else None
        write_tp(a.out_dir, a.teacher_tp, a.out, extra, a.part or 1)
        return
    assert not (a.extra_p or a.extra_t or a.part is not None), "--extra-p / --extra-t / --part are for --botgen-tp"
    if a.first_game is not None:
        assert a.botgen and a.name, "--first-game needs --botgen and --name"
        write_botgen_extra(a.out_dir, a.first_game, a.name)
        return
    if a.botgen:
        write_botgen(a.out_dir)
        return
    out = a.out or TEACHER_OUT
    out.write_bytes(render(a.name or "teacher-check").encode("utf-8"))
    print(f"{out}: {len(OPPONENTS) * len(MAPS)} matchups x {GAMES} games")
