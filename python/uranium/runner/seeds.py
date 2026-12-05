"""Plan seed range check (050-R19): reserved evaluation / A/B / G1 seed ranges and the generators that must avoid them."""

import argparse
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

from uranium.runner.plan import PlanError, load_plan, unit_hash

RESERVED_PURPOSES = ("eval", "ab", "g1")
GENERATOR_PURPOSES = ("league", "dyna", "dagger", "data")
U32 = 0xFFFFFFFF


class SeedRangeError(ValueError):
    pass


@dataclass(frozen=True)
class SeedRange:
    purpose: str
    first: int
    last: int

    def __contains__(self, seed: int) -> bool:
        return self.first <= seed <= self.last


DEFAULT_TABLE = Path(__file__).resolve().parents[3] / "config" / "seed_ranges.toml"


def parse_ranges(d: dict) -> list[SeedRange]:
    if not d.get("range"):
        raise SeedRangeError("seed range table has no [[range]] yet (050-R19 values pending)")
    out = []
    for r in d.get("range", []):
        if not isinstance(r, dict) or set(r) != {"purpose", "first", "last"}:
            raise SeedRangeError("every [[range]] needs exactly purpose, first, last")
        p, a, b = r["purpose"], r["first"], r["last"]
        if p not in RESERVED_PURPOSES:
            raise SeedRangeError(f"range purpose {p!r} not in {RESERVED_PURPOSES}")
        if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= U32 for v in (a, b)) or a > b:
            raise SeedRangeError(f"range {p}: first..last must be u32 with first <= last")
        out.append(SeedRange(p, a, b))
    if {r.purpose for r in out} != set(RESERVED_PURPOSES):
        raise SeedRangeError(f"table must give a range for each of {RESERVED_PURPOSES}")
    spans = sorted(out, key=lambda r: r.first)
    for a, b in zip(spans, spans[1:]):
        if b.first <= a.last:
            raise SeedRangeError(f"ranges {a.purpose} and {b.purpose} overlap")
    return out


def load_ranges(path: Path) -> list[SeedRange]:
    try:
        return parse_ranges(tomllib.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise SeedRangeError(f"{path}: {e}") from None


def reserved(seed: int, ranges: list[SeedRange]) -> SeedRange | None:
    return next((r for r in ranges if seed in r), None)


def check_seeds(seeds: list[int], purpose: str, ranges: list[SeedRange]) -> list[str]:
    errors = []
    if purpose in RESERVED_PURPOSES:
        own = [r for r in ranges if r.purpose == purpose]
        bad = [s for s in seeds if not any(s in r for r in own)]
        if bad:
            errors.append(f"{len(bad)} seeds outside the {purpose} range (first {bad[0]})")
    elif purpose in GENERATOR_PURPOSES:
        hits = [(s, r.purpose) for s in seeds if (r := reserved(s, ranges)) is not None]
        if hits:
            errors.append(f"{len(hits)} seeds inside reserved ranges (first {hits[0][0]} in {hits[0][1]})")
    else:
        raise SeedRangeError(f"purpose {purpose!r} not in {RESERVED_PURPOSES + GENERATOR_PURPOSES}")
    if len(set(seeds)) != len(seeds):
        errors.append("duplicate seeds")
    return errors


def generator_seed(key: int, ranges: list[SeedRange]) -> int:
    i = key
    while True:
        seed = int(unit_hash(i) * (U32 + 1)) & U32
        if reserved(seed, ranges) is None:
            return seed
        i += 1 << 32


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium plan-check", description=__doc__)
    p.add_argument("--plan", required=True, action="append", type=Path)
    p.add_argument("--purpose", required=True, choices=RESERVED_PURPOSES + GENERATOR_PURPOSES)
    p.add_argument("--ranges", type=Path, default=DEFAULT_TABLE, help="seed range table (TOML [[range]] purpose, first, last), default config/seed_ranges.toml")
    a = p.parse_args(argv)
    try:
        ranges = load_ranges(a.ranges)
        failed = 0
        for path in a.plan:
            errs = check_seeds(load_plan(path).all_seeds(), a.purpose, ranges)
            print(f"{path}: {'REFUSED: ' + '; '.join(errs) if errs else 'ok'} (050-R19)")
            failed += bool(errs)
    except (SeedRangeError, PlanError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    return 1 if failed else 0
