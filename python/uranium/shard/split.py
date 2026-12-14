"""Game split, test-only trunks, half-round sample (040-R5)."""

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from uranium.shard.build import BRANCH_SOURCES, TEST_ONLY_SOURCES, is_source
from uranium.shard.hashlist import HASHES, is_sha_hex, read_hash_list, write_hash_list

TRAIN = "train"
VAL = "val"
TEST = "test"
HALF_ROUND = "half_round"
HALF_ROUND_BC = "half_round_bc"
BUCKETS = 100
TRAIN_END = 90
VAL_END = 95
TEST_ONLY_GAMES = HASHES / "test_only_probe.txt"
TEST_ONLY_PROBE_TRUNKS = HASHES / "test_only_probe_trunks.txt"
TEST_ONLY_B1_TRUNKS = HASHES / "test_only_b1_trunks.txt"
HALF_ROUND_SEED = HASHES / "half_round_seed.txt"
HALF_ROUND_UNITS = HASHES / "half_round_units.txt"
HALF_ROUND_BC_UNITS = HASHES / "half_round_bc_units.txt"


def bucket(unit: str) -> int:
    return int.from_bytes(hashlib.sha256(("game:" + unit).encode()).digest()[:8], "big") % BUCKETS


def share_of_bucket(b: int) -> str:
    return TRAIN if b < TRAIN_END else VAL if b < VAL_END else TEST


def read_seed(path: Path) -> int:
    lines = [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(lines) != 1 or not lines[0].isdigit():
        raise ValueError(f"{path}: one decimal seed line")
    return int(lines[0])


@dataclass(frozen=True)
class SplitRules:
    test_only_sources: tuple[str, ...] = TEST_ONLY_SOURCES
    test_only_games: frozenset[str] = frozenset()
    test_only_trunks: frozenset[str] = frozenset()
    seed: int = 0
    half_round: frozenset[str] | None = None
    half_round_bc: frozenset[str] | None = None


def load_rules(shared_root: Path) -> SplitRules:
    root = Path(shared_root)
    hr, hb = root / HALF_ROUND_UNITS, root / HALF_ROUND_BC_UNITS
    return SplitRules(test_only_games=read_hash_list(root / TEST_ONLY_GAMES),
                      test_only_trunks=read_hash_list(root / TEST_ONLY_PROBE_TRUNKS) | read_hash_list(root / TEST_ONLY_B1_TRUNKS),
                      seed=read_seed(root / HALF_ROUND_SEED), half_round=read_hash_list(hr) if hr.exists() else None,
                      half_round_bc=read_hash_list(hb) if hb.exists() else None)


def is_branch(meta: dict) -> bool:
    return is_source(str(meta.get("src", "")), BRANCH_SOURCES)


def unit_of(meta: dict) -> str:
    if is_branch(meta):
        trunk = str(meta.get("trunk") or "").lower()
        if not is_sha_hex(trunk):
            raise ValueError(f"branch game {meta.get('rep_sha256')}: trunk in meta must be the trunk replay sha256 (040-R5, 048-R13)")
        return trunk
    return str(meta["rep_sha256"]).lower()


def share(meta: dict, rules: SplitRules) -> str:
    unit = unit_of(meta)
    listed = str(meta.get("rep_sha256", "")).lower() in rules.test_only_games
    if is_branch(meta) and listed and unit not in rules.test_only_trunks:
        raise ValueError(f"listed test-only game {meta.get('rep_sha256')}: trunk not in {TEST_ONLY_PROBE_TRUNKS.name}, run split test-trunks (040-R5)")
    if listed or is_source(str(meta.get("src", "")), rules.test_only_sources) or unit in rules.test_only_trunks:
        return TEST
    return share_of_bucket(bucket(unit))


def half_round_size(n_test_units: int) -> int:
    return (n_test_units + 5) // 10


def half_round_sample(val_units: Iterable[str], n_test_units: int, seed: int) -> list[str]:
    units = sorted(set(val_units))
    k = min(half_round_size(n_test_units), len(units))
    return sorted(units, key=lambda u: (hashlib.sha256(f"{seed}:{u}".encode()).digest(), u))[:k]


def units_by_share(metas: Iterable[dict], rules: SplitRules) -> dict[str, set[str]]:
    units = {TRAIN: set(), VAL: set(), TEST: set()}
    for m in metas:
        units[share(m, rules)].add(unit_of(m))
    return units


def draw_half_round(metas: Iterable[dict], rules: SplitRules) -> list[str]:
    units = units_by_share(metas, rules)
    n = len(units[TEST] | rules.test_only_trunks)
    return half_round_sample(units[VAL], n, rules.seed)


def draw_half_round_bc(metas: Iterable[dict], rules: SplitRules, sources: Iterable[str]) -> tuple[list[str], dict]:
    want = set(sources)
    if not want:
        raise ValueError("--sources: name the BC sources of stage 2 (041-R14, 040-R5)")
    units = units_by_share((m for m in metas if str(m.get("src", "")) in want), rules)
    n = len(units[TEST])
    drawn = half_round_sample(units[VAL], n, rules.seed)
    return drawn, {"sources": sorted(want), "seed": rules.seed, "test_units": n, "val_units": len(units[VAL]), "units": len(drawn)}


def probe_trunks(metas: Iterable[dict], listed: frozenset[str]) -> tuple[frozenset[str], set[str]]:
    found, trunks = set(), set()
    for m in metas:
        h = str(m.get("rep_sha256", "")).lower()
        if h in listed:
            found.add(h)
            if is_branch(m):
                trunks.add(unit_of(m))
    return frozenset(trunks), set(listed) - found


def select(items: list, rules: SplitRules) -> dict[str, list]:
    if rules.half_round is None:
        raise ValueError(f"no {HALF_ROUND_UNITS.name}: run split half-round once (040-R5)")
    out = {TRAIN: [], VAL: [], TEST: [], HALF_ROUND: []}
    bc = rules.half_round_bc
    if bc is not None:
        out[HALF_ROUND_BC] = []
    for it in items:
        s = share(it.meta, rules)
        unit = unit_of(it.meta)
        if (unit in rules.half_round or (bc is not None and unit in bc)) and s != VAL:
            raise ValueError(f"half-round unit {unit} is not in the validation share (040-R5)")
        out[s].append(it)
        if unit in rules.half_round:
            out[HALF_ROUND].append(it)
        if bc is not None and unit in bc:
            out[HALF_ROUND_BC].append(it)
    return out


def _metas(folders: Iterable[Path]) -> list[dict]:
    from uranium.shard import Reader

    out = []
    for folder in folders:
        r = Reader(Path(folder))
        out.extend(r.meta(e) for e in r.entries)
    return out


def _root(v: Path | None) -> Path:
    if v is not None:
        return v
    sd = os.environ.get("URANIUM_SHARED_DIR")
    if not sd:
        raise SystemExit("--root or URANIUM_SHARED_DIR needed")
    return Path(sd)


def main(argv: list[str] | None = None) -> int:
    from uranium import env

    env.load()
    p = argparse.ArgumentParser(prog="python -m uranium.shard.split", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("test-trunks", help=f"write {TEST_ONLY_PROBE_TRUNKS} from the listed test-only games (040-R5)")
    t.add_argument("--allow-missing", action="store_true", help="write even if some listed games are not in the folders")
    h = sub.add_parser("half-round", help=f"draw {HALF_ROUND_UNITS} (or with --bc {HALF_ROUND_BC_UNITS}) once from every bundle folder (040-R5)")
    h.add_argument("--bc", action="store_true", help=f"stage 2 BC half-round sample of the --sources games only: {HALF_ROUND_BC_UNITS} (041-R14)")
    h.add_argument("--sources", nargs="*", default=[], help="with --bc: the BC sources of stage 2 ([data] sources)")
    for q in (t, h):
        q.add_argument("--root", type=Path, default=None, help="shared drive root (default URANIUM_SHARED_DIR)")
        q.add_argument("folders", nargs="+", type=Path, help="bundle folders")
    args = p.parse_args(argv)
    if args.cmd == "half-round" and bool(args.sources) != args.bc:
        p.error("--bc and --sources go together (040-R5)")
    root = _root(args.root)
    if args.cmd == "test-trunks":
        trunks, missing = probe_trunks(_metas(args.folders), read_hash_list(root / TEST_ONLY_GAMES))
        if missing and not args.allow_missing:
            print(f"{len(missing)} listed games not in the folders, nothing written", file=sys.stderr)
            return 1
        write_hash_list(root / TEST_ONLY_PROBE_TRUNKS, trunks)
        print(f"{len(trunks)} trunks, {len(missing)} listed games missing", flush=True)
        return 0
    out = root / (HALF_ROUND_BC_UNITS if args.bc else HALF_ROUND_UNITS)
    if out.exists():
        print(f"{out} exists: drawn once (040-R5), delete it to draw again", file=sys.stderr)
        return 1
    if args.bc:
        units, rec = draw_half_round_bc(_metas(args.folders), load_rules(root), args.sources)
        out.with_suffix(".json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(rec, sort_keys=True), flush=True)
    else:
        units = draw_half_round(_metas(args.folders), load_rules(root))
    write_hash_list(out, units)
    print(f"{len(units)} half-round units", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
