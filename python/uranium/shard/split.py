"""Game split, test-only trunks, half-round sample, automation account list (040-R5, 040-R28)."""

import argparse
import hashlib
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from uranium.shard.build import BOT_SOURCES, BRANCH_SOURCES, HUMAN_SOURCES, is_source

TRAIN = "train"
VAL = "val"
TEST = "test"
HALF_ROUND = "half_round"
BUCKETS = 100
TRAIN_END = 90
VAL_END = 95
TEST_ONLY_SOURCES = ("probe",)
HASHES = Path("datasets/replays/build/hashes")
TEST_ONLY_GAMES = HASHES / "test_only_probe.txt"
TEST_ONLY_PROBE_TRUNKS = HASHES / "test_only_probe_trunks.txt"
TEST_ONLY_B1_TRUNKS = HASHES / "test_only_b1_trunks.txt"
HALF_ROUND_SEED = HASHES / "half_round_seed.txt"
HALF_ROUND_UNITS = HASHES / "half_round_units.txt"
LADDER_SOURCES = ("scr_ladder",)


def bucket(unit: str) -> int:
    return int.from_bytes(hashlib.sha256(("game:" + unit).encode()).digest()[:8], "big") % BUCKETS


def share_of_bucket(b: int) -> str:
    return TRAIN if b < TRAIN_END else VAL if b < VAL_END else TEST


def is_sha_hex(s: str) -> bool:
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def read_hash_list(path: Path) -> frozenset[str]:
    out = set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip().lower()
        if s:
            if not is_sha_hex(s):
                raise ValueError(f"{path}:{n}: not a sha256 hex line")
            out.add(s)
    return frozenset(out)


def write_hash_list(path: Path, hashes: Iterable[str]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(h + "\n" for h in sorted(set(hashes))), encoding="utf-8", newline="\n")
    tmp.replace(path)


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


def load_rules(shared_root: Path) -> SplitRules:
    root = Path(shared_root)
    hr = root / HALF_ROUND_UNITS
    return SplitRules(test_only_games=read_hash_list(root / TEST_ONLY_GAMES),
                      test_only_trunks=read_hash_list(root / TEST_ONLY_PROBE_TRUNKS) | read_hash_list(root / TEST_ONLY_B1_TRUNKS),
                      seed=read_seed(root / HALF_ROUND_SEED), half_round=read_hash_list(hr) if hr.exists() else None)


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


def probe_trunks(metas: Iterable[dict], listed: frozenset[str]) -> tuple[frozenset[str], set[str]]:
    found, trunks = set(), set()
    for m in metas:
        h = str(m.get("rep_sha256", "")).lower()
        if h in listed:
            found.add(h)
            if is_branch(m):
                trunks.add(unit_of(m))
    return frozenset(trunks), set(listed) - found


def account_hash(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


def _player_name(meta: dict, slot) -> str | None:
    for p in (meta.get("game_info") or {}).get("players") or []:
        if p.get("id") == slot:
            return str(p.get("name", ""))
    return None


def ladder_suspect_accounts(metas: Iterable[dict]) -> frozenset[str]:
    out = set()
    for m in metas:
        if not is_source(str(m.get("src", "")), LADDER_SOURCES):
            continue
        for flag, slot in (("automation_suspect", "perspective"), ("enemy_automation_suspect", "enemy")):
            if m.get(flag):
                name = _player_name(m, m.get(slot))
                if name is None:
                    raise ValueError(f"{m.get('rep_sha256')}: {slot} player not in game_info (040-R28)")
                out.add(account_hash(name))
    return frozenset(out)


def write_account_list(path: Path, hashes: Iterable[str]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(h + "\n" for h in sorted(set(hashes))), encoding="utf-8", newline="\n")
    tmp.replace(path)


def automation_kept(meta: dict, account_lists: dict[str, frozenset[str]]) -> bool:
    src = str(meta.get("src", ""))
    if is_source(src, BOT_SOURCES) or not is_source(src, HUMAN_SOURCES):
        return True
    if meta.get("automation_suspect"):
        return False
    players = (meta.get("game_info") or {}).get("players") or []
    for name, accounts in account_lists.items():
        if accounts and is_source(src, (name,)) and any(account_hash(str(p.get("name", ""))) in accounts for p in players):
            return False
    return True


def select(items: list, rules: SplitRules, account_lists: dict[str, frozenset[str]]) -> dict[str, list]:
    if rules.half_round is None:
        raise ValueError(f"no {HALF_ROUND_UNITS.name}: run split half-round once (040-R5)")
    out = {TRAIN: [], VAL: [], TEST: [], HALF_ROUND: []}
    for it in items:
        s = share(it.meta, rules)
        unit = unit_of(it.meta)
        if unit in rules.half_round and s != VAL:
            raise ValueError(f"half-round unit {unit} is not in the validation share (040-R5)")
        if not automation_kept(it.meta, account_lists):
            continue
        out[s].append(it)
        if unit in rules.half_round:
            out[HALF_ROUND].append(it)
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
    p = argparse.ArgumentParser(prog="python -m uranium.shard.split", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("accounts", help="ladder automation account list from build meta (040-R28)")
    a.add_argument("--out", required=True, type=Path, help="list file, one sha256 hex per line")
    a.add_argument("folders", nargs="+", type=Path, help="bundle folders")
    t = sub.add_parser("test-trunks", help=f"write {TEST_ONLY_PROBE_TRUNKS} from the listed test-only games (040-R5)")
    t.add_argument("--allow-missing", action="store_true", help="write even if some listed games are not in the folders")
    h = sub.add_parser("half-round", help=f"draw {HALF_ROUND_UNITS} once from every bundle folder (040-R5)")
    for q in (t, h):
        q.add_argument("--root", type=Path, default=None, help="shared drive root (default URANIUM_SHARED_DIR)")
        q.add_argument("folders", nargs="+", type=Path, help="bundle folders")
    args = p.parse_args(argv)
    if args.cmd == "accounts":
        hashes = ladder_suspect_accounts(_metas(args.folders))
        write_account_list(args.out, hashes)
        print(f"{len(hashes)} accounts", flush=True)
        return 0
    root = _root(args.root)
    if args.cmd == "test-trunks":
        trunks, missing = probe_trunks(_metas(args.folders), read_hash_list(root / TEST_ONLY_GAMES))
        if missing and not args.allow_missing:
            print(f"{len(missing)} listed games not in the folders, nothing written", file=sys.stderr)
            return 1
        write_hash_list(root / TEST_ONLY_PROBE_TRUNKS, trunks)
        print(f"{len(trunks)} trunks, {len(missing)} listed games missing", flush=True)
        return 0
    out = root / HALF_ROUND_UNITS
    if out.exists():
        print(f"{out} exists: drawn once (040-R5), delete it to draw again", file=sys.stderr)
        return 1
    units = draw_half_round(_metas(args.folders), load_rules(root))
    write_hash_list(out, units)
    print(f"{len(units)} half-round units", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
