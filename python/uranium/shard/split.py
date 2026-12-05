"""Game split and automation account list (040-R5, 040-R28)."""

import argparse
import hashlib
import sys
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from uranium.shard.build import BOT_SOURCES, BRANCH_SOURCES, HUMAN_SOURCES, _is

TRAIN = "train"
VAL = "val"
TEST = "test"
HALF_ROUND = "half_round"
BUCKETS = 100
TRAIN_END = 90
VAL_END = 95
TEST_ONLY_SOURCES = ("probe",)
TEST_ONLY_GAMES = Path("datasets/replays/build/hashes/test_only_probe.txt")
LADDER_SOURCES = ("scr_ladder",)


def bucket(unit: str) -> int:
    return int.from_bytes(hashlib.sha256(unit.encode()).digest()[:8], "big") % BUCKETS


def share_of_bucket(b: int) -> str:
    return TRAIN if b < TRAIN_END else VAL if b < VAL_END else TEST


def read_hash_list(path: Path) -> frozenset[str]:
    out = set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip().lower()
        if s:
            if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
                raise ValueError(f"{path}:{n}: not a sha256 hex line")
            out.add(s)
    return frozenset(out)


@dataclass(frozen=True)
class SplitRules:
    test_only_sources: tuple[str, ...] = TEST_ONLY_SOURCES
    test_only_games: frozenset[str] = frozenset()
    test_only_units: frozenset[str] = frozenset()


def load_rules(shared_root: Path, test_only_units: Iterable[str] = ()) -> SplitRules:
    return SplitRules(test_only_games=read_hash_list(Path(shared_root) / TEST_ONLY_GAMES),
                      test_only_units=frozenset(test_only_units))


def unit_of(meta: dict) -> str:
    src = str(meta.get("src", ""))
    if _is(src, BRANCH_SOURCES):
        trunk = meta.get("trunk")
        if not trunk:
            raise ValueError(f"branch game {meta.get('rep_sha256')}: no trunk in meta (040-R5, 048-R13)")
        return "trunk:" + str(trunk)
    return "game:" + str(meta["rep_sha256"])


def _test_only(meta: dict, rules: SplitRules) -> bool:
    return _is(str(meta.get("src", "")), rules.test_only_sources) or str(meta.get("rep_sha256", "")).lower() in rules.test_only_games


def share(meta: dict, rules: SplitRules) -> str:
    unit = unit_of(meta)
    if _test_only(meta, rules) or unit in rules.test_only_units:
        return TEST
    return share_of_bucket(bucket(unit))


def close_rules(metas: Iterable[dict], rules: SplitRules) -> SplitRules:
    units = {unit_of(m) for m in metas if _test_only(m, rules)}
    return replace(rules, test_only_units=rules.test_only_units | units)


@dataclass
class Split:
    shares: list[str]
    units: dict[str, set[str]]
    half_round: list[str]


def half_round_size(n_test_units: int) -> int:
    return (n_test_units + 5) // 10


def half_round_sample(val_units: Iterable[str], n_test_units: int, seed: int) -> list[str]:
    units = sorted(set(val_units))
    k = min(half_round_size(n_test_units), len(units))
    return sorted(units, key=lambda u: (hashlib.sha256(f"{seed}:{u}".encode()).digest(), u))[:k]


def split(metas: list[dict], rules: SplitRules, seed: int) -> Split:
    rules = close_rules(metas, rules)
    shares = [share(m, rules) for m in metas]
    units = {TRAIN: set(), VAL: set(), TEST: set()}
    for m, s in zip(metas, shares):
        units[s].add(unit_of(m))
    return Split(shares, units, half_round_sample(units[VAL], len(units[TEST]), seed))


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
        if not _is(str(m.get("src", "")), LADDER_SOURCES):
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
    if _is(src, BOT_SOURCES) or not _is(src, HUMAN_SOURCES):
        return True
    if meta.get("automation_suspect"):
        return False
    players = (meta.get("game_info") or {}).get("players") or []
    for name, accounts in account_lists.items():
        if accounts and _is(src, (name,)) and any(account_hash(str(p.get("name", ""))) in accounts for p in players):
            return False
    return True


def select(items: list, rules: SplitRules, account_lists: dict[str, frozenset[str]], seed: int) -> dict[str, list]:
    sp = split([it.meta for it in items], rules, seed)
    half = set(sp.half_round)
    out = {TRAIN: [], VAL: [], TEST: [], HALF_ROUND: []}
    for it, s in zip(items, sp.shares):
        if not automation_kept(it.meta, account_lists):
            continue
        out[s].append(it)
        if s == VAL and unit_of(it.meta) in half:
            out[HALF_ROUND].append(it)
    return out


def _metas(folders: Iterable[Path]) -> list[dict]:
    from uranium.shard import Reader

    out = []
    for folder in folders:
        r = Reader(Path(folder))
        out.extend(r.meta(e) for e in r.entries)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium.shard.split", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("accounts", help="ladder automation account list from build meta (040-R28)")
    a.add_argument("--out", required=True, type=Path, help="list file, one sha256 hex per line")
    a.add_argument("folders", nargs="+", type=Path, help="bundle folders")
    args = p.parse_args(argv)
    hashes = ladder_suspect_accounts(_metas(args.folders))
    write_account_list(args.out, hashes)
    print(f"{len(hashes)} accounts", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
