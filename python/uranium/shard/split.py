import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from uranium.shard.build import BOT_SOURCES, HUMAN_SOURCES, _is

TRAIN = "train"
VAL = "val"
TEST = "test"
BUCKETS = 100
TRAIN_END = 90
VAL_END = 95
TEST_ONLY_SOURCES = ("probe",)
BRANCH_SOURCES = ("branch",)


def bucket(unit: str) -> int:
    return int.from_bytes(hashlib.sha256(unit.encode()).digest()[:8], "big") % BUCKETS


def share_of_bucket(b: int) -> str:
    return TRAIN if b < TRAIN_END else VAL if b < VAL_END else TEST


@dataclass(frozen=True)
class SplitRules:
    trunk_of: Callable[[dict], str | None] | None = None
    test_only_sources: tuple[str, ...] = TEST_ONLY_SOURCES
    test_only_units: frozenset[str] = frozenset()


def unit_of(meta: dict, rules: SplitRules) -> str:
    src = str(meta.get("src", ""))
    if _is(src, BRANCH_SOURCES):
        trunk = rules.trunk_of(meta) if rules.trunk_of else None
        if not trunk:
            raise ValueError(f"branch game {meta.get('rep_sha256')}: no trunk id (040-R5 split by trunk)")
        return "trunk:" + trunk
    return "game:" + str(meta["rep_sha256"])


def share(meta: dict, rules: SplitRules) -> str:
    unit = unit_of(meta, rules)
    if _is(str(meta.get("src", "")), rules.test_only_sources) or unit in rules.test_only_units:
        return TEST
    return share_of_bucket(bucket(unit))


def half_round_size(n_test_units: int) -> int:
    return (n_test_units + 5) // 10


def half_round_sample(val_units: Iterable[str], n_test_units: int, seed: int) -> list[str]:
    units = sorted(set(val_units))
    k = min(half_round_size(n_test_units), len(units))
    return sorted(units, key=lambda u: (hashlib.sha256(f"{seed}:{u}".encode()).digest(), u))[:k]


def account_hash(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


def read_account_list(path: Path) -> frozenset[str]:
    out = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip().lower()
        if s:
            if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
                raise ValueError(f"{path}: not a sha256 hex line")
            out.add(s)
    return frozenset(out)


def automation_kept(meta: dict, account_lists: dict[str, frozenset[str]]) -> bool:
    src = str(meta.get("src", ""))
    if _is(src, BOT_SOURCES) or not _is(src, HUMAN_SOURCES):
        return True
    if meta.get("automation_suspect"):
        return False
    players = (meta.get("game_info") or {}).get("players") or []
    for name, accounts in account_lists.items():
        if _is(src, (name,)) and any(account_hash(str(p.get("name", ""))) in accounts for p in players):
            return False
    return True
