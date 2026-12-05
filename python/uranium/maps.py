import os
import threading
import tomllib
import unicodedata
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from uranium import cpp, feat, proto

MAPS_DIR_KEY = "URANIUM_MAPS_DIR"
FAMILIES_FILE = cpp.ROOT / "config" / "map_families.toml"
TARGET_FAMILIES = ("fighting_spirit", "circuit_breaker")
CACHED, RESOURCES, REPLAY_BUILD, MISSING = "cached", "resources", "replay_build", "missing"


class MapRefused(RuntimeError):
    rejected = True


@dataclass(frozen=True)
class Family:
    name: str
    name_patterns: tuple
    chk_sha256: tuple


@cache
def families() -> tuple[Family, ...]:
    d = tomllib.loads(FAMILIES_FILE.read_text(encoding="utf-8"))
    return tuple(Family(f["name"], tuple(p.lower() for p in f.get("name_patterns", [])), tuple(f.get("chk_sha256", []))) for f in d["family"])


def clean_title(map_name: str) -> str:
    return "".join(c for c in map_name if unicodedata.category(c) != "Cc").lower()


def classify(map_name: str, chk_sha256: str = "") -> str:
    title = clean_title(map_name)
    for f in families():
        if (chk_sha256 and chk_sha256 in f.chk_sha256) or any(p in title for p in f.name_patterns):
            return f.name
    return "other"


def family_index(family: str) -> int:
    return {"fighting_spirit": 0, "circuit_breaker": 1}.get(family, 2)


def maps_dir() -> Path | None:
    v = os.environ.get(MAPS_DIR_KEY, "")
    return Path(v) if v else None


@dataclass
class MapInfo:
    map_hash: str
    map_name: str
    family: str
    pre: feat.Precompute | None
    source: str


def game_map(game_info_msg: bytes) -> tuple[str, str]:
    _, body, _ = proto.decode(game_info_msg)
    name = bytes(body["map_name"]).split(b"\0", 1)[0].decode("utf-8", "replace")
    return bytes(body["map_hash"]).hex(), name


_lock = threading.Lock()
_built: dict[tuple[str, str], feat.Precompute] = {}


@cache
def _features() -> feat.Features:
    return feat.Features()


def live_precompute(dir_: Path, game_info_msg: bytes) -> tuple[feat.Precompute | None, str]:
    h, _ = game_map(game_info_msg)
    p = feat.read_precompute(dir_ / f"{h}.toml")
    if p is not None:
        return p, CACHED
    r = feat.read_resources(dir_ / f"{h}.resources.toml")
    if r is None:
        return None, MISSING
    chk, resources = r
    p = feat.read_precompute(dir_ / f"{chk}.toml") if chk else None
    if p is not None:
        return p, REPLAY_BUILD
    key = (str(dir_), h)
    with _lock:
        if key not in _built:
            _built[key] = _features().map_precompute(game_info_msg, resources)
        return _built[key], RESOURCES


def for_session(game_info_msg: bytes, dir_: Path | None = None) -> MapInfo:
    h, name = game_map(game_info_msg)
    family = classify(name)
    d = dir_ if dir_ is not None else maps_dir()
    pre, source = live_precompute(d, game_info_msg) if d is not None else (None, MISSING)
    if pre is None and family in TARGET_FAMILIES:
        why = (f"{MAPS_DIR_KEY} is not set" if d is None else
               f"no current map precompute (v{feat.PRECOMPUTE_VERSION}) for {name!r} in {d}: neither {h}.toml nor {h}.resources.toml "
               f"(no precompute generator in this repo since the Rust removal; a new map needs a Python port, 062)")
        raise MapRefused(f"refusing the game on target map family {family} (031): {why}")
    return MapInfo(h, name, family, pre, source)
