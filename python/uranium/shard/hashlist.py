from collections.abc import Iterable
from pathlib import Path

HASHES = Path("datasets/replays/build/hashes")


def is_sha_hex(s: str) -> bool:
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def read_hash_list(path: Path) -> frozenset[str]:
    return parse_hash_list(Path(path).read_bytes(), path)


def parse_hash_list(data: bytes, name) -> frozenset[str]:
    out = set()
    for n, line in enumerate(data.decode("utf-8").splitlines(), 1):
        s = line.strip().lower()
        if s:
            if not is_sha_hex(s):
                raise ValueError(f"{name}:{n}: not a sha256 hex line")
            out.add(s)
    return frozenset(out)


def write_hash_list(path: Path, hashes: Iterable[str]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(h + "\n" for h in sorted(set(hashes))), encoding="utf-8", newline="\n")
    tmp.replace(path)
