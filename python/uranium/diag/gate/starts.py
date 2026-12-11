import hashlib
import json
from pathlib import Path

from uranium.diag.gate.measure import GROUPS


def _rank(seed: int, rep: str, persp: int, step: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{rep}:{persp}:{step}".encode()).digest()[:8], "little")


def interval_starts(items, every: int, step_frames: int, first: int, tail: int) -> list[dict]:
    out = []
    for it in items:
        n = int(it.steps(step_frames))
        for s in range(first, n - tail, every):
            out.append({"rep": it.key[0], "persp": int(it.key[1]), "step": s, "group": "interval"})
    return out


def cap(starts: list[dict], count: int, seed: int) -> list[dict]:
    if len(starts) <= count:
        return list(starts)
    ranked = sorted(starts, key=lambda s: _rank(seed, s["rep"], s["persp"], s["step"]))
    return sorted(ranked[:count], key=lambda s: (s["rep"], s["persp"], s["step"]))


def write(path: Path, starts: list[dict]) -> None:
    for s in starts:
        if s["group"] not in GROUPS:
            raise ValueError(f"group {s['group']!r} not in {GROUPS}")
    Path(path).write_text("".join(json.dumps(s, sort_keys=True) + "\n" for s in starts), encoding="utf-8")


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
