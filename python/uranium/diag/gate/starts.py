import hashlib
import json
from pathlib import Path

import numpy as np

from uranium import tables as ut
from uranium.diag.gate.measure import GROUPS
from uranium.shard.loader import branch_first_step
from uranium.step import STEP_FRAMES, frame_of

TRIGGER_GROUPS = ("build", "addon", "train", "research", "upgrade")
TRIGGER_EXTRA = ("Land_CommandCenter_Pos",)
EARLY_ONLY = {"Train_SCV": 10 * 60 * 24}


def trigger_table() -> tuple[frozenset, dict]:
    acts = ut.rows("actions")
    ids = frozenset(int(a["id"]) for a in acts if a["group"] in TRIGGER_GROUPS or a["name"] in TRIGGER_EXTRA)
    early = {int(a["id"]): frames for a in acts for name, frames in EARLY_ONLY.items() if a["name"] == name}
    return ids, early


def _rank(seed: int, rep: str, persp: int, step: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{rep}:{persp}:{step}".encode()).digest()[:8], "little")


def data_actions(it, step_frames: int = STEP_FRAMES, pre_of=None) -> np.ndarray:
    from uranium import feat, label, maps
    from uranium.shard import wmtargets as wt
    from uranium.shard.feed import SELF, game_info_msg

    n = int(it.steps(step_frames))
    reader = wt.RetryReader(it.folder)
    fe = feat.Features()
    try:
        fe.begin(game_info_msg(it.meta, SELF), pre_of(it.meta) if pre_of is not None else None, maps.family_index(str(it.meta.get("map_family", ""))),
                 replay_labels=True)
        steps, _ = label.steps(fe, label.Commands.from_blob(reader.cmd(it.entry)), n, 0, None, step_frames)
    finally:
        fe.close()
    return steps["action"].astype(np.int64)


def trigger_steps(actions: np.ndarray, first: int, step_frames: int = STEP_FRAMES) -> np.ndarray:
    ids, early = trigger_table()
    s = np.arange(len(actions))
    hit = np.isin(actions, sorted(ids)) & (s >= first)
    fr = frame_of(0, step_frames) + step_frames * s
    for a, frames in early.items():
        hit &= ~((actions == a) & (fr >= frames))
    return s[hit]


def interval_steps(n: int, every: int, first: int) -> np.ndarray:
    return np.arange(first, n, every)


def gate_starts(items, *, trigger: int, interval: int, every: int, seed: int, step_frames: int = STEP_FRAMES, pre_of=None,
                actions_of=None) -> list[dict]:
    actions_of = actions_of or (lambda it: data_actions(it, step_frames, pre_of))
    trig, inter = [], []
    for it in sorted(items, key=lambda x: x.key):
        rep, persp = it.key[0], int(it.key[1])
        first = branch_first_step(it.meta, step_frames)
        n = int(it.steps(step_frames))
        trig += [(rep, persp, int(s)) for s in trigger_steps(actions_of(it), first, step_frames)]
        inter += [(rep, persp, int(s)) for s in interval_steps(n, every, first)]
    trig = _cap(trig, trigger, seed)
    taken = set(trig)
    inter = _cap([x for x in inter if x not in taken], interval, seed)
    out = [{"rep": r, "persp": p, "step": s, "group": "trigger"} for r, p, s in trig]
    out += [{"rep": r, "persp": p, "step": s, "group": "interval"} for r, p, s in inter]
    return sorted(out, key=lambda d: (d["rep"], d["persp"], d["step"]))


def _cap(cands: list, count: int, seed: int) -> list:
    return sorted(sorted(cands, key=lambda x: _rank(seed, *x))[:count])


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
