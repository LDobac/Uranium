import hashlib
import json
from pathlib import Path

import numpy as np

from uranium import tables as ut
from uranium.diag.gate.measure import GROUPS, SETS, enemy_name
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


def human_item(it) -> bool:
    from uranium.shard.build import HUMAN_SOURCES

    return str(it.meta.get("src", "")) in HUMAN_SOURCES


def public_bot_item(it) -> bool:
    from uranium.diag.gate.tables import BOTS

    name = enemy_name(it.meta).lower()
    return not human_item(it) and any(b.lower() in name for b in BOTS)


SET_RULES = {"all": None, "human": human_item, "public_bot": public_bot_item}


def gate_starts(items, *, trigger: int, interval: int, every: int, seed: int, step_frames: int = STEP_FRAMES, pre_of=None,
                actions_of=None, sets=("all",)) -> list[dict]:
    actions_of = actions_of or (lambda it: data_actions(it, step_frames, pre_of))
    for name in sets:
        if name not in SET_RULES:
            raise ValueError(f"start set {name!r} not in {tuple(SET_RULES)}")
    if "all" not in sets:
        raise ValueError("start sets need 'all': ①-1·①-2·①-3 and ①-S1 read only the 'all' set (050-R11)")
    cands = {}
    for it in sorted(items, key=lambda x: x.key):
        if not any(SET_RULES[n] is None or SET_RULES[n](it) for n in sets):
            continue
        rep, persp = it.key[0], int(it.key[1])
        first = branch_first_step(it.meta, step_frames)
        n = int(it.steps(step_frames))
        cands[it.key] = (it, [(rep, persp, int(s)) for s in trigger_steps(actions_of(it), first, step_frames)],
                         [(rep, persp, int(s)) for s in interval_steps(n, every, first)])
    got: dict = {}
    for name in sets:
        rule = SET_RULES[name]
        mine = [c for c in cands.values() if rule is None or rule(c[0])]
        trig = _cap([x for c in mine for x in c[1]], trigger, seed)
        taken = set(trig)
        inter = _cap([x for c in mine for x in c[2] if x not in taken], interval, seed)
        for x in trig:
            got.setdefault(x, {})[name] = "trigger"
        for x in inter:
            got.setdefault(x, {})[name] = "interval"
    out = []
    for (r, p, st), memb in sorted(got.items()):
        first = next(n for n in sets if n in memb)
        out.append({"rep": r, "persp": p, "step": st, "group": memb[first], "sets": memb})
    return out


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


def write(path: Path, starts: list[dict], data: str = "") -> None:
    if data:
        starts = [{**s, "data": data} for s in starts]
    for s in starts:
        if s["group"] not in GROUPS:
            raise ValueError(f"group {s['group']!r} not in {GROUPS}")
        for name, g in (s.get("sets") or {}).items():
            if name not in SETS or g not in GROUPS:
                raise ValueError(f"start set {name!r} / group {g!r} not in {SETS} / {GROUPS}")
    Path(path).write_text("".join(json.dumps(s, sort_keys=True) + "\n" for s in starts), encoding="utf-8")


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
