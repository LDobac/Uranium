import functools
import hashlib

import numpy as np

from uranium import tables as ut
from uranium import wmlabel
from uranium.diag.gate import stats as gs

PROBE_ROWS = 100
PROBE_SEED = 0
PROBE_MAX_FRAME = 21600
FPS = 24
MINUTE = 60 * FPS
FUTURE_TOL = 64
RUSH_FRAME = 2280
IN60 = 60 * FPS
MIN_GAMES = 10
BASE_LO, BASE_HI = 0.02, 0.98
WIN_BINS = ((0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, None))
NOT_ARMY = {"Worker", "Building"}
COMBAT_FLAGS = {"Spellcaster", "ProducesUnits"}
GAS = ("Terran_Refinery", "Zerg_Extractor", "Protoss_Assimilator")
TOWN = ("Zerg_Hatchery", "Zerg_Lair", "Zerg_Hive", "Protoss_Nexus", "Terran_Command_Center")
UNKNOWN = 255
TIMELINE = np.dtype([("unit", "<i4"), ("step", "<u4"), ("arrive", "u1"), ("open", "u1"), ("pool", "<i2"), ("gas", "<i2"), ("town", "<i2"),
                     ("army", "<i4"), ("seen", "<i4"), ("scv", "<i2"), ("rax", "<i2"), ("own_army", "<i2"), ("zergling", "<i2"), ("p_bunker", "<f4")])
QUESTIONS = (
    ("Q1", "pool_time", False), ("Q2", "gas_time", False), ("Q3", "exp_time", False), ("Q4", "rush_z", True), ("Q5", "army", False),
    ("Q6", "hidden_army", False), ("Q7", "ge1_in60", True), ("Q8", "barracks", False), ("Q9", "time_s", False),
    ("Q10", "dscv_1m", False), ("Q10", "dscv_2m", False), ("Q10", "dscv_3m", False), ("Q10", "darmy_1m", False), ("Q10", "darmy_2m", False),
    ("Q10", "darmy_3m", False), ("Q11", "dearmy_1m", False), ("Q11", "dearmy_3m", False), ("Q12", "arrive_1m", True), ("Q12", "arrive_3m", True),
    ("Q13", "win", True),
)
CHANGED = {"arrive_1m": "옛 정의 '반경 안에 있음'(상태) → 도착 사건", "arrive_3m": "옛 정의 '반경 안에 있음'(상태) → 도착 사건"}
PERSIST = {"dscv_1m", "dscv_2m", "dscv_3m", "darmy_1m", "darmy_2m", "darmy_3m", "dearmy_1m", "dearmy_3m"}


def is_army(ty: int) -> bool:
    u = ut.units()[ty]
    f = set(u["flags"])
    if NOT_ARMY & f or u["supply_required"] <= 0:
        return False
    return u["ground_weapon"] >= 0 or u["air_weapon"] >= 0 or bool(COMBAT_FLAGS & f)


@functools.cache
def army_types() -> list[int]:
    return [t for t in ut.observed() if is_army(t)]


@functools.cache
def columns() -> dict:
    obs = ut.observed()
    ids = [ut.unit_id(n) for n in TOWN]
    army = army_types()
    own_army = [t for t in ut.terran() if is_army(t)]

    def both(ts):
        return np.array([ut.priv_col(t, b) for t in ts for b in (False, True)], np.int64)

    return {"pool": both([ut.unit_id("Zerg_Spawning_Pool")]), "gas": both([ut.unit_id(n) for n in GAS]), "town": both(ids),
            "army": np.array([ut.priv_col(t) for t in army], np.int64), "seen": np.array([ut.sc_seen_col(t) for t in army], np.int64),
            "scv": ut.sc_own_cols(ut.unit_id("Terran_SCV"))[0], "rax": ut.sc_own_cols(ut.unit_id("Terran_Barracks"))[0],
            "own_army": np.array([ut.sc_own_cols(t)[0] for t in own_army], np.int64), "zergling": obs.index(ut.unit_id("Zerg_Zergling"))}


def check_dims(dims: dict) -> None:
    if dims["self_visible"] != len(ut.observed()):
        raise RuntimeError(f"self_visible has {dims['self_visible']} values, observed unit list has {len(ut.observed())}")
    if ut.sc_enemy_cols().stop != dims["self_scalar"]:
        raise RuntimeError("self-state layout differs from the unit tables")


def timeline_values(priv: np.ndarray, self_scalar: np.ndarray, self_visible: np.ndarray) -> dict:
    c = columns()
    p = priv.astype(np.int64)
    s = self_scalar.astype(np.int64)
    return {"pool": p[:, c["pool"]].sum(1), "gas": p[:, c["gas"]].sum(1), "town": p[:, c["town"]].sum(1), "army": p[:, c["army"]].sum(1),
            "seen": s[:, c["seen"]].sum(1), "scv": s[:, c["scv"]], "rax": s[:, c["rax"]], "own_army": s[:, c["own_army"]].sum(1),
            "zergling": self_visible[:, c["zergling"]].astype(np.int64)}


def probe_steps(key: tuple, first: int, n_steps: int, step_frames: int, rows: int = PROBE_ROWS, seed: int = PROBE_SEED,
                max_frame: int = PROBE_MAX_FRAME) -> np.ndarray:
    last = n_steps
    if max_frame:
        last = min(last, (max_frame - 1 + step_frames - 1) // step_frames)
    cand = np.arange(first, max(first, last), dtype=np.int64)
    if len(cand) <= rows:
        return cand
    d = hashlib.sha256(f"{seed}:{key[0]}:{key[1]}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(d[:8], "little"))
    return np.sort(rng.choice(cand, rows, replace=False))


def is_zerg(race) -> bool:
    return str(race or "").strip().lower() in ("z", "zerg")


def _frame(step, step_frames: int):
    return 1 + step_frames * np.asarray(step, np.int64)


class Game:
    def __init__(self, tl: np.ndarray, step_frames: int):
        o = np.argsort(tl["step"], kind="stable")
        self.tl = tl[o]
        self.steps = self.tl["step"].astype(np.int64)
        self.frames = _frame(self.steps, step_frames)
        self.sf = step_frames
        known = self.tl["arrive"] != UNKNOWN
        self.known_until = int(self.frames[known][-1]) + step_frames if known.any() else -1
        hit = known & (self.tl["arrive"] == 1)
        self.arrivals = self.frames[hit] + step_frames
        self.first_arrival = int(self.arrivals[0]) if len(self.arrivals) else None

    def first_frame(self, field: str, at_least: int = 1):
        hit = self.tl[field].astype(np.int64) >= at_least
        return int(self.frames[np.argmax(hit)]) if hit.any() else None

    def at(self, frames: np.ndarray):
        idx = np.searchsorted(self.frames, frames, side="left")
        ok = idx < len(self.frames)
        idx = np.minimum(idx, len(self.frames) - 1)
        ok &= self.frames[idx] - frames <= FUTURE_TOL
        return idx, ok

    def arrive_within(self, f: np.ndarray, span: int):
        if len(self.arrivals):
            nxt = np.searchsorted(self.arrivals, f, side="right")
            when = self.arrivals[np.minimum(nxt, len(self.arrivals) - 1)]
            y = (nxt < len(self.arrivals)) & (when <= f + span)
        else:
            y = np.zeros(len(f), bool)
        ok = y | (self.known_until >= f + span)
        return y.astype(np.float64), ok


def labels(game: Game, steps: np.ndarray, unit: dict) -> dict:
    f = _frame(steps, game.sf)
    idx, here = game.at(f)
    tl = game.tl
    out = {}
    for name, field, need in (("pool_time", "pool", 1), ("gas_time", "gas", 1), ("exp_time", "town", 2)):
        ff = game.first_frame(field, need)
        out[name] = (np.full(len(f), np.nan if ff is None else ff / FPS), (ff is not None) & (f >= (ff or 0)) & here)
    if is_zerg(unit.get("enemy_race")):
        pf = game.first_frame("pool", 1)
        out["rush_z"] = (np.full(len(f), float(pf is not None and pf <= RUSH_FRAME)), here.copy())
    else:
        out["rush_z"] = (np.zeros(len(f)), np.zeros(len(f), bool))
    army = tl["army"][idx].astype(np.float64)
    out["army"] = (army, here.copy())
    out["hidden_army"] = (army - tl["seen"][idx], here.copy())
    fa = game.first_arrival
    if fa is None:
        y = np.zeros(len(f))
        ok = here & (game.known_until >= f + IN60)
    else:
        y = (fa - f <= IN60).astype(np.float64)
        ok = here & (f < fa) & ((fa - f <= IN60) | (game.known_until >= f + IN60))
    out["ge1_in60"] = (y, ok)
    out["barracks"] = (tl["rax"][idx].astype(np.float64), here.copy())
    out["time_s"] = (f / FPS, here.copy())
    for m in (1, 2, 3):
        j, ok = game.at(f + m * MINUTE)
        ok &= here
        out[f"dscv_{m}m"] = (tl["scv"][j].astype(np.float64) - tl["scv"][idx], ok)
        out[f"darmy_{m}m"] = (tl["own_army"][j].astype(np.float64) - tl["own_army"][idx], ok)
        if m in (1, 3):
            out[f"dearmy_{m}m"] = (tl["army"][j].astype(np.float64) - tl["army"][idx], ok.copy())
            y, ok2 = game.arrive_within(f, m * MINUTE)
            out[f"arrive_{m}m"] = (y, ok2 & here)
    res = unit.get("result")
    win = res in (wmlabel.RESULT_WIN, wmlabel.RESULT_LOSS)
    out["win"] = (np.full(len(f), float(res == wmlabel.RESULT_WIN)), here & win)
    return out


def _by_unit(arr: np.ndarray) -> dict:
    if arr is None or not len(arr["unit"]):
        return {}
    o = np.argsort(arr["unit"], kind="stable")
    u = arr["unit"][o]
    cut = np.flatnonzero(np.diff(u)) + 1
    return {int(u[s[0]]): o[s] for s in np.split(np.arange(len(u)), cut)}


def timeline_games(run, step_frames: int) -> dict:
    tl = run.part("timeline")
    if not tl:
        return {}
    arr = np.zeros(len(tl["unit"]), TIMELINE)
    for k in TIMELINE.names:
        arr[k] = tl[k]
    return {u: Game(arr[ix], step_frames) for u, ix in _by_unit(arr).items()}


def _apply_keep(units: list, keep) -> np.ndarray:
    return np.array([keep is None or bool(keep(u)) for u in units])


def probe_table(run, keep=None) -> dict:
    sf = int(run.meta.get("step_frames") or 0)
    pr = run.part("probe")
    if not pr or not len(pr["unit"]):
        raise RuntimeError(f"{run.out}: no probe rows (run with --probe)")
    games = timeline_games(run, sf)
    ok_u = _apply_keep(run.units, keep)
    xs, units, steps, lab = [], [], [], {}
    for u, ix in _by_unit(pr).items():
        if not ok_u[u] or u not in games:
            continue
        st = pr["step"][ix].astype(np.int64)
        for k, (y, ok) in labels(games[u], st, run.units[u]).items():
            lab.setdefault(k, ([], []))
            lab[k][0].append(y)
            lab[k][1].append(ok)
        xs.append(pr["x"][ix])
        units.append(np.full(len(ix), u, np.int64))
        steps.append(st)
    if not xs:
        raise RuntimeError("no probe rows left after the unit filter")
    return {"x": np.concatenate(xs).astype(np.float32), "unit": np.concatenate(units), "time_s": _frame(np.concatenate(steps), sf) / FPS,
            "labels": {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in lab.items()}}


def _groups_of(run, unit_of: np.ndarray) -> np.ndarray:
    reps = {}
    return np.array([reps.setdefault(run.units[int(u)]["rep"], len(reps)) for u in unit_of], np.int64)


def _metric(cls: bool):
    from uranium.diag import probe as pb

    return pb.auc if cls else pb.r2


def understanding(run, keep=None, n_boot: int = gs.BOOT, seed: int = gs.BOOT_SEED) -> dict:
    from uranium.diag import probe as pb

    t = probe_table(run, keep)
    x, unit_of = t["x"], t["unit"]
    groups = _groups_of(run, unit_of)
    plan, out = {}, {}
    for q, name, cls in QUESTIONS:
        y, ok = t["labels"][name]
        ok = ok & np.isfinite(y)
        rec = {"question": q, "metric": "auc" if cls else "r2", "rows": int(ok.sum()), "games": int(len(np.unique(unit_of[ok])))}
        if name in CHANGED:
            rec["changed"] = CHANGED[name]
        out[name] = rec
        if rec["games"] < MIN_GAMES:
            rec["skipped"] = f"games < {MIN_GAMES}"
            continue
        yy = y[ok]
        if cls:
            rate = float(yy.mean())
            rec["base_rate"] = rate
            if not BASE_LO <= rate <= BASE_HI:
                rec["skipped"] = "base rate outside 0.02-0.98"
                continue
        elif float(yy.var()) == 0.0:
            rec["skipped"] = "label variance 0"
            continue
        plan.setdefault(ok.tobytes(), (ok, []))[1].append((name, cls, yy))
    rng = np.random.default_rng(seed)
    for ok, items in plan.values():
        g = groups[ok]
        fold = pb.folds_of(g)
        Y = np.stack([it[2] for it in items], 1)
        pred = pb.ridge_cv_multi(x[ok], Y, g, fold)
        for i, (name, cls, yy) in enumerate(items):
            preds = {"x": pred[:, i]}
            if name in PERSIST:
                preds["persist"] = np.zeros(len(yy))
            res = pb.boot(_metric(cls), yy, preds, g, n_boot, rng)
            out[name]["x"] = _value(res["x"])
            if "persist" in res:
                out[name]["persist"] = _value(res["persist"])
            if name == "win":
                out[name]["by_time"] = _win_by_time(yy, pred[:, i], t["time_s"][ok], g, n_boot, rng)
    return out


def _win_by_time(y, p, time_s, groups, n_boot: int, rng) -> dict:
    from uranium.diag import probe as pb

    out = {}
    for lo, hi in WIN_BINS:
        sel = (time_s >= lo * 60) & ((time_s < hi * 60) if hi is not None else True)
        key = f"{lo}-{hi}m" if hi is not None else f"{lo}m+"
        n_g = len(np.unique(groups[sel]))
        if n_g < MIN_GAMES:
            out[key] = {"games": int(n_g), "skipped": f"games < {MIN_GAMES}"}
            continue
        rate = float(y[sel].mean())
        if not BASE_LO <= rate <= BASE_HI:
            out[key] = {"games": int(n_g), "base_rate": rate, "skipped": "base rate outside 0.02-0.98"}
            continue
        out[key] = {"games": int(n_g), "base_rate": rate, **_value(pb.boot(pb.auc, y[sel], {"x": p[sel]}, groups[sel], n_boot, rng)["x"])}
    return out


def _value(r: dict) -> dict:
    return {"value": r["pt"], "lo": r["lo"], "hi": r["hi"]}


def _median_boot(vals: np.ndarray, n_boot: int, rng) -> dict:
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return {"n": 0}
    reps = [float(np.median(vals[rng.integers(0, len(vals), len(vals))])) for _ in range(n_boot)]
    return {**gs.summarize(np.median(vals), reps), "n": int(len(vals))}


def bunker_values(game: Game) -> dict:
    tl = game.tl
    p = tl["p_bunker"].astype(np.float64)
    have = np.isfinite(p)
    out = {k: np.nan for k in ("seen_p_max", "seen_p_mean", "seen_open", "seen_n", "pre_p_max", "pre_open", "pre_n")}
    zf = game.first_frame("zergling", 1)
    if zf is not None:
        sel = have & (game.frames >= zf) & (game.frames < zf + IN60)
        if sel.any():
            out.update(seen_p_max=float(p[sel].max()), seen_p_mean=float(p[sel].mean()), seen_open=float(tl["open"][sel].mean()), seen_n=float(sel.sum()))
    pre = have & ((game.frames < game.first_arrival) if game.first_arrival is not None else True)
    if pre.any():
        out.update(pre_p_max=float(p[pre].max()), pre_open=float(tl["open"][pre].mean()), pre_n=float(pre.sum()))
    return out


def bunker_prior(run, keep=None, n_boot: int = gs.BOOT, seed: int = gs.BOOT_SEED) -> dict:
    sf = int(run.meta.get("step_frames") or 0)
    games = timeline_games(run, sf)
    ok_u = _apply_keep(run.units, keep)
    per = []
    for u, g in sorted(games.items()):
        if not ok_u[u] or not is_zerg(run.units[u].get("enemy_race")) or not np.isfinite(g.tl["p_bunker"]).any():
            continue
        per.append(bunker_values(g))
    rng = np.random.default_rng(seed)
    out = {"games": len(per)}
    for k in ("seen_p_max", "seen_p_mean", "seen_open", "seen_n", "pre_p_max", "pre_open", "pre_n"):
        out[k] = _median_boot(np.array([d[k] for d in per], np.float64), n_boot, rng)
    return out
