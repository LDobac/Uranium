import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from uranium.diag.gate import stats as gs

NONE = "none"
EVENT_SIGN = -1.0
PAIRS = (("value", "held_8m"), ("event", "held_s"))


@dataclass(frozen=True)
class Game:
    point: str
    trunk: str
    alt: str
    repeat: int
    rel: str
    held_s: float
    held_8m: float


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def read_job(job_dir: Path) -> list[Game]:
    job_dir = Path(job_dir)
    trunks = {p["point"]: p["trunk"]["replay"] for p in _jsonl(job_dir / "points.jsonl")}
    out = []
    for b in _jsonl(job_dir / "branches.jsonl"):
        if b.get("valid") is not True:
            continue
        m = b.get("metrics") or {}
        if m.get("held_s") is None or m.get("held_8m") is None:
            raise ValueError(f"{job_dir}: branch {b.get('point')}/{b.get('alt')}/{b.get('repeat')} valid without held_s/held_8m")
        out.append(Game(str(b["point"]), trunks[b["point"]], str(b["alt"]), int(b["repeat"]), b["game"]["replay"],
                        float(m["held_s"]), float(m["held_8m"])))
    return out


def read_manifest(path: Path) -> dict[str, tuple[str, int]]:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        f = line.split("\t")
        out[f[1]] = (f[2], int(f[3]))
    return out


def predictions(run, rel_of: dict[str, tuple[str, int]], games: list[Game], k: int) -> tuple[dict, list[str]]:
    dist = list(run.meta["distances"])
    di = dist.index(k)
    br = run.part("branch")
    unit_of = {(u["rep"], u.get("player_id")): i for i, u in enumerate(run.units)}
    row_of = {}
    for i, u in enumerate(np.asarray(br.get("unit", []), np.int64)):
        if int(u) in row_of:
            raise ValueError(f"unit {u}: two branch rows")
        row_of[int(u)] = i
    out, missing = {}, []
    for g in games:
        sp = rel_of.get(g.rel)
        u = unit_of.get(sp) if sp is not None else None
        r = row_of.get(u) if u is not None else None
        if r is None:
            missing.append(g.rel)
            continue
        out[g] = {"value": float(br["value"][r, di]), "event": float(br["event"][r, di])}
    return out, missing


def _cells(games: list[Game], pred: dict, pred_key: str, meas_key: str, event_sign: float, halves: bool):
    by = {}
    for g in games:
        if g not in pred:
            continue
        by.setdefault((g.point, g.alt), []).append(g)
    points = sorted({p for p, _ in by})
    alts = sorted({a for _, a in by if a != NONE})
    sign = event_sign if pred_key == "event" else 1.0
    rows = []
    for p in points:
        base = by.get((p, NONE))
        if not base:
            continue
        trunk = base[0].trunk
        pb = np.mean([pred[g][pred_key] for g in base])
        mb = np.mean([getattr(g, meas_key) for g in base])
        for a in alts:
            gs_ = by.get((p, a))
            if not gs_:
                continue
            row = {"point": p, "trunk": trunk, "alt": a, "pred": sign * (np.mean([pred[g][pred_key] for g in gs_]) - pb),
                   "meas": np.mean([getattr(g, meas_key) for g in gs_]) - mb}
            if halves:
                row["half"] = [_half(gs_, base, meas_key, h) for h in (0, 1)]
            rows.append(row)
    return rows, alts


def _half(alt_games, base, meas_key, h):
    def pick(gl):
        rs = sorted({g.repeat for g in gl})
        keep = set(rs[: len(rs) // 2]) if h == 0 else set(rs[len(rs) // 2:])
        v = [getattr(g, meas_key) for g in gl if g.repeat in keep]
        return np.mean(v) if v else np.nan

    return pick(alt_games) - pick(base)


def _wsign(pred, meas, w):
    keep = (meas != 0) & (w > 0)
    if not keep.any():
        return np.nan
    return float((w[keep] * (np.sign(pred[keep]) == np.sign(meas[keep]))).sum() / w[keep].sum())


def _wmean(x, w):
    return float((x * w).sum() / w.sum()) if w.sum() > 0 else np.nan


def _wspear(a, b, w):
    n = w.astype(np.int64)
    return gs.spearman(np.repeat(a, n), np.repeat(b, n))


def effect(games: list[Game], pred: dict, pred_key: str, meas_key: str, n_boot: int = gs.BOOT, seed: int = gs.BOOT_SEED,
           event_sign: float = EVENT_SIGN) -> dict:
    rows, alts = _cells(games, pred, pred_key, meas_key, event_sign, True)
    if not rows:
        return {"pairs": 0}
    trunks = sorted({r["trunk"] for r in rows})
    ti = np.array([trunks.index(r["trunk"]) for r in rows])
    P = np.array([r["pred"] for r in rows])
    M = np.array([r["meas"] for r in rows])
    H = np.array([r["half"] for r in rows])
    A = np.array([alts.index(r["alt"]) for r in rows])
    W = gs.boot_weights(len(trunks), n_boot, seed)[:, ti]
    one = np.ones(len(rows))

    def stat(w):
        d = {"sign_point": _wsign(P, M, w), "spearman": _wspear(P, M, w)}
        for ai, a in enumerate(alts):
            m = A == ai
            d[f"pred.{a}"] = _wmean(P[m], w[m])
            d[f"meas.{a}"] = _wmean(M[m], w[m])
        return d

    point = stat(one)
    reps = [stat(w) for w in W]
    out = {"pairs": len(rows), "trunks": len(trunks), "pred": pred_key, "meas": meas_key}
    for k in ("sign_point", "spearman"):
        out[k] = gs.summarize(point[k], [r[k] for r in reps])
    alt_sign = {}
    for a in alts:
        mp, mm = point[f"pred.{a}"], point[f"meas.{a}"]
        ilo, ihi = gs.interval([r[f"meas.{a}"] for r in reps])
        nonzero = bool(np.isfinite(ilo) and (ilo > 0 or ihi < 0))
        alt_sign[a] = {"pred": mp, "meas": gs.summarize(mm, [r[f"meas.{a}"] for r in reps]), "measured_nonzero": nonzero,
                       "agree": bool(np.sign(mp) == np.sign(mm)) if nonzero else None}
    out["sign_alt"] = alt_sign
    agreed = [v["agree"] for v in alt_sign.values() if v["agree"] is not None]
    out["sign_alt_rate"] = float(np.mean(agreed)) if agreed else float("nan")
    ok = np.isfinite(H).all(1)
    ceil = gs.split_half_ceiling(H[ok, 0], H[ok, 1])
    out["ceiling"] = ceil
    c = ceil["ceiling"]
    out["spearman_over_ceiling"] = float(point["spearman"] / c) if np.isfinite(c) and c > 0 else None
    return out


def branch_report(run, job_dir: Path, manifest: Path, n_boot: int = gs.BOOT, seed: int = gs.BOOT_SEED, heads=(8, 32),
                  event_sign: float = EVENT_SIGN) -> dict:
    games = read_job(job_dir)
    rel_of = read_manifest(manifest)
    out = {"games": len(games), "event_sign": event_sign}
    for k in heads:
        pred, missing = predictions(run, rel_of, games, k)
        out[f"k{k}"] = {"missing": len(missing), "missing_first": missing[:5],
                        **{f"{pk}~{mk}": effect(games, pred, pk, mk, n_boot, seed, event_sign) for pk, mk in PAIRS}}
    return out
