import numpy as np

from uranium.measure.eval_common import fisher_p, wilson

BOOT = 500
BOOT_SEED = 0
LO, HI = 2.5, 97.5

__all__ = ["BOOT", "BOOT_SEED", "boot_weights", "row_weights", "interval", "summarize", "paired", "average_precision", "recall_at", "auc",
           "spearman", "spearman_brown", "split_half_ceiling", "range_cover", "crps_bins", "brier", "wilson", "fisher_p", "sign_agreement"]


def boot_weights(units: int, n: int = BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = np.zeros((n, units), np.float64)
    if units == 0:
        return w
    for i in range(n):
        w[i] = np.bincount(rng.integers(0, units, units), minlength=units)
    return w


def row_weights(w: np.ndarray, unit_of_row: np.ndarray) -> np.ndarray:
    return w[:, unit_of_row]


def interval(reps) -> tuple[float, float]:
    v = np.asarray(reps, np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan"), float("nan")
    return float(np.percentile(v, LO)), float(np.percentile(v, HI))


def summarize(point, reps) -> dict:
    lo, hi = interval(reps)
    return {"value": float(point), "lo": lo, "hi": hi}


def paired(point_a, reps_a, point_b, reps_b) -> dict:
    d = np.asarray(reps_a, np.float64) - np.asarray(reps_b, np.float64)
    lo, hi = interval(d)
    return {"diff": float(point_a) - float(point_b), "lo": lo, "hi": hi, "within_noise": bool(lo <= 0.0 <= hi) if np.isfinite(lo) else None}


def _groups(score: np.ndarray, presorted: bool):
    order = np.arange(len(score)) if presorted else np.argsort(-score, kind="stable")
    s = score[order]
    ends = np.nonzero(np.r_[s[1:] != s[:-1], True])[0]
    return order, ends


def average_precision(y, score, w=None, presorted: bool = False) -> np.ndarray:
    y = np.asarray(y, bool)
    score = np.asarray(score, np.float64)
    w = np.ones((1, len(y))) if w is None else np.atleast_2d(np.asarray(w, np.float64))
    if not len(y):
        return np.full(w.shape[0], np.nan)
    order, ends = _groups(score, presorted)
    yo = y if presorted else y[order]
    wo = w if presorted else w[:, order]
    tp = np.cumsum(wo * yo, 1)[:, ends]
    fp = np.cumsum(wo * ~yo, 1)[:, ends]
    pos = tp[:, -1:] if len(ends) else np.zeros((w.shape[0], 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = tp / (tp + fp)
        rec = tp / pos
    drec = np.diff(np.concatenate([np.zeros((w.shape[0], 1)), rec], 1), axis=1)
    out = np.nansum(drec * prec, 1)
    out[pos[:, 0] <= 0] = np.nan
    return out


def recall_at(y, score, thr: float = 0.5, w=None) -> np.ndarray:
    y = np.asarray(y, bool)
    hit = y & (np.asarray(score, np.float64) >= thr)
    w = np.ones((1, len(y))) if w is None else np.atleast_2d(np.asarray(w, np.float64))
    pos = (w * y).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(pos > 0, (w * hit).sum(1) / pos, np.nan)


def auc(y, score, w=None, presorted: bool = False) -> np.ndarray:
    y = np.asarray(y, bool)
    score = np.asarray(score, np.float64)
    w = np.ones((1, len(y))) if w is None else np.atleast_2d(np.asarray(w, np.float64))
    if not len(y):
        return np.full(w.shape[0], np.nan)
    order = np.arange(len(score)) if presorted else np.argsort(score, kind="stable")
    s = score[order]
    yo = y if presorted else y[order]
    wo = w if presorted else w[:, order]
    starts = np.r_[True, s[1:] != s[:-1]]
    gid = np.cumsum(starts) - 1
    ng = int(gid[-1]) + 1 if len(gid) else 0
    out = np.full(w.shape[0], np.nan)
    if ng == 0:
        return out
    for i in range(w.shape[0]):
        neg_g = np.bincount(gid, weights=wo[i] * ~yo, minlength=ng)
        pos_g = np.bincount(gid, weights=wo[i] * yo, minlength=ng)
        below = np.cumsum(neg_g) - neg_g
        tot_p, tot_n = pos_g.sum(), neg_g.sum()
        if tot_p > 0 and tot_n > 0:
            out[i] = float((pos_g * (below + 0.5 * neg_g)).sum() / (tot_p * tot_n))
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    order = np.argsort(x, kind="stable")
    s = x[order]
    starts = np.r_[True, s[1:] != s[:-1]]
    gid = np.cumsum(starts) - 1
    first = np.nonzero(starts)[0]
    cnt = np.diff(np.r_[first, len(x)])
    avg = first + (cnt - 1) / 2.0
    r = np.empty(len(x))
    r[order] = avg[gid]
    return r


def spearman(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 2:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return float("nan")
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb))


def spearman_brown(r: float) -> float:
    return 2.0 * r / (1.0 + r) if np.isfinite(r) and r != -1.0 else float("nan")


def split_half_ceiling(half_a, half_b) -> dict:
    r = spearman(half_a, half_b)
    return {"split_half": r, "ceiling": spearman_brown(r)}


def sign_agreement(pred, meas) -> float:
    pred, meas = np.asarray(pred, np.float64), np.asarray(meas, np.float64)
    keep = meas != 0
    if not keep.any():
        return float("nan")
    return float((np.sign(pred[keep]) == np.sign(meas[keep])).mean())


def range_cover(z: np.ndarray, y: np.ndarray, extra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = z.min(-2), z.max(-2)
    return (lo <= y) & (y <= hi), (lo <= extra) & (extra <= hi)


def crps_bins(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64)
    m = z.shape[-2]
    first = np.abs(z - y[..., None, :]).mean(-2)
    s = np.sort(z, -2)
    k = np.arange(m, dtype=np.float64).reshape((m, 1))
    pair = (s * (2.0 * k - m + 1.0)).sum(-2) * 2.0
    return first - pair / (2.0 * m * m)


def brier(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.asarray(z, np.float64).mean(-2) - np.asarray(y, np.float64)) ** 2
