import numpy as np

from uranium.diag.gate import measure as gm

FPS = 24


def pool(run) -> tuple[np.ndarray, np.ndarray]:
    st = run.part("starts")
    if not st:
        raise ValueError(f"{run.out}: no start points to pool")
    order = np.argsort(st["frame"], kind="stable")
    return st["frame"][order].astype(np.int64), st["y_idx"][order].astype(np.uint16)


def baseline(target, pool_run, window_s: float, samples: int = gm.SAMPLES, seed: int = 0) -> np.ndarray:
    frames, ys = pool(pool_run)
    st = target.part("starts")
    half = int(round(window_s * FPS))
    rng = np.random.default_rng(seed)
    out = np.zeros((len(st["frame"]), samples, ys.shape[1]), np.uint16)
    for i, f in enumerate(st["frame"].astype(np.int64)):
        lo, hi = np.searchsorted(frames, f - half, "left"), np.searchsorted(frames, f + half, "right")
        if hi <= lo:
            raise ValueError(f"start {i} frame {f}: no pooled point within ±{window_s}s")
        pick = rng.integers(lo, hi, (samples, ys.shape[1]))
        out[i] = ys[pick, np.arange(ys.shape[1])[None]]
    return out
