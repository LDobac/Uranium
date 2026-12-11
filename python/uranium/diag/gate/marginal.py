from pathlib import Path

import numpy as np

from uranium.diag.gate import measure as gm
from uranium.diag.gate import trainstats as ts

FPS = 24


def baseline(target, pool_dir: Path, window_s: float, samples: int = gm.SAMPLES, seed: int = 0) -> np.ndarray:
    frames, ys = ts.read_pool(pool_dir)
    st = target.part("starts")
    half = int(round(window_s * FPS))
    out = np.zeros((len(st["frame"]), samples, ys.shape[1]), np.uint16)
    cols = np.arange(ys.shape[1])[None]
    for i, f in enumerate(st["frame"].astype(np.int64)):
        lo, hi = np.searchsorted(frames, f - half, "left"), np.searchsorted(frames, f + half, "right")
        if hi <= lo:
            raise ValueError(f"start {i} frame {f}: no pooled point within ±{window_s}s")
        u = target.units[int(st["unit"][i])]
        rng = np.random.default_rng(gm.start_seed(seed, (u["rep"], int(u["persp"])), int(st["step"][i])))
        out[i] = ys[rng.integers(lo, hi, (samples, ys.shape[1])), cols]
    return out
