import numpy as np

from uranium import tables as ut
from uranium import wmlabel


def seen_pairs(bins, self_scalar: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs = ut.observed()
    if ut.sc_enemy_cols().stop != self_scalar:
        raise RuntimeError(f"self-state layout: enemy seen columns end at {ut.sc_enemy_cols().stop}, self scalar has {self_scalar} values")
    pc = np.array([ut.priv_col(t) for t in obs], np.int64)
    sc = np.array([ut.sc_seen_col(t) for t in obs], np.int64)
    if pc.max() >= len(bins.priv_mode) or sc.max() >= len(bins.self_mode):
        raise RuntimeError("bin table smaller than the privileged / self-state layout")
    pm, sm = np.asarray(bins.priv_mode)[pc], np.asarray(bins.self_mode)[sc]
    keep = (pm == wmlabel.BIN_INT) & (sm == wmlabel.BIN_INT)
    cap = np.minimum(np.asarray(bins.priv_n, np.int64)[pc], np.asarray(bins.self_n, np.int64)[sc]) - 1
    return pc[keep], sc[keep], cap[keep]


def hidden_mask(y_idx: np.ndarray, self_idx: np.ndarray, pairs, n_values: int) -> np.ndarray:
    pc, sc, cap = pairs
    h = np.ones((len(y_idx), n_values), bool)
    pi = y_idx[:, pc].astype(np.int64)
    si = self_idx[:, sc].astype(np.int64)
    h[:, pc] = ~((pi == si) & (pi < cap))
    return h
