import hashlib
import json
import time
from pathlib import Path

import numpy as np

from uranium import wmlabel
from uranium.wmlabel import EVENTS
from uranium.diag.gate import measure as gm
from uranium.shard import wmtargets as wt
from uranium.step import STEP_FRAMES, frame_of

VERSION = 1
STATE = "trainstats.json"
STATS = "ridge_stats"
POOL = "pool"
RIDGE = "ridge.npz"
FOLDS = 5
J_STEPS = gm.S1_STEPS
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
TRAIN, VAL = 0, 1
WANT = ("priv_bin", "priv_w", "self_bin", "self_w", "opp_event")


def game_rank(seed: int, rep: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{rep}".encode()).digest()[:8], "little")


def pick_games(items: list, games: int, seed: int) -> list:
    reps = sorted({it.key[0] for it in items}, key=lambda r: game_rank(seed, r))[:games]
    keep = set(reps)
    return sorted((it for it in items if it.key[0] in keep), key=lambda it: it.key)


def fold_of(seed: int, key: tuple) -> int:
    h = int.from_bytes(hashlib.sha256(f"fold:{seed}:{key[0]}".encode()).digest()[:8], "little")
    return VAL if h % FOLDS == 0 else TRAIN


def _atomic_json(path: Path, d: dict) -> None:
    gm._atomic(path, lambda p: p.write_text(json.dumps(d), encoding="utf-8"))


class Collect:
    def __init__(self, items: list, bins: wt.Bins, out: Path, *, every: int, seed: int, pre_of=None, step_frames: int = STEP_FRAMES,
                 save_every: int = 500, workers: int = 4, threads: int = 4, ridge: bool = True):
        self.items = sorted(items, key=lambda it: it.key)
        self.bins = bins
        self.out = Path(out)
        self.every, self.seed, self.step_frames = int(every), int(seed), int(step_frames)
        self.save_every, self.threads, self.ridge = int(save_every), int(threads), bool(ridge)
        self.ctx = wt.context()
        self.cache = wt.GameCache(self.ctx, pre_of, step_frames=self.step_frames, workers=workers)
        self.n_priv = len(bins.priv_mode)
        self.n_self = len(bins.self_mode)
        self.D = self.n_priv + self.n_self + 1
        self.P = self.n_self + self.n_priv
        self.done = 0
        self.parts = 0
        self.stats = self._zero() if self.ridge else None
        self.pool: list[dict] = []

    def _zero(self) -> dict:
        D, P, J = self.D, self.P, len(J_STEPS)
        return {"xtx": np.zeros((2, D, D)), "xty": np.zeros((2, J, D, P)), "yty": np.zeros((2, J, P)), "n": np.zeros(2)}

    def _meta(self) -> dict:
        return {"version": VERSION, "items": gm.items_fingerprint(self.items), "n_items": len(self.items), "done": self.done, "parts": self.parts,
                "every": self.every, "seed": self.seed, "ridge": self.ridge, "bins": self.bins.source, "j": list(J_STEPS)}

    def resume(self) -> bool:
        p = self.out / STATE
        if not p.is_file():
            return False
        m = json.loads(p.read_text(encoding="utf-8"))
        want = self._meta()
        for k in ("version", "items", "every", "seed", "ridge", "bins"):
            if m[k] != want[k]:
                raise RuntimeError(f"{self.out}: saved {k} {m[k]!r} differs from this run {want[k]!r}")
        self.done, self.parts = int(m["done"]), int(m["parts"])
        for f in sorted((self.out / POOL).glob(f"{POOL}_*.npz")):
            if int(f.stem.split("_")[1]) >= self.parts:
                f.unlink()
        if self.ridge:
            with np.load(self.out / _stats_name(self.parts)) as z:
                self.stats = {k: z[k] for k in z.files}
        self._drop_old_stats()
        return True

    def _drop_old_stats(self) -> None:
        for f in self.out.glob(f"{STATS}_*.npz"):
            if f.name != _stats_name(self.parts):
                f.unlink()

    def save(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / POOL).mkdir(exist_ok=True)
        if self.pool:
            d = {k: np.concatenate([x[k] for x in self.pool]) for k in self.pool[0]}
        else:
            d = {"unit": np.zeros(0, np.int32), "frame": np.zeros(0, np.uint32), "y_idx": np.zeros((0, self.n_priv + len(EVENTS)), np.uint16)}
        gm._save_npz(self.out / POOL / f"{POOL}_{self.parts:05d}.npz", d)
        self.parts += 1
        self.pool = []
        if self.ridge:
            gm._save_npz(self.out / _stats_name(self.parts), self.stats)
        _atomic_json(self.out / STATE, self._meta())
        self._drop_old_stats()

    def _targets(self, g, steps: np.ndarray) -> dict:
        return wmlabel.targets(self.ctx, [g], np.zeros(len(steps), np.uint32), steps.astype(np.uint32), want=WANT, priv_bins=self.bins.priv,
                               self_bins=self.bins.self_, threads=self.threads)

    def _game(self, u: int, it) -> None:
        g = self.cache.get(it)
        n = int(it.steps(self.step_frames))
        ts = np.arange(0, n, self.every, dtype=np.int64)
        if not len(ts):
            return
        t0 = self._targets(g, ts)
        self.pool.append({"unit": np.full(len(ts), u, np.int32), "frame": np.array([frame_of(int(t), self.step_frames) for t in ts], np.uint32),
                          "y_idx": np.concatenate([t0["priv_bin"], t0["opp_event"].astype(np.uint16)], 1).astype(np.uint16)})
        if not self.ridge:
            return
        keep = ts + max(J_STEPS) < n
        if not keep.any():
            return
        x = self._features(t0, keep)
        f = fold_of(self.seed, it.key)
        s = self.stats
        s["xtx"][f] += x.T @ x
        s["n"][f] += len(x)
        tr = ts[keep]
        for ji, j in enumerate(J_STEPS):
            tj = self._targets(g, tr + j)
            y = np.concatenate([tj["self_bin"] + tj["self_w"], tj["priv_bin"] + tj["priv_w"]], 1).astype(np.float64)
            s["xty"][f, ji] += x.T @ y
            s["yty"][f, ji] += (y * y).sum(0)

    def _features(self, t: dict, keep: np.ndarray) -> np.ndarray:
        priv = (t["priv_bin"][keep] + t["priv_w"][keep]).astype(np.float64)
        sel = (t["self_bin"][keep] + t["self_w"][keep]).astype(np.float64)
        return np.concatenate([priv, sel, np.ones((len(priv), 1))], 1)

    def run(self, max_games: int | None = None, stop=None) -> bool:
        started = self.done
        while self.done < len(self.items):
            if (max_games is not None and self.done - started >= max_games) or (stop is not None and stop()):
                self.save()
                return False
            ahead = self.items[self.done:self.done + 4]
            self.cache.want(ahead)
            self._game(self.done, self.items[self.done])
            self.cache.keep({it.key for it in ahead[1:]})
            self.done += 1
            if self.done % self.save_every == 0:
                self.save()
        self.save()
        return True

    def close(self) -> None:
        self.cache.close()


def _stats_name(parts: int) -> str:
    return f"{STATS}_{parts:05d}.npz"


def read_pool(out: Path) -> tuple[np.ndarray, np.ndarray]:
    m = json.loads((Path(out) / STATE).read_text(encoding="utf-8"))
    if m["done"] != m["n_items"]:
        raise RuntimeError(f"{out}: training-share collection not finished ({m['done']}/{m['n_items']})")
    d = gm.load_parts(Path(out), POOL, int(m["parts"]))
    order = np.argsort(d["frame"], kind="stable")
    return d["frame"][order].astype(np.int64), d["y_idx"][order]


def _affine(xtx: np.ndarray, xty: np.ndarray, alpha: float) -> np.ndarray:
    n = xtx[-1, -1]
    mu = xtx[:-1, -1] / n
    muy = xty[-1] / n
    c = xtx[:-1, :-1] / n - np.outer(mu, mu)
    sd = np.sqrt(np.clip(np.diag(c), 0.0, None))
    sd[sd < 1e-8] = 1.0
    cs = c / np.outer(sd, sd)
    cxy = (xty[:-1] / n - np.outer(mu, muy)) / sd[:, None]
    ws = np.linalg.solve(cs + (alpha / n) * np.eye(len(cs)), cxy)
    w = ws / sd[:, None]
    return np.vstack([w, (muy - mu @ w)[None]])


def _sse(xtx: np.ndarray, xty: np.ndarray, yty: np.ndarray, wa: np.ndarray) -> float:
    return float(yty.sum() - 2.0 * (wa * xty).sum() + (wa * (xtx @ wa)).sum())


def fit(out: Path, alphas=ALPHAS) -> dict:
    out = Path(out)
    m = json.loads((out / STATE).read_text(encoding="utf-8"))
    if m["done"] != m["n_items"] or not m["ridge"]:
        raise RuntimeError(f"{out}: ridge statistics not finished")
    with np.load(out / _stats_name(int(m["parts"]))) as z:
        s = {k: z[k] for k in z.files}
    res, ws = {"alpha": {}, "val_sse": {}, "n": s["n"].tolist()}, {}
    for ji, j in enumerate(J_STEPS):
        sse = {a: _sse(s["xtx"][VAL], s["xty"][VAL, ji], s["yty"][VAL, ji], _affine(s["xtx"][TRAIN], s["xty"][TRAIN, ji], a)) for a in alphas}
        best = min(alphas, key=lambda a: sse[a])
        ws[f"j{j}"] = _affine(s["xtx"].sum(0), s["xty"][:, ji].sum(0), best).astype(np.float32)
        res["alpha"][f"j{j}"], res["val_sse"][f"j{j}"] = best, {str(a): v for a, v in sse.items()}
    gm._save_npz(out / RIDGE, ws)
    _atomic_json(out / "ridge.json", res)
    return res


def read_ridge(out: Path) -> dict:
    with np.load(Path(out) / RIDGE) as z:
        return {int(k[1:]): z[k] for k in z.files}
