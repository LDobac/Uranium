import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from uranium import feat, wmlabel
from uranium.model.bins import BINARY_BINS, EVENTS, KIND_COUNT, KIND_RESOURCE, KIND_SUPPLY, KIND_TECH, KIND_UPGRADE, LOG_BINS, MAP_BINS, UPGRADE_BINS, priv_kinds
from uranium.shard import Reader
from uranium.shard.loader import Item
from uranium.shard.trainfeed import READ_RETRIES, RETRY_MS, ROW_VALID
from uranium.step import STEP_FRAMES

BINS_VERSION = 1
PROVISIONAL = "provisional"
COUNT_LOG = 4.0
PROVISIONAL_COUNT_BINS = 65
PROVISIONAL_RESOURCE_MAX = 100000.0
PROVISIONAL_SUPPLY_MAX = 1000.0
PROVISIONAL_SELF_MAX = 100000.0
WANT = ("valid", "event", "term", "term_mask", "result", "opp_event", "priv_bin", "priv_w", "act_cell", "sum_count", "sum_cell", "self_mask",
        "self_bin", "self_w")
SYM_WANT = ("act_cell", "sum_cell")


def log_reps(n: int, hi: float) -> list[float]:
    top = math.log1p(hi)
    return [math.expm1(top * i / (n - 1)) for i in range(n)]


def _norm_rep(kind: int, rep: float) -> float:
    if kind == KIND_RESOURCE:
        return math.log1p(rep) / 10.0
    if kind == KIND_SUPPLY:
        return rep / 400.0
    if kind == KIND_UPGRADE:
        return rep / 3.0
    if kind == KIND_COUNT:
        return math.log1p(rep) / COUNT_LOG
    return rep


@dataclass
class Bins:
    priv_mode: list
    priv_n: list
    priv_reps: list
    self_mode: list
    self_n: list
    self_reps: list
    source: str

    def __post_init__(self):
        self.priv = wmlabel.BinTable(self.priv_mode, self.priv_n, self.priv_reps)
        self.self_ = wmlabel.BinTable(self.self_mode, self.self_n, self.self_reps)

    def priv_bins(self) -> list[int]:
        return [int(n) for n in self.priv_n]

    def self_bins(self) -> list[int]:
        return [int(n) for n in self.self_n]

    def map_table(self, n_map: int) -> wmlabel.BinTable:
        return wmlabel.BinTable(self.self_mode[-n_map:], self.self_n[-n_map:], self.self_reps[-n_map:])

    def belief_bins(self) -> list[int]:
        return self.priv_bins() + [BINARY_BINS] * EVENTS

    def priv_values(self, v: int) -> list[float]:
        if self.priv_mode[v] == wmlabel.BIN_REPS:
            return [float(x) for x in self.priv_reps[v]]
        return [float(i) for i in range(int(self.priv_n[v]))]

    def belief_nrep(self):
        import torch

        kinds = priv_kinds()
        rows = [[_norm_rep(k, r) for r in self.priv_values(v)] for v, k in enumerate(kinds)] + [[0.0, 1.0]] * EVENTS
        m = max(len(r) for r in rows)
        return torch.tensor([r + [0.0] * (m - len(r)) for r in rows], dtype=torch.float32)

    def to_dict(self) -> dict:
        return {"version": BINS_VERSION, "source": self.source, "priv": {"mode": list(self.priv_mode), "n": list(self.priv_n), "reps": self.priv_reps},
                "self": {"mode": list(self.self_mode), "n": list(self.self_n), "reps": self.self_reps}}

    @classmethod
    def from_dict(cls, d: dict) -> "Bins":
        if d.get("version") != BINS_VERSION:
            raise ValueError(f"bin table version {d.get('version')}, expected {BINS_VERSION}")
        p, s = d["priv"], d["self"]
        return cls([int(x) for x in p["mode"]], [int(x) for x in p["n"]], [list(r) for r in p["reps"]], [int(x) for x in s["mode"]],
                   [int(x) for x in s["n"]], [list(r) for r in s["reps"]], str(d["source"]))


def table_bins(path: Path | None = None) -> Bins:
    import hashlib

    from uranium.diag import binstats as bs

    path = Path(path) if path is not None else bs.TABLE_FILE
    t = bs.load_table(path)

    def grp(g):
        x = t[g]
        mode = [wmlabel.BIN_REPS if m == bs.MODE_REPS else wmlabel.BIN_INT for m in x["mode"]]
        return mode, [int(b) for b in x["n_bins"]], [list(t["reps"][r]) if r else [] for r in x["reps"]]

    pm, pn, pr = grp("priv")
    sm, sn, sr = grp("self")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return Bins(pm, pn, pr, sm, sn, sr, f"{path.name} sha256:{digest}")


def provisional_bins(dims: dict) -> Bins:
    pm, pn, pr = [], [], []
    for k in priv_kinds():
        if k == KIND_RESOURCE or k == KIND_SUPPLY:
            pm.append(wmlabel.BIN_REPS)
            pn.append(LOG_BINS)
            pr.append(log_reps(LOG_BINS, PROVISIONAL_RESOURCE_MAX if k == KIND_RESOURCE else PROVISIONAL_SUPPLY_MAX))
        else:
            pm.append(wmlabel.BIN_INT)
            pn.append({KIND_UPGRADE: UPGRADE_BINS, KIND_TECH: BINARY_BINS, KIND_COUNT: PROVISIONAL_COUNT_BINS}[k])
            pr.append([])
    sm, sn, sr = [], [], []
    for _ in range(dims["self_scalar"]):
        sm.append(wmlabel.BIN_REPS)
        sn.append(LOG_BINS)
        sr.append(log_reps(LOG_BINS, PROVISIONAL_SELF_MAX))
    for _ in range(dims["self_visible"]):
        sm.append(wmlabel.BIN_INT)
        sn.append(PROVISIONAL_COUNT_BINS)
        sr.append([])
    for _ in range(dims["self_map"]):
        sm.append(wmlabel.BIN_REPS)
        sn.append(MAP_BINS)
        sr.append([i / (MAP_BINS - 1) for i in range(MAP_BINS)])
    return Bins(pm, pn, pr, sm, sn, sr, PROVISIONAL)


class RetryReader(Reader):
    def __init__(self, folder: Path, tries: int = READ_RETRIES, retry_ms: int = RETRY_MS, index: bool = True):
        self.tries, self.retry_ms = int(tries), int(retry_ms)
        self.folder = Path(folder)
        self.entries = self._retry(lambda: Reader(self.folder).entries) if index else []

    def _retry(self, fn):
        wait = self.retry_ms / 1000.0
        for k in range(self.tries + 1):
            try:
                return fn()
            except OSError:
                if k == self.tries:
                    raise
                time.sleep(wait)
                wait *= 2

    def _read(self, name: str, off: int, n: int) -> bytes:
        return self._retry(lambda: Reader._read(self, name, off, n))


class GameCache:
    def __init__(self, ctx: wmlabel.Context, pre_of=None, step_frames: int = STEP_FRAMES, workers: int = 4, read_tries: int = READ_RETRIES,
                 retry_ms: int = RETRY_MS):
        self.ctx = ctx
        self.pre_of = pre_of
        self.step_frames = int(step_frames)
        self.read_tries, self.retry_ms = read_tries, retry_ms
        self._pool = ThreadPoolExecutor(max(1, int(workers)), thread_name_prefix="wm-game")
        self._games: dict = {}
        self._readers: dict = {}
        self._lock = threading.Lock()
        self.built = 0

    def _reader(self, folder: Path) -> Reader:
        with self._lock:
            r = self._readers.get(folder)
        if r is None:
            r = RetryReader(folder, self.read_tries, self.retry_ms, index=False)
            with self._lock:
                r = self._readers.setdefault(folder, r)
        return r

    def _build(self, it: Item) -> wmlabel.Game:
        pre = self.pre_of(it.meta) if self.pre_of is not None else None
        g = wmlabel.game_from_shard(self.ctx, self._reader(it.folder), it.entry, meta=it.meta, pre=pre, self_state=True, step_frames=self.step_frames)
        with self._lock:
            self.built += 1
        return g

    def want(self, items) -> None:
        for it in items:
            if it.key not in self._games:
                self._games[it.key] = self._pool.submit(self._build, it)

    def get(self, it: Item) -> wmlabel.Game:
        self.want([it])
        f: Future = self._games[it.key]
        return f.result()

    def keep(self, keys) -> None:
        keys = set(keys)
        for k in [k for k in self._games if k not in keys]:
            f = self._games.pop(k)
            f.add_done_callback(lambda fu: fu.exception() is None and fu.result().close())

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for f in self._games.values():
            if f.exception() is None:
                f.result().close()
        self._games.clear()


def upcoming(items: list, lanes_of: list[int], rows: np.ndarray, ahead: int = 1) -> list:
    out = []
    by_lane: dict = {}
    for i, lane in enumerate(lanes_of):
        by_lane.setdefault(lane, []).append(i)
    for lane in range(rows.shape[0]):
        ok = (rows["flags"][lane] & ROW_VALID) != 0
        if not ok.any():
            continue
        last = int(rows["item"][lane][ok][-1])
        seq = by_lane.get(lane, [])
        if last in seq:
            j = seq.index(last)
            out += [items[k] for k in seq[j + 1:j + 1 + ahead]]
    return out


def window_targets(cache: GameCache, bins: Bins, items: list, rows: np.ndarray, threads: int = 1) -> dict:
    shape = rows.shape
    flat = rows.reshape(-1)
    ok = (flat["flags"] & ROW_VALID) != 0
    ids = flat["item"][ok].astype(np.int64)
    uniq, inv = np.unique(ids, return_inverse=True)
    games = [cache.get(items[int(i)]) for i in uniq]
    shapes = cache.ctx.shapes()
    out = {k: np.zeros((flat.size, *shapes[k]), wmlabel.OUT_DTYPES[k]) for k in WANT}
    if ids.size:
        gi, st = inv.astype(np.uint32), flat["step"][ok]
        got = wmlabel.targets(cache.ctx, games, gi, st, want=WANT, priv_bins=bins.priv, self_bins=bins.self_, threads=threads)
        for k in WANT:
            out[k][ok] = got[k]
        sym = flat["sym"][ok].astype(np.uint32)
        if sym.any():
            got = wmlabel.targets(cache.ctx, games, gi, st, sym, want=SYM_WANT, threads=threads)
            for k in SYM_WANT:
                out[k][ok] = got[k]
    out["result"][~ok] = wmlabel.RESULT_NONE
    return {k: v.reshape(*shape, *v.shape[1:]) for k, v in out.items()}


def tables_dims(ctx: wmlabel.Context) -> dict:
    d = ctx.dims
    return {"self_scalar": d["self_scalar"], "self_visible": d["self_visible"], "self_map": d["self_map"], "privileged": d["privileged"],
            "actions": d["actions"]}


def context() -> wmlabel.Context:
    return wmlabel.Context(feat.TABLES_DIR)
