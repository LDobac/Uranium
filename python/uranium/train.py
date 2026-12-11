"""Stage 1 world model + belief training (035, 036, 041-R2·R3·R40, 061)."""

import argparse
import hashlib
import json
import math
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from uranium import ckpt, feat, wmlabel
from uranium.shard import loader as ld
from uranium.shard import trainfeed as tf
from uranium.shard import wmtargets as wt

VERSION = 1
STATE = "train_state.json"
TENSORS = "train_state.pt"
BINS = "bins.json"
EPS, BETAS = 1e-5, (0.9, 0.999)
LOG_EVERY = 1


@dataclass
class TrainCfg:
    lanes: int = 4
    steps: int = 1024
    segment: int = 16
    lr: float = 3e-4
    min_lr: float = 3e-6
    warmup: int = 1000
    decay_start: int = -1
    decay_updates: int = 0
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    total: int = 0
    epochs: int = 1
    seed: int = 1
    checkpoint_every: int = 500
    checkpoint_minutes: float = 60.0
    belief: float = 1.0
    recon: float = 0.5
    race_mask: float = 0.05
    label_threads: int = 4
    game_workers: int = 4


@dataclass
class DataCfg:
    root: str = "datasets/replays/shards/s048_v1"
    parts: list = field(default_factory=list)


FINGERPRINT_SKIP = ("total", "checkpoint_every", "checkpoint_minutes", "label_threads", "game_workers", "decay_start", "decay_updates")


def load_config(path: Path) -> tuple[TrainCfg, DataCfg, dict]:
    from uranium.model.config import net_sizes_from_table

    with open(path, "rb") as f:
        t = tomllib.load(f)
    unknown = set(t) - {"train", "data", "net"}
    if unknown:
        raise ValueError(f"{path}: unknown tables {sorted(unknown)} (known: train, data, net)")

    def make(cls, d):
        names = {f.name for f in fields(cls)}
        bad = set(d) - names
        if bad:
            raise ValueError(f"{path}: unknown keys {sorted(bad)} in [{cls.__name__}]")
        return cls(**d)

    return make(TrainCfg, t.get("train", {})), make(DataCfg, t.get("data", {})), net_sizes_from_table(t.get("net"))


def lr_at(c: TrainCfg, u: int) -> float:
    if c.decay_start >= 0 and u >= c.decay_start:
        p = min(1.0, (u - c.decay_start) / max(1, c.decay_updates))
        return c.min_lr + (c.lr - c.min_lr) * 0.5 * (1.0 + math.cos(math.pi * p))
    return c.lr * min(1.0, (u + 1) / c.warmup) if c.warmup > 0 else c.lr


def fingerprint(c: TrainCfg, net: dict, bins: dict) -> str:
    d = {k: v for k, v in asdict(c).items() if k not in FINGERPRINT_SKIP}
    blob = json.dumps({"train": d, "net": net, "bins": bins}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


class Data:
    def __init__(self, chunk: tf.Chunk, device):
        import torch

        t = chunk.to(torch.device("cpu"))
        pin = device.type == "cuda"
        self.host, self.dev = {}, {}
        for k, v in t.items():
            if k in ("static", "static_slot"):
                self.dev[k] = v.to(device) if device.type != "cpu" else v.clone()
            else:
                h = v.transpose(0, 1).contiguous()
                self.host[k] = h.pin_memory() if pin else h
        self.rows = chunk.rows.copy()
        self.label = chunk.label.copy()
        chunk.release()
        self.lanes, self.steps = self.rows.shape
        self.device = device
        self.lau = torch.from_numpy(self.rows["last_action_unknown"].astype(np.bool_)).to(device)
        lab = self.label
        n_sel = lab["n_selected"].astype(np.int64)
        sel = lab["selected"].astype(np.int64)
        sel = np.where(np.arange(sel.shape[-1])[None, None] < n_sel[..., None], sel, feat.N_MAX)
        self.labels = {"action": lab["action"].astype(np.int64), "queued": lab["queued"].astype(np.int64), "selected": sel,
                       "target_unit": lab["target_unit"].astype(np.int64), "target_loc": lab["target_loc"].astype(np.int64)}
        self.labels = {k: torch.from_numpy(v).to(device) for k, v in self.labels.items()}

    def obs(self, a: int, b: int):
        from uranium.model.batch import ObsBatch

        n = max(1, int(self.rows["n_self"][:, a:b].max()))
        lead = self.lanes * (b - a)

        def get(k):
            return self.host[f"self.{k}"][a:b].to(self.device, non_blocking=True).transpose(0, 1)

        def f(k, ent=False):
            v = get(k)
            if ent:
                v = v[:, :, :n]
            return v.reshape(lead, *v.shape[2:])

        seg = {f"self.{k}": get(k) for k in ("map_bits", "map_count", "map_age", "loc_bits")}
        seg["static"] = self.dev["static"]
        seg["static_slot"] = self.dev["static_slot"][:, a:b]
        ex = tf.expand(seg)
        return ObsBatch(entity_cat=f("entity_cat", True).long(), entity_cont=f("entity_cont", True).float(), entity_mask=f("entity_mask", True).bool(),
                        entity_cell=f("entity_cell", True).long(), entity_pos=f("entity_pos", True).float(),
                        spatial=ex["spatial"].reshape(lead, *ex["spatial"].shape[2:]), scalar=f("scalar").float(), scalar_cat=f("scalar_cat").long(),
                        type_mask=f("type_mask").bool(), unit_cap=f("unit_cap", True).bool(),
                        loc_class_mask=ex["loc_class_mask"].reshape(lead, *ex["loc_class_mask"].shape[2:]).bool(),
                        is_building=f("is_building", True).bool(), last_action_unknown=self.lau[:, a:b].reshape(lead))

    def actions(self, a: int, b: int):
        from uranium.model.batch import ActionBatch

        lead = self.lanes * (b - a)
        g = {k: v[:, a:b].reshape(lead, *v.shape[2:]) for k, v in self.labels.items()}
        return ActionBatch(g["action"], g["queued"], g["selected"], g["target_unit"], g["target_loc"])


def shift_rows(a: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros_like(a)
    out[:, :a.shape[1] - k] = a[:, k:]
    return out


def make_window(main: Data, la: Data | None, raw: dict, rows: np.ndarray, reach: int, device):
    import torch

    from uranium.model.belief import BeliefTarget
    from uranium.model.stage1 import Window
    from uranium.model.world import WMActions, WMTarget

    t = main.steps
    flags, lm = rows["flags"], rows["loss_mask"]
    valid = ((flags & tf.ROW_VALID) != 0) & ((flags & tf.ROW_TRAIN) != 0)

    def T(a, dtype=None):
        x = torch.from_numpy(np.ascontiguousarray(a))
        return (x if dtype is None else x.to(dtype)).to(device)

    amask = np.stack([shift_rows(raw["self_mask"], k) for k in wmlabel.DISTANCES], 2)
    kind = np.concatenate([main.label["action"], la.label["action"][:, :reach] if la is not None else np.zeros((main.lanes, reach), np.uint16)], 1)
    tgt = WMTarget(T(raw["self_bin"], torch.int32), T(raw["self_w"]), T(raw["priv_bin"], torch.int32), T(raw["priv_w"]), T(raw["event"], torch.bool),
                   T(raw["term"], torch.bool), T(amask, torch.bool), T(raw["result"], torch.long), T(raw["result"] != wmlabel.RESULT_NONE),
                   T(raw["term_mask"] == 0), T(valid), T((flags & tf.ROW_START) != 0), T((lm & tf.LOSS_ACTION_EFFECT) == 0))
    acts = WMActions(T(kind, torch.long), T(raw["act_cell"], torch.long), T(raw["sum_count"][:, :t], torch.float32),
                     T(raw["sum_cell"][:, :t], torch.float32))
    bidx = np.concatenate([raw["priv_bin"].astype(np.int32), raw["opp_event"].astype(np.int32)], -1)
    bfrac = np.concatenate([raw["priv_w"], np.zeros(raw["opp_event"].shape, np.float32)], -1)
    bel = BeliefTarget(T(bidx), T(bfrac), T(valid))

    def obs_of(a, b):
        if b <= t:
            return main.obs(a, b)
        if la is not None:
            return la.obs(a - t, b - t)
        return main.obs(0, b - a)

    unknown = T((flags[:, :t] & tf.ROW_ACTION_UNKNOWN) != 0)
    return Window(main.lanes, t, obs_of, main.actions, T((flags & tf.ROW_START) != 0), unknown, tgt, acts, bel)


class Trainer:
    def __init__(self, cfg: TrainCfg, items: list, device, *, net_sizes: dict | None = None, bins: wt.Bins | None = None, pre_of=None,
                 wm_cfg=None, belief_kw: dict | None = None, inp=None, feed_opt: dict | None = None, recompute: bool = True):
        import torch

        from uranium.model.config import new_net_config
        from uranium.model.heads import table_columns
        from uranium.model.stage1 import LossWeights, Stage1
        from uranium.model.world import WMConfig

        self.cfg = cfg
        self.items = items
        self.device = torch.device(device)
        self.pre_of = pre_of
        self.feed_opt = dict(feed_opt or {})
        self.recompute = recompute
        self.ctx = wt.context()
        self.bins = bins if bins is not None else wt.provisional_bins(wt.tables_dims(self.ctx))
        self.net_sizes = net_sizes or {}
        net_cfg = new_net_config(self.net_sizes, inp)
        cols = table_columns()
        torch.manual_seed(cfg.seed)
        self.model = Stage1.build(net_cfg, cols, self.bins.self_bins(), self.bins.priv_bins(), self.bins.belief_bins(), self.bins.belief_nrep(),
                                  wm_cfg or WMConfig(), belief_kw).to(self.device)
        self.weights = LossWeights(cfg.belief, cfg.recon)
        self.reach = self.model.wm.cfg.reach()
        if self.model.wm.act.cells != wmlabel.COARSE:
            raise ValueError(f"coarse cells {self.model.wm.act.cells}, the C++ targets use {wmlabel.COARSE} (heads.imagine_grid 8, 035 §3.2)")
        if list(self.model.wm.cfg.distances) != list(wmlabel.DISTANCES):
            raise ValueError(f"world model distances {self.model.wm.cfg.distances}, the C++ targets use {list(wmlabel.DISTANCES)} (035 §1)")
        if self.reach > cfg.steps:
            raise ValueError(f"T {cfg.steps} shorter than the world model reach {self.reach} (035 §7)")
        params = self.model.trained()
        kw = {"fused": True} if self.device.type == "cuda" else {}
        self.opt = torch.optim.AdamW(params, lr=lr_at(cfg, 0), betas=BETAS, eps=EPS, weight_decay=cfg.weight_decay, **kw)
        self.params = params
        self.drop_gen = torch.Generator().manual_seed(cfg.seed * 1000003 + 7)
        self.state = self._zero_state()
        self.step = 0
        self.epoch = 0
        self.counters: dict = {"loss": [], "skipped": 0}
        self.known_invalid: dict = {}
        self.feed = None
        self.held: Data | None = None
        self.pos_before = None
        self.ended = False
        self.cache = wt.GameCache(self.ctx, pre_of, workers=cfg.game_workers)
        self.lanes_of = None
        self.fp = fingerprint(cfg, self.net_sizes, self.bins.to_dict())
        self.last = {}

    def _zero_state(self):
        z = self.model.net.zero_state(self.cfg.lanes, self.device)
        return (z.g.float(), z.h.float(), z.n)

    def _opt(self):
        o = tf.Options(compact=True, enemy=False, privileged=False, cutoff_of=None, race_mask=self.cfg.race_mask, race_seed=self.cfg.seed,
                       unknown_seed=self.cfg.seed, known_invalid=dict(self.known_invalid), pinned=self.device.type == "cuda", buffers=3)
        for k, v in self.feed_opt.items():
            setattr(o, k, v)
        return o

    def _open(self, state: dict | None) -> None:
        if self.feed is not None:
            self.known_invalid.update(self.feed.known_invalid())
            self.feed.close()
        o = self._opt()
        if state is not None:
            self.feed = tf.TrainFeed.resume(self.items, state, pre_of=self.pre_of, opt=o)
        else:
            self.feed = tf.TrainFeed.create(self.items, self.cfg.lanes, self.cfg.steps, seed=self.cfg.seed, epoch=self.epoch, pre_of=self.pre_of, opt=o)
        sf = self.feed.step_frames
        self.lanes_of = ld.lanes_of([it.steps(sf) for it in self.feed.items], self.cfg.lanes)
        self.ended = False

    def start(self) -> None:
        if self.feed is None:
            self._open(None)

    def _fetch(self) -> Data | None:
        c = self.feed.next()
        return None if c is None else Data(c, self.device)

    def _main(self) -> Data | None:
        self.start()
        if self.held is not None:
            d, self.held = self.held, None
            return d
        while True:
            if not self.ended:
                d = self._fetch()
                if d is not None:
                    return d
                self.ended = True
            if self.cfg.epochs > 0 and self.epoch + 1 >= self.cfg.epochs:
                return None
            self.epoch += 1
            self._open(None)

    def _lookahead(self) -> Data | None:
        self.pos_before = self.feed.position()
        if self.ended:
            return None
        d = self._fetch()
        if d is None:
            self.ended = True
        self.held = d
        return d

    def _window(self):
        main = self._main()
        if main is None:
            return None
        la = self._lookahead()
        r = self.reach
        extra = la.rows[:, :r] if la is not None else np.zeros((main.lanes, r), tf.ROW)
        rows = np.concatenate([main.rows, extra], 1)
        feed_items = self.feed.items
        nxt = wt.upcoming(feed_items, self.lanes_of, la.rows if la is not None else main.rows, 1)
        if la is not None:
            lok = (la.rows["flags"] & tf.ROW_VALID) != 0
            nxt = [feed_items[int(i)] for i in np.unique(la.rows["item"][lok])] + nxt
        self.cache.want(nxt)
        raw = wt.window_targets(self.cache, self.bins, feed_items, rows, threads=self.cfg.label_threads)
        ok = (rows["flags"] & tf.ROW_VALID) != 0
        keep = {feed_items[int(i)].key for i in np.unique(rows["item"][ok])} | {it.key for it in nxt}
        self.cache.keep(keep)
        return make_window(main, la, raw, rows, r, self.device)

    def train(self) -> bool:
        import torch

        from uranium.model.core import State
        from uranium.model.stage1 import window_loss

        t0 = time.perf_counter()
        win = self._window()
        if win is None:
            return False
        t1 = time.perf_counter()
        m = self.model
        m.train()
        drop = (torch.rand(self.cfg.lanes, self.cfg.steps, generator=self.drop_gen) < m.wm.cfg.detail_drop).to(self.device)
        g, h, n = self.state
        st = State(g, h, h.new_empty(0), h.new_empty(0), n)
        amp = torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")
        with amp:
            loss, parts, out = window_loss(m, win, st, drop, self.weights, self.cfg.segment, self.recompute)
        vals = {k: float(v) for k, v in parts.items()}
        finite = math.isfinite(float(loss.detach())) and all(math.isfinite(v) for v in vals.values())
        lr = lr_at(self.cfg, self.step)
        norm = float("nan")
        if finite:
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.cfg.grad_clip))
            if not math.isfinite(norm):
                for p in self.params:
                    if p.grad is not None:
                        p.grad.zero_()
            for grp in self.opt.param_groups:
                grp["lr"] = lr
            self.opt.step()
            m.wm.ema.update(m.net.encoder, m.wm.cfg.ema_tau)
        else:
            self.counters["skipped"] += 1
        g2, h2, n2 = out.g.detach().float(), out.h.detach().float(), out.n.detach()
        bad = ~(torch.isfinite(g2).all(1) & torch.isfinite(h2).flatten(1).all(1))
        if bool(bad.any()):
            z = self._zero_state()
            g2 = torch.where(bad[:, None], z[0], g2)
            h2 = torch.where(bad[:, None, None, None], z[1], h2)
            n2 = torch.where(bad, z[2], n2)
        self.state = (g2, h2, n2)
        self.step += 1
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        self.counters["loss"].append(float(loss.detach()) if finite else None)
        self.last = {"update": self.step, "epoch": self.epoch, "loss": float(loss.detach()), "wm": vals.get("wm"), "belief": vals.get("belief"),
                     "recon": vals.get("recon"), "lr": lr, "grad_norm": norm, "skipped": not finite, "data_s": t1 - t0, "update_s": t2 - t0}
        if self.device.type == "cuda":
            self.last["max_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
        return True

    def save(self, d: Path) -> None:
        import torch

        d = Path(d)
        self.start()
        self.known_invalid.update(self.feed.known_invalid())
        g, h, n = self.state
        blob = {"version": VERSION, "model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                "lanes": {"g": g.cpu(), "h": h.cpu(), "n": n.cpu()}, "drop_gen": self.drop_gen.get_state(), "rng": ckpt.rng_state()}
        torch.save(blob, d / TENSORS)
        fs = self.feed.state()
        if self.pos_before is not None:
            fs["pos"] = list(self.pos_before)
        meta = {"version": VERSION, "step": self.step, "epoch": self.epoch, "ended": self.ended and self.held is None, "feed": fs,
                "counters": self.counters, "known_invalid": [[k[0], int(k[1]), bool(v)] for k, v in sorted(self.known_invalid.items())],
                "fingerprint": self.fp, "train": asdict(self.cfg), "net": self.net_sizes, "net_config": self.model.net.cfg.to_dict(),
                "feature_schema": feat.SCHEMA_VERSION, "action_schema": feat.ACTION_SCHEMA_VERSION, "bins_source": self.bins.source,
                "precision": "bf16-mixed" if self.device.type == "cuda" else "f32", "recompute": f"segment {self.cfg.segment}" if self.recompute else "none"}
        (d / BINS).write_text(json.dumps(self.bins.to_dict()), encoding="utf-8")
        (d / STATE).write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")

    def load(self, d: Path) -> None:
        import torch

        d = Path(d)
        meta = json.loads((d / STATE).read_text(encoding="utf-8"))
        if meta.get("version") != VERSION:
            raise RuntimeError(f"{d / STATE}: checkpoint version {meta.get('version')}")
        if meta["fingerprint"] != self.fp:
            raise RuntimeError(f"{d / STATE}: config or bin table differs from the checkpoint (041-R40): resume refused")
        blob = torch.load(d / TENSORS, map_location="cpu", weights_only=False)
        self.model.load_state_dict(blob["model"])
        self.opt.load_state_dict(blob["optimizer"])
        ln = blob["lanes"]
        self.state = (ln["g"].to(self.device), ln["h"].to(self.device), ln["n"].to(self.device))
        self.drop_gen.set_state(blob["drop_gen"])
        self.step, self.epoch, self.counters = int(meta["step"]), int(meta["epoch"]), meta["counters"]
        self.known_invalid = {(h, p): bool(v) for h, p, v in meta["known_invalid"]}
        if self.feed is not None:
            self.feed.close()
            self.feed = None
        self.held = None
        self._open(meta["feed"])
        self.ended = bool(meta.get("ended", False))
        self.pos_before = None
        ckpt.set_rng_state(blob["rng"])

    def close(self) -> None:
        if self.feed is not None:
            self.feed.close()
            self.feed = None
        self.cache.close()
        self.ctx.close()


def train_items(folders: list[Path], shared_root: Path) -> list:
    from uranium.shard import split

    rules = split.load_rules(shared_root)
    return [it for it in ld.catalog(folders) if split.share(it.meta, rules) == split.TRAIN]


def data_folders(c: DataCfg, shared_root: Path) -> list[Path]:
    root = shared_root / c.root
    if c.parts:
        return [root / p for p in c.parts]
    return sorted((p for p in root.iterdir() if p.is_dir() and p.name.startswith("part_")), key=lambda p: int(p.name.split("_")[1]))


def map_pre_of():
    import threading

    from uranium import maps
    from uranium.shard.feed import game_info_msg

    md = maps.maps_dir()
    cache: dict = {}
    lock = threading.Lock()

    def pre_of(meta):
        h = meta["map_hash"]
        with lock:
            if h not in cache:
                cache[h] = maps.live_precompute(md, game_info_msg(meta))[0]
            return cache[h]

    return pre_of


CURVE_KEYS = ("loss", "wm", "belief", "recon")


def read_curve(path: Path) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def compare_curves(base: list[dict], cand: list[dict], noise: list[dict] | None = None, updates: int = 30) -> dict:
    n = min(updates, len(base), len(cand), len(noise) if noise is not None else updates)
    if n < updates:
        raise ValueError(f"curves have {n} updates, need {updates} (032-R19 ⑤)")
    out = {"updates": n}
    for k in CURVE_KEYS:
        d = [abs(cand[i][k] - base[i][k]) for i in range(n)]
        row = {"max_diff": max(d), "mean_diff": sum(d) / n}
        if noise is not None:
            z = [abs(noise[i][k] - base[i][k]) for i in range(n)]
            row["noise_max"] = max(z)
            row["noise_mean"] = sum(z) / n
            row["within"] = row["mean_diff"] <= row["noise_mean"]
        out[k] = row
    if noise is not None:
        out["within"] = all(out[k]["within"] for k in CURVE_KEYS)
    return out


def compare_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium train-compare", description="loss curves of two runs, 30 updates (032-R19 ⑤)")
    p.add_argument("base", type=Path, help="--log JSON lines of the reference run")
    p.add_argument("cand", type=Path, help="--log JSON lines of the changed run (same config, data and seed)")
    p.add_argument("--noise", type=Path, default=None, help="--log of the reference config with another seed: the noise band")
    p.add_argument("--updates", type=int, default=30)
    a = p.parse_args(argv)
    res = compare_curves(read_curve(a.base), read_curve(a.cand), read_curve(a.noise) if a.noise else None, a.updates)
    print(json.dumps(res, indent=1))
    return 0 if res.get("within", True) else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium train", description=__doc__)
    p.add_argument("--run", required=True, help="run id (checkpoints/<run> on the shared drive, 061)")
    p.add_argument("--config", type=Path, required=True, help="TOML: [train], [data], [net]")
    p.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--total", type=int, default=None, help="updates to train (default [train] total; 0 = until the epochs end)")
    p.add_argument("--bins", type=Path, default=None, help="bin table JSON (default: provisional rule table, 035 §2.1 TBD)")
    p.add_argument("--take-over", action="store_true", help="take the run lock from another PC (061-R5)")
    p.add_argument("--data-root", type=Path, default=None, help="shared root holding the shards and split lists (default URANIUM_SHARED_DIR)")
    p.add_argument("--log", type=Path, default=None, help="append one JSON line per update (loss curve for 032-R19 comparisons)")
    a = p.parse_args(argv)
    import torch

    from uranium.storage import stop
    from uranium.storage.config import StorageConfig, elog
    from uranium.storage.lock import NO_TAKE_OVER, TakeOver
    from uranium.storage.session import TrainSession

    cfg, data, net_sizes = load_config(a.config)
    total = cfg.total if a.total is None else a.total
    sc = StorageConfig.from_env()
    bins = wt.Bins.from_dict(json.loads(a.bins.read_text(encoding="utf-8"))) if a.bins else None
    if bins is None:
        elog("[train] WARNING: provisional bin table (035 §2.1 bins are TBD until the value statistics are done)")
    if a.backend == "cuda":
        torch.backends.cudnn.benchmark = True
    root = a.data_root or sc.shared
    items = train_items(data_folders(data, root), root)
    elog(f"[train] {len(items)} train-share games from {data.root}")
    stop.install_stop_handler("train")
    tr = Trainer(cfg, items, torch.device(a.backend), net_sizes=net_sizes, bins=bins, pre_of=map_pre_of())
    inner = tr.train

    def logged() -> bool:
        ok = inner()
        if ok and tr.step % LOG_EVERY == 0:
            line = json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in tr.last.items()})
            elog("[train] " + line)
            if a.log:
                with open(a.log, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        return ok

    tr.train = logged
    big = total if total > 0 else 1 << 62
    s = TrainSession(sc, a.run, big, cfg.checkpoint_every, cfg.checkpoint_minutes,
                     {"backend": a.backend, "precision": "bf16-mixed" if a.backend == "cuda" else "f32", "bins": tr.bins.source},
                     take=TakeOver.force() if a.take_over else NO_TAKE_OVER, tag="train")
    try:
        return s.train(tr)
    finally:
        tr.close()


if __name__ == "__main__":
    sys.exit(main())
