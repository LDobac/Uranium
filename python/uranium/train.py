"""Stage 1 world model + belief training (035, 036, 041-R2·R3·R40, 061)."""

import argparse
import concurrent.futures as futures
import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import NamedTuple

import numpy as np

from uranium import ckpt, feat, wmlabel
from uranium.env import env_choice
from uranium.shard import loader as ld
from uranium.shard import trainfeed as tf
from uranium.shard import wmtargets as wt
from uranium.step import STEP_FRAMES
from uranium.storage.status import ckpt_name

VERSION = 3
STATE = "train_state.json"
OPTIM = "optim-adamw.safetensors"
SAVE_FLUSH = 256 << 20
LANES = "lanes.safetensors"
MODEL = "model.safetensors"
BINS = "bins.json"
DIAG = "diag"
EPS, BETAS = 1e-8, (0.9, 0.999)
PHASE = "stage1"
LOG_EVERY = 1
ALLOC_CONF = "PYTORCH_CUDA_ALLOC_CONF"
ALLOC_DEFAULT = "expandable_segments:True,pinned_max_round_threshold_mb:8"
FEED_HOST = "URANIUM_FEED_HOST"
PAD_ENTITIES = "URANIUM_TRAIN_PAD_ENTITIES"
PREFETCH = "URANIUM_TRAIN_PREFETCH"
MAP_SUMMARY = "URANIUM_TRAIN_MAP_SUMMARY"
MAP_DONE = "map_done"
PAD_UNITS = ("off", "16", "32", "64", "128", "512")
CUDA_TRAIN_DEFAULTS = {"URANIUM_TRAIN_COMPILE": "default", FEED_HOST: "on", "URANIUM_TRAIN_ASYNC_PUSH": "on"}
STAGE1_CUDA_DEFAULTS = {
    "URANIUM_TRAIN_GRAPH": "on", PAD_ENTITIES: "64",
    "URANIUM_TRAIN_STATE_FORWARD": "on", "URANIUM_TRAIN_WGRAD_BATCH": "on", "URANIUM_TRAIN_WGRAD_SEGMENTS": "4", "URANIUM_TRAIN_KEEP_LINEAR": "on",
    "URANIUM_TRAIN_BF16_WEIGHTS": "on", "URANIUM_TRAIN_COMPILE_ENCODER": "on", "URANIUM_TRAIN_COMPILE_EMA": "on", "URANIUM_TRAIN_EMA_GROUP": "32",
    "URANIUM_TRAIN_ENTITY_SPLIT": "2", "URANIUM_TRAIN_SPLIT_FLOOR": "192", "URANIUM_TRAIN_COPY_AHEAD": "on", "URANIUM_BELIEF_SELECT": "on",
    "URANIUM_ATTN_TC": "on", "URANIUM_BELIEF_LOOP": "fused", "URANIUM_BELIEF_TC": "on",
    "URANIUM_TRAIN_BELIEF_BATCH": "4", "URANIUM_DROP_MASK": "fused", "URANIUM_FEED_MAP": "fused", MAP_SUMMARY: "host", "URANIUM_TRAIN_POS_GATHER": "on",
    "URANIUM_STEM_PAD": "on", "URANIUM_TRAIN_EMA_SPAN": "4", "URANIUM_TRAIN_WRITE_ROWS": "on",
}
STAGE2_CUDA_DEFAULTS = {"URANIUM_TRAIN_GRAPH": "on", PAD_ENTITIES: "64"}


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
    epochs: int = 0
    seed: int = 1
    checkpoint_every: int = 500
    checkpoint_minutes: float = 60.0
    belief: float = 1.0
    recon: float = 0.5
    race_mask: float = 0.05
    label_threads: int = 4
    game_workers: int = 4
    augment: bool = True
    grad_terms_every: int = 500
    keep_half: bool = True
    belief_mix: float = 0.0
    adam_eps: float = EPS
    g_grad_cut: int = 0
    mem_grad_clip: float = 0.0


@dataclass
class DataCfg:
    root: str = "datasets/replays/shards/s048_v1"
    parts: list = field(default_factory=list)
    subset: str = ""
    exclude: str = ""


FINGERPRINT_SKIP = ("total", "epochs", "checkpoint_every", "checkpoint_minutes", "label_threads", "game_workers", "decay_start", "decay_updates",
                    "grad_terms_every", "keep_half", "g_grad_cut", "mem_grad_clip")
FINGERPRINT_IF_SET = ("belief_mix",)
DECAY_SHARE = 0.05
GRAD_RATIO = 10.0
SKIP_NORM = 1e3
SKIP_WARN = 5
DIAG_MAX = 20
DIAG_RESERVE = 2
SHOW_MAPS = 20
DIAG_PART = re.compile(r"skip-\d{8}\.part")


def skip_norm(norm: float) -> bool:
    return not math.isfinite(norm) or norm > SKIP_NORM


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


def epoch_updates(steps: list[int], lanes: int, t: int) -> int:
    return max(1, math.ceil(sum(steps) / (lanes * t)))


def decay_len(c: TrainCfg, per_epoch: int) -> int:
    return c.decay_updates if c.decay_updates > 0 else max(1, math.ceil(DECAY_SHARE * per_epoch))


def lr_at(c: TrainCfg, u: int, decay: int | None = None) -> float:
    if c.decay_start >= 0 and u >= c.decay_start:
        p = min(1.0, (u - c.decay_start) / max(1, decay if decay is not None else c.decay_updates))
        return c.min_lr + (c.lr - c.min_lr) * 0.5 * (1.0 + math.cos(math.pi * p))
    return c.lr * min(1.0, (u + 1) / c.warmup) if c.warmup > 0 else c.lr


def fingerprint_train(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in FINGERPRINT_SKIP and not (k in FINGERPRINT_IF_SET and not v)}


def config_digest(train_cfg: dict, net: dict) -> str:
    return hashlib.sha256(json.dumps({"train": fingerprint_train(train_cfg), "net": net}, sort_keys=True).encode()).hexdigest()


def fingerprint(c: TrainCfg, net: dict, bins: dict, subset: str = "", exclude: str = "") -> str:
    blob = {"train": fingerprint_train(asdict(c)), "net": net, "bins": bins}
    if subset:
        blob["subset"] = subset
    if exclude:
        blob["exclude"] = exclude
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()


def subset_digest(units: frozenset[str] | None) -> str:
    return "" if units is None else hashlib.sha256("\n".join(sorted(units)).encode()).hexdigest()


class Data:
    def __init__(self, chunk: tf.Chunk, device, buf=None, prefix: int | None = None, host: bool = False):
        import torch

        self.device = device
        self.chunk = None
        self.host = None
        if host and prefix is None:
            h = chunk.to(torch.device("cpu"))
            self.host = h
            self.chunk = chunk
            t = {"static": h["static"].to(device, non_blocking=True), "static_slot": h["static_slot"].to(device, non_blocking=True)}
            self.rows = chunk.rows.copy()
            self.label = chunk.label.copy()
            self.bc_label = chunk.bc_label.copy()
        elif prefix is None:
            t = chunk.to(device, out=buf)
            self.rows = chunk.rows.copy()
            self.label = chunk.label.copy()
            self.bc_label = chunk.bc_label.copy()
            chunk.release()
        else:
            t = chunk.to(torch.device("cpu"))
            t = {k: v if k == "static" else v[:, :prefix] for k, v in t.items()}
            t = {k: (v.clone() if device.type == "cpu" else v.to(device)) for k, v in t.items()}
            self.rows = chunk.rows[:, :prefix].copy()
            self.label = chunk.label[:, :prefix].copy()
            self.bc_label = chunk.bc_label[:, :prefix].copy()
        self.dev = t
        self.lanes, self.steps = self.rows.shape
        self.lau = torch.from_numpy(self.rows["last_action_unknown"].astype(np.bool_)).to(device)
        self.labels = label_tensors(self.label, device)
        self._bc_labels = None

    def _slices(self, names, a: int, b: int) -> dict:
        import torch

        out = {}
        for k in names:
            src = self.host[k]
            dst = torch.empty((src.shape[0], b - a) + tuple(src.shape[2:]), dtype=src.dtype, device=self.device)
            for lane in range(src.shape[0]):
                dst[lane].copy_(src[lane, a:b], non_blocking=True)
            out[k] = dst
        return out

    def view(self, names, a: int, b: int) -> dict:
        if self.host is None:
            return {k: self.dev[k][:, a:b] for k in names}
        return self._slices(names, a, b)

    def spatial(self, a: int, b: int):
        if self.host is None:
            return tf.expand(self.dev, slice(None), slice(a, b))
        d = self._slices(("self.map_bits", "self.map_count", "self.map_age", "self.loc_bits"), a, b)
        d["static"] = self.dev["static"]
        d["static_slot"] = self.dev["static_slot"][:, a:b]
        return tf.expand(d)

    def release(self) -> None:
        if self.chunk is not None:
            self.chunk.release()
            self.chunk = None

    def map_summary(self, a: int, b: int):
        sp = self.spatial(a, b)["spatial"]
        lanes, n, c, side, _ = sp.shape
        blocks = wmlabel.MAP_BLOCKS
        k = side // blocks
        s = sp.double().view(lanes, n, c, blocks, k, blocks, k).sum((4, 6)) / float(k * k)
        return s.float().reshape(lanes, n, -1)

    def obs(self, a: int, b: int):
        import torch

        from uranium.model.batch import ObsBatch

        n = pad_entities(max(1, int(self.rows["n_self"][:, a:b].max())))
        lead = self.lanes * (b - a)
        keys = ("entity_cat", "entity_cont", "entity_mask", "entity_cell", "entity_pos", "scalar", "scalar_cat", "type_mask", "unit_cap", "is_building")
        d = self.view([f"self.{k}" for k in keys], a, b)

        def f(k, ent=False):
            v = d[f"self.{k}"]
            if ent:
                v = v[:, :, :n]
            return v.reshape(lead, *v.shape[2:])

        ex = self.spatial(a, b)
        return ObsBatch(entity_cat=f("entity_cat", True).long(), entity_cont=f("entity_cont", True).float(), entity_mask=f("entity_mask", True).bool(),
                        entity_cell=f("entity_cell", True).long(), entity_pos=f("entity_pos", True).float(),
                        spatial=ex["spatial"].reshape(lead, *ex["spatial"].shape[2:]), scalar=f("scalar").float(), scalar_cat=f("scalar_cat").long(),
                        type_mask=f("type_mask").bool(), unit_cap=f("unit_cap", True).bool(),
                        loc_class_mask=ex["loc_class_mask"].reshape(lead, *ex["loc_class_mask"].shape[2:]).view(torch.bool),
                        is_building=f("is_building", True).bool(), last_action_unknown=self.lau[:, a:b].reshape(lead))

    def actions(self, a: int, b: int):
        return _action_batch(self.labels, self.lanes * (b - a), a, b)

    def priv(self, a: int, b: int):
        v = self.view(["privileged"], a, b)["privileged"]
        return v.reshape(self.lanes * (b - a), *v.shape[2:]).float()

    def bc_actions(self, a: int, b: int):
        if self._bc_labels is None:
            same = self.bc_label.tobytes() == self.label.tobytes()
            self._bc_labels = self.labels if same else label_tensors(self.bc_label, self.device)
        return _action_batch(self._bc_labels, self.lanes * (b - a), a, b)


def saved_layout(meta: dict) -> tuple:
    rec = str(meta.get("recompute", ""))
    seg = int(rec.split()[1]) if rec.startswith("segment ") else None
    pad = next((s.split("=", 1)[1] for s in meta.get("kernels", []) if s.startswith(PAD_ENTITIES + "=")), "off")
    return seg, pad


def prefetch_on() -> bool:
    return env_choice(PREFETCH, ("off", "on"), "off") == "on"


def host_summary() -> bool:
    return env_choice(MAP_SUMMARY, ("device", "host"), "device") == "host"


def summary_applied(device) -> dict:
    from uranium.device import feed_host

    return {MAP_SUMMARY: "host" if feed_host(device) or prefetch_on() else "device"} if host_summary() else {}


def opt4_applied(device, lanes: int, mix: float, recompute: bool = True, masks: bool = True, core: bool = True, bc: bool = False) -> dict:
    from uranium.kernels import feed, rows
    from uranium.device import TRAIN_COMPILE_EMA, train_parts
    from uranium.model.belief import BELIEF_BATCH, belief_batch
    from uranium.model.encoder import EMA_SPAN, ema_span, entity_split
    from uranium.model.stage1 import ema_group, train_graph
    from uranium.model.wgrad import wgrad_batch, wgrad_segments
    from uranium.model.widths import GRAPH_TRIM, graph_trim

    graph = recompute and device.type == "cuda" and train_graph() == "on"
    dense = graph and (wgrad_batch() or wgrad_segments() > 0) or device.type == "cuda" and wgrad_batch() and "core" in train_parts()
    out = {**feed.applied(device, recompute and train_graph() != "off" and entity_split() > 0 and masks), **summary_applied(device),
           **rows.applied(device, dense and core and lanes <= rows.MAX_ROWS)}
    if belief_batch() and not (graph and mix > 0):
        out[BELIEF_BATCH] = "off"
    if ema_span() > 1 and not ema_group():
        out[EMA_SPAN] = "off"
    use = partners(device, graph, recompute and train_graph() != "off", bc)
    if graph_trim() and not (graph or use[TRAIN_COMPILE_EMA] and os.environ.get(TRAIN_COMPILE_EMA, "") == "on"):
        out[GRAPH_TRIM] = "off"
    return {**out, **{k: "off" for k, used in use.items() if not used and os.environ.get(k, "") not in ("", "off")}}


def partners(device, graph: bool, window: bool, bc: bool = False) -> dict:
    from uranium.device import ENCODER_PART, TRAIN_COMPILE, TRAIN_COMPILE_EMA, TRAIN_COMPILE_ENCODER, train_applied, train_parts
    from uranium.model.encoder import ENTITY_SPLIT, SPLIT_FLOOR, entity_split
    from uranium.model.seggraph import BF16_WEIGHTS, COPY_AHEAD
    from uranium.model.stage1 import STATE_FORWARD, ema_group
    from uranium.model.stage2 import LOC_ROWS
    from uranium.model.wgrad import KEEP_LINEAR, WGRAD_SEGMENTS

    built = train_applied(device, True)[TRAIN_COMPILE] != "off"
    return {BF16_WEIGHTS: graph, WGRAD_SEGMENTS: graph, KEEP_LINEAR: graph, COPY_AHEAD: graph, STATE_FORWARD: window,
            TRAIN_COMPILE_ENCODER: window and built and ENCODER_PART in train_parts(),
            TRAIN_COMPILE_EMA: ema_group() > 0 and built and os.environ.get(PAD_ENTITIES, "") not in ("", "off"),
            ENTITY_SPLIT: window, SPLIT_FLOOR: window and entity_split() > 0, LOC_ROWS: bc}


@dataclass
class Ahead:
    held: object = None
    ended: bool = False
    main: object = None
    la: object = None
    pos: list | None = None
    rows: np.ndarray | None = None
    raw: dict | None = None
    tally: dict | None = None


def merge_tally(by_source: dict, add: dict) -> None:
    for s, v in add.items():
        t = by_source.setdefault(s, tf.label_tally())
        for k, x in v.items():
            if isinstance(x, dict):
                tf.add_counts(t.setdefault(k, {}), x)
            else:
                t[k] = t.get(k, 0) + x


def pad_entities(n: int) -> int:
    v = env_choice(PAD_ENTITIES, PAD_UNITS, "off")
    if v == "off":
        return n
    u = int(v)
    return min(feat.N_MAX, -(-n // u) * u)


def label_tensors(lab: np.ndarray, device) -> dict:
    import torch

    n_sel = lab["n_selected"].astype(np.int64)
    sel = lab["selected"].astype(np.int64)
    sel = np.where(np.arange(sel.shape[-1])[None, None] < n_sel[..., None], sel, feat.N_MAX)
    out = {"action": lab["action"].astype(np.int64), "queued": lab["queued"].astype(np.int64), "selected": sel,
           "target_unit": lab["target_unit"].astype(np.int64), "target_loc": lab["target_loc"].astype(np.int64)}
    return {k: torch.from_numpy(v).to(device) for k, v in out.items()}


def _action_batch(labels: dict, lead: int, a: int, b: int):
    from uranium.model.batch import ActionBatch

    g = {k: v[:, a:b].reshape(lead, *v.shape[2:]) for k, v in labels.items()}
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

    def n_of(a, b):
        if b <= t:
            return main.rows["n_self"][:, a:b]
        if la is not None:
            return la.rows["n_self"][:, a - t:b - t]
        return main.rows["n_self"][:, 0:b - a]

    unknown = T((flags[:, :t] & tf.ROW_ACTION_UNKNOWN) != 0)
    return Window(main.lanes, t, obs_of, main.actions, T((flags & tf.ROW_START) != 0), unknown, tgt, acts, bel, main.bc_actions, n_of=n_of)


class Trainer:
    trains_core = True
    bc_loss = False

    def __init__(self, cfg: TrainCfg, items: list, device, *, net_sizes: dict | None = None, bins: wt.Bins | None = None, pre_of=None,
                 wm_cfg=None, belief_kw: dict | None = None, inp=None, feed_opt: dict | None = None, recompute: bool = True,
                 provisional: bool = False, subset: str = "", exclude: str = ""):
        import torch

        from uranium.device import feed_host
        from uranium.model.config import new_net_config
        from uranium.model.heads import table_columns
        from uranium.model.stage1 import LossWeights, Stage1
        from uranium.model.world import WMConfig

        if not 0.0 <= cfg.belief_mix <= 1.0:
            raise ValueError(f"[train] belief_mix = {cfg.belief_mix}: expected a share in [0, 1] (R5, 036 §4)")
        if not cfg.adam_eps > 0:
            raise ValueError(f"[train] adam_eps = {cfg.adam_eps}: expected > 0 (041-R3)")
        if cfg.g_grad_cut < 0 or cfg.g_grad_cut % cfg.segment:
            raise ValueError(f"[train] g_grad_cut = {cfg.g_grad_cut}: expected 0 (off) or a multiple of segment {cfg.segment} (032-R5, 041-R2)")
        if not (math.isfinite(cfg.mem_grad_clip) and cfg.mem_grad_clip >= 0) or (cfg.mem_grad_clip > 0 and cfg.g_grad_cut == 0):
            raise ValueError(f"[train] mem_grad_clip = {cfg.mem_grad_clip}: expected 0 (off) or > 0 with g_grad_cut on (032-R5)")
        self.cfg = cfg
        self.items = items
        self.device = torch.device(device)
        self.pre_of = pre_of
        self.feed_opt = dict(feed_opt or {})
        self.recompute = recompute
        self.ctx = wt.context()
        if bins is None and not provisional:
            self.ctx.close()
            raise ValueError("no bin table (035 §2.1): give --bins, or --provisional for smoke runs and tests only (K463)")
        self.bins = bins if bins is not None else wt.provisional_bins(wt.tables_dims(self.ctx))
        self.net_sizes = net_sizes or {}
        net_cfg = new_net_config(self.net_sizes, inp)
        cols = table_columns()
        torch.manual_seed(cfg.seed)
        self.belief_kw = dict(belief_kw or {})
        self.model = Stage1.build(net_cfg, cols, self.bins.self_bins(), self.bins.priv_bins(), self.bins.belief_bins(), self.bins.belief_nrep(),
                                  wm_cfg or WMConfig(), belief_kw).to(self.device)
        from uranium import kernels
        from uranium.kernels import belief as belief_kernel

        try:
            self.kernels = kernels.meta(self.model.net, self.device, train=True, extra={**kernels.act_only(), **opt4_applied(self.device, cfg.lanes, cfg.belief_mix, self.recompute, self.model.net.encoder.entity.mask_kernel_fits(), self.trains_core, self.bc_loss), **belief_kernel.applied(self.model.belief, self.device, train=True)})
        except (kernels.KernelError, ValueError):
            self.ctx.close()
            raise
        self.weights = LossWeights(cfg.belief, cfg.recon, mix=cfg.belief_mix)
        self.reach = self.model.wm.cfg.reach()
        if self.model.wm.act.cells != wmlabel.COARSE:
            raise ValueError(f"coarse cells {self.model.wm.act.cells}, the C++ targets use {wmlabel.COARSE} (heads.imagine_grid 8, 035 §3.2)")
        if list(self.model.wm.cfg.distances) != list(wmlabel.DISTANCES):
            raise ValueError(f"world model distances {self.model.wm.cfg.distances}, the C++ targets use {list(wmlabel.DISTANCES)} (035 §1)")
        if self.reach > cfg.steps:
            raise ValueError(f"T {cfg.steps} shorter than the world model reach {self.reach} (035 §7)")
        self.params = self.model.trained()
        sf = int(self.feed_opt.get("step_frames", STEP_FRAMES))
        self.per_epoch = epoch_updates([it.steps(sf) for it in items], cfg.lanes, cfg.steps)
        self.decay = decay_len(cfg, self.per_epoch)
        self.opt = self.new_optimizer()
        self.drop_gen = torch.Generator().manual_seed(cfg.seed * 1000003 + 7)
        self.state = self._zero_state()
        self.step = 0
        self.epoch = 0
        self.counters: dict = {"loss": [], "skipped": 0, "skipped_norm": 0, "lane_resets": 0, "grad_terms": [], "labels": {}}
        self.lr_scale = 1.0
        self.epochs_cap = cfg.epochs
        self.phase = PHASE
        self.phase_start = 0
        self.on_save = None
        self.known_invalid: dict = {}
        self.feed = None
        self.held: tf.Chunk | None = None
        self.buf = None
        self.host = feed_host(self.device)
        self.hosted: list = []
        self.n_map = self.ctx.dims["self_map"]
        self.map_bins = self.bins.map_table(self.n_map)
        self.pos_before = None
        self.ended = False
        self.cache = wt.GameCache(self.ctx, pre_of, workers=cfg.game_workers)
        self.lanes_of = None
        self.exclude = exclude
        self.fp = fingerprint(cfg, self.net_sizes, self.bins.to_dict(), subset, exclude)
        self.last = {}
        self.diag: Path | None = None
        self.diag_model: Path | None = None
        self.feed_meta: tuple = (None, None)
        self.skip_streak = 0
        self.diag_swept = False
        self._ahead = None
        self._ahead_pool = None

    @property
    def feed(self):
        f = getattr(self, "_ahead", None)
        if f is not None and threading.current_thread() is not getattr(self, "_ahead_thread", None):
            futures.wait([f])
        return self._feed

    @feed.setter
    def feed(self, v) -> None:
        self._feed = v

    def new_optimizer(self):
        import torch

        kw = {"fused": True} if self.device.type == "cuda" else {}
        return torch.optim.AdamW(self.params, lr=lr_at(self.cfg, 0, self.decay), betas=BETAS, eps=self.cfg.adam_eps, weight_decay=self.cfg.weight_decay, **kw)

    def lr_now(self) -> float:
        return lr_at(self.cfg, self.step, self.decay) * self.lr_scale

    def _zero_state(self):
        z = self.model.net.zero_state(self.cfg.lanes, self.device)
        return (z.g.float(), z.h.float(), z.n)

    def _opt(self):
        o = tf.Options(compact=True, enemy=False, privileged=False, race_mask=self.cfg.race_mask, race_seed=self.cfg.seed,
                       unknown_seed=self.cfg.seed, known_invalid=dict(self.known_invalid), pinned=self.device.type == "cuda", buffers=3,
                       augment=self.cfg.augment, augment_seed=self.cfg.seed)
        for k, v in self.feed_opt.items():
            setattr(o, k, v)
        return o

    def _open(self, state: dict | None) -> None:
        self._ahead_drop()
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
        if not self.host and (self.buf is None or self.buf.numel() < self.feed.layout.bytes):
            import torch

            self.buf = torch.empty(self.feed.layout.bytes, dtype=torch.uint8, device=self.device)

    def start(self) -> None:
        if self.feed is None:
            self._open(None)

    def _fetch(self) -> Data | None:
        c = self.feed.next()
        return None if c is None else self._data(c)

    def _main(self) -> Data | None:
        self.start()
        if self.held is not None:
            c, self.held = self.held, None
            return self._data(c)
        while True:
            if not self.ended:
                d = self._fetch()
                if d is not None:
                    return d
                self.ended = True
            if self.epochs_cap > 0 and self.epoch + 1 >= self.epochs_cap:
                return None
            self.epoch += 1
            self._open(None)

    def _data(self, c) -> Data:
        d = Data(c, self.device, self.buf, host=self.host)
        if self.host:
            self.hosted.append(d)
        return d

    def release_hosted(self) -> None:
        while self.hosted:
            self.hosted.pop().release()

    def _lookahead(self) -> Data | None:
        self.pos_before = self.feed.position()
        if self.ended:
            return None
        c = self.feed.next()
        if c is None:
            self.ended = True
            return None
        self.held = c
        return Data(c, self.device, prefix=self.reach)

    def _ahead_start(self) -> None:
        if not prefetch_on() or self._ahead is not None or (self.held is None and self.ended):
            return
        if self._ahead_pool is None:
            self._ahead_pool = futures.ThreadPoolExecutor(1, thread_name_prefix="train-ahead")
        self._ahead = self._ahead_pool.submit(self._ahead_rows, self._feed, self.held, self.ended)

    def _ahead_rows(self, feed, held, ended: bool) -> Ahead:
        self._ahead_thread = threading.current_thread()
        if held is not None:
            c, held = held, None
        else:
            c = feed.next()
            if c is None:
                return Ahead(held=None, ended=True)
        pos = feed.position()
        la = None
        if not ended:
            la = feed.next()
            if la is None:
                ended = True
            else:
                held = la
        tally: dict = {}
        rows, raw = self._prep(feed, c.rows, c.bc_label, la.rows if la is not None else None, tally, (c, la))
        return Ahead(held, ended, c, la, pos, rows, raw, tally)

    def _prep(self, feed, main_rows: np.ndarray, bc_label: np.ndarray, la_rows: np.ndarray | None, tally: dict, chunks: tuple | None = None) -> tuple:
        r = self.reach
        extra = la_rows[:, :r] if la_rows is not None else np.zeros((main_rows.shape[0], r), tf.ROW)
        rows = np.concatenate([main_rows, extra], 1)
        items = feed.items
        ahead = la_rows if la_rows is not None else main_rows
        nxt = wt.upcoming(items, self.lanes_of, ahead, 1)
        if la_rows is not None:
            lok = (ahead["flags"] & tf.ROW_VALID) != 0
            nxt = [items[int(i)] for i in np.unique(ahead["item"][lok])] + nxt
        self.cache.want(nxt)
        raw = wt.window_targets(self.cache, self.bins, items, rows, threads=self.cfg.label_threads)
        ok = (rows["flags"] & tf.ROW_VALID) != 0
        self.cache.keep({items[int(i)].key for i in np.unique(rows["item"][ok])} | {it.key for it in nxt})
        tf.tally_rows(tally, feed, main_rows, bc_label, feed.sources)
        if chunks is not None and chunks[0] is not None and chunks[0].compact is not None and host_summary():
            self._host_flipped_map(chunks, rows, raw)
        return rows, raw

    def _host_flipped_map(self, chunks: tuple, rows: np.ndarray, raw: dict) -> None:
        raw[MAP_DONE] = True
        flip = self._flipped(rows)
        if not flip.any():
            return
        main, la = chunks
        t, threads = main.rows.shape[1], self.cfg.label_threads
        got = np.zeros((*rows.shape, self.n_map), np.float32)
        head = flip[:, :t]
        got[:, :t][head] = main.map_summary(head, wmlabel.MAP_BLOCKS, threads)
        if la is not None:
            pick = np.zeros(la.rows.shape, np.bool_)
            pick[:, :rows.shape[1] - t] = flip[:, t:]
            got[:, t:][flip[:, t:]] = la.map_summary(pick, wmlabel.MAP_BLOCKS, threads)
        self._put_flipped(got[flip], flip, raw)

    def _put_flipped(self, values: np.ndarray, flip: np.ndarray, raw: dict) -> None:
        b, w = self.map_bins.bin(values, threads=self.cfg.label_threads)
        raw["self_bin"][flip, -self.n_map:] = b
        raw["self_w"][flip, -self.n_map:] = w

    @staticmethod
    def _flipped(rows: np.ndarray) -> np.ndarray:
        return ((rows["flags"] & tf.ROW_VALID) != 0) & (rows["sym"] != 0)

    def _ahead_drop(self) -> None:
        f, self._ahead = getattr(self, "_ahead", None), None
        if f is not None:
            f.result()

    def _ahead_check(self) -> None:
        f = getattr(self, "_ahead", None)
        if f is not None:
            f.result()

    def _build(self, main: Data, la: Data | None, rows: np.ndarray, raw: dict):
        self._flipped_map(main, la, rows, raw)
        return self._finish_window(make_window(main, la, raw, rows, self.reach, self.device), main, raw)

    def _ahead_window(self):
        f, self._ahead = self._ahead, None
        if f is None:
            return None
        a = f.result()
        self.held, self.ended = a.held, a.ended
        if a.main is None:
            return None
        self.pos_before = a.pos
        main = self._data(a.main)
        la = Data(a.la, self.device, prefix=self.reach) if a.la is not None else None
        merge_tally(self.counters.setdefault("labels", {}), a.tally)
        return self._build(main, la, a.rows, a.raw)

    def _window(self):
        win = self._ahead_window()
        if win is not None:
            return win
        main = self._main()
        if main is None:
            return None
        la = self._lookahead()
        la_rows = self.held.rows if la is not None else None
        rows, raw = self._prep(self.feed, main.rows, main.bc_label, la_rows, self.counters.setdefault("labels", {}),
                               (main.chunk, self.held if la is not None else None))
        return self._build(main, la, rows, raw)

    def _finish_window(self, win, main: Data, raw: dict):
        return win

    def half_updates(self) -> int:
        return max(1, math.ceil(self.per_epoch / 2))

    def keep_due(self) -> str | None:
        return self.keep_due_at(self.step)

    def keep_due_at(self, step: int) -> str | None:
        n = step - self.phase_start
        h = self.half_updates()
        if not self.cfg.keep_half or n <= 0 or n % h:
            return None
        return f"{self.phase}-half{n // h}-{ckpt_name(step)}"

    def extra_log(self, vals: dict) -> dict:
        return {}

    def extra_meta(self) -> dict:
        return {}

    def extra_load(self, meta: dict) -> None:
        pass

    def after_backward(self) -> None:
        pass

    def _flipped_map(self, main: Data, la: Data | None, rows: np.ndarray, raw: dict) -> None:
        import torch

        flip = self._flipped(rows)
        if raw.pop(MAP_DONE, False) or not flip.any():
            return
        seg = self.cfg.segment
        parts = [main.map_summary(a, min(main.steps, a + seg)) for a in range(0, main.steps, seg)]
        if la is not None:
            parts.append(la.map_summary(0, la.steps))
        ms = torch.cat(parts, 1).cpu().numpy()
        full = np.zeros((rows.shape[0], rows.shape[1], self.n_map), np.float32)
        full[:, :ms.shape[1]] = ms
        self._put_flipped(full[flip], flip, raw)

    def _grad_terms(self, win, st, drop) -> dict:
        import torch

        from uranium.model.stage1 import terms_once, window_loss

        m = self.model
        if terms_once():
            return self._terms_once(win, st, drop)
        trunk = [p for p in list(m.net.encoder.parameters()) + list(m.net.core.parameters()) if p.requires_grad]
        cuda = self.device.type == "cuda"
        cpu_rng = torch.get_rng_state()
        dev_rng = torch.cuda.get_rng_state(self.device) if cuda else None
        out, vals, names = {}, {}, None
        k = 0
        while names is None or k < len(names):
            with torch.random.fork_rng(devices=[self.device] if cuda else []):
                torch.set_rng_state(cpu_rng)
                if cuda:
                    torch.cuda.set_rng_state(dev_rng, self.device)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                    res = window_loss(m, win, st, drop, self.weights, self._run_segment(), self.recompute, with_terms=True, cut=self.cfg.g_grad_cut,
                                      clip=self._mem_clip())
                total, terms = res[0], res[3]
                del res
                names = names or list(terms)
                v = terms[names[k]]
                del terms
                vals[names[k]] = float(v.detach())
                self.opt.zero_grad(set_to_none=True)
                if v.requires_grad:
                    (v + 0.0 * total).backward()
                    out[names[k]] = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in trunk if p.grad is not None))
                else:
                    out[names[k]] = 0.0
                del v, total
                self.opt.zero_grad(set_to_none=True)
            k += 1
        return out, vals

    def _terms_once(self, win, st, drop) -> tuple:
        import torch

        from uranium.model import seggraph
        from uranium.model.stage1 import window_terms

        m = self.model
        cuda = self.device.type == "cuda"
        trunk = [p for p in list(m.net.encoder.parameters()) + list(m.net.core.parameters()) if p.requires_grad]

        def run():
            with torch.random.fork_rng(devices=[self.device] if cuda else []), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                return window_terms(m, win, st, drop, self.weights, self._run_segment(), self.cfg.g_grad_cut, self._mem_clip, trunk)

        graphs = seggraph.current(m)
        if graphs is None:
            return run()
        out = graphs.in_pool(run)
        if win.extra is not None:
            win.extra.forget()
        return out

    def _module_names(self) -> list[str]:
        names = {id(p): n for n, p in self.model.named_parameters()}
        return [".".join(names[id(p)].split(".")[:2]) for p in self.params]

    def _update_sizes(self, before: list, lr: float) -> dict:
        acc: dict = {}
        for key, p, b in zip(self._module_names(), self.params, before):
            d = p.detach().float() - b.float()
            a = acc.setdefault(key, [0.0, 0.0, 0])
            a[0] += float(d.pow(2).sum())
            a[1] += float(b.float().pow(2).sum())
            a[2] += p.numel()
        return {k: {"update_over_lr": math.sqrt(a[0]) / lr if lr > 0 else None, "rms_over_lr": math.sqrt(a[0] / a[2]) / lr if lr > 0 else None,
                    "relative": math.sqrt(a[0] / max(a[1], 1e-30)), "params": a[2]} for k, a in sorted(acc.items())}

    def train(self) -> bool:
        import torch

        from uranium.model import seggraph
        from uranium.model.core import State
        from uranium.model.stage1 import SIMNORM, simnorm_sites, terms_once, train_graph, window_forward, window_loss
        from uranium.model.widths import graph_trim

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        made = seggraph.graphs_made()
        t0 = time.perf_counter()
        point = self._point() if self.diag is not None else None
        win = self._window()
        if win is None:
            return False
        t1 = time.perf_counter()
        m = self.model
        m.train()
        drop = (torch.rand(self.cfg.lanes, self.cfg.steps, generator=self.drop_gen) < m.wm.cfg.detail_drop).to(self.device)
        self._ahead_start()
        g, h, n = self.state
        st = State(g, h, h.new_empty(0), h.new_empty(0), n)
        every = self.cfg.grad_terms_every
        check = every > 0 and (self.step == 0 or (self.step + 1) % every == 0)
        if check and self.device.type == "cuda" and train_graph() == "on" and not terms_once():
            self.opt.zero_grad(set_to_none=True)
            seggraph.release(m)
        gt, gv = self._grad_terms(win, st, drop) if check else (None, None)
        sizes = None
        amp = torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")
        backward = None
        clip = self._mem_clip()
        with amp:
            if self.recompute and train_graph() != "off":
                loss, parts, out, backward = window_forward(m, win, st, drop, self.weights, self._run_segment(), self.cfg.g_grad_cut, clip)
            else:
                loss, parts, out = window_loss(m, win, st, drop, self.weights, self.cfg.segment, self.recompute, cut=self.cfg.g_grad_cut, clip=clip)
        late = loss is None
        if late:
            self.opt.zero_grad(set_to_none=True)
            loss, parts = backward()
        sn = parts.pop(SIMNORM, None)
        vals = {k: float(v) for k, v in parts.items()}
        finite = math.isfinite(float(loss.detach())) and all(math.isfinite(v) for v in vals.values())
        lr = self.lr_now()
        norm = float("nan")
        skipped = not finite
        if late and skipped:
            clip = self._mem_clip()
        if finite:
            if not late:
                self.opt.zero_grad(set_to_none=True)
                if backward is None:
                    loss.backward()
                else:
                    backward()
            self.after_backward()
            norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.cfg.grad_clip))
            skipped = skip_norm(norm)
            if skipped:
                self.counters["skipped_norm"] = self.counters.get("skipped_norm", 0) + 1
            else:
                for grp in self.opt.param_groups:
                    grp["lr"] = lr
                before = [p.detach().clone() for p in self.params] if check else None
                self.opt.step()
                self.diag_model = None
                if before is not None:
                    sizes = self._update_sizes(before, lr)
                    del before
                m.wm.ema.update(m.net.encoder, m.wm.cfg.ema_tau)
        if skipped:
            self.counters["skipped"] += 1
        self.skip_streak = self.skip_streak + 1 if skipped else 0
        g2, h2, n2 = out.g.detach().float(), out.h.detach().float(), out.n.detach()
        bad = ~(torch.isfinite(g2).all(1) & torch.isfinite(h2).flatten(1).all(1))
        resets = int(bad.sum())
        if resets:
            self.counters["lane_resets"] += resets
            z = self._zero_state()
            g2 = torch.where(bad[:, None], z[0], g2)
            h2 = torch.where(bad[:, None, None, None], z[1], h2)
            n2 = torch.where(bad, z[2], n2)
        self.state = (g2, h2, n2)
        self.step += 1
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.release_hosted()
        t2 = time.perf_counter()
        self.counters["loss"].append(float(loss.detach()) if finite else None)
        self.last = {"update": self.step, "epoch": self.epoch, "loss": float(loss.detach()), "wm": vals.get("wm"), "belief": vals.get("belief"),
                     "recon": vals.get("recon"), "lr": lr, "grad_norm": norm, "skipped": skipped, "data_s": t1 - t0, "update_s": t2 - t0}
        self.last["lane_resets"] = resets
        if clip is not None:
            self.last["mem_clip"] = clip.stats()
        if sn is not None:
            self.last["simnorm"] = simnorm_log(sn, simnorm_sites(m.wm))
        self.last.update(self.extra_log(vals))
        if gt is not None:
            nz = [v for v in gt.values() if v > 0]
            ratio = max(nz) / min(nz) if nz else 0.0
            self.last["grad_terms"] = gt
            self.last["grad_term_loss"] = gv
            self.last["grad_ratio"] = ratio
            self.last["grad_ratio_over_10"] = ratio > GRAD_RATIO
            self.counters["grad_terms"].append({"update": self.step, **gt})
        if sizes is not None:
            self.last["update_over_lr"] = sizes
        if self.device.type == "cuda":
            self.last["max_alloc_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
            self.last["max_reserved_gib"] = torch.cuda.max_memory_reserved(self.device) / 2**30
        trimmed = seggraph.trim(self.device, made, m.wm.ema.widths.take())
        if trimmed is not None:
            self.last["graph_trim"] = trimmed
        if graph_trim() and self.device.type == "cuda":
            self.last["end_alloc_gib"] = torch.cuda.memory_allocated(self.device) / 2**30
        if self.skip_streak:
            self.last["skip_streak"] = self.skip_streak
            if self.skip_streak % SKIP_WARN == 0:
                from uranium.storage.config import elog

                elog(f"[train] WARNING: {self.skip_streak} updates in a row skipped (update {self.step}, grad_norm {norm:.4g}) (041-R3)")
        if skipped and point is not None:
            self.last["diag"] = self._dump(point, self.last)
        return True

    def _diag_room(self, shared: bool, lanes: int) -> str | None:
        have = [p for p in self.diag.glob("skip-*") if not p.name.endswith(".part")] if self.diag.is_dir() else []
        if len(have) >= DIAG_MAX:
            return f"{len(have)} saved already, cap {DIAG_MAX}"
        root = self.diag
        while not root.exists() and root.parent != root:
            root = root.parent
        model = sum(t.numel() * t.element_size() for t in self.model.state_dict().values())
        opt = 2 * sum(p.numel() * p.element_size() for p in self.params)
        need = (0 if shared else model) + lanes + DIAG_RESERVE * (model + opt)
        free = shutil.disk_usage(root).free
        if free < need:
            return f"{free / 2**30:.1f} GiB free on {root}, keeping {need / 2**30:.1f} GiB for this save and {DIAG_RESERVE} checkpoints"
        return None

    def _diag_sweep(self) -> None:
        self.diag_swept = True
        try:
            old = [p for p in self.diag.iterdir() if p.is_dir() and DIAG_PART.fullmatch(p.name)] if self.diag.is_dir() else []
            for p in old:
                shutil.rmtree(p)
        except OSError as e:
            from uranium.storage.config import elog

            elog(f"[train] WARNING: could not clear unfinished diagnostic folders in {self.diag} ({e}) (041-R3)")

    def _point(self) -> dict:
        if not self.diag_swept:
            self._diag_sweep()
        self.start()
        if self.feed_meta[0] is not self.feed:
            self.feed_meta = (self.feed, self.feed.state())
        fs = dict(self.feed_meta[1])
        fs["pos"] = list(self.pos_before) if self.pos_before is not None else self.feed.position()
        return {"step": self.step, "epoch": self.epoch, "ended": self.ended and self.held is None, "feed": fs, "lanes": tuple(x.clone() for x in self.state),
                "drop_gen": self.drop_gen.get_state(), "rng": ckpt.rng_state()}

    def _dump(self, point: dict, last: dict) -> str | None:
        from safetensors.torch import save_file

        from uranium.storage.config import elog

        d = self.diag / f"skip-{point['step'] + 1:08d}"
        part = d.with_name(d.name + ".part")
        src = self.diag_model if self.diag_model is not None and self.diag_model.is_file() else None
        lanes = sum(t.numel() * t.element_size() for t in point["lanes"])
        try:
            why = self._diag_room(src is not None, lanes)
            if why is not None:
                elog(f"[train] WARNING: skipped update {point['step'] + 1}: no diagnostic save ({why}); training goes on (041-R3)")
                return None
            shutil.rmtree(part, ignore_errors=True)
            part.mkdir(parents=True)
            if src is not None:
                try:
                    os.link(src, part / MODEL)
                except OSError:
                    why = self._diag_room(False, lanes)
                    if why is not None:
                        elog(f"[train] WARNING: skipped update {point['step'] + 1}: no diagnostic save ({why}); training goes on (041-R3)")
                        shutil.rmtree(part, ignore_errors=True)
                        return None
                    shutil.copyfile(src, part / MODEL)
            else:
                save_model(self.model, part / MODEL)
            g, h, n = point["lanes"]
            save_file({"g": g.detach().cpu().contiguous(), "h": h.detach().cpu().contiguous(), "n": n.detach().cpu().contiguous()}, str(part / LANES))
            invalid = {**self.known_invalid, **(self.feed.known_invalid() if self.feed is not None else {})}
            meta = self._meta(point["feed"], point["step"], point["epoch"], point["ended"], invalid, None, point["drop_gen"], point["rng"])
            meta["diag"] = {"update": point["step"] + 1, "weights": "before the skipped update; no optimizer state", "counters": "after the skipped update",
                            "from": src.parent.name if src is not None else None, "log": last}
            (part / BINS).write_text(json.dumps(self.bins.to_dict()), encoding="utf-8")
            (part / STATE).write_text(json.dumps(meta, sort_keys=True, default=float), encoding="utf-8")
            if d.exists():
                shutil.rmtree(d)
            part.rename(d)
        except Exception as e:
            elog(f"[train] WARNING: skipped update {point['step'] + 1}: diagnostic save to {d} failed ({e}); training goes on (041-R3)")
            shutil.rmtree(part, ignore_errors=True)
            self.diag_model = None
            return None
        self.diag_model = d / MODEL
        return d.name

    def _meta(self, fs: dict, step: int, epoch: int, ended: bool, invalid: dict, groups, drop_state, rng: dict) -> dict:
        return {"version": VERSION, "step": step, "epoch": epoch, "ended": ended, "feed": fs,
                "counters": self.counters, "known_invalid": [[k[0], int(k[1]), bool(v)] for k, v in sorted(invalid.items())],
                "fingerprint": self.fp, "train": asdict(self.cfg), "net": self.net_sizes, "net_config": self.model.net.cfg.to_dict(),
                "feature_schema": feat.SCHEMA_VERSION, "action_schema": feat.ACTION_SCHEMA_VERSION, "bins_source": self.bins.source,
                "precision": "bf16-mixed" if self.device.type == "cuda" else "f32", "recompute": self._recompute_meta(),
                "optimizer_groups": groups, "drop_gen": rng_json(drop_state), "rng": rng_to_json(rng),
                **model_meta(self.model, self.belief_kw), "bins_sha256": bins_digest(self.bins), "kernels": self.kernels,
                **({"exclude": self.exclude} if self.exclude else {}), **self.extra_meta()}

    def save(self, d: Path) -> None:
        from safetensors.torch import save_file

        d = Path(d)
        self._ahead_check()
        self.start()
        self.known_invalid.update(self.feed.known_invalid())
        g, h, n = self.state
        save_model(self.model, d / MODEL)
        groups = save_optimizer(self.opt, self.model, d / OPTIM)
        save_file({"g": g.detach().cpu().contiguous(), "h": h.detach().cpu().contiguous(), "n": n.detach().cpu().contiguous()}, str(d / LANES))
        fs = self.feed.state()
        if self.pos_before is not None:
            fs["pos"] = list(self.pos_before)
        meta = self._meta(fs, self.step, self.epoch, self.ended and self.held is None, self.known_invalid, groups, self.drop_gen.get_state(), ckpt.rng_state())
        (d / BINS).write_text(json.dumps(self.bins.to_dict()), encoding="utf-8")
        (d / STATE).write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
        if self.on_save is not None:
            self.on_save(self)

    def _mem_clip(self):
        from uranium.model.stage1 import MemClip

        return MemClip(self.cfg.mem_grad_clip) if self.cfg.mem_grad_clip > 0 else None

    def _run_segment(self) -> int:
        from uranium.model.stage1 import train_graph, train_segment

        if self.recompute and train_graph() != "off":
            return train_segment(self.cfg.segment)
        return self.cfg.segment

    def _layout(self) -> tuple:
        return (self._run_segment() if self.recompute else None, env_choice(PAD_ENTITIES, PAD_UNITS, "off"))

    def _recompute_meta(self) -> str:
        from uranium.model.stage1 import train_graph, train_segment

        if not self.recompute:
            return "none"
        mode = train_graph()
        if mode == "off":
            return f"segment {self.cfg.segment}"
        path = "graph" if mode == "on" and self.device.type == "cuda" else "manual"
        return f"segment {train_segment(self.cfg.segment)} ({path}, config {self.cfg.segment})"

    def load(self, d: Path) -> None:
        from safetensors.torch import load_file

        d = Path(d)
        meta = json.loads((d / STATE).read_text(encoding="utf-8"))
        if meta.get("version") != VERSION:
            raise RuntimeError(f"{d / STATE}: checkpoint version {meta.get('version')}")
        have = (meta.get("feature_schema"), meta.get("action_schema"))
        if have != (feat.SCHEMA_VERSION, feat.ACTION_SCHEMA_VERSION):
            raise RuntimeError(f"{d / STATE}: feature/action schema {have}, this code has {(feat.SCHEMA_VERSION, feat.ACTION_SCHEMA_VERSION)} (032-R6)")
        saved_eps = meta.get("train", {}).get("adam_eps")
        if saved_eps != self.cfg.adam_eps:
            raise RuntimeError(f"{d / STATE}: Adam eps {saved_eps} in the checkpoint, this run {self.cfg.adam_eps}: resume refused (041-R40)")
        if meta["fingerprint"] != self.fp:
            raise RuntimeError(f"{d / STATE}: config or bin table differs from the checkpoint (041-R40): resume refused")
        cur = json.loads(json.dumps(model_meta(self.model, self.belief_kw), sort_keys=True))
        for k in ("wm_config", "belief_config"):
            if meta.get(k) != cur[k]:
                raise RuntimeError(f"{d / STATE}: {k} differs from this model (041-R40): resume refused")
        saved, now = saved_layout(meta), self._layout()
        if saved != now:
            raise RuntimeError(f"{d / STATE}: recompute segment and entity padding {saved}, this run {now}; set the same "
                               f"URANIUM_TRAIN_GRAPH_SEGMENT and {PAD_ENTITIES} to resume (041-R40, 041-R17)")
        load_model(self.model, d / MODEL)
        load_optimizer(self.opt, self.model, d / OPTIM, meta["optimizer_groups"])
        ln = load_file(str(d / LANES))
        self.state = (ln["g"].to(self.device), ln["h"].to(self.device), ln["n"].to(self.device))
        self.drop_gen.set_state(rng_tensor(meta["drop_gen"]))
        self.step, self.epoch, self.counters = int(meta["step"]), int(meta["epoch"]), meta["counters"]
        self.known_invalid = {(h, p): bool(v) for h, p, v in meta["known_invalid"]}
        self.extra_load(meta)
        if self.feed is not None:
            self.feed.close()
            self.feed = None
        self.held = None
        self._open(meta["feed"])
        self.ended = bool(meta.get("ended", False))
        self.pos_before = None
        ckpt.set_rng_state(rng_from_json(meta["rng"]))
        self.diag_model = None

    def close(self) -> None:
        try:
            self._ahead_drop()
        finally:
            self._close()

    def _close(self) -> None:
        if self._ahead_pool is not None:
            self._ahead_pool.shutdown()
            self._ahead_pool = None
        if self.device.type == "cuda":
            import torch

            torch.cuda.synchronize()
        self.release_hosted()
        self.held = None
        if self.feed is not None:
            self.feed.close()
            self.feed = None
        self.cache.close()
        self.ctx.close()


def simnorm_log(sums, sites: list[str]) -> dict:
    from uranium.model.layers import simnorm_summary

    rows = sums.detach().float().cpu().tolist()
    return {s: {k: None if v is None else float(f"{v:.6g}") for k, v in simnorm_summary(r).items()} for s, r in zip(sites, rows)}


def _param_names(opt, model) -> list[str]:
    names = {id(p): n for n, p in model.named_parameters()}
    out = [names[id(p)] for grp in opt.param_groups for p in grp["params"]]
    if len(set(out)) != len(out):
        raise ValueError("optimizer holds a parameter twice")
    return out


def write_tensors(tensors: dict, path: Path) -> None:
    import torch
    from safetensors.torch import save

    kinds = sorted({t.dtype for t in tensors.values()}, key=str)
    probe = save({str(d): torch.zeros(1, dtype=d) for d in kinds})
    head = json.loads(probe[8:8 + int.from_bytes(probe[:8], "little")])
    rank = {d: head[str(d)]["data_offsets"][0] for d in kinds}
    names = sorted(tensors, key=lambda k: (rank[tensors[k].dtype], k))
    out, at = {}, 0
    for k in names:
        t = tensors[k]
        n = t.numel() * t.element_size()
        out[k] = {"dtype": head[str(t.dtype)]["dtype"], "shape": list(t.shape), "data_offsets": [at, at + n]}
        at += n
    text = json.dumps(out, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 8)
    held = 0
    with open(path, "wb") as f:
        f.write(len(text).to_bytes(8, "little") + text)
        for k in names:
            t = tensors[k].detach().cpu().contiguous().reshape(-1)
            if t.numel():
                f.write(t.view(torch.uint8).numpy())
            held += t.numel() * t.element_size()
            if held >= SAVE_FLUSH:
                f.flush()
                os.fsync(f.fileno())
                held = 0


def save_optimizer(opt, model, path: Path) -> list[dict]:
    import torch

    names = _param_names(opt, model)
    sd = opt.state_dict()
    flat = {}
    for i, st in sd["state"].items():
        for k, v in st.items():
            if not isinstance(v, torch.Tensor):
                raise TypeError(f"optimizer state {names[i]}.{k} is not a tensor")
            flat[f"{names[i]}.{k}"] = v
    write_tensors(flat, path)
    groups = []
    for grp in sd["param_groups"]:
        g = {k: v for k, v in grp.items() if k != "params"}
        g["params"] = [names[i] for i in grp["params"]]
        groups.append(g)
    return groups


def load_optimizer(opt, model, path: Path, groups: list[dict]) -> None:
    from safetensors.torch import load_file

    names = _param_names(opt, model)
    if [n for g in groups for n in g["params"]] != names:
        raise RuntimeError(f"{path}: optimizer parameters differ from the model (041-R40)")
    flat = load_file(str(path))
    idx = {n: i for i, n in enumerate(names)}
    state: dict = {}
    for key, v in flat.items():
        n, k = key.rsplit(".", 1)
        state.setdefault(idx[n], {})[k] = v
    pg = [{**{k: (tuple(v) if k == "betas" else v) for k, v in g.items() if k != "params"}, "params": [idx[n] for n in g["params"]]} for g in groups]
    opt.load_state_dict({"state": state, "param_groups": pg})


def rng_json(t) -> list[int]:
    return t.cpu().tolist()


def rng_tensor(v: list[int]):
    import torch

    return torch.tensor(v, dtype=torch.uint8)


def rng_to_json(s: dict) -> dict:
    py = s["python"]
    np_name, np_keys, np_pos, np_gauss, np_cached = s["numpy"]
    out = {"python": [py[0], list(py[1]), py[2]], "numpy": [np_name, np_keys.tolist(), int(np_pos), int(np_gauss), float(np_cached)],
           "torch": rng_json(s["torch"])}
    if "cuda" in s:
        out["cuda"] = [rng_json(x) for x in s["cuda"]]
    return out


def rng_from_json(s: dict) -> dict:
    py = s["python"]
    nm = s["numpy"]
    out = {"python": (py[0], tuple(py[1]), py[2]), "numpy": (nm[0], np.array(nm[1], np.uint32), nm[2], nm[3], nm[4]), "torch": rng_tensor(s["torch"])}
    if "cuda" in s:
        out["cuda"] = [rng_tensor(x) for x in s["cuda"]]
    return out


def bins_digest(bins: wt.Bins) -> str:
    return hashlib.sha256(json.dumps(bins.to_dict(), sort_keys=True).encode()).hexdigest()


def alloc_default(environ=None) -> str:
    environ = os.environ if environ is None else environ
    return environ.setdefault(ALLOC_CONF, ALLOC_DEFAULT)


def train_defaults(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    return {k: environ.setdefault(k, v) for k, v in CUDA_TRAIN_DEFAULTS.items()}


def stage1_defaults(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    want = {**STAGE1_CUDA_DEFAULTS, **{k: environ[k] for k in STAGE1_CUDA_DEFAULTS if k in environ}}
    state = want["URANIUM_TRAIN_STATE_FORWARD"] == "on"
    dense = want["URANIUM_TRAIN_WGRAD_BATCH"] == "on" or want["URANIUM_TRAIN_WGRAD_SEGMENTS"] not in ("", "off")
    ready = {"URANIUM_TRAIN_KEEP_LINEAR": state and dense, "URANIUM_TRAIN_BELIEF_BATCH": state and want["URANIUM_BELIEF_LOOP"] == "fused"}
    return {k: environ.setdefault(k, v if ready.get(k, True) else "off") for k, v in STAGE1_CUDA_DEFAULTS.items()}


def batch_default_fits(net_sizes: dict | None, environ=None) -> bool:
    from uranium.kernels.belief import config_fits
    from uranium.model.belief import BELIEF_BATCH, BeliefConfig
    from uranium.model.config import new_net_config

    environ = os.environ if environ is None else environ
    fits = config_fits(BeliefConfig.from_net(new_net_config(net_sizes)))
    if not fits:
        environ[BELIEF_BATCH] = "off"
    return fits


def stage2_defaults(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    return {k: environ.setdefault(k, v) for k, v in STAGE2_CUDA_DEFAULTS.items()}


def model_meta(model, belief_kw: dict | None = None) -> dict:
    d, blocks = model.belief.cfg.dims()

    def count(m) -> int:
        return sum(p.numel() for p in m.parameters())

    return {"wm_config": asdict(model.wm.cfg), "belief_config": dict(belief_kw or {}),
            "model_sizes": {"self_bins": model.wm.self_layout.width, "priv_bins": model.wm.priv_layout.width, "net": count(model.net),
                            "world_model": count(model.wm) - count(model.wm.ema), "belief": count(model.belief), "ema_encoder": count(model.wm.ema),
                            "belief_shape": {"d": d, "blocks": blocks, "tokens_n": model.belief.n_tok}}}


def save_model(model, path: Path) -> None:
    write_tensors(model.state_dict(), path)


def load_model(model, path: Path) -> None:
    from safetensors.torch import load_file

    from uranium.model.layers import load_state

    load_state(model, load_file(str(path)), path)


def train_items(folders: list[Path], shared_root: Path, subset: frozenset[str] | None = None) -> list:
    from uranium.shard import INDEX, split

    bad = []
    for d in folders:
        try:
            (Path(d) / INDEX).stat()
        except OSError as e:
            bad.append(f"{d} ({type(e).__name__}: {e.strerror})")
    if bad:
        raise FileNotFoundError(f"{len(bad)} data folders without a readable {INDEX}, not started (041-R13): {'; '.join(bad)}")
    rules = split.load_rules(shared_root)
    out = [it for it in ld.catalog(folders) if split.share(it.meta, rules) == split.TRAIN]
    if subset is None:
        return out
    out = [it for it in out if split.unit_of(it.meta) in subset]
    missing = len(subset - {split.unit_of(it.meta) for it in out})
    if missing:
        raise ValueError(f"{missing} subset units are not train-share games in the data folders (K203: fixed subset of the train share)")
    return out


def subset_path(c: DataCfg, shared_root: Path) -> Path | None:
    if not c.subset:
        return None
    p = Path(c.subset)
    return p if p.is_absolute() else Path(shared_root) / p


def read_subset(c: DataCfg, shared_root: Path) -> frozenset[str] | None:
    from uranium.shard.hashlist import read_hash_list

    p = subset_path(c, shared_root)
    return None if p is None else read_hash_list(p)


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


class MissingMaps(NamedTuple):
    games: int
    head: str
    names: list[str]


def missing_precompute(items: list, pre_of) -> MissingMaps | None:
    from uranium import maps

    if not items:
        return None
    d = maps.maps_dir()
    if d is None:
        return MissingMaps(len({it.key[0] for it in items}), f"{maps.MAPS_DIR_KEY} is not set: every map of the games must have its precompute (031)", [])
    bad: dict = {}
    good = set()
    games = set()
    for it in items:
        h = str(it.meta["map_hash"])
        if h not in good and h not in bad:
            try:
                why = None if pre_of(it.meta) is not None else "no readable precompute"
            except Exception as e:
                why = f"{type(e).__name__}: {e}"
            if why:
                bad[h] = f"{it.meta.get('map_title') or it.meta['game_info']['map_name']} ({h}: {why})"
            else:
                good.add(h)
        if h in bad:
            games.add(it.key[0])
    if not bad:
        return None
    return MissingMaps(len(games), f"{len(bad)} of {len(good) + len(bad)} maps of the games ({len(games)} games) have no map precompute in {d} (031)", list(bad.values()))


def refusal(missing: MissingMaps) -> str:
    _, head, names = missing
    return head + (": " + "; ".join(names[:SHOW_MAPS]) if names else "") + (" ..." if len(names) > SHOW_MAPS else "")


def start_check(tag: str, c, items: list, pre_of, dagger: dict | None = None):
    from uranium.storage.config import elog

    left = [it for its in (items, *(dagger or {}).values()) for it in its]

    def check(fresh: bool) -> str | None:
        missing = None if c.exclude else missing_precompute(left, pre_of)
        if missing is None:
            return None
        _, head, names = missing
        if not names:
            return refusal(missing)
        if fresh:
            return refusal(missing) + "; list those games in [data] exclude or add the precompute"
        elog(f"[{tag}] WARNING: {head}; resumed without a [data] exclude list, so it goes on: " + "; ".join(names))
        return None

    return check


def exclude_games(tag: str, c, shared_root: Path, items: list, pre_of, dagger: dict | None = None) -> tuple[list, dict, str]:
    from uranium.shard import split
    from uranium.storage.config import elog

    dagger = dagger or {}
    units = read_subset(DataCfg(subset=c.exclude), shared_root)
    if units is None:
        return items, dagger, ""

    def keep(its: list) -> list:
        return [it for it in its if split.unit_of(it.meta) not in units]

    kept, rounds = keep(items), {k: keep(v) for k, v in dagger.items()}
    before = [it.key for its in (items, *dagger.values()) for it in its]
    left = [it for its in (kept, *rounds.values()) for it in its]
    games = len({k[0] for k in before} - {it.key[0] for it in left})
    elog(f"[{tag}] exclude {c.exclude}: {games} games ({len(before) - len(left)} views) left out, {len(units)} units listed")
    missing = missing_precompute(left, pre_of)
    if missing is not None:
        raise ValueError(refusal(missing))
    return kept, rounds, subset_digest(units)


def label_line(tr) -> dict:
    by = tr.counters.get("labels", {})
    return {"checkpoint": tr.step, "labels": tf.tally_total(by), "labels_by_source": by}


def label_logger(tag: str, log: Path | None):
    from uranium.storage.config import elog

    def on_save(tr) -> None:
        line = json.dumps(label_line(tr), sort_keys=True)
        elog(f"[{tag}] {line}")
        if log:
            with open(log, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    return on_save


CURVE_KEYS = ("loss", "wm", "belief", "recon", "bc", "imagine", "critic")


def read_curve(path: Path) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def compare_curves(base: list[dict], cand: list[dict], noise: list[dict] | None = None, updates: int = 30) -> dict:
    base, cand = [r for r in base if "checkpoint" not in r], [r for r in cand if "checkpoint" not in r]
    noise = None if noise is None else [r for r in noise if "checkpoint" not in r]
    n = min(updates, len(base), len(cand), len(noise) if noise is not None else updates)
    if n < updates:
        raise ValueError(f"curves have {n} updates, need {updates} (032-R19 ⑤)")
    rows = base[:n] + cand[:n] + (noise[:n] if noise is not None else [])
    keys = [k for k in CURVE_KEYS if all(r.get(k) is not None for r in rows)]
    out = {"updates": n, "keys": keys}
    for k in keys:
        d = [abs(cand[i][k] - base[i][k]) for i in range(n)]
        row = {"max_diff": max(d), "mean_diff": sum(d) / n}
        if noise is not None:
            z = [abs(noise[i][k] - base[i][k]) for i in range(n)]
            row["noise_max"] = max(z)
            row["noise_mean"] = sum(z) / n
            row["within"] = row["mean_diff"] <= row["noise_mean"]
        out[k] = row
    if noise is not None:
        out["within"] = all(out[k]["within"] for k in keys)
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


def check_report(log: list[dict], other: list[dict] | None = None) -> dict:
    out: dict = {"grad_terms": [], "update_over_lr": [], "threshold": GRAD_RATIO}
    for row in log:
        if "grad_terms" in row:
            gt = row["grad_terms"]
            nz = {k: v for k, v in gt.items() if v > 0}
            hi, lo = (max(nz, key=nz.get), min(nz, key=nz.get)) if nz else (None, None)
            ratio = nz[hi] / nz[lo] if nz else 0.0
            out["grad_terms"].append({"update": row["update"], "norm": gt, "loss": row.get("grad_term_loss"), "largest": hi, "smallest": lo,
                                      "ratio": ratio, "over": ratio > GRAD_RATIO,
                                      "over_pairs": sorted(f"{a}/{b}" for a in nz for b in nz if nz[a] / nz[b] > GRAD_RATIO)})
        if "update_over_lr" in row:
            m = row["update_over_lr"]
            rms = sorted(v["rms_over_lr"] for v in m.values() if v["rms_over_lr"])
            med = rms[len(rms) // 2] if rms else 0.0
            out["update_over_lr"].append({"update": row["update"], "lr": row.get("lr"), "median_rms_over_lr": med,
                                          "modules": {k: {**v, "over_median": v["rms_over_lr"] / med if med > 0 and v["rms_over_lr"] is not None else None}
                                                      for k, v in m.items()}})
    if other is not None:
        ra = {r["update"]: r for r in log if "update" in r}
        rb = {r["update"]: r for r in other if "update" in r}
        common = sorted(set(ra) & set(rb))
        seeds = {"updates": len(common)}
        for k in CURVE_KEYS:
            both = [u for u in common if ra[u].get(k) is not None and rb[u].get(k) is not None]
            a = [ra[u][k] for u in both]
            b = [rb[u][k] for u in both]
            m = len(both)
            if m == 0:
                continue
            d = [abs(a[i] - b[i]) for i in range(m)]
            mean = sum(a[:m] + b[:m]) / (2 * m)

            def jitter(x):
                s = [x[i + 1] - x[i] for i in range(len(x) - 1)]
                if not s:
                    return 0.0
                mu = sum(s) / len(s)
                return math.sqrt(sum((v - mu) ** 2 for v in s) / len(s))

            seeds[k] = {"mean_diff": sum(d) / m, "max_diff": max(d), "mean_diff_rel": sum(d) / m / abs(mean) if mean else 0.0,
                        "step_jitter": [jitter(a[:m]), jitter(b[:m])], "last": [a[m - 1], b[m - 1]]}
        out["seeds"] = seeds
    return out


def check_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium train-check",
                                description="first short run checks: per-term gradient size (K254), two-seed loss spread (D13), update size / lr per module (D14)")
    p.add_argument("log", type=Path, help="--log JSON lines of a training run")
    p.add_argument("--seed2", type=Path, default=None, help="--log of the same config with another seed")
    p.add_argument("--out", type=Path, default=None, help="write the report JSON here")
    a = p.parse_args(argv)
    res = check_report(read_curve(a.log), read_curve(a.seed2) if a.seed2 else None)
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium train", description=__doc__)
    p.add_argument("--run", required=True, help="run id (checkpoints/<run> on the shared drive, 061)")
    p.add_argument("--config", type=Path, required=True, help="TOML: [train], [data], [net]")
    p.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--total", type=int, default=None, help="updates to train (default [train] total; 0 = until the epochs end)")
    p.add_argument("--bins", type=Path, default=None, help="bin table: TOML (default tables/wm_bins.toml, 035 §2.1) or a checkpoint bins.json")
    p.add_argument("--provisional", action="store_true", help="smoke runs and tests only: use the provisional rule bin table (K463)")
    p.add_argument("--take-over", action="store_true", help="take the run lock from another PC (061-R5)")
    p.add_argument("--data-root", type=Path, default=None, help="shared root holding the shards and split lists (default URANIUM_SHARED_DIR)")
    p.add_argument("--log", type=Path, default=None, help="append one JSON line per update (loss curve for 032-R19 comparisons)")
    a = p.parse_args(argv)
    batch_given = "URANIUM_TRAIN_BELIEF_BATCH" in os.environ
    if a.backend == "cuda":
        alloc_default()
        train_defaults()
        stage1_defaults()
    import torch

    from uranium.device import configure
    from uranium.storage import stop
    from uranium.storage.config import StorageConfig, elog
    from uranium.storage.lock import NO_TAKE_OVER, TakeOver
    from uranium.storage.session import TrainSession

    cfg, data, net_sizes = load_config(a.config)
    if a.backend == "cuda" and not batch_given and not batch_default_fits(net_sizes):
        elog("[train] belief shape outside the belief_loop kernel: URANIUM_TRAIN_BELIEF_BATCH default off (032-R19)")
    total = cfg.total if a.total is None else a.total
    sc = StorageConfig.from_env()
    bins = None
    if a.bins is not None and a.bins.suffix == ".json":
        bins = wt.Bins.from_dict(json.loads(a.bins.read_text(encoding="utf-8")))
    elif a.bins is not None or not a.provisional:
        try:
            bins = wt.table_bins(a.bins)
        except FileNotFoundError as e:
            elog(f"[train] no bin table {e.filename}: give --bins (035 §2.1), or --provisional for smoke runs only (K463)")
            return 2
    if bins is None:
        elog("[train] WARNING: provisional bin table, smoke run only (K463)")
    configure(a.backend)
    root = a.data_root or sc.shared
    units = read_subset(data, root)
    items = train_items(data_folders(data, root), root, units)
    elog(f"[train] {len(items)} train-share games from {data.root}{f' (subset {data.subset})' if data.subset else ''}")
    pre_of = map_pre_of()
    items, _, exclude = exclude_games("train", data, root, items, pre_of)
    stop.install_stop_handler("train")
    tr = Trainer(cfg, items, torch.device(a.backend), net_sizes=net_sizes, bins=bins, pre_of=pre_of, provisional=a.provisional,
                 subset=subset_digest(units), exclude=exclude)
    inner = tr.train

    def logged() -> bool:
        ok = inner()
        if ok and tr.step % LOG_EVERY == 0:
            line = json.dumps({k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in tr.last.items()})
            elog("[train] " + line)
            if a.log:
                with open(a.log, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        return ok

    tr.train = logged
    tr.on_save = label_logger("train", a.log)
    tr.diag = sc.cache / DIAG / a.run
    big = total if total > 0 else 1 << 62
    s = TrainSession(sc, a.run, big, cfg.checkpoint_every, cfg.checkpoint_minutes,
                     {"backend": a.backend, "precision": "bf16-mixed" if a.backend == "cuda" else "f32", "bins": tr.bins.source, "kernels": tr.kernels},
                     take=TakeOver.force() if a.take_over else NO_TAKE_OVER, tag="train", start_check=start_check("train", data, items, pre_of))
    try:
        return s.train(tr)
    finally:
        tr.close()


if __name__ == "__main__":
    from uranium import env

    env.load()
    env.apply_malloc()
    env.apply_malloc_arenas()
    sys.exit(main())
