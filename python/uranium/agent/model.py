import hashlib
import json
import os
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field, fields
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import torch

from uranium import decisions, feat, maps, proto
from uranium.agent.batch import TORCH, FeatBatch
from uranium.agent.batch import fields as batch_fields
from uranium.agent.policies import act_msg
from uranium.agent.server import Frame, Game, Result, lobby_races
from uranium.env import env_choice
from uranium.kernels import core as core_kernel
from uranium.kernels import bypass, pack, small, spatial
from uranium.model.batch import ObsBatch
from uranium.model.config import UraniumNetConfig
from uranium.model.core import State
from uranium.model.encoder import Encoded
from uranium.model.layers import load_state, no_simnorm_norm
from uranium.model.net import UraniumNet
from uranium.step import STEP_FRAMES

MODEL_FILE = "model.safetensors"
META_FILES = ("train_state.json", "meta.json")
NET_PREFIX = "net."
SAMPLES = {"stochastic": 1.0, "argmax": 0.0}
DEFAULT_SAMPLE = "stochastic"
GRAPH_MODES = ("off", "on")
GRAPH_KEY = "URANIUM_INFER_GRAPH"
GRAPH_MAX_KEY = "URANIUM_INFER_GRAPH_MAX_BATCH"
GRAPH_SHARE_KEY = "URANIUM_INFER_GRAPH_SHARE"
ENTITY_PAD = 64
PARTS_MAX = 16
ACT_MS_WINDOW = 10_000
STICKY_TEXT = ("illegal memory access", "Sticky error")
HEADS = ("action", "queued", "selected", "target_unit", "target_loc")


class CheckpointError(RuntimeError):
    pass


class WrongModel(RuntimeError):
    rejected = True


@dataclass
class Weights:
    name: str
    dir: Path
    version: str
    sha256: str
    cfg: UraniumNetConfig
    state: dict


def relative_name(ckpt: str) -> str:
    text = str(ckpt).replace("\\", "/")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        raise CheckpointError(f"{ckpt!r}: give the checkpoint relative to the shared drive root (061-R11)")
    parts = [x for x in PurePosixPath(text).parts if x != "."]
    if not parts or ".." in parts:
        raise CheckpointError(f"{ckpt!r}: a checkpoint path under the shared drive root, without '..' (061-R11)")
    return "/".join(parts)


def _storage():
    if not os.environ.get("URANIUM_SHARED_DIR"):
        return None
    from uranium.storage.config import StorageConfig

    return StorageConfig.from_env()


def canonical_name(ckpt: str, shared: Path | None) -> str:
    text = str(ckpt)
    if not (PurePosixPath(text.replace("\\", "/")).is_absolute() or PureWindowsPath(text).drive):
        return relative_name(text)
    p = Path(text).resolve()
    if shared is not None:
        try:
            return relative_name(p.relative_to(Path(shared).resolve()).as_posix())
        except ValueError:
            pass
    return str(p)


def checkpoint_dir(ckpt: str) -> tuple[Path, str]:
    from uranium.storage.manifest import pull_tree, verify_dir

    cfg = _storage()
    name = canonical_name(ckpt, cfg.shared if cfg is not None else None)
    if Path(name).is_absolute():
        d = Path(name)
        if (d / "manifest.json").is_file():
            verify_dir(d)
        return d, name
    if cfg is None:
        raise CheckpointError(f"{name}: a shared drive checkpoint needs URANIUM_SHARED_DIR (061-R11)")
    src = cfg.shared / name
    if not (src / "manifest.json").is_file():
        raise CheckpointError(f"{src}: no manifest.json; checkpoints on the shared drive are read through their manifest (061-R7, 061-R11)")
    if cfg.shared_local:
        verify_dir(src)
        return src, name
    dst = cfg.cache / name
    pull_tree(src, dst)
    return dst, name


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_weights(ckpt: str, locate=checkpoint_dir) -> Weights:
    from safetensors.torch import load_file

    d, name = locate(ckpt)
    meta = None
    for mf in META_FILES:
        if (d / mf).is_file():
            meta = json.loads((d / mf).read_text(encoding="utf-8"))
            break
    if meta is None or "net_config" not in meta:
        raise CheckpointError(f"{d}: no {' or '.join(META_FILES)} with net_config; model sizes come from the checkpoint (032-R28 ④)")
    have = (meta.get("feature_schema"), meta.get("action_schema"))
    if have != (feat.SCHEMA_VERSION, feat.ACTION_SCHEMA_VERSION):
        raise CheckpointError(f"{d}: feature/action schema {have}, this code has {(feat.SCHEMA_VERSION, feat.ACTION_SCHEMA_VERSION)} (032-R6)")
    model = d / MODEL_FILE
    if not model.is_file():
        raise CheckpointError(f"{model}: missing (061-R10)")
    sd = load_file(str(model))
    if any(k.startswith(NET_PREFIX) for k in sd):
        sd = {k[len(NET_PREFIX):]: v for k, v in sd.items() if k.startswith(NET_PREFIX)}
    sha = _sha256(model)
    return Weights(name, d, f"{d.name}@{sha[:12]}", sha, UraniumNetConfig.from_dict(meta["net_config"]), sd)


def entity_width(n: int, cap: int) -> int:
    return max(ENTITY_PAD, min(cap, -(-n // ENTITY_PAD) * ENTITY_PAD))


def state_copy_(dst: State, src: State) -> None:
    for f in fields(State):
        getattr(dst, f.name).copy_(getattr(src, f.name))


def state_put_(bank: State, rows, sub) -> None:
    if isinstance(sub, core_kernel.Writes):
        sub.put_(bank, rows)
        return
    for f in fields(State):
        full = getattr(bank, f.name)
        full.index_copy_(0, rows, getattr(sub, f.name).to(full.dtype))


def obs_copy_(dst: ObsBatch, src: ObsBatch) -> None:
    for f in fields(ObsBatch):
        getattr(dst, f.name).copy_(getattr(src, f.name))


def autocast(device: torch.device, precision: str):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and precision == "bf16")


@dataclass
class Step:
    chosen: dict
    head_logp: torch.Tensor
    state: State


def shared_view(store: dict, key, t: torch.Tensor) -> torch.Tensor:
    k = (key, t.dtype)
    buf = store.get(k)
    if buf is None or buf.numel() < t.numel():
        buf = store[k] = torch.empty(t.numel(), dtype=t.dtype, device=t.device)
    return buf[:t.numel()].view(t.shape)


def step_tensors(s: Step) -> list:
    state = [s.state.g, s.state.n] if isinstance(s.state, core_kernel.Writes) else [getattr(s.state, f.name) for f in fields(State)]
    return list(s.chosen.values()) + [s.head_logp] + state


def step_of(keys: list, flat: list) -> Step:
    n = len(keys)
    state = flat[n + 1:]
    return Step(dict(zip(keys, flat[:n])), flat[n], core_kernel.Writes(*state) if len(state) == 2 else State(*state))


def first_rows(out: Step, b: int, padded: int) -> Step:
    if padded == b:
        return out
    return Step({k: v[:b] for k, v in out.chosen.items()}, out.head_logp[:b],
                out.state.first(b) if isinstance(out.state, core_kernel.Writes) else out.state.index(slice(0, b)))


@dataclass
class Parts:
    obs: ObsBatch
    front: object = None
    e_in: torch.Tensor | None = None
    s8: torch.Tensor | None = None
    skips: list | None = None
    back: object = None
    e: torch.Tensor | None = None
    enc: Encoded | None = None
    sp: torch.Tensor | None = None
    heads: dict = field(default_factory=dict)

    def graphs(self) -> list:
        return [g for g in (self.front, self.back, *(g for g, _ in self.heads.values())) if g is not None]


class GraphedAct:
    def __init__(self, net: UraniumNet, device: torch.device, precision: str, max_batch: int = 0, share: bool = True):
        self.net, self.device, self.precision, self.max_batch, self.share = net, device, precision, max_batch, share
        self.graphs: dict = {}
        self.parts: dict = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.captures = 0
        self.eager_keys: dict = {}
        self.inputs: dict = {}
        self.outputs: dict = {}

    def eager(self, obs: ObsBatch, state: State, temp: float, lengths=None) -> Step:
        with autocast(self.device, self.precision):
            out = self.net.act(obs, state, temp, lengths=lengths)
        return Step(out.chosen, out.head_logp, out.state)

    def reset(self) -> None:
        for g in self.graphs.values():
            g["graph"].reset()
        for p in self.parts.values():
            for g in p.graphs():
                g.reset()
        self.graphs.clear()
        self.parts.clear()
        self.pool = torch.cuda.graph_pool_handle()

    def _buffer(self, key, t: torch.Tensor) -> torch.Tensor:
        out = shared_view(self.inputs, key, t) if self.share else torch.empty_like(t, memory_format=torch.contiguous_format)
        return out.copy_(t)

    def _static_obs(self, obs: ObsBatch) -> ObsBatch:
        return ObsBatch(**{f.name: self._buffer(("obs", f.name), getattr(obs, f.name)) for f in fields(ObsBatch)})

    def _static(self, obs: ObsBatch, state: State) -> tuple:
        return self._static_obs(obs), State(*(self._buffer(("state", f.name), getattr(state, f.name)) for f in fields(State)))

    def count(self) -> int:
        return len(self.graphs) + sum(len(p.graphs()) for p in self.parts.values())

    def _cast(self, fn):
        with autocast(self.device, self.precision):
            return fn()

    def _record(self, fn) -> tuple:
        rng = torch.cuda.get_rng_state(self.device)
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._cast(fn)
            torch.cuda.current_stream(self.device).wait_stream(side)
            with torch.cuda.graph(graph, pool=self.pool, capture_error_mode="thread_local"):
                out = self._cast(fn)
        finally:
            torch.cuda.set_rng_state(rng, self.device)
        self.captures += 1
        return graph, out

    def _packed(self, obs: ObsBatch, state, temp: float, lengths) -> Step:
        net, enc = self.net, self.net.encoder
        key = (obs.rows, obs.entity_mask.shape[1])
        p = self.parts.get(key)
        if p is None:
            p = self.parts[key] = Parts(self._static_obs(obs))
            p.front, (p.e_in, p.s8, p.skips) = self._record(lambda: enc.front(p.obs))
        else:
            obs_copy_(p.obs, obs)
        p.front.replay()
        e = self._cast(lambda: pack.encode(net.entity, p.e_in, p.obs, lengths))
        if p.back is None:
            p.e = self._buffer("e", e)
            p.back, p.enc = self._record(lambda: Encoded(*enc.back(p.e, p.obs, p.s8, p.skips)))
        else:
            p.e.copy_(e)
        p.back.replay()
        fused = core_kernel.check(net.core, self.device) == "fused"
        step = (lambda: core_kernel.step(net.core, p.enc.x, state)) if fused else (lambda: net.core_step(p.enc.x, state))
        s, u, state = self._cast(step)
        sp = self._cast(lambda: net.skip(s, u))
        if p.sp is None:
            p.sp = self._buffer("sp", sp)
        else:
            p.sp.copy_(sp)
        if temp not in p.heads:
            p.heads[temp] = self._record(lambda: net.heads(p.sp, p.enc, p.obs, None, temp, None, dists=False))
        graph, out = p.heads[temp]
        graph.replay()
        return Step(out["chosen"], out["logp"], state)

    def _capture(self, obs: ObsBatch, state: State, temp: float, split: bool, lengths=None) -> dict:
        g_obs, g_state = self._static(obs, state)
        g = {"obs": g_obs, "state": g_state, "graph": torch.cuda.CUDAGraph()}
        given = core_kernel.Reads(g_state) if split else g_state
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                probe = self.eager(g["obs"], given, temp, lengths)
        torch.cuda.current_stream(self.device).wait_stream(side)
        if not self.share:
            with torch.cuda.graph(g["graph"], pool=self.pool, capture_error_mode="thread_local"):
                g["out"] = self.eager(g["obs"], given, temp, lengths)
            self.captures += 1
            return g
        keys = list(probe.chosen)
        dst = [shared_view(self.outputs, i, t) for i, t in enumerate(step_tensors(probe))]
        del probe
        with torch.cuda.graph(g["graph"], pool=self.pool, capture_error_mode="thread_local"):
            out = self.eager(g["obs"], given, temp, lengths)
            for d, t in zip(dst, step_tensors(out), strict=True):
                d.copy_(t)
            del out
        g["out"] = step_of(keys, dst)
        self.captures += 1
        return g

    def _fall_back(self, key: tuple, e: BaseException) -> None:
        from uranium.device import _chain

        if any(t in str(x) for x in _chain(e) for t in STICKY_TEXT):
            raise e
        g = self.graphs.pop(key, None)
        if g is not None:
            g["graph"].reset()
        p = self.parts.pop(key[1:], None) if key[0] == "packed" else None
        if p is not None:
            for g in p.graphs():
                g.reset()
        self.eager_keys[key] = f"{type(e).__name__}: {e}"
        print(f"[agent] WARNING: graph {key} failed, eager from now on for this key ({type(e).__name__}: {e})", file=sys.stderr, flush=True)

    def __call__(self, obs: ObsBatch, state: State, temp: float, lengths=None) -> Step:
        b = obs.rows
        packed = pack.wanted(self.net.entity, self.device, lengths)
        if not packed and self.max_batch and b > self.max_batch:
            return self.eager(obs, state, temp)
        bp = 1 << (b - 1).bit_length()
        key = (float(temp), bp, obs.entity_mask.shape[1])
        if not packed and key in self.eager_keys:
            return self.eager(obs, state, temp)
        full_obs, full_state = obs, state
        if bp != b:
            idx = torch.cat([torch.arange(b, device=self.device), torch.zeros(bp - b, dtype=torch.long, device=self.device)])
            obs, state = obs.index(idx), state.index(idx)
        if packed:
            lengths = np.append(lengths, np.zeros(bp - b, np.int64))
            part = ("packed", *key[1:])
            if bp > PARTS_MAX or (self.max_batch and b > self.max_batch) or part in self.eager_keys:
                return first_rows(self.eager(obs, state, temp, lengths), b, bp)
            try:
                return first_rows(self._packed(obs, state, float(temp), lengths), b, bp)
            except Exception as e:
                self._fall_back(part, e)
                return first_rows(self.eager(obs, state, temp, lengths), b, bp)
        split = core_kernel.check(self.net.core, self.device) == "fused"
        if split:
            state = (state if isinstance(state, core_kernel.Slots) else core_kernel.Slots(state, torch.arange(bp, device=self.device))).reads()
        elif isinstance(state, core_kernel.Slots):
            state = state.gather()
        try:
            g = self.graphs.get(key)
            if g is None:
                g = self.graphs[key] = self._capture(obs, state, temp, split, pack.full(self.net.entity, self.device, self.precision))
            obs_copy_(g["obs"], obs)
            state_copy_(g["state"], state)
            g["graph"].replay()
        except Exception as e:
            self._fall_back(key, e)
            return self.eager(full_obs, full_state, temp)
        out = first_rows(g["out"], b, bp)
        if split:
            bank, at = (full_state.bank, full_state.at) if isinstance(full_state, core_kernel.Slots) else (full_state, None)
            with autocast(self.device, self.precision):
                w = out.state if at is not None else core_kernel.Writes(out.state.g.clone(), out.state.n.clone())
                w = core_kernel.write_due(self.net.core, w, bank, at)
            out = Step(out.chosen, out.head_logp, w if at is not None else w.state(bank))
        return out


@dataclass
class Session:
    slot: int
    fe: feat.Features
    sampling: str
    temp: float
    versions: list
    checkpoint: str
    observations: int = 0
    decisions: int = 0
    feature_errors: int = 0
    error: str | None = None
    rejected: dict = field(default_factory=dict)
    act_ms: deque = field(default_factory=lambda: deque(maxlen=ACT_MS_WINDOW))
    cfg: dict | None = None
    snap: object = None
    br: object = None
    trace: dict | None = None
    snaps: list = field(default_factory=list)
    log: decisions.DecisionLog | None = None


def _pct(xs, q: float) -> float | None:
    return float(np.percentile(np.asarray(xs), q)) if xs else None


def _ms(xs) -> dict:
    return {"p50": _pct(xs, 50), "p95": _pct(xs, 95), "max": max(xs) if xs else None, "window": len(xs)}


class ModelPolicy:
    def __init__(self, checkpoint: str, device: str | torch.device = "cpu", precision: str = "f32", capacity: int = 16, batch: int = 64,
                 feat_threads: int = 1, sample: str = DEFAULT_SAMPLE, graph: bool | None = None, graph_max_batch: int | None = None,
                 locate=checkpoint_dir, seed: int = 0):
        from uranium import kernels
        from uranium.kernels import belief as belief_kernel
        from uranium.kernels import select as select_kernel
        from uranium.model.heads import table_columns

        if sample not in SAMPLES:
            raise ValueError(f"sampling {sample!r}: expected one of {tuple(SAMPLES)}")
        self.device = torch.device(device)
        self.precision = precision
        self.locate = locate
        self.sample = sample
        torch.manual_seed(seed)
        w = read_weights(checkpoint, locate)
        probe = feat.Features()
        self.dims = probe.dims
        probe.close()
        self._check_dims(w.cfg)
        self.net = UraniumNet(w.cfg, table_columns()).to(self.device).eval()
        load_state(self.net, w.state, w.dir / MODEL_FILE, CheckpointError)
        self.kernels = kernels.meta(self.net, self.device, extra={**belief_kernel.applied(None, self.device), **select_kernel.applied(self.net.heads, self.device),
                                                                 **pack.applied(self.net.entity, self.device), **core_kernel.applied(self.net.core, self.device),
                                                                 **small.applied(self.net, self.device, precision), **spatial.applied(self.net, self.device, precision),
                                                                 **bypass.applied(self.net.heads.bypass, self.device, precision)})
        small.install(self.net, self.device, precision)
        spatial.install(self.net, self.device, precision)
        bypass.install(self.net.heads.bypass, self.device, precision)
        self.cfg_dict = w.cfg.to_dict()
        self.checkpoint, self.version, self.sha256 = w.name, w.version, w.sha256
        self.bank = self.net.zero_state(capacity, self.device)
        self.free = list(range(capacity))
        self.sessions: dict[int, Session] = {}
        self.fb = FeatBatch(self.dims, batch, device=self.device, threads=feat_threads)
        on = env_choice(GRAPH_KEY, GRAPH_MODES, "on") == "on" if graph is None else graph
        mb = graph_max_batch if graph_max_batch is not None else int(os.environ.get(GRAPH_MAX_KEY, "") or 0)
        share = env_choice(GRAPH_SHARE_KEY, GRAPH_MODES, "on" if torch.version.hip else "off") == "on"
        self.graphed = GraphedAct(self.net, self.device, precision, mb, share) if on and self.device.type == "cuda" else None
        self.pending: Weights | None = None
        self.lock = threading.Lock()
        self.swaps = 0
        self.batches = 0
        self.rows = 0
        self.act_ms: deque = deque(maxlen=ACT_MS_WINDOW)
        self.act_errors = 0
        self.last: dict | None = None

    def _check_dims(self, cfg: UraniumNetConfig) -> None:
        inp, d = cfg.input, self.dims
        want = {"scalar": (inp.scalar, d["scalar"]), "actions": (inp.actions, d["actions"]), "entity_cont": (inp.entity_cont, d["entity_cont"]),
                "spatial": (inp.spatial_channels, d["spatial"]), "caps": (inp.caps, d["caps"]), "loc_classes": (inp.loc_classes, d["loc_classes"]),
                "map": (inp.map_size, feat.MAP), "cells": (inp.map_size * inp.map_size, d["cells"]),
                "privileged": (inp.privileged, d["privileged"]), "observed_types": (inp.observed_types, d["observed_types"])}
        bad = {k: v for k, v in want.items() if v[0] != v[1]}
        if bad:
            raise CheckpointError(f"checkpoint input sizes differ from the feature extractor (model, features): {bad} (032-R6)")

    def request_load(self, checkpoint: str) -> str:
        w = read_weights(checkpoint, self.locate)
        if w.cfg.to_dict() != self.cfg_dict:
            raise CheckpointError(f"{checkpoint}: model sizes differ from the served model; a weight swap keeps the shape (032-R16)")
        have = {k: tuple(v.shape) for k, v in self.net.state_dict().items()}
        got = {k: tuple(v.shape) for k, v in w.state.items()}
        if have != got:
            why = no_simnorm_norm(have, got)
            raise CheckpointError(f"{checkpoint}: {why or 'parameter names or shapes differ from the served model'} (032-R16)")
        with self.lock:
            self.pending = w
        return w.version

    @torch.no_grad()
    def _apply_pending(self) -> None:
        with self.lock:
            w, self.pending = self.pending, None
        if w is None:
            return
        load_state(self.net, w.state, w.dir / MODEL_FILE, CheckpointError)
        self.bank = self.net.refresh_state(self.bank)
        if self.graphed is not None:
            self.graphed.reset()
        self.checkpoint, self.version, self.sha256 = w.name, w.version, w.sha256
        self.swaps += 1

    def _grow(self) -> None:
        cap = self.bank.rows
        more = self.net.zero_state(cap, self.device)
        self.bank = State(*(torch.cat([getattr(self.bank, f.name), getattr(more, f.name)]) for f in fields(State)))
        self.free += list(range(cap, 2 * cap))

    def _dummy_obs(self, b: int, width: int) -> ObsBatch:
        t = {name: torch.zeros((b,) + shape, dtype=TORCH[dt], device=self.device) for name, dt, shape in batch_fields(self.dims, width)}
        t["entity_mask"][:, 0] = 1
        t["unit_cap"][:, 0] = 1
        t["type_mask"][:] = 1
        t["loc_class_mask"][:] = 1
        meta = {"is_building": np.zeros((b, width), np.uint8), "last_action_unknown": np.zeros(b, bool)}
        return self._obs(t, meta, np.arange(b), np.ones(b, np.int64), width)

    @torch.no_grad()
    def warmup(self, max_batch: int = 0, temps: tuple = (1.0, 0.0)) -> dict:
        start = time.perf_counter()
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        top = 1 if self.device.type == "cpu" else max(1, max_batch or self.fb.batch)
        sizes = [1]
        while sizes[-1] < top:
            sizes.append(sizes[-1] * 2)
        widths = sorted({entity_width(n, self.fb.n_cap) for n in range(1, self.fb.n_cap + 1)})
        if self.device.type == "cpu":
            widths = widths[:1]
        temps = tuple(temps) if self.graphed is not None else tuple(temps)[:1]
        failed = []
        for w in reversed(widths):
            for b in reversed(sizes):
                obs = self._dummy_obs(b, w)
                for t in temps:
                    try:
                        self.forward(obs, self.net.zero_state(b, self.device), float(t), np.full(b, w))
                    except torch.OutOfMemoryError as e:
                        failed.append([b, w, float(t)])
                        print(f"[agent] WARNING: warm-up shape (batch {b}, width {w}, temp {t}) out of memory: {e}", file=sys.stderr, flush=True)
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, self.device)
        return {"batches": sizes, "widths": widths, "temps": list(temps), "shapes": len(sizes) * len(widths) * len(temps),
                "graphs": None if self.graphed is None else self.graphed.count(), "out_of_memory": failed,
                "seconds": round(time.perf_counter() - start, 3)}

    def serves(self, name: str) -> bool:
        if name == self.version:
            return True
        try:
            cfg = _storage()
            return canonical_name(name, cfg.shared if cfg is not None else None) == self.checkpoint
        except (CheckpointError, RuntimeError, OSError):
            return False

    def start(self, game: Game) -> None:
        self._apply_pending()
        spec = game.spec
        if spec is not None and spec.name and not self.serves(spec.name):
            raise WrongModel(f"route asks for checkpoint {spec.name!r}, this server serves {self.checkpoint!r} ({self.version}) (K246)")
        sampling = (spec.sampling if spec is not None else "") or self.sample
        if sampling not in SAMPLES:
            raise WrongModel(f"sampling {sampling!r}: expected one of {tuple(SAMPLES)} (032-R15)")
        m = maps.for_session(game.info)
        fe = feat.Features()
        try:
            fe.begin(game.info, m.pre, maps.family_index(m.family))
        except Exception:
            fe.close()
            raise
        try:
            extra = self._branch_session(spec)
        except Exception:
            fe.close()
            raise
        if not self.free:
            self._grow()
        slot = self.free.pop(0)
        self._reset_slot(slot)
        log = None if extra else decisions.DecisionLog(STEP_FRAMES, lobby_races(game.info)[0])
        self.sessions[game.session] = Session(slot, fe, sampling, SAMPLES[sampling], [[0, self.version]], self.checkpoint, log=log, **extra)

    def _branch_session(self, spec) -> dict:
        text = getattr(spec, "branch", "") if spec is not None else ""
        if not text:
            return {}
        from uranium.agent import branch as br

        cfg = json.loads(text)
        out = {"cfg": cfg}
        if cfg.get("snapshots"):
            out["snap"] = br.Snapper(br.parse_rules(cfg["snapshots"]))
        if cfg.get("line") is not None:
            out["br"] = br.BranchRun.from_cfg(cfg)
        return out

    @torch.no_grad()
    def _reset_slot(self, slot: int) -> None:
        mask = torch.zeros(self.bank.rows, dtype=torch.bool, device=self.device)
        mask[slot] = True
        self.bank = self.net.reset_rows(self.bank, mask)

    def slot_state(self, slot: int) -> dict:
        return {f.name: getattr(self.bank, f.name)[slot].detach().float().cpu().numpy().copy() for f in fields(State)}

    @torch.no_grad()
    def set_slot_state(self, slot: int, parts: dict) -> None:
        want = {f.name: tuple(getattr(self.bank, f.name)[slot].shape) for f in fields(State)}
        got = {k: tuple(np.shape(v)) for k, v in parts.items()}
        if want != got:
            raise ValueError(f"model state shapes {got} differ from the slot state {want} (051-R4)")
        for f in fields(State):
            full = getattr(self.bank, f.name)
            full[slot].copy_(torch.as_tensor(np.asarray(parts[f.name], np.float32)).to(device=full.device, dtype=full.dtype))

    def state(self, session: int) -> dict:
        return self.slot_state(self.sessions[session].slot)

    def set_state(self, session: int, parts: dict) -> dict:
        s = self.sessions[session]
        self._apply_pending()
        self._reset_slot(s.slot)
        self.set_slot_state(s.slot, parts)
        return self.slot_state(s.slot)

    def trace(self, session: int) -> dict | None:
        s = self.sessions.get(session)
        if s is None:
            return None
        t, s.trace = s.trace, None
        return t

    def end(self, game: Game, result: Result) -> dict:
        s = self.sessions.pop(game.session, None)
        if s is None:
            return {}
        s.fe.close()
        self.free.append(s.slot)
        out = {"policy": "model", "policy_version": f"{s.versions[-1][1]}:{s.sampling}", "checkpoint": s.checkpoint,
               "sampling": s.sampling, "policy_versions": s.versions, "decisions": s.decisions, "feature_errors": s.feature_errors,
               "exec_rejected": dict(sorted(s.rejected.items())), "kernels": self.kernels, "act_ms": _ms(s.act_ms)}
        if s.error is not None:
            out["act_error"] = s.error
        out["model"] = {"checkpoint": s.versions[-1][1], "sample": s.sampling, "decisions": s.decisions, **(result.metrics or {})}
        if s.log is not None:
            blob = s.log.pack()
            out[decisions.KEY], out[decisions.BLOB_KEY] = decisions.info(blob, s.log.n), blob
        if s.cfg is not None:
            out["checkpoint_sha256"] = self.sha256
            if s.snap is not None:
                out["trunk"] = {"snapshots": s.snaps}
            if s.br is not None:
                out["branch"] = s.br.record()
        return out

    def wants_metrics(self, game: Game) -> bool:
        return True

    def act(self, batch: list[Frame]) -> list[bytes | None]:
        self._apply_pending()
        out: list[bytes | None] = [None] * len(batch)
        groups: dict[float, list[int]] = {}
        for i, f in enumerate(batch):
            groups.setdefault(self.sessions[f.game.session].temp, []).append(i)
        for temp, idx in groups.items():
            for c in range(0, len(idx), self.fb.batch):
                part = idx[c:c + self.fb.batch]
                try:
                    msgs = self._run([batch[i] for i in part], temp)
                except Exception as e:
                    self._failed([batch[i] for i in part], e)
                    continue
                for i, m in zip(part, msgs, strict=True):
                    out[i] = m
        return out

    def _failed(self, frames: list[Frame], e: BaseException) -> None:
        from uranium.device import is_device_fatal

        if is_device_fatal(e):
            raise e
        self.act_errors += 1
        why = f"{type(e).__name__}: {e}"
        print(f"[agent] ERROR: model batch of {len(frames)} failed, those sessions end ({why})\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        for f in frames:
            self.sessions[f.game.session].error = why

    def _obs(self, t: dict, meta: dict, ok: np.ndarray, ns: np.ndarray, width: int) -> ObsBatch:
        dev = self.device
        whole = len(ok) == len(ns)
        idx = None if whole else torch.as_tensor(ok, device=dev)

        def rows(x):
            return x if idx is None else x.index_select(0, idx)

        def ent(x):
            return rows(x[:, :width])

        n = torch.as_tensor(ns[ok], device=dev)
        live = torch.arange(width, device=dev)[None] < n[:, None]
        mask = ent(t["entity_mask"]).bool() & live
        building = torch.from_numpy(np.ascontiguousarray(meta["is_building"][ok, :width])).to(dev).bool() & mask
        return ObsBatch(entity_cat=ent(t["entity_cat"]).long(), entity_cont=ent(t["entity_cont"]), entity_mask=mask,
                        entity_cell=ent(t["entity_cell"]).long(), entity_pos=ent(t["entity_pos"]), spatial=rows(t["spatial"]),
                        scalar=rows(t["scalar"]), scalar_cat=rows(t["scalar_cat"]).long(), type_mask=rows(t["type_mask"]).bool(),
                        unit_cap=ent(t["unit_cap"]).bool(), loc_class_mask=rows(t["loc_class_mask"]).bool(), is_building=building,
                        last_action_unknown=torch.from_numpy(meta["last_action_unknown"][ok]).to(dev))

    @torch.no_grad()
    def forward(self, obs: ObsBatch, state: State, temp: float, lengths=None) -> Step:
        if self.graphed is not None:
            return self.graphed(obs, state, temp, lengths)
        with autocast(self.device, self.precision):
            out = self.net.act(obs, state, temp, lengths=lengths)
        return Step(out.chosen, out.head_logp, out.state)

    def _branch_pre(self, frames: list[Frame], sess: list, rc: np.ndarray, idx: list, frame: np.ndarray, host: dict, out: list) -> tuple:
        from uranium.agent import branch as br
        from uranium.agent.policies import surrender_msg

        skip, forced, narrow, snaps = set(), {}, {}, {}
        for i, (f, s) in enumerate(zip(frames, sess)):
            if s.cfg is None:
                continue
            s.trace = {"decision": None, "forced": False}
            b = s.br
            if b is None:
                if s.snap is not None and rc[i] == 0:
                    hit = s.snap.step(int(frame[i]), host[i][0])
                    if hit:
                        snaps[i] = hit
                continue
            j = idx[i]
            if b.invalid is None and j <= b.i_t and not b.check(j, br.frame_of(f.msg), br.digest(f.msg)):
                pass
            elif b.invalid is None and j < b.i_t:
                forced[i] = b.recorded(j)
                if not b.verify:
                    skip.add(i)
                continue
            elif b.invalid is None and j == b.i_t:
                self._restore(s, b, j, rc[i])
            if b.invalid is not None:
                out[i] = surrender_msg(b"")
                skip.add(i)
                continue
            if rc[i] == 0:
                try:
                    narrow[i] = b.intervention.narrow(int(frame[i]), host[i][0])
                except br.BranchError as e:
                    b.errors.append(str(e))
        return skip, forced, narrow, snaps

    def _restore(self, s: Session, b, j: int, rc: int) -> None:
        from uranium.agent import branch as br

        if rc != 0:
            b.invalid = {"reason": "missing_input", "i": j, "frame": b.f_t, "detail": "feature extraction failed at t"}
            return
        try:
            parts = br.read_state(b.state_path, b.state_sha)
        except (OSError, br.BranchError) as e:
            b.invalid = {"reason": "state", "i": j, "frame": b.f_t, "detail": str(e)}
            return
        if b.verify:
            b.state_check = br.compare_state(self.slot_state(s.slot), parts)
        try:
            self._reset_slot(s.slot)
            self.set_slot_state(s.slot, parts)
        except ValueError as e:
            b.invalid = {"reason": "state", "i": j, "frame": b.f_t, "detail": str(e)}
            return
        b.restore_check = br.compare_state(self.slot_state(s.slot), parts)["bit_equal"]
        b.restored = True

    def _snapshot(self, s: Session, gi: int, i: int, names: list, host: dict) -> dict:
        from uranium.agent import branch as br

        cfg = s.cfg
        sid = br.state_id(cfg["game"], cfg.get("attempt", 0), i)
        parts = self.slot_state(s.slot)
        sha = br.write_state(Path(cfg["states"]) / f"{sid}.state", parts)
        mask, scalar = host[gi]
        s.snaps.append({"i": i, "state": sid, "state_sha256": sha, "rules": list(names)})
        return {"state": sid, "state_sha256": sha, "snapshots": list(names), "type_mask": [int(a) for a in np.flatnonzero(mask)],
                "scalar": [float(x) for x in scalar], "_parts": parts}

    @torch.no_grad()
    def _type_logp(self, obs: ObsBatch, j: int, parts: dict) -> np.ndarray:
        st = State(*(torch.as_tensor(np.asarray(parts[f.name], np.float32))[None].to(self.device, getattr(self.bank, f.name).dtype)
                     for f in fields(State)))
        o = obs.index(torch.as_tensor([j], device=self.device))
        with autocast(self.device, self.precision):
            enc = self.net.encode(o)
            sp, u, _ = self.net.core_step(enc.x, st)
            x = self.net.skip(sp, u)
            lp = self.net.heads.action_logp(x, enc.c, o.type_mask, self.net.heads.bypass(x, enc, o.entity_mask))
        return lp[0].float().cpu().numpy()

    def _run(self, frames: list[Frame], temp: float) -> list[bytes]:
        sess = [self.sessions[f.game.session] for f in frames]
        k0 = self.fb.slot
        rc = self.fb.write([s.fe for s in sess], [f.msg for f in frames])
        ns = self.fb.views[k0]["n"][:len(frames)].copy()
        hv = self.fb.views[k0]
        host = {i: (hv["type_mask"][i].astype(bool), hv["scalar"][i].copy()) for i, s in enumerate(sess) if s.cfg is not None and rc[i] == 0}
        t, meta = self.fb.upload()
        out = [act_msg(STEP_FRAMES) for _ in frames]
        idx = []
        for s, r in zip(sess, rc):
            idx.append(s.observations)
            s.observations += 1
            if r != 0:
                s.feature_errors += 1
        skip, forced, narrow, snaps = set(), {}, {}, {}
        if any(s.cfg is not None for s in sess):
            skip, forced, narrow, snaps = self._branch_pre(frames, sess, rc, idx, meta["frame"], host, out)
        for i, (act, dec) in forced.items():
            s = sess[i]
            out[i] = act
            if rc[i] == 0 and dec is not None:
                s.fe.record(int(dec["action"]), [int(u) for u in dec["units"]])
                s.decisions += 1
            s.trace = {"decision": dec, "forced": True}
        ok = np.array([i for i in range(len(frames)) if rc[i] == 0 and i not in skip], np.int64)
        if not len(ok):
            return out
        snap_info = {i: self._snapshot(sess[i], i, idx[i], names, host) for i, names in snaps.items()}
        width = entity_width(int(ns[ok].max()), self.fb.n_cap)
        t0 = time.perf_counter()
        with torch.no_grad():
            obs = self._obs(t, meta, ok, ns, width)
            if narrow:
                pos = [j for j, i in enumerate(ok) if i in narrow]
                if pos:
                    obs.type_mask[torch.as_tensor(pos, device=self.device)] = torch.as_tensor(np.stack([narrow[int(ok[j])] for j in pos]),
                                                                                             device=self.device)
            rows = torch.as_tensor([sess[i].slot for i in ok], device=self.device)
            fused = core_kernel.check(self.net.core, self.device) == "fused"
            step = self.forward(obs, core_kernel.Slots(self.bank, rows) if fused else self.bank.index(rows), temp, ns[ok])
            state_put_(self.bank, rows, step.state)
            ch = step.chosen
            packed = torch.cat([ch["action"][:, None], ch["queued"][:, None], ch["selected"], ch["target_unit"][:, None],
                                ch["target_loc"][:, None]], 1)
            digests = {int(i): decisions.message_digest(frames[i].msg, sess[i].log.me) for i in ok if sess[i].log is not None}
            packed = packed.cpu().numpy()
            head_logp = step.head_logp.float().cpu()
        ms = (time.perf_counter() - t0) * 1000.0
        self.batches += 1
        self.rows += len(ok)
        self.act_ms.append(ms)
        self.last = {"rows": ok.copy(), "packed": packed, "head_logp": head_logp, "width": width}
        k = self.net.cfg.heads.max_select
        at_unit, at_loc = decisions.target_kinds()
        logp = head_logp.numpy().astype("<f4")
        for j, i in enumerate(ok):
            s = sess[i]
            if i in forced:
                continue
            p = packed[j]
            action, queued, sel, tu, tl = int(p[0]), bool(p[1]), [int(c) for c in p[2:2 + k] if c < width], int(p[2 + k]), int(p[3 + k])
            ids = [int(x) for x in meta["entity_id"][i][sel]]
            status, cmd = s.fe.execute(action, sel, tu, tl, queued)
            s.fe.record(action, ids)
            s.decisions += 1
            if s.log is not None:
                target = int(meta["entity_id"][i][tu]) if at_unit[action] and 0 <= tu < int(ns[i]) else -1
                s.log.add(int(meta["frame"][i]), action, queued, status, ids, target, tl if at_loc[action] else -1, digests[int(i)],
                          logp[j].tobytes())
            s.act_ms.append(ms)
            if s.versions[-1][1] != self.version:
                s.versions.append([s.observations - 1, self.version])
                s.checkpoint = self.checkpoint
            if status != "ok":
                s.rejected[status] = s.rejected.get(status, 0) + 1
            elif cmd is not None:
                out[i] = command_msg(cmd)
            if s.cfg is not None:
                self._branch_post(s, obs, j, i, idx[i], int(meta["frame"][i]), action, ids, status, host, narrow, snap_info)
        return out

    def _branch_post(self, s: Session, obs: ObsBatch, j: int, i: int, oi: int, frame: int, action: int, ids: list, status: str, host: dict,
                     narrow: dict, snap_info: dict) -> None:
        from uranium.agent import branch as br

        tr = {"decision": {"action": action, "units": ids, "rejected": status != "ok"}, "forced": False}
        if i in snap_info:
            info = dict(snap_info[i])
            parts = info.pop("_parts")
            info["policy_top"] = br.policy_top(self._type_logp(obs, j, parts), host[i][0])
            tr.update(info)
        s.trace = tr
        b = s.br
        if b is None or not b.restored:
            return
        if i in narrow and not narrow[i][action]:
            b.errors.append(f"frame {frame}: action {action} outside the narrowed mask")
        if oi == b.i_t:
            b.intervention.decided(action, status != "ok")
            return
        sent = action != br.NOOP and status == "ok"
        o = b.outcome
        o.step(frame, host[i][1] if o.needs_scalar(frame) else (), action, sent)

    def stats(self) -> dict:
        return {"batches": self.batches, "rows": self.rows, "swaps": self.swaps, "version": self.version,
                "graphs": 0 if self.graphed is None else self.graphed.count(),
                "graph_eager": {} if self.graphed is None else {str(k): v for k, v in self.graphed.eager_keys.items()},
                "act_errors": self.act_errors, "act_ms": _ms(self.act_ms)}


def command_msg(cmd: dict) -> bytes:
    c = np.zeros(1, proto.CMD)
    for k in proto.CMD.names:
        c[0][k] = cmd[k]
    n = int(cmd["n_units"])
    c[0]["units_offset"] = 0
    pool = np.asarray(cmd["units"][:n], np.int32) if n else None
    return act_msg(STEP_FRAMES, c, pool)
