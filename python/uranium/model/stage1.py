import contextlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from uranium.device import train_parts, train_scope
from uranium.env import env_choice
from uranium.model.batch import PER_ENTITY, ActionBatch, ObsBatch
from uranium.model.belief import Belief, BeliefConfig, BeliefTarget
from uranium.model.config import UraniumNetConfig
from uranium.model.core import State
from uranium.model.layers import simnorm_sums
from uranium.model.net import UraniumNet
from uranium.model.rollout import chunk_scope, plain_chunks
from uranium.model.world import PARTS, WMActions, WMConfig, WMTarget, WorldModel, loss_counts, wm_loss

SEGMENT = 16
TRAIN_GRAPH = "URANIUM_TRAIN_GRAPH"
TRAIN_GRAPH_MODES = ("off", "manual", "on")
TRAIN_GRAPH_SEGMENT = "URANIUM_TRAIN_GRAPH_SEGMENT"
TRAIN_GRAPH_SEGMENTS = ("8", "16")
SIMNORM = "simnorm"
EMA_GROUP = "URANIUM_TRAIN_EMA_GROUP"
EMA_GROUPS = ("off", "16", "32")


@dataclass
class LossWeights:
    belief: float = 1.0
    recon: float = 0.5
    world: float = 1.0
    mix: float = 0.0


class Stage1(nn.Module):
    def __init__(self, net: UraniumNet, wm: WorldModel, belief: Belief):
        super().__init__()
        self.net = net
        self.wm = wm
        self.belief = belief

    @classmethod
    def build(cls, cfg: UraniumNetConfig, action_cols: dict, self_bins: list[int], priv_bins: list[int], belief_bins: list[int], nrep,
              wm_cfg: WMConfig | None = None, belief_kw: dict | None = None) -> "Stage1":
        net = UraniumNet(cfg, action_cols)
        wm = WorldModel(cfg, net.table, self_bins, priv_bins, wm_cfg).make_ema(net.encoder)
        bel = Belief(BeliefConfig.from_net(cfg, **(belief_kw or {})), cfg.state_width(), belief_bins, nrep)
        return cls(net, wm, bel)

    def trained(self):
        return [p for n, p in self.named_parameters() if p.requires_grad]


@dataclass
class Window:
    lanes: int
    steps: int
    obs_of: Callable
    labels_of: Callable
    first: torch.Tensor
    unknown: torch.Tensor
    tgt: WMTarget
    acts: WMActions
    belief: BeliefTarget
    bc_labels_of: Callable | None = None
    extra: Callable | None = None
    n_of: Callable | None = None


def sub_target(t: WMTarget, a: int, b: int) -> WMTarget:
    return WMTarget(*(getattr(t, f)[:, a:b] for f in t.__dataclass_fields__))


def sub_acts(t: WMActions, a: int, b: int, r: int) -> WMActions:
    return WMActions(t.kind[:, a:b + r], t.cell[:, a:b + r], t.sum_kind[:, a:b], t.sum_cell[:, a:b])


def ema_group() -> int:
    v = env_choice(EMA_GROUP, EMA_GROUPS, "off")
    return 0 if v == "off" else int(v)


def encode_grouped(fn, obs: ObsBatch, n: np.ndarray, group: int):
    rows, width = obs.entity_mask.shape
    if rows <= group:
        return fn(obs)
    order = np.argsort(n, kind="stable")
    dev = obs.entity_mask.device
    out = None
    for a in range(0, rows, group):
        pick = order[a:a + group]
        k = min(width, max(1, int(n[pick[-1]])))
        idx = torch.from_numpy(np.ascontiguousarray(pick, dtype=np.int64))
        idx = idx.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else idx
        sub = obs.index(idx)
        x = fn(replace(sub, **{f: getattr(sub, f)[:, :k] for f in PER_ENTITY}))
        if out is None:
            out = x.new_empty((rows,) + tuple(x.shape[1:]))
        out[idx] = x
    return out


@torch.no_grad()
def ema_targets(wm: WorldModel, win: Window, length: int, seg: int):
    group = ema_group() if win.n_of is not None else 0
    out = []
    for s0 in range(0, length, seg):
        s1 = min(length, s0 + seg)
        obs = win.obs_of(s0, s1)
        x = encode_grouped(wm.ema, obs, np.asarray(win.n_of(s0, s1)).reshape(-1), group) if group else wm.ema(obs)
        out.append(x.view(win.lanes, s1 - s0, -1))
    return torch.cat(out, 1)


@contextlib.contextmanager
def bf16_linears(*modules):
    saved = []
    try:
        for mod in modules:
            for m in mod.modules():
                if isinstance(m, nn.Linear):
                    for k in ("weight", "bias"):
                        p = m._parameters.get(k)
                        if p is not None:
                            saved.append((m, k, p))
                            m._parameters[k] = p.to(torch.bfloat16)
        yield
    finally:
        for m, k, p in reversed(saved):
            m._parameters[k] = p


def shared_casts_on(g) -> bool:
    return g.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16 and bool(train_parts())


def shared_casts(model: Stage1, g):
    return bf16_linears(model.net.core, model.wm.heads_k) if shared_casts_on(g) else contextlib.nullcontext()


@contextlib.contextmanager
def segment_scope(model: Stage1, g):
    with train_scope(), shared_casts(model, g):
        yield


def _segment(model: Stage1, win: Window, x_target, counts: dict, bel_count, drop, s0: int, seg: int, w: LossWeights, g, h, n, cache: dict | None = None):
    scope = partial(segment_scope, model, g)
    with chunk_scope(scope), scope():
        return _segment_body(model, win, x_target, counts, bel_count, drop, s0, seg, w, g, h, n, cache)


def _segment_body(model: Stage1, win: Window, x_target, counts: dict, bel_count, drop, s0: int, seg: int, w: LossWeights, g, h, n, cache: dict | None = None):
    net, wm, bel = model.net, model.wm, model.belief
    lanes, s1, r = win.lanes, s0 + seg, wm.cfg.reach()
    rows = lanes * seg
    obs: ObsBatch = win.obs_of(s0, s1)
    enc = net.encode(obs)
    x = enc.x.view(lanes, seg, -1)
    st = State(g, h, h.new_empty(0), h.new_empty(0), n)
    gr, u, out, bank = net.core.seq_bank(x, st, win.first[:, s0:s1], detach=False)
    y = BeliefTarget(win.belief.idx[:, s0:s1].reshape(rows, -1), win.belief.frac[:, s0:s1].reshape(rows, -1), win.belief.mask[:, s0:s1].reshape(rows))
    b = bel.condition(gr.reshape(rows, -1), y, w.mix, cache=cache).view(lanes, seg, -1)
    labels: ActionBatch = win.labels_of(s0, s1)
    o = wm_loss(wm, net, gr, enc, labels, bank, x_target[:, s0:s1 + r], b, sub_target(win.tgt, s0, s1 + r), sub_acts(win.acts, s0, s1, r),
                win.unknown[:, s0:s1], drop=drop[:, s0:s1], counts=counts)
    m = y.mask.float()[:, None]
    bel_loss = (bel.value_nll(gr.reshape(rows, -1), y) * m).sum() / bel_count.clamp_min(1.0)
    loss = o["wm"] + w.belief * bel_loss + w.recon * o["recon"]
    terms = part_terms(wm, o["terms"])
    terms["belief"] = w.belief * bel_loss
    terms["recon"] = w.recon * o["recon"]
    if w.world != 1.0:
        loss = w.world * loss
        terms = {k: w.world * v for k, v in terms.items()}
    parts = {"wm": o["wm"].detach().float(), "belief": bel_loss.detach().float(), "recon": o["recon"].detach().float()}
    for k, p in o["terms"].items():
        for name in PARTS:
            parts[f"{k}.{name}"] = p[name].detach().float()
    parts.update(simnorm_parts(wm, enc.x, o, win.tgt.valid[:, s0:s1]))
    if win.extra is not None:
        e_loss, e_parts, e_terms = win.extra(model, s0, s1, obs, enc, gr, u, o)
        loss = loss + e_loss
        parts.update(e_parts)
        terms.update(e_terms)
    return loss, parts, terms, out.g, out.h, out.n


def simnorm_sites(wm: WorldModel) -> list[str]:
    return ["enc"] + [f"wm{k}" for k in wm.cfg.distances]


@torch.no_grad()
def simnorm_parts(wm: WorldModel, x, o: dict, valid) -> dict:
    c = wm.cfg
    start = valid.bool()
    xs = [x.view_as(o["x"]["d1"])] + [o["x"][f"d{k}"] for k in c.distances] + [o["x"][f"r{j}"] for j in range(2, c.rollout + 1)]
    rows = [start] * (1 + len(c.distances)) + [o["g"][f"r{j}"][1].bool() for j in range(2, c.rollout + 1)]
    sums = simnorm_sums(torch.stack(xs), wm.simnorm, torch.stack(rows))
    site = list(sums[:1 + len(c.distances)].unbind())
    if c.rollout > 1:
        site[1] = site[1] + sums[1 + len(c.distances):].sum(0)
    return {SIMNORM: torch.stack(site)}


def part_terms(wm: WorldModel, terms: dict) -> dict:
    c = wm.cfg
    near = ["d1"] + [f"r{j}" for j in range(2, c.rollout + 1)]
    far = [f"d{k}" for k in c.distances[1:]]
    groups = 1 + len(far)
    return {p: (sum(terms[k][p] for k in near) / len(near) + sum(terms[k][p] for k in far)) / groups for p in PARTS}


def window_loss(model: Stage1, win: Window, state: State, drop, weights: LossWeights, seg: int = SEGMENT, recompute: bool = True,
                with_terms: bool = False):
    wm = model.wm
    t = win.steps
    if t % seg or seg % model.net.core.every:
        raise ValueError(f"segment {seg} must divide T {t} and be a multiple of the memory write period {model.net.core.every} (041-R17)")
    r = wm.cfg.reach()
    x_target = ema_targets(wm, win, t + r, seg)
    counts = loss_counts(win.tgt, t, wm.cfg)
    bel_count = win.belief.mask[:, :t].float().sum() * win.belief.idx.shape[-1]
    g, h, n = state.g, state.h, state.n
    total, parts, terms = None, {}, {}
    for s0 in range(0, t, seg):
        fn = partial(_segment, model, win, x_target, counts, bel_count, drop, s0, seg, weights, cache={})
        loss, p, tm, g, h, n = checkpoint(fn, g, h, n, use_reentrant=False) if recompute else fn(g, h, n)
        total = loss if total is None else total + loss
        for k, v in p.items():
            parts[k] = parts.get(k, 0.0) + v
        for k, v in tm.items():
            terms[k] = v if k not in terms else terms[k] + v
    out = State(g, h, h.new_empty(0), h.new_empty(0), n)
    return (total, parts, out, terms) if with_terms else (total, parts, out)


def train_graph() -> str:
    return env_choice(TRAIN_GRAPH, TRAIN_GRAPH_MODES, "off")


def train_segment(seg: int) -> int:
    if train_graph() != "on":
        return seg
    return min(seg, int(env_choice(TRAIN_GRAPH_SEGMENT, TRAIN_GRAPH_SEGMENTS, "16")))


def _pack_nothing(t):
    return None


def _unpack_nothing(x):
    raise RuntimeError("window_forward keeps no activations: run the backward from window_forward's backward function")


def _amp_state(dev: torch.device) -> list:
    kinds = ["cpu"] if dev.type == "cpu" else ["cpu", dev.type]
    return [(k, torch.is_autocast_enabled(k), torch.get_autocast_dtype(k)) for k in kinds]


def _autocast(amp: list, cache: bool = True):
    stack = contextlib.ExitStack()
    for k, on, dtype in amp:
        stack.enter_context(torch.autocast(k, dtype=dtype, enabled=on, cache_enabled=cache))
    return stack


def window_forward(model: Stage1, win: Window, state: State, drop, weights: LossWeights, seg: int = SEGMENT):
    wm = model.wm
    t = win.steps
    if t % seg or seg % model.net.core.every:
        raise ValueError(f"segment {seg} must divide T {t} and be a multiple of the memory write period {model.net.core.every} (041-R17)")
    r = wm.cfg.reach()
    x_target = ema_targets(wm, win, t + r, seg)
    counts = loss_counts(win.tgt, t, wm.cfg)
    bel_count = win.belief.mask[:, :t].float().sum() * win.belief.idx.shape[-1]
    dev = state.g.device
    cuda = dev.type == "cuda"
    amp = _amp_state(dev)
    if cuda and train_graph() == "on":
        from uranium.model.seggraph import runner

        graphs = runner(model, seg, weights, dev)
        if graphs.ready():
            return graphs.forward(win, state, x_target, counts, bel_count, drop, amp)
        total, parts, out, back = _manual_forward(model, win, state, drop, weights, seg, x_target, counts, bel_count, amp, False)

        def first_backward():
            back()
            graphs.learn_params(model.parameters(), win.extra.params(model) if hasattr(win.extra, "params") else ())

        return total, parts, out, first_backward
    return _manual_forward(model, win, state, drop, weights, seg, x_target, counts, bel_count, amp)


def _manual_forward(model: Stage1, win: Window, state: State, drop, weights: LossWeights, seg: int, x_target, counts: dict, bel_count, amp: list,
                    cache: bool = True):
    t = win.steps
    dev = state.g.device
    cuda = dev.type == "cuda"
    fn = partial(_segment, model, win, x_target, counts, bel_count, drop)
    g, h, n = state.g, state.h, state.n
    total, parts, saved = None, {}, []
    for s0 in range(0, t, seg):
        draws: dict = {}
        saved.append((s0, g, h, n, torch.get_rng_state(), torch.cuda.get_rng_state(dev) if cuda else None, draws))
        with torch.enable_grad(), plain_chunks(), torch.autograd.graph.saved_tensors_hooks(_pack_nothing, _unpack_nothing), _autocast(amp, cache):
            loss, p, _, g, h, n = fn(s0, seg, weights, g, h, n, draws)
        loss, g, h, n = loss.detach(), g.detach(), h.detach(), n.detach()
        total = loss if total is None else total + loss
        for k, v in p.items():
            parts[k] = parts.get(k, 0.0) + v
    out = State(g, h, h.new_empty(0), h.new_empty(0), n)
    return total, parts, out, partial(window_backward, fn, seg, weights, saved, amp, dev, cache)


def window_backward(fn, seg: int, weights: LossWeights, saved: list, amp: list, dev: torch.device, cache: bool = True) -> None:
    cuda = dev.type == "cuda"
    dg = dh = None
    with torch.random.fork_rng(devices=[dev] if cuda else []):
        for i in range(len(saved) - 1, -1, -1):
            s0, g, h, n, cpu_rng, dev_rng, draws = saved[i]
            torch.set_rng_state(cpu_rng)
            if cuda:
                torch.cuda.set_rng_state(dev_rng, dev)
            if i:
                g, h = g.detach().requires_grad_(), h.detach().requires_grad_()
            with torch.enable_grad(), plain_chunks(), _autocast(amp, cache):
                loss, _, _, go, ho, _ = fn(s0, seg, weights, g, h, n, draws)
            outs, grads = ([loss], [None]) if loss.requires_grad else ([], [])
            for o, d in ((go, dg), (ho, dh)):
                if d is not None and o.requires_grad:
                    outs.append(o)
                    grads.append(d)
            if outs:
                torch.autograd.backward(outs, grads)
            dg, dh = (g.grad, h.grad) if i else (None, None)
