import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from uranium.device import ema_compiled, encoder_compile_scope, encoder_scope_on, train_parts, train_scope
from uranium.env import env_choice
from uranium.model.batch import ActionBatch, ObsBatch
from uranium.model.belief import Belief, BeliefConfig, BeliefTarget
from uranium.model.config import UraniumNetConfig
from uranium.model.core import State
from uranium.model.encoder import ema_front, ema_out, ema_rows, ema_span, entity_split, split_rows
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
STATE_FORWARD = "URANIUM_TRAIN_STATE_FORWARD"
TERMS_ONCE = "URANIUM_TRAIN_TERMS_ONCE"
TERMS_TOGETHER = ("off", "1", "2", "3")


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


def segment_split(win, width: int, s0: int, s1: int, device):
    given = getattr(win, "split", None)
    if given is not None:
        return given
    groups = entity_split()
    if not groups or win.n_of is None or not encoder_scope_on():
        return None
    return split_rows(win.n_of(s0, s1), width, groups, device)


def sub_target(t: WMTarget, a: int, b: int) -> WMTarget:
    return WMTarget(*(getattr(t, f)[:, a:b] for f in t.__dataclass_fields__))


def sub_acts(t: WMActions, a: int, b: int, r: int) -> WMActions:
    return WMActions(t.kind[:, a:b + r], t.cell[:, a:b + r], t.sum_kind[:, a:b], t.sum_cell[:, a:b])


def ema_group() -> int:
    v = env_choice(EMA_GROUP, EMA_GROUPS, "off")
    return 0 if v == "off" else int(v)


def state_forward() -> bool:
    return env_choice(STATE_FORWARD, ("off", "on"), "off") == "on"


def terms_once() -> int:
    v = env_choice(TERMS_ONCE, TERMS_TOGETHER, "off")
    return 0 if v == "off" else int(v)


@torch.no_grad()
def ema_targets(wm: WorldModel, win: Window, length: int, seg: int):
    group = ema_group() if win.n_of is not None else 0
    parts = (ema_compiled("ema_front", ema_front), ema_compiled("ema_rows", ema_rows), ema_compiled("ema_out", ema_out)) if group and win.first.is_cuda else (None,)
    fns = parts if all(p is not None for p in parts) else None
    out = []
    span = ema_span() if group else 1
    if span > 1:
        ends = [(s0, min(length, s0 + seg)) for s0 in range(0, length, seg)]
        for a in range(0, len(ends), span):
            got = wm.ema.spanned([(win.obs_of(*e), np.asarray(win.n_of(*e)).reshape(-1)) for e in ends[a:a + span]], group, fns)
            out += [x.view(win.lanes, s1 - s0, -1) for x, (s0, s1) in zip(got, ends[a:a + span])]
        return torch.cat(out, 1)
    for s0 in range(0, length, seg):
        s1 = min(length, s0 + seg)
        obs = win.obs_of(s0, s1)
        x = wm.ema.grouped(obs, np.asarray(win.n_of(s0, s1)).reshape(-1), group, fns) if group else wm.ema(obs)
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


def _segment(model: Stage1, win: Window, x_target, counts: dict, bel_count, drop, s0: int, seg: int, w: LossWeights, g, h, n, cache: dict | None = None,
             state_only: bool = False):
    scope = partial(segment_scope, model, g)
    with chunk_scope(scope), scope():
        return _segment_body(model, win, x_target, counts, bel_count, drop, s0, seg, w, g, h, n, cache, state_only)


def _segment_body(model: Stage1, win: Window, x_target, counts: dict, bel_count, drop, s0: int, seg: int, w: LossWeights, g, h, n, cache: dict | None = None,
                  state_only: bool = False):
    net, wm, bel = model.net, model.wm, model.belief
    lanes, s1, r = win.lanes, s0 + seg, wm.cfg.reach()
    rows = lanes * seg
    obs: ObsBatch = win.obs_of(s0, s1)
    split = segment_split(win, obs.entity_mask.shape[1], s0, s1, g.device)
    enc = net.encode(obs) if split is None else net.encoder.split_forward(obs, split)
    x = enc.x.view(lanes, seg, -1)
    st = State(g, h, h.new_empty(0), h.new_empty(0), n)
    gr, u, out, bank = net.core.seq_bank(x, st, win.first[:, s0:s1], detach=False)
    if state_only:
        if cache is not None and "gr" in cache:
            cache["gr"] = gr.reshape(rows, -1).detach()
        elif w.mix > 0 and cache is not None:
            bel.draw(gr.reshape(rows, -1), w.mix, cache=cache)
        return None, None, None, out.g, out.h, out.n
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


class MemClip:
    def __init__(self, limit: float):
        if not limit > 0:
            raise ValueError(f"memory gradient clip {limit} must be > 0 (032-R5)")
        self.limit = limit
        self.seen = 0
        self.hit = None
        self.top = None

    def _scale(self, d):
        n = torch.linalg.vector_norm(d.detach().double().reshape(d.shape[0], -1), dim=1)
        hit, top = (n > self.limit).sum(), n.max()
        self.hit = hit if self.hit is None else self.hit + hit
        self.top = top if self.top is None else torch.maximum(self.top, top)
        self.seen += n.numel()
        return (self.limit / n.clamp_min(1e-30)).clamp(max=1.0).to(d.dtype).view(-1, *([1] * (d.dim() - 1)))

    def __call__(self, d):
        return d * self._scale(d)

    def inplace(self, d) -> None:
        d.mul_(self._scale(d))

    def stats(self) -> dict:
        if not self.seen:
            return {"frac": 0.0, "max_ratio": 0.0, "rows": 0}
        return {"frac": float(self.hit) / self.seen, "max_ratio": float(self.top) / self.limit, "rows": self.seen}


class _ClipGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, clip):
        ctx.clip = clip
        return h.view_as(h)

    @staticmethod
    def backward(ctx, d):
        return ctx.clip(d), None


def _check_segment(model: Stage1, t: int, seg: int, cut: int, clip: MemClip | None = None) -> None:
    if t % seg or seg % model.net.core.every:
        raise ValueError(f"segment {seg} must divide T {t} and be a multiple of the memory write period {model.net.core.every} (041-R17)")
    if cut < 0 or cut % seg:
        raise ValueError(f"g gradient cut {cut} must be 0 (off) or a multiple of segment {seg} (032-R5, 041-R2)")
    if clip is not None and cut <= 0:
        raise ValueError("memory gradient clip needs the g gradient cut on: it acts on the same boundaries (032-R5)")


def cut_at(s0: int, cut: int) -> bool:
    return cut > 0 and s0 > 0 and s0 % cut == 0


def window_loss(model: Stage1, win: Window, state: State, drop, weights: LossWeights, seg: int = SEGMENT, recompute: bool = True,
                with_terms: bool = False, cut: int = 0, clip: MemClip | None = None):
    wm = model.wm
    t = win.steps
    _check_segment(model, t, seg, cut, clip)
    r = wm.cfg.reach()
    x_target = ema_targets(wm, win, t + r, seg)
    counts = loss_counts(win.tgt, t, wm.cfg)
    bel_count = win.belief.mask[:, :t].float().sum() * win.belief.idx.shape[-1]
    g, h, n = state.g, state.h, state.n
    total, parts, terms = None, {}, {}
    for s0 in range(0, t, seg):
        fn = partial(_segment, model, win, x_target, counts, bel_count, drop, s0, seg, weights, cache={})
        if cut_at(s0, cut):
            g = g.detach()
            if clip is not None and h.requires_grad:
                h = _ClipGrad.apply(h, clip)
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


def window_forward(model: Stage1, win: Window, state: State, drop, weights: LossWeights, seg: int = SEGMENT, cut: int = 0,
                   clip: MemClip | None = None):
    wm = model.wm
    t = win.steps
    _check_segment(model, t, seg, cut, clip)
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
        extra = win.extra.params(model) if hasattr(win.extra, "params") else ()
        if not graphs.ready() and graphs.rounds_apart():
            _learn_params(graphs, model, win, state, drop, weights, seg, x_target, counts, bel_count, amp, cut, extra)
        if graphs.ready():
            return graphs.forward(win, state, x_target, counts, bel_count, drop, amp, cut, clip)
        total, parts, out, back = _manual_forward(model, win, state, drop, weights, seg, x_target, counts, bel_count, amp, False, cut, clip)

        def first_backward():
            res = back()
            graphs.learn_params(model.parameters(), extra)
            return res

        return total, parts, out, first_backward
    return _manual_forward(model, win, state, drop, weights, seg, x_target, counts, bel_count, amp, cut=cut, clip=clip)


def _learn_params(graphs, model: Stage1, win: Window, state: State, drop, weights: LossWeights, seg: int, x_target, counts: dict, bel_count, amp: list,
                  cut: int, extra) -> None:
    def clear():
        for p in model.parameters():
            p.grad = None

    clear()
    with torch.random.fork_rng(devices=[state.g.device]):
        *_, back = _manual_forward(model, win, state, drop, weights, seg, x_target, counts, bel_count, amp, False, cut)
        back()
    graphs.learn_params(model.parameters(), extra)
    clear()


def _manual_forward(model: Stage1, win: Window, state: State, drop, weights: LossWeights, seg: int, x_target, counts: dict, bel_count, amp: list,
                    cache: bool = True, cut: int = 0, clip: MemClip | None = None):
    late = state_forward()
    fn, total, parts, saved, out = _forward_pass(model, win, state, drop, weights, seg, x_target, counts, bel_count, amp, cache, late)
    return total, None if late else parts, out, partial(window_backward, fn, seg, weights, saved, amp, state.g.device, cache, cut, clip, late)


def _forward_pass(model: Stage1, win: Window, state: State, drop, weights: LossWeights, seg: int, x_target, counts: dict, bel_count, amp: list,
                  cache: bool, late: bool, compiled: bool = True):
    t = win.steps
    dev = state.g.device
    cuda = dev.type == "cuda"
    fn = partial(_segment, model, win, x_target, counts, bel_count, drop)
    g, h, n = state.g, state.h, state.n
    total, parts, saved = None, {}, []
    for s0 in range(0, t, seg):
        draws: dict = {}
        saved.append((s0, g, h, n, torch.get_rng_state(), torch.cuda.get_rng_state(dev) if cuda else None, draws))
        with torch.enable_grad(), plain_chunks(), torch.autograd.graph.saved_tensors_hooks(_pack_nothing, _unpack_nothing), _autocast(amp, cache), \
                encoder_compile_scope() if compiled else contextlib.nullcontext():
            loss, p, _, g, h, n = fn(s0, seg, weights, g, h, n, draws, late)
        g, h, n = g.detach(), h.detach(), n.detach()
        if late:
            continue
        loss = loss.detach()
        total = loss if total is None else total + loss
        for k, v in p.items():
            parts[k] = parts.get(k, 0.0) + v
    out = State(g, h, h.new_empty(0), h.new_empty(0), n)
    return fn, total, parts, saved, out


def window_terms(model: Stage1, win: Window, state: State, drop, weights: LossWeights, seg: int, cut: int, clip_of: Callable, params: list,
                 together: int) -> tuple[dict, dict]:
    wm, t, dev = model.wm, win.steps, state.g.device
    _check_segment(model, t, seg, cut, clip_of())
    cuda = dev.type == "cuda"
    x_target = ema_targets(wm, win, t + wm.cfg.reach(), seg)
    bel_count = win.belief.mask[:, :t].float().sum() * win.belief.idx.shape[-1]
    amp = _amp_state(dev)
    fn, _, _, saved, _ = _forward_pass(model, win, state, drop, weights, seg, x_target, loss_counts(win.tgt, t, wm.cfg), bel_count, amp, True, True,
                                      compiled=False)
    norms, vals, names = {}, {}, None
    held = [[torch.zeros_like(p) for p in params] for _ in range(together)]
    first = 0
    while names is None or first < len(names):
        torch._foreach_zero_([b for h in held for b in h])
        clips = [clip_of() for _ in held]
        ds: list = [(None, None)] * together
        hit = [False] * together
        for i in range(len(saved) - 1, -1, -1):
            s0, g, h, n, cpu_rng, dev_rng, draws = saved[i]
            torch.set_rng_state(cpu_rng)
            if cuda:
                torch.cuda.set_rng_state(dev_rng, dev)
            if i:
                g, h = g.detach().requires_grad_(), h.detach().requires_grad_()
            with torch.enable_grad(), plain_chunks(), _autocast(amp):
                _, _, terms, go, ho, _ = fn(s0, seg, weights, g, h, n, draws)
            names = names or list(terms)
            now = names[first:first + together]
            jobs = []
            for j, k in enumerate(now):
                v = terms[k]
                vals[k] = vals.get(k, 0.0) + v.detach()
                pairs = [(o, d) for o, d in ((v, None), (go, ds[j][0]), (ho, ds[j][1])) if o.requires_grad and (o is v or d is not None)]
                hit[j] |= v.requires_grad
                jobs.append(pairs)
            del terms, go, ho
            last = max((j for j, pairs in enumerate(jobs) if pairs), default=-1)
            for j, pairs in enumerate(jobs):
                dg = dh = None
                if pairs:
                    got = torch.autograd.grad([o for o, _ in pairs], params + ([g, h] if i else []), [d for _, d in pairs], retain_graph=j < last, allow_unused=True)
                    with torch.no_grad():
                        for b, x in zip(held[j], got):
                            if x is not None:
                                b.add_(x)
                    if i:
                        dg, dh = got[-2:]
                    del got
                if cut_at(s0, cut):
                    dg = None
                    if clips[j] is not None and dh is not None:
                        dh = clips[j](dh)
                ds[j] = dg, dh
            del jobs, pairs, v
        for j, k in enumerate(now):
            norms[k] = float(sum(b.double().pow(2).sum() for b in held[j])) ** 0.5 if hit[j] else 0.0
        first += together
    return norms, {k: float(v) for k, v in vals.items()}


def window_backward(fn, seg: int, weights: LossWeights, saved: list, amp: list, dev: torch.device, cache: bool = True, cut: int = 0,
                    clip: MemClip | None = None, late: bool = False):
    cuda = dev.type == "cuda"
    got = []
    dg = dh = None
    with torch.random.fork_rng(devices=[dev] if cuda else []):
        for i in range(len(saved) - 1, -1, -1):
            s0, g, h, n, cpu_rng, dev_rng, draws = saved[i]
            torch.set_rng_state(cpu_rng)
            if cuda:
                torch.cuda.set_rng_state(dev_rng, dev)
            if i:
                g, h = g.detach().requires_grad_(), h.detach().requires_grad_()
            with torch.enable_grad(), plain_chunks(), _autocast(amp, cache), encoder_compile_scope():
                loss, p, _, go, ho, _ = fn(s0, seg, weights, g, h, n, draws)
            if late:
                got.append((loss.detach(), p))
            outs, grads = ([loss], [None]) if loss.requires_grad else ([], [])
            for o, d in ((go, dg), (ho, dh)):
                if d is not None and o.requires_grad:
                    outs.append(o)
                    grads.append(d)
            if outs:
                torch.autograd.backward(outs, grads)
            dg, dh = (None if cut_at(s0, cut) else g.grad, h.grad) if i else (None, None)
            if clip is not None and dh is not None and cut_at(s0, cut):
                dh = clip(dh)
    if not late:
        return None
    total, parts = None, {}
    for loss, p in reversed(got):
        total = loss if total is None else total + loss
        for k, v in p.items():
            parts[k] = parts.get(k, 0.0) + v
    return total, parts
