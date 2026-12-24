import contextlib
import contextvars
import math
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from uranium.device import train_compiled
from uranium.kernels import MASKED
from uranium.model.core import Bank, Core, split_heads
from uranium.model.layers import call_linear
from uranium.model.wgrad import grad_store, sink_linear

_PLAIN = contextvars.ContextVar("uranium_plain_chunks", default=False)
_SCOPE = contextvars.ContextVar("uranium_chunk_scope", default=None)


@contextlib.contextmanager
def plain_chunks():
    token = _PLAIN.set(True)
    try:
        yield
    finally:
        _PLAIN.reset(token)


@contextlib.contextmanager
def chunk_scope(scope):
    token = _SCOPE.set(scope)
    try:
        yield
    finally:
        _SCOPE.reset(token)


def _scoped(scope, fn, *args):
    with scope():
        return fn(*args)


def chunk_call(fn, *args):
    if _PLAIN.get():
        return fn(*args)
    scope = _SCOPE.get()
    return checkpoint(fn if scope is None else partial(_scoped, scope, fn), *args, use_reentrant=False)


def step_counts(n0, first, t: int):
    b = n0.shape[0]
    dev = n0.device
    steps = torch.arange(t, device=dev)[None].expand(b, t)
    if first is None:
        return n0[:, None] + steps, torch.zeros(b, t, dtype=torch.long, device=dev)
    first = first.bool()
    last = torch.where(first, steps, torch.full_like(steps, -1)).cummax(1).values
    n_pre = torch.where(last >= 0, steps - last, n0[:, None] + steps)
    return n_pre, first.long().cumsum(1)


def bank_tokens(core: Core, bank: Bank, n_pre, game):
    base = bank.base
    a, every = core.tokens, core.every
    b, t = n_pre.shape
    wc0 = base.n // every
    slots = torch.arange(a, device=n_pre.device)[None]
    base_widx = wc0[:, None] - 1 - (wc0[:, None] - 1 - slots) % a
    base_ok = slots < wc0.clamp(max=a)[:, None]
    blocks = bank.ok.shape[1]
    pad = blocks * every - t
    wrote = (n_pre + 1) % every == 0
    widx = F.pad(torch.where(wrote, n_pre // every, 0), (0, pad)).view(b, blocks, every).sum(2)
    gid = F.pad(torch.where(wrote, game, 0), (0, pad)).view(b, blocks, every).sum(2)
    k = torch.cat([base.k.transpose(1, 2), bank.k.to(base.k.dtype)], 1)
    v = torch.cat([base.v.transpose(1, 2), bank.v.to(base.v.dtype)], 1)
    return k, v, torch.cat([base_widx, widx], 1), torch.cat([torch.zeros_like(base_widx), gid], 1), torch.cat([base_ok, bank.ok], 1)


def window_attend(q, kc, vc, pk, pv, age, vis, heads: int, ext, ext_age):
    b, t, _ = q.shape
    a = pk.shape[0]
    m = kc.shape[1]
    qh = split_heads(q, heads)
    kh = split_heads(kc.to(q.dtype), heads)
    vh = split_heads(vc.to(q.dtype), heads)
    pkh = split_heads(pk.to(q.dtype), heads)
    pvh = split_heads(pv.to(q.dtype), heads)
    scale = 1.0 / math.sqrt(qh.shape[-1])
    age_c = age.clamp(0, a - 1)
    s_pos = torch.einsum("bthd,ahd->btha", qh, pkh).float()
    s = torch.einsum("bthd,bmhd->bthm", qh, kh).float() + s_pos.gather(3, age_c[:, :, None, :].expand(b, t, heads, m))
    s = (s * scale).masked_fill(~vis[:, :, None, :], MASKED)
    ek, ev, e_ok = ext
    ekh = split_heads(ek.to(q.dtype), heads)
    e_age_c = ext_age.clamp(0, a - 1)
    se = torch.einsum("bthd,bthd->bth", qh, ekh).float() + s_pos.gather(3, e_age_c[:, :, None, None].expand(b, t, heads, 1)).squeeze(3)
    se = (se * scale).masked_fill(~e_ok[:, :, None], MASKED)
    p = torch.softmax(torch.cat([s, se[..., None]], 3), 3)
    p = p * (vis.any(2) | e_ok)[:, :, None, None].to(p.dtype)
    pm = p[..., :m].to(vh.dtype)
    by_age = torch.zeros(b, t, heads, a, dtype=pm.dtype, device=pm.device).scatter_add(3, age_c[:, :, None, :].expand(b, t, heads, m), pm)
    out = torch.einsum("bthm,bmhd->bthd", pm, vh) + torch.einsum("btha,ahd->bthd", by_age, pvh)
    pe = p[..., m].to(vh.dtype)
    out = out + pe[..., None] * (split_heads(ev.to(q.dtype), heads) + pvh[e_age_c])
    return out.reshape(b, t, -1)


def _visible(core: Core, wc, wc_real, game, widx, gid, ok):
    age = wc[..., None] - 1 - widx[:, None, :]
    vis = ok[:, None, :] & (gid[:, None, :] == game[..., None]) & (widx[:, None, :] < wc_real[..., None])
    return age, vis & (age >= 0) & (age < core.tokens)


def _new_token(core: Core, g, wc, wc_real, game, k, v, widx, gid, ok, pk, pv, lin=call_linear):
    age, vis = _visible(core, wc + 1, wc_real, game, widx, gid, ok)
    h = lin(core.write, g)
    p0 = core.pos[0].to(h.dtype)
    ones = torch.ones_like(wc, dtype=torch.bool)
    zero = torch.zeros_like(wc)
    for lv, layer in enumerate(core.layers):
        y = layer.ln1(h)
        kn, vn = lin(layer.k, y), lin(layer.v, y)
        a = window_attend(lin(layer.q, y + p0), k[:, :, lv], v[:, :, lv], pk[lv], pv[lv], age, vis, layer.heads, (kn, vn, ones), zero)
        h = h + lin(layer.o, a)
        h = h + lin(layer.l2, F.gelu(lin(layer.l1, layer.ln2(h))))
    y = core.ln_out(h)
    return lin(core.read_k, y), lin(core.read_v, y)


def _step(core: Core, x, g, n, wc_real, game, ek, ev, e_widx, e_ok, k, v, widx, gid, ok, pk, pv, sinks=None):
    b, t, _ = x.shape
    lin = sink_linear(core.sink_linears(), sinks)
    wc = n // core.every
    age, vis = _visible(core, wc, wc_real, game, widx, gid, ok)
    lv = core.levels - 1
    r = lin(core.read_o, window_attend(lin(core.read_q, g.detach()), k[:, :, lv], v[:, :, lv], pk[lv], pv[lv], age, vis, core.read_heads, (ek, ev, e_ok), wc - 1 - e_widx))
    u = core.gru_input(torch.cat([x, r.to(x.dtype)], -1), lin)
    g = core.gru(u.reshape(b * t, -1), g.reshape(b * t, -1), lin).view(b, t, -1)
    write = (n % core.every == core.every - 1)[..., None]
    nk, nv = _new_token(core, g, wc, wc_real, game, k, v, widx, gid, ok, pk, pv, lin)
    ek = torch.where(write, nk.to(ek.dtype), ek)
    ev = torch.where(write, nv.to(ev.dtype), ev)
    return torch.cat([g, r.to(g.dtype)], -1), g, ek, ev


class Imaginer:
    def __init__(self, core: Core, bank: Bank, gr, first=None, max_steps: int | None = None, chunk: int = 0):
        b, t, _ = gr.shape
        if max_steps is not None and max_steps > core.every:
            raise ValueError(f"{max_steps} imagined steps can write the slow memory more than once (write every {core.every}, 035 §5)")
        self.core = core
        self.chunk = chunk
        n_pre, game = step_counts(bank.base.n, first, t)
        self.k, self.v, self.widx, self.gid, self.ok = bank_tokens(core, bank, n_pre, game)
        self.game = game
        self.n = n_pre + 1
        self.wc_real = self.n // core.every
        self.g = gr[..., :core.hidden]
        self.pk, self.pv = core.pos_kv()
        d = core.d
        self.ek = gr.new_zeros(b, t, d)
        self.ev = gr.new_zeros(b, t, d)
        self.e_widx = torch.zeros(b, t, dtype=torch.long, device=gr.device)
        self.e_ok = torch.zeros(b, t, dtype=torch.bool, device=gr.device)

    def step(self, x):
        core = self.core
        t = x.shape[1]
        rows = (x, self.g, self.n, self.wc_real, self.game, self.ek, self.ev, self.e_widx, self.e_ok)
        shared = (self.k, self.v, self.widx, self.gid, self.ok, self.pk, self.pv)
        fn = partial((train_compiled("imagine", _step) if x.is_cuda and torch.is_grad_enabled() else None) or _step, core)
        if self.chunk <= 0 or self.chunk >= t:
            store = grad_store()
            outs = [fn(*rows, *shared) if store is None else fn(*rows, *shared, store.take(core.sink_linears(), x.shape[0] * t))]
        else:
            outs = [chunk_call(fn, *[r[:, t0:t0 + self.chunk] for r in rows], *shared) for t0 in range(0, t, self.chunk)]
        gr, g, ek, ev = (torch.cat(z, 1) for z in zip(*outs))
        write = self.n % core.every == core.every - 1
        self.e_widx = torch.where(write, self.n // core.every, self.e_widx)
        self.e_ok = self.e_ok | write
        self.ek, self.ev, self.g = ek, ev, g
        self.n = self.n + 1
        return gr
