import math
from dataclasses import dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F

from uranium.device import train_compiled
from uranium.env import env_choice
from uranium.kernels import MASKED
from uranium.kernels.rows import write_rows
from uranium.model.config import UraniumNetConfig
from uranium.model.layers import GruCell, call_linear
from uranium.model.wgrad import WgradBatch, core_outputs, grad_store, wgrad_batch


POS_GATHER = "URANIUM_TRAIN_POS_GATHER"


def pos_gather() -> bool:
    return env_choice(POS_GATHER, ("off", "on"), "off") == "on"


@dataclass
class State:
    g: torch.Tensor
    h: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    n: torch.Tensor

    @property
    def rows(self) -> int:
        return self.g.shape[0]

    def detach(self) -> "State":
        return State(*(getattr(self, f.name).detach() for f in fields(self)))

    def index(self, rows) -> "State":
        return State(*(getattr(self, f.name)[rows] for f in fields(self)))


@dataclass
class HostState:
    g: torch.Tensor
    h: torch.Tensor
    n: torch.Tensor
    valid: torch.Tensor


@dataclass
class Ext:
    h: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    slot: torch.Tensor
    ok: torch.Tensor


@dataclass
class Bank:
    base: State
    h: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    ok: torch.Tensor


class MemLayer(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.l1 = nn.Linear(d, ffn)
        self.l2 = nn.Linear(ffn, d)
        self.heads = heads


def split_heads(x, heads: int):
    return x.view(*x.shape[:-1], heads, x.shape[-1] // heads)


class Core(nn.Module):
    def __init__(self, cfg: UraniumNetConfig):
        super().__init__()
        c, m = cfg.core, cfg.memory
        d = m.d_model
        self.inp = nn.Linear(cfg.summary.x + d, c.input)
        if c.inp_norm:
            self.inp_ln = nn.LayerNorm(c.input)
        self.inp_norm = c.inp_norm
        self.gru = GruCell(c.input, c.hidden, c.gru_norm, c.gru_form)
        self.write = nn.Linear(c.hidden, d)
        self.pos = nn.Parameter(torch.randn(m.tokens, d) * 0.02)
        self.layers = nn.ModuleList(MemLayer(d, m.heads, m.ffn) for _ in range(m.layers))
        self.ln_out = nn.LayerNorm(d)
        self.read_q = nn.Linear(c.hidden, d)
        self.read_k = nn.Linear(d, d)
        self.read_v = nn.Linear(d, d)
        self.read_o = nn.Linear(d, d)
        self.hidden, self.d, self.tokens, self.every = c.hidden, d, m.tokens, m.write_every
        self.levels = m.layers + 1
        self.read_heads = m.read_heads
        self.dense_writes = False
        self._pos_cache = None

    def gru_input(self, xr, lin=call_linear):
        u = lin(self.inp, xr)
        return self.inp_ln(u) if self.inp_norm else u

    def zero_state(self, b: int, device, dtype=torch.float32) -> State:
        z = torch.zeros
        lv, t, d = self.levels, self.tokens, self.d
        return self.refresh(State(z(b, self.hidden, device=device, dtype=dtype), z(b, t, lv, d, device=device, dtype=dtype),
                                  z(b, lv, t, d, device=device, dtype=dtype), z(b, lv, t, d, device=device, dtype=dtype),
                                  z(b, dtype=torch.long, device=device)))

    def kv_proj(self, level: int):
        if level < len(self.layers):
            layer = self.layers[level]
            return layer.ln1, layer.k, layer.v
        return self.ln_out, self.read_k, self.read_v

    def token_kv(self, h):
        ks, vs = [], []
        for lv in range(self.levels):
            ln, fk, fv = self.kv_proj(lv)
            y = ln(h[..., lv, :])
            ks.append(fk(y))
            vs.append(fv(y))
        return torch.stack(ks, -3), torch.stack(vs, -3)

    def refresh(self, s: State) -> State:
        k, v = self.token_kv(s.h)
        return State(s.g, s.h, k.to(s.k.dtype), v.to(s.v.dtype), s.n)

    def pos_params(self):
        out = [self.pos]
        for lv in range(self.levels):
            _, fk, fv = self.kv_proj(lv)
            out += [fk.weight, fv.weight]
        return out

    def pos_kv_cached(self):
        if torch.is_grad_enabled():
            return self.pos_kv()
        dev = self.pos.device.type
        amp = (torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev))
        key = (amp, *((p.data_ptr(), p._version, p.dtype) for p in self.pos_params()))
        if self._pos_cache is None or self._pos_cache[0] != key:
            self._pos_cache = (key, *self.pos_kv())
        return self._pos_cache[1], self._pos_cache[2]

    def pos_kv(self):
        pk, pv = [], []
        for lv in range(self.levels):
            _, fk, fv = self.kv_proj(lv)
            pk.append(F.linear(self.pos, fk.weight))
            pv.append(F.linear(self.pos, fv.weight))
        return torch.stack(pk), torch.stack(pv)

    def ages(self, wc):
        s = torch.arange(self.tokens, device=wc.device)
        age = (wc[:, None] - 1 - s[None]) % self.tokens
        valid = s[None] < wc[:, None].clamp(max=self.tokens)
        return age, valid

    def slot_of_age(self, wc):
        a = torch.arange(self.tokens, device=wc.device)
        return (wc[:, None] - 1 - a[None]) % self.tokens

    def attend_mem(self, q, kc, vc, pk, pv, wc, ok, heads: int, ext=None, ext_age=None):
        b = q.shape[0]
        qh = split_heads(q, heads)
        kh = split_heads(kc, heads)
        vh = split_heads(vc, heads)
        pkh = split_heads(pk.to(q.dtype), heads)
        pvh = split_heads(pv.to(q.dtype), heads)
        scale = 1.0 / math.sqrt(qh.shape[-1])
        age, _ = self.ages(wc)
        s_tok = torch.einsum("bhd,bthd->bht", qh, kh).float()
        s_pos = torch.einsum("bhd,ahd->bha", qh, pkh).float()
        s = (s_tok + s_pos.gather(2, age[:, None, :].expand(b, heads, self.tokens))) * scale
        s = s.masked_fill(~ok[:, None, :], MASKED)
        if ext is not None:
            ek, ev, e_ok = ext
            ekh = split_heads(ek, heads)
            se = (torch.einsum("bhd,bhd->bh", qh, ekh).float() + s_pos.gather(2, ext_age[:, None, None].expand(b, heads, 1)).squeeze(2)) * scale
            se = se.masked_fill(~e_ok[:, None], MASKED)
            s = torch.cat([s, se[..., None]], 2)
        p = torch.softmax(s, 2)
        any_ok = ok.any(1) if ext is None else ok.any(1) | ext[2]
        p = p * any_ok[:, None, None].to(p.dtype)
        pt = p[..., :self.tokens].to(vh.dtype)
        by_age = pt.gather(2, self.slot_of_age(wc)[:, None, :].expand(b, heads, self.tokens))
        fold = ext is not None and pos_gather()
        if fold:
            pe = p[..., self.tokens].to(vh.dtype)
            by_age = by_age.scatter_add(2, ext_age[:, None, None].expand(b, heads, 1), pe[..., None])
        out = torch.einsum("bht,bthd->bhd", pt, vh) + torch.einsum("bha,ahd->bhd", by_age, pvh)
        if fold:
            return (out + pe[..., None] * split_heads(ev, heads)).reshape(b, -1)
        if ext is not None:
            evh = split_heads(ev, heads)
            pe = p[..., self.tokens].to(evh.dtype)
            out = out + pe[..., None] * (evh + pvh[ext_age])
        return out.reshape(b, -1)

    def read(self, g, kc, vc, pk, pv, wc, ok, ext=None, ext_age=None, lin=call_linear):
        q = lin(self.read_q, g.detach())
        lv = self.levels - 1
        r = self.attend_mem(q, kc[:, lv], vc[:, lv], pk[lv], pv[lv], wc, ok, self.read_heads, ext, ext_age)
        return lin(self.read_o, r)

    def step_linears(self) -> list:
        return [self.read_q, self.read_o, self.inp, *self.gru.linears()]

    def write_linears(self) -> list:
        return [self.write, *(getattr(layer, k) for layer in self.layers for k in ("q", "k", "v", "o", "l1", "l2")), self.read_k, self.read_v]

    def sink_linears(self) -> list:
        return [*self.step_linears(), *self.write_linears()]

    def new_token(self, g, kc, vc, pk, pv, wc, ok, lin=call_linear):
        h = lin(self.write, g)
        levels = [h]
        p0 = self.pos[0].to(h.dtype)
        new_k, new_v = [], []
        for lv, layer in enumerate(self.layers):
            y = layer.ln1(h)
            kn, vn = lin(layer.k, y), lin(layer.v, y)
            new_k.append(kn)
            new_v.append(vn)
            q = lin(layer.q, y + p0)
            a = self.attend_mem(q, kc[:, lv], vc[:, lv], pk[lv], pv[lv], wc, ok, layer.heads, (kn, vn, torch.ones_like(ok[:, 0])), torch.zeros_like(wc))
            h = h + lin(layer.o, a)
            h = h + lin(layer.l2, F.gelu(lin(layer.l1, layer.ln2(h))))
            levels.append(h)
        y = self.ln_out(h)
        new_k.append(lin(self.read_k, y))
        new_v.append(lin(self.read_v, y))
        return torch.stack(levels, 1), torch.stack(new_k, 1), torch.stack(new_v, 1)

    def empty_ext(self, s: State) -> Ext:
        b = s.rows
        z = s.g.new_zeros
        return Ext(z(b, self.levels, self.d), z(b, self.levels, self.d), z(b, self.levels, self.d),
                   torch.zeros(b, dtype=torch.long, device=s.g.device), torch.zeros(b, dtype=torch.bool, device=s.g.device))

    def write_rows(self, n0, first, t: int) -> list:
        n = n0.detach().cpu().clone()
        fs = None if first is None else first.detach().cpu()
        out = []
        for i in range(t):
            if fs is not None:
                n[fs[:, i]] = 0
            out.append((n % self.every == self.every - 1).nonzero().squeeze(1))
            n += 1
        return out

    def step_in_block(self, x, first, g, n, alive, ext: Ext, base: State, pk, pv, rows=None, lin=call_linear, some=None):
        if first is not None:
            g = torch.where(first[:, None], torch.zeros_like(g), g)
            n = torch.where(first, torch.zeros_like(n), n)
            alive = alive & ~first
            ext = Ext(ext.h, ext.k, ext.v, ext.slot, ext.ok & ~first)
        wc = n // self.every
        age, valid = self.ages(wc)
        slots = torch.arange(self.tokens, device=n.device)
        ok = valid & alive[:, None] & ~(ext.ok[:, None] & (slots[None] == ext.slot[:, None]))
        e_age = (wc - 1 - ext.slot) % self.tokens
        lv = self.levels - 1
        r = self.read(g, base.k, base.v, pk, pv, wc, ok, (ext.k[:, lv], ext.v[:, lv], ext.ok), e_age, lin)
        u = self.gru_input(torch.cat([x, r.to(x.dtype)], 1), lin)
        g = self.gru(u, g, lin)
        slot = wc % self.tokens
        w_ok = valid & alive[:, None] & (slots[None] != slot[:, None])
        if rows is None:
            write = n % self.every == self.every - 1
            nh, nk, nv = self.new_token(g, base.k, base.v, pk, pv, wc + 1, w_ok, lin if some is None else some(write))
            wm = write[:, None, None]
            ext = Ext(torch.where(wm, nh.to(ext.h.dtype), ext.h), torch.where(wm, nk.to(ext.k.dtype), ext.k), torch.where(wm, nv.to(ext.v.dtype), ext.v),
                      torch.where(write, slot, ext.slot), ext.ok | write)
        elif rows.numel():
            rows = rows.to(g.device)
            nh, nk, nv = self.new_token(g[rows], base.k[rows], base.v[rows], pk, pv, wc[rows] + 1, w_ok[rows], lin)
            ext = Ext(ext.h.index_copy(0, rows, nh.to(ext.h.dtype)), ext.k.index_copy(0, rows, nk.to(ext.k.dtype)), ext.v.index_copy(0, rows, nv.to(ext.v.dtype)),
                      ext.slot.index_copy(0, rows, slot[rows]), ext.ok.index_fill(0, rows, True))
        out = torch.cat([g, r.to(g.dtype)], 1)
        return out, u, g, n + 1, alive, ext

    def merge(self, base: State, g, n, ext: Ext) -> State:
        hit = ext.ok[:, None] & (torch.arange(self.tokens, device=n.device)[None] == ext.slot[:, None])
        h = torch.where(hit[:, :, None, None], ext.h[:, None].to(base.h.dtype), base.h)
        hk = hit[:, None, :, None]
        k = torch.where(hk, ext.k[:, :, None].to(base.k.dtype), base.k)
        v = torch.where(hk, ext.v[:, :, None].to(base.v.dtype), base.v)
        return State(g, h, k, v, n)

    def step(self, x, s: State, first=None):
        pk, pv = self.pos_kv_cached()
        alive = torch.ones_like(s.n, dtype=torch.bool)
        out, u, g, n, _, ext = self.step_in_block(x, first, s.g, s.n, alive, self.empty_ext(s), s, pk, pv)
        return out, u, self.merge(s, g, n, ext)

    def seq(self, x, s0: State, first=None):
        outs, us, s, _ = self.seq_bank(x, s0, first)
        return outs, us, s

    def seq_bank(self, x, s0: State, first=None, detach: bool = True):
        s0 = s0.detach() if detach else s0
        fn = train_compiled("core", _seq_flat) if x.is_cuda and torch.is_grad_enabled() else None
        store = grad_store()
        sinks = store.take(self.sink_linears(), x.shape[0] * x.shape[1]) if store is not None and self.dense_writes else None
        batch = wgrad_batch() or sinks is not None
        keep = core_outputs()
        if keep is not None:
            if not (batch and self.dense_writes and torch.is_grad_enabled()):
                raise RuntimeError("stored core outputs need the batched weight gradient and dense writes (032-R19)")
            kept, record = (keep.fixed, False) if keep.mode == "use" else (None, True)
            f = (fn or _seq_flat)(self, x, s0.g, s0.h, s0.n, first, batch, sinks, kept, record)
            if record:
                keep.made = list(f[16:])
        elif fn is None:
            return self.seq_bank_eager(x, s0, first, self.dense_writes, batch, sinks)
        else:
            f = fn(self, x, s0.g, s0.h, s0.n, first, batch) if sinks is None else fn(self, x, s0.g, s0.h, s0.n, first, batch, sinks)
        return f[0], f[1], State(*f[2:7]), Bank(State(*f[7:12]), *f[12:16])

    def seq_bank_eager(self, x, s0: State, first, dense: bool, batch: bool = False, sinks=None, kept=None, made: list | None = None):
        b, t, _ = x.shape
        s = self.refresh(s0)
        base = s
        pk, pv = self.pos_kv()
        outs, us, written = [], [], []
        g, n = s.g, s.n
        sched = None if dense else self.write_rows(s.n, first, t)
        wb = None
        if batch and torch.is_grad_enabled():
            wb = WgradBatch([(self.step_linears(), [b] * t), (self.write_linears(), [b] * t if sched is None else [r.numel() for r in sched])],
                            None if sinks is None else dict(zip(self.sink_linears(), sinks)),
                            None if kept is None else dict(zip(self.sink_linears(), kept)))
        some = wb is not None and dense and write_rows()
        for t0 in range(0, t, self.every):
            alive = torch.ones_like(n, dtype=torch.bool)
            ext = self.empty_ext(s)
            cap = ext
            for i in range(t0, min(t, t0 + self.every)):
                out, u, g, n, alive, ext = self.step_in_block(x[:, i], None if first is None else first[:, i], g, n, alive, ext, s, pk, pv,
                                                                     None if sched is None else sched[i], call_linear if wb is None else wb.step(i),
                                                                     wb.step_rows(i) if some else None)
                hit = n % self.every == 0
                cap = Ext(torch.where(hit[:, None, None], ext.h, cap.h), torch.where(hit[:, None, None], ext.k, cap.k),
                          torch.where(hit[:, None, None], ext.v, cap.v), ext.slot, cap.ok | hit)
                outs.append(out)
                us.append(u)
            written.append(cap)
            s = self.merge(s, g, n, ext)
        bank = Bank(base, torch.stack([c.h for c in written], 1), torch.stack([c.k for c in written], 1),
                    torch.stack([c.v for c in written], 1), torch.stack([c.ok for c in written], 1))
        if made is not None:
            made += [torch.cat(wb.made[m]) for m in self.sink_linears()]
        return torch.stack(outs, 1), torch.stack(us, 1), s, bank

    def reset_rows(self, s: State, rows) -> State:
        m = rows
        z = torch.zeros_like
        h = torch.where(m[:, None, None, None], z(s.h), s.h)
        fresh = self.refresh(State(s.g, h, s.k, s.v, s.n))
        k = torch.where(m[:, None, None, None], fresh.k, s.k)
        v = torch.where(m[:, None, None, None], fresh.v, s.v)
        return State(torch.where(m[:, None], z(s.g), s.g), h, k, v, torch.where(m, z(s.n), s.n))

    def to_host(self, s: State) -> HostState:
        _, valid = self.ages(s.n // self.every)
        return HostState(s.g.detach().cpu().clone(), s.h.detach().cpu().clone(), s.n.detach().cpu().clone(), valid.cpu())

    def from_host(self, hs: HostState, device) -> State:
        want = (self.hidden, (self.tokens, self.levels, self.d))
        if tuple(hs.g.shape[1:]) != (want[0],) or tuple(hs.h.shape[1:]) != want[1] or hs.n.dim() != 1:
            raise ValueError(f"host state shape g {tuple(hs.g.shape)} h {tuple(hs.h.shape)} n {tuple(hs.n.shape)} does not match the model (032-R16)")
        b = hs.g.shape[0]
        lv, t, d = self.levels, self.tokens, self.d
        z = torch.zeros(b, lv, t, d, device=device, dtype=hs.h.dtype)
        return self.refresh(State(hs.g.to(device), hs.h.to(device), z, z.clone(), hs.n.to(device)))


def _seq_flat(core: Core, x, g, h, n, first, batch: bool = False, sinks=None, kept=None, record: bool = False):
    made: list = []
    outs, us, s, bank = core.seq_bank_eager(x, State(g, h, h.new_empty(0), h.new_empty(0), n), first, True, batch, sinks, kept, made if record else None)
    b = bank.base
    return outs, us, s.g, s.h, s.k, s.v, s.n, b.g, b.h, b.k, b.v, b.n, bank.h, bank.k, bank.v, bank.ok, *made
