import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from uranium.env import env_choice
from uranium.kernels import belief as belief_kernel
from uranium.model.bins import BinLayout, belief_kinds
from uranium.model.config import (
    BELIEF_SIZES, COND_CROSS, COND_CROSS5, COND_PIECES, NET_CHOICES, TOKENS_GROUP, TOKENS_VALUE, UraniumNetConfig,
)
from uranium.model.layers import FeedForward, Mlp

BELIEF_SELECT = "URANIUM_BELIEF_SELECT"
BELIEF_SELECT_MODES = ("off", "on")
BELIEF_BATCH = "URANIUM_TRAIN_BELIEF_BATCH"
BELIEF_BATCHES = ("off", "4", "8", "16")


def belief_select() -> bool:
    return env_choice(BELIEF_SELECT, BELIEF_SELECT_MODES, "off") == "on"


def belief_batch() -> int:
    v = env_choice(BELIEF_BATCH, BELIEF_BATCHES, "off")
    return 0 if v == "off" else int(v)


@dataclass
class BeliefConfig:
    size: str = "M"
    tokens: str = TOKENS_GROUP
    cond: str = COND_CROSS
    heads: int = 8
    group: int = 9
    vector_hidden: int = 512
    vector_out: int = 512
    d: int | None = None
    blocks: int | None = None

    def dims(self) -> tuple[int, int]:
        if self.d is not None and self.blocks is not None:
            return self.d, self.blocks
        if self.size not in BELIEF_SIZES:
            raise ValueError(f"belief size {self.size!r}: expected one of {sorted(BELIEF_SIZES)} (036 §2)")
        return BELIEF_SIZES[self.size]

    def check(self) -> "BeliefConfig":
        d, _ = self.dims()
        if self.tokens not in (TOKENS_GROUP, TOKENS_VALUE):
            raise ValueError(f"belief tokens {self.tokens!r}: expected {TOKENS_GROUP!r} or {TOKENS_VALUE!r} (036 §2)")
        if self.cond not in NET_CHOICES["belief.cond"]:
            raise ValueError(f"belief cond {self.cond!r}: expected one of {list(NET_CHOICES['belief.cond'])} (036 §2)")
        if d % self.heads:
            raise ValueError(f"belief width {d} does not divide into {self.heads} heads")
        return self

    @classmethod
    def from_net(cls, net_cfg: UraniumNetConfig, **kw) -> "BeliefConfig":
        b = net_cfg.belief
        return cls(size=b.size, tokens=b.tokens, cond=b.cond, **kw)


class PieceCond(nn.Module):
    def __init__(self, width: int, pieces: int, d: int):
        super().__init__()
        if width % pieces:
            raise ValueError(f"belief condition width {width} does not split into {pieces} pieces (036 §2)")
        self.pieces, self.piece = pieces, width // pieces
        self.weight = nn.Parameter(torch.empty(pieces, self.piece, d))
        self.bias = nn.Parameter(torch.empty(pieces, d))
        self.reset_parameters()

    def reset_parameters(self):
        for p in range(self.pieces):
            w = torch.empty(self.weight.shape[2], self.piece)
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))
            with torch.no_grad():
                self.weight[p].copy_(w.t())
        bound = 1.0 / math.sqrt(self.piece)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, gr):
        x = gr.reshape(*gr.shape[:-1], self.pieces, self.piece)
        return torch.einsum("...pi,pid->...pd", x, self.weight.to(x.dtype)) + self.bias.to(x.dtype)


@dataclass
class BeliefTarget:
    idx: torch.Tensor
    frac: torch.Tensor
    mask: torch.Tensor


def rng_get(generator, device):
    if generator is not None:
        return generator.get_state()
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    return torch.get_rng_state()


def rng_set(state, generator, device) -> None:
    if generator is not None:
        generator.set_state(state)
    elif device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
    else:
        torch.set_rng_state(state)


def token_ranges(kinds: list[int], mode: str, group: int) -> list[tuple[int, int]]:
    if mode == TOKENS_VALUE:
        return [(v, v + 1) for v in range(len(kinds))]
    out, v = [], 0
    while v < len(kinds):
        end = v
        while end < len(kinds) and kinds[end] == kinds[v]:
            end += 1
        for a in range(v, end, group):
            out.append((a, min(a + group, end)))
        v = end
    return out


class DecoderBlock(nn.Module):
    def __init__(self, d: int, heads: int, cross: bool):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.cross = cross
        if cross:
            self.lnc = nn.LayerNorm(d)
            self.cq = nn.Linear(d, d)
            self.ckv = nn.Linear(d, 2 * d)
            self.co = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = FeedForward(d, 4 * d)
        self.heads = heads

    def split(self, x):
        n, s, d = x.shape
        return x.view(n, s, self.heads, d // self.heads).transpose(1, 2)

    def join(self, x):
        n, h, s, dh = x.shape
        return x.transpose(1, 2).reshape(n, s, h * dh)

    def cross_kv(self, cond):
        k, v = self.ckv(cond).chunk(2, -1)
        return self.split(k), self.split(v)

    def cross_out(self, x, ckv):
        q = self.split(self.cq(self.lnc(x)))
        return x + self.co(self.join(F.scaled_dot_product_attention(q, ckv[0], ckv[1])))

    def forward(self, x, ckv=None):
        q, k, v = (self.split(t) for t in self.qkv(self.ln1(x)).chunk(3, -1))
        x = x + self.o(self.join(F.scaled_dot_product_attention(q, k, v, is_causal=True)))
        if self.cross:
            x = self.cross_out(x, ckv)
        return x + self.ffn(self.ln2(x))

    def step(self, x, cache, i: int, ckv=None):
        q, k, v = (self.split(t) for t in self.qkv(self.ln1(x)).chunk(3, -1))
        cache[0][:, :, i:i + 1] = k
        cache[1][:, :, i:i + 1] = v
        x = x + self.o(self.join(F.scaled_dot_product_attention(q, cache[0][:, :, :i + 1], cache[1][:, :, :i + 1])))
        if self.cross:
            x = self.cross_out(x, ckv)
        return x + self.ffn(self.ln2(x))


class Belief(nn.Module):
    def __init__(self, cfg: BeliefConfig, gr_width: int, bins: list[int], nrep: torch.Tensor, kinds: list[int] | None = None):
        super().__init__()
        self.cfg = cfg.check()
        d, blocks = cfg.dims()
        kinds = belief_kinds() if kinds is None else kinds
        if len(kinds) != len(bins):
            raise ValueError(f"belief: {len(bins)} bins for {len(kinds)} values (036 §1)")
        self.layout = BinLayout(bins)
        lay = self.layout
        if tuple(nrep.shape) != (lay.values, max(lay.bins)):
            raise ValueError(f"belief bin values table {tuple(nrep.shape)}, expected {(lay.values, max(lay.bins))} (036 §5)")
        self.ranges = token_ranges(kinds, cfg.tokens, cfg.group)
        self.n_tok = len(self.ranges)
        off = lay.starts
        vmax = max(b - a for a, b in self.ranges)
        wmax = max(off[b - 1] + lay.bins[b - 1] - off[a] for a, b in self.ranges)
        tok_cols, tok_vals, col_pos = [], [], [0] * lay.width
        for t, (a, b) in enumerate(self.ranges):
            c0, c1 = off[a], off[b - 1] + lay.bins[b - 1]
            tok_cols.append(list(range(c0, c1)) + [0] * (wmax - (c1 - c0)))
            tok_vals.append(list(range(a, b)) + [-1] * (vmax - (b - a)))
            for c in range(c0, c1):
                col_pos[c] = t * wmax + c - c0
        bmax = max(lay.bins)
        self.register_buffer("tok_cols", torch.tensor(tok_cols, dtype=torch.long), persistent=False)
        self.register_buffer("tok_vals", torch.tensor(tok_vals, dtype=torch.long), persistent=False)
        self.register_buffer("col_pos", torch.tensor(col_pos, dtype=torch.long), persistent=False)
        self.register_buffer("value_cols", torch.tensor([[off[v] + min(j, b - 1) for j in range(bmax)] for v, b in enumerate(lay.bins)], dtype=torch.long),
                             persistent=False)
        self.register_buffer("value_ok", torch.tensor([[j < b for j in range(bmax)] for b in lay.bins], dtype=torch.bool), persistent=False)
        self.register_buffer("nrep", nrep.float().clone(), persistent=False)
        self.value_emb = nn.Parameter(torch.randn(lay.width, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(self.n_tok, d) * 0.02)
        self.bos = nn.Parameter(torch.randn(d) * 0.02)
        self.cond = PieceCond(gr_width, COND_PIECES, d) if cfg.cond == COND_CROSS5 else nn.Linear(gr_width, d)
        cross = cfg.cond in (COND_CROSS, COND_CROSS5)
        self.blocks = nn.ModuleList(DecoderBlock(d, cfg.heads, cross) for _ in range(blocks))
        self.ln = nn.LayerNorm(d)
        self.out_w = nn.Parameter(torch.randn(d, lay.width) / math.sqrt(d))
        self.out_b = nn.Parameter(torch.zeros(lay.width))
        self.vec = Mlp(lay.values, cfg.vector_hidden, cfg.vector_out)
        self.d = d

    def start(self, gr):
        c = self.cond(gr)
        if self.cfg.cond == COND_CROSS5:
            return self.bos.to(c.dtype).expand(c.shape[0], -1), c
        if self.cfg.cond == COND_CROSS:
            return self.bos.to(c.dtype).expand_as(c), c[:, None]
        return c, None

    def token_embed(self, idx, frac, t0: int = 0, t1: int | None = None):
        t1 = self.n_tok if t1 is None else t1
        n = idx.shape[0]
        lay = self.layout
        i = idx.long().clamp(min=0).clamp(max=lay.count - 1)
        f = frac.to(self.value_emb.dtype)
        lo = lay.offset + i
        hi = lay.offset + (i + 1).clamp(max=lay.count - 1)
        vals = self.tok_vals[t0:t1].clamp(min=0)
        pad = (self.tok_vals[t0:t1] >= 0).to(f.dtype)
        cols = torch.stack([lo[:, vals], hi[:, vals]], -1)
        w = torch.stack([(1.0 - f)[:, vals] * pad, f[:, vals] * pad], -1)
        k = t1 - t0
        bag = F.embedding_bag(cols.reshape(n * k, -1), self.value_emb, per_sample_weights=w.reshape(n * k, -1), mode="sum")
        return bag.view(n, k, self.d)

    def decode(self, x0, ckv, prev):
        x = torch.cat([x0[:, None].to(prev.dtype), prev[:, :-1]], 1) + self.pos.to(prev.dtype)
        for blk in self.blocks:
            x = blk(x, None if ckv is None else blk.cross_kv(ckv))
        return self.ln(x)

    def token_logits(self, h, t0: int = 0, t1: int | None = None):
        t1 = self.n_tok if t1 is None else t1
        cols = self.tok_cols[t0:t1]
        w, b = self.out_w.to(h.dtype), self.out_b.to(h.dtype)
        if belief_select():
            flat = cols.reshape(-1)
            w, b = w.index_select(1, flat).view(w.shape[0], *cols.shape), b.index_select(0, flat).view(cols.shape)
        else:
            w, b = w[:, cols], b[cols]
        return torch.einsum("ntd,dtw->ntw", h, w) + b

    def logits(self, gr, idx, frac):
        x0, ckv = self.start(gr)
        h = self.decode(x0, ckv, self.token_embed(idx, frac))
        n = gr.shape[0]
        flat = self.token_logits(h).reshape(n, -1)
        return flat.index_select(1, self.col_pos) if belief_select() else flat[:, self.col_pos]

    def value_nll(self, gr, y: BeliefTarget):
        return self.layout.ce(self.logits(gr, y.idx, y.frac), y.idx, y.frac)

    def nll(self, gr, y: BeliefTarget):
        m = y.mask.bool()
        if m.dim() == 1:
            m = m[:, None].expand(-1, self.layout.values)
        return (self.value_nll(gr, y) * m.float()).sum(-1)

    def loss(self, gr, y: BeliefTarget):
        m = y.mask.bool()
        if m.dim() == 1:
            m = m[:, None].expand(-1, self.layout.values)
        m = m.float()
        return (self.value_nll(gr, y) * m).sum() / m.sum().clamp_min(1.0)

    @torch.no_grad()
    def sample(self, gr, m: int = 1, temp: float = 1.0, generator=None, generators=None, noise=None):
        n = gr.shape[0]
        if generators is not None and len(generators) != n:
            raise ValueError(f"belief sample: {len(generators)} generators for {n} rows")
        rows = n * m
        if belief_kernel.check(self, gr.device) == "fused":
            if noise is None and temp > 0:
                noise = self.sample_noise(rows, m, gr.device, generator, generators)
            return belief_kernel.sample(self, gr, m, temp, noise).view(n, m, -1)
        x0, ckv = self.start(gr.repeat_interleave(m, 0))
        ckvs = [blk.cross_kv(ckv) if ckv is not None else None for blk in self.blocks]
        heads, dh = self.cfg.heads, self.d // self.cfg.heads
        caches = [(x0.new_zeros(rows, heads, self.n_tok, dh), x0.new_zeros(rows, heads, self.n_tok, dh)) for _ in self.blocks]
        out = torch.zeros(rows, self.layout.values, dtype=torch.long, device=gr.device)
        x = x0
        zero = torch.zeros(rows, self.layout.values, dtype=x0.dtype, device=gr.device)
        for t, (a, b) in enumerate(self.ranges):
            h = (x + self.pos[t].to(x.dtype))[:, None]
            for blk, cache, kv in zip(self.blocks, caches, ckvs):
                h = blk.step(h, cache, t, kv)
            flat = self.token_logits(self.ln(h), t, t + 1)[:, 0]
            lg = self.value_logits(flat, t, a, b)
            if temp <= 0:
                pick = lg.argmax(-1)
            else:
                if noise is not None:
                    bmax = lg.shape[-1]
                    u = noise[rows * a * bmax:rows * b * bmax].view(lg.shape)
                elif generators is not None:
                    u = torch.cat([torch.empty((m,) + tuple(lg.shape[1:]), dtype=torch.float32, device=g.device).uniform_(1e-6, 1.0 - 1e-6, generator=g)
                                   for g in generators]).to(lg.device)
                else:
                    ud = lg.device if generator is None else generator.device
                    u = torch.empty(lg.shape, dtype=torch.float32, device=ud).uniform_(1e-6, 1.0 - 1e-6, generator=generator).to(lg.device)
                pick = (F.log_softmax(lg, -1) / temp - torch.log(-torch.log(u))).argmax(-1)
            out[:, a:b] = pick
            if t + 1 < self.n_tok:
                x = self.token_embed(out, zero, t, t + 1)[:, 0]
        return out.view(n, m, -1)

    def sample_noise(self, rows: int, m: int, device, generator=None, generators=None):
        bmax = max(self.layout.bins)
        gens = [generator] if generators is None else generators
        each = rows if generators is None else m
        devs = {device if g is None else g.device for g in gens}
        if len(devs) != 1:
            raise ValueError("belief sample: generators on more than one device")
        u = torch.empty(rows * self.layout.values * bmax, dtype=torch.float32, device=devs.pop())
        for a, b in self.ranges:
            size = each * (b - a) * bmax
            for i, g in enumerate(gens):
                at = rows * a * bmax + i * size
                u[at:at + size].uniform_(1e-6, 1.0 - 1e-6, generator=g)
        return u.to(device)

    def value_logits(self, flat, t: int, a: int, b: int):
        c0 = self.layout.offset[a]
        cols = self.value_cols[a:b] - c0
        lg = flat.float()[:, cols]
        return lg.masked_fill(~self.value_ok[a:b], float("-inf"))

    def normalize_bins(self, bins):
        v = torch.arange(self.layout.values, device=bins.device)
        return self.nrep[v, bins.long().clamp(min=0).clamp(max=self.layout.count - 1)]

    def normalize_target(self, y: BeliefTarget):
        i = y.idx.long().clamp(min=0).clamp(max=self.layout.count - 1)
        j = (i + 1).clamp(max=self.layout.count - 1)
        v = torch.arange(self.layout.values, device=i.device)
        f = y.frac.float()
        return (1.0 - f) * self.nrep[v, i] + f * self.nrep[v, j]

    def vector(self, values):
        return self.vec(values.to(self.vec.l1.weight.dtype))

    def draw(self, gr, rate: float, generator=None, cache: dict | None = None):
        if cache is not None and "s" in cache:
            if "rng" in cache:
                rng_set(cache["rng"], generator, gr.device)
            return cache["s"], cache["pick"]
        with torch.no_grad():
            s = self.normalize_bins(self.sample(gr.detach(), 1, 1.0, generator)[:, 0])
        pick = torch.rand(gr.shape[0], generator=generator, device=gr.device) < rate
        if cache is not None:
            cache.update(s=s, pick=pick, rng=rng_get(generator, gr.device))
        return s, pick

    @torch.no_grad()
    def draw_batch(self, gr, parts: int, rate: float, seek):
        n, bmax = gr.shape[0], max(self.layout.bins)
        each = n // parts
        noise = torch.empty(n * self.layout.values * bmax, dtype=torch.float32, device=gr.device)
        picks = []
        for i in range(parts):
            seek(i)
            for a, b in self.ranges:
                size = each * (b - a) * bmax
                at = n * a * bmax + i * size
                noise[at:at + size].uniform_(1e-6, 1.0 - 1e-6)
            picks.append(torch.rand(each, device=gr.device) < rate)
        return self.normalize_bins(self.sample(gr, 1, 1.0, noise=noise)[:, 0]), torch.cat(picks)

    def condition(self, gr, y: BeliefTarget, rate: float, generator=None, cache: dict | None = None):
        values = self.normalize_target(y)
        if rate > 0:
            s, pick = self.draw(gr, rate, generator, cache)
            values = torch.where(pick[:, None], s, values)
        return self.vector(values)
