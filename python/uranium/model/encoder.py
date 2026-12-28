import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from uranium.device import ENCODER_PART, train_compiled
from uranium.env import env_choice
from uranium.kernels import MASKED, entity_attn_requested, pack
from uranium.kernels.feed import drop_mask_on, drop_masks
from uranium.model.batch import PER_ENTITY, ObsBatch
from uranium.model.config import UraniumNetConfig
from uranium.model.layers import DownBlock, FeedForward, Mlp, ResBlock, Stem, simnorm

OWNER_SELF, OWNER_ENEMY, OWNER_NEUTRAL = 0, 1, 2
GROUPS = (OWNER_SELF, OWNER_ENEMY, OWNER_NEUTRAL)
CELL_DOWN = 16
EMA_WIDTH = 32
EMA_SPAN = "URANIUM_TRAIN_EMA_SPAN"
EMA_SPANS = ("off", "2", "4", "8")
ENTITY_SPLIT = "URANIUM_TRAIN_ENTITY_SPLIT"
ENTITY_SPLITS = ("off", "2", "4")
SPLIT_FLOOR = "URANIUM_TRAIN_SPLIT_FLOOR"
SPLIT_FLOORS = ("off", "192")
SPLIT_WIDTH = 64
STEM_PAD = "URANIUM_STEM_PAD"
STEM_CHANNELS = 8


@dataclass
class Split:
    order: torch.Tensor
    widths: tuple


def entity_split() -> int:
    v = env_choice(ENTITY_SPLIT, ENTITY_SPLITS, "off")
    return 0 if v == "off" else int(v)


def ema_span() -> int:
    v = env_choice(EMA_SPAN, EMA_SPANS, "off")
    return 1 if v == "off" else int(v)


def split_floor() -> int:
    v = env_choice(SPLIT_FLOOR, SPLIT_FLOORS, "off")
    return 0 if v == "off" else int(v)


def split_rows(n: np.ndarray, width: int, groups: int, device) -> Split | None:
    n = np.asarray(n).reshape(-1)
    if groups < 2 or n.size % groups:
        return None
    order = np.ascontiguousarray(np.argsort(n, kind="stable"), dtype=np.int64)
    top = n[order].reshape(groups, -1).max(1)
    floor = split_floor()
    floor = floor if floor < width else 0
    widths = tuple(min(width, max(floor, -(-max(1, int(k)) // SPLIT_WIDTH) * SPLIT_WIDTH)) for k in top[:-1]) + (width,)
    if widths[0] == width:
        return None
    idx = torch.from_numpy(order)
    return Split(idx.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else idx, widths)


def stem_pad(channels: int) -> int:
    return -channels % STEM_CHANNELS if env_choice(STEM_PAD, ("off", "on"), "off") == "on" else 0


@dataclass
class Encoded:
    x: torch.Tensor
    e: torch.Tensor
    s8: torch.Tensor
    skips: list
    c: torch.Tensor
    s_raw: torch.Tensor


class EntityLayer(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = FeedForward(d, ffn, dropout)
        self.heads = heads

    def qkv(self, x):
        b, n, d = x.shape
        h = self.heads
        y = self.ln1(x)
        return tuple(f(y).view(b, n, h, d // h).transpose(1, 2) for f in (self.q, self.k, self.v))


def distance_buckets(pos, owner, buckets: int):
    p = pos.float()
    dist = (p[:, :, None, :] - p[:, None, :, :]).pow(2).sum(3).sqrt()
    log_d = torch.log2(dist + 1.0).floor().clamp(0, buckets - 1).long()
    same = owner[:, :, None] == owner[:, None, :]
    return same.long() * buckets + log_d


class EntityEncoder(nn.Module):
    def __init__(self, cfg: UraniumNetConfig):
        super().__init__()
        inp, c = cfg.input, cfg.entity
        d = c.d_model
        self.unit_type = nn.Embedding(inp.unit_types, c.unit_type_emb)
        self.owner = nn.Embedding(inp.owners, c.owner_emb)
        self.order = nn.Embedding(inp.orders, c.order_emb)
        self.last_action = nn.Embedding(inp.actions, c.last_action_emb)
        self.input = nn.Linear(c.unit_type_emb + c.owner_emb + c.order_emb + c.last_action_emb + inp.entity_cont, d)
        self.gather = nn.Linear(cfg.spatial.stages[-1], d)
        self.layers = nn.ModuleList(EntityLayer(d, c.heads, c.ffn, c.dropout) for _ in range(c.layers))
        self.ln_out = nn.LayerNorm(d)
        self.bias_table = nn.Parameter(torch.randn(2 * c.distance_buckets, c.layers * c.heads) * 0.02) if c.distance_bias else None
        self.heads = c.heads
        self.buckets = c.distance_buckets

    def embed(self, obs: ObsBatch):
        cat = obs.entity_cat
        x = torch.cat([self.unit_type(cat[..., 0]), self.owner(cat[..., 1]), self.order(cat[..., 2]), self.last_action(cat[..., 3]), obs.entity_cont.to(self.input.weight.dtype)], 2)
        return self.input(x)

    def use_kernel(self, x) -> bool:
        return self.kernel_on(x.device, x.shape[-1])

    def kernel_on(self, device, d: int) -> bool:
        if self.bias_table is None or device.type != "cuda" or entity_attn_requested() != "fused":
            return False
        from uranium.kernels.attention import HEAD_DIM, MAX_TABLE_ROWS, require

        return d // self.heads == HEAD_DIM and self.bias_table.shape[0] <= MAX_TABLE_ROWS and require(device)

    def mask_kernel_fits(self) -> bool:
        f = self.layers[0].ffn
        return 0 < f.dropout.p < 1 and f.l1.weight.shape[0] % 8 == 0

    def split_masks(self, rows: int, n: int, device, split: Split) -> list | None:
        drop = self.layers[0].ffn.dropout
        w = self.layers[0].ffn.l1.weight
        if drop.training and self.mask_kernel_fits() and drop_mask_on(device):
            dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else w.dtype
            return [list(g.unbind()) for g in drop_masks(split.order, split.widths, n, w.shape[0], drop.p, len(self.layers), dtype)]
        keep = self.drop_masks(rows, n, device)
        size = rows // len(split.widths)
        return None if keep is None else [[m[split.order[i * size:(i + 1) * size], :k] for m in keep] for i, k in enumerate(split.widths)]

    def drop_masks(self, rows: int, n: int, device) -> list | None:
        drop = self.layers[0].ffn.dropout
        if not (drop.training and drop.p > 0):
            return None
        w = self.layers[0].ffn.l1.weight
        on = torch.is_autocast_enabled(device.type)
        ones = torch.ones((rows, n, w.shape[0]), dtype=torch.get_autocast_dtype(device.type) if on else w.dtype, device=device)
        with torch.no_grad():
            return [F.dropout(ones, drop.p) != 0 for _ in self.layers]

    def forward(self, e0, obs: ObsBatch, fused: bool | None = None, keep: list | None = None):
        mask = obs.entity_mask
        x = e0
        h = self.heads
        bucket = distance_buckets(obs.entity_pos, obs.entity_cat[..., 1], self.buckets) if self.bias_table is not None else None
        fused = self.use_kernel(x) if fused is None else fused
        if fused:
            from uranium.kernels.attention import fused as attn_bias

            b8 = bucket.to(torch.uint8)
        for l, layer in enumerate(self.layers):
            q, k, v = layer.qkv(x)
            if fused:
                a = attn_bias(q, k, v, b8, self.bias_table[:, l * h:(l + 1) * h], mask)
            else:
                add = torch.zeros((), device=x.device) if bucket is None else F.embedding(bucket, self.bias_table[:, l * h:(l + 1) * h]).permute(0, 3, 1, 2)
                add = add + torch.where(mask, 0.0, MASKED)[:, None, None, :]
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=add.to(q.dtype))
            b, _, n, dh = a.shape
            x = x + layer.o(a.transpose(1, 2).reshape(b, n, h * dh))
            x = x + layer.ffn(layer.ln2(x), None if keep is None else keep[l])
        return self.ln_out(x)


def cell8(cell, side: int):
    y, x = cell // side, cell % side
    small = side // CELL_DOWN
    return (y // CELL_DOWN) * small + x // CELL_DOWN


class SpatialEncoder(nn.Module):
    def __init__(self, cfg: UraniumNetConfig):
        super().__init__()
        s = cfg.spatial
        self.scatter = nn.Linear(cfg.entity.d_model, s.scatter_channels)
        self.stem = Stem(cfg.input.spatial_channels + s.scatter_channels, s.stem_channels)
        downs, c_in = [], s.stem_channels
        for c_out in s.stages:
            downs.append(DownBlock(c_in, c_out))
            c_in = c_out
        self.downs = nn.ModuleList(downs)
        self.bottleneck = nn.ModuleList(ResBlock(c_in) for _ in range(s.bottleneck))

    def scatter_mean(self, e0, obs: ObsBatch, side: int):
        b, n, _ = e0.shape
        v = self.scatter(e0)
        m = obs.entity_mask.to(v.dtype)[..., None]
        v = v * m
        ch = v.shape[2]
        cells = obs.entity_cell.long()[..., None]
        total = torch.zeros(b, side * side, ch, dtype=v.dtype, device=v.device).scatter_add(1, cells.expand(b, n, ch), v)
        count = torch.zeros(b, side * side, 1, dtype=v.dtype, device=v.device).scatter_add(1, cells, m)
        return (total / count.clamp_min(1.0)).transpose(1, 2).reshape(b, ch, side, side)

    def forward(self, e0, obs: ObsBatch):
        sp = obs.spatial
        side = sp.shape[-1]
        parts = [sp.to(e0.dtype), self.scatter_mean(e0, obs, side)]
        pad = stem_pad(self.stem.conv.in_channels)
        if pad:
            parts.append(sp.new_zeros((sp.shape[0], pad, side, side), dtype=e0.dtype))
        x = self.stem(torch.cat(parts, 1), pad)
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
        for r in self.bottleneck:
            x = r(x)
        return x, skips[:3]


class ScalarEncoder(nn.Module):
    def __init__(self, cfg: UraniumNetConfig):
        super().__init__()
        inp, c = cfg.input, cfg.scalar
        self.cont = Mlp(inp.scalar, c.hidden, c.hidden)
        self.race = nn.Embedding(inp.races, c.race_emb)
        self.map_family = nn.Embedding(inp.map_families, c.map_family_emb)
        self.start_loc = nn.Embedding(inp.start_locs, c.start_loc_emb)
        self.out = nn.Linear(c.hidden + c.race_emb + c.map_family_emb + c.start_loc_emb, c.hidden)
        self.unknown = nn.Parameter(torch.zeros(inp.actions))
        self.actions = inp.actions

    def last_action(self, obs: ObsBatch):
        s = obs.scalar
        a = self.actions
        tail = torch.where(obs.last_action_unknown[:, None], self.unknown.to(s.dtype), s[:, -a:])
        return torch.cat([s[:, :-a], tail], 1)

    def forward(self, obs: ObsBatch):
        sc = obs.scalar_cat
        cont = F.relu(self.cont(self.last_action(obs).to(self.out.weight.dtype)))
        return F.relu(self.out(torch.cat([cont, self.race(sc[:, 0]), self.map_family(sc[:, 1]), self.start_loc(sc[:, 2])], 1)))


class GroupPool(nn.Module):
    def __init__(self, cfg: UraniumNetConfig):
        super().__init__()
        d, s = cfg.entity.d_model, cfg.summary
        self.counts = (s.queries, s.queries, s.neutral_queries)
        self.query = nn.Parameter(torch.randn(sum(self.counts), d) / math.sqrt(d))
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(2 * s.queries * d, s.pool)
        self.out_neutral = nn.Linear(s.neutral_queries * d, s.neutral)
        self.heads = cfg.entity.heads

    def forward(self, e, obs: ObsBatch):
        b, n, d = e.shape
        h, dh = self.heads, d // self.heads
        owner = obs.entity_cat[..., 1]
        sets = [(owner == g) & obs.entity_mask for g in GROUPS]
        k = self.k(e).view(b, n, h, dh).transpose(1, 2)
        v = self.v(e).view(b, n, h, dh).transpose(1, 2)
        q = self.query.to(k.dtype).view(-1, h, dh).transpose(0, 1)
        rows = torch.cat([s[:, None].expand(b, c, n) for s, c in zip(sets, self.counts)], 1)
        scores = (q[None] @ k.transpose(2, 3)).float() / math.sqrt(dh)
        w = torch.softmax(scores.masked_fill(~rows[:, None], MASKED), 3)
        w = w * rows.any(2).to(w.dtype)[:, None, :, None]
        pooled = (w.to(v.dtype) @ v).transpose(1, 2)
        split = 2 * self.counts[0]
        oe = self.out(pooled[:, :split].reshape(b, -1))
        ne = self.out_neutral(pooled[:, split:].reshape(b, -1))
        count = torch.stack([torch.log1p(s.sum(1).to(oe.dtype)) for s in sets], 1)
        return torch.cat([oe, ne, count], 1)


class Encoder(nn.Module):
    def __init__(self, cfg: UraniumNetConfig):
        super().__init__()
        s = cfg.summary
        side = cfg.input.map_size // CELL_DOWN
        c8 = cfg.spatial.stages[-1]
        self.entity = EntityEncoder(cfg)
        self.spatial = SpatialEncoder(cfg)
        self.scalar = ScalarEncoder(cfg)
        self.pool = GroupPool(cfg)
        self.map = nn.Linear(c8 * side * side, s.map)
        self.x = nn.Linear(s.pool + s.neutral + 3 + s.map + cfg.scalar.hidden, s.x)
        self.x_norm = nn.LayerNorm(s.x)
        self.part_norm = s.part_norm
        self.simnorm = s.simnorm
        inp = cfg.input
        self.s_raw_cols = (slice(0, 5), slice(inp.scalar - inp.actions - inp.observed_types, inp.scalar - inp.actions))

    def s_raw(self, obs: ObsBatch):
        return torch.cat([obs.scalar[:, c] for c in self.s_raw_cols], 1)

    def front(self, obs: ObsBatch):
        e0 = self.entity.embed(obs)
        s8, skips = self.spatial(e0, obs)
        side = obs.spatial.shape[-1]
        b, ch = s8.shape[:2]
        flat = s8.flatten(2)
        idx = cell8(obs.entity_cell.long(), side)
        g = flat.gather(2, idx[:, None, :].expand(b, ch, idx.shape[1])).transpose(1, 2)
        return e0 + self.entity.gather(g), s8, skips

    def summary(self, pooled, s8, c, dtype):
        parts = [pooled, self.map(s8.flatten(1)), c.to(dtype)]
        if self.part_norm:
            parts = [F.layer_norm(p, p.shape[-1:], eps=self.x_norm.eps) for p in parts]
        z = torch.cat(parts, 1)
        return simnorm(self.x_norm(self.x(z)), self.simnorm)

    def forward(self, obs: ObsBatch, lengths=None) -> Encoded:
        if not self.training and not torch.is_grad_enabled() and pack.wanted(self.entity, obs.spatial.device, lengths):
            e_in, s8, skips = self.front(obs)
            return Encoded(*self.back(pack.encode(self.entity, e_in, obs, lengths), obs, s8, skips))
        fn = train_compiled(ENCODER_PART, _encode) if obs.spatial.is_cuda and torch.is_grad_enabled() else None
        if fn is None:
            x, e, s8, skips, c, s_raw = _encode(self, obs, None)
        else:
            x, e, s8, skips, c, s_raw = fn(self, obs, self.entity.kernel_on(obs.spatial.device, self.entity.input.out_features))
        return Encoded(x=x, e=e, s8=s8, skips=list(skips), c=c, s_raw=s_raw)

    def back(self, e, obs: ObsBatch, s8, skips):
        c = self.scalar(obs)
        x = self.summary(self.pool(e, obs), s8, c, e.dtype)
        return x, e, s8, skips, c, self.s_raw(obs)

    def split_forward(self, obs: ObsBatch, split: Split) -> Encoded:
        dev = obs.entity_mask.device
        rows, width = obs.entity_mask.shape
        on = obs.spatial.is_cuda and torch.is_grad_enabled()
        front, part, out = (((train_compiled(ENCODER_PART, f, f.__name__) if on else None) or f) for f in (_split_front, _split_part, _split_out))
        fused = self.entity.kernel_on(dev, self.entity.input.out_features)
        keep = self.entity.split_masks(rows, width, dev, split)
        e_in, s8, skips, c, s_raw = front(self, obs)
        size = rows // len(split.widths)
        es, ps = [], []
        for i, k in enumerate(split.widths):
            idx = split.order[i * size:(i + 1) * size]
            sub = replace(obs, **{f: getattr(obs, f)[idx, :k] for f in PER_ENTITY})
            e, p = part(self, e_in[idx, :k], sub, fused, None if keep is None else keep[i])
            es.append(e if k == width else F.pad(e, (0, 0, 0, width - k)))
            ps.append(p)
        back = torch.empty_like(split.order).scatter_(0, split.order, torch.arange(rows, device=dev))
        e = torch.cat(es).index_select(0, back)
        return Encoded(x=out(self, torch.cat(ps).index_select(0, back), s8, c, e[0, 0]), e=e, s8=s8, skips=list(skips), c=c, s_raw=s_raw)

    def grouped_x(self, obs: ObsBatch, n: np.ndarray, group: int):
        rows, width = obs.entity_mask.shape
        k_all = min(width, max(1, int(n.max())))
        obs = replace(obs, **{f: getattr(obs, f)[:, :k_all] for f in PER_ENTITY})
        e_in, s8, _ = self.front(obs)
        c = self.scalar(obs)
        order = np.argsort(n, kind="stable")
        dev = obs.entity_mask.device
        pooled, dtype = None, None
        for a in range(0, rows, group):
            pick = order[a:a + group]
            k = min(k_all, max(1, int(n[pick[-1]])))
            idx = torch.from_numpy(np.ascontiguousarray(pick, dtype=np.int64))
            idx = idx.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else idx
            sub = replace(obs, **{f: getattr(obs, f)[idx, :k] for f in PER_ENTITY})
            e = self.entity(e_in[idx, :k], sub)
            p = self.pool(e, sub)
            if pooled is None:
                pooled, dtype = p.new_empty((rows,) + tuple(p.shape[1:])), e.dtype
            pooled[idx] = p
        return self.summary(pooled, s8, c, dtype)

    def grouped_static(self, obs: ObsBatch, n: np.ndarray, group: int, fns: tuple):
        front, rows_of, out = fns
        rows, width = obs.entity_mask.shape
        dev = obs.entity_mask.device
        fused = self.entity.kernel_on(dev, self.entity.input.out_features)
        e_in, s8, c = front(self, obs)
        order = np.ascontiguousarray(np.argsort(n, kind="stable"), dtype=np.int64)
        idx_all = torch.from_numpy(order)
        idx_all = idx_all.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else idx_all
        got = []
        for a in range(0, rows, group):
            idx = idx_all[a:a + group]
            k = min(width, -(-max(1, int(n[order[min(rows, a + group) - 1]])) // EMA_WIDTH) * EMA_WIDTH)
            sub = replace(obs, **{f: getattr(obs, f)[idx, :k] for f in PER_ENTITY})
            got.append(rows_of(self, e_in[idx, :k], sub, fused))
        pooled = torch.cat([p for p, _ in got])
        pooled = torch.empty_like(pooled).index_copy_(0, idx_all, pooled)
        return out(self, pooled, s8, c, got[-1][1])


def spanned_x(enc: Encoder, parts: list, group: int, fns: tuple) -> list:
    front, rows_of, out = fns
    dev = parts[0][0].entity_mask.device
    fused = enc.entity.kernel_on(dev, enc.entity.input.out_features)
    made = [front(enc, obs) for obs, _ in parts]
    width = max(obs.entity_mask.shape[1] for obs, _ in parts)
    wide = lambda v: v if v.shape[1] == width else F.pad(v, (0, 0) * (v.dim() - 2) + (0, width - v.shape[1]))
    ents = {f: torch.cat([wide(getattr(obs, f)) for obs, _ in parts]) for f in PER_ENTITY}
    e_in = torch.cat([wide(m[0]) for m in made])
    n = np.concatenate([k for _, k in parts])
    order = np.ascontiguousarray(np.argsort(n, kind="stable"), dtype=np.int64)
    idx_all = torch.from_numpy(order)
    idx_all = idx_all.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else idx_all
    first = parts[0][0]
    whole = {f: getattr(first, f) for f in first.__dataclass_fields__ if f not in PER_ENTITY}
    got = []
    for a in range(0, n.size, group):
        idx = idx_all[a:a + group]
        k = min(width, -(-max(1, int(n[order[min(n.size, a + group) - 1]])) // EMA_WIDTH) * EMA_WIDTH)
        got.append(rows_of(enc, e_in[idx, :k], type(first)(**whole, **{f: v[idx, :k] for f, v in ents.items()}), fused))
    pooled = torch.cat([p for p, _ in got])
    pooled = torch.empty_like(pooled).index_copy_(0, idx_all, pooled)
    return [out(enc, p, m[1], m[2], got[-1][1]) for p, m in zip(pooled.split([k.size for _, k in parts]), made)]


def ema_front(enc: Encoder, obs: ObsBatch):
    e_in, s8, _ = enc.front(obs)
    return e_in, s8, enc.scalar(obs)


def ema_rows(enc: Encoder, e_in, obs: ObsBatch, fused: bool):
    e = enc.entity(e_in, obs, fused)
    return enc.pool(e, obs), e[0, 0]


def ema_out(enc: Encoder, pooled, s8, c, like):
    return enc.summary(pooled, s8, c, like.dtype)


def _encode(enc: Encoder, obs: ObsBatch, fused: bool | None):
    e_in, s8, skips = enc.front(obs)
    e = enc.entity(e_in, obs) if fused is None else enc.entity(e_in, obs, fused)
    return enc.back(e, obs, s8, skips)


def _split_front(enc: Encoder, obs: ObsBatch):
    e_in, s8, skips = enc.front(obs)
    return e_in, s8, skips, enc.scalar(obs), enc.s_raw(obs)


def _split_part(enc: Encoder, e_in, obs: ObsBatch, fused: bool, keep: list | None):
    e = enc.entity(e_in, obs, fused, keep)
    return e, enc.pool(e, obs)


def _split_out(enc: Encoder, pooled, s8, c, like):
    return enc.summary(pooled, s8, c, like.dtype)
