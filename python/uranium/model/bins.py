import torch
import torch.nn as nn
import torch.nn.functional as F

from uranium.env import env_choice

KIND_RESOURCE, KIND_SUPPLY, KIND_UPGRADE, KIND_TECH, KIND_COUNT, KIND_EVENT = range(6)
PRIV_KINDS = ((KIND_RESOURCE, 2), (KIND_SUPPLY, 3), (KIND_UPGRADE, 63), (KIND_TECH, 47), (KIND_COUNT, 268))
PRIV_VALUES = 383
EVENTS = 4
BELIEF_VALUES = PRIV_VALUES + EVENTS
LOG_BINS = 64
UPGRADE_BINS = 4
BINARY_BINS = 2
MAP_BINS = 16
BIN_CE = "URANIUM_BIN_CE"
BIN_CE_MODES = ("groups", "fused")
FUSED_BUCKETS = 8


def priv_kinds() -> list[int]:
    return [k for k, n in PRIV_KINDS for _ in range(n)]


def priv_bins(count_bins: list[int]) -> list[int]:
    if len(count_bins) != 268:
        raise ValueError(f"count bins: {len(count_bins)} values, privileged has 268 unit counts (035 §2.1)")
    per = {KIND_RESOURCE: LOG_BINS, KIND_SUPPLY: LOG_BINS, KIND_UPGRADE: UPGRADE_BINS, KIND_TECH: BINARY_BINS}
    out, c = [], iter(count_bins)
    for k in priv_kinds():
        out.append(next(c) if k == KIND_COUNT else per[k])
    return out


def belief_bins(count_bins: list[int]) -> list[int]:
    return priv_bins(count_bins) + [BINARY_BINS] * EVENTS


def belief_kinds() -> list[int]:
    return priv_kinds() + [KIND_EVENT] * EVENTS


def bin_ce_mode() -> str:
    return env_choice(BIN_CE, BIN_CE_MODES, "groups")


def pad_buckets(bins: list[int], most: int) -> list[int]:
    sizes = sorted(set(bins))
    n, k = len(sizes), min(most, len(set(bins)))
    cnt = [0]
    for b in sizes:
        cnt.append(cnt[-1] + bins.count(b))
    cost = [[float("inf")] * (n + 1) for _ in range(k + 1)]
    cut = [[0] * (n + 1) for _ in range(k + 1)]
    cost[0][0] = 0
    for g in range(1, k + 1):
        for j in range(g, n + 1):
            for i in range(g - 1, j):
                v = cost[g - 1][i] + (cnt[j] - cnt[i]) * sizes[j - 1]
                if v < cost[g][j]:
                    cost[g][j], cut[g][j] = v, i
    tops, j = [], n
    for g in range(k, 0, -1):
        tops.append(sizes[j - 1])
        j = cut[g][j]
    return tops[::-1]


class BinLayout(nn.Module):
    def __init__(self, bins: list[int]):
        super().__init__()
        if not bins or any(int(b) < 2 for b in bins):
            raise ValueError("every value needs at least 2 bins (035 §2.1)")
        self.bins = [int(b) for b in bins]
        self.values = len(self.bins)
        off = [0]
        for b in self.bins:
            off.append(off[-1] + b)
        self.width = off[-1]
        self.starts = off[:-1]
        self.register_buffer("offset", torch.tensor(off[:-1], dtype=torch.long), persistent=False)
        self.register_buffer("count", torch.tensor(self.bins, dtype=torch.long), persistent=False)
        self.groups = sorted(set(self.bins))
        perm = []
        for i, b in enumerate(self.groups):
            vals = [v for v, x in enumerate(self.bins) if x == b]
            perm += vals
            self.register_buffer(f"vals{i}", torch.tensor(vals, dtype=torch.long), persistent=False)
            self.register_buffer(f"cols{i}", torch.tensor([[off[v] + j for j in range(b)] for v in vals], dtype=torch.long), persistent=False)
        inv = [0] * len(perm)
        for i, v in enumerate(perm):
            inv[v] = i
        self.register_buffer("inv", torch.tensor(inv, dtype=torch.long), persistent=False)
        col_value = [v for v, b in enumerate(self.bins) for _ in range(b)]
        self.register_buffer("col_value", torch.tensor(col_value, dtype=torch.long), persistent=False)
        tops = pad_buckets(self.bins, FUSED_BUCKETS)
        home = [min(t for t in tops if t >= b) for b in self.bins]
        self.fused_shapes, fperm, fcols = [], [], []
        for i, top in enumerate(tops):
            vals = [v for v, t in enumerate(home) if t == top]
            fperm += vals
            fcols += [off[v] + (j if j < self.bins[v] else 0) for v in vals for j in range(top)]
            self.fused_shapes.append((len(vals), top))
            self.register_buffer(f"fpad{i}", torch.tensor([[float("-inf") if j >= self.bins[v] else 0.0 for j in range(top)] for v in vals]),
                                 persistent=False)
        finv = [0] * len(fperm)
        for i, v in enumerate(fperm):
            finv[v] = i
        self.register_buffer("fcols", torch.tensor(fcols, dtype=torch.long), persistent=False)
        self.register_buffer("finv", torch.tensor(finv, dtype=torch.long), persistent=False)
        self.register_buffer("fperm", torch.tensor(fperm, dtype=torch.long), persistent=False)
        self.register_buffer("ftop", torch.tensor([self.bins[v] - 1 for v in fperm], dtype=torch.long), persistent=False)

    def fused_parts(self):
        for i, s in enumerate(self.fused_shapes):
            yield s, getattr(self, f"fpad{i}")

    def parts(self):
        for i, b in enumerate(self.groups):
            yield b, getattr(self, f"vals{i}"), getattr(self, f"cols{i}")

    def _join(self, chunks):
        return torch.cat(chunks, -1)[..., self.inv]

    def log_probs(self, logits):
        return [(vals, F.log_softmax(logits[..., cols].float(), -1)) for _, vals, cols in self.parts()]

    def ce(self, logits, idx, frac):
        if bin_ce_mode() == "fused":
            return self.ce_fused(logits, idx, frac)
        return self.ce_groups(logits, idx, frac)

    def ce_fused(self, logits, idx, frac):
        counts = [n for n, _ in self.fused_shapes]
        pieces = logits.index_select(-1, self.fcols).split([n * b for n, b in self.fused_shapes], -1)
        i = idx.index_select(-1, self.fperm).long().clamp(min=0).clamp(max=self.ftop)
        ij = torch.stack([i, (i + 1).clamp(max=self.ftop)], -1)
        lp = [F.log_softmax(torch.add(g.unflatten(-1, shape), pad), -1).gather(-1, k)
              for g, k, (shape, pad) in zip(pieces, ij.split(counts, -2), self.fused_parts())]
        f = frac.index_select(-1, self.fperm).float()
        ce = -(torch.stack([1.0 - f, f], -1) * torch.cat(lp, -2)).sum(-1)
        return ce.index_select(-1, self.finv)

    def ce_groups(self, logits, idx, frac):
        out = []
        for b, vals, cols in self.parts():
            lp = F.log_softmax(logits[..., cols].float(), -1)
            i = idx[..., vals].long().clamp(0, b - 1)
            f = frac[..., vals].float()
            lo = lp.gather(-1, i[..., None]).squeeze(-1)
            hi = lp.gather(-1, (i + 1).clamp(max=b - 1)[..., None]).squeeze(-1)
            out.append(-((1.0 - f) * lo + f * hi))
        return self._join(out)

    def sample(self, logits, temp: float = 1.0, generator=None):
        out = []
        for b, vals, cols in self.parts():
            lg = logits[..., cols].float()
            if temp <= 0:
                out.append(lg.argmax(-1))
                continue
            u = torch.empty(lg.shape, dtype=torch.float32, device=lg.device).uniform_(1e-6, 1.0 - 1e-6, generator=generator)
            out.append((F.log_softmax(lg, -1) / temp - torch.log(-torch.log(u))).argmax(-1))
        return self._join(out)

    def expected(self, logits):
        out = []
        for b, vals, cols in self.parts():
            p = F.softmax(logits[..., cols].float(), -1)
            out.append((p * torch.arange(b, device=p.device, dtype=p.dtype)).sum(-1))
        return self._join(out)

    def table(self, rows: list[list[float]], fill: float = 0.0) -> torch.Tensor:
        if len(rows) != self.values or any(len(r) != b for r, b in zip(rows, self.bins)):
            raise ValueError("per-bin table does not match the bin layout")
        m = max(self.bins)
        return torch.tensor([list(r) + [fill] * (m - len(r)) for r in rows], dtype=torch.float32)
