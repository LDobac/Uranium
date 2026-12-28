import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from uranium.kernels import MASKED

GROUP_CHANNELS = 16
GROUP_NORM_EPS = 1e-5
SIMNORM_SAT = 0.99
SIMNORM_STATS = ("max_p", "entropy", "sat", "logit_std")


class Mlp(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.l1 = nn.Linear(d_in, d_hidden)
        self.l2 = nn.Linear(d_hidden, d_out)

    def forward(self, x, lin=None):
        lin = lin or call_linear
        return lin(self.l2, F.relu(lin(self.l1, x)))


class ResMlp(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.l1 = nn.Linear(d, d)
        self.l2 = nn.Linear(d, d)

    def forward(self, x):
        return x + self.l2(F.relu(self.l1(F.relu(x))))


def call_linear(m, x):
    return m(x)


GRU_SPLIT = "split"
GRU_X = "x"
GRU_DREAMER = "dreamer"
GRU_FORMS = (GRU_SPLIT, GRU_X, GRU_DREAMER)


class GruCell(nn.Module):
    def __init__(self, d_in: int, d: int, norm: bool = False, form: str = GRU_SPLIT):
        super().__init__()
        if form not in GRU_FORMS:
            raise ValueError(f"GRU form {form!r}: expected one of {list(GRU_FORMS)} (032-R37)")
        self.form = form if norm else ""
        if self.form == GRU_DREAMER:
            self.xh = nn.Linear(d + d_in, 3 * d, bias=False)
            self.ln = nn.LayerNorm(3 * d, eps=1e-3)
        else:
            self.x = nn.Linear(d_in, 3 * d)
            self.h = nn.Linear(d, 3 * d)
        if self.form in (GRU_SPLIT, GRU_X):
            self.ln_x = nn.LayerNorm(3 * d)
        if self.form == GRU_SPLIT:
            self.ln_h = nn.LayerNorm(3 * d)
        self.norm = norm

    def linears(self) -> list:
        return [self.xh] if self.form == GRU_DREAMER else [self.x, self.h]

    def forward(self, x, h, lin=call_linear):
        if self.form == GRU_DREAMER:
            reset, cand, update = self.ln(lin(self.xh, torch.cat([h.to(x.dtype), x], -1))).chunk(3, -1)
            reset = torch.sigmoid(reset)
            cand = torch.tanh(reset * cand)
            update = torch.sigmoid(update - 1.0)
            return (update * cand + (1.0 - update) * h).to(h.dtype)
        if self.form == GRU_SPLIT:
            gx = self.ln_x(lin(self.x, x)).chunk(3, -1)
            gh = self.ln_h(lin(self.h, h)).chunk(3, -1)
        elif self.form == GRU_X:
            gx = self.ln_x(lin(self.x, x)).chunk(3, -1)
            gh = lin(self.h, h).chunk(3, -1)
        else:
            gx = lin(self.x, x).chunk(3, -1)
            gh = lin(self.h, h).chunk(3, -1)
        r = torch.sigmoid(gx[0] + gh[0])
        z = torch.sigmoid(gx[1] + gh[1])
        cand = torch.tanh(gx[2] + r * gh[2])
        return (z * h + (1.0 - z) * cand).to(h.dtype)


class FeedForward(nn.Module):
    def __init__(self, d: int, ffn: int, dropout: float = 0.0):
        super().__init__()
        self.l1 = nn.Linear(d, ffn)
        self.l2 = nn.Linear(ffn, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, keep=None):
        y = F.gelu(self.l1(x))
        y = self.dropout(y) if keep is None else y.masked_fill(~keep, 0.0) * (1.0 / (1.0 - self.dropout.p))
        return self.l2(y)


def zero_linear(d_in: int, d_out: int) -> nn.Linear:
    lin = nn.Linear(d_in, d_out)
    with torch.no_grad():
        lin.weight.zero_()
        lin.bias.zero_()
    return lin


def group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(channels // GROUP_CHANNELS, channels, eps=GROUP_NORM_EPS, affine=True)


def conv3x3(c_in: int, c_out: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1)


class Stem(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = conv3x3(c_in, c_out)
        self.norm = group_norm(c_out)

    def forward(self, x, pad: int = 0):
        c = self.conv
        y = F.conv2d(x, F.pad(c.weight, (0, 0, 0, 0, 0, pad)), c.bias, c.stride, c.padding) if pad else c(x)
        return F.relu(self.norm(y))


class DownBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = conv3x3(c_in, c_out, 2)
        self.norm = group_norm(c_out)
        self.c1 = conv3x3(c_out, c_out)
        self.n1 = group_norm(c_out)
        self.c2 = conv3x3(c_out, c_out)

    def forward(self, x):
        x = F.relu(self.norm(self.conv(x)))
        return x + self.c2(F.relu(self.n1(self.c1(x))))


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.n0 = group_norm(c)
        self.c1 = conv3x3(c, c)
        self.n1 = group_norm(c)
        self.c2 = conv3x3(c, c)

    def forward(self, x):
        return x + self.c2(F.relu(self.n1(self.c1(F.relu(self.n0(x))))))


def masked_log_softmax(logits, allowed):
    return F.log_softmax(logits.float().masked_fill(~allowed, MASKED), -1)


def gumbel_argmax(logp, temp: float, generator=None):
    if temp <= 0:
        return logp.argmax(-1)
    u = torch.empty(logp.shape, dtype=torch.float32, device=logp.device).uniform_(1e-6, 1.0 - 1e-6, generator=generator)
    return (logp - torch.log(-torch.log(u))).argmax(-1)


def tempered(logp, temp: float):
    if temp <= 0 or abs(temp - 1.0) < 1e-6:
        return logp
    return F.log_softmax(logp / temp, -1)


def pick(logp, choice):
    return logp.gather(-1, choice.unsqueeze(-1)).squeeze(-1)


def entropy(logp):
    return -(logp.exp() * logp).sum(-1)


def simnorm(x, group: int):
    shape = x.shape
    return F.softmax(x.float().view(*shape[:-1], shape[-1] // group, group), -1).view(shape)


@torch.no_grad()
def simnorm_sums(p, group: int, rows):
    s = p.shape[0]
    q = p.detach().float().reshape(s, -1, p.shape[-1] // group, group)
    w = rows.detach().reshape(s, -1, 1).to(q.dtype).expand(q.shape[:3])
    top = q.amax(-1)
    lp = q.clamp_min(torch.finfo(q.dtype).tiny).log()
    ent = -(q * lp).sum(-1) / math.log(group)
    var = lp.var(-1, correction=0)
    return torch.stack([w, top * w, ent * w, (top > SIMNORM_SAT).to(q.dtype) * w, var * w], -1).sum((1, 2))


def simnorm_summary(sums) -> dict:
    n, top, ent, sat, var = (float(v) for v in sums)
    if n <= 0:
        return dict.fromkeys(SIMNORM_STATS)
    return {"max_p": top / n, "entropy": ent / n, "sat": sat / n, "logit_std": math.sqrt(max(var, 0.0) / n)}


def no_simnorm_norm(have, got) -> str | None:
    old = sorted(k for k in set(have) - set(got) if ".x_norm." in k)
    if not old:
        return None
    return f"weights have no LayerNorm ahead of SimNorm (missing {old[:3]}); checkpoints from before 032-R31 ⑤ (2026-12-14) do not load"


def load_state(module, state, where, error=RuntimeError) -> None:
    try:
        module.load_state_dict(state)
    except RuntimeError as e:
        why = no_simnorm_norm(module.state_dict(), state)
        if why is None:
            raise
        raise error(f"{where}: {why}: {e}") from None
