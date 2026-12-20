import torch
import torch.nn.functional as F

from uranium.env import env_choice
from uranium.model.layers import call_linear

WGRAD_BATCH = "URANIUM_TRAIN_WGRAD_BATCH"
WGRAD_BATCH_MODES = ("off", "on")


def wgrad_batch() -> bool:
    return env_choice(WGRAD_BATCH, WGRAD_BATCH_MODES, "off") == "on"


class _Sink(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, b, rows: int):
        ctx.bias = b is not None
        return w.new_zeros(rows, w.shape[0]), w.new_zeros(rows, w.shape[1])

    @staticmethod
    def backward(ctx, dy, x):
        return dy.t().mm(x), dy.sum(0) if ctx.bias else None, None


class _StepLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, sy, sx):
        ctx.save_for_backward(x, w)
        return F.linear(x, w, b)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dx = dy.mm(w) if ctx.needs_input_grad[0] else None
        return dx, None, None, dy, x


def compute_dtype(w):
    dev = w.device.type
    return torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else w.dtype


class WgradBatch:
    def __init__(self, groups):
        self.sinks = {}
        self.last = {}
        for mods, sizes in groups:
            total = sum(sizes)
            if not total:
                continue
            for m in mods:
                if m in self.sinks:
                    raise ValueError(f"{m} is listed twice: one sink per Linear per segment (032-R19)")
                c = compute_dtype(m.weight)
                w = m.weight.to(c)
                b = None if m.bias is None else m.bias.to(c)
                sy, sx = _Sink.apply(w, b, total)
                self.sinks[m] = (c, w.detach(), None if b is None else b.detach(), sy.split(sizes), sx.split(sizes))

    def call(self, i: int, m, x):
        s = self.sinks.get(m)
        if s is None:
            return call_linear(m, x)
        if self.last.get(m) == i:
            raise RuntimeError(f"{m} called twice in step {i}: its sink slice holds one call per step (032-R19)")
        self.last[m] = i
        c, w, b, ys, xs = s
        return _StepLinear.apply(x.to(c), w, b, ys[i], xs[i])

    def step(self, i: int):
        def lin(m, x):
            return self.call(i, m, x)

        return lin
