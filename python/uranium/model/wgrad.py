import contextlib
import contextvars

import torch
import torch.nn.functional as F

from uranium.env import env_choice
from uranium.kernels.rows import fits, rows_backward, rows_forward
from uranium.model.layers import call_linear

WGRAD_BATCH = "URANIUM_TRAIN_WGRAD_BATCH"
WGRAD_BATCH_MODES = ("off", "on")
WGRAD_SEGMENTS = "URANIUM_TRAIN_WGRAD_SEGMENTS"
WGRAD_SEGMENTS_MODES = ("off", "1", "2", "4", "8", "16")
KEEP_LINEAR = "URANIUM_TRAIN_KEEP_LINEAR"
_STORE = contextvars.ContextVar("uranium_grad_store", default=None)
_OUTS = contextvars.ContextVar("uranium_core_outputs", default=None)


def wgrad_batch() -> bool:
    return env_choice(WGRAD_BATCH, WGRAD_BATCH_MODES, "off") == "on"


def wgrad_segments() -> int:
    v = env_choice(WGRAD_SEGMENTS, WGRAD_SEGMENTS_MODES, "off")
    return 0 if v == "off" else int(v)


def grad_store():
    return _STORE.get()


def keep_linear() -> bool:
    return env_choice(KEEP_LINEAR, ("off", "on"), "off") == "on"


def core_outputs():
    return _OUTS.get()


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


class _KeptLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, y, sy, sx):
        ctx.save_for_backward(x, w)
        return y.clone()

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dx = dy.mm(w) if ctx.needs_input_grad[0] else None
        return dx, None, None, dy, x


class _RowLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, on, sy, sx):
        ctx.save_for_backward(x, w, on)
        return rows_forward(x, w, b, on)

    @staticmethod
    def backward(ctx, dy):
        x, w, on = ctx.saved_tensors
        dx = rows_backward(dy.contiguous(), w, on) if ctx.needs_input_grad[0] else None
        return dx, None, None, None, dy, x


class _KeptRowLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, y, on, sy, sx):
        ctx.save_for_backward(x, w, on)
        return y.clone()

    @staticmethod
    def backward(ctx, dy):
        x, w, on = ctx.saved_tensors
        dx = rows_backward(dy.contiguous(), w, on) if ctx.needs_input_grad[0] else None
        return dx, None, None, None, dy, x


def compute_dtype(w):
    dev = w.device.type
    return torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else w.dtype


class WgradBatch:
    def __init__(self, groups, given: dict | None = None, kept: dict | None = None):
        self.sinks = {}
        self.kept = kept
        self.made: dict = {}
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
                sy, sx = _Sink.apply(w, b, total) if given is None else given[m]
                self.sinks[m] = (c, w.detach(), None if b is None else b.detach(), sy.split(sizes), sx.split(sizes))

    def call(self, i: int, m, x, on=None):
        s = self.sinks.get(m)
        if s is None:
            return call_linear(m, x)
        if self.last.get(m) == i:
            raise RuntimeError(f"{m} called twice in step {i}: its sink slice holds one call per step (032-R19)")
        self.last[m] = i
        c, w, b, ys, xs = s
        some = on is not None and fits(w, b, x.shape[0])
        if self.kept is not None:
            n = ys[i].shape[0]
            y = self.kept[m][i * n:(i + 1) * n]
            return _KeptRowLinear.apply(x.to(c), w, y, on, ys[i], xs[i]) if some else _KeptLinear.apply(x.to(c), w, y, ys[i], xs[i])
        y = _RowLinear.apply(x.to(c).contiguous(), w, b, on, ys[i], xs[i]) if some else _StepLinear.apply(x.to(c), w, b, ys[i], xs[i])
        self.made.setdefault(m, []).append(y)
        return y

    def step(self, i: int):
        def lin(m, x):
            return self.call(i, m, x)

        return lin

    def step_rows(self, i: int):
        def of(on):
            def lin(m, x):
                return self.call(i, m, x, on)

            return lin

        return of


def sink_linear(mods: list, sinks):
    if sinks is None:
        return call_linear
    table = {}
    for m, (sy, sx) in zip(mods, sinks):
        c = compute_dtype(m.weight)
        table[m] = (c, m.weight.to(c).detach(), None if m.bias is None else m.bias.to(c).detach(), sy, sx)

    def lin(m, x):
        c, w, b, sy, sx = table[m]
        return _StepLinear.apply(x.reshape(-1, x.shape[-1]).to(c), w, b, sy, sx).view(*x.shape[:-1], w.shape[0])

    return lin


class _Keep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, store, m, at: int, rows: int):
        ctx.put = (store, m, at, rows)
        z = w.new_zeros(())
        return z.expand(rows, w.shape[0]), z.expand(rows, w.shape[1])

    @staticmethod
    def backward(ctx, dy, x):
        store, m, at, rows = ctx.put
        store.put(m, at, rows, dy, x)
        return None, None, None, None, None


class _Slot:
    def __init__(self, m, rows: int, keep: int, dtype, device):
        w = m.weight
        self.m, self.rows = m, rows
        self.y = torch.zeros(rows, w.shape[0], dtype=dtype, device=device)
        self.x = torch.zeros(rows, w.shape[1], dtype=dtype, device=device)
        self.ys = torch.zeros(keep * rows, w.shape[0], dtype=dtype, device=device) if keep > 1 else self.y
        self.xs = torch.zeros(keep * rows, w.shape[1], dtype=dtype, device=device) if keep > 1 else self.x


class GradStore:
    def __init__(self, keep: int):
        self.keep = keep
        self.at: dict = {}
        self.dtype: dict = {}
        self.slots: dict | None = None
        self.held = 0

    @contextlib.contextmanager
    def used(self):
        self.at = {}
        token = _STORE.set(self)
        try:
            yield
        finally:
            _STORE.reset(token)

    def take(self, mods: list, rows: int) -> list:
        out = []
        for m in mods:
            c = compute_dtype(m.weight)
            a = self.at.get(m, 0)
            if self.slots is not None and (m not in self.slots or a + rows > self.slots[m].rows):
                raise RuntimeError(f"{m}: {a + rows} gradient rows in a segment, the buffers hold {self.slots[m].rows if m in self.slots else 0} (032-R19)")
            self.at[m] = a + rows
            self.dtype[m] = c
            out.append(_Keep.apply(m.weight.to(c), self, m, a, rows))
        return out

    def put(self, m, at: int, rows: int, dy, x) -> None:
        if self.slots is not None:
            s = self.slots[m]
            s.y[at:at + rows].copy_(dy)
            s.x[at:at + rows].copy_(x)

    def allocate(self, device) -> None:
        self.slots = {m: _Slot(m, rows, self.keep, self.dtype[m], device) for m, rows in self.at.items()}

    @torch.no_grad()
    def clear(self) -> None:
        torch._foreach_zero_([t for s in self.slots.values() for t in (s.y, s.x)])

    @torch.no_grad()
    def push(self) -> bool:
        if self.keep > 1:
            i = self.held
            dst, src = [], []
            for s in self.slots.values():
                dst += [s.ys[i * s.rows:(i + 1) * s.rows], s.xs[i * s.rows:(i + 1) * s.rows]]
                src += [s.y, s.x]
            torch._foreach_copy_(dst, src)
        self.held += 1
        return self.held == self.keep

    @torch.no_grad()
    def flush(self, grads: dict, held: int | None = None) -> None:
        for m, s in self.slots.items():
            n = (self.held if held is None else held) * s.rows
            y, x = s.ys[:n], s.xs[:n]
            grads[m.weight].add_(y.t().mm(x))
            if m.bias is not None:
                grads[m.bias].add_(y.sum(0))


class CoreOutputs:
    def __init__(self):
        self.fixed: list | None = None
        self.made: list | None = None
        self.mode = ""

    @contextlib.contextmanager
    def _on(self, mode: str):
        self.mode = mode
        token = _OUTS.set(self)
        try:
            yield
        finally:
            _OUTS.reset(token)
            self.mode = ""

    def recording(self):
        return self._on("record")

    def using(self):
        if self.fixed is None:
            raise RuntimeError(f"{KEEP_LINEAR}: no stored core outputs to use (032-R19)")
        return self._on("use")

    @torch.no_grad()
    def write(self) -> None:
        made, self.made = self.made, None
        torch._foreach_copy_(self.fixed, [t.detach() for t in made])

    def allocate(self) -> None:
        made, self.made = self.made, None
        if self.fixed is None:
            self.fixed = [torch.empty_like(t) for t in made]

    @torch.no_grad()
    def save(self, slot: list | None) -> list:
        slot = [torch.empty_like(t) for t in self.fixed] if slot is None else slot
        torch._foreach_copy_(slot, self.fixed)
        return slot

    @torch.no_grad()
    def load(self, slot: list) -> None:
        torch._foreach_copy_(self.fixed, slot)
