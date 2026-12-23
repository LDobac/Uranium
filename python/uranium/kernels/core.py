import sys
from dataclasses import dataclass

import torch

from uranium.env import env_choice
from uranium.kernels import KernelError, load, load_error, on_gpu

CORE_LOOP = "URANIUM_CORE_LOOP"
CORE_LOOP_MODES = ("torch", "fused")
HEAD = 64
MAX_TOKENS = 128
_WARNED: set = set()


def requested() -> str:
    return env_choice(CORE_LOOP, CORE_LOOP_MODES, "torch")


def unsupported(core) -> str | None:
    heads = {core.read_heads, *(layer.heads for layer in core.layers)}
    if not core.layers:
        return "no memory layers"
    if core.gru.form != "dreamer":
        return f"GRU form {core.gru.form or 'plain'!r}, expected 'dreamer'"
    if any(core.d != h * HEAD or h % 4 for h in heads):
        return f"memory width {core.d} with {sorted(heads)} heads, expected head width {HEAD}"
    if core.tokens > MAX_TOKENS or core.tokens % 32:
        return f"{core.tokens} memory tokens, expected a multiple of 32 up to {MAX_TOKENS}"
    sizes = [(m.in_features, m.out_features) for m in core.modules() if isinstance(m, torch.nn.Linear)]
    bad = [s for s in sizes if s[0] % 256 or s[1] % 32]
    return f"layer sizes {bad}" if bad else None


def check(core, device) -> str:
    if requested() != "fused" or not on_gpu(device):
        return "torch"
    why = unsupported(core)
    if why is not None:
        if why not in _WARNED:
            _WARNED.add(why)
            print(f"[kernels] WARNING: core_loop does not support this model ({why}): {CORE_LOOP}=fused runs the PyTorch reference (060-R1 ⑥)", file=sys.stderr, flush=True)
        return "torch"
    if load("core_loop") is None:
        raise KernelError(f"[kernels] core_loop: {CORE_LOOP}=fused is requested but the kernel did not build or load ({load_error('core_loop')}). "
                          f"Fix the build or set {CORE_LOOP}=torch to run the PyTorch reference (060-R1)")
    return "fused"


def applied(core, device) -> dict:
    return {CORE_LOOP: check(core, device)} if requested() == "fused" else {}


def _flat(t):
    return t.detach().float().contiguous()


def _pair(m):
    return [_flat(m.weight), _flat(m.bias)]


@dataclass
class Slots:
    bank: object
    at: torch.Tensor

    @property
    def rows(self) -> int:
        return self.at.shape[0]

    def index(self, rows) -> "Slots":
        return Slots(self.bank, self.at[rows])

    def gather(self):
        return self.bank.index(self.at)


@dataclass
class Writes:
    g: torch.Tensor
    n: torch.Tensor
    due: torch.Tensor
    slot: torch.Tensor
    h: torch.Tensor | None = None
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None

    def first(self, b: int) -> "Writes":
        keep = (self.due < b).nonzero().squeeze(1)
        new = [None if t is None else t[keep] for t in (self.h, self.k, self.v)]
        return Writes(self.g[:b], self.n[:b], self.due[keep], self.slot[keep], *new)

    def put_(self, bank, at) -> None:
        if self.h is not None and self.due.numel():
            rows = at[self.due]
            bank.h[rows, self.slot] = self.h.to(bank.h.dtype)
            bank.k[rows, :, self.slot] = self.k.to(bank.k.dtype)
            bank.v[rows, :, self.slot] = self.v.to(bank.v.dtype)
        bank.g.index_copy_(0, at, self.g.to(bank.g.dtype))
        bank.n.index_copy_(0, at, self.n)


def _read(core, mod, x, g, k, v, pk, pv, n, rows):
    ln = _pair(core.inp_ln) if core.inp_norm else [g.new_empty(0)] * 2
    return mod.read_step(_flat(x), g, k, v, pk, pv, n, rows, [*_pair(core.read_q), *_pair(core.read_o), *_pair(core.inp), *ln, _flat(core.gru.xh.weight), *_pair(core.gru.ln)],
                         core.every, core.read_heads, core.inp_ln.eps if core.inp_norm else 0.0, core.gru.ln.eps)


def _write(core, mod, g, k, v, pk, pv, n, rows):
    layers = [[t for m in (y.ln1, y.q, y.k, y.v, y.o, y.ln2, y.l1, y.l2) for t in _pair(m)] for y in core.layers]
    last = [t for m in (core.write, core.ln_out, core.read_k, core.read_v) for t in _pair(m)]
    return mod.write_step(g, k, v, pk, pv, n, rows, _flat(core.pos[0]), layers, last, core.every, core.layers[0].heads, core.ln_out.eps)


def step(core, x, s):
    if isinstance(s, Slots):
        return _step_rows(core, x, s.bank, s.at)
    if torch.cuda.is_current_stream_capturing():
        return _step_all(core, x, s)
    out, u, w = _step_rows(core, x, s, None)
    if w.h is None:
        return out, u, type(s)(w.g.to(s.g.dtype), s.h, s.k, s.v, w.n)
    state = type(s)(w.g.to(s.g.dtype), s.h.clone(), s.k.clone(), s.v.clone(), w.n)
    state.h[w.due, w.slot] = w.h.to(s.h.dtype)
    state.k[w.due, :, w.slot] = w.k.to(s.k.dtype)
    state.v[w.due, :, w.slot] = w.v.to(s.v.dtype)
    return out, u, state


def _step_rows(core, x, s, at):
    mod = load("core_loop")
    pk, pv = (_flat(t) for t in core.pos_kv_cached())
    k, v, n = _flat(s.k), _flat(s.v), s.n if at is None else s.n[at]
    r, u, g = _read(core, mod, x, _flat(s.g if at is None else s.g[at]), k, v, pk, pv, s.n, at)
    due = (n % core.every == core.every - 1).nonzero().squeeze(1)
    out, w = torch.cat([g, r], 1), Writes(g, n + 1, due, n[due] // core.every % core.tokens)
    if due.numel():
        w.h, w.k, w.v = _write(core, mod, g[due], k, v, pk, pv, s.n, due if at is None else at[due])
    return out, u, w


def _step_all(core, x, s):
    mod = load("core_loop")
    pk, pv = (_flat(t) for t in core.pos_kv_cached())
    k, v = _flat(s.k), _flat(s.v)
    r, u, g = _read(core, mod, x, _flat(s.g), k, v, pk, pv, s.n, None)
    nh, nk, nv = _write(core, mod, g, k, v, pk, pv, s.n, None)
    slot = s.n // core.every % core.tokens
    hit = (s.n % core.every == core.every - 1)[:, None] & (torch.arange(core.tokens, device=s.n.device)[None] == slot[:, None])
    h = torch.where(hit[:, :, None, None], nh[:, None].to(s.h.dtype), s.h)
    hk = hit[:, None, :, None]
    state = type(s)(g.to(s.g.dtype), h, torch.where(hk, nk[:, :, None].to(s.k.dtype), s.k), torch.where(hk, nv[:, :, None].to(s.v.dtype), s.v), s.n + 1)
    return torch.cat([g, r], 1), u, state
