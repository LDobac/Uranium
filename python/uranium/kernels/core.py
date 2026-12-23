import sys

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


def step(core, x, s):
    from uranium.model.core import State

    mod = load("core_loop")
    pk, pv = (_flat(t) for t in core.pos_kv_cached())
    k, v, g = _flat(s.k), _flat(s.v), _flat(s.g)
    ln = _pair(core.inp_ln) if core.inp_norm else [g.new_empty(0)] * 2
    r, u, g = mod.read_step(_flat(x), g, k, v, pk, pv, s.n, [*_pair(core.read_q), *_pair(core.read_o), *_pair(core.inp), *ln, _flat(core.gru.xh.weight), *_pair(core.gru.ln)],
                            core.every, core.read_heads, core.inp_ln.eps if core.inp_norm else 0.0, core.gru.ln.eps)
    due = s.n % core.every == core.every - 1
    rows = None if torch.cuda.is_current_stream_capturing() else due.nonzero().squeeze(1)
    out, state = torch.cat([g, r], 1), State(g.to(s.g.dtype), s.h, s.k, s.v, s.n + 1)
    if rows is not None and not rows.numel():
        return out, u, state
    layers = [[t for m in (y.ln1, y.q, y.k, y.v, y.o, y.ln2, y.l1, y.l2) for t in _pair(m)] for y in core.layers]
    last = [t for m in (core.write, core.ln_out, core.read_k, core.read_v) for t in _pair(m)]
    new = mod.write_step(g if rows is None else g[rows], k, v, pk, pv, s.n, rows, _flat(core.pos[0]), layers, last, core.every, core.layers[0].heads, core.ln_out.eps)
    slot = s.n // core.every % core.tokens
    if rows is None:
        hit = due[:, None] & (torch.arange(core.tokens, device=s.n.device)[None] == slot[:, None])
        state.h = torch.where(hit[:, :, None, None], new[0][:, None].to(s.h.dtype), s.h)
        state.k = torch.where(hit[:, None, :, None], new[1][:, :, None].to(s.k.dtype), s.k)
        state.v = torch.where(hit[:, None, :, None], new[2][:, :, None].to(s.v.dtype), s.v)
        return out, u, state
    state.h, state.k, state.v = s.h.clone(), s.k.clone(), s.v.clone()
    at = slot[rows]
    state.h[rows, at] = new[0].to(s.h.dtype)
    state.k[rows, :, at] = new[1].to(s.k.dtype)
    state.v[rows, :, at] = new[2].to(s.v.dtype)
    return out, u, state
