import sys

import torch

from uranium.env import env_choice
from uranium.kernels import KernelError, load, load_error, on_gpu

BELIEF_LOOP = "URANIUM_BELIEF_LOOP"
BELIEF_LOOP_MODES = ("torch", "fused")
WIDTH = 512
HEADS = 8
MAX_TOKENS = 64
MAX_VALUES = 16
_WARNED: set = set()


def requested() -> str:
    return env_choice(BELIEF_LOOP, BELIEF_LOOP_MODES, "torch")


def unsupported(bel) -> str | None:
    if bel.d != WIDTH or bel.cfg.heads != HEADS:
        return f"width {bel.d} heads {bel.cfg.heads}, expected {WIDTH} and {HEADS}"
    if bel.n_tok > MAX_TOKENS:
        return f"{bel.n_tok} tokens > {MAX_TOKENS}"
    if max(b - a for a, b in bel.ranges) > MAX_VALUES:
        return f"more than {MAX_VALUES} values in a token"
    if bel.cfg.cond not in ("cross", "prepend"):
        return f"condition {bel.cfg.cond}"
    return None


def check(bel, device) -> str:
    if requested() != "fused" or not on_gpu(device):
        return "torch"
    why = unsupported(bel)
    if why is not None:
        if why not in _WARNED:
            _WARNED.add(why)
            print(f"[kernels] WARNING: belief_loop does not support this model ({why}): {BELIEF_LOOP}=fused runs the PyTorch reference (060-R1 ⑥)", file=sys.stderr, flush=True)
        return "torch"
    if load("belief_loop") is None:
        raise KernelError(f"[kernels] belief_loop: {BELIEF_LOOP}=fused is requested but the kernel did not build or load ({load_error('belief_loop')}). "
                          f"Fix the build or set {BELIEF_LOOP}=torch to run the PyTorch reference (060-R1)")
    return "fused"


def applied(bel, device) -> dict:
    if requested() != "fused":
        return {}
    return {BELIEF_LOOP: "torch" if bel is None else check(bel, device)}


def _flat(t):
    return t.detach().float().contiguous()


def pack(bel) -> tuple[list, list]:
    blocks = []
    for b in bel.blocks:
        for ln, lins in ((b.ln1, (b.qkv, b.o)), (b.ln2, (b.ffn.l1, b.ffn.l2))):
            blocks += [_flat(ln.weight), _flat(ln.bias)]
            for lin in lins:
                blocks += [_flat(lin.weight), _flat(lin.bias)]
    return blocks, [_flat(t) for t in (bel.ln.weight, bel.ln.bias, bel.out_w, bel.out_b)]


def sample(bel, gr, m: int, temp: float, noise):
    blocks, head = pack(bel)
    lay = bel.layout
    with torch.autocast(gr.device.type, enabled=False):
        x0, ckv = bel.start(gr.float())
        adds = [_flat(b.co(b.ckv(ckv[:, 0]).chunk(2, -1)[1]).repeat_interleave(m, 0)) for b in bel.blocks] if ckv is not None else []
        x0 = _flat((x0 + bel.pos[0]).repeat_interleave(m, 0))
    ranges = [(a, b, lay.starts[b - 1] + lay.bins[b - 1] - lay.starts[a]) for a, b in bel.ranges]
    return load("belief_loop").sample(x0, blocks, adds, head, _flat(bel.value_emb), _flat(bel.pos), lay.offset.int(), lay.count.int(), ranges, noise, max(lay.bins), float(temp))
