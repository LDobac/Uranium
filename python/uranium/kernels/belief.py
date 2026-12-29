import contextlib
import sys

import torch

from uranium.env import env_choice
from uranium.kernels import KernelError, load, load_error, on_gpu
from uranium.kernels.attention import tc_supported

BELIEF_LOOP = "URANIUM_BELIEF_LOOP"
BELIEF_LOOP_MODES = ("torch", "fused")
BELIEF_TC = "URANIUM_BELIEF_TC"
BELIEF_TC_MODES = ("off", "on")
WIDTH = 512
HEADS = 8
MAX_TOKENS = 64
MAX_VALUES = 16
_WARNED: set = set()
_TC = {"on": False}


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


def config_fits(cfg) -> bool:
    from uranium.model.belief import TOKENS_GROUP

    return cfg.dims()[0] == WIDTH and cfg.heads == HEADS and cfg.cond in ("cross", "prepend") and cfg.tokens == TOKENS_GROUP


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


def tc_on() -> bool:
    return _TC["on"]


def set_tc(on: bool) -> None:
    _TC["on"] = bool(on)


def check_tc(loop: str, device) -> str:
    on = loop == "fused" and env_choice(BELIEF_TC, BELIEF_TC_MODES, "off") == "on"
    if on and not tc_supported(device):
        print(f"[kernels] WARNING: {BELIEF_TC}=on needs a CUDA sm80+ training device: the belief_loop fp32 products run (060-R1 ⑥)", file=sys.stderr, flush=True)
        on = False
    set_tc(on)
    return "on" if on else "off"


def applied(bel, device, train: bool = False) -> dict:
    loop = "torch" if bel is None or requested() != "fused" else check(bel, device)
    out = {} if requested() != "fused" else {BELIEF_LOOP: loop}
    if train:
        out[BELIEF_TC] = check_tc(loop, device)
    elif tc_on() or env_choice(BELIEF_TC, BELIEF_TC_MODES, "off") == "on":
        out[BELIEF_TC] = "on" if tc_on() and loop == "fused" else "off"
    return out


@contextlib.contextmanager
def full_weights(module):
    held = [(m, k, p) for m in module.modules() for k, p in m._parameters.items() if getattr(p, "full", None) is not None]
    try:
        for m, k, p in held:
            m._parameters[k] = p.full
        yield
    finally:
        for m, k, p in held:
            m._parameters[k] = p


def _flat(t):
    return t.detach().float().contiguous()


def bf16_weights(bel) -> list:
    return [m.weight.detach().to(torch.bfloat16).contiguous() for b in bel.blocks for m in (b.qkv, b.o, b.ffn.l1, b.ffn.l2)]


def pack(bel, tc: bool = False) -> tuple[list, list]:
    blocks = []
    for b in bel.blocks:
        for ln, lins in ((b.ln1, (b.qkv, b.o)), (b.ln2, (b.ffn.l1, b.ffn.l2))):
            blocks += [_flat(ln.weight), _flat(ln.bias)]
            for lin in lins:
                blocks += [lin.bias.new_empty(0, dtype=torch.float32) if tc else _flat(lin.weight), _flat(lin.bias)]
    return blocks, [_flat(t) for t in (bel.ln.weight, bel.ln.bias, bel.out_w, bel.out_b)]


def sample(bel, gr, m: int, temp: float, noise):
    weights = bf16_weights(bel) if tc_on() else []
    with full_weights(bel):
        return _sample(bel, gr, m, temp, noise, weights)


def _sample(bel, gr, m: int, temp: float, noise, weights: list):
    blocks, head = pack(bel, bool(weights))
    lay = bel.layout
    with torch.autocast(gr.device.type, enabled=False):
        x0, ckv = bel.start(gr.float())
        adds = [_flat(b.co(b.ckv(ckv[:, 0]).chunk(2, -1)[1]).repeat_interleave(m, 0)) for b in bel.blocks] if ckv is not None else []
        x0 = _flat((x0 + bel.pos[0]).repeat_interleave(m, 0))
    ranges = [(a, b, lay.starts[b - 1] + lay.bins[b - 1] - lay.starts[a]) for a, b in bel.ranges]
    return load("belief_loop").sample(x0, blocks, adds, head, _flat(bel.value_emb), _flat(bel.pos), lay.offset.int(), lay.count.int(), ranges, noise, max(lay.bins), float(temp), weights)
