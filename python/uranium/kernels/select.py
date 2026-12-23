import sys

import torch

from uranium.env import env_choice
from uranium.kernels import KernelError, load, load_error, on_gpu

SELECT_LOOP = "URANIUM_SELECT_LOOP"
SELECT_LOOP_MODES = ("torch", "fused")
KEY = 64
MAX_UNITS = 2047
_WARNED: set = set()


def requested() -> str:
    return env_choice(SELECT_LOOP, SELECT_LOOP_MODES, "torch")


def unsupported(heads) -> str | None:
    width = heads.sel_end.shape[0]
    if width != KEY:
        return f"key width {width} != {KEY}"
    if heads.sel_gru.norm:
        return "normalized selection GRU"
    return None


def check(heads, device) -> str:
    if requested() != "fused" or not on_gpu(device):
        return "torch"
    why = unsupported(heads)
    if why is not None:
        if why not in _WARNED:
            _WARNED.add(why)
            print(f"[kernels] WARNING: select_loop does not support this model ({why}): {SELECT_LOOP}=fused runs the PyTorch reference (060-R1 ⑥)", file=sys.stderr, flush=True)
        return "torch"
    if load("select_loop") is None:
        raise KernelError(f"[kernels] select_loop: {SELECT_LOOP}=fused is requested but the kernel did not build or load ({load_error('select_loop')}). "
                          f"Fix the build or set {SELECT_LOOP}=torch to run the PyTorch reference (060-R1)")
    return "fused"


def applied(heads, device) -> dict:
    return {SELECT_LOOP: check(heads, device)} if requested() == "fused" else {}


def _flat(t):
    return t.detach().float().contiguous()


def draw(b: int, n: int, k: int, device, generator=None):
    u = torch.empty(k, b, n + 1, dtype=torch.float32, device=device)
    for i in range(k):
        u[i].uniform_(1e-6, 1.0 - 1e-6, generator=generator)
    return u.view(-1)


def select(heads, keys, q, base, building, info, temp: float, noise):
    g = heads.sel_gru
    return load("select_loop").select(_flat(keys), _flat(heads.sel_end), _flat(q), base.contiguous(), building.contiguous(), info["uses_select"].contiguous(),
                                      info["max_select"].contiguous(), noise, _flat(g.x.weight), _flat(g.x.bias), _flat(g.h.weight), _flat(g.h.bias), heads.max_select, float(temp))
