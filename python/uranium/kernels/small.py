import sys
from types import MethodType

import torch
import torch.nn.functional as F

from uranium.env import env_choice
from uranium.kernels import KernelError, load, load_error, on_gpu

SMALL_LINEAR = "URANIUM_SMALL_LINEAR"
SMALL_LINEAR_MODES = ("torch", "fused")
MAX_ROWS = 8
MIN_WEIGHTS = 1 << 18
_WARNED: set = set()


def requested() -> str:
    return env_choice(SMALL_LINEAR, SMALL_LINEAR_MODES, "torch")


def targets(net) -> dict:
    return {n: m for n, m in net.named_modules() if type(m) is torch.nn.Linear and m.bias is not None and m.weight.numel() >= MIN_WEIGHTS
            and m.in_features % 256 == 0 and m.out_features % 32 == 0}


def check(net, device, precision: str) -> str:
    if requested() != "fused" or not on_gpu(device):
        return "torch"
    why = f"precision {precision}" if precision != "f32" else None if targets(net) else "no large linear layer"
    if why is not None:
        if why not in _WARNED:
            _WARNED.add(why)
            print(f"[kernels] WARNING: the few-row linear kernel does not support this model ({why}): {SMALL_LINEAR}=fused runs the PyTorch reference (060-R1 ⑥)", file=sys.stderr, flush=True)
        return "torch"
    if load("core_loop") is None:
        raise KernelError(f"[kernels] core_loop: {SMALL_LINEAR}=fused is requested but the kernel did not build or load ({load_error('core_loop')}). "
                          f"Fix the build or set {SMALL_LINEAR}=torch to run the PyTorch reference (060-R1)")
    return "fused"


def applied(net, device, precision: str) -> dict:
    return {SMALL_LINEAR: check(net, device, precision)} if requested() == "fused" else {}


def usable(x) -> bool:
    return x.dim() == 2 and 0 < x.shape[0] <= MAX_ROWS and x.dtype == torch.float32 and not torch.is_grad_enabled() and not torch.is_autocast_enabled(x.device.type)


def _forward(self, x):
    return load("core_loop").dense(x.contiguous(), self.weight, self.bias) if usable(x) else F.linear(x, self.weight, self.bias)


def install(net, device, precision: str) -> None:
    if check(net, device, precision) != "fused":
        return
    for m in targets(net).values():
        m.forward = MethodType(_forward, m)
