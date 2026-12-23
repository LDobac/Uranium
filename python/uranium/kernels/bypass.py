import sys
from types import MethodType

import torch

from uranium.env import env_choice
from uranium.kernels import KernelError, load, load_error, on_gpu

BYPASS_FUSE = "URANIUM_BYPASS_FUSE"
BYPASS_FUSE_MODES = ("torch", "fused")
KERNEL = "bypass_fuse"
HEAD_DIM = 32
MAX_WIDTH = 512
MAX_UNITS = 2048
_WARNED: set = set()


def requested() -> str:
    return env_choice(BYPASS_FUSE, BYPASS_FUSE_MODES, "torch")


def unsupported(bypass, precision: str) -> str | None:
    if precision != "f32":
        return f"precision {precision}"
    width = bypass.k.out_features // bypass.heads
    if width != HEAD_DIM:
        return f"head width {width} != {HEAD_DIM}"
    if bypass.k.in_features > MAX_WIDTH:
        return f"unit width {bypass.k.in_features} > {MAX_WIDTH}"
    return None


def check(bypass, device, precision: str) -> str:
    if requested() != "fused" or not on_gpu(device):
        return "torch"
    why = unsupported(bypass, precision)
    if why is not None:
        if why not in _WARNED:
            _WARNED.add(why)
            print(f"[kernels] WARNING: {KERNEL} does not support this model ({why}): {BYPASS_FUSE}=fused runs the PyTorch reference (060-R1 ⑥)", file=sys.stderr, flush=True)
        return "torch"
    if load(KERNEL) is None:
        raise KernelError(f"[kernels] {KERNEL}: {BYPASS_FUSE}=fused is requested but the kernel did not build or load ({load_error(KERNEL)}). "
                          f"Fix the build or set {BYPASS_FUSE}=torch to run the PyTorch reference (060-R1)")
    return "fused"


def applied(bypass, device, precision: str) -> dict:
    return {BYPASS_FUSE: check(bypass, device, precision)} if requested() == "fused" else {}


def usable(q, e) -> bool:
    return q.dtype == e.dtype == torch.float32 and 0 < e.shape[1] <= MAX_UNITS and not torch.is_grad_enabled() and not torch.is_autocast_enabled(e.device.type)


def _attend(self, q, e, mask):
    if not usable(q, e):
        return type(self).attend(self, q, e, mask)
    return load(KERNEL).attend(q.contiguous(), e.contiguous(), mask.contiguous(), self.k.weight, self.k.bias, self.v.weight, self.v.bias)


def install(bypass, device, precision: str) -> None:
    if check(bypass, device, precision) == "fused":
        bypass.attend = MethodType(_attend, bypass)
