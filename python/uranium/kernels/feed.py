import torch

from uranium.env import env_choice
from uranium.kernels import KernelError, load, load_error, on_gpu

DROP_MASK = "URANIUM_DROP_MASK"
FEED_MAP = "URANIUM_FEED_MAP"
MODES = ("torch", "fused")


def _ready(key: str, name: str, device) -> bool:
    if env_choice(key, MODES, "torch") != "fused" or not on_gpu(device):
        return False
    if load(name) is None:
        raise KernelError(f"[kernels] {name}: {key}=fused is requested but the kernel did not build or load ({load_error(name)}). "
                          f"Fix the build or set {key}=torch to run the PyTorch reference (060-R1)")
    return True


def drop_mask_on(device) -> bool:
    return torch.version.hip is None and _ready(DROP_MASK, "drop_mask", device)


def feed_map_on(device) -> bool:
    return _ready(FEED_MAP, "feed_map", device)


def applied(device, split: bool = True) -> dict:
    out = {}
    for key, on in ((DROP_MASK, lambda d: split and drop_mask_on(d)), (FEED_MAP, feed_map_on)):
        if env_choice(key, MODES, "torch") == "fused":
            out[key] = "fused" if on(device) else "torch"
    return out


def drop_masks(order, widths: tuple, n: int, c: int, p: float, layers: int, dtype) -> list:
    return load("drop_mask").masks(order, list(widths), n, c, p, layers, min(8, 16 // torch.empty((), dtype=dtype).element_size()))
