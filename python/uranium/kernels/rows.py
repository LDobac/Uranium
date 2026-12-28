import torch
import torch.nn.functional as F

from uranium.env import env_choice
from uranium.kernels import KernelError, load, load_error

WRITE_ROWS = "URANIUM_TRAIN_WRITE_ROWS"
MAX_ROWS = 8


def write_rows() -> bool:
    return env_choice(WRITE_ROWS, ("off", "on"), "off") == "on" and torch.version.hip is None


def check(device) -> bool:
    if not write_rows():
        return False
    if torch.device(device).type == "cuda" and load("write_rows") is None:
        raise KernelError(f"[kernels] write_rows: {WRITE_ROWS}=on is requested but the kernel did not build or load ({load_error('write_rows')}). "
                          f"Fix the build or set {WRITE_ROWS}=off to run the PyTorch reference (060-R1)")
    return True


def applied(device, used: bool = True) -> dict:
    return {WRITE_ROWS: "on" if used and check(device) else "off"} if env_choice(WRITE_ROWS, ("off", "on"), "off") == "on" else {}


def fits(w, b, rows: int) -> bool:
    return b is not None and rows <= MAX_ROWS and w.shape[1] % 16 == 0 and w.dtype in (torch.bfloat16, torch.float32)


@torch.library.custom_op("uranium::rows_forward", mutates_args=())
def rows_forward(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    if x.device.type == "cuda":
        return load("write_rows").forward(x, w, b, on)
    return F.linear(x, w, b).masked_fill(~on[:, None], 0.0)


@rows_forward.register_fake
def _(x, w, b, on):
    return x.new_empty((x.shape[0], w.shape[0]))


@torch.library.custom_op("uranium::rows_backward", mutates_args=())
def rows_backward(dy: torch.Tensor, w: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    if dy.device.type == "cuda":
        return load("write_rows").backward(dy, w, on)
    return dy.mm(w).masked_fill(~on[:, None], 0.0)


@rows_backward.register_fake
def _(dy, w, on):
    return dy.new_empty((dy.shape[0], w.shape[1]))
