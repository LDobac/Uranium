import math

import torch

from uranium.kernels import ENTITY_ATTN, MASKED, KernelError, load, load_error

HEAD_DIM = 32
MAX_TABLE_ROWS = 64


def reference(q, k, v, bucket, table, key_ok, scale: float):
    bias = table[bucket.long()].permute(0, 3, 1, 2)
    s = (q @ k.transpose(2, 3)) * scale + bias
    p = torch.softmax(s.masked_fill(~key_ok[:, None, None, :], MASKED), 3)
    return p @ v


def _mod():
    return load("attn_bias")


@torch.library.custom_op("uranium::attn_bias_fwd", mutates_args=())
def attn_bias_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bucket: torch.Tensor, table: torch.Tensor, key_ok: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    out, stats = _mod().fwd(q, k, v, bucket, table, key_ok, scale)
    return out, stats


@attn_bias_fwd.register_fake
def _(q, k, v, bucket, table, key_ok, scale):
    b, h, n, _ = q.shape
    return torch.empty_like(q), q.new_empty((b, h, n, 2), dtype=torch.float32)


@torch.library.custom_op("uranium::attn_bias_bwd", mutates_args=())
def attn_bias_bwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bucket: torch.Tensor, table: torch.Tensor, key_ok: torch.Tensor, dout: torch.Tensor, stats: torch.Tensor, delta: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dq, dk, dv, dtable = _mod().bwd(q, k, v, bucket, table, key_ok, dout, stats, delta, scale)
    return dq, dk, dv, dtable


@attn_bias_bwd.register_fake
def _(q, k, v, bucket, table, key_ok, dout, stats, delta, scale):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), torch.empty_like(table)


def _setup(ctx, inputs, output):
    q, k, v, bucket, table, key_ok, scale = inputs
    out, stats = output
    ctx.save_for_backward(q, k, v, bucket, table, key_ok, out, stats)
    ctx.scale = scale


def _backward(ctx, dout, _dstats):
    if torch.version.hip:
        raise KernelError("[kernels] attn_bias: the ROCm (HIP) backward path was removed; ROCm runs inference only (060-R1)")
    q, k, v, bucket, table, key_ok, out, stats = ctx.saved_tensors
    dout = dout.contiguous()
    delta = (dout.float() * out.float()).sum(3).contiguous()
    dq, dk, dv, dtable = attn_bias_bwd(q, k, v, bucket, table, key_ok, dout, stats, delta, ctx.scale)
    return dq, dk, dv, None, dtable.to(table.dtype), None, None


attn_bias_fwd.register_autograd(_backward, setup_context=_setup)


def _tc_mod():
    return load("attn_bias_tc")


@torch.library.custom_op("uranium::attn_bias_tc_fwd", mutates_args=())
def attn_bias_tc_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bucket: torch.Tensor, table: torch.Tensor, key_ok: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    out, stats = _tc_mod().fwd(q, k, v, bucket, table, key_ok, scale)
    return out, stats


@attn_bias_tc_fwd.register_fake
def _(q, k, v, bucket, table, key_ok, scale):
    b, h, n, _ = q.shape
    return torch.empty_like(q), q.new_empty((b, h, n, 2), dtype=torch.float32)


@torch.library.custom_op("uranium::attn_bias_tc_bwd", mutates_args=())
def attn_bias_tc_bwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bucket: torch.Tensor, table: torch.Tensor, key_ok: torch.Tensor, dout: torch.Tensor, stats: torch.Tensor, delta: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dq, dk, dv, dtable = _tc_mod().bwd(q, k, v, bucket, table, key_ok, dout, stats, delta, scale)
    return dq, dk, dv, dtable


@attn_bias_tc_bwd.register_fake
def _(q, k, v, bucket, table, key_ok, dout, stats, delta, scale):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), torch.empty_like(table)


def _tc_backward(ctx, dout, _dstats):
    q, k, v, bucket, table, key_ok, out, stats = ctx.saved_tensors
    dout = dout.contiguous()
    delta = (dout.float() * out.float()).sum(3).contiguous()
    dq, dk, dv, dtable = attn_bias_tc_bwd(q, k, v, bucket, table, key_ok, dout, stats, delta, ctx.scale)
    return dq, dk, dv, None, dtable.to(table.dtype), None, None


attn_bias_tc_fwd.register_autograd(_tc_backward, setup_context=_setup)

_TC = {"on": False}


def tc_supported(device) -> bool:
    d = torch.device(device)
    return d.type == "cuda" and not torch.version.hip and torch.cuda.get_device_capability(d)[0] >= 8


def tc_available(device) -> bool:
    return tc_supported(device) and _tc_mod() is not None


def set_tc(on: bool) -> None:
    _TC["on"] = bool(on)


def tc_on() -> bool:
    return _TC["on"]


def available(device) -> bool:
    if torch.device(device).type != "cuda":
        return False
    return _mod() is not None


def require(device) -> bool:
    if available(device):
        return True
    raise KernelError(f"[kernels] attn_bias: {ENTITY_ATTN}=fused but the kernel is not loaded ({load_error('attn_bias')}); the entry point start check should have stopped this run (060-R1 ⑦)")


def fused(q, k, v, bucket_u8, table, key_ok):
    scale = 1.0 / math.sqrt(q.shape[-1])
    op = attn_bias_tc_fwd if _TC["on"] and q.dtype == torch.bfloat16 else attn_bias_fwd
    return op(q.contiguous(), k.contiguous(), v.contiguous(), bucket_u8, table.float().contiguous(), key_ok.contiguous(), scale)[0]
