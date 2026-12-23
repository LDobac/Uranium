import math
import sys

import numpy as np
import torch

from uranium.env import env_choice
from uranium.kernels import KernelError, entity_shape_unsupported, load, load_error, on_gpu

ENTITY_PACK = "URANIUM_ENTITY_PACK"
ENTITY_PACK_MODES = ("off", "on")
TILE = 64
MIN_ROWS = 3
FULL = "full"
WIDTH = 384
FEW_OUT, FEW_FFN = 320, 512
_WARNED: set = set()


def requested() -> bool:
    return env_choice(ENTITY_PACK, ENTITY_PACK_MODES, "off") == "on"


def check(entity, device) -> str:
    if not requested() or not on_gpu(device):
        return "off"
    why = entity_shape_unsupported(entity.bias_table, entity.input.out_features, entity.heads)
    if why is not None:
        if why not in _WARNED:
            _WARNED.add(why)
            print(f"[kernels] WARNING: attn_pack does not support this model ({why}): {ENTITY_PACK}=on runs the padded reference (060-R1 ⑥)", file=sys.stderr, flush=True)
        return "off"
    for name in ("attn_pack", "core_loop"):
        if load(name) is None:
            raise KernelError(f"[kernels] {name}: {ENTITY_PACK}=on is requested but the kernel did not build or load ({load_error(name)}). "
                              f"Fix the build or set {ENTITY_PACK}=off to run the padded reference (060-R1)")
    return "on"


def applied(entity, device) -> dict:
    return {ENTITY_PACK: check(entity, device)} if requested() else {}


def wanted(entity, device, lengths) -> bool:
    return lengths is not None and (lengths is FULL or len(lengths) >= MIN_ROWS) and check(entity, device) == "on"


def full(entity, device, precision: str):
    if precision != "f32" or check(entity, device) != "on":
        return None
    return FULL if entity.bias_table.dtype == torch.float32 and entity.input.out_features == WIDTH and load("attn_pack").lanes() else None


def plan(lengths, width: int) -> tuple[np.ndarray, np.ndarray, int]:
    n = np.asarray(lengths, np.int64)
    if n.ndim != 1 or n.size == 0 or n.min() < 0 or n.max() > width:
        raise ValueError(f"entity counts must be 0..{width} per row")
    tokens, pairs = np.cumsum(n) - n, np.cumsum(n * n) - n * n
    tiles = [(t, k, i, p) for t, k, p in zip(tokens, n, pairs) for i in range(0, k, TILE)]
    index = np.concatenate([r * width + np.arange(k) for r, k in enumerate(n)])
    return np.array(tiles, np.int32).reshape(-1, 4), index.astype(np.int64), int((n * n).sum())


def full_tiles(entity, b: int, width: int, device):
    have = entity.__dict__.setdefault("_pack_tiles", {})
    key = (b, width, device)
    if key not in have:
        have[key] = torch.from_numpy(plan([width] * b, width)[0]).to(device)
    return have[key]


def layer_weights(entity) -> list:
    ps = [p for y in entity.layers for m in (y.q, y.k, y.v, y.o, y.ffn.l1, y.ffn.l2) for p in (m.weight, m.bias)] + [entity.bias_table]
    key = tuple((p.data_ptr(), p._version, p.dtype) for p in ps)
    have = getattr(entity, "_pack_weights", None)
    if have is not None and have[0] == key:
        return have[1]
    out, h = [], entity.heads
    for i, y in enumerate(entity.layers):
        qkv = torch.cat([m.weight for m in (y.q, y.k, y.v)]).t().contiguous()
        out.append((qkv, torch.cat([m.bias for m in (y.q, y.k, y.v)]), entity.bias_table[:, i * h:(i + 1) * h].t().contiguous(), y.o.weight.t().contiguous(),
                    y.ffn.l1.weight.t().contiguous(), y.ffn.l2.weight.t().contiguous()))
    entity._pack_weights = (key, out)
    return out


def lanes(entity, x, mod) -> bool:
    return x.dtype == torch.float32 == entity.bias_table.dtype and x.shape[1] == WIDTH and not torch.is_autocast_enabled(x.device.type) and mod.lanes()


def lane_layers(entity, mod, x, tiles, bucket, ok, scale: float, width: int = 0):
    def norm(x, f, fb, ln, keep=True):
        return mod.add_norm(x, f, fb, ln.weight, ln.bias, ln.eps, keep)

    def times(x, w, wt, few):
        return dense(x, w, None) if x.shape[0] <= few else x @ wt

    dense = load("core_loop").dense
    x, y = norm(x, None, None, entity.layers[0].ln1)
    for i, (layer, (qkv, bias, table, o, l1, l2)) in enumerate(zip(entity.layers, layer_weights(entity))):
        a = mod.lane_attention(tiles, y @ qkv, bias, bucket, table, ok, scale, width)
        x, y = norm(x, times(a, layer.o.weight, o, FEW_OUT), layer.o.bias, layer.ln2)
        last = i + 1 == len(entity.layers)
        x, y = norm(x, times(mod.gelu_(y @ l1, layer.ffn.l1.bias), layer.ffn.l2.weight, l2, FEW_FFN), layer.ffn.l2.bias, entity.ln_out if last else entity.layers[i + 1].ln1, not last)
    return y


def encode_full(entity, e0, obs):
    b, width, d = e0.shape
    mod, ok = load("attn_pack"), obs.entity_mask.reshape(-1)
    tiles = mod.live(full_tiles(entity, b, width, e0.device), ok)
    bucket = mod.buckets(tiles, obs.entity_pos.float().reshape(-1, 2), obs.entity_cat[..., 1].reshape(-1).long().contiguous(), b * width * width, entity.buckets)
    return lane_layers(entity, mod, e0.reshape(-1, d), tiles, bucket, ok, 1.0 / math.sqrt(d // entity.heads), width).view(b, width, d)


def encode(entity, e0, obs, lengths):
    if lengths is FULL:
        return encode_full(entity, e0, obs)
    b, width, d = e0.shape
    tiles, index, pairs = plan(lengths, width)
    out = e0.new_zeros(b * width, d)
    if index.size == 0:
        return out.view(b, width, d)
    dev, mod = e0.device, load("attn_pack")
    tiles, index = torch.from_numpy(tiles).to(dev), torch.from_numpy(index).to(dev)
    x = e0.reshape(b * width, d)[index]
    ok = obs.entity_mask.reshape(-1)[index]
    bucket = mod.buckets(tiles, obs.entity_pos.float().reshape(-1, 2)[index], obs.entity_cat[..., 1].reshape(-1)[index].long(), pairs, entity.buckets)
    h, scale = entity.heads, 1.0 / math.sqrt(d // entity.heads)
    if lanes(entity, x, mod):
        x = lane_layers(entity, mod, x, tiles, bucket, ok, scale)
    else:
        for i, layer in enumerate(entity.layers):
            y = layer.ln1(x)
            q, k, v = layer.q(y), layer.k(y), layer.v(y)
            x = x + layer.o(mod.attention(tiles, q, k, v, bucket, entity.bias_table[:, i * h:(i + 1) * h].float().contiguous(), ok, scale))
            x = x + layer.ffn(layer.ln2(x))
        x = entity.ln_out(x)
    return out.to(x.dtype).index_copy_(0, index, x).view(b, width, d)
