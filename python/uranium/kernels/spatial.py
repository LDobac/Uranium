import contextlib
import sys
from types import MethodType

import torch

from uranium.env import env_choice
from uranium.kernels import KernelError, load, load_error, on_gpu

SPATIAL_FUSE = "URANIUM_SPATIAL_FUSE"
SPATIAL_FUSE_MODES = ("torch", "fused")
KERNEL = "spatial_fuse"
CHANNELS = 32
BLOCK = 256
PER = 16
_WARNED: set = set()


def requested() -> str:
    return env_choice(SPATIAL_FUSE, SPATIAL_FUSE_MODES, "torch")


def unsupported(net, precision: str) -> str | None:
    if precision != "f32":
        return f"precision {precision}"
    s, side = net.encoder.spatial, net.cfg.input.map_size
    if s.scatter.out_features != CHANNELS:
        return f"{s.scatter.out_features} scatter channels != {CHANNELS}"
    norms = [(s.stem.norm, side)] + [(n, side >> i + 1) for i, d in enumerate(s.downs) for n in (d.norm, d.n1)] + [(n, side >> len(s.downs)) for r in s.bottleneck for n in (r.n0, r.n1)]
    for g, w in norms:
        size = g.num_channels // g.num_groups * w * w
        if size < BLOCK or size % (min(PER, size // BLOCK) * BLOCK):
            return f"{size} values in one norm group"
    return None


def check(net, device, precision: str) -> str:
    if requested() != "fused" or not on_gpu(device):
        return "torch"
    why = unsupported(net, precision)
    if why is not None:
        if why not in _WARNED:
            _WARNED.add(why)
            print(f"[kernels] WARNING: {KERNEL} does not support this model ({why}): {SPATIAL_FUSE}=fused runs the PyTorch reference (060-R1 ⑥)", file=sys.stderr, flush=True)
        return "torch"
    if load(KERNEL) is None:
        raise KernelError(f"[kernels] {KERNEL}: {SPATIAL_FUSE}=fused is requested but the kernel did not build or load ({load_error(KERNEL)}). "
                          f"Fix the build or set {SPATIAL_FUSE}=torch to run the PyTorch reference (060-R1)")
    return "fused"


def applied(net, device, precision: str) -> dict:
    return {SPATIAL_FUSE: check(net, device, precision)} if requested() == "fused" else {}


def usable(e0) -> bool:
    return e0.dtype == torch.float32 and e0.shape[1] > 0 and not torch.is_grad_enabled() and not torch.is_autocast_enabled(e0.device.type)


def _forward(self, e0, obs):
    if not usable(e0):
        return type(self).forward(self, e0, obs)
    mod = load(KERNEL)

    def norm(g, x, inplace=True):
        return mod.norm_relu(x, g.weight, g.bias, g.num_groups, g.eps, inplace)

    x = mod.front(obs.spatial.float().contiguous(), self.scatter(e0), obs.entity_cell.long().contiguous(), obs.entity_mask.contiguous())
    x, skips = norm(self.stem.norm, self.stem.conv(x)), []
    for d in self.downs:
        x = norm(d.norm, d.conv(x))
        x = d.c2(norm(d.n1, d.c1(x))).add_(x)
        skips.append(x)
    for r in self.bottleneck:
        x = r.c2(norm(r.n1, r.c1(norm(r.n0, x, False)))).add_(x)
    return x, skips[:3]


def _location(self, ar, s8, skips):
    x = self.ar(ar)
    if not usable(s8) or x.dtype != torch.float32:
        return type(self).forward(self, ar, s8, skips)
    mod = load(KERNEL)
    x = mod.join(x.view(x.shape[0], self.channels, *s8.shape[2:]), s8.contiguous())
    for up, y in zip(self.ups[:3], (skips[2], skips[1], skips[0]), strict=True):
        x = mod.join(up(x), y.contiguous())
    return mod.tail(self.ups[3](x), self.out.weight, self.out.bias)


@contextlib.contextmanager
def encoders(*spatial):
    old = [m.__dict__.get("forward") for m in spatial]
    for m in spatial:
        m.forward = MethodType(_forward, m)
    try:
        yield
    finally:
        for m, f in zip(spatial, old, strict=True):
            if f is None:
                del m.forward
            else:
                m.forward = f


def install(net, device, precision: str) -> None:
    if check(net, device, precision) == "fused":
        net.encoder.spatial.forward = MethodType(_forward, net.encoder.spatial)
        net.heads.location.forward = MethodType(_location, net.heads.location)
