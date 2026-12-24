import copy

import pytest
import torch
import torch.nn.functional as F

import model_kit as mk
from uranium import device as dv
from uranium import kernels
from uranium.agent.model import GraphedAct
from uranium.kernels import KernelError
from uranium.kernels import spatial as sp
from uranium.model.config import UraniumNetConfig
from uranium.model.heads import table_columns
from uranium.model.net import UraniumNet


def full():
    torch.manual_seed(0)
    return UraniumNet(UraniumNetConfig(), table_columns()).eval()


def test_spatial_fuse_switch_default_reference_and_listed_060_r1(monkeypatch):
    monkeypatch.delenv(sp.SPATIAL_FUSE, raising=False)
    assert sp.requested() == "torch"
    monkeypatch.setenv(sp.SPATIAL_FUSE, "on")
    with pytest.raises(ValueError):
        sp.requested()
    assert sp.SPATIAL_FUSE in dv.IMPL_SWITCHES


def test_spatial_fuse_start_error_and_unsupported_060_r1(monkeypatch, capsys):
    def fail(name):
        raise RuntimeError(f"simulated {name}")

    net = full()
    monkeypatch.setattr(kernels, "_LOADED", {})
    monkeypatch.setattr(kernels, "_ERRORS", {})
    monkeypatch.setattr(kernels, "build", fail)
    monkeypatch.setattr(sp, "_WARNED", set())
    monkeypatch.setenv(sp.SPATIAL_FUSE, "torch")
    assert sp.applied(net, "cuda", "f32") == {}
    monkeypatch.setenv(sp.SPATIAL_FUSE, "fused")
    assert sp.applied(net, "cpu", "f32") == {sp.SPATIAL_FUSE: "torch"}
    assert sp.check(net, "cuda", "bf16") == "torch" and sp.check(net, "cuda", "bf16") == "torch"
    assert capsys.readouterr().err.count("[kernels] WARNING") == 1
    with pytest.raises(KernelError, match="simulated spatial_fuse"):
        sp.applied(net, "cuda", "f32")
    sp.install(net, "cpu", "f32")
    assert "forward" not in vars(net.encoder.spatial) and "forward" not in vars(net.heads.location)
    net.encoder.spatial.scatter = torch.nn.Linear(384, 16)
    assert "16 scatter channels" in sp.unsupported(net, "f32")


def test_spatial_fuse_falls_back_to_reference_with_gradient_032_r19(monkeypatch):
    monkeypatch.setattr(sp, "check", lambda net, device, precision: "fused")
    monkeypatch.setattr(sp, "load", lambda name: pytest.fail("kernel used"))
    net = mk.tiny_net()
    obs = mk.obs(net.cfg, 2, 8, seed=1)
    e0 = net.encoder.entity.embed(obs)
    want = net.encoder.spatial(e0, obs)[0]
    keys = list(net.state_dict())
    sp.install(net, "cuda", "f32")
    assert "forward" in vars(net.encoder.spatial) and list(net.state_dict()) == keys
    assert torch.equal(net.encoder.spatial(e0, obs)[0], want)
    ar, enc = torch.randn(2, net.cfg.heads.ar), net.encode(obs)
    assert torch.equal(net.heads.location(ar, enc.s8, enc.skips), type(net.heads.location).forward(net.heads.location, ar, enc.s8, enc.skips))
    with torch.no_grad():
        assert sp.usable(e0) and not sp.usable(e0.double()) and not sp.usable(e0[:, :0])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert not sp.usable(e0)


def gpu():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")


@pytest.mark.gpu
@pytest.mark.parametrize("c,side", [(32, 128), (64, 64), (64, 32), (128, 16), (128, 8), (16, 4)])
def test_spatial_norm_relu_same_as_reference_gpu_032_r19_060_r1(c, side):
    gpu()
    torch.manual_seed(c + side)
    g, mod = torch.nn.GroupNorm(c // 16, c, eps=1e-5).cuda(), kernels.load(sp.KERNEL)
    with torch.no_grad():
        g.weight.normal_()
        g.bias.normal_()
        for shift in (0.0, 30.0):
            x = torch.randn(3, c, side, side, device="cuda") * 2 + shift
            x[1] = shift
            keep, want = x.clone(), F.relu(g(x))
            got = mod.norm_relu(x, g.weight, g.bias, g.num_groups, g.eps, False)
            assert torch.equal(x, keep)
            torch.testing.assert_close(got[[0, 2]], want[[0, 2]], rtol=1e-4, atol=2e-5)
            torch.testing.assert_close(got[1], want[1], rtol=1e-2, atol=2e-2)
            assert mod.norm_relu(x, g.weight, g.bias, g.num_groups, g.eps, True) is not None and torch.equal(x, got)
        x[0, 0, 0, 0] = float("nan")
        assert torch.isnan(mod.norm_relu(x, g.weight, g.bias, g.num_groups, g.eps, False)[0, 0]).all()


@pytest.mark.gpu
@pytest.mark.parametrize("b,n", [(1, 1), (3, 40), (16, 200)])
def test_spatial_front_same_as_scatter_mean_gpu_032_r19_060_r1(b, n):
    gpu()
    net = full().cuda()
    obs = mk.obs(net.cfg, b, n, seed=n).to("cuda")
    obs.entity_cell[:] %= 7
    obs.entity_mask[:, ::3] = False
    s, e0 = net.encoder.spatial, torch.randn(b, n, 384, device="cuda")
    with torch.no_grad():
        want = torch.cat([obs.spatial.float(), s.scatter_mean(e0, obs, obs.spatial.shape[-1])], 1)
        got = kernels.load(sp.KERNEL).front(obs.spatial.float(), s.scatter(e0), obs.entity_cell.long(), obs.entity_mask)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
        assert torch.equal(got == 0, want == 0) and torch.equal(got, kernels.load(sp.KERNEL).front(obs.spatial.float(), s.scatter(e0), obs.entity_cell.long(), obs.entity_mask))
        bad = torch.where(obs.entity_mask, obs.entity_cell.long(), torch.full_like(obs.entity_cell.long(), -1))
        bad[:, ::6] = torch.where(obs.entity_mask[:, ::6], bad[:, ::6], 99_999)
        assert torch.equal(kernels.load(sp.KERNEL).front(obs.spatial.float(), s.scatter(e0), bad, obs.entity_mask), got)


@pytest.mark.gpu
@pytest.mark.parametrize("b,c,s,side", [(1, 1, 1, 1), (3, 16, 128, 8), (16, 64, 64, 32), (2, 32, 7, 37)])
def test_spatial_join_and_tail_same_as_reference_gpu_032_r19_060_r1(b, c, s, side):
    gpu()
    torch.manual_seed(side)
    x, y, out, mod = torch.randn(b, c, side, side, device="cuda"), torch.randn(b, s, side, side, device="cuda"), torch.nn.Conv2d(c, 1, 1).cuda(), kernels.load(sp.KERNEL)
    x[0, 0, 0, 0] = 0.0
    with torch.no_grad():
        assert torch.equal(mod.join(x, y), torch.cat([F.relu(x), y], 1))
        torch.testing.assert_close(mod.tail(x, out.weight, out.bias), out(F.relu(x)).flatten(1), rtol=1e-4, atol=1e-5)
        x[0, 0, 0, 0] = float("nan")
        assert torch.isnan(mod.join(x, y)[0, 0, 0, 0]) and torch.isnan(mod.tail(x, out.weight, out.bias)[0, 0])


@pytest.mark.gpu
@pytest.mark.parametrize("b", [1, 16])
def test_spatial_location_head_same_as_reference_gpu_032_r19_060_r1(monkeypatch, b):
    gpu()
    net = full().cuda()
    on = copy.deepcopy(net)
    monkeypatch.setenv(sp.SPATIAL_FUSE, "fused")
    sp.install(on, "cuda", "f32")
    assert "forward" in vars(on.heads.location) and list(on.state_dict()) == list(net.state_dict())
    with torch.no_grad():
        obs, ar = mk.obs(net.cfg, b, 64, seed=b).to("cuda"), torch.randn(b, net.cfg.heads.ar, device="cuda")
        enc = net.encode(obs)
        torch.testing.assert_close(on.heads.location(ar, enc.s8, enc.skips), net.heads.location(ar, enc.s8, enc.skips), rtol=1e-3, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("b", [1, 2, 16])
def test_spatial_fuse_act_same_as_reference_eager_and_graph_gpu_032_r19_060_r1(monkeypatch, b):
    gpu()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    net = full().cuda()
    on = copy.deepcopy(net)
    monkeypatch.setenv(sp.SPATIAL_FUSE, "fused")
    sp.install(on, "cuda", "f32")
    assert "forward" in vars(on.encoder.spatial)
    ga = GraphedAct(on, torch.device("cuda"), "f32")
    for seed in (1, 2):
        obs, st = mk.obs(net.cfg, b, 64, seed=seed).to("cuda"), net.zero_state(b, "cuda")
        with torch.no_grad():
            e0 = net.encoder.entity.embed(obs)
            for x, y in zip([*on.encoder.spatial(e0, obs)[1], on.encoder.spatial(e0, obs)[0]], [*net.encoder.spatial(e0, obs)[1], net.encoder.spatial(e0, obs)[0]], strict=True):
                torch.testing.assert_close(x, y, rtol=1e-3, atol=1e-4)
        want, eager, graph = net.act(obs, st, 0.0), on.act(obs, st, 0.0), ga(obs, st, 0.0)
        for got in (eager, graph):
            assert torch.equal(got.chosen["action"], want.chosen["action"])
            torch.testing.assert_close(got.head_logp, want.head_logp, rtol=1e-3, atol=1e-3)
