import copy

import pytest
import torch

import model_kit as mk
from uranium import device as dv
from uranium import kernels
from uranium.agent.model import GraphedAct
from uranium.kernels import KernelError
from uranium.kernels import bypass as bp
from uranium.model.config import UraniumNetConfig
from uranium.model.heads import table_columns
from uranium.model.net import UraniumNet


def full():
    torch.manual_seed(0)
    return UraniumNet(UraniumNetConfig(), table_columns()).eval()


def test_bypass_fuse_switch_default_reference_and_listed_060_r1(monkeypatch):
    monkeypatch.delenv(bp.BYPASS_FUSE, raising=False)
    assert bp.requested() == "torch"
    monkeypatch.setenv(bp.BYPASS_FUSE, "on")
    with pytest.raises(ValueError):
        bp.requested()
    assert bp.BYPASS_FUSE in dv.IMPL_SWITCHES


def test_bypass_fuse_start_error_and_unsupported_060_r1(monkeypatch, capsys):
    def fail(name):
        raise RuntimeError(f"simulated {name}")

    m = full().heads.bypass
    monkeypatch.setattr(kernels, "_LOADED", {})
    monkeypatch.setattr(kernels, "_ERRORS", {})
    monkeypatch.setattr(kernels, "build", fail)
    monkeypatch.setattr(bp, "_WARNED", set())
    monkeypatch.setenv(bp.BYPASS_FUSE, "torch")
    assert bp.applied(m, "cuda", "f32") == {}
    monkeypatch.setenv(bp.BYPASS_FUSE, "fused")
    assert bp.applied(m, "cpu", "f32") == {bp.BYPASS_FUSE: "torch"}
    assert bp.check(m, "cuda", "bf16") == "torch" and bp.check(m, "cuda", "bf16") == "torch"
    assert capsys.readouterr().err.count("[kernels] WARNING") == 1
    with pytest.raises(KernelError, match="simulated bypass_fuse"):
        bp.applied(m, "cuda", "f32")
    bp.install(m, "cpu", "f32")
    assert "attend" not in vars(m)
    m.heads = 4
    assert "head width 64" in bp.unsupported(m, "f32")


def test_bypass_fuse_falls_back_to_reference_with_gradient_or_autocast_032_r19(monkeypatch):
    monkeypatch.setattr(bp, "check", lambda m, device, precision: "fused")
    monkeypatch.setattr(bp, "load", lambda name: pytest.fail("kernel used"))
    m = full().heads.bypass
    q, e, mask = torch.randn(2, 256), torch.randn(2, 5, 384), torch.ones(2, 5, dtype=torch.bool)
    want, keys = m.attend(q, e, mask), list(m.state_dict())
    bp.install(m, "cuda", "f32")
    assert "attend" in vars(m) and list(m.state_dict()) == keys and torch.equal(m.attend(q, e, mask), want)
    with torch.no_grad():
        assert bp.usable(q, e) and not bp.usable(q.double(), e) and not bp.usable(q, e[:, :0]) and not bp.usable(q, torch.zeros(1, bp.MAX_UNITS + 1, 1))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert not bp.usable(q, e)


def folded(m, q, e, mask):
    b, _, d = e.shape
    qh, kw, vw = q.view(b, m.heads, -1), m.k.weight.view(m.heads, -1, d), m.v.weight.view(m.heads, -1, d)
    s = torch.einsum("bhi,hij,bnj->bhn", qh, kw, e) + (qh * m.k.bias.view(m.heads, -1)).sum(2, keepdim=True)
    w = torch.softmax((s / qh.shape[2] ** 0.5).masked_fill(~mask[:, None], -1e9), 2) * mask.any(1)[:, None, None]
    return (torch.einsum("bhj,hij->bhi", w @ e, vw) + w.sum(2, keepdim=True) * m.v.bias.view(m.heads, -1)).reshape(b, -1)


def inputs(m, b, n, device="cpu"):
    g = torch.Generator().manual_seed(b * 1000 + n)
    with torch.no_grad():
        for p in (m.k.bias, m.v.bias):
            p.copy_(torch.randn(p.shape, generator=g) * 3)
    q, e, mask = torch.randn(b, 256, generator=g) * 2, torch.randn(b, n, 384, generator=g), torch.rand(b, n, generator=g) > 0.4
    mask[0] = True
    if b > 1:
        mask[1] = False
    if b > 2:
        mask[2] = False
        mask[2, n - 1] = True
    return q.to(device), e.to(device), mask.to(device)


@pytest.mark.parametrize("b,n", [(1, 1), (3, 7), (4, 40)])
def test_bypass_folded_order_is_the_same_formula_with_bias_and_masks_032_r19(b, n):
    m = full().heads.bypass.double()
    q, e, mask = (t.double() if t.is_floating_point() else t for t in inputs(m, b, n))
    with torch.no_grad():
        want, got = m.attend(q, e, mask), folded(m, q, e, mask)
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-7)
    assert b == 1 or not got[1].any() and not want[1].any()


@pytest.mark.gpu
@pytest.mark.parametrize("b,n", [(1, 1), (3, 2), (4, 255), (4, 256), (4, 257), (16, 400), (3, 2048)])
def test_bypass_kernel_same_as_reference_bias_masks_empty_rows_gpu_032_r19_060_r1(b, n):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    m = full().cuda().heads.bypass
    q, e, mask = inputs(m, b, n, "cuda")
    mod = kernels.load(bp.KERNEL)
    with torch.no_grad():
        args = (mask, m.k.weight, m.k.bias, m.v.weight, m.v.bias)
        want, got = m.attend(q, e, mask), mod.attend(q, e, *args)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=2e-5)
        assert b == 1 or not got[1].any()
        torch.testing.assert_close(mod.attend(q, torch.where(mask[:, :, None], e, float("nan")), *args), got, rtol=1e-6, atol=1e-6)
        if b > 2 and n > 2:
            q[2, 0] = float("nan")
            want, got = m.attend(q, e, mask), mod.attend(q, e, *args)
            assert want[2].isnan().any() and torch.equal(got.isnan(), want.isnan())


@pytest.mark.gpu
@pytest.mark.parametrize("b", [1, 2, 16])
def test_bypass_fuse_act_same_as_reference_eager_and_graph_gpu_032_r19_060_r1(monkeypatch, b):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    net = full().cuda()
    with torch.no_grad():
        net.heads.bypass.out.weight.normal_(0, 0.02)
    on = copy.deepcopy(net)
    monkeypatch.setenv(bp.BYPASS_FUSE, "fused")
    bp.install(on.heads.bypass, "cuda", "f32")
    assert "attend" in vars(on.heads.bypass)
    ga = GraphedAct(on, torch.device("cuda"), "f32")
    for seed in (1, 2):
        obs, st = mk.obs(net.cfg, b, 64, seed=seed).to("cuda"), net.zero_state(b, "cuda")
        want, eager, graph = net.act(obs, st, 0.0), on.act(obs, st, 0.0), ga(obs, st, 0.0)
        for got in (eager, graph):
            assert torch.equal(got.chosen["action"], want.chosen["action"])
            torch.testing.assert_close(got.head_logp, want.head_logp, rtol=1e-3, atol=1e-3)
