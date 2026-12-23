import copy

import pytest
import torch

import model_kit as mk
from uranium import device as dv
from uranium import kernels
from uranium.kernels import KernelError
from uranium.kernels import small as sm
from uranium.model.config import UraniumNetConfig
from uranium.model.heads import table_columns
from uranium.model.net import UraniumNet


def test_small_linear_switch_default_reference_and_listed_060_r1(monkeypatch):
    monkeypatch.delenv(sm.SMALL_LINEAR, raising=False)
    assert sm.requested() == "torch"
    monkeypatch.setenv(sm.SMALL_LINEAR, "on")
    with pytest.raises(ValueError):
        sm.requested()
    assert sm.SMALL_LINEAR in dv.IMPL_SWITCHES


def test_small_linear_start_error_and_unsupported_precision_060_r1(monkeypatch, capsys):
    def fail(name):
        raise RuntimeError(f"simulated {name}")

    net = UraniumNet(UraniumNetConfig(), table_columns())
    monkeypatch.setattr(kernels, "_LOADED", {})
    monkeypatch.setattr(kernels, "_ERRORS", {})
    monkeypatch.setattr(kernels, "build", fail)
    monkeypatch.setattr(sm, "_WARNED", set())
    monkeypatch.setenv(sm.SMALL_LINEAR, "torch")
    assert sm.applied(net, "cuda", "f32") == {}
    monkeypatch.setenv(sm.SMALL_LINEAR, "fused")
    assert sm.applied(net, "cpu", "f32") == {sm.SMALL_LINEAR: "torch"}
    assert sm.check(net, "cuda", "bf16") == "torch" and sm.check(net, "cuda", "bf16") == "torch"
    assert capsys.readouterr().err.count("[kernels] WARNING") == 1
    assert sm.check(mk.tiny_net(), "cuda", "f32") == "torch" and "no large linear layer" in capsys.readouterr().err
    with pytest.raises(KernelError, match="simulated core_loop"):
        sm.applied(net, "cuda", "f32")


def test_small_linear_targets_and_untouched_reference_032_r19(monkeypatch):
    net = UraniumNet(UraniumNetConfig(), table_columns())
    names = set(sm.targets(net))
    assert {"heads.type_in", "heads.ar_s", "encoder.map", "encoder.pool.out", "core_skip", "heads.bypass.query", "encoder.scalar.out"} <= names
    assert all(m.out_features % 32 == 0 for m in sm.targets(net).values())
    monkeypatch.setenv(sm.SMALL_LINEAR, "fused")
    sm.install(net, "cpu", "f32")
    assert not any("forward" in vars(m) for m in net.modules())


def test_small_linear_copy_uses_its_own_weights_032_r19(monkeypatch):
    monkeypatch.setattr(sm, "check", lambda net, device, precision: "fused")
    net = torch.nn.Sequential(torch.nn.Linear(512, 512))
    sm.install(net, "cuda", "f32")
    assert "forward" in vars(net[0])
    twin = copy.deepcopy(net)
    with torch.no_grad():
        twin[0].weight.zero_()
        twin[0].bias.zero_()
    x = torch.randn(17, 512)
    assert not twin(x).any() and torch.equal(net(x), torch.nn.functional.linear(x, net[0].weight, net[0].bias))


def test_small_linear_only_few_f32_rows_without_gradient_032_r19():
    x = torch.zeros(8, 4)
    assert not sm.usable(x)
    with torch.no_grad():
        assert sm.usable(x) and not sm.usable(torch.zeros(17, 4)) and not sm.usable(x, 7) and not sm.usable(torch.zeros(2, 3, 4)) and not sm.usable(x.double()) and not sm.usable(x[:0])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert not sm.usable(x)


@pytest.mark.gpu
@pytest.mark.parametrize("b", [1, 2, 3, 8, 9, 16, 17])
def test_small_linear_act_same_as_reference_gpu_032_r19_060_r1(monkeypatch, b):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    torch.manual_seed(0)
    net = UraniumNet(UraniumNetConfig(), table_columns()).cuda().eval()
    obs, st = mk.obs(net.cfg, b, 64, seed=b).to("cuda"), net.zero_state(b, "cuda")
    monkeypatch.setenv(sm.SMALL_LINEAR, "fused")
    want = net.act(obs, st, 0.0)
    keys = list(net.state_dict())
    sm.install(net, "cuda", "f32")
    assert list(net.state_dict()) == keys and sum("forward" in vars(m) for m in net.modules()) == len(sm.targets(net))
    got = net.act(obs, st, 0.0)
    assert all(torch.equal(got.chosen[k], want.chosen[k]) for k in want.chosen)
    torch.testing.assert_close(got.head_logp, want.head_logp, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(got.state.g, want.state.g, rtol=1e-3, atol=2e-4)
    with torch.no_grad():
        for n, m in sm.targets(net).items():
            x = torch.randn(b, m.in_features, device="cuda")
            torch.testing.assert_close(m(x), torch.nn.functional.linear(x, m.weight, m.bias), rtol=1e-3, atol=1e-3, msg=lambda t, n=n: f"{n}: {t}")
        m = net.heads.type_in
        m.weight.mul_(2)
        torch.testing.assert_close(m(x[:, :1].expand(b, m.in_features)), torch.nn.functional.linear(x[:, :1].expand(b, m.in_features), m.weight, m.bias), rtol=1e-3, atol=1e-3)


def test_small_linear_row_limit_by_shape_032_r19():
    assert sm.max_rows(torch.nn.Linear(5120, 1024)) == 16 and sm.max_rows(torch.nn.Linear(5771, 256)) == 16 and sm.max_rows(torch.nn.Linear(1667, 1024)) == 2


def test_small_linear_wide_unaligned_layer_skips_kernel_above_two_rows_032_r19(monkeypatch):
    seen = []

    class Kernel:
        def dense(self, x, w, b):
            seen.append((tuple(x.shape), w.shape[0]))
            return torch.nn.functional.linear(x, w, b)

    monkeypatch.setattr(sm, "check", lambda net, device, precision: "fused")
    monkeypatch.setattr(sm, "load", lambda name: Kernel())
    net = torch.nn.ModuleList([torch.nn.Linear(1667, 1024), torch.nn.Linear(5120, 512)])
    sm.install(net, "cuda", "f32")
    with torch.no_grad():
        for rows in (2, 3, 16, 17):
            for m in net:
                m(torch.zeros(rows, m.in_features))
    assert seen == [((2, 1667), 1024), ((2, 5120), 512), ((3, 5120), 512), ((16, 5120), 512)]


@pytest.mark.gpu
@pytest.mark.parametrize("i", [1, 31, 255, 257, 395, 550, 1023, 1667, 5771, 128, 1920, 256, 768, 1024, 3072, 4096, 5120, 8192])
def test_small_linear_kernel_same_as_reference_any_width_gpu_032_r19_060_r1(i):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    torch.manual_seed(i)
    m, mod = torch.nn.Linear(i, 64).cuda(), kernels.load("core_loop")
    with torch.no_grad():
        for b in (1, 2, 3, 8, 9, 16, 17, 33):
            x = torch.randn(b, i, device="cuda")
            torch.testing.assert_close(mod.dense(x, m.weight, m.bias), torch.nn.functional.linear(x, m.weight, m.bias), rtol=1e-4, atol=2e-5)
