from dataclasses import fields

import pytest
import torch

import model_kit as mk
from uranium import device as dv
from uranium import kernels
from uranium.kernels import KernelError
from uranium.kernels import core as ck
from uranium.model.config import UraniumNetConfig
from uranium.model.core import Core, State


def core(inp_norm=True, form="dreamer", **memory):
    torch.manual_seed(0)
    cfg = UraniumNetConfig()
    cfg.core.gru_norm, cfg.core.gru_form, cfg.core.inp_norm = bool(form), form or "split", inp_norm
    for k, v in memory.items():
        setattr(cfg.memory, k, v)
    return cfg, Core(cfg).eval()


def test_core_loop_switch_default_reference_and_listed_060_r1(monkeypatch):
    monkeypatch.delenv(ck.CORE_LOOP, raising=False)
    assert ck.requested() == "torch"
    monkeypatch.setenv(ck.CORE_LOOP, "on")
    with pytest.raises(ValueError):
        ck.requested()
    assert ck.CORE_LOOP in dv.IMPL_SWITCHES


def test_core_loop_load_failure_is_start_error_060_r1(monkeypatch):
    def fail(name):
        raise RuntimeError(f"simulated {name}")

    monkeypatch.setattr(kernels, "_LOADED", {})
    monkeypatch.setattr(kernels, "_ERRORS", {})
    monkeypatch.setattr(kernels, "build", fail)
    _, c = core()
    monkeypatch.setenv(ck.CORE_LOOP, "torch")
    assert ck.applied(c, "cuda") == {}
    monkeypatch.setenv(ck.CORE_LOOP, "fused")
    assert ck.applied(c, "cpu") == {ck.CORE_LOOP: "torch"}
    with pytest.raises(KernelError, match="simulated core_loop"):
        ck.applied(c, "cuda")


@pytest.mark.parametrize("kw,why", [({"form": ""}, "GRU form"), ({"form": "x"}, "GRU form"), ({"heads": 32, "read_heads": 32}, "head width 64"), ({"tokens": 48}, "48 memory tokens"), ({"tokens": 160}, "160 memory tokens")])
def test_core_loop_unsupported_shape_warns_once_060_r1(monkeypatch, capsys, kw, why):
    monkeypatch.setattr(ck, "_WARNED", set())
    monkeypatch.setattr(ck, "load", lambda name: pytest.fail("loaded"))
    monkeypatch.setenv(ck.CORE_LOOP, "fused")
    _, c = core(**kw)
    assert ck.check(c, "cuda") == "torch" and ck.check(c, "cuda") == "torch"
    err = capsys.readouterr().err
    assert err.count("[kernels] WARNING") == 1 and why in err


def test_core_loop_only_in_act_032_r19(monkeypatch):
    asked = []
    monkeypatch.setattr(ck, "check", lambda c, device: asked.append(1) or "torch")
    net = mk.tiny_net()
    obs, st = mk.obs(net.cfg, 2, 6), net.zero_state(2)
    net.act(obs, st)
    assert asked == [1]
    with torch.no_grad():
        net.core_step(net.encode(obs).x, st)
    assert asked == [1]


def filled(cfg, c, n):
    b = len(n)
    s = c.zero_state(b, "cuda")
    s.h.normal_()
    s.g.uniform_(-1, 1)
    return c.refresh(State(s.g, s.h, s.k, s.v, torch.tensor(n, device="cuda")))


def close(got, want):
    for f in fields(State):
        torch.testing.assert_close(getattr(got, f.name), getattr(want, f.name), rtol=1e-3, atol=2e-4, msg=lambda m, k=f.name: f"{k}: {m}")


@pytest.mark.gpu
@pytest.mark.parametrize("inp_norm", [True, False])
@pytest.mark.parametrize("n", [[0], [7], [6, 1023], [0, 7, 8, 15, 500, 1015, 1023, 1031, 4095], [7 + 8 * i for i in range(16)], [3 + 5 * i for i in range(17)]])
def test_core_loop_same_as_reference_gpu_032_r19_060_r1(monkeypatch, inp_norm, n):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    cfg, c = core(inp_norm)
    c = c.cuda()
    monkeypatch.setenv(ck.CORE_LOOP, "fused")
    assert ck.check(c, "cuda") == "fused"
    with torch.no_grad():
        a = b = filled(cfg, c, n)
        for i in range(3):
            x = torch.randn(len(n), cfg.summary.x, device="cuda")
            before = [getattr(b, f.name).clone() for f in fields(State)]
            out, u, nxt = c.step(x, a)
            got, gu, gs = ck.step(c, x, b)
            assert all(torch.equal(t, getattr(b, f.name)) for t, f in zip(before, fields(State)))
            torch.testing.assert_close(got, out, rtol=1e-3, atol=2e-4)
            torch.testing.assert_close(gu, u, rtol=1e-3, atol=2e-4)
            close(gs, nxt)
            a, b = nxt, gs


@pytest.mark.gpu
def test_core_loop_graph_capture_writes_due_rows_gpu_032_r19(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    cfg, c = core()
    c = c.cuda()
    monkeypatch.setenv(ck.CORE_LOOP, "fused")
    with torch.no_grad():
        s, x = filled(cfg, c, [3, 3]), torch.randn(2, cfg.summary.x, device="cuda")
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            ck.step(c, x, s)
        side.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _, _, got = ck.step(c, x, s)
        for n in ([3, 3], [7, 4], [15, 1023]):
            s.n.copy_(torch.tensor(n, device="cuda"))
            x.normal_()
            g.replay()
            close(got, c.step(x, s)[2])
        g.reset()


@pytest.mark.gpu
def test_core_loop_act_same_choices_gpu_032_r19(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    from uranium.model.heads import table_columns
    from uranium.model.net import UraniumNet

    torch.manual_seed(0)
    cfg = UraniumNetConfig()
    cfg.core.gru_norm, cfg.core.gru_form, cfg.core.inp_norm = True, "dreamer", True
    net = UraniumNet(cfg, table_columns()).cuda().eval()
    obs, st = mk.obs(cfg, 3, 64, seed=6).to("cuda"), filled(cfg, net.core, [7, 12, 1023])
    out = {}
    for mode in ck.CORE_LOOP_MODES:
        monkeypatch.setenv(ck.CORE_LOOP, mode)
        torch.cuda.manual_seed(1)
        out[mode] = net.act(obs, st, 1.0)
    a, b = out["torch"], out["fused"]
    assert all(torch.equal(a.chosen[k], b.chosen[k]) for k in a.chosen)
    torch.testing.assert_close(b.head_logp, a.head_logp, rtol=1e-3, atol=1e-3)
    close(b.state, a.state)
