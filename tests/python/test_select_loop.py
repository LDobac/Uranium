import pytest
import torch

import model_kit as mk
from uranium import device as dv
from uranium import kernels
from uranium.kernels import KernelError
from uranium.kernels import select as sk
from uranium.model.config import UraniumNetConfig
from uranium.model.heads import ActionTable, PolicyHeads, table_columns


def heads(seed=0, **over):
    torch.manual_seed(seed)
    cfg = UraniumNetConfig()
    for k, v in over.items():
        setattr(cfg.heads, k, v)
    h = PolicyHeads(cfg, ActionTable(table_columns())).eval()
    with torch.no_grad():
        h.sel_key.weight.mul_(4)
        h.sel_query.weight.mul_(3)
    return cfg, h


def test_select_loop_switch_default_reference_and_listed_060_r1(monkeypatch):
    monkeypatch.delenv(sk.SELECT_LOOP, raising=False)
    assert sk.requested() == "torch"
    monkeypatch.setenv(sk.SELECT_LOOP, "on")
    with pytest.raises(ValueError):
        sk.requested()
    assert sk.SELECT_LOOP in dv.IMPL_SWITCHES and sk.SELECT_LOOP_MODES == ("torch", "fused")


def test_select_loop_load_failure_is_start_error_060_r1(monkeypatch):
    def fail(name):
        raise RuntimeError(f"simulated {name}")

    monkeypatch.setattr(kernels, "_LOADED", {})
    monkeypatch.setattr(kernels, "_ERRORS", {})
    monkeypatch.setattr(kernels, "build", fail)
    _, h = heads()
    monkeypatch.setenv(sk.SELECT_LOOP, "torch")
    assert sk.applied(h, "cuda") == {}
    monkeypatch.setenv(sk.SELECT_LOOP, "fused")
    assert sk.applied(h, "cpu") == {sk.SELECT_LOOP: "torch"}
    with pytest.raises(KernelError, match="simulated select_loop"):
        sk.applied(h, "cuda")


def test_select_loop_unsupported_shape_warns_once_060_r1(monkeypatch, capsys):
    monkeypatch.setattr(sk, "_WARNED", set())
    monkeypatch.setattr(sk, "load", lambda name: pytest.fail("loaded"))
    monkeypatch.setenv(sk.SELECT_LOOP, "fused")
    _, h = heads(key=32)
    assert sk.check(h, "cuda") == "torch" and sk.check(h, "cuda") == "torch"
    err = capsys.readouterr().err
    assert err.count("[kernels] WARNING") == 1 and "key width 32" in err


def test_select_loop_same_draws_as_reference_032_r19():
    g, h = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    got = sk.draw(3, 5, 4, "cpu", g).view(4, 3, 6)
    want = [torch.empty(3, 6).uniform_(1e-6, 1.0 - 1e-6, generator=h) for _ in range(4)]
    assert torch.equal(got, torch.stack(want)) and torch.equal(g.get_state(), h.get_state())


def test_select_loop_only_in_act_032_r19(monkeypatch):
    asked = []
    monkeypatch.setattr(sk, "check", lambda heads, device: asked.append(1) or "torch")
    net = mk.tiny_net()
    obs = mk.obs(net.cfg, 2, 6)
    st = net.zero_state(2)
    net.act(obs, st)
    assert asked == [1]
    with torch.no_grad():
        enc = net.encode(obs)
        s, u, _ = net.core_step(enc.x, st)
        out = net.heads(net.skip(s, u), enc, obs)
    assert asked == [1] and out["dists"]["selected"] is not None


@pytest.mark.gpu
@pytest.mark.parametrize("b,n,temp", [(1, 256, 1.0), (16, 256, 1.0), (16, 255, 0.7), (40, 512, 0.0), (64, 130, 1.0), (24, 1, 1.0), (33, 70, 0.7)])
def test_select_loop_same_as_reference_gpu_032_r19_060_r1(monkeypatch, b, n, temp):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    cfg, h = heads()
    h = h.cuda()
    obs = mk.obs(cfg, b, n, seed=b).to("cuda")
    gen = torch.Generator("cuda").manual_seed(b)
    obs.unit_cap[:] |= torch.rand(obs.unit_cap.shape, device="cuda", generator=gen) < 0.6
    obs.unit_cap[::3] = False
    e = torch.randn(b, n, cfg.entity.d_model, device="cuda", generator=gen)
    ar = torch.randn(b, cfg.heads.ar, device="cuda", generator=gen)
    use = (h.table.uses_select == 1).nonzero().flatten()
    act = use[torch.randint(0, len(use), (b,), device="cuda", generator=gen)]
    act[4::5] = (h.table.uses_select == 0).nonzero()[0]
    info = h.table.info(act)
    out = {}
    with torch.no_grad():
        for mode in sk.SELECT_LOOP_MODES:
            monkeypatch.setenv(sk.SELECT_LOOP, mode)
            assert sk.check(h, "cuda") == mode
            g = torch.Generator("cuda").manual_seed(3)
            out[mode] = (*h.selected(ar, e, obs, info, None, temp, g, dists=False), g.get_state())
    (x, xa, xg), (y, ya, yg) = out["torch"], out["fused"]
    assert y["dists"] is None and torch.equal(xg, yg)
    assert torch.equal(x["chosen"], y["chosen"]) and torch.equal(x["units"], y["units"])
    assert b < 16 or n < 2 or x["units"].any()
    torch.testing.assert_close(y["logp"], x["logp"], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y["entropy"], x["entropy"], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ya, xa, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_select_loop_last_supported_width_gpu_032_r19(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    cfg, h = heads()
    h, n = h.cuda(), sk.MAX_UNITS
    obs = mk.obs(cfg, 2, n, seed=2).to("cuda")
    obs.unit_cap[:] = True
    gen = torch.Generator("cuda").manual_seed(2)
    e, ar = torch.randn(2, n, cfg.entity.d_model, device="cuda", generator=gen), torch.randn(2, cfg.heads.ar, device="cuda", generator=gen)
    info = h.table.info((h.table.uses_select == 1).nonzero().flatten()[:2])
    out = {}
    with torch.no_grad():
        for mode in sk.SELECT_LOOP_MODES:
            monkeypatch.setenv(sk.SELECT_LOOP, mode)
            out[mode] = h.selected(ar, e, obs, info, None, 1.0, torch.Generator("cuda").manual_seed(3), dists=False)[0]
    assert torch.equal(out["torch"]["chosen"], out["fused"]["chosen"]) and torch.equal(out["torch"]["units"], out["fused"]["units"])


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["f32", "bf16"])
@pytest.mark.parametrize("temp", [0.0, 1.0])
def test_select_loop_graph_replay_same_as_eager_gpu_032_r19(monkeypatch, precision, temp):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    if precision == "bf16" and torch.version.hip:
        pytest.skip("bf16 is the CUDA host precision (032-R8)")
    from uranium.agent.model import GraphedAct
    from uranium.model.net import UraniumNet

    monkeypatch.setenv(sk.SELECT_LOOP, "fused")
    torch.manual_seed(0)
    net = UraniumNet(UraniumNetConfig(), table_columns()).cuda().eval()
    ga = GraphedAct(net, torch.device("cuda"), precision)
    st = net.zero_state(2, "cuda")
    ga(mk.obs(net.cfg, 2, 64, seed=1).to("cuda"), st, temp)
    obs = mk.obs(net.cfg, 2, 64, seed=2).to("cuda")
    torch.cuda.manual_seed(5)
    got = ga(obs, st, temp)
    torch.cuda.manual_seed(5)
    want = ga.eager(obs, st, temp)
    assert len(ga.graphs) == 1 and not ga.eager_keys
    assert all(torch.equal(got.chosen[k], want.chosen[k]) for k in want.chosen)
    torch.testing.assert_close(got.head_logp, want.head_logp, rtol=1e-3, atol=1e-3)
    ga.reset()
