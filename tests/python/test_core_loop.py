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


@pytest.mark.parametrize("kw,why", [({"form": ""}, "GRU form"), ({"form": "x"}, "GRU form"), ({"layers": 0}, "no memory layers"), ({"heads": 32, "read_heads": 32}, "head width 64"), ({"tokens": 48}, "48 memory tokens"), ({"tokens": 160}, "160 memory tokens")])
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


def seen(c, s):
    ok = c.ages(s.n // c.every)[1]
    return State(s.g, s.h * ok[:, :, None, None], s.k * ok[:, None, :, None], s.v * ok[:, None, :, None], s.n)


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
def test_core_loop_graph_reads_then_writes_due_rows_gpu_032_r19(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    cfg, c = core()
    c = c.cuda()
    monkeypatch.setenv(ck.CORE_LOOP, "fused")
    with torch.no_grad():
        s, x = filled(cfg, c, [3, 3]), torch.randn(2, cfg.summary.x, device="cuda")
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            ck.step(c, x, ck.Reads(s))
        side.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _, _, got = ck.step(c, x, ck.Reads(s))
        assert got.due is None and got.h is None
        for n in ([3, 3], [7, 4], [15, 1023]):
            s.n.copy_(torch.tensor(n, device="cuda"))
            x.normal_()
            g.replay()
            w = ck.write_due(c, got, s, None)
            assert w.due.tolist() == [i for i, v in enumerate(n) if v % 8 == 7]
            close(w.state(s), c.step(x, s)[2])
        g.reset()


@pytest.mark.gpu
@pytest.mark.parametrize("b,t", [(8, 16), (3, 21)])
def test_core_loop_seq_same_as_reference_with_resets_gpu_032_r19_060_r1(monkeypatch, b, t):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    cfg, c = core()
    c = c.cuda()
    monkeypatch.setenv(ck.CORE_LOOP, "fused")
    assert ck.check(c, "cuda") == "fused"
    s = filled(cfg, c, [(3 + 509 * i) % 1500 for i in range(b)])
    first = torch.rand(b, t, device="cuda") < 0.08
    first[0], first[1, 5], first[1, 6] = False, True, True
    x = torch.randn(b, t, cfg.summary.x, device="cuda")
    before = [getattr(s, f.name).clone() for f in fields(State)]
    with torch.no_grad():
        want, u, st, _ = c.seq_bank(x, s, first)
        got, v, nxt = ck.seq(c, x, s, first)
        more, _, end, _ = c.seq_bank(x, st)
        again, _, last = ck.seq(c, x, nxt, torch.zeros_like(first))
    for a, r in ((got, want), (v, u), (again, more)):
        torch.testing.assert_close(a, r, rtol=1e-3, atol=2e-4)
    close(seen(c, nxt), seen(c, st))
    close(seen(c, last), seen(c, end))
    assert all(torch.equal(x, getattr(s, f.name)) for x, f in zip(before, fields(State), strict=True))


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


def test_core_loop_writes_touch_only_due_slots_032_r19():
    bank = State(torch.zeros(5, 3), torch.zeros(5, 4, 2, 3), torch.zeros(5, 2, 4, 3), torch.zeros(5, 2, 4, 3), torch.zeros(5, dtype=torch.long))
    new = torch.arange(3 * 2 * 3, dtype=torch.float32).view(3, 2, 3) + 1
    w = ck.Writes(torch.ones(4, 3), torch.tensor([8, 6, 16, 8]), torch.tensor([0, 2, 3]), torch.tensor([0, 1, 0]), new, new * 10, new * 100)
    w.first(3).put_(bank, torch.tensor([4, 1, 2]))
    assert bank.n.tolist() == [0, 6, 16, 0, 8] and bank.g.sum(1).tolist() == [0, 3, 3, 0, 3]
    assert torch.equal(bank.h[4, 0], new[0]) and torch.equal(bank.h[2, 1], new[1])
    assert torch.equal(bank.k[4, :, 0], new[0] * 10) and torch.equal(bank.v[2, :, 1], new[1] * 100)
    assert int((bank.h != 0).sum()) == 12 == int((bank.k != 0).sum()) == int((bank.v != 0).sum())
    ck.Writes(torch.ones(1, 3), torch.tensor([3]), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)).put_(bank, torch.tensor([3]))
    assert bank.n.tolist() == [0, 6, 16, 3, 8] and int((bank.h != 0).sum()) == 12


@pytest.mark.gpu
@pytest.mark.parametrize("at", [[2], [3, 0], [5, 1, 4], [4, 3, 2, 1, 0]])
def test_core_loop_bank_slots_same_as_gathered_rows_gpu_032_r19(monkeypatch, at):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    from uranium.agent.model import GraphedAct, state_put_
    from uranium.kernels import pack
    from uranium.model.heads import table_columns
    from uranium.model.net import UraniumNet

    torch.manual_seed(0)
    cfg = UraniumNetConfig()
    cfg.core.gru_norm, cfg.core.gru_form, cfg.core.inp_norm = True, "dreamer", True
    net = UraniumNet(cfg, table_columns()).cuda().eval()
    base, rows = filled(cfg, net.core, [7, 12, 1023, 15, 0, 31]), torch.tensor(at, device="cuda")
    n = [64 - 9 * i for i in range(len(at))]
    obs = mk.obs(cfg, len(at), 64, seed=7).to("cuda")
    obs.entity_mask[:] = torch.arange(64, device="cuda")[None] < torch.tensor(n, device="cuda")[:, None]
    obs.is_building[:] &= obs.entity_mask
    monkeypatch.setenv(pack.ENTITY_PACK, "on")
    out = {}
    for mode in ck.CORE_LOOP_MODES:
        monkeypatch.setenv(ck.CORE_LOOP, mode)
        ga, bank = GraphedAct(net, torch.device("cuda"), "f32"), base.index(torch.arange(6, device="cuda"))
        steps = []
        for _ in range(2):
            got = ga(obs, ck.Slots(bank, rows) if mode == "fused" else bank.index(rows), 0.0, n)
            steps.append({k: v.clone() for k, v in got.chosen.items()})
            state_put_(bank, rows, got.state)
        out[mode] = steps, bank
        ga.reset()
    (a, x), (b, y) = out["torch"], out["fused"]
    assert all(torch.equal(p[k], q[k]) for p, q in zip(a, b) for k in p)
    close(y, x)
    others = [i for i in range(6) if i not in at]
    assert all(torch.equal(getattr(y, f.name)[others], getattr(base, f.name)[others]) for f in fields(State))


@pytest.mark.gpu
@pytest.mark.parametrize("share", [False, True])
@pytest.mark.parametrize("precision", ["f32", "bf16"])
def test_core_loop_graph_act_same_as_eager_over_steps_gpu_032_r19(monkeypatch, precision, share):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    if precision == "bf16" and torch.version.hip:
        pytest.skip("bf16 is the CUDA host precision (032-R8)")
    from uranium.agent.model import GraphedAct, state_put_
    from uranium.model.heads import table_columns
    from uranium.model.net import UraniumNet

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    torch.manual_seed(0)
    cfg = UraniumNetConfig()
    cfg.core.gru_norm, cfg.core.gru_form, cfg.core.inp_norm = True, "dreamer", True
    net = UraniumNet(cfg, table_columns()).cuda().eval()
    monkeypatch.setenv(ck.CORE_LOOP, "fused")
    base, rows = filled(cfg, net.core, [6, 12, 1022, 0]), torch.tensor([2, 0, 1], device="cuda")
    ga = GraphedAct(net, torch.device("cuda"), precision, share=share)
    pad = torch.tensor([0, 1, 2, 0], device="cuda")
    a, b, c = (base.index(torch.arange(4, device="cuda")) for _ in range(3))
    for i in range(3):
        obs = mk.obs(cfg, 3, 64, seed=20 + i).to("cuda")
        got = ga(obs, a.index(rows), 0.0)
        state_put_(a, rows, got.state)
        want = ga.eager(obs, ck.Slots(b, rows), 0.0)
        state_put_(b, rows, want.state)
        assert all(torch.equal(got.chosen[k], want.chosen[k]) for k in want.chosen)
        same = ga.eager(obs.index(pad), ck.Slots(c, rows[pad]), 0.0)
        state_put_(c, rows, same.state.first(3))
        assert all(torch.equal(got.chosen[k], same.chosen[k][:3]) for k in same.chosen)
        close(a, c)
        if precision == "f32":
            close(b, a)
    assert len(ga.graphs) == 1 and not ga.eager_keys
    ga.reset()
