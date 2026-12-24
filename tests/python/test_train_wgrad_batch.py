import contextlib
import shutil
import sys

import pytest
import torch

import model_kit as kit
from test_train_compile import bf16_grad_error
from uranium import device as dv
from uranium.model import wgrad
from uranium.model.core import Bank, State, _seq_flat
from uranium.model.stage1 import bf16_linears

FORMS = {"plain": {}, "split": {"gru_norm": True, "inp_norm": True}, "x": {"gru_norm": True, "inp_norm": True, "gru_form": "x"},
         "dreamer": {"gru_norm": True, "inp_norm": True, "gru_form": "dreamer"}}
TOL = {"rtol": 1e-5, "atol": 1e-6}


def _net(form: str, seed: int = 4):
    return kit.tiny_net(seed=seed, core=FORMS[form]) if FORMS[form] else kit.tiny_net(seed=seed)


def _inputs(net, b: int = 3, t: int = 16, seed: int = 5):
    torch.manual_seed(seed)
    x = torch.randn(b, t, net.cfg.summary.x)
    first = torch.zeros(b, t, dtype=torch.bool)
    first[1, 6] = True
    s0 = net.zero_state(b)
    s0 = net.core.refresh(State(torch.randn_like(s0.g), torch.randn_like(s0.h), s0.k, s0.v, torch.tensor([3, 0, 13])[:b]))
    return x, first, s0


def _loss(outs, us, s, bank):
    return outs.float().pow(2).sum() + us.float().sum() + s.h.float().sum() + s.k.float().pow(2).sum() + bank.k.float().sum() + bank.h.float().pow(2).sum()


def _run(net, x, first, s0, dense: bool, batch: bool, amp: bool = False, shared: bool = False, state_grad: bool = False):
    net.zero_grad(set_to_none=True)
    xi = x.clone().requires_grad_()
    if state_grad:
        s0 = State(s0.g.detach().clone().requires_grad_(), s0.h.detach().clone().requires_grad_(), s0.k, s0.v, s0.n)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp), bf16_linears(net.core) if shared else contextlib.nullcontext():
        outs, us, s, bank = net.core.seq_bank_eager(xi, s0, first, dense, batch)
        loss = _loss(outs, us, s, bank)
    loss.backward()
    grads = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}
    if state_grad:
        grads["s0.g"], grads["s0.h"] = s0.g.grad.clone(), s0.h.grad.clone()
    return outs.detach(), s, bank, xi.grad.clone(), grads


def _sink_calls(monkeypatch) -> list:
    seen = []
    real = wgrad._Sink.backward

    def spy(ctx, dy, x):
        seen.append((tuple(dy.shape), tuple(x.shape)))
        return real(ctx, dy, x)

    monkeypatch.setattr(wgrad._Sink, "backward", staticmethod(spy))
    return seen


def _same_grads(got: dict, want: dict, rtol: float = 1e-5) -> None:
    assert got.keys() == want.keys()
    for k, v in want.items():
        torch.testing.assert_close(got[k], v, rtol=rtol, atol=rtol * float(v.abs().max().clamp_min(1e-3)), msg=lambda m, k=k: f"{k}: {m}")


def test_wgrad_batch_switch_default_off_and_listed_032_r19(monkeypatch):
    monkeypatch.delenv(wgrad.WGRAD_BATCH, raising=False)
    assert wgrad.wgrad_batch() is False
    monkeypatch.setenv(wgrad.WGRAD_BATCH, "on")
    assert wgrad.wgrad_batch() is True
    monkeypatch.setenv(wgrad.WGRAD_BATCH, "16")
    with pytest.raises(ValueError):
        wgrad.wgrad_batch()
    assert wgrad.WGRAD_BATCH in dv.IMPL_SWITCHES and wgrad.WGRAD_BATCH_MODES == ("off", "on")


@pytest.mark.parametrize("dense", [True, False])
@pytest.mark.parametrize("form", list(FORMS))
def test_wgrad_batch_seq_bank_equals_reference_f32_032_r19_032_r37(monkeypatch, form, dense):
    net = _net(form)
    core = net.core
    x, first, s0 = _inputs(net)
    ref = _run(net, x, first, s0, dense, False, state_grad=True)
    seen = _sink_calls(monkeypatch)
    got = _run(net, x, first, s0, dense, True, state_grad=True)
    assert ref[4]["s0.g"].abs().sum() > 0 and ref[4]["s0.h"].abs().sum() > 0
    n_step, n_write = len(core.step_linears()), len(core.write_linears())
    assert len(seen) == n_step + n_write
    rows = x.shape[0] * x.shape[1]
    assert sum(1 for dy, _ in seen if dy[0] == rows) >= n_step
    if not dense:
        assert any(dy[0] < rows for dy, _ in seen)
    assert torch.equal(got[0], ref[0])
    for name in ("g", "h", "k", "v", "n"):
        assert torch.equal(getattr(got[1], name).detach(), getattr(ref[1], name).detach()), name
    for name in ("h", "k", "v", "ok"):
        assert torch.equal(getattr(got[2], name).detach(), getattr(ref[2], name).detach()), name
    torch.testing.assert_close(got[3], ref[3], **TOL)
    _same_grads(got[4], ref[4])
    assert any(k.startswith("core.gru.") for k in got[4]) and "core.layers.0.l1.weight" in got[4] and "core.read_q.weight" in got[4]


def test_wgrad_batch_sparse_without_writes_leaves_write_grads_unset_032_r19(monkeypatch):
    net = _net("plain")
    b, t = 2, 1
    x = torch.randn(b, t, net.cfg.summary.x)
    s0 = net.zero_state(b)
    seen = _sink_calls(monkeypatch)
    ref = _run(net, x, None, s0, False, False)
    got = _run(net, x, None, s0, False, True)
    assert len(seen) == len(net.core.step_linears())
    assert "core.write.weight" not in ref[4]
    _same_grads(got[4], ref[4])


def test_wgrad_batch_off_without_grad_and_on_flat_path_032_r19(monkeypatch):
    net = _net("dreamer")
    x, first, s0 = _inputs(net)
    made = []
    real = wgrad.WgradBatch.__init__

    def spy(self, groups, *rest):
        made.append(len(groups))
        real(self, groups, *rest)

    monkeypatch.setattr(wgrad.WgradBatch, "__init__", spy)
    with torch.no_grad():
        a = net.core.seq_bank_eager(x, s0, first, True, True)
        b = net.core.seq_bank_eager(x, s0, first, True, False)
    assert made == [] and torch.equal(a[0], b[0])
    monkeypatch.setenv(wgrad.WGRAD_BATCH, "on")
    with torch.enable_grad():
        net.core.seq_bank(x, s0, first, detach=False)
    assert made == [2]
    f = _seq_flat(net.core, x, s0.g, s0.h, s0.n, first, True)
    assert made == [2, 2]
    torch.testing.assert_close(f[0], b[0], rtol=0, atol=0)


@pytest.mark.parametrize("dense", [True, False])
@pytest.mark.parametrize("form", ["plain", "dreamer"])
def test_wgrad_batch_bf16_shared_casts_error_not_worse_032_r19_032_r8(form, dense):
    net = _net(form, seed=6)
    x, first, s0 = _inputs(net, b=2, t=16, seed=8)
    f32 = _run(net, x, first, s0, dense, False)[4]
    out = {}
    for shared in (False, True):
        for batch in (False, True):
            r = _run(net, x, first, s0, dense, batch, amp=True, shared=shared)
            out[shared, batch] = r
            assert all(type(p) is torch.nn.Parameter and p.dtype == torch.float32 for p in net.core.parameters())
    for shared in (False, True):
        ref, got = out[shared, False], out[shared, True]
        torch.testing.assert_close(got[0], ref[0], rtol=0, atol=0)
        assert got[4].keys() == ref[4].keys() == f32.keys()
        e_ref, e_got = bf16_grad_error(f32, ref[4]), bf16_grad_error(f32, got[4])
        for k in ("median", "total"):
            assert e_got[k] <= 1.5 * e_ref[k] + 1e-3, (shared, k, e_got, e_ref)


def test_wgrad_batch_frozen_core_and_guards_032_r19():
    net = _net("dreamer")
    x, first, s0 = _inputs(net)
    net.core.requires_grad_(False)
    xi = x.clone().requires_grad_()
    a = net.core.seq_bank_eager(xi, s0, first, True, True)
    a[0].pow(2).sum().backward()
    ga = xi.grad.clone()
    xi.grad = None
    b = net.core.seq_bank_eager(xi, s0, first, True, False)
    b[0].pow(2).sum().backward()
    assert torch.equal(a[0], b[0]) and all(p.grad is None for p in net.core.parameters())
    torch.testing.assert_close(ga, xi.grad, **TOL)
    net.core.requires_grad_(True)
    with pytest.raises(ValueError, match="twice"):
        wgrad.WgradBatch([([net.core.inp], [2]), ([net.core.inp], [2])])
    wb = wgrad.WgradBatch([([net.core.inp], [2, 2])])
    lin = wb.step(0)
    lin(net.core.inp, torch.randn(2, net.core.inp.in_features))
    with pytest.raises(RuntimeError, match="twice"):
        lin(net.core.inp, torch.randn(2, net.core.inp.in_features))
    wb.step(1)(net.core.inp, torch.randn(2, net.core.inp.in_features))


def _cpu_compiler() -> bool:
    return sys.platform != "win32" and any(shutil.which(c) for c in ("g++", "c++", "clang++"))


@pytest.mark.skipif(not _cpu_compiler(), reason="CPU inductor needs a C++ compiler (Linux CPU hosts)")
@pytest.mark.parametrize("form", ["plain", "dreamer"])
def test_wgrad_batch_compiled_flat_core_equals_eager_reference_032_r19(form):
    torch._dynamo.reset()
    net = _net(form, seed=9)
    x, first, s0 = _inputs(net, b=2, t=16, seed=10)
    ref = _run(net, x, first, s0, True, False)
    codes = []

    def keep(gm, inputs):
        codes.append(gm.code)
        return gm.forward

    for batch in (False, True):
        torch._dynamo.reset()
        codes.clear()
        torch.compile(_seq_flat, backend=keep, fullgraph=True)(net.core, x, s0.g, s0.h, s0.n, first, batch)
        assert len(codes) == 1
        n = len(net.core.step_linears()) + len(net.core.write_linears())
        assert codes[0].count("higher_order.autograd_function_apply") == (n * (1 + x.shape[1]) if batch else 0)
    torch._dynamo.reset()
    fn = torch.compile(_seq_flat, dynamic=False, fullgraph=True)
    net.zero_grad(set_to_none=True)
    xi = x.clone().requires_grad_()
    f = fn(net.core, xi, s0.g, s0.h, s0.n, first, True)
    outs, us = f[0], f[1]
    s = State(*f[2:7])
    bank = Bank(State(*f[7:12]), *f[12:16])
    _loss(outs, us, s, bank).backward()
    grads = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}
    torch._dynamo.reset()
    torch.testing.assert_close(outs.detach(), ref[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(xi.grad, ref[3], rtol=1e-4, atol=1e-5)
    _same_grads(grads, ref[4], rtol=1e-4)


@pytest.mark.gpu
def test_wgrad_batch_compiled_core_shared_casts_bf16_close_gpu_032_r19():
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    import importlib.util

    if importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    net = _net("dreamer", seed=13).cuda()
    x, first, s0 = _inputs(net, b=2, t=16, seed=14)
    x, first = x.cuda(), first.cuda()
    g, h, n = s0.g.cuda(), s0.h.cuda(), s0.n.cuda()
    f32 = None
    out = {}
    for batch in (None, False, True):
        torch._dynamo.reset()
        net.zero_grad(set_to_none=True)
        amp = batch is not None
        fn = torch.compile(_seq_flat, dynamic=False, fullgraph=True) if amp else _seq_flat
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp), bf16_linears(net.core) if amp else contextlib.nullcontext():
            f = fn(net.core, x, g, h, n, first, bool(batch))
            loss = f[0].float().pow(2).sum() + f[1].float().sum() + f[3].float().sum() + f[13].float().sum()
        loss.backward()
        grads = {k: p.grad.float().clone() for k, p in net.named_parameters() if p.grad is not None}
        if amp:
            out[batch] = (f[0].detach().float(), grads)
        else:
            f32 = grads
    torch._dynamo.reset()
    torch.testing.assert_close(out[True][0], out[False][0], rtol=2e-2, atol=2e-2)
    e_ref, e_got = bf16_grad_error(f32, out[False][1]), bf16_grad_error(f32, out[True][1])
    for k in ("median", "total"):
        assert e_got[k] <= 1.5 * e_ref[k] + 1e-3, (k, e_got, e_ref)


@pytest.mark.gpu
def test_wgrad_batch_cuda_graph_capture_and_bf16_close_gpu_032_r19():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    net = _net("dreamer", seed=11).cuda()
    x, first, s0 = _inputs(net, b=2, t=16, seed=12)
    x, first = x.cuda(), first.cuda()
    s0 = State(*(t.detach().cuda() for t in (s0.g, s0.h, s0.k, s0.v, s0.n)))

    def once(batch, amp):
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = net.core.seq_bank_eager(x, s0, first, True, batch)
            loss = _loss(*out)
        loss.backward()
        return {k: p.grad.float().clone() for k, p in net.named_parameters() if p.grad is not None}

    f32 = once(False, False)
    ref, got = once(False, True), once(True, True)
    e_ref, e_got = bf16_grad_error(f32, ref), bf16_grad_error(f32, got)
    for k in ("median", "total"):
        assert e_got[k] <= 1.5 * e_ref[k] + 1e-3, (k, e_got, e_ref)
    cap = _net("dreamer", seed=11).cuda()
    cap.load_state_dict(net.state_dict())
    for p in cap.parameters():
        p.grad = torch.zeros_like(p)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = _loss(*cap.core.seq_bank_eager(x, s0, first, True, True))
            loss.backward()
    torch.cuda.current_stream().wait_stream(side)
    del loss
    for p in cap.parameters():
        p.grad.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = _loss(*cap.core.seq_bank_eager(x, s0, first, True, True))
        loss.backward()
    for p in cap.parameters():
        p.grad.zero_()
    graph.replay()
    torch.cuda.synchronize()
    replay = {k: p.grad.float().clone() for k, p in cap.named_parameters() if k in got}
    for k, v in got.items():
        torch.testing.assert_close(replay[k], v, rtol=1e-2, atol=1e-2 * float(v.abs().max().clamp_min(1e-3)), msg=lambda m, k=k: f"{k}: {m}")
