import contextlib
import importlib.util
import math

import pytest
import torch

import model_kit as kit
from uranium import device as dv
from uranium import kernels
from uranium.kernels import ATTN_TC, ENTITY_ATTN, KernelError
from uranium.kernels import attention as at

SCALE = 1 / math.sqrt(at.HEAD_DIM)


@pytest.fixture
def tc_flag():
    before = at.tc_on()
    yield
    at.set_tc(before)


def test_attn_tc_switch_default_off_and_listed_060_r1_032_r19(monkeypatch, tc_flag):
    monkeypatch.delenv(ATTN_TC, raising=False)
    assert kernels.attn_tc_requested() is False and ATTN_TC in dv.IMPL_SWITCHES
    monkeypatch.setenv(ATTN_TC, "on")
    assert kernels.attn_tc_requested() is True
    monkeypatch.setenv(ATTN_TC, "yes")
    with pytest.raises(ValueError):
        kernels.attn_tc_requested()


def test_attn_tc_start_check_rules_060_r1(monkeypatch, capsys, tc_flag):
    monkeypatch.setenv(ATTN_TC, "on")
    monkeypatch.setattr(at, "tc_supported", lambda device: True)
    monkeypatch.setattr(kernels, "_LOADED", {"attn_bias_tc": object()})
    assert kernels.check_tc("fused", "cuda", True) == "on" and at.tc_on()
    assert kernels.check_tc("fused", "cuda", False) == "on" and at.tc_on()
    assert kernels.check_tc("torch", "cuda", False) == "off" and at.tc_on()
    assert kernels.check_tc("torch", "cuda", True) == "off" and not at.tc_on()
    assert kernels.check_tc("fused", "cuda", False) == "off" and not at.tc_on()
    monkeypatch.setenv(ATTN_TC, "off")
    assert kernels.check_tc("fused", "cuda", True) == "off" and not at.tc_on()
    monkeypatch.setenv(ATTN_TC, "on")
    monkeypatch.setattr(kernels, "_LOADED", {"attn_bias_tc": None})
    at.set_tc(True)
    with pytest.raises(KernelError, match="attn_bias_tc"):
        kernels.check_tc("fused", "cuda", True)
    monkeypatch.setattr(at, "tc_supported", lambda device: False)
    assert kernels.check_tc("fused", "cuda", True) == "off" and not at.tc_on()
    assert "sm80" in capsys.readouterr().err


def test_attn_tc_meta_records_used_implementation_060_r1(monkeypatch, tc_flag):
    net = kit.tiny_net(seed=0, entity={"d_model": 64, "heads": 2})
    monkeypatch.setenv(ATTN_TC, "on")
    monkeypatch.setenv(ENTITY_ATTN, "fused")
    m = kernels.meta(net, torch.device("cpu"), train=True)
    assert f"{ATTN_TC}=off" in m and f"{kernels.REQUESTED}{ATTN_TC}=on" in m and not at.tc_on()
    monkeypatch.setattr(kernels, "on_gpu", lambda dev: True)
    monkeypatch.setattr(at, "tc_supported", lambda device: True)
    monkeypatch.setattr(kernels, "_LOADED", {"attn_bias": object(), "attn_bias_tc": object()})
    m = kernels.meta(net, torch.device("cuda"), train=True)
    assert f"{ATTN_TC}=on" in m and not any(s.startswith(kernels.REQUESTED) for s in m) and at.tc_on()
    m = kernels.meta(net, torch.device("cuda"))
    assert f"{ATTN_TC}=on" in m and at.tc_on()
    at.set_tc(False)
    m = kernels.meta(net, torch.device("cuda"))
    assert f"{ATTN_TC}=off" in m and f"{kernels.REQUESTED}{ATTN_TC}=on" in m and not at.tc_on()


def test_attn_tc_routes_only_bf16_when_on_032_r19(monkeypatch, tc_flag):
    calls = []

    def stub(name):
        def op(q, k, v, bucket, table, key_ok, scale):
            calls.append((name, q.dtype, table.dtype, scale))
            return q, q
        return op

    monkeypatch.setattr(at, "attn_bias_fwd", stub("fp32"))
    monkeypatch.setattr(at, "attn_bias_tc_fwd", stub("tc"))
    x16, x32 = torch.zeros(1, 2, 3, at.HEAD_DIM, dtype=torch.bfloat16), torch.zeros(1, 2, 3, at.HEAD_DIM)
    b8, table, ok = torch.zeros(1, 3, 3, dtype=torch.uint8), torch.zeros(4, 2), torch.ones(1, 3, dtype=torch.bool)
    at.set_tc(False)
    at.fused(x16, x16, x16, b8, table, ok)
    at.set_tc(True)
    at.fused(x16, x16, x16, b8, table, ok)
    at.fused(x32, x32, x32, b8, table, ok)
    assert [c[0] for c in calls] == ["fp32", "tc", "fp32"]
    assert all(c[2] == torch.float32 and c[3] == SCALE for c in calls)


def tc_or_skip():
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host")
    if not at.tc_supported("cuda"):
        pytest.skip("bf16 tensor cores need sm80+")
    if not at.available("cuda") or not at.tc_available("cuda"):
        pytest.skip("attn_bias kernels not built on this host")


def inputs(n: int, valid: int, all_masked: bool, rows: int = 32, b: int = 2, h: int = 8, seed: int = 0, scatter: bool = False):
    g = torch.Generator(device="cuda").manual_seed(seed * 1000 + n)
    q, k, v, dout = (torch.randn(b, h, n, at.HEAD_DIM, device="cuda", generator=g).to(torch.bfloat16) for _ in range(4))
    bucket = torch.randint(0, rows, (b, n, n), device="cuda", generator=g, dtype=torch.uint8)
    table = torch.randn(rows, h, device="cuda", generator=g)
    key_ok = torch.zeros(b, n, dtype=torch.bool, device="cuda")
    key_ok[:, :valid] = True
    if scatter:
        key_ok = torch.rand(b, n, device="cuda", generator=g) < 0.6
        key_ok[-1, :min(n, 64)] = False
        key_ok[-1, -1] = True
    if all_masked:
        key_ok[0] = False
    return q, k, v, dout, bucket, table, key_ok


def run(op, q, k, v, dout, bucket, table, key_ok):
    qq, kk, vv, tt = (x.detach().clone().requires_grad_() for x in (q, k, v, table))
    out = op(qq, kk, vv, bucket, tt, key_ok, SCALE)[0]
    out.backward(dout)
    return out.detach(), qq.grad, kk.grad, vv.grad, tt.grad


def truth(q, k, v, dout, bucket, table, key_ok):
    qq, kk, vv, tt = (x.detach().double().requires_grad_() for x in (q, k, v, table))
    out = at.reference(qq, kk, vv, bucket, tt, key_ok, SCALE)
    out.backward(dout.double())
    return out.detach(), qq.grad, kk.grad, vv.grad, tt.grad


def err(a, ref, floor: float = 1e-30):
    return float((a.double() - ref).abs().max() / max(float(ref.abs().max()), floor))


CASES = [(64, 64, False, 32, False), (100, 77, False, 32, False), (130, 90, True, 32, False), (256, 200, False, 32, False), (192, 150, False, 64, False), (17, 9, False, 32, False),
         (5, 3, False, 32, False), (1, 1, False, 32, False), (130, 0, False, 32, True), (200, 0, True, 64, True)]
NAMES = ("out", "dq", "dk", "dv", "dtable")


@pytest.mark.gpu
@pytest.mark.parametrize("n,valid,all_masked,rows,scatter", CASES)
def test_attn_tc_matches_fp32_kernel_and_truth_060_r1_032_r19(n, valid, all_masked, rows, scatter):
    tc_or_skip()
    x = inputs(n, valid, all_masked, rows, scatter=scatter)
    fp = run(at.attn_bias_fwd, *x)
    tc = run(at.attn_bias_tc_fwd, *x)
    exact = truth(*x)
    floor = 1e-2 * max(float(t.abs().max()) for t in exact[1:4])
    for name, a, b, t in zip(NAMES, tc, fp, exact):
        assert torch.isfinite(a).all(), name
        e_tc, e_fp = err(a, t, floor), err(b, t, floor)
        assert e_tc <= 1.5 * e_fp + 2e-4, (name, e_tc, e_fp)
        scale = max(float(b.float().abs().max()), floor)
        if name == "dtable":
            torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-3 * scale, msg=name)
        else:
            torch.testing.assert_close(a.float(), b.float(), rtol=2 ** -6, atol=4e-3 * scale, msg=name)


@pytest.mark.gpu
@pytest.mark.parametrize("n", [64, 130])
def test_attn_tc_stats_match_fp32_kernel_060_r1(n):
    tc_or_skip()
    q, k, v, _, bucket, table, key_ok = inputs(n, n - 7, False)
    with torch.no_grad():
        _, s_fp = at.attn_bias_fwd(q, k, v, bucket, table, key_ok, SCALE)
        _, s_tc = at.attn_bias_tc_fwd(q, k, v, bucket, table, key_ok, SCALE)
    torch.testing.assert_close(s_tc, s_fp, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_attn_tc_deterministic_060_r1_032_r19():
    tc_or_skip()
    x = inputs(256, 230, False, seed=3)
    a, b = run(at.attn_bias_tc_fwd, *x), run(at.attn_bias_tc_fwd, *x)
    for name, u, w in zip(NAMES, a, b):
        assert torch.equal(u, w), name


@pytest.mark.gpu
def test_attn_tc_compile_and_cuda_graph_same_as_eager_032_r19(tc_flag):
    tc_or_skip()
    if importlib.util.find_spec("triton") is None:
        pytest.skip("Triton")
    q, k, v, dout, bucket, table, key_ok = inputs(128, 100, False, seed=5)
    at.set_tc(True)

    def step(fn):
        qq, kk, vv, tt = (x.detach().clone().requires_grad_() for x in (q, k, v, table))
        out = fn(qq, kk, vv, bucket, tt, key_ok)
        out.backward(dout)
        return out.detach(), qq.grad, kk.grad, vv.grad, tt.grad

    want = step(at.fused)
    torch._dynamo.reset()
    try:
        explain = torch._dynamo.explain(at.fused)(q, k, v, bucket, table, key_ok)
        got = step(torch.compile(at.fused, fullgraph=True))
    finally:
        torch._dynamo.reset()
    assert explain.graph_break_count == 0
    assert torch.equal(got[0], want[0])
    for name, a, b in zip(NAMES[1:], got[1:], want[1:]):
        torch.testing.assert_close(a.float(), b.float(), rtol=2 ** -6, atol=1e-3 * float(b.float().abs().max()), msg=name)
    qq, kk, vv, tt = (x.detach().clone().requires_grad_() for x in (q, k, v, table))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            for t in (qq, kk, vv, tt):
                t.grad = None
            at.fused(qq, kk, vv, bucket, tt, key_ok).backward(dout)
    torch.cuda.current_stream().wait_stream(s)
    for t in (qq, kk, vv, tt):
        t.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = at.fused(qq, kk, vv, bucket, tt, key_ok)
        out.backward(dout)
    graph.replay()
    torch.cuda.synchronize()
    for name, a, b in zip(NAMES, (out, qq.grad, kk.grad, vv.grad, tt.grad), want):
        assert torch.equal(a.detach(), b), name


GPU_NET = {"entity": {"d_model": 64, "heads": 2, "dropout": 0.0}}


@pytest.mark.gpu
@pytest.mark.parametrize("compile_encoder", ["off", "on"])
def test_attn_tc_in_encoder_with_and_without_compile_032_r19_032_r8(monkeypatch, tc_flag, compile_encoder):
    tc_or_skip()
    if importlib.util.find_spec("triton") is None:
        pytest.skip("Triton")
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    monkeypatch.setenv(dv.TRAIN_PAD_ENTITIES, "64")
    monkeypatch.setenv(dv.TRAIN_COMPILE_ENCODER, compile_encoder)
    monkeypatch.setenv(ENTITY_ATTN, "fused")
    monkeypatch.setattr(dv, "_train_fns", {})
    torch._dynamo.reset()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    net = kit.tiny_net(seed=11, **GPU_NET).cuda().train()
    o = kit.obs(net.cfg, 8, 64, seed=12).to("cuda")

    def go(tc):
        at.set_tc(tc)
        net.zero_grad(set_to_none=True)
        with dv.train_scope(), dv.encoder_compile_scope(), torch.autocast("cuda", dtype=torch.bfloat16):
            e = net.encoder(o)
            loss = e.x.float().pow(2).sum() + e.e.float().sin().sum() + e.c.float().sum()
        loss.backward()
        return e, {k: p.grad.float().clone() for k, p in net.encoder.named_parameters() if p.grad is not None}

    try:
        ref, g_ref = go(False)
        got, g_got = go(True)
        again, g_again = go(True)
    finally:
        torch._dynamo.reset()
    if compile_encoder == "on":
        assert [k for k in dv._train_fns if k[0] == dv.ENCODER_PART]
    for a, b in ((got.x, ref.x), (got.e, ref.e), (got.c, ref.c)):
        a, b = a.float(), b.float()
        assert float((a - b).norm() / b.norm().clamp_min(1e-12)) <= 1e-2
        torch.testing.assert_close(a, b, rtol=5e-2, atol=5e-2)
    scale = max(float(v.norm()) for v in g_ref.values())
    for k, v in g_ref.items():
        e = float((g_got[k] - v).norm()) / max(float(v.norm()), 1e-2 * scale)
        assert e <= 5e-2, (k, e)
    assert any(not torch.equal(g_got[k], g_ref[k]) for k in g_ref)
    assert torch.equal(got.e, again.e)
    embeds = {f"{m}.weight" for m, x in net.encoder.named_modules() if isinstance(x, torch.nn.Embedding)} if compile_encoder == "on" else set()
    for k in g_got:
        if k in embeds:
            assert float((g_got[k] - g_again[k]).norm()) <= 1e-3 * max(float(g_got[k].norm()), 1e-2 * scale), k
        else:
            assert torch.equal(g_got[k], g_again[k]), k
