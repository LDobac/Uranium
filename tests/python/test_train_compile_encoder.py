import contextlib
import importlib.util
import shutil
import sys
import sysconfig
from pathlib import Path

import pytest
import torch

import model_kit as kit
from test_train_stage1 import data, make  # noqa: F401
from uranium import device as dv
from uranium.model import encoder as enc_mod


def _cpu_compiler() -> bool:
    headers = Path(sysconfig.get_paths()["include"], "Python.h").is_file()
    return sys.platform != "win32" and headers and any(shutil.which(c) for c in ("g++", "c++", "clang++"))


def _setup(seed=0, b=6, n=10, **over):
    net = kit.tiny_net(seed=seed, **over).eval()
    o = kit.obs(net.cfg, b, n, seed=seed + 1)
    return net, o


def _loss(out) -> torch.Tensor:
    x, e, s8, skips, c, s_raw = out
    return x.float().pow(2).sum() + e.float().sin().sum() + s8.float().mean() + sum(s.float().abs().mean() for s in skips) + c.float().sum()


def _grads(net, fn, o):
    net.zero_grad(set_to_none=True)
    out = fn(net.encoder, o, None)
    _loss(out).backward()
    return out, {k: p.grad.clone() for k, p in net.encoder.named_parameters() if p.grad is not None}


def _fields(e) -> tuple:
    return e.x, e.e, e.s8, e.skips, e.c, e.s_raw


def test_compile_encoder_switch_default_off_and_parts_032_r19(monkeypatch):
    monkeypatch.delenv(dv.TRAIN_COMPILE_ENCODER, raising=False)
    monkeypatch.delenv(dv.TRAIN_COMPILE_PARTS, raising=False)
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    monkeypatch.setenv(dv.TRAIN_PAD_ENTITIES, "64")
    assert dv.train_compile_encoder() is False and dv.ENCODER_PART not in dv.train_parts()
    monkeypatch.setenv(dv.TRAIN_COMPILE_ENCODER, "on")
    assert dv.train_parts() == dv.TRAIN_PARTS + (dv.ENCODER_PART,)
    monkeypatch.setenv(dv.TRAIN_PAD_ENTITIES, "off")
    assert dv.train_parts() == dv.TRAIN_PARTS
    monkeypatch.delenv(dv.TRAIN_PAD_ENTITIES)
    assert dv.train_parts() == dv.TRAIN_PARTS
    monkeypatch.setenv(dv.TRAIN_PAD_ENTITIES, "64")
    monkeypatch.setenv(dv.TRAIN_COMPILE_PARTS, "core")
    assert dv.train_parts() == ("core", dv.ENCODER_PART)
    monkeypatch.setenv(dv.TRAIN_COMPILE, "off")
    assert dv.train_parts() == ()
    monkeypatch.setenv(dv.TRAIN_COMPILE_ENCODER, "yes")
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    with pytest.raises(ValueError):
        dv.train_parts()
    assert dv.TRAIN_COMPILE_ENCODER in dv.IMPL_SWITCHES


def test_compile_encoder_only_in_recompute_scope_with_padding_032_r19(monkeypatch):
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    monkeypatch.setenv(dv.TRAIN_COMPILE_ENCODER, "on")
    monkeypatch.delenv(dv.TRAIN_COMPILE_PARTS, raising=False)
    monkeypatch.setattr(dv, "_train_fns", {})
    monkeypatch.setattr(dv, "compiled", lambda fn, key, dynamic=None: ("compiled", fn, dynamic))
    fn = object()
    monkeypatch.setenv(dv.TRAIN_PAD_ENTITIES, "64")
    with dv.train_scope():
        assert dv.train_compiled(dv.ENCODER_PART, fn) is None
        with dv.encoder_compile_scope():
            assert dv.train_compiled(dv.ENCODER_PART, fn) == ("compiled", fn, False)
            monkeypatch.setenv(dv.TRAIN_PAD_ENTITIES, "off")
            assert dv.train_compiled(dv.ENCODER_PART, fn) is None
            monkeypatch.delenv(dv.TRAIN_PAD_ENTITIES)
            assert dv.train_compiled(dv.ENCODER_PART, fn) is None
    monkeypatch.setenv(dv.TRAIN_PAD_ENTITIES, "64")
    with dv.encoder_compile_scope():
        assert dv.train_compiled(dv.ENCODER_PART, fn) is None
    assert not dv.encoder_compile_ok()


def test_compile_encoder_off_path_same_as_reference_032_r19(monkeypatch):
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    monkeypatch.setenv(dv.TRAIN_COMPILE_ENCODER, "off")
    net, o = _setup()
    enc = net.encoder
    e_in, s8, skips = enc.front(o)
    e = enc.entity(e_in, o)
    c = enc.scalar(o)
    want = (enc.summary(enc.pool(e, o), s8, c, e.dtype), e, s8, skips, c, enc.s_raw(o))
    with dv.train_scope(), dv.encoder_compile_scope():
        got = enc(o)
    assert isinstance(got.skips, list) and len(got.skips) == len(want[3])
    for a, b in zip(_fields(got)[:3] + _fields(got)[4:], want[:3] + want[4:]):
        assert torch.equal(a, b)
    for a, b in zip(got.skips, want[3]):
        assert torch.equal(a, b)


def test_compile_encoder_traces_one_graph_032_r19():
    net, o = _setup(seed=3)
    graphs = []

    def keep(gm, inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    try:
        fn = torch.compile(enc_mod._encode, backend=keep, fullgraph=True, dynamic=False)
        got, g_got = _grads(net, fn, o)
        ref, g_ref = _grads(net, enc_mod._encode, o)
    finally:
        torch._dynamo.reset()
    assert len(graphs) == 1
    for a, b in zip(got[:3] + got[4:], ref[:3] + ref[4:]):
        assert torch.equal(a, b)
    assert g_got.keys() == g_ref.keys() and g_ref
    for k in g_ref:
        assert torch.equal(g_got[k], g_ref[k]), k


@pytest.mark.skipif(not _cpu_compiler(), reason="CPU inductor needs a C++ compiler and Python headers (Linux CPU hosts)")
def test_compile_encoder_inductor_cpu_close_to_eager_032_r19():
    net, o = _setup(seed=5)
    o2 = kit.obs(net.cfg, 6, 14, seed=9)
    torch._dynamo.reset()
    try:
        fn = torch.compile(enc_mod._encode, dynamic=False)
        got, g_got = _grads(net, fn, o)
        got2 = fn(net.encoder, o2, None)
    finally:
        torch._dynamo.reset()
    ref, g_ref = _grads(net, enc_mod._encode, o)
    ref2 = enc_mod._encode(net.encoder, o2, None)
    for a, b in zip(got[:3] + got[4:] + got2[:3], ref[:3] + ref[4:] + ref2[:3]):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    for a, b in zip(got[3], ref[3]):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    assert g_got.keys() == g_ref.keys() and g_ref
    scale = max(float(v.abs().max()) for v in g_ref.values())
    for k, v in g_ref.items():
        torch.testing.assert_close(g_got[k], v, rtol=1e-4, atol=1e-4 * max(float(v.abs().max()), 1e-2 * scale), msg=lambda m, k=k: f"{k}: {m}")


GPU_NET = {"entity": {"d_model": 64, "heads": 2, "dropout": 0.1}}


@pytest.mark.gpu
@pytest.mark.parametrize("amp", [False, True])
def test_compile_encoder_cuda_fused_attention_dropout_recompute_gpu_032_r19_032_r8(monkeypatch, amp):
    from uranium.kernels.attention import available

    if not torch.cuda.is_available() or torch.version.hip or importlib.util.find_spec("triton") is None:
        pytest.skip("CUDA training host with Triton")
    if not available("cuda"):
        pytest.skip("entity attention kernel not built")
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    monkeypatch.setenv(dv.TRAIN_PAD_ENTITIES, "64")
    monkeypatch.setenv("URANIUM_ENTITY_ATTN", "fused")
    monkeypatch.setattr(dv, "_train_fns", {})
    torch._dynamo.reset()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    net, o = _setup(seed=7, b=8, n=64, **GPU_NET)
    net = net.cuda()
    o = o.to("cuda")
    assert net.encoder.entity.kernel_on(o.spatial.device, net.encoder.entity.input.out_features)

    def run(mode, train, rng, bf16=amp):
        monkeypatch.setenv(dv.TRAIN_COMPILE_ENCODER, mode)
        net.train(train)
        net.zero_grad(set_to_none=True)
        torch.cuda.set_rng_state(rng)
        amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
        with dv.train_scope(), dv.encoder_compile_scope(), amp_ctx:
            e = net.encoder(o)
            loss = _loss(_fields(e))
        loss.backward()
        return e, {k: p.grad.float().clone() for k, p in net.encoder.named_parameters() if p.grad is not None}

    rng = torch.cuda.get_rng_state()
    try:
        exact, g_exact = run("off", False, rng, False)
        ref, g_ref = run("off", False, rng)
        assert not dv._train_fns
        got, g_got = run("on", False, rng)
        assert [k for k in dv._train_fns if k[0] == dv.ENCODER_PART]
        a, g_a = run("on", True, rng)
        b, g_b = run("on", True, rng)
    finally:
        net.eval()
        torch._dynamo.reset()

    def rel(x, y, floor=0.0):
        return float((x.float() - y.float()).norm()) / max(float(y.float().norm()), floor, 1e-12)

    assert g_got.keys() == g_ref.keys() == g_exact.keys() and g_ref
    scale = max(float(v.norm()) for v in g_exact.values())
    def flat(g):
        return torch.cat([g[k].flatten() for k in sorted(g)])

    e_all = rel(flat(g_ref), flat(g_exact))
    if amp:
        for x, y, z in zip(_fields(got)[:3], _fields(ref)[:3], _fields(exact)[:3]):
            assert rel(x, z) <= 1.5 * rel(y, z) + 1e-3, (rel(x, z), rel(y, z))
        assert rel(flat(g_got), flat(g_exact)) <= 1.5 * e_all + 1e-3, (rel(flat(g_got), flat(g_exact)), e_all)
        for k, v in g_exact.items():
            e_on, e_off = rel(g_got[k], v, 1e-2 * scale), rel(g_ref[k], v, 1e-2 * scale)
            assert e_on <= 3 * e_off + 2e-2, (k, e_on, e_off)
    else:
        for x, y in zip(_fields(got)[:3], _fields(ref)[:3]):
            assert rel(x, y) <= 1e-5
            torch.testing.assert_close(x.float(), y.float(), rtol=1e-4, atol=1e-4)
        for k, v in g_ref.items():
            assert rel(g_got[k], v, 1e-2 * scale) <= 1e-3, k
    for x, y in zip(_fields(a)[:3], _fields(b)[:3]):
        assert rel(x, y) <= (1e-3 if amp else 1e-6)
    assert not torch.equal(a.e, got.e)
    assert rel(flat(g_a), flat(g_b)) <= (0.5 * e_all if amp else 1e-5)


def test_compile_encoder_scope_only_in_manual_recompute_not_checkpoint_032_r19(data, monkeypatch):  # noqa: F811
    from uranium.model import stage1
    from uranium.model.core import State
    from uranium.model.encoder import Encoder

    seen = []
    orig = Encoder.forward

    def spy(self, obs, *rest):
        seen.append((dv._encoder_scope, torch.is_grad_enabled()))
        return orig(self, obs, *rest)

    monkeypatch.setattr(Encoder, "forward", spy)
    tr = make(data, grad_terms_every=0)
    try:
        win = tr._window()
        tr.model.eval()
        m = tr.model
        drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
        runs = {}
        for name in ("manual", "checkpoint", "plain"):
            seen.clear()
            m.zero_grad(set_to_none=True)
            g, h, n = tr._zero_state()
            st = State(g, h, h.new_empty(0), h.new_empty(0), n)
            if name == "manual":
                _, _, _, back = stage1.window_forward(m, win, st, drop, tr.weights, 8)
                back()
            else:
                loss, _, _ = stage1.window_loss(m, win, st, drop, tr.weights, 8, name == "checkpoint")
                loss.backward()
            runs[name] = list(seen)
    finally:
        tr.close()
    grad_calls = [s for s, g in runs["manual"] if g]
    assert grad_calls and all(s > 0 for s in grad_calls)
    for name in ("checkpoint", "plain"):
        assert runs[name] and all(s == 0 for s, _ in runs[name]), name
    assert dv._encoder_scope == 0
