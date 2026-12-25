import contextlib

import pytest
import torch

import model_kit as kit
from uranium import device as dv
from uranium.model.core import Bank, State, _seq_flat


def test_train_compile_off_by_default_and_parts_checked_032_r19(monkeypatch):
    monkeypatch.delenv(dv.TRAIN_COMPILE, raising=False)
    monkeypatch.delenv(dv.TRAIN_COMPILE_PARTS, raising=False)
    assert dv.train_parts() == ()
    with dv.train_scope():
        assert dv.train_compiled("core", lambda: 0) is None
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    assert dv.train_parts() == dv.TRAIN_PARTS
    for mode in ("reduce-overhead", "max-autotune"):
        monkeypatch.setenv(dv.TRAIN_COMPILE, mode)
        with pytest.raises(ValueError, match="expected one of"):
            dv.train_parts()
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    monkeypatch.setenv(dv.TRAIN_COMPILE_PARTS, "core,head")
    assert dv.train_parts() == ("core", "head")
    monkeypatch.setenv(dv.TRAIN_COMPILE_PARTS, "core,bogus")
    with pytest.raises(ValueError):
        dv.train_parts()
    assert dv.TRAIN_COMPILE in dv.IMPL_SWITCHES and dv.TRAIN_COMPILE_PARTS in dv.IMPL_SWITCHES


def test_cpu_never_takes_compiled_core_path_032_r19(monkeypatch):
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    net = kit.tiny_net(seed=3)
    called = []
    monkeypatch.setattr(dv, "compiled", lambda fn, key: called.append(key) or fn)
    x = torch.randn(2, 9, net.cfg.summary.x)
    with dv.train_scope():
        net.core.seq_bank(x, net.zero_state(2), torch.zeros(2, 9, dtype=torch.bool), detach=False)
    assert called == []


def test_train_compile_only_inside_stage1_train_scope_032_r19(monkeypatch):
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    monkeypatch.delenv(dv.TRAIN_COMPILE_PARTS, raising=False)
    monkeypatch.setattr(dv, "_train_fns", {})
    monkeypatch.setattr(dv, "compiled", lambda fn, key: ("compiled", fn))
    fn = object()
    assert dv.train_compiled("core", fn) is None and not dv.in_train_scope()
    with dv.train_scope():
        with dv.train_scope():
            assert dv.train_compiled("core", fn) == ("compiled", fn)
        assert dv.in_train_scope()
    assert dv.train_compiled("imagine", fn) is None and not dv.in_train_scope()


def _flat_state(f):
    return f[0], f[1], State(*f[2:7]), Bank(State(*f[7:12]), *f[12:16])


def test_flat_dense_core_equals_sparse_seq_bank_with_grads_032_r19():
    net = kit.tiny_net(seed=4)
    core = net.core
    b, t = 3, 20
    torch.manual_seed(5)
    x = torch.randn(b, t, net.cfg.summary.x)
    first = torch.zeros(b, t, dtype=torch.bool)
    first[1, 6] = True
    s0 = net.zero_state(b)
    s0 = State(torch.randn_like(s0.g), torch.randn_like(s0.h), s0.k, s0.v, torch.tensor([3, 0, 13]))
    res = []
    for flat in (False, True):
        net.zero_grad(set_to_none=True)
        xi = x.clone().requires_grad_()
        if flat:
            outs, us, s, bank = _flat_state(_seq_flat(core, xi, s0.g, s0.h, s0.n, first))
        else:
            outs, us, s, bank = core.seq_bank_eager(xi, s0, first, False)
        loss = outs.pow(2).sum() + us.sum() + s.h.sum() + s.k.pow(2).sum() + bank.k.float().sum() + bank.h.pow(2).sum()
        loss.backward()
        grads = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}
        res.append((outs.detach(), s, bank, xi.grad.clone(), grads))
    a, c = res
    torch.testing.assert_close(c[0], a[0], rtol=1e-5, atol=1e-6)
    for name in ("g", "h", "k", "v", "n"):
        torch.testing.assert_close(getattr(c[1], name).detach(), getattr(a[1], name).detach(), rtol=1e-5, atol=1e-6)
    for name in ("h", "k", "v", "ok"):
        torch.testing.assert_close(getattr(c[2], name).detach(), getattr(a[2], name).detach(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(c[3], a[3], rtol=1e-4, atol=1e-6)
    assert c[4].keys() == a[4].keys()
    for k, v in a[4].items():
        torch.testing.assert_close(c[4][k], v, rtol=1e-4, atol=1e-4 * float(v.abs().max().clamp_min(1e-3)))


def test_shared_bf16_casts_equal_autocast_casts_032_r19_r8():
    from uranium.model.stage1 import bf16_linears

    net = kit.tiny_net(seed=6)
    core = net.core
    b, t = 2, 12
    torch.manual_seed(8)
    x = torch.randn(b, t, net.cfg.summary.x)
    first = torch.zeros(b, t, dtype=torch.bool)
    s0 = net.zero_state(b)
    res = []
    for shared in (False, True):
        net.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with bf16_linears(core) if shared else contextlib.nullcontext():
                outs, us, s, bank = core.seq_bank_eager(x, s0, first, True)
                loss = outs.float().pow(2).mean() + bank.k.float().pow(2).mean()
        loss.backward()
        res.append((outs.detach(), {k: p.grad.clone() for k, p in core.named_parameters() if p.grad is not None}))
    assert all(type(p) is torch.nn.Parameter and p.dtype == torch.float32 for p in core.parameters())
    torch.testing.assert_close(res[1][0], res[0][0], rtol=0, atol=0)
    assert res[1][1].keys() == res[0][1].keys()
    for k, v in res[0][1].items():
        torch.testing.assert_close(res[1][1][k], v, rtol=1e-6, atol=1e-7)


def _wm_run(net, model, d, dev, mode, parts, amp, monkeypatch, attn="torch"):
    from uranium.kernels import ENTITY_ATTN
    from uranium.model.stage1 import bf16_linears
    from uranium.model.world import wm_loss

    lanes, steps = d["lanes"], d["steps"]
    monkeypatch.setenv(dv.TRAIN_COMPILE, mode)
    monkeypatch.setenv(dv.TRAIN_COMPILE_PARTS, parts)
    monkeypatch.setenv(ENTITY_ATTN, attn)
    net.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    obs, sub = d["obs"].to(dev), d["obs"].index(d["seg_rows"]).to(dev)
    tgt, acts, labels = _cuda(d["tgt"]), _cuda(d["acts"]), _cuda(d["labels"])
    drop = (torch.rand(lanes, steps, generator=torch.Generator().manual_seed(3)) < 0.5).to(dev)
    shared = bf16_linears(net.core, model.heads_k) if amp and mode != "off" else contextlib.nullcontext()
    with dv.train_scope(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp), shared:
        enc = net.encode(sub)
        gr, _, _, bank = net.core.seq_bank(enc.x.view(lanes, steps, -1), net.zero_state(lanes, dev), tgt.first[:, :steps], detach=False)
        x_target = model.ema_targets(obs, lanes)
        b = torch.zeros(lanes, steps, model.cfg.sample, device=dev)
        out = wm_loss(model, net, gr, enc, labels, bank, x_target, b, tgt, acts, d["unknown"].to(dev), drop=drop)
        loss = out["wm"] + 0.5 * out["recon"]
    loss.backward()
    grads = {k: p.grad.clone() for k, p in [*net.named_parameters(), *model.named_parameters()] if p.grad is not None}
    return loss.detach().float(), gr.detach().float(), grads


@pytest.mark.gpu
@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("parts", ["core", "imagine", "head", "core,imagine,head"])
def test_compiled_parts_match_eager_window_loss_032_r19_ac8(monkeypatch, parts, amp):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    import importlib.util

    if importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    from test_model_world import segment, setup

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    net, model = setup(7)
    lanes, steps = 2, 16
    first = torch.zeros(lanes, steps + 32, dtype=torch.bool)
    first[1, 5] = True
    d = segment(net, model, lanes=lanes, steps=steps, n=5, seed=7, first=first)
    net, model = net.cuda(), model.cuda()
    dev = torch.device("cuda")
    ref = _wm_run(net, model, d, dev, "off", parts, amp, monkeypatch)
    got = _wm_run(net, model, d, dev, "default", parts, amp, monkeypatch)
    assert got[2].keys() == ref[2].keys()
    if not amp:
        torch.testing.assert_close(got[0], ref[0], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(got[1], ref[1], rtol=1e-4, atol=1e-5)
        for k, v in ref[2].items():
            assert float((got[2][k] - v).abs().max() / v.abs().max().clamp_min(1e-6)) < 1e-3, k
        return
    assert float((got[0] - ref[0]).abs() / ref[0].abs()) <= 1e-3
    top = max(float(v.norm()) for v in ref[2].values())
    rel = [float((got[2][k] - v).norm() / max(float(v.norm()), 1e-3 * top)) for k, v in ref[2].items()]
    assert sorted(rel)[len(rel) // 2] <= 0.03


@pytest.mark.gpu
@pytest.mark.parametrize("amp", [False, True])
def test_fused_entity_attention_matches_torch_in_window_loss_060_r1_032_r19(monkeypatch, amp):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from test_model_world import NET_SMALL, SELF_BINS, WM_SMALL, segment
    from uranium.kernels import entity_attn_unsupported
    from uranium.kernels.attention import HEAD_DIM, available
    from uranium.model.bins import priv_bins
    from uranium.model.world import WMConfig, WorldModel

    if not available("cuda"):
        pytest.skip("attn_bias kernel not built on this host")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    net = kit.tiny_net(7, **NET_SMALL, entity={"d_model": HEAD_DIM * 2, "heads": 2})
    torch.manual_seed(107)
    model = WorldModel(net.cfg, net.table, SELF_BINS, priv_bins([3] * 268), WMConfig(**WM_SMALL)).make_ema(net.encoder)
    assert entity_attn_unsupported(net) is None
    lanes, steps = 2, 16
    first = torch.zeros(lanes, steps + 32, dtype=torch.bool)
    first[1, 5] = True
    d = segment(net, model, lanes=lanes, steps=steps, n=5, seed=7, first=first)
    net, model = net.cuda(), model.cuda()
    dev = torch.device("cuda")
    ref = _wm_run(net, model, d, dev, "off", "core", amp, monkeypatch, "torch")
    got = _wm_run(net, model, d, dev, "off", "core", amp, monkeypatch, "fused")
    assert got[2].keys() == ref[2].keys()
    if not amp:
        torch.testing.assert_close(got[0], ref[0], rtol=1e-4, atol=1e-5)
        for k, v in ref[2].items():
            assert float((got[2][k] - v).abs().max() / v.abs().max().clamp_min(1e-6)) < 1e-3, k
        return
    assert float((got[0] - ref[0]).abs() / ref[0].abs()) <= 1e-3
    f32 = _wm_run(net, model, d, dev, "off", "core", False, monkeypatch, "torch")
    assert f32[2].keys() == ref[2].keys()
    torch_err, fused_err = bf16_grad_error(f32[2], ref[2]), bf16_grad_error(f32[2], got[2])
    for k, ratio in (("median", BF16_FUSED_RATIO_MEDIAN), ("total", BF16_FUSED_RATIO)):
        assert fused_err[k] <= ratio * torch_err[k], (k, fused_err, torch_err)


BF16_FUSED_RATIO = 1.5
BF16_FUSED_RATIO_MEDIAN = 2.0


def bf16_grad_error(f32: dict, bf16: dict) -> dict:
    top = max(float(v.norm()) for v in f32.values())
    rel = sorted(float((bf16[k] - v).norm() / max(float(v.norm()), 1e-3 * top)) for k, v in f32.items())
    diff = sum(float((bf16[k] - v).norm()) ** 2 for k, v in f32.items()) ** 0.5
    return {"median": rel[len(rel) // 2], "total": diff / sum(float(v.norm()) ** 2 for v in f32.values()) ** 0.5}


def _cuda(v):
    if isinstance(v, torch.Tensor):
        return v.cuda()
    return type(v)(*(_cuda(getattr(v, f)) for f in v.__dataclass_fields__))


@pytest.mark.gpu
@pytest.mark.cpp
def test_feed_host_slices_equal_device_buffer_041_r16(monkeypatch, tmp_path_factory):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from test_shard_feed import _write_game
    from test_train_stage1 import BELIEF, SOURCES, TINY
    from uranium import train
    from uranium.model.core import State
    from uranium.model.stage1 import window_loss
    from uranium.model.world import WMConfig
    from uranium.shard import loader as ld

    d = tmp_path_factory.mktemp("host") / "data"
    for g in range(1, 5):
        _write_game(d, g, crowd=True)
    res = []
    for mode in ("off", "on"):
        monkeypatch.setenv(train.FEED_HOST, mode)
        cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=3, seed=5, game_workers=2, label_threads=2)
        tr = train.Trainer(cfg, ld.catalog([d]), "cuda", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                           feed_opt={"sources": SOURCES}, provisional=True)
        try:
            assert tr.host == (mode == "on")
            outs = []
            for _ in range(2):
                win = tr._window()
                obs = [win.obs_of(a, a + 16) for a in (0, 16, 32)]
                outs.append([{k: getattr(o, k).cpu() for k in o.__dataclass_fields__} for o in obs])
                bc = [win.bc_labels_of(a, a + 16) for a in (0, 16)]
                outs.append([{k: getattr(o, k).cpu() for k in o.__dataclass_fields__} for o in bc])
                m = tr.model
                m.eval()
                drop = torch.zeros(2, 32, dtype=torch.bool, device="cuda")
                g, h, n = tr._zero_state()
                loss, _, _ = window_loss(m, win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop, tr.weights, 16, True)
                outs.append(float(loss.detach()))
                torch.cuda.synchronize()
                tr.release_hosted()
            assert tr.buf is None if mode == "on" else tr.buf is not None
            res.append(outs)
        finally:
            tr.close()
    for a, b in zip(*res):
        if isinstance(a, float):
            assert a == b
            continue
        for x, y in zip(a, b):
            for k in x:
                assert torch.equal(x[k], y[k]), k


@pytest.mark.gpu
def test_shared_casts_condition_and_applied_meta_on_cuda_032_r19_060_r1(monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    import importlib.util

    from uranium import kernels
    from uranium.model.stage1 import shared_casts_on

    g = torch.zeros(1, device="cuda")
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    monkeypatch.delenv(dv.TRAIN_COMPILE_PARTS, raising=False)
    monkeypatch.setenv(dv.FEED_HOST, "on")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert shared_casts_on(g) and not shared_casts_on(g.cpu())
    with torch.autocast("cuda", dtype=torch.float16):
        assert not shared_casts_on(g)
    assert not shared_casts_on(g)
    monkeypatch.setenv(dv.TRAIN_COMPILE, "off")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert not shared_casts_on(g)
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    monkeypatch.setenv(kernels.ENTITY_ATTN, "torch")
    net = kit.tiny_net(seed=3).cuda()
    on = importlib.util.find_spec("triton") is not None
    got = kernels.meta(net, torch.device("cuda"), train=True)
    if on:
        assert got == [f"{kernels.ENTITY_ATTN}=torch", f"{dv.TRAIN_COMPILE}=default", f"{dv.FEED_HOST}=on",
                       f"{dv.TRAIN_COMPILE_PARTS}={','.join(dv.TRAIN_PARTS)}"]
    agent = kernels.meta(net, torch.device("cuda"))
    assert f"{dv.TRAIN_COMPILE}=off" in agent and f"{kernels.REQUESTED}{dv.TRAIN_COMPILE}=default" in agent
    assert f"{dv.FEED_HOST}=off" in agent and not any(s.startswith(dv.TRAIN_COMPILE_PARTS) for s in agent)


@pytest.mark.gpu
@pytest.mark.cpp
def test_feed_host_and_compile_resume_on_cuda_041_r40_032_r19(monkeypatch, tmp_path_factory):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    import importlib.util

    if importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    from test_shard_feed import _write_game
    from test_train_stage1 import BELIEF, SOURCES, TINY
    from uranium import train
    from uranium.model import stage1
    from uranium.model.world import WMConfig
    from uranium.shard import loader as ld

    d = tmp_path_factory.mktemp("resume") / "data"
    for g in range(1, 9):
        _write_game(d, g, crowd=True)
    monkeypatch.setenv(train.FEED_HOST, "on")
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    monkeypatch.delenv(dv.TRAIN_COMPILE_PARTS, raising=False)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    seen = []
    body = stage1._segment_body

    def spy(model, *a):
        seen.append((dv.in_train_scope(), model.net.core.inp.weight.dtype))
        return body(model, *a)

    monkeypatch.setattr(stage1, "_segment_body", spy)

    def make():
        cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=3, seed=5, game_workers=2, label_threads=2)
        return train.Trainer(cfg, ld.catalog([d]), "cuda", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                             feed_opt={"sources": SOURCES}, provisional=True)

    def run(tr, n):
        while tr.step < n:
            assert tr.train()
        return list(tr.counters["loss"])

    tr = make()
    try:
        assert tr.host and f"{dv.TRAIN_COMPILE}=default" in tr.kernels
        want = run(tr, 4)
    finally:
        tr.close()
    assert seen and all(s == (True, torch.bfloat16) for s in seen)
    a = make()
    try:
        run(a, 2)
        ck = tmp_path_factory.mktemp("ck")
        a.save(ck)
    finally:
        a.close()
    b = make()
    try:
        b.load(ck)
        assert b.step == 2
        got = run(b, 4)
    finally:
        b.close()
    assert got == want and len(got) == 4


class _FakeKernel:
    def __init__(self, src, metadata_group, hash):
        self.src, self.hash = src, hash
        self.asm = {k.rsplit(".", 1)[1]: p for k, p in metadata_group.items() if not k.endswith(".json")}
        self.metadata_group = metadata_group


def test_triton_kernels_keep_only_the_binary_060_r3(monkeypatch):
    files = {f"k.{e}": f"p/{e}" for e in ("json", "source", "ttir", "ttgir", "llir", "ptx", "cubin")}
    cls = type("Kernel", (_FakeKernel,), {})
    monkeypatch.delenv(dv.TRITON_BINARY_ONLY, raising=False)
    dv.drop_triton_text(cls)
    once = cls.__init__
    dv.drop_triton_text(cls)
    assert cls.__init__ is once
    k = cls("src", files, "h")
    assert k.asm == {"cubin": "p/cubin"} and (k.src, k.hash) == ("src", "h") and k.metadata_group is files and len(files) == 7
    monkeypatch.setenv(dv.TRITON_BINARY_ONLY, "off")
    assert set(cls("src", files, "h").asm) == {"source", "ttir", "ttgir", "llir", "ptx", "cubin"}
    monkeypatch.setenv(dv.TRITON_BINARY_ONLY, "maybe")
    with pytest.raises(ValueError):
        cls("src", files, "h")
    assert dv.TRITON_BINARY_ONLY in dv.IMPL_SWITCHES


def test_triton_kernel_class_takes_the_patched_arguments_060_r3():
    compiler = pytest.importorskip("triton.compiler.compiler")
    import inspect

    init = compiler.CompiledKernel.__init__
    if getattr(init, "drops_text", False):
        init = next(c.cell_contents for c in init.__closure__ if callable(c.cell_contents))
    assert list(inspect.signature(init).parameters) == ["self", "src", "metadata_group", "hash"]
