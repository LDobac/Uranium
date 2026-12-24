import importlib.util
import math

import pytest

from test_train_stage1 import _fresh_compile, data, make

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cpp
assert data


def test_bf16_weights_swap_restore_and_add_grads_032_r19(data):
    from uranium.kernels.belief import full_weights
    from uranium.model.seggraph import Bf16Weights

    tr = make(data, grad_terms_every=0)
    try:
        m = tr.model
        params = [p for p in m.parameters() if p.requires_grad]
        before = {n: id(p) for n, p in m.named_parameters()}
        tr_belief = dict(m.belief.named_parameters())
        w = Bf16Weights(m, params)
        ema = {id(p) for p in m.wm.ema.parameters()}
        own = [id(p) for p, _ in w.pairs]
        assert own and len(set(own)) == len(own) and not ema & set(own)
        assert id(m.belief.out_w) in own and id(m.belief.value_emb) not in own and id(m.net.core.gru.x.weight) in own
        w.load()
        lin = m.net.core.write
        x = torch.randn(3, lin.in_features).to(torch.bfloat16)
        with pytest.raises(KeyError):
            with w.used():
                assert lin.weight.dtype == torch.bfloat16
                lin(x).float().pow(2).sum().backward()
                raise KeyError
        with w.used():
            half = m.belief.out_w
            with full_weights(m.belief):
                assert {n: id(p) for n, p in m.belief.named_parameters()} == {n: id(p) for n, p in tr_belief.items()}
            assert m.belief.out_w is half and half.dtype == torch.bfloat16
        assert {n: id(p) for n, p in m.named_parameters()} == before
        assert lin.weight.dtype == torch.float32 and lin.weight.grad is None
        half = [s for p, s in w.pairs if p is lin.weight][0]
        got = half.grad.clone()
        lin.weight.grad = torch.ones_like(lin.weight)
        w.add_grads()
        assert torch.equal(lin.weight.grad, 1.0 + got.float()) and all(s.grad is None for _, s in w.pairs)
        assert torch.equal(half, lin.weight.to(torch.bfloat16))
    finally:
        tr.close()


def test_bf16_weights_give_per_use_cast_grad_bits_cpu_032_r19_032_r8(data, monkeypatch):
    import contextlib

    from uranium.model import stage1, world
    from uranium.model.seggraph import Bf16Weights

    monkeypatch.setenv("URANIUM_TRAIN_WGRAD_BATCH", "on")
    monkeypatch.setenv("URANIUM_BELIEF_SELECT", "on")
    tr = make(data, grad_terms_every=0, belief_mix=0.5)
    try:
        m = tr.model
        m.net.core.dense_writes = True
        monkeypatch.setattr(stage1, "shared_casts", lambda model, g: contextlib.nullcontext() if on else stage1.bf16_linears(m.net.core, m.wm.heads_k))
        win = tr._window()
        drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
        x_target = stage1.ema_targets(m.wm, win, win.steps + tr.reach, 16)
        counts = world.loss_counts(win.tgt, win.steps, m.wm.cfg)
        state = tr._zero_state()
        w = Bf16Weights(m, [p for p in m.parameters() if p.requires_grad])
        w.load()
        out = []
        for on in (False, True):
            m.zero_grad(set_to_none=True)
            torch.manual_seed(0)
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False), w.used() if on else contextlib.nullcontext():
                loss = stage1._segment(m, win, x_target, counts, torch.tensor(1000.0), drop, 0, 16, tr.weights, *state)[0]
                loss.backward()
            if on:
                for p, s in w.pairs:
                    if s.grad is not None and p.grad is None:
                        p.grad = torch.zeros_like(p)
                w.add_grads()
            out.append((loss.detach(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}))
        (l0, g0), (l1, g1) = out
        assert torch.equal(l0, l1) and g0.keys() == g1.keys()
        assert [n for n in g0 if not torch.equal(g0[n], g1[n])] == []
    finally:
        tr.close()


@pytest.mark.gpu
@pytest.mark.parametrize("compiled,late", [("off", "off"), ("off", "on"), ("default", "on")])
def test_bf16_weights_graph_equals_per_segment_casts_gpu_032_r19_032_r8(data, monkeypatch, compiled, late):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    if compiled != "off" and importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    from uranium import train
    from uranium.model import seggraph, stage1

    monkeypatch.setenv(train.PAD_ENTITIES, "32")
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", compiled)
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE_ENCODER", "on" if compiled != "off" else "off")
    monkeypatch.setenv("URANIUM_TRAIN_WGRAD_BATCH", "on")
    monkeypatch.setenv("URANIUM_BELIEF_SELECT", "on")
    _fresh_compile(monkeypatch)
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    monkeypatch.setenv(stage1.STATE_FORWARD, late)
    out = {}
    for mode in ("off", "on"):
        monkeypatch.setenv(seggraph.BF16_WEIGHTS, mode)
        tr = make(data, "cuda", grad_terms_every=0, belief_mix=0.5, g_grad_cut=16)
        seen, losses = [], []
        step = tr.opt.step

        def keep(*a, tr=tr, step=step, seen=seen, **k):
            seen.append({n: p.grad.float().cpu().clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep
        try:
            while tr.step < 4:
                assert tr.train()
                losses.append(tr.last["loss"])
            r = seggraph._RUNNERS[tr.model]
            assert (r.casts is not None) is (mode == "on")
            assert all(p.dtype == torch.float32 for p in tr.model.parameters())
            out[mode] = (losses, seen, torch.cuda.get_rng_state())
        finally:
            tr.close()
    (l0, g0, r0), (l1, g1, r1) = out["off"], out["on"]
    assert torch.equal(r0, r1)
    assert l1 == pytest.approx(l0, rel=2e-5)
    for a, b in zip(g0, g1, strict=True):
        assert a.keys() == b.keys()
        whole = math.sqrt(sum(float(v.pow(2).sum()) for v in a.values()))
        assert math.sqrt(sum(float((b[k] - v).pow(2).sum()) for k, v in a.items())) <= 3e-3 * whole
