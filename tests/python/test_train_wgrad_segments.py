import importlib.util

import pytest

from grad_close import assert_grads_close
from test_train_stage1 import _fresh_compile, data, make

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cpp
assert data


def test_wgrad_segments_switch_032_r19(monkeypatch):
    from uranium import device as dv
    from uranium.model import wgrad

    monkeypatch.delenv(wgrad.WGRAD_SEGMENTS, raising=False)
    assert wgrad.wgrad_segments() == 0
    for v, n in (("off", 0), ("1", 1), ("4", 4)):
        monkeypatch.setenv(wgrad.WGRAD_SEGMENTS, v)
        assert wgrad.wgrad_segments() == n
    monkeypatch.setenv(wgrad.WGRAD_SEGMENTS, "3")
    with pytest.raises(ValueError):
        wgrad.wgrad_segments()
    assert wgrad.WGRAD_SEGMENTS in dv.IMPL_SWITCHES


@pytest.mark.parametrize("keep", [1, 2, 4])
def test_stored_rows_give_reference_grads_cpu_032_r19(data, keep):
    from uranium.model import stage1, world
    from uranium.model.core import State
    from uranium.model.wgrad import GradStore, grad_store

    tr = make(data, grad_terms_every=0)
    try:
        m = tr.model
        m.eval()
        m.net.core.dense_writes = True
        win = tr._window()
        drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
        x_target = stage1.ema_targets(m.wm, win, win.steps + tr.reach, 16)
        counts = world.loss_counts(win.tgt, win.steps, m.wm.cfg)
        g, h, n = tr._zero_state()
        named = {k: p for k, p in m.named_parameters() if p.requires_grad}

        def segment(s0):
            return stage1._segment(m, win, x_target, counts, torch.tensor(1000.0), drop, s0, 16, tr.weights, g, h, n)[0]

        m.zero_grad(set_to_none=True)
        want_loss = []
        for s0 in (0, 16, 0):
            loss = segment(s0)
            loss.backward()
            want_loss.append(float(loss.detach()))
        want = {k: p.grad.clone() for k, p in named.items() if p.grad is not None}
        store = GradStore(keep)
        with store.used():
            segment(0).backward()
        store.allocate(torch.device("cpu"))
        mods = set(store.slots)
        assert set(m.net.core.sink_linears()) <= mods and {m.wm.heads_k[0].out, m.wm.recon_head.l2} <= mods
        assert store.slots[m.wm.heads_k[0].out].rows == 32 * m.wm.cfg.rollout and store.slots[m.wm.heads_k[1].out].rows == 32
        assert store.slots[m.net.core.gru.x].rows == 32 * m.wm.cfg.rollout
        m.zero_grad(set_to_none=True)
        kept = {id(p) for mod in mods for p in (mod.weight, mod.bias) if p is not None}
        grads = {p: torch.zeros_like(p) for p in named.values()}
        got_loss = []
        for s0 in (0, 16, 0):
            store.clear()
            with store.used():
                loss = segment(s0)
            loss.backward()
            got_loss.append(float(loss.detach()))
            if store.push():
                store.flush(grads)
                store.held = 0
        if store.held:
            store.flush(grads)
        assert grad_store() is None
        assert m.wm.heads_k[0].out.weight.grad is None and m.net.core.gru.linears()[0].weight.grad is None
        for k, p in named.items():
            if id(p) in kept:
                got = grads[p] if p.grad is None else grads[p] + p.grad
            elif p.grad is None:
                assert k not in want, k
                continue
            else:
                got = p.grad
            ref = want.get(k, torch.zeros_like(p))
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5 * max(float(ref.abs().max()), 1e-4), msg=lambda s, k=k: f"{k}: {s}")
        assert got_loss == want_loss
        with store.used(), pytest.raises(RuntimeError, match="gradient rows"):
            store.take([m.wm.heads_k[1].out], 33)
    finally:
        tr.close()


@pytest.mark.gpu
@pytest.mark.parametrize("compiled,bf16,keep", [("off", "off", "1"), ("off", "on", "4"), ("default", "on", "4"), ("default", "on", "2")])
def test_wgrad_segments_graph_matches_reference_gpu_032_r19_032_r8(data, monkeypatch, compiled, bf16, keep):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    if compiled != "off" and importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    from uranium import train
    from uranium.model import seggraph, stage1, wgrad

    monkeypatch.setenv(train.PAD_ENTITIES, "32")
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", compiled)
    monkeypatch.setenv("URANIUM_BELIEF_SELECT", "on")
    monkeypatch.setenv(wgrad.WGRAD_BATCH, "on")
    _fresh_compile(monkeypatch)
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    monkeypatch.setenv(stage1.STATE_FORWARD, "on")
    monkeypatch.setenv(seggraph.BF16_WEIGHTS, bf16)
    out = {}
    for mode in ("off", keep):
        monkeypatch.setenv(wgrad.WGRAD_SEGMENTS, mode)
        tr = make(data, "cuda", grad_terms_every=0, belief_mix=0.5, g_grad_cut=16, steps=96)
        seen, losses = [], []
        step = tr.opt.step

        def keep_grads(*a, tr=tr, step=step, seen=seen, **k):
            seen.append({n: p.grad.float().cpu().clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep_grads
        try:
            while tr.step < 3:
                assert tr.train()
                losses.append(tr.last["loss"])
            r = seggraph._RUNNERS[tr.model]
            assert (r.store is not None) is (mode != "off")
            out[mode] = (losses, seen)
        finally:
            tr.close()
    (l0, g0), (l1, g1) = out["off"], out[keep]
    assert l1 == pytest.approx(l0, rel=1e-3)
    for a, b in zip(g0, g1):
        assert_grads_close(b, a, 2e-2, 0.1)
