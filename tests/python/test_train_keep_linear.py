import importlib.util

import pytest

from grad_close import assert_grads_close
from test_train_stage1 import _fresh_compile, data, make

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cpp
assert data


def test_keep_linear_switch_032_r19(monkeypatch):
    from uranium import device as dv
    from uranium.model import seggraph, stage1, wgrad

    monkeypatch.delenv(wgrad.KEEP_LINEAR, raising=False)
    assert not wgrad.keep_linear()
    monkeypatch.setenv(wgrad.KEEP_LINEAR, "on")
    assert wgrad.keep_linear() and wgrad.KEEP_LINEAR in dv.IMPL_SWITCHES
    monkeypatch.setenv(wgrad.WGRAD_BATCH, "on")
    monkeypatch.setenv(stage1.STATE_FORWARD, "off")
    with pytest.raises(RuntimeError, match=wgrad.KEEP_LINEAR):
        seggraph.SegmentGraphs(None, 16, None, torch.device("cpu"), linear=True)
    with pytest.raises(RuntimeError, match="no stored core outputs"):
        with wgrad.CoreOutputs().using():
            pass


@pytest.mark.parametrize("stored", [False, True])
def test_kept_core_outputs_give_same_bits_cpu_032_r19(data, monkeypatch, stored):
    from uranium.model import stage1, wgrad, world

    monkeypatch.setenv(wgrad.WGRAD_BATCH, "on")
    tr = make(data, grad_terms_every=0)
    try:
        m = tr.model
        m.eval()
        core = m.net.core
        core.dense_writes = True
        win = tr._window()
        drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
        x_target = stage1.ema_targets(m.wm, win, win.steps + tr.reach, 16)
        counts = world.loss_counts(win.tgt, win.steps, m.wm.cfg)
        named = {k: p for k, p in m.named_parameters() if p.requires_grad}

        def segment(s0, state, only=False):
            return stage1._segment(m, win, x_target, counts, torch.tensor(1000.0), drop, s0, 16, tr.weights, *state, state_only=only)

        def grads(s0, state, store):
            m.zero_grad(set_to_none=True)
            g, h, n = state[0].detach().requires_grad_(), state[1].detach().requires_grad_(), state[2]
            if store is None:
                loss, _, _, go, ho, no = segment(s0, (g, h, n))
                (loss + go.sum() + ho.sum()).backward()
                return loss.detach(), {k: p.grad.clone() for k, p in named.items() if p.grad is not None}, g.grad, h.grad, go.detach()
            with store.used():
                loss, _, _, go, ho, no = segment(s0, (g, h, n))
            if store.slots is None:
                store.allocate(torch.device("cpu"))
                return None
            store.clear()
            (loss + go.sum() + ho.sum()).backward()
            out = {p: torch.zeros_like(p) for p in named.values()}
            store.push()
            store.flush(out)
            store.held = 0
            return loss.detach(), {k: out[p] if p.grad is None else out[p] + p.grad for k, p in named.items()}, g.grad, h.grad, go.detach()

        store = wgrad.GradStore(1) if stored else None
        state = tr._zero_state()
        outs, slots, states = wgrad.CoreOutputs(), [], []
        for s0 in (0, 16):
            states.append(state)
            with outs.recording():
                *_, g, h, n = segment(s0, state, True)
            if outs.fixed is None:
                made = outs.made
                outs.allocate()
                outs.made = made
            assert len(outs.made) == len(core.sink_linears()) and all(t.shape[0] == 32 for t in outs.made)
            outs.write()
            slots.append(outs.save(None))
            state = (g.detach(), h.detach(), n.detach())
        if stored:
            grads(0, states[0], store)
        for i, s0 in ((1, 16), (0, 0)):
            want = grads(s0, states[i], store)
            outs.load(slots[i])
            with outs.using():
                got = grads(s0, states[i], store)
            assert wgrad.core_outputs() is None
            assert torch.equal(got[0], want[0]) and got[1].keys() == want[1].keys()
            for k, v in want[1].items():
                assert torch.equal(got[1][k], v), k
            assert all(torch.equal(a, b) for a, b in zip(got[2:], want[2:]))
        for t in outs.fixed:
            t.add_(1.0)
        with outs.using():
            assert not torch.equal(grads(0, states[0], store)[0], want[0])
    finally:
        tr.close()


@pytest.mark.gpu
@pytest.mark.parametrize("compiled,bf16,segments", [("off", "off", "off"), ("default", "on", "4")])
def test_keep_linear_graph_matches_reference_gpu_032_r19_032_r8(data, monkeypatch, compiled, bf16, segments):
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
    monkeypatch.setenv(wgrad.WGRAD_SEGMENTS, segments)
    out = {}
    for mode in ("off", "on"):
        monkeypatch.setenv(wgrad.KEEP_LINEAR, mode)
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
            assert (r.outs is not None) is (mode == "on") and len(r.outs_kept) == (6 if mode == "on" else 0)
            out[mode] = (losses, seen)
        finally:
            tr.close()
    (l0, g0), (l1, g1) = out["off"], out["on"]
    assert l1 == pytest.approx(l0, rel=1e-3)
    for a, b in zip(g0, g1):
        assert_grads_close(b, a, 2e-2, 0.1)
