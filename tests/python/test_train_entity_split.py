import importlib.util

import numpy as np
import pytest

from grad_close import assert_grads_close
from test_train_stage1 import _fresh_compile, data, make

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cpp
assert data


def test_split_rows_widths_and_order_032_r19(monkeypatch):
    from uranium import device as dv
    from uranium.model import encoder as em

    cpu = torch.device("cpu")
    monkeypatch.delenv(em.ENTITY_SPLIT, raising=False)
    assert em.entity_split() == 0
    monkeypatch.setenv(em.ENTITY_SPLIT, "2")
    assert em.entity_split() == 2 and em.ENTITY_SPLIT in dv.IMPL_SWITCHES
    n = np.array([[200, 10], [70, 64]])
    s = em.split_rows(n, 256, 2, cpu)
    assert s.order.tolist() == [1, 3, 2, 0] and s.widths == (64, 256)
    assert em.split_rows(n, 256, 4, cpu).widths == (64, 64, 128, 256)
    assert em.split_rows(np.full((2, 2), 250), 256, 2, cpu) is None
    assert em.split_rows(n, 256, 3, cpu) is None and em.split_rows(n, 256, 0, cpu) is None
    assert em.split_rows(np.array([10, 30]), 32, 2, cpu) is None


def test_split_floor_raises_only_the_narrow_groups_032_r19(monkeypatch):
    from uranium import device as dv
    from uranium.model import encoder as em

    cpu = torch.device("cpu")
    n = np.array([[200, 10], [70, 64]])
    monkeypatch.delenv(em.SPLIT_FLOOR, raising=False)
    assert em.split_floor() == 0 and em.SPLIT_FLOOR in dv.IMPL_SWITCHES
    base = em.split_rows(n, 256, 2, cpu)
    assert base.widths == (64, 256)
    monkeypatch.setenv(em.SPLIT_FLOOR, "192")
    s = em.split_rows(n, 256, 2, cpu)
    assert s.widths == (192, 256) and torch.equal(s.order, base.order)
    assert em.split_rows(np.array([10, 20, 230, 240, 250, 260, 270, 280]), 320, 4, cpu).widths == (192, 256, 320, 320)
    for width in (128, 192, 256, 512):
        for k in range(1, width + 1):
            rows = np.array([1, k, width, width])
            monkeypatch.setenv(em.SPLIT_FLOOR, "off")
            a = em.split_rows(rows, width, 2, cpu)
            monkeypatch.setenv(em.SPLIT_FLOOR, "192")
            b = em.split_rows(rows, width, 2, cpu)
            assert (a is None) is (b is None)
            if a is not None:
                assert b.widths == ((max(192, a.widths[0]), width) if width > 192 else a.widths)
    monkeypatch.setenv(em.SPLIT_FLOOR, "100")
    with pytest.raises(ValueError, match=em.SPLIT_FLOOR):
        em.split_floor()


@pytest.mark.parametrize("late", ["off", "on"])
def test_split_floor_gives_the_same_loss_grads_and_random_state_cpu_032_r19(data, monkeypatch, late):
    from uranium import train
    from uranium.model import encoder as em
    from uranium.model import stage1

    monkeypatch.setattr(em, "SPLIT_WIDTH", 2)
    monkeypatch.setattr(em, "SPLIT_FLOORS", ("off", "12"))
    monkeypatch.setenv(train.PAD_ENTITIES, "32")
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")
    monkeypatch.setenv(stage1.STATE_FORWARD, late)
    monkeypatch.setenv(em.ENTITY_SPLIT, "2")
    real = em.split_rows
    out = {}
    for mode in ("off", "12"):
        monkeypatch.setenv(em.SPLIT_FLOOR, mode)
        widths = []

        def spy(n, width, groups, device, widths=widths):
            s = real(n, width, groups, device)
            widths.append((width, None if s is None else s.widths))
            return s

        monkeypatch.setattr(stage1, "split_rows", spy)
        tr = make(data, grad_terms_every=0)
        seen = []
        step = tr.opt.step

        def keep(*a, tr=tr, step=step, seen=seen, **k):
            seen.append({n: p.grad.clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep
        try:
            assert all(m.training for m in tr.model.net.encoder.entity.modules())
            assert tr.train()
            out[mode] = (tr.last["loss"], seen, torch.get_rng_state(), widths)
        finally:
            tr.close()
    (l0, g0, r0, w0), (l1, g1, r1, w1) = out["off"], out["12"]
    assert [(w, s is None) for w, s in w0] == [(w, s is None) for w, s in w1]
    assert w0 and {w for w, _ in w0} == {32} and all(s[0] < 12 for _, s in w0) and all(s == (12, 32) for _, s in w1)
    assert torch.equal(r0, r1) and l1 == pytest.approx(l0, rel=1e-6)
    for a, b in zip(g0, g1):
        assert a.keys() == b.keys()
        for k, v in a.items():
            torch.testing.assert_close(b[k], v, rtol=1e-3, atol=2e-5 * max(float(v.abs().max()), 1e-3), msg=lambda s, k=k: f"{k}: {s}")


@pytest.mark.parametrize("late", ["off", "on"])
def test_split_gives_reference_loss_grads_and_random_state_cpu_032_r19(data, monkeypatch, late):
    from uranium.model import encoder as em
    from uranium.model import stage1

    monkeypatch.setattr(em, "SPLIT_WIDTH", 2)
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")
    monkeypatch.setenv(stage1.STATE_FORWARD, late)
    out, widths = {}, []
    real = em.Encoder.split_forward

    def spy(self, obs, split):
        widths.append((obs.entity_mask.shape[1], split.widths))
        return real(self, obs, split)

    monkeypatch.setattr(em.Encoder, "split_forward", spy)
    for mode in ("off", "4"):
        monkeypatch.setenv(em.ENTITY_SPLIT, mode)
        tr = make(data, grad_terms_every=0)
        seen, losses = [], []
        step = tr.opt.step

        def keep(*a, tr=tr, step=step, seen=seen, **k):
            seen.append({n: p.grad.clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep
        try:
            assert all(m.training for m in tr.model.net.encoder.entity.modules())
            assert tr.train()
            losses.append(tr.last["loss"])
            out[mode] = (losses, seen, torch.get_rng_state())
        finally:
            tr.close()
        assert bool(widths) is (mode != "off")
    assert all(len(w) == 4 and w[0] < full == w[-1] for full, w in widths)
    (l0, g0, r0), (l1, g1, r1) = out["off"], out["4"]
    assert torch.equal(r0, r1) and l1 == pytest.approx(l0, rel=1e-5)
    for a, b in zip(g0, g1):
        assert a.keys() == b.keys()
        for k, v in a.items():
            torch.testing.assert_close(b[k], v, rtol=1e-3, atol=2e-5 * max(float(v.abs().max()), 1e-3), msg=lambda s, k=k: f"{k}: {s}")


def test_split_only_in_the_segment_recompute_path_032_r19(data, monkeypatch):
    from uranium.device import encoder_compile_scope
    from uranium.model import encoder as em
    from uranium.model import stage1

    monkeypatch.setattr(em, "SPLIT_WIDTH", 2)
    monkeypatch.setenv(em.ENTITY_SPLIT, "4")
    tr = make(data, grad_terms_every=0)
    try:
        win = tr._window()
        cpu = torch.device("cpu")
        width = win.obs_of(0, 16).entity_mask.shape[1]
        assert stage1.segment_split(win, width, 0, 16, cpu) is None
        with encoder_compile_scope():
            assert stage1.segment_split(win, width, 0, 16, cpu).widths[-1] == width
            win.n_of = None
            assert stage1.segment_split(win, width, 0, 16, cpu) is None
    finally:
        tr.close()


@pytest.mark.gpu
@pytest.mark.parametrize("compiled", ["off", "default"])
def test_split_graph_matches_reference_gpu_032_r19_032_r8(data, monkeypatch, compiled):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    if compiled != "off" and importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    from uranium import train
    from uranium.model import encoder as em
    from uranium.model import seggraph, stage1

    monkeypatch.setattr(em, "SPLIT_WIDTH", 2)
    monkeypatch.setenv(train.PAD_ENTITIES, "32")
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", compiled)
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE_ENCODER", "on" if compiled != "off" else "off")
    monkeypatch.setenv("URANIUM_TRAIN_WGRAD_BATCH", "on")
    monkeypatch.setenv("URANIUM_BELIEF_SELECT", "on")
    _fresh_compile(monkeypatch)
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    monkeypatch.setenv(stage1.STATE_FORWARD, "on")
    out = {}
    for mode in ("off", "4"):
        monkeypatch.setenv(em.ENTITY_SPLIT, mode)
        tr = make(data, "cuda", grad_terms_every=0, belief_mix=0.5, g_grad_cut=16)
        for m in tr.model.net.encoder.modules():
            if isinstance(m, torch.nn.Dropout) and compiled != "off":
                m.p = 0.0
        seen, losses = [], []
        step = tr.opt.step

        def keep(*a, tr=tr, step=step, seen=seen, **k):
            seen.append({n: p.grad.float().cpu().clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep
        try:
            while tr.step < 3:
                assert tr.train()
                losses.append(tr.last["loss"])
            entries = seggraph._RUNNERS[tr.model].entries
            assert any("Split" in k[0] for k in entries) is (mode != "off")
            out[mode] = (losses, seen, torch.cuda.get_rng_state())
        finally:
            tr.close()
    (l0, g0, r0), (l1, g1, r1) = out["off"], out["4"]
    assert torch.equal(r0, r1)
    assert l1 == pytest.approx(l0, rel=2e-3)
    for a, b in zip(g0, g1):
        assert_grads_close(b, a, 3e-2, 0.1)
