import numpy as np
import pytest

from test_shard_feed import _write_game
from test_train_stage1 import make

pytestmark = pytest.mark.cpp

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("emagroup") / "data"
    for g in range(1, 9):
        _write_game(d, g, crowd=True)
    return d


def _targets(tr, win, monkeypatch, group: str):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.EMA_GROUP, group)
    return stage1.ema_targets(tr.model.wm, win, win.steps + tr.reach, tr.cfg.segment)


def test_host_entity_count_bounds_the_mask_032_r19(data):
    tr = make(data)
    try:
        win = tr._window()
        for s0 in range(0, win.steps + tr.reach, tr.cfg.segment):
            s1 = min(win.steps + tr.reach, s0 + tr.cfg.segment)
            m = win.obs_of(s0, s1).entity_mask
            n = np.asarray(win.n_of(s0, s1)).reshape(-1)
            assert m.shape[0] == n.size
            cols = torch.arange(m.shape[1])[None]
            assert not bool((m & (cols >= torch.from_numpy(n.astype(np.int64))[:, None])).any())
    finally:
        tr.close()


def test_ema_group_targets_close_and_truncated_032_r19(data, monkeypatch):
    from uranium.model import stage1

    tr = make(data, lanes=4)
    try:
        win = tr._window()
        enc = tr.model.wm.ema.enc
        widths, spatial = [], []
        real_entity, real_spatial = enc.entity.forward, enc.spatial.forward

        def spy_entity(e0, obs):
            widths.append((e0.shape[0], e0.shape[1]))
            return real_entity(e0, obs)

        def spy_spatial(e0, obs):
            spatial.append(obs.spatial.shape[0])
            return real_spatial(e0, obs)

        monkeypatch.setattr(enc.entity, "forward", spy_entity)
        monkeypatch.setattr(enc.spatial, "forward", spy_spatial)
        base = _targets(tr, win, monkeypatch, "off")
        full, full_spatial = list(widths), list(spatial)
        assert all(r == 4 * tr.cfg.segment for r, _ in full)
        assert full_spatial and all(r == 4 * tr.cfg.segment for r in full_spatial)
        got = {}
        for g in ("16", "32"):
            widths.clear()
            spatial.clear()
            got[g] = _targets(tr, win, monkeypatch, g)
            assert {r for r, _ in widths} == {int(g)}
            assert spatial == full_spatial
            assert sum(r * w for r, w in widths) <= sum(r * w for r, w in full)
            assert max(w for _, w in widths) == max(w for _, w in full)
        for g, x in got.items():
            assert x.shape == base.shape
            torch.testing.assert_close(x, base, rtol=1e-5, atol=1e-5, msg=lambda m, g=g: f"group {g}: {m}")
        assert stage1.EMA_GROUPS == ("off", "16", "32")
    finally:
        tr.close()


def test_ema_group_window_loss_and_grads_close_032_r19(data, monkeypatch):
    from uranium.model import stage1
    from uranium.model.core import State

    tr = make(data, lanes=4)
    try:
        win = tr._window()
        m = tr.model
        m.eval()
        drop = torch.rand(4, 32, generator=torch.Generator().manual_seed(1)) < 0.5
        res = []
        for group in ("off", "16"):
            monkeypatch.setenv(stage1.EMA_GROUP, group)
            m.zero_grad(set_to_none=True)
            g, h, n = tr._zero_state()
            loss, parts, out = stage1.window_loss(m, win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop, tr.weights, 16, True)
            loss.backward()
            res.append((loss.detach(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, parts))
        (l0, g0, p0), (l1, g1, p1) = res
        torch.testing.assert_close(l1, l0, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(p1["wm"], p0["wm"], rtol=1e-5, atol=1e-6)
        assert g0.keys() == g1.keys()
        for k in g0:
            torch.testing.assert_close(g1[k], g0[k], rtol=1e-4, atol=1e-6)
    finally:
        tr.close()


def test_ema_group_switch_on_resume_close_041_r40(data, tmp_path, monkeypatch):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.EMA_GROUP, "off")
    tr = make(data)
    try:
        while tr.step < 4:
            assert tr.train()
        want = list(tr.counters["loss"])
    finally:
        tr.close()
    monkeypatch.setenv(stage1.EMA_GROUP, "16")
    a = make(data)
    try:
        while a.step < 2:
            assert a.train()
        a.save(tmp_path)
    finally:
        a.close()
    monkeypatch.setenv(stage1.EMA_GROUP, "off")
    b = make(data)
    try:
        b.load(tmp_path)
        while b.step < 4:
            assert b.train()
        got = list(b.counters["loss"])
    finally:
        b.close()
    assert len(got) == len(want) == 4
    np.testing.assert_allclose(got, want, rtol=1e-4)


def test_ema_group_bad_value_refused(monkeypatch):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.EMA_GROUP, "24")
    with pytest.raises(ValueError):
        stage1.ema_group()
    monkeypatch.setenv(stage1.EMA_GROUP, "")
    assert stage1.ema_group() == 0


@pytest.mark.gpu
def test_ema_group_targets_close_bf16_gpu_032_r19(data, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    tr = make(data, device="cuda", lanes=4)
    try:
        win = tr._window()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            base = _targets(tr, win, monkeypatch, "off").float()
            for g in ("16", "32"):
                x = _targets(tr, win, monkeypatch, g).float()
                torch.testing.assert_close(x, base, rtol=2e-2, atol=2e-2, msg=lambda m, g=g: f"group {g}: {m}")
    finally:
        tr.close()
