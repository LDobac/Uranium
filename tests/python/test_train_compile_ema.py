import importlib.util

import pytest

from test_train_stage1 import _fresh_compile, data, make

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cpp
assert data


def _targets(tr, win):
    from uranium.model import stage1

    return stage1.ema_targets(tr.model.wm, win, win.steps + tr.reach, tr.cfg.segment)


def test_compile_ema_needs_compile_and_padding_032_r19(monkeypatch):
    from uranium import device as dv

    monkeypatch.setattr(dv, "_train_fns", {})
    for name, value in ((dv.TRAIN_COMPILE_EMA, "on"), (dv.TRAIN_COMPILE, "default"), (dv.TRAIN_PAD_ENTITIES, "64")):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(dv, "compiled", lambda fn, key, dynamic: (fn, dynamic))
    assert dv.ema_compiled("ema_rows", _targets) == (_targets, False)
    for name in (dv.TRAIN_COMPILE_EMA, dv.TRAIN_COMPILE, dv.TRAIN_PAD_ENTITIES):
        with monkeypatch.context() as mp:
            mp.setenv(name, "off")
            assert dv.ema_compiled("ema_rows", _targets) is None
    monkeypatch.setenv(dv.TRAIN_COMPILE_EMA, "yes")
    with pytest.raises(ValueError):
        dv.ema_compiled("ema_rows", _targets)
    assert dv.TRAIN_COMPILE_EMA in dv.IMPL_SWITCHES


@pytest.mark.parametrize("group", ["16", "32"])
def test_static_ema_rows_match_reference_cpu_032_r19(data, monkeypatch, group):
    from uranium.model import stage1
    from uranium.model.encoder import EMA_WIDTH, ema_front, ema_out, ema_rows

    monkeypatch.setenv(stage1.EMA_GROUP, group)
    monkeypatch.setenv("URANIUM_TRAIN_PAD_ENTITIES", "64")
    tr = make(data, lanes=4)
    shapes = set()

    def rows(enc, e_in, obs, fused):
        shapes.add(tuple(e_in.shape[:2]))
        return ema_rows(enc, e_in, obs, fused)

    try:
        win = tr._window()
        want = _targets(tr, win)
        real = tr.model.wm.ema.grouped
        monkeypatch.setattr(tr.model.wm.ema, "grouped", lambda obs, n, g, fns=None: real(obs, n, g, (ema_front, rows, ema_out)))
        got = _targets(tr, win)
    finally:
        tr.close()
    assert shapes and all(r == int(group) and k % EMA_WIDTH == 0 for r, k in shapes)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
def test_compile_ema_targets_match_eager_gpu_032_r19_032_r8(data, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip or importlib.util.find_spec("triton") is None:
        pytest.skip("CUDA training host with Triton")
    from uranium import device as dv
    from uranium.model import stage1

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setenv(stage1.EMA_GROUP, "32")
    monkeypatch.setenv(dv.TRAIN_PAD_ENTITIES, "64")
    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    _fresh_compile(monkeypatch)
    tr = make(data, "cuda", lanes=4, grad_terms_every=0)

    def run(mode, amp):
        monkeypatch.setenv(dv.TRAIN_COMPILE_EMA, mode)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            return _targets(tr, win).float()

    try:
        win = tr._window()
        exact, off, on = run("off", False), run("off", True), run("on", True)
        assert [k for k in dv._train_fns if k[0] == "ema_rows"]
        plain = run("on", False)
    finally:
        tr.close()

    def rel(a):
        return float((a - exact).norm() / exact.norm())

    assert rel(plain) <= 1e-4
    assert rel(on) <= 1.5 * rel(off) + 1e-4, (rel(on), rel(off))
