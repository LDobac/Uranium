import pytest
import torch

import test_train_stage1 as ts1
from test_core_norm_train import HUGE_CLIP, _clip_window, use_norm
from test_train_stage1 import data, make, run  # noqa: F401
from uranium.model import stage1, wgrad

pytestmark = pytest.mark.cpp

CLIP = 1e-3


def _n1(monkeypatch, n1: bool) -> None:
    if n1:
        use_norm(monkeypatch, "dreamer")


def _close(got: dict, want: dict, rtol: float = 1e-4) -> None:
    assert got.keys() == want.keys()
    for k, v in want.items():
        torch.testing.assert_close(got[k], v, rtol=rtol, atol=rtol * float(v.abs().max().clamp_min(1e-3)), msg=lambda m, k=k: f"{k}: {m}")


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("n1", [False, True])
def test_wgrad_batch_window_grads_close_with_cut_and_clip_032_r19_032_r5_032_r37(data, monkeypatch, n1, dense):  # noqa: F811
    _n1(monkeypatch, n1)
    tr = make(data, grad_terms_every=0)
    try:
        assert (tr.model.net.core.gru.form == "dreamer") is n1
        tr.model.net.core.dense_writes = dense
        win = tr._window()
        tr.model.eval()
        monkeypatch.setenv(wgrad.WGRAD_BATCH, "off")
        _, _, probe = _clip_window(tr, win, 8, 8, HUGE_CLIP)
        limit = 0.25 * probe.stats()["max_ratio"] * HUGE_CLIP
        out = {}
        for mode in ("off", "on"):
            monkeypatch.setenv(wgrad.WGRAD_BATCH, mode)
            for rc in (None, True, False):
                out[mode, rc] = _clip_window(tr, win, 8, 8, limit, rc)
    finally:
        tr.close()
    for rc in (None, True, False):
        (l0, g0, c0), (l1, g1, c1) = out["off", rc], out["on", rc]
        assert c0.stats()["frac"] > 0 and c1.stats()["rows"] == c0.stats()["rows"]
        assert abs(l1 - l0) <= 1e-6 * abs(l0)
        assert any(k.startswith("net.core.gru.") for k in g0) and "net.core.layers.0.l1.weight" in g0
        _close(g1, g0)


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_wgrad_batch_resume_bit_equal_and_switch_change_close_032_r36_041_r40_032_r19(data, tmp_path, monkeypatch, graph):  # noqa: F811
    _n1(monkeypatch, True)
    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
    kw = dict(grad_terms_every=0, segment=8, g_grad_cut=8, mem_grad_clip=CLIP)

    def uncut(mode: str):
        monkeypatch.setenv(wgrad.WGRAD_BATCH, mode)
        tr = make(data, **kw)
        try:
            return run(tr, 4)
        finally:
            tr.close()

    def resumed(first: str, then: str, d):
        monkeypatch.setenv(wgrad.WGRAD_BATCH, first)
        a = make(data, **kw)
        try:
            run(a, 2)
            d.mkdir()
            a.save(d)
        finally:
            a.close()
        monkeypatch.setenv(wgrad.WGRAD_BATCH, then)
        torch.manual_seed(123)
        b = make(data, **kw)
        try:
            b.load(d)
            assert b.step == 2
            return run(b, 4)
        finally:
            b.close()

    want_on, want_off = uncut("on"), uncut("off")
    assert resumed("on", "on", tmp_path / "on") == want_on
    for first, then, want in (("off", "on", want_on), ("on", "off", want_off)):
        got = resumed(first, then, tmp_path / f"{first}_{then}")
        assert len(got[0]) == len(want[0]) == 4
        torch.testing.assert_close(torch.tensor(got[0]), torch.tensor(want[0]), rtol=1e-4, atol=0)
    torch.testing.assert_close(torch.tensor(want_on[0]), torch.tensor(want_off[0]), rtol=1e-4, atol=0)
    assert ts1.TINY["core"]["gru_form"] == "dreamer"


@pytest.mark.gpu
@pytest.mark.parametrize("compile_mode", ["off", "default"])
def test_wgrad_batch_graph_on_resume_and_switch_change_gpu_032_r36_041_r40_032_r19(data, tmp_path, monkeypatch, compile_mode):  # noqa: F811
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    import importlib.util

    if compile_mode != "off" and importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    _n1(monkeypatch, True)
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", compile_mode)
    kw = dict(grad_terms_every=0, segment=16, g_grad_cut=16, mem_grad_clip=CLIP)

    def finish(tr, n):
        loss = run(tr, n)[0]
        return loss, {k: v.float().cpu() for k, v in tr.model.state_dict().items()}

    def trainer(mode):
        ts1._fresh_compile(monkeypatch)
        monkeypatch.setenv(wgrad.WGRAD_BATCH, mode)
        return make(data, "cuda", **kw)

    def uncut(mode):
        tr = trainer(mode)
        try:
            return finish(tr, 4)
        finally:
            tr.close()

    def resumed(first, then, d):
        a = trainer(first)
        try:
            run(a, 2)
            d.mkdir()
            a.save(d)
        finally:
            a.close()
        b = trainer(then)
        try:
            b.load(d)
            return finish(b, 4)
        finally:
            b.close()

    want_on, want_off = uncut("on"), uncut("off")
    got = resumed("on", "on", tmp_path / "on")
    assert got[0] == want_on[0]
    for k, v in want_on[1].items():
        assert float((got[1][k] - v).abs().max()) <= 1e-6 * max(float(v.abs().max()), 1e-12), k
    torch.testing.assert_close(torch.tensor(want_on[0]), torch.tensor(want_off[0]), rtol=1e-2, atol=0)
    got = resumed("off", "on", tmp_path / "off_on")
    torch.testing.assert_close(torch.tensor(got[0]), torch.tensor(want_on[0]), rtol=1e-2, atol=0)
