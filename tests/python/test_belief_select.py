import contextlib

import pytest
import torch

from test_model_belief import GR, small, target
from test_train_stage1 import data, make, run  # noqa: F401
from uranium import device as dv
from uranium.model import belief as bm
from uranium.model.bins import belief_bins, belief_kinds


def _real(d=16, blocks=1, seed=0):
    torch.manual_seed(seed)
    kinds = belief_kinds()
    bins = belief_bins([2 + (i * 7) % 11 for i in range(268)])
    m = max(bins)
    nrep = torch.tensor([[j / max(1, b - 1) if j < b else 0.0 for j in range(m)] for b in bins])
    cfg = bm.BeliefConfig(tokens="group", cond="cross", group=9, d=d, blocks=blocks, heads=4, vector_hidden=16, vector_out=8)
    return bm.Belief(cfg, GR, bins, nrep, kinds)


def _run(model, gr, y, mode, monkeypatch, amp=contextlib.nullcontext):
    monkeypatch.setenv(bm.BELIEF_SELECT, mode)
    model.zero_grad(set_to_none=True)
    g = gr.clone().requires_grad_()
    with amp():
        logits = model.logits(g, y.idx, y.frac)
        loss = model.loss(g, y)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), loss.detach(), g.grad.clone(), grads


def _bits_equal(a, b):
    assert a[0].dtype == b[0].dtype and torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])
    assert torch.equal(a[2], b[2])
    assert a[3].keys() == b[3].keys() and a[3]
    for k in a[3]:
        assert torch.equal(a[3][k], b[3][k]), k


def _padded(model) -> int:
    return int((model.tok_cols == 0).sum()) - 1


def test_belief_select_switch_default_off_and_listed_032_r19(monkeypatch):
    monkeypatch.delenv(bm.BELIEF_SELECT, raising=False)
    assert bm.belief_select() is False
    monkeypatch.setenv(bm.BELIEF_SELECT, "on")
    assert bm.belief_select() is True
    monkeypatch.setenv(bm.BELIEF_SELECT, "1")
    with pytest.raises(ValueError):
        bm.belief_select()
    assert bm.BELIEF_SELECT in dv.IMPL_SWITCHES and bm.BELIEF_SELECT_MODES == ("off", "on")


@pytest.mark.parametrize("tokens,cond", [("group", "cross"), ("group", "prepend"), ("group", "cross5"), ("value", "cross")])
def test_belief_select_same_bits_f32_cpu_032_r19(monkeypatch, tokens, cond):
    model = small(tokens, cond, seed=3)
    assert _padded(model) > 0
    gr = torch.randn(6, GR)
    y = target(model, 6, 4)
    _bits_equal(_run(model, gr, y, "off", monkeypatch), _run(model, gr, y, "on", monkeypatch))


def test_belief_select_same_bits_real_layout_f32_and_bf16_cpu_032_r19_032_r8(monkeypatch):
    model = _real()
    assert model.n_tok == 46 and _padded(model) > 1000
    gr = torch.randn(8, GR)
    y = target(model, 8, 5)
    _bits_equal(_run(model, gr, y, "off", monkeypatch), _run(model, gr, y, "on", monkeypatch))

    def amp():
        return torch.autocast("cpu", dtype=torch.bfloat16)

    _bits_equal(_run(model, gr, y, "off", monkeypatch, amp), _run(model, gr, y, "on", monkeypatch, amp))


def test_belief_select_sample_and_slices_same_032_r19(monkeypatch):
    model = small("group", "cross", seed=5).eval()
    gr = torch.randn(4, GR)
    h = torch.randn(4, model.n_tok, model.d)
    out = {}
    for mode in ("off", "on"):
        monkeypatch.setenv(bm.BELIEF_SELECT, mode)
        with torch.no_grad():
            s = model.sample(gr, m=2, generator=torch.Generator().manual_seed(9))
            parts = [model.token_logits(h[:, t:t + 1], t, t + 1) for t in range(model.n_tok)]
        out[mode] = (s, parts)
    assert torch.equal(out["off"][0], out["on"][0])
    for a, b in zip(out["off"][1], out["on"][1]):
        assert torch.equal(a, b)


def test_belief_select_resume_switch_flip_same_state_032_r19(monkeypatch):
    model = small("group", "cross", seed=7)
    gr = torch.randn(5, GR)
    y = target(model, 5, 8)
    off = _run(model, gr, y, "off", monkeypatch)
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    on = _run(model, gr, y, "on", monkeypatch)
    assert sd.keys() == model.state_dict().keys()
    for k, v in model.state_dict().items():
        assert torch.equal(sd[k], v), k
    _bits_equal(off, on)


@pytest.mark.gpu
@pytest.mark.parametrize("amp", [False, True])
def test_belief_select_same_bits_cuda_gpu_032_r19(monkeypatch, amp):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    model = _real(d=64, blocks=2).cuda()
    gr = torch.randn(64, GR, device="cuda")
    y = target(model, 64, 6)
    y = bm.BeliefTarget(y.idx.cuda(), y.frac.cuda(), y.mask.cuda())

    def ctx():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp)

    _bits_equal(_run(model, gr, y, "off", monkeypatch, ctx), _run(model, gr, y, "on", monkeypatch, ctx))


@pytest.mark.cpp
def test_belief_select_train_bits_and_resume_flip_032_r19_032_r36_041_r40(data, tmp_path, monkeypatch):  # noqa: F811
    def trainer(mode):
        monkeypatch.setenv(bm.BELIEF_SELECT, mode)
        return make(data, grad_terms_every=0)

    def uncut(mode):
        tr = trainer(mode)
        try:
            return run(tr, 4)
        finally:
            tr.close()

    def resumed(first, then, out):
        a = trainer(first)
        try:
            run(a, 2)
            out.mkdir()
            a.save(out)
        finally:
            a.close()
        b = trainer(then)
        try:
            b.load(out)
            return run(b, 4)
        finally:
            b.close()

    want = uncut("off")
    assert uncut("on") == want
    assert resumed("off", "on", tmp_path / "off_on") == want
    assert resumed("on", "off", tmp_path / "on_off") == want
