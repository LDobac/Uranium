import importlib.util
import math

import pytest

from test_train_stage1 import _fresh_compile, data, digest, make, run

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cpp
assert data


def _keep_grads(tr, seen):
    step = tr.opt.step

    def keep(*a, **k):
        seen.append({n: p.grad.float().cpu().clone() for n, p in tr.model.named_parameters() if p.grad is not None})
        return step(*a, **k)

    tr.opt.step = keep


def _mode(monkeypatch, on: bool):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.STATE_FORWARD, "on" if on else "off")


LOG = ("loss", "wm", "belief", "recon", "grad_norm", "mem_clip", "simnorm")


@pytest.mark.parametrize("mix,cut", [(0.0, 0), (0.5, 0), (0.5, 16)])
def test_state_forward_is_bit_equal_cpu_032_r19(data, monkeypatch, mix, cut):
    from uranium.device import IMPL_SWITCHES
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")
    out = {}
    for on in (False, True):
        _mode(monkeypatch, on)
        tr = make(data, belief_mix=mix, g_grad_cut=cut, mem_grad_clip=0.001 if cut else 0.0)
        seen, logs = [], []
        _keep_grads(tr, seen)
        try:
            while tr.step < 4:
                assert tr.train()
                logs.append({k: tr.last.get(k) for k in LOG})
            out[on] = (digest(tr), logs, seen, torch.get_rng_state())
        finally:
            tr.close()
    assert out[True][0] == out[False][0]
    assert out[True][1] == out[False][1]
    assert torch.equal(out[True][3], out[False][3])
    for a, b in zip(out[False][2], out[True][2], strict=True):
        assert a.keys() == b.keys() and all(torch.equal(b[k], v) for k, v in a.items())
    assert stage1.STATE_FORWARD in IMPL_SWITCHES


def test_state_forward_runs_no_loss_and_one_sample_per_segment_032_r19(data, monkeypatch):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")
    counts = {}
    for on in (False, True):
        _mode(monkeypatch, on)
        tr = make(data, belief_mix=0.5, grad_terms_every=0)
        calls = {"loss": 0, "sample": 0}
        real, sample = stage1.wm_loss, tr.model.belief.sample

        def loss(*a, **k):
            calls["loss"] += 1
            return real(*a, **k)

        def draw(*a, **k):
            calls["sample"] += 1
            return sample(*a, **k)

        monkeypatch.setattr(stage1, "wm_loss", loss)
        tr.model.belief.sample = draw
        try:
            assert tr.train()
        finally:
            del tr.model.belief.sample
            monkeypatch.setattr(stage1, "wm_loss", real)
            tr.close()
        counts[on] = calls
    assert counts[False] == {"loss": 4, "sample": 2} and counts[True] == {"loss": 2, "sample": 2}


def test_state_forward_skips_a_non_finite_update_like_the_reference_041_r3(data, monkeypatch):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")
    out = {}
    for on in (False, True):
        _mode(monkeypatch, on)
        tr = make(data, grad_terms_every=0, g_grad_cut=16, mem_grad_clip=0.001)
        real = stage1.wm_loss

        def bad(*a, **k):
            o = real(*a, **k)
            return {**o, "wm": o["wm"] * math.nan} if tr.step == 1 else o

        monkeypatch.setattr(stage1, "wm_loss", bad)
        try:
            skipped, clips = [], []
            while tr.step < 3:
                assert tr.train()
                skipped.append(tr.last["skipped"])
                clips.append(tr.last["mem_clip"])
            out[on] = (digest(tr), skipped, clips, tr.counters["skipped"])
        finally:
            monkeypatch.setattr(stage1, "wm_loss", real)
            tr.close()
    assert out[False][1] == [False, True, False]
    assert out[True] == out[False]


@pytest.mark.parametrize("first", [False, True])
def test_state_forward_switch_resumes_bit_equal_041_r40(data, tmp_path, monkeypatch, first):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")
    _mode(monkeypatch, first)
    tr = make(data, belief_mix=0.5)
    try:
        want = run(tr, 4)
    finally:
        tr.close()
    a = make(data, belief_mix=0.5)
    try:
        run(a, 2)
        a.save(tmp_path)
    finally:
        a.close()
    _mode(monkeypatch, not first)
    b = make(data, belief_mix=0.5)
    try:
        b.load(tmp_path)
        assert run(b, 4) == want
    finally:
        b.close()


@pytest.mark.gpu
@pytest.mark.parametrize("compiled,gseg,mix,cut", [("off", "16", 0.0, 0), ("off", "16", 0.5, 16), ("default", "16", 0.5, 16), ("default", "8", 0.5, 0)])
def test_state_forward_graph_equals_full_forward_gpu_032_r19(data, monkeypatch, compiled, gseg, mix, cut):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    if compiled != "off" and importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    from uranium import train
    from uranium.model import seggraph, stage1

    monkeypatch.setenv(train.PAD_ENTITIES, "32")
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", compiled)
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE_ENCODER", "on" if compiled != "off" else "off")
    _fresh_compile(monkeypatch)
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    monkeypatch.setenv(stage1.TRAIN_GRAPH_SEGMENT, gseg)
    out = {}
    for on in (False, True):
        _mode(monkeypatch, on)
        tr = make(data, "cuda", grad_terms_every=0, belief_mix=mix, g_grad_cut=cut, mem_grad_clip=0.001 if cut else 0.0)
        seen, logs, rng = [], [], []
        _keep_grads(tr, seen)
        try:
            while tr.step < 4:
                assert tr.train()
                logs.append({k: tr.last.get(k) for k in ("loss", "wm", "belief", "recon", "simnorm")})
                rng.append(torch.cuda.get_rng_state())
            g = seggraph._RUNNERS.get(tr.model)
            assert g.late is on and g.captures == 2 * len(g.entries) > 0
            out[on] = (logs, seen, rng)
        finally:
            tr.close()
    (ref_log, ref, ref_rng), (log, got, rng) = out[False], out[True]
    assert all(torch.equal(a, b) for a, b in zip(ref_rng, rng))
    rtol = 1e-6 if compiled == "off" else 1e-3
    for a, b in zip(ref_log, log):
        assert a.keys() == b.keys()
        for k in ("loss", "wm", "belief", "recon"):
            assert b[k] == pytest.approx(a[k], rel=rtol if k == "loss" else 10 * rtol), k
        assert a["simnorm"].keys() == b["simnorm"].keys()
        for site, stats in a["simnorm"].items():
            assert b["simnorm"][site] == pytest.approx(stats, rel=10 * rtol, abs=1e-5), site
    for a, b in zip(ref, got):
        assert a.keys() == b.keys()
        whole = math.sqrt(sum(float(v.pow(2).sum()) for v in a.values()))
        assert math.sqrt(sum(float((b[k] - v).pow(2).sum()) for k, v in a.items())) <= rtol * whole
