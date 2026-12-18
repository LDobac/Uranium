import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

import test_train_stage1 as ts1
from test_core_norm import ON
from test_train_stage1 import data, make, run  # noqa: F401

pytestmark = pytest.mark.cpp

ROOT = Path(__file__).resolve().parents[2]
TINY_CLIP = 1e-12
HUGE_CLIP = 1e30


def norm_sizes(base: dict, form: str = "split") -> dict:
    out = {k: dict(v) for k, v in base.items()}
    out.setdefault("core", {}).update(ON["core"])
    if form != "split":
        out["core"]["gru_form"] = form
    return out


def use_norm(monkeypatch, form: str = "split") -> None:
    monkeypatch.setattr(ts1, "TINY", norm_sizes(ts1.TINY, form))


def lane_norms(d) -> torch.Tensor:
    return torch.linalg.vector_norm(d.double().reshape(d.shape[0], -1), dim=1)


def _clip_window(tr, win, seg, cut, limit, recompute=None, spy=None):
    from uranium.model import stage1
    from uranium.model.core import State

    m = tr.model
    m.zero_grad(set_to_none=True)
    g, h, n = tr._zero_state()
    st = State(g, h, h.new_empty(0), h.new_empty(0), n)
    drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
    clip = None if limit is None else stage1.MemClip(limit)
    torch.manual_seed(3)
    if recompute is None:
        loss, _, _, back = stage1.window_forward(m, win, st, drop, tr.weights, seg, cut, clip)
        back()
    else:
        loss, _, _ = stage1.window_loss(m, win, st, drop, tr.weights, seg, recompute, cut=cut, clip=clip)
        loss.backward()
    return float(loss.detach()), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, clip


def test_mem_grad_clip_validation_fingerprint_and_config_032_r5_032_r37_041_r40():
    from uranium import train
    from uranium.model import stage1

    c, on = train.TrainCfg(g_grad_cut=16), train.TrainCfg(g_grad_cut=16, mem_grad_clip=1e-3)
    assert train.TrainCfg().mem_grad_clip == 0.0
    assert train.fingerprint(on, {}, {}) == train.fingerprint(c, {}, {})
    assert train.config_digest(asdict(on), {}) == train.config_digest(asdict(c), {})
    for kw in ({"mem_grad_clip": 1e-3}, {"mem_grad_clip": -1.0, "g_grad_cut": 16}, {"mem_grad_clip": math.nan, "g_grad_cut": 16},
               {"mem_grad_clip": math.inf, "g_grad_cut": 16}):
        with pytest.raises(ValueError, match="mem_grad_clip"):
            train.Trainer(train.TrainCfg(**kw), [], "cpu", provisional=True)
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="032-R5"):
            stage1.MemClip(bad)
    cfg, dat, net = train.load_config(ROOT / "config" / "compare" / "belief_l_corenorm.toml")
    ref, ref_dat, ref_net = train.load_config(ROOT / "config" / "compare" / "belief_l.toml")
    assert (cfg.g_grad_cut, cfg.mem_grad_clip, cfg.total, cfg.seed) == (16, 1e-3, 700, ref.seed)
    assert net == {**ref_net, "core": {"gru_norm": True, "inp_norm": True}} and dat == ref_dat
    skip = {"total", "checkpoint_every", "g_grad_cut", "mem_grad_clip"}
    assert {k: v for k, v in asdict(cfg).items() if k not in skip} == {k: v for k, v in asdict(ref).items() if k not in skip}


def test_mem_grad_clip_needs_cut_in_window_paths_032_r5(data):  # noqa: F811
    from uranium.model import stage1

    tr = make(data, grad_terms_every=0)
    try:
        win = tr._window()
        for rc in (None, True):
            with pytest.raises(ValueError, match="032-R5"):
                _clip_window(tr, win, 16, 0, 1.0, rc)
    finally:
        tr.close()
    assert stage1.MemClip(2.0).stats() == {"frac": 0.0, "max_ratio": 0.0, "rows": 0}


def test_mem_grad_clip_bounds_lane_norm_and_keeps_direction_032_r5_032_ac22_8(data, monkeypatch):  # noqa: F811
    tr = make(data, grad_terms_every=0)
    real = torch.autograd.backward
    calls = {}
    try:
        win = tr._window()
        tr.model.eval()
        for key, limit in (("cut", None), ("probe", HUGE_CLIP)):
            seen = calls[key] = []

            def spy(outs, grads, seen=seen):
                seen.append([None if d is None else d.clone() for d in grads])
                return real(outs, grads)

            monkeypatch.setattr(torch.autograd, "backward", spy)
            res = _clip_window(tr, win, 8, 8, limit)
            monkeypatch.setattr(torch.autograd, "backward", real)
            calls[key + "_res"] = res
        dh = [c[-1] for c in calls["cut"][1:]]
        first = lane_norms(dh[0])
        assert float(first.max()) > 0
        limit = 0.5 * float(first[first > 0].min())
        seen = calls["clip"] = []

        def spy2(outs, grads, seen=seen):
            seen.append([None if d is None else d.clone() for d in grads])
            return real(outs, grads)

        monkeypatch.setattr(torch.autograd, "backward", spy2)
        loss, grads, clip = _clip_window(tr, win, 8, 8, limit)
        monkeypatch.setattr(torch.autograd, "backward", real)
    finally:
        monkeypatch.setattr(torch.autograd, "backward", real)
        tr.close()
    cut_loss, cut_grads, _ = calls["cut_res"]
    _, probe_grads, probe = calls["probe_res"]
    assert len(calls["cut"]) == len(calls["clip"]) == 4 and all(len(c) == 2 for c in calls["cut"][1:])
    assert probe.stats()["frac"] == 0.0 and probe.stats()["rows"] == 6
    assert probe_grads.keys() == cut_grads.keys() and all(torch.equal(probe_grads[k], v) for k, v in cut_grads.items())
    assert loss == cut_loss
    got = [c[-1] for c in calls["clip"][1:]]
    scale = (limit / first.clamp_min(1e-30)).clamp(max=1.0)
    torch.testing.assert_close(got[0], dh[0] * scale.to(dh[0].dtype).view(-1, *([1] * (dh[0].dim() - 1))), rtol=1e-6, atol=0)
    for d in got:
        assert float(lane_norms(d).max()) <= limit * (1 + 1e-6)
    s = clip.stats()
    assert s["rows"] == 6 and s["frac"] > 0 and s["max_ratio"] >= 2.0 - 1e-6
    assert any(not torch.equal(grads[k], v) for k, v in cut_grads.items() if k.startswith("net.core."))


def test_mem_grad_clip_same_in_manual_checkpoint_and_plain_032_r5_032_ac22_8_032_r19(data):  # noqa: F811
    tr = make(data, grad_terms_every=0)
    try:
        win = tr._window()
        tr.model.eval()
        _, _, probe = _clip_window(tr, win, 8, 8, HUGE_CLIP, recompute=False)
        limit = 0.25 * probe.stats()["max_ratio"] * HUGE_CLIP
        ref_loss, ref, ref_clip = _clip_window(tr, win, 8, 8, limit, recompute=False)
        _, cut_only, _ = _clip_window(tr, win, 8, 8, None, recompute=False)
        out = {rc: _clip_window(tr, win, 8, 8, limit, rc) for rc in (True, None)}
        same = {rc: _clip_window(tr, win, 8, 8, HUGE_CLIP, rc) for rc in (True, False, None)}
        plain = {rc: _clip_window(tr, win, 8, 8, None, rc) for rc in (True, False, None)}
    finally:
        tr.close()
    assert ref_clip.stats()["frac"] > 0
    assert any(not torch.allclose(cut_only[k], v, rtol=1e-3, atol=1e-7) for k, v in ref.items() if k.startswith("net.core."))
    for loss, got, clip in out.values():
        assert abs(loss - ref_loss) <= 1e-5 * abs(ref_loss)
        assert clip.stats()["rows"] == ref_clip.stats()["rows"]
        assert got.keys() == ref.keys()
        for k, v in ref.items():
            torch.testing.assert_close(got[k], v, rtol=1e-4, atol=1e-6)
    for rc, (loss, got, _) in same.items():
        want_loss, want, _ = plain[rc]
        assert loss == want_loss and got.keys() == want.keys()
        assert all(torch.equal(got[k], v) for k, v in want.items()), rc


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_mem_grad_clip_train_log_off_same_and_resume_032_r5_041_r2_041_r40(data, tmp_path, monkeypatch, graph):  # noqa: F811
    from uranium import train
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
    out, last = {}, {}
    for key, kw in (("cut", {}), ("huge", {"mem_grad_clip": HUGE_CLIP}), ("tiny", {"mem_grad_clip": TINY_CLIP})):
        tr = make(data, grad_terms_every=0, segment=8, g_grad_cut=8, **kw)
        try:
            out[key] = run(tr, 2)
            last[key] = dict(tr.last)
        finally:
            tr.close()
    assert out["huge"] == out["cut"]
    assert out["tiny"][0][0] == out["cut"][0][0] and out["tiny"][1] != out["cut"][1]
    assert "mem_clip" not in last["cut"]
    assert last["huge"]["mem_clip"]["frac"] == 0.0 and last["huge"]["mem_clip"]["rows"] == 6
    assert last["tiny"]["mem_clip"]["frac"] > 0 and last["tiny"]["mem_clip"]["rows"] == 6 and last["tiny"]["mem_clip"]["max_ratio"] > 1
    a = make(data, grad_terms_every=0, segment=8, g_grad_cut=8, mem_grad_clip=TINY_CLIP)
    try:
        run(a, 1)
        (tmp_path / "a").mkdir()
        a.save(tmp_path / "a")
        want = run(a, 3)
    finally:
        a.close()
    b = make(data, grad_terms_every=0, segment=8, g_grad_cut=8, mem_grad_clip=TINY_CLIP)
    try:
        b.load(tmp_path / "a")
        assert b.step == 1
        assert run(b, 3) == want
        (tmp_path / "b").mkdir()
        b.save(tmp_path / "b")
    finally:
        b.close()
    assert json.loads((tmp_path / "b" / train.STATE).read_text(encoding="utf-8"))["train"]["mem_grad_clip"] == TINY_CLIP


def test_mem_grad_clip_reaches_grad_terms_032_ac22_8_035_r5(data):  # noqa: F811
    from uranium.model.core import State

    out = {}
    for key, kw in (("cut", {}), ("huge", {"mem_grad_clip": HUGE_CLIP}), ("tiny", {"mem_grad_clip": TINY_CLIP})):
        tr = make(data, segment=8, g_grad_cut=8, **kw)
        try:
            win = tr._window()
            g, h, n = tr.state
            drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
            torch.manual_seed(3)
            out[key] = tr._grad_terms(win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop)
        finally:
            tr.close()
    assert out["huge"] == out["cut"]
    assert out["tiny"][1] == out["cut"][1]
    assert out["tiny"][0].keys() == out["cut"][0].keys() and out["tiny"][0] != out["cut"][0]


def test_core_norm_trains_and_saves_meta_032_r37_032_r28(data, tmp_path, monkeypatch):  # noqa: F811
    from uranium import train

    use_norm(monkeypatch)
    tr = ts1.make(data)
    try:
        assert tr.model.net.core.gru.norm and tr.model.net.core.inp_norm
        losses, _ = run(tr, 2)
        tr.save(tmp_path)
    finally:
        tr.close()
    assert all(v is not None and math.isfinite(v) for v in losses)
    meta = json.loads((tmp_path / train.STATE).read_text(encoding="utf-8"))
    assert meta["net_config"]["core"]["gru_norm"] is True and meta["net_config"]["core"]["inp_norm"] is True
    assert meta["net"]["core"]["gru_norm"] is True


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_core_norm_resume_bit_equal_032_ac25_032_r37(data, tmp_path, monkeypatch, graph):  # noqa: F811
    use_norm(monkeypatch)
    ts1.test_resume_in_process_is_bit_equal_032_ac25_035_ac9_041_r40(data, tmp_path, monkeypatch, graph)


def test_core_norm_manual_recompute_matches_checkpoint_cpu_032_r19_032_r37(data, monkeypatch):  # noqa: F811
    use_norm(monkeypatch)
    ts1.test_manual_recompute_matches_checkpoint_cpu_032_r19(data, monkeypatch, 8)


def test_core_norm_resume_refuses_other_setting_041_r40_032_r37(data, tmp_path, monkeypatch):  # noqa: F811
    off_sizes = ts1.TINY
    on = norm_sizes(off_sizes)
    on_dir, off_dir = tmp_path / "on", tmp_path / "off"
    for d, sizes in ((on_dir, on), (off_dir, off_sizes)):
        monkeypatch.setattr(ts1, "TINY", sizes)
        d.mkdir()
        tr = ts1.make(data)
        try:
            run(tr, 1)
            tr.save(d)
        finally:
            tr.close()
    for d, sizes in ((on_dir, off_sizes), (off_dir, on)):
        monkeypatch.setattr(ts1, "TINY", sizes)
        tr = ts1.make(data)
        try:
            with pytest.raises(RuntimeError, match="041-R40"):
                tr.load(d)
        finally:
            tr.close()


@pytest.mark.parametrize("form", ["x", "dreamer"])
def test_gru_form_trains_and_resumes_bit_equal_032_ac25_032_r37(data, tmp_path, monkeypatch, form):  # noqa: F811
    from uranium import train

    use_norm(monkeypatch, form)
    tr = ts1.make(data)
    try:
        assert tr.model.net.core.gru.form == form
        run(tr, 1)
        (tmp_path / "meta").mkdir()
        tr.save(tmp_path / "meta")
    finally:
        tr.close()
    meta = json.loads((tmp_path / "meta" / train.STATE).read_text(encoding="utf-8"))
    assert meta["net_config"]["core"]["gru_form"] == form
    ts1.test_resume_in_process_is_bit_equal_032_ac25_035_ac9_041_r40(data, tmp_path, monkeypatch, "off")


@pytest.mark.gpu
@pytest.mark.parametrize("gseg,form", [("8", "split"), ("8", "x"), ("8", "dreamer")])
def test_mem_grad_clip_graph_replay_equals_manual_gpu_032_ac22_8_032_r37(data, monkeypatch, gseg, form):  # noqa: F811
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from uranium.model import seggraph, stage1

    use_norm(monkeypatch, form)
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", "off")
    ts1._fresh_compile(monkeypatch)
    monkeypatch.setenv(stage1.TRAIN_GRAPH_SEGMENT, gseg)
    auto = torch.autocast

    class NoCache(auto):
        def __init__(self, *a, **k):
            k["cache_enabled"] = False
            super().__init__(*a, **k)

    out = {}
    for mode, limit in (("manual", TINY_CLIP), ("on", TINY_CLIP), ("on", HUGE_CLIP)):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
        monkeypatch.setattr(torch, "autocast", NoCache if mode == "manual" else auto)
        tr = ts1.make(data, "cuda", grad_terms_every=0, segment=8, g_grad_cut=8, mem_grad_clip=limit)
        tr.model.net.core.dense_writes = True
        seen = []
        step = tr.opt.step

        def keep(*a, tr=tr, step=step, seen=seen, **k):
            seen.append({n: p.grad.float().cpu().clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep
        try:
            out[mode, limit] = (run(tr, 3)[0], seen, seggraph._RUNNERS.get(tr.model), dict(tr.last))
        finally:
            tr.close()
    monkeypatch.setattr(torch, "autocast", auto)
    (ref_loss, ref, _, _), (got_loss, got, graphs, last), (_, loose, _, _) = out["manual", TINY_CLIP], out["on", TINY_CLIP], out["on", HUGE_CLIP]
    assert graphs is not None and graphs.captures > 0
    assert last["mem_clip"]["frac"] > 0 and last["mem_clip"]["rows"] == 6
    assert got_loss == ref_loss and len(got) == len(ref) == 3
    for a, b in zip(ref, got):
        assert a.keys() == b.keys()
        for k, v in a.items():
            assert float((b[k] - v).abs().max()) <= 1e-6 * float(v.abs().max()), k
    core = [k for k in ref[0] if k.startswith("net.core.")]
    assert core and any(float((loose[0][k] - ref[0][k]).abs().max()) > 1e-4 * float(ref[0][k].abs().max()) for k in core)
