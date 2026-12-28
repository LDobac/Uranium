import copy
import importlib.util
import os

import pytest

import test_train_stage1 as stage1_kit
import test_train_stage2 as stage2_kit
from grad_close import assert_grads_close
from test_train_stage1 import _fresh_compile, _norm_rel, data
from uranium import ckpt

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.cpp, pytest.mark.gpu]
assert data

BASE = {"URANIUM_TRAIN_COMPILE": "default", "URANIUM_TRAIN_PAD_ENTITIES": "32", "URANIUM_TRAIN_GRAPH": "on", "URANIUM_FEED_HOST": "on",
        "URANIUM_TRAIN_EMA_GROUP": "16", "URANIUM_TRAIN_WGRAD_BATCH": "on", "URANIUM_BELIEF_SELECT": "on", "URANIUM_TRAIN_COMPILE_ENCODER": "on",
        "URANIUM_ENTITY_ATTN": "fused", "URANIUM_BELIEF_LOOP": "fused", "URANIUM_BELIEF_TC": "on"}
NEW = {"URANIUM_TRAIN_STATE_FORWARD": "on", "URANIUM_TRAIN_COMPILE_EMA": "on", "URANIUM_TRAIN_BF16_WEIGHTS": "on",
       "URANIUM_TRAIN_WGRAD_SEGMENTS": "4", "URANIUM_TRAIN_KEEP_LINEAR": "on", "URANIUM_TRAIN_ENTITY_SPLIT": "2",
       "URANIUM_TRAIN_COPY_AHEAD": "on", "URANIUM_ATTN_TC": "on"}
OPT4 = {"URANIUM_TRAIN_BELIEF_BATCH": "4", "URANIUM_DROP_MASK": "fused", "URANIUM_FEED_MAP": "fused", "URANIUM_TRAIN_MAP_SUMMARY": "host",
        "URANIUM_TRAIN_POS_GATHER": "on", "URANIUM_STEM_PAD": "on", "URANIUM_TRAIN_EMA_SPAN": "4", "URANIUM_TRAIN_TERMS_ONCE": "on",
        "URANIUM_TRAIN_WRITE_ROWS": "on", "URANIUM_TRAIN_WGRAD_SEGMENTS": "16"}
OPT3 = dict(NEW)
NEW.update(OPT4)
OFF = {"URANIUM_DROP_MASK": "torch", "URANIUM_FEED_MAP": "torch", "URANIUM_TRAIN_MAP_SUMMARY": "device"}
BF16_ONLY = ("URANIUM_TRAIN_BF16_WEIGHTS", "URANIUM_ATTN_TC")
LOG = ("grad_norm", "wm", "belief", "recon", "bc", "imagine", "critic")
AUTOCAST = torch.autocast


def _fp32_autocast(*a, **k):
    return AUTOCAST(*a, **{**k, "enabled": False})


def _switches(monkeypatch, on: bool, fp32: bool = False) -> None:
    from uranium.kernels import attention, belief
    from uranium.model import encoder

    if not torch.cuda.is_available() or torch.version.hip or importlib.util.find_spec("triton") is None:
        pytest.skip("CUDA training host with Triton")
    for k, v in BASE.items():
        monkeypatch.setenv(k, v)
    for k, v in NEW.items():
        monkeypatch.setenv(k, v if on and not (fp32 and k in BF16_ONLY) else OFF.get(k, "off"))
    monkeypatch.setitem(stage1_kit.TINY["entity"], "d_model", 64)
    assert stage2_kit.TINY["entity"]["d_model"] == 64
    monkeypatch.setitem(stage1_kit.TINY["entity"], "dropout", 0.0)
    for k, v in {"d": belief.WIDTH, "heads": belief.HEADS}.items():
        monkeypatch.setitem(stage1_kit.BELIEF, k, v)
    assert stage2_kit.BELIEF is stage1_kit.BELIEF
    monkeypatch.setattr(encoder, "SPLIT_WIDTH", 2)
    monkeypatch.setitem(attention._TC, "on", False)
    monkeypatch.setitem(belief._TC, "on", False)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch, "autocast", _fp32_autocast if fp32 else AUTOCAST)
    _fresh_compile(monkeypatch)


def _trainer(data, stage: int, terms: int = 0):
    kw = dict(device="cuda", epochs=8, grad_terms_every=terms, belief_mix=0.5, g_grad_cut=16, mem_grad_clip=0.001, steps=96)
    from uranium.kernels import belief
    from uranium.kernels.attention import tc_on

    tr = stage1_kit.make(data, **kw) if stage == 1 else stage2_kit.make(data, **kw)
    assert tc_on() is (os.environ["URANIUM_ATTN_TC"] == "on") and belief.tc_on() is (os.environ.get(belief.BELIEF_TC) == "on")
    assert belief.check(tr.model.belief, tr.device) == "fused"
    return tr


def _check_split(tr, on: bool) -> None:
    from uranium.model import seggraph

    r = seggraph._RUNNERS.get(tr.model)
    if r is not None and r.entries:
        assert any("split" in e.inputs() for e in r.entries.values()) is (on and "URANIUM_TRAIN_ENTITY_SPLIT" in NEW)


def _snapshot(tr) -> dict:
    return {"model": {k: v.detach().cpu().clone() for k, v in tr.model.state_dict().items()}, "opt": copy.deepcopy(tr.opt.state_dict()),
            "state": tuple(t.detach().clone() for t in tr.state), "rng": ckpt.rng_state(), "drop": tr.drop_gen.get_state(), "step": tr.step}


def _restore(tr, s: dict) -> None:
    assert tr.step == s["step"] and torch.equal(tr.drop_gen.get_state(), s["drop"])
    tr.model.load_state_dict(s["model"])
    tr.opt.load_state_dict(copy.deepcopy(s["opt"]))
    tr.state = tuple(t.clone() for t in s["state"])
    ckpt.set_rng_state(s["rng"])


def _flat(x, at: str = "") -> dict:
    if isinstance(x, dict):
        return {k: v for n, y in x.items() for k, v in _flat(y, f"{at}.{n}").items()}
    if isinstance(x, (list, tuple)):
        return {k: v for n, y in enumerate(x) for k, v in _flat(y, f"{at}.{n}").items()}
    return {at: x}


def _changed(got: dict, want: dict) -> list:
    a, b = _flat(got), _flat(want)
    assert a.keys() == b.keys()
    same = lambda x, y: torch.equal(x.cpu(), y.cpu()) if torch.is_tensor(y) else bool((x == y).all()) if hasattr(y, "dtype") else x == y
    return [k for k in b if not same(a[k], b[k])]


def _assert_same_state(got: dict, want: dict) -> None:
    b = _flat(want)
    assert any(k.startswith(".model.wm.ema.") for k in b) and any(k.startswith(".rng.cuda.") for k in b) and any(k.endswith(".exp_avg") for k in b)
    assert not _changed(got, want)


def _follow(tr, until: int, lead: dict | None = None) -> dict:
    from uranium.model import seggraph

    out = {"before": [], "grads": [], "graph": [], "after": [], "losses": [], "ends": []}
    step = tr.opt.step

    def keep(*a, **k):
        r = seggraph._RUNNERS.get(tr.model)
        named = {n: p for n, p in tr.model.named_parameters() if p.grad is not None}
        out["graph"].append(r is not None and r.captures > 0)
        out["grads"].append({n: p.grad.float().cpu().clone() for n, p in named.items()})
        if lead is not None:
            want = lead["grads"][len(out["grads"]) - 1]
            assert named.keys() == want.keys()
            with torch.no_grad():
                for n, p in named.items():
                    p.grad.copy_(want[n])
        return step(*a, **k)

    tr.opt.step = keep
    try:
        while tr.step < until:
            if lead is None:
                out["before"].append(_snapshot(tr))
            else:
                _restore(tr, lead["before"][tr.step])
            assert tr.train()
            out["losses"].append(tr.last["loss"])
            out["ends"].append({"state": tuple(t.detach().cpu().clone() for t in tr.state), "rng": ckpt.rng_state(),
                                "log": {k: tr.last[k] for k in LOG if k in tr.last}})
            out["after"].append({k: v.detach().cpu().clone() for k, v in tr.model.state_dict().items()})
    finally:
        tr.opt.step = step
    return out


def _run(data, monkeypatch, stage: int, terms: int, on: bool, fp32: bool = False, lead: dict | None = None) -> dict:
    _switches(monkeypatch, on, fp32)
    tr = _trainer(data, stage, terms)
    try:
        out = _follow(tr, 3, lead)
        _check_split(tr, on)
        return out
    finally:
        tr.close()


def _assert_ends(got: list, want: list, state: float, log: float) -> None:
    for a, b in zip(got, want, strict=True):
        assert a["log"]["grad_norm"] == pytest.approx(b["log"]["grad_norm"], rel=state)
        assert {k: v for k, v in a["log"].items() if k != "grad_norm"} == pytest.approx({k: v for k, v in b["log"].items() if k != "grad_norm"}, rel=log)
        for x, y in zip(a["state"][:-1], b["state"][:-1]):
            assert float((x - y).norm()) <= state * float(y.norm())
        assert torch.equal(a["state"][-1], b["state"][-1])
        assert not _changed({k: a["rng"][k] for k in ("torch", "cuda")}, {k: b["rng"][k] for k in ("torch", "cuda")})


def _gap(a: dict, b: dict) -> tuple:
    top = max(((float((a[k] - v).norm()) / max(float(v.norm()), 1e-12), k) for k, v in b.items()))
    return round(_norm_rel(a, b), 5), round(top[0], 4), top[1]


@pytest.mark.parametrize("stage,terms", [(1, 0), (1, 3), (2, 0)])
def test_all_switches_match_all_off_gpu_032_r19_032_r8(data, monkeypatch, stage, terms):
    off = _run(data, monkeypatch, stage, terms, False)
    assert stage == 1 or {"bc", "imagine"} <= off["ends"][0]["log"].keys()
    full = _run(data, monkeypatch, stage, terms, False, fp32=True, lead=off)
    got = _run(data, monkeypatch, stage, terms, True, lead=off)
    assert got["graph"] == [True] * 3 and sum(off["graph"]) >= (1 if terms else 2)
    assert got["losses"] == pytest.approx(off["losses"], rel=2e-3)
    _assert_ends(got["ends"], off["ends"], 3e-2, 2e-3)
    for u, (a, b, ref) in enumerate(zip(got["grads"], off["grads"], full["grads"]), 1):
        print(f"[same weights] stage {stage} terms {terms} update {u}: on-off {_gap(a, b)} on-fp32 {_gap(a, ref)} off-fp32 {_gap(b, ref)}")
        assert_grads_close(a, b, 3e-2, 0.1)
        assert _norm_rel(a, ref) <= 1.2 * _norm_rel(b, ref)
    for u, (a, b) in enumerate(zip(got["after"], off["after"]), 1):
        assert a.keys() == b.keys()
        bad = {k: float((a[k].double() - v.double()).norm()) / max(float(v.double().norm()), 1e-12) for k, v in b.items() if not torch.equal(a[k], v)}
        print(f"[same step] stage {stage} terms {terms} update {u}: {len(bad)} of {len(b)} tensors differ, worst {max(bad.items(), key=lambda x: x[1], default=None)}")
        assert all(x <= 1e-5 for x in bad.values()), {k: x for k, x in bad.items() if x > 1e-5}
    del got, full
    live = _run(data, monkeypatch, stage, terms, True)
    for u, (a, b) in enumerate(zip(live["grads"], off["grads"]), 1):
        print(f"[own weights] stage {stage} terms {terms} update {u}: on-off {_gap(a, b)}")
    assert live["graph"] == [True] * 3
    assert live["losses"] == pytest.approx(off["losses"], rel=2e-3)


def _run_opt4(data, monkeypatch, on: bool, lead: dict | None = None) -> tuple:
    _switches(monkeypatch, True)
    monkeypatch.setitem(stage1_kit.TINY["entity"], "dropout", 0.1)
    for k, v in OPT4.items():
        monkeypatch.setenv(k, v if on else OPT3.get(k, OFF.get(k, "off")))
    tr = _trainer(data, 1, 3)
    logs = []
    train = tr.train
    monkeypatch.setattr(tr, "train", lambda: train() and (logs.append(dict(tr.last)) or True))
    try:
        return _follow(tr, 3, lead), logs
    finally:
        tr.close()


def test_batched_belief_with_the_torch_loop_captures_later_shapes_gpu_032_r19(data, monkeypatch):
    from uranium.kernels import belief
    from uranium.model import seggraph

    _switches(monkeypatch, True)
    monkeypatch.setenv(belief.BELIEF_LOOP, "torch")
    monkeypatch.setenv(belief.BELIEF_TC, "off")
    monkeypatch.setenv("URANIUM_TRAIN_BELIEF_BATCH", "4")
    order, draw, capture = [], seggraph.SegmentGraphs._bel_draw, seggraph.SegmentGraphs._capture_state
    dropped = []

    def drawn(self, *args):
        draw(self, *args)
        order.append("draw")
        if tr.step == 2 and not dropped:
            dropped.append(len(self.entries))
            self.entries.clear()

    monkeypatch.setattr(seggraph.SegmentGraphs, "_bel_draw", drawn)
    monkeypatch.setattr(seggraph.SegmentGraphs, "_capture_state", lambda self, *args: order.append("capture") or capture(self, *args))
    tr = stage1_kit.make(data, device="cuda", epochs=8, belief_mix=0.5, g_grad_cut=16, mem_grad_clip=0.001, steps=96)
    try:
        while tr.step < 3:
            order.append(f"update {tr.step}")
            assert tr.train()
    finally:
        tr.close()
    last = order[order.index("update 2"):]
    assert dropped and "capture" in last[last.index("draw"):]


def test_first_term_check_after_the_graphs_keeps_later_captures_gpu_035_r5_032_r19(data, monkeypatch):
    from dataclasses import replace

    from uranium.model import seggraph

    _switches(monkeypatch, True)
    tr = _trainer(data, 1, 0)
    try:
        while tr.step < 2:
            assert tr.train() and "grad_terms" not in tr.last
        r = seggraph.current(tr.model)
        assert r is not None and r.captures > 0
        tr.cfg = replace(tr.cfg, grad_terms_every=3)
        assert tr.train() and "grad_terms" in tr.last
        assert seggraph.current(tr.model) is r
        r.entries.clear()
        before = r.captures
        while tr.step < 5:
            assert tr.train()
        assert seggraph.current(tr.model) is r and r.captures > before
    finally:
        tr.close()


def test_opt4_switches_match_opt3_switches_gpu_032_r19(data, monkeypatch):
    base, old = _run_opt4(data, monkeypatch, False)
    got, new = _run_opt4(data, monkeypatch, True, base)
    assert got["losses"] == pytest.approx(base["losses"], rel=5e-4)
    _assert_ends(got["ends"], base["ends"], 1e-2, 1e-3)
    for u, (a, b) in enumerate(zip(got["grads"], base["grads"]), 1):
        print(f"[opt4 on-off] update {u}: {_gap(a, b)}")
        assert_grads_close(a, b, 1e-2, 0.1)
    terms = [(a["grad_terms"], b["grad_terms"]) for a, b in zip(new, old) if "grad_terms" in b]
    assert len(terms) == 2
    for a, b in terms:
        print({k: (round(a[k], 5), round(b[k], 5)) for k in b})
        assert a == pytest.approx(b, rel=2e-2)


def test_all_switches_match_all_off_fp32_gpu_032_r19(data, monkeypatch):
    off = _run(data, monkeypatch, 1, 0, False, fp32=True)
    got = _run(data, monkeypatch, 1, 0, True, fp32=True)
    assert got["graph"] == [True] * 3
    for u, (a, b) in enumerate(zip(got["grads"], off["grads"]), 1):
        print(f"[fp32 own weights] stage 1 update {u}: {_norm_rel(a, b)}")
        assert_grads_close(a, b, 1e-3, 1e-3 if u < 3 else 1e-2)
    assert got["losses"] == pytest.approx(off["losses"], rel=1e-3)
    _assert_ends(got["ends"], off["ends"], 1e-3, 1e-3)


def test_all_switches_match_all_off_fp32_stage2_gpu_032_r19(data, monkeypatch):
    off = _run(data, monkeypatch, 2, 0, False, fp32=True)
    got = _run(data, monkeypatch, 2, 0, True, fp32=True, lead=off)
    assert got["graph"] == [True] * 3
    for u, (a, b) in enumerate(zip(got["grads"], off["grads"]), 1):
        print(f"[fp32 same weights] stage 2 update {u}: {_gap(a, b)} {_norm_rel(a, b)}")
        assert_grads_close(a, b, 1e-5, 1e-4)
    assert got["losses"] == pytest.approx(off["losses"], rel=1e-5)
    _assert_ends(got["ends"], off["ends"], 1e-5, 1e-5)
    del got
    own = _run(data, monkeypatch, 2, 0, True, fp32=True)
    gaps = [_norm_rel(a, b) for a, b in zip(own["grads"], off["grads"])]
    print(f"[fp32 own weights] stage 2: {gaps}")
    assert own["graph"] == [True] * 3 and max(gaps[:2]) <= 1e-4
    assert own["losses"] == pytest.approx(off["losses"], rel=1e-3)


def _saved(data, d, monkeypatch, fp32: bool) -> tuple:
    _switches(monkeypatch, True, fp32)
    tr = _trainer(data, 1)
    try:
        head = _follow(tr, 2)
        d.mkdir()
        tr.save(d)
        at = _snapshot(tr)
        tail = _follow(tr, 5)
        _check_split(tr, True)
    finally:
        tr.close()
    return at, {**tail, "before": head["before"] + tail["before"]}


def _resumed(data, d, monkeypatch, at: dict, on: bool, fp32: bool, lead: dict | None = None) -> dict:
    _switches(monkeypatch, on, fp32)
    tr = _trainer(data, 1)
    try:
        tr.load(d)
        _assert_same_state(_snapshot(tr), at)
        out = _follow(tr, 5, lead)
        _check_split(tr, on)
    finally:
        tr.close()
    assert out["graph"] == [on, True, True]
    return out


def test_all_switches_resume_continues_the_run_gpu_032_ac25_041_r40(data, tmp_path, monkeypatch):
    at, want = _saved(data, tmp_path / "ckpt", monkeypatch, False)
    got = _resumed(data, tmp_path / "ckpt", monkeypatch, at, True, False)
    for u, (x, y) in enumerate(zip(got["grads"], want["grads"]), 3):
        print(f"[resume on] update {u}: {_norm_rel(x, y)}")
        assert_grads_close(x, y, 1e-6, 1e-6)
    assert got["losses"] == pytest.approx(want["losses"], rel=1e-6)
    _assert_ends(got["ends"], want["ends"], 1e-6, 1e-6)


def test_all_switches_resume_with_switches_off_gpu_032_ac25_041_r40(data, tmp_path, monkeypatch):
    at, want = _saved(data, tmp_path / "ckpt", monkeypatch, False)
    got = _resumed(data, tmp_path / "ckpt", monkeypatch, at, False, False, want)
    for u, (x, y) in enumerate(zip(got["grads"], want["grads"]), 3):
        print(f"[resume off, same weights] update {u}: {_gap(x, y)}")
        assert_grads_close(x, y, 3e-2, 0.1)
    own = _resumed(data, tmp_path / "ckpt", monkeypatch, at, False, False)
    for u, (x, y) in enumerate(zip(own["grads"], want["grads"]), 3):
        print(f"[resume off, own weights] update {u}: {_gap(x, y)}")
    assert own["losses"] == pytest.approx(want["losses"], rel=2e-3)


def test_all_switches_resume_with_switches_off_fp32_gpu_032_ac25_041_r40(data, tmp_path, monkeypatch):
    at, want = _saved(data, tmp_path / "ckpt", monkeypatch, True)
    got = _resumed(data, tmp_path / "ckpt", monkeypatch, at, False, True)
    gaps = [_norm_rel(x, y) for x, y in zip(got["grads"], want["grads"])]
    print(f"[resume off, fp32 own weights] {gaps}")
    assert max(gaps) <= 1e-3
    assert got["losses"] == pytest.approx(want["losses"], rel=2e-3)
