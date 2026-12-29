import ast
import gc
import inspect
import weakref
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import test_train_stage1 as stage1_kit
from test_train_stage1 import data, digest, make
from uranium import train

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cpp
assert data
GIB = 2**30


@pytest.fixture
def card(monkeypatch):
    from uranium.model import widths

    c = SimpleNamespace(calls=[], reserved=12 * GIB, used=8 * GIB)

    def collect():
        c.calls.append("gc")
        c.used = 7 * GIB
        return gc.collect()

    def empty():
        c.calls.append("empty")
        c.reserved = 11 * GIB

    monkeypatch.setattr(widths, "gc", SimpleNamespace(collect=collect))
    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: c.reserved)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: c.used)
    return c


@pytest.mark.parametrize("mode", [None, "off", "on"])
@pytest.mark.parametrize("made,spans", [(0, []), (1, []), (3, []), (0, [{"new": []}]), (2, [{"new": []}])])
def test_trim_runs_once_only_after_new_graphs_or_widths_032_r19(monkeypatch, card, mode, made, spans):
    from uranium.model import seggraph, widths

    monkeypatch.delenv(widths.GRAPH_TRIM, raising=False)
    if mode is not None:
        monkeypatch.setenv(widths.GRAPH_TRIM, mode)
    before = seggraph.graphs_made()
    for _ in range(made):
        seggraph._count_graph()
    got = seggraph.trim(torch.device("cuda"), before, spans)
    if mode != "on" or not (made or spans):
        assert got is None and not card.calls
        return
    assert card.calls == ["gc", "empty"] and got["s"] >= got["gc_s"] >= 0
    assert {k: v for k, v in got.items() if k not in ("s", "gc_s")} == {
        "graphs": made, "spans": spans, "alloc_before_gib": 8.0, "alloc_after_gib": 7.0, "reserved_before_gib": 12.0, "reserved_after_gib": 11.0}


def test_unknown_trim_value_is_an_error_032_r19(monkeypatch):
    from uranium.model import widths

    monkeypatch.setenv(widths.GRAPH_TRIM, "yes")
    with pytest.raises(ValueError):
        widths.graph_trim()


def test_new_widths_collect_once_per_span_and_never_again_032_r19(card):
    from uranium.model.widths import NewWidths

    w, ran = NewWidths(), []
    front, rows, out = w.watch((lambda enc, obs: ran.append("front"), lambda enc, e_in, obs, fused: ran.append("rows"), "out"))
    obs = lambda n, k: SimpleNamespace(entity_mask=torch.zeros(n, k))
    assert out == "out"
    front(None, obs(64, 128))
    rows(None, torch.zeros(32, 96, 2), None, False)
    rows(None, torch.zeros(32, 128, 2), None, False)
    assert not card.calls
    w.settle(torch.device("cuda"))
    assert card.calls == ["gc"]
    span, = w.take()
    assert [(x["part"], x["rows"], x["width"]) for x in span["new"]] == [("front", 64, 128), ("rows", 32, 96), ("rows", 32, 128)]
    assert (span["alloc_before_gib"], span["alloc_after_gib"]) == (8.0, 7.0) and span["gc_s"] >= 0 and all(x["s"] >= 0 for x in span["new"])
    front(None, obs(64, 128))
    rows(None, torch.zeros(32, 96, 2), None, False)
    w.settle(torch.device("cuda"))
    assert card.calls == ["gc"] and not w.take() and len(ran) == 5
    rows(None, torch.zeros(16, 96, 2), None, False)
    w.settle(torch.device("cuda"))
    assert card.calls == ["gc"] * 2 and [(x["rows"], x["width"]) for x in w.take()[0]["new"]] == [(16, 96)]


def test_failed_first_width_stays_new_032_r19(card):
    from uranium.model.widths import NewWidths

    w = NewWidths()

    def broken(enc, obs):
        raise RuntimeError("no kernel")

    with pytest.raises(RuntimeError):
        w.watch((broken, None, None))[0](None, SimpleNamespace(entity_mask=torch.zeros(4, 64)))
    assert not w.seen and not w.fresh


def test_every_graph_creation_is_counted_once_032_r19():
    from uranium.model import seggraph

    found = {}
    for f in ast.walk(ast.parse(inspect.getsource(seggraph))):
        if isinstance(f, ast.FunctionDef):
            called = [ast.unparse(c.func) for c in ast.walk(f) if isinstance(c, ast.Call)]
            if "torch.cuda.CUDAGraph" in called:
                found[f.name] = called.count("torch.cuda.CUDAGraph"), called.count("_count_graph")
    assert found == dict.fromkeys(("_capture_state", "_capture_forward", "_capture_backward", "_flush"), (1, 1))


def _run(data, monkeypatch, mode: str, graphs: dict, until: int, terms: int, load=None, save=None, wide=None):
    from uranium.model import seggraph, stage1, widths

    monkeypatch.setenv(widths.GRAPH_TRIM, mode)
    real, targets, rows, grads, shapes = stage1.window_forward, stage1.ema_targets, [], [], []
    tr = make(data, grad_terms_every=terms)
    assert not tr.model.wm.ema.widths.seen

    def forward(*a, **k):
        for _ in range(graphs.get(tr.step + 1, 0)):
            seggraph._count_graph()
        return real(*a, **k)

    def on_card(wm, win, length, seg):
        n_of = lambda s0, s1: np.maximum(np.asarray(win.n_of(s0, s1)), wide[tr.step + 1])
        return targets(wm, replace(win, first=SimpleNamespace(is_cuda=True, device=win.first.device), n_of=n_of), length, seg)

    def seen(part, fn):
        def run(enc, x, *a):
            if part != "ema_out":
                shapes.append((tr.step + 1, part[4:], *(x.entity_mask if part == "ema_front" else x).shape[:2]))
            return fn(enc, x, *a)
        return run

    monkeypatch.setattr(stage1, "window_forward", forward)
    if wide is not None:
        monkeypatch.setattr(stage1, "ema_targets", on_card)
        monkeypatch.setattr(stage1, "ema_compiled", seen)
    try:
        if load is not None:
            tr.load(load)
            assert not tr.model.wm.ema.widths.seen
        while tr.step < until:
            assert tr.train()
            rows.append(dict(tr.last))
            grads.append({k: p.grad.clone() for k, p in tr.model.named_parameters() if p.grad is not None})
            if save is not None and tr.step == save[0]:
                save[1].mkdir()
                tr.save(save[1])
        ema = {k: v.clone() for k, v in tr.model.wm.ema.state_dict().items()}
        return SimpleNamespace(rows=rows, loss=list(tr.counters["loss"]), digest=digest(tr), rng=torch.get_rng_state(), grads=grads, ema=ema, shapes=shapes)
    finally:
        tr.close()
        monkeypatch.setattr(stage1, "window_forward", real)
        monkeypatch.setattr(stage1, "ema_targets", targets)


def _same(a, b, skip: int = 0):
    assert a.digest == b.digest and torch.equal(a.rng, b.rng)
    assert [r["loss"] for r in a.rows] == [r["loss"] for r in b.rows[skip:]] and [r["grad_norm"] for r in a.rows] == [r["grad_norm"] for r in b.rows[skip:]]
    for x, y in [(a.ema, b.ema), *zip(a.grads, b.grads[skip:], strict=True)]:
        assert x and x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)


def test_trainer_trims_first_check_and_resumed_updates_and_keeps_values_032_r19_041_r40(data, monkeypatch, card, tmp_path):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")
    graphs = {1: 3, 3: 2}
    off = _run(data, monkeypatch, "off", graphs, 4, 3)
    assert not card.calls and not any("graph_trim" in r for r in off.rows)
    on = _run(data, monkeypatch, "on", graphs, 4, 3, save=(2, tmp_path / "ck"))
    assert [r["update"] for r in on.rows if "graph_trim" in r] == [1, 3] and card.calls == ["gc", "empty"] * 2
    assert [(r["graph_trim"]["graphs"], r["graph_trim"]["spans"]) for r in on.rows if "graph_trim" in r] == [(3, []), (2, [])]
    assert "grad_terms" in on.rows[2] and "grad_terms" not in on.rows[1]
    _same(on, off)
    assert {k for r in on.rows for k in r} - {k for r in off.rows for k in r} == {"graph_trim"}
    back = _run(data, monkeypatch, "on", {3: 5, 4: 0}, 4, 3, load=tmp_path / "ck")
    assert [r.get("graph_trim", {}).get("graphs") for r in back.rows] == [5, None]
    _same(back, off, 2)


@pytest.mark.parametrize("span", ["off", "4"])
def test_new_ema_widths_are_collected_logged_and_forgotten_on_resume_032_r19_041_r40(data, monkeypatch, card, tmp_path, span):
    from uranium.model import encoder, stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")
    monkeypatch.setenv(stage1.EMA_GROUP, "16")
    monkeypatch.setenv(encoder.EMA_SPAN, span)
    monkeypatch.setenv("URANIUM_TRAIN_PAD_ENTITIES", "64")
    wide = {1: 1, 2: 1, 3: 64, 4: 1, 5: 64}
    off = _run(data, monkeypatch, "off", {}, 5, 0, wide=wide)
    assert not card.calls and not any({"graph_trim", "end_alloc_gib"} & r.keys() for r in off.rows)
    on = _run(data, monkeypatch, "on", {}, 5, 0, save=(2, tmp_path / "ck"), wide=wide)
    _same(on, off)
    calls, card.calls = card.calls, []
    back = _run(data, monkeypatch, "on", {}, 5, 0, load=tmp_path / "ck", wide=wide)
    _same(back, off, 2)
    for got, ran in ((on, calls), (back, card.calls)):
        first = {}
        for step, *shape in got.shapes:
            first.setdefault(tuple(shape), step)
        logged = {(x["part"], x["rows"], x["width"]): r["update"] for r in got.rows for s in r.get("graph_trim", {}).get("spans", ()) for x in s["new"]}
        assert logged == first
        trims = [r["graph_trim"] for r in got.rows if "graph_trim" in r]
        assert ran == [c for t in trims for c in ["gc"] * len(t["spans"]) + ["gc", "empty"]] and all(t["spans"] and t["graphs"] == 0 for t in trims)
    new = [r["update"] for r in on.rows if "graph_trim" in r]
    assert new[0] == 1 and 3 in new and 5 not in new
    assert [r["update"] for r in back.rows if "graph_trim" in r][0] == 3 and any(s[1:] in {x[1:] for x in on.shapes if x[0] < 3} for s in back.shapes if s[0] == 3)


@pytest.mark.parametrize("span", ["off", "2"])
def test_span_tensors_are_gone_when_widths_are_collected_032_r19(data, monkeypatch, span):
    from uranium.model import encoder, stage1, widths

    monkeypatch.setenv(widths.GRAPH_TRIM, "on")
    monkeypatch.setenv(stage1.EMA_GROUP, "16")
    monkeypatch.setenv(encoder.EMA_SPAN, span)
    monkeypatch.setenv("URANIUM_TRAIN_PAD_ENTITIES", "64")
    refs, left, events, shapes = [], [], [], set()

    def tangled(part, fn):
        def run(enc, x, *a):
            obs = x if part == "ema_front" else a[0] if part == "ema_rows" else None
            if obs is not None:
                refs.append(weakref.ref(obs.entity_cont))
                key = (part, *obs.entity_mask.shape)
                if key not in shapes:
                    shapes.add(key)
                    events[-1] = "new"
                loop = [obs]
                loop.append(loop)
            return fn(enc, x, *a)
        return run

    def collect(device):
        before = sum(r() is not None for r in refs)
        gc.collect()
        events.append("collect")
        left.append((before, sum(r() is not None for r in refs)))
        return {}

    tr = make(data, lanes=4)
    try:
        win = tr._window()
        monkeypatch.setattr(stage1, "ema_compiled", tangled)
        monkeypatch.setattr(widths, "collect", collect)
        name = "grouped" if span == "off" else "spanned"
        whole = getattr(tr.model.wm.ema, name)
        monkeypatch.setattr(tr.model.wm.ema, name, lambda *a: events.append("old") or whole(*a))
        n_of = lambda s0, s1: np.maximum(np.asarray(win.n_of(s0, s1)), 64 if s0 >= 32 else 1)
        gc.disable()
        stage1.ema_targets(tr.model.wm, replace(win, first=SimpleNamespace(is_cuda=True, device=win.first.device), n_of=n_of), win.steps + tr.reach, tr.cfg.segment)
    finally:
        gc.enable()
        tr.close()
    assert left and all(b > 0 and a == 0 for b, a in left)
    assert events.count("new") >= 2 and all((after == "collect") is (now == "new") for now, after in zip(events, events[1:] + [""]))


def test_trim_is_off_by_default_and_recorded_off_without_graphs_or_ema_compile_032_r19_060_r1(monkeypatch):
    from uranium import device
    from uranium.model import stage1, widths

    for fill in (train.train_defaults, train.stage1_defaults, train.stage2_defaults):
        env: dict = {}
        fill(env)
        assert env and widths.GRAPH_TRIM not in env
    assert widths.GRAPH_TRIM in device.IMPL_SWITCHES and all(widths.GRAPH_TRIM not in v for v in device.IMPL_DEFAULTS.values())
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv(widths.GRAPH_TRIM, "on")
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", "off")
    for graph, said in (("on", None), ("manual", "off"), ("off", "off")):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
        assert train.opt4_applied(torch.device("cuda"), 4, 0.5).get(widths.GRAPH_TRIM) == said
    monkeypatch.setattr(train, "partners", lambda *a: {device.TRAIN_COMPILE_EMA: True})
    for value, said in (("on", None), ("off", "off")):
        monkeypatch.setenv(device.TRAIN_COMPILE_EMA, value)
        assert train.opt4_applied(torch.device("cuda"), 4, 0.5).get(widths.GRAPH_TRIM) == said
    monkeypatch.undo()
    monkeypatch.setenv(widths.GRAPH_TRIM, "on")
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    assert train.opt4_applied(torch.device("cpu"), 4, 0.5)[widths.GRAPH_TRIM] == "off"


@pytest.mark.gpu
def test_trim_after_real_captures_keeps_values_gpu_032_r19_041_r40(data, monkeypatch, tmp_path):
    from test_train_all_switches import _switches
    from uranium.model import widths

    _switches(monkeypatch, True)
    monkeypatch.setenv("URANIUM_TRAIN_TERMS_ONCE", "off")
    monkeypatch.setenv("URANIUM_TRAIN_WGRAD_SEGMENTS", "4")
    kw = dict(device="cuda", epochs=8, grad_terms_every=3, belief_mix=0.5, g_grad_cut=16, mem_grad_clip=0.001, steps=96)
    out, new, freed = {}, [], []
    graph, empty = torch.cuda.CUDAGraph, torch.cuda.empty_cache
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda *a, **k: new.append(1) or graph(*a, **k))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append(1) or empty())
    for mode in ("off", "on", "resume"):
        monkeypatch.setenv(widths.GRAPH_TRIM, "off" if mode == "off" else "on")
        tr = stage1_kit.make(data, **kw)
        rows, made, calls = [], [], []
        try:
            if mode == "resume":
                tr.load(tmp_path / "ck")
            while tr.step < 8:
                new.clear()
                freed.clear()
                assert tr.train()
                made.append(len(new))
                calls.append(len(freed))
                rows.append(dict(tr.last))
                if mode == "on" and tr.step == 4:
                    (tmp_path / "ck").mkdir()
                    tr.save(tmp_path / "ck")
        finally:
            tr.close()
        out[mode] = rows
        print(f"[graph trim] {mode} graphs {made} empty_cache calls {calls} trims {[r.get('graph_trim') for r in rows]}")
        checks = [i for i, r in enumerate(rows) if "grad_terms" in r]
        assert made[0] > 0 and checks and (mode != "resume" or checks[0] > 0) and all(made[i] > 0 for i in checks)
        shapes = [len([x for s in r.get("graph_trim", {}).get("spans", ()) for x in s["new"]]) for r in rows]
        assert all(n == 0 for n, m, w in zip(calls, made, shapes) if m == 0 and w == 0)
        assert (shapes[0] > 0) is (mode != "off")
        assert mode != "on" or 0 in made
        want = [None if mode == "off" or not (n or w) else n for n, w in zip(made, shapes)]
        assert [r["graph_trim"]["graphs"] if "graph_trim" in r else None for r in rows] == want
        assert all(r["graph_trim"]["reserved_after_gib"] <= r["graph_trim"]["reserved_before_gib"] for r in rows if "graph_trim" in r)
        assert all(("end_alloc_gib" in r) is (mode != "off") for r in rows)
    for a, b in ((out["on"], out["off"]), (out["resume"], out["on"][4:])):
        assert [r["loss"] for r in a] == pytest.approx([r["loss"] for r in b], rel=2e-3)
    assert out["on"][1]["grad_norm"] == pytest.approx(out["off"][1]["grad_norm"], rel=3e-2)
