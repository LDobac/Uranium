import ast
import inspect
from types import SimpleNamespace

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
    from uranium.model import seggraph

    c = SimpleNamespace(calls=[], held=[12 * GIB], after=11 * GIB)

    def empty():
        c.calls.append(seggraph.graphs_made())
        c.held.append(c.after)

    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: c.held[-1])
    return c


@pytest.mark.parametrize("mode", [None, "off", "on"])
@pytest.mark.parametrize("made", [0, 1, 3])
def test_trim_runs_once_only_after_new_graphs_032_r19(monkeypatch, card, mode, made):
    from uranium.model import seggraph

    monkeypatch.delenv(seggraph.GRAPH_TRIM, raising=False)
    if mode is not None:
        monkeypatch.setenv(seggraph.GRAPH_TRIM, mode)
    before = seggraph.graphs_made()
    for _ in range(made):
        seggraph._count_graph()
    got = seggraph.trim(torch.device("cuda"), before)
    if mode != "on" or not made:
        assert got is None and not card.calls and len(card.held) == 1
        return
    assert len(card.calls) == 1 and got.pop("s") >= 0
    assert got == {"graphs": made, "reserved_before_gib": 12.0, "reserved_after_gib": 11.0}


def test_unknown_trim_value_is_an_error_032_r19(monkeypatch):
    from uranium.model import seggraph

    monkeypatch.setenv(seggraph.GRAPH_TRIM, "yes")
    with pytest.raises(ValueError):
        seggraph.graph_trim()


def test_every_graph_creation_is_counted_once_032_r19():
    from uranium.model import seggraph

    found = {}
    for f in ast.walk(ast.parse(inspect.getsource(seggraph))):
        if isinstance(f, ast.FunctionDef):
            called = [ast.unparse(c.func) for c in ast.walk(f) if isinstance(c, ast.Call)]
            if "torch.cuda.CUDAGraph" in called:
                found[f.name] = called.count("torch.cuda.CUDAGraph"), called.count("_count_graph")
    assert found == dict.fromkeys(("_capture_state", "_capture_forward", "_capture_backward", "_flush"), (1, 1))


def _run(data, monkeypatch, mode: str, graphs: dict, until: int, terms: int, load=None, save=None):
    from uranium.model import seggraph, stage1

    monkeypatch.setenv(seggraph.GRAPH_TRIM, mode)
    real, rows = stage1.window_forward, []
    tr = make(data, grad_terms_every=terms)

    def forward(*a, **k):
        for _ in range(graphs.get(tr.step + 1, 0)):
            seggraph._count_graph()
        return real(*a, **k)

    monkeypatch.setattr(stage1, "window_forward", forward)
    try:
        if load is not None:
            tr.load(load)
        while tr.step < until:
            assert tr.train()
            rows.append(dict(tr.last))
            if save is not None and tr.step == save[0]:
                save[1].mkdir()
                tr.save(save[1])
        return rows, list(tr.counters["loss"]), digest(tr), torch.get_rng_state()
    finally:
        tr.close()
        monkeypatch.setattr(stage1, "window_forward", real)


def test_trainer_trims_first_check_and_resumed_updates_and_keeps_values_032_r19_041_r40(data, monkeypatch, card, tmp_path):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")
    graphs = {1: 3, 3: 2}
    off = _run(data, monkeypatch, "off", graphs, 4, 3)
    assert not card.calls and not any("graph_trim" in r for r in off[0])
    on = _run(data, monkeypatch, "on", graphs, 4, 3, save=(2, tmp_path / "ck"))
    assert [r["update"] for r in on[0] if "graph_trim" in r] == [1, 3] and len(card.calls) == 2
    assert [r["graph_trim"]["graphs"] for r in on[0] if "graph_trim" in r] == [3, 2]
    assert "grad_terms" in on[0][2] and "grad_terms" not in on[0][1]
    assert on[1:3] == off[1:3] and torch.equal(on[3], off[3])
    assert {k for r in on[0] for k in r} - {k for r in off[0] for k in r} == {"graph_trim"}
    back = _run(data, monkeypatch, "on", {3: 5, 4: 0}, 4, 3, load=tmp_path / "ck")
    assert [r.get("graph_trim", {}).get("graphs") for r in back[0]] == [5, None]
    assert back[2] == off[2]


def test_trim_is_off_by_default_and_recorded_off_without_graphs_032_r19_060_r1(monkeypatch):
    from uranium import device
    from uranium.model import seggraph, stage1

    for fill in (train.train_defaults, train.stage1_defaults, train.stage2_defaults):
        env: dict = {}
        fill(env)
        assert env and seggraph.GRAPH_TRIM not in env
    assert seggraph.GRAPH_TRIM in device.IMPL_SWITCHES and all(seggraph.GRAPH_TRIM not in v for v in device.IMPL_DEFAULTS.values())
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv(seggraph.GRAPH_TRIM, "on")
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", "off")
    for graph, said in (("on", None), ("manual", "off"), ("off", "off")):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
        assert train.opt4_applied(torch.device("cuda"), 4, 0.5).get(seggraph.GRAPH_TRIM) == said
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    assert train.opt4_applied(torch.device("cpu"), 4, 0.5)[seggraph.GRAPH_TRIM] == "off"


@pytest.mark.gpu
def test_trim_after_real_captures_keeps_values_gpu_032_r19_041_r40(data, monkeypatch, tmp_path):
    from test_train_all_switches import _switches
    from uranium.model import seggraph

    _switches(monkeypatch, True)
    monkeypatch.setenv("URANIUM_TRAIN_TERMS_ONCE", "off")
    monkeypatch.setenv("URANIUM_TRAIN_WGRAD_SEGMENTS", "4")
    kw = dict(device="cuda", epochs=8, grad_terms_every=3, belief_mix=0.5, g_grad_cut=16, mem_grad_clip=0.001, steps=96)
    out, new, freed = {}, [], []
    graph, empty = torch.cuda.CUDAGraph, torch.cuda.empty_cache
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda *a, **k: new.append(1) or graph(*a, **k))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append(1) or empty())
    for mode in ("off", "on", "resume"):
        monkeypatch.setenv(seggraph.GRAPH_TRIM, "off" if mode == "off" else "on")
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
        assert all(n == 0 for n, m in zip(calls, made) if m == 0)
        assert mode != "on" or 0 in made
        want = [None if mode == "off" or not n else n for n in made]
        assert [r["graph_trim"]["graphs"] if "graph_trim" in r else None for r in rows] == want
        assert all(r["graph_trim"]["reserved_after_gib"] <= r["graph_trim"]["reserved_before_gib"] for r in rows if "graph_trim" in r)
    for a, b in ((out["on"], out["off"]), (out["resume"], out["on"][4:])):
        assert [r["loss"] for r in a] == pytest.approx([r["loss"] for r in b], rel=2e-3)
    assert out["on"][1]["grad_norm"] == pytest.approx(out["off"][1]["grad_norm"], rel=3e-2)
