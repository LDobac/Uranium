import json
import sys
import threading

import pytest

from test_shard_feed import _write_game, teacher_blob, teacher_busy_raws, teacher_raws
from test_train_stage1 import digest
from test_train_stage1 import make as make1
from test_train_stage2 import _meta_of
from test_train_stage2 import make as make2

pytestmark = pytest.mark.cpp

torch = pytest.importorskip("torch")

TIMES = ("data_s", "update_s")
GATE_S = 60


@pytest.fixture(scope="module")
def data1(tmp_path_factory):
    d = tmp_path_factory.mktemp("prefetch1") / "data"
    for g in range(1, 9):
        _write_game(d, g, crowd=True)
    return d


@pytest.fixture(scope="module")
def data2(tmp_path_factory):
    d = tmp_path_factory.mktemp("prefetch2") / "data"
    for g in range(1, 17):
        kw = _meta_of(g)
        if g in (5, 11):
            kw["teacher_col"] = teacher_blob(teacher_raws())
        if g == 7:
            kw["teacher_col"] = teacher_blob(teacher_busy_raws(), repeats=(19,))
        if g == 9:
            kw["sel"] = (999,)
        _write_game(d, g, crowd=True, **kw)
    return d


def _mode(monkeypatch, on: bool) -> None:
    from uranium import train

    monkeypatch.setenv(train.PREFETCH, "on" if on else "off")


def _spy(monkeypatch) -> list:
    from uranium import train

    used = []
    take = train.Trainer._ahead_window

    def spy(self):
        win = take(self)
        used.append(win is not None)
        return win

    monkeypatch.setattr(train.Trainer, "_ahead_window", spy)
    return used


def _last(tr) -> dict:
    return json.loads(json.dumps({k: v for k, v in tr.last.items() if k not in TIMES}, sort_keys=True, default=str))


def _state(tr) -> tuple:
    return (tr.step, tr.epoch, json.dumps(tr.counters, sort_keys=True, default=str), digest(tr))


def _to_end(tr, limit=None) -> list:
    lines = []
    while limit is None or tr.step < limit:
        if not tr.train():
            break
        lines.append(_last(tr))
    return lines


@pytest.mark.parametrize("graph", ["off", "manual"])
@pytest.mark.parametrize("host", [False, True])
def test_prefetch_same_as_sync_across_epochs_032_r19(data1, monkeypatch, host, graph):
    from uranium import device as dv
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
    monkeypatch.setattr(dv, "feed_host", lambda device: host)
    out = []
    used = _spy(monkeypatch)
    for on in (False, True):
        _mode(monkeypatch, on)
        tr = make1(data1)
        try:
            assert tr.host == host
            lines = _to_end(tr)
            out.append((lines, _state(tr), tr.ended))
            assert tr.hosted == []
        finally:
            tr.close()
        assert tr._ahead is None and tr._ahead_pool is None
    off, on = out
    assert on == off
    assert off[1][1] == 2 and len(off[0]) >= 3
    assert sum(used) >= len(off[0]) - 3


def test_prefetch_off_never_starts_a_thread_032_r19(data1, monkeypatch):
    _mode(monkeypatch, False)
    tr = make1(data1)
    try:
        _to_end(tr, 3)
        assert tr._ahead is None and tr._ahead_pool is None
    finally:
        tr.close()


def _gated_targets(monkeypatch) -> threading.Event:
    from uranium.shard import wmtargets as wt

    real = wt.window_targets
    gate = threading.Event()

    def gated(*a, **k):
        if threading.current_thread().name.startswith("train-ahead"):
            gate.wait()
        return real(*a, **k)

    monkeypatch.setattr(wt, "window_targets", gated)
    return gate


@pytest.mark.parametrize("before,after", [(True, False), (False, True), (True, True)])
def test_prefetch_switch_on_resume_bit_equal_041_r40_061_r7(data1, tmp_path, monkeypatch, before, after):
    _mode(monkeypatch, False)
    tr = make1(data1)
    try:
        want_lines = _to_end(tr, 7)
        want = _state(tr)
    finally:
        tr.close()
    for cut in (1, 3):
        _mode(monkeypatch, before)
        a = make1(data1)
        d = tmp_path / f"{before}_{after}_{cut}"
        d.mkdir()
        try:
            first = _to_end(a, cut)
            a.save(d)
            if before:
                assert a._ahead is not None
            cont = first + _to_end(a, 7)
            assert cont == want_lines and _state(a) == want
        finally:
            a.close()
        _mode(monkeypatch, after)
        torch.manual_seed(123)
        b = make1(data1)
        try:
            torch.rand(3)
            b.load(d)
            assert b.step == cut and b._ahead is None
            got = _to_end(b, 7)
            assert first + got == want_lines and _state(b) == want, cut
        finally:
            b.close()


def test_prefetch_save_waits_for_the_running_fetch_061_r7(data1, tmp_path, monkeypatch):
    from uranium import train

    gate = _gated_targets(monkeypatch)
    _mode(monkeypatch, True)
    tr = make1(data1)
    d = tmp_path / "ck"
    d.mkdir()
    try:
        _until_ahead(tr)
        ahead, seen = tr._ahead, []

        def opens(real):
            def call(*a, **k):
                seen.append(ahead.done())
                gate.set()
                return real(*a, **k)

            return call

        ahead.result = opens(ahead.result)
        monkeypatch.setattr(train.futures, "wait", opens(train.futures.wait))
        assert not ahead.done()
        tr.save(d)
        assert seen and seen[0] is False and ahead.done()
        meta = json.loads((d / train.STATE).read_text(encoding="utf-8"))
        assert meta["feed"]["pos"] == list(tr.pos_before)
        assert "URANIUM_TRAIN_PREFETCH=on" in meta["kernels"]
    finally:
        gate.set()
        tr.close()


def _until_ahead(tr, limit: int = 20) -> None:
    for _ in range(limit):
        assert tr.train()
        if tr._ahead is not None:
            return
    pytest.fail(f"no prefetch started in {limit} updates")


def test_prefetch_error_raised_at_save_and_close_032_r19(data1, tmp_path, monkeypatch):
    from uranium import train
    from uranium.shard import wmtargets as wt

    real = wt.window_targets

    def boom(*a, **k):
        if threading.current_thread().name.startswith("train-ahead"):
            raise RuntimeError("ahead boom")
        return real(*a, **k)

    monkeypatch.setattr(wt, "window_targets", boom)
    _mode(monkeypatch, True)
    tr = make1(data1)
    closed = False
    try:
        _until_ahead(tr)
        with pytest.raises(RuntimeError, match="ahead boom"):
            tr.save(tmp_path)
        assert not (tmp_path / train.STATE).exists()
        with pytest.raises(RuntimeError, match="ahead boom"):
            tr.close()
        closed = True
        assert tr._ahead is None and tr._ahead_pool is None and tr.feed is None
    finally:
        if not closed:
            tr.close()


def _torch_calls(seen: list):
    def hook(frame, event, arg):
        if event == "call":
            name = frame.f_globals.get("__name__", "") or ""
            if name == "torch" or name.startswith("torch."):
                seen.append(f"{name}.{frame.f_code.co_name}")
        elif event == "c_call":
            own = getattr(arg, "__self__", None)
            mod = getattr(arg, "__module__", None) or ""
            if mod.startswith("torch") or isinstance(own, torch.Tensor) or (getattr(own, "__name__", "") or "").startswith("torch"):
                seen.append(getattr(arg, "__qualname__", repr(arg)))

    return hook


def _in_thread(fn, hook):
    out = []

    def run():
        sys.setprofile(hook)
        try:
            out.append(fn())
        finally:
            sys.setprofile(None)

    t = threading.Thread(target=run, name="train-ahead-probe")
    t.start()
    t.join(GATE_S)
    assert not t.is_alive()
    return out


def test_prefetch_thread_makes_no_torch_calls_032_r19(data1, monkeypatch):
    from uranium import train

    probe: list = []
    _in_thread(lambda: torch.zeros(2).to(torch.float64), _torch_calls(probe))
    assert probe
    seen: list = []
    runs = []
    real = train.Trainer._ahead_rows

    def watched(self, *a):
        runs.append(1)
        sys.setprofile(_torch_calls(seen))
        try:
            return real(self, *a)
        finally:
            sys.setprofile(None)

    monkeypatch.setattr(train.Trainer, "_ahead_rows", watched)
    _mode(monkeypatch, True)
    tr = make1(data1)
    try:
        _to_end(tr, 5)
        assert len(runs) >= 3
        assert seen == []
    finally:
        tr.close()


def _stage2_run(data2, on: bool, monkeypatch, cut=None, tmp_path=None) -> tuple:
    _mode(monkeypatch, on)
    tr = make2(data2)
    lines = []
    try:
        lines += _to_end(tr)
        n_all = tr.step
        tr.to_target()
        if cut is not None:
            lines += _to_end(tr, n_all + cut)
            d = tmp_path / f"s2_{on}_{cut}"
            d.mkdir()
            tr.save(d)
            tr.close()
            tr = make2(data2)
            tr.load(d)
        lines += _to_end(tr)
        return lines, _state(tr), tr.phase, n_all
    finally:
        tr.close()


def test_prefetch_stage2_phase_switch_and_resume_same_041_r4_r40(data2, tmp_path, monkeypatch):
    used = _spy(monkeypatch)
    off = _stage2_run(data2, False, monkeypatch)
    assert not any(used)
    on = _stage2_run(data2, True, monkeypatch)
    assert any(used)
    assert on == off and off[2] == "target" and len(off[0]) > off[3] >= 3
    cut = _stage2_run(data2, True, monkeypatch, cut=1, tmp_path=tmp_path)
    assert cut == off


def test_merge_tally_adds_like_tally_rows_048_r10():
    from uranium import train
    from uranium.shard import trainfeed as tf

    a = {"x": {**tf.label_tally(), "games": 1, "rows": 3, "record": {"steps": 2, "delay_hist": [1, 2]}, "bc_reason": {"valid": 3}}}
    b = {"x": {**tf.label_tally(), "games": 2, "rows": 1, "record": {"steps": 5, "delay_hist": [0, 4]}, "bc_reason": {"valid": 1, "cap": 2}},
         "y": {**tf.label_tally(), "rows": 4, "teacher": {"steps": 1}}}
    train.merge_tally(a, b)
    assert a["x"]["games"] == 3 and a["x"]["rows"] == 4
    assert a["x"]["record"] == {"steps": 7, "delay_hist": [1, 6]} and a["x"]["bc_reason"] == {"valid": 4, "cap": 2}
    assert a["y"]["rows"] == 4 and a["y"]["teacher"] == {"steps": 1} and a["y"]["games"] == 0


@pytest.mark.gpu
def test_prefetch_same_as_sync_graph_on_gpu_032_r19(data1, monkeypatch):
    from uranium.device import FEED_HOST
    from uranium.model import stage1

    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    monkeypatch.setenv(FEED_HOST, "on")
    out = []
    for on in (False, True):
        _mode(monkeypatch, on)
        tr = make1(data1, device="cuda")
        try:
            assert tr.host
            lines = _to_end(tr, 5)
            out.append(([{k: v for k, v in x.items() if not k.startswith("max_")} for x in lines], _state(tr)))
        finally:
            tr.close()
    assert out[1] == out[0]
