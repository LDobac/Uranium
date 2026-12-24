import contextlib

import pytest

from test_train_stage1 import data, make

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cpp
assert data


class _Event:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def synchronize(self):
        self.log.append(("cpu", "sync", self.name))


class _Stream:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def wait_stream(self, other):
        self.log.append((self.name, "wait", other.name))

    def wait_event(self, event):
        self.log.append((self.name, "event", event))

    def record_event(self):
        self.made = getattr(self, "made", -1) + 1
        return _Event(self.log, f"{self.name}{self.made}")


def test_copy_ahead_feeds_the_same_segments_in_order_032_r19(monkeypatch):
    from uranium import device as dv
    from uranium.model import seggraph

    monkeypatch.delenv(seggraph.COPY_AHEAD, raising=False)
    assert not seggraph.copy_ahead() and seggraph.COPY_AHEAD in dv.IMPL_SWITCHES
    log = []
    main, copier = _Stream(log, "main"), _Stream(log, "copy")
    here = [main]

    @contextlib.contextmanager
    def on(s):
        here.append(s)
        try:
            yield
        finally:
            here.pop()

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: here[-1])
    monkeypatch.setattr(torch.cuda, "stream", on)
    r = object.__new__(seggraph.SegmentGraphs)
    r.device = torch.device("cpu")
    for c in (None, copier):
        r.copier, made, order = c, [], []

        def build(k, made=made):
            made.append((k, here[-1].name))
            return {"x": torch.tensor(k)}

        for k, inp in r._feed(range(3), build):
            order.append((k, int(inp["x"]), len(made)))
        assert order == [(0, 0, 1), (1, 1, 2), (2, 2, 3)]
        assert made == [(0, "main"), (1, "main" if c is None else "copy"), (2, "main" if c is None else "copy")]
    assert [(a, b, getattr(c, "name", c)) for a, b, c in log] == [
        ("copy", "wait", "main"), ("main", "wait", "copy"), ("main", "event", "copy0"), ("cpu", "sync", "main0"), ("main", "event", "copy1"),
        ("cpu", "sync", "main1")]


@pytest.mark.gpu
@pytest.mark.parametrize("host", ["on", "off"])
def test_copy_ahead_gives_same_bits_gpu_032_r19(data, monkeypatch, host):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from uranium import train
    from uranium.model import seggraph, stage1, wgrad

    monkeypatch.setenv(train.PAD_ENTITIES, "32")
    monkeypatch.setenv("URANIUM_FEED_HOST", "on")
    monkeypatch.setenv("URANIUM_BELIEF_SELECT", "on")
    monkeypatch.setenv(wgrad.WGRAD_BATCH, "on")
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    monkeypatch.setenv(stage1.STATE_FORWARD, "on")
    monkeypatch.setenv(seggraph.HOST_STATE, host)
    out = {}
    for mode in ("off", "on"):
        monkeypatch.setenv(seggraph.COPY_AHEAD, mode)
        tr = make(data, "cuda", grad_terms_every=0, belief_mix=0.5, g_grad_cut=16, steps=96, epochs=8)
        try:
            losses = []
            while tr.step < 4:
                assert tr.train()
                losses.append(tr.last["loss"])
            assert (seggraph._RUNNERS[tr.model].copier is not None) is (mode == "on")
            out[mode] = (losses, {k: p.detach().cpu().clone() for k, p in tr.model.named_parameters()})
        finally:
            tr.close()
    assert out["on"][0] == out["off"][0]
    for k, v in out["off"][1].items():
        assert torch.equal(out["on"][1][k], v), k
