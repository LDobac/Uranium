import numpy as np
import pytest

from test_belief_loop import real
from test_model_belief import GR
from test_train_stage1 import data, make
from test_train_stage2 import make as make2

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cpp
assert data


def test_batched_belief_draw_equals_segment_draws_032_r19():
    bel = real("S")
    gr = torch.randn(3 * 8, GR, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(7)
    want, starts = [], []
    for i in range(3):
        torch.rand(5 + i)
        starts.append(torch.get_rng_state())
        want.append(bel.draw(gr[i * 8:(i + 1) * 8], 0.5))
    s, pick = bel.draw_batch(gr, 3, 0.5, lambda i: torch.set_rng_state(starts[i]))
    assert torch.equal(pick, torch.cat([p for _, p in want])) and pick.any() and not pick.all()
    assert torch.equal(s, torch.cat([v for v, _ in want]))


def test_batched_belief_draw_of_the_graph_runner_032_r19():
    from types import SimpleNamespace

    from uranium.model import stage1
    from uranium.model.seggraph import SegmentGraphs

    bel, seen = real("S"), []
    gr = torch.randn(3 * 8, GR, generator=torch.Generator().manual_seed(1))
    gen = SimpleNamespace(at=99, get_offset=lambda: gen.at)

    def seek(at):
        gen.at = at
        torch.manual_seed(at)

    def side(fn):
        seen.append((torch.is_autocast_enabled("cpu"), torch.is_autocast_cache_enabled()))
        fn()

    gen.set_offset = seek
    runner = SimpleNamespace(model=SimpleNamespace(belief=bel), weights=SimpleNamespace(mix=0.5), _generator=lambda: gen, _side=side,
                             bel={"gr": gr[:8], "grs": gr, "s": torch.empty(8, bel.layout.values), "pick": torch.empty(8, dtype=torch.bool)})
    with torch.autocast("cpu", dtype=torch.bfloat16):
        amp = stage1._amp_state(torch.device("cpu"))
        s, pick = bel.draw_batch(gr[:16], 2, 0.5, lambda i: torch.manual_seed((5, 6)[i]))
    done = []
    SegmentGraphs._bel_draw(runner, done, [5, 6], amp)
    assert seen == [(True, False)] and gen.at == 99 and len(done) == 2
    assert torch.equal(torch.cat([d[0] for d in done]), s) and torch.equal(torch.cat([d[1] for d in done]), pick)


def test_host_map_summary_equals_device_path_032_r19_062_r2(data, monkeypatch):
    from uranium import train, wmlabel

    got = {}
    for mode in ("device", "host"):
        monkeypatch.setenv(train.MAP_SUMMARY, mode)
        tr = make(data, augment=True)
        try:
            tr.start()
            c, la = tr.feed.next(), tr.feed.next()
            rows, raw = tr._prep(tr.feed, c.rows, c.bc_label, la.rows, {}, (c, la))
            assert (train.MAP_DONE in raw) is (mode == "host")
            pick = np.ones(c.rows.shape, np.bool_)
            means = c.map_summary(pick, wmlabel.MAP_BLOCKS, 3)
            main = train.Data(c, tr.device, None, host=True)
            dev = torch.cat([main.map_summary(a, a + 16) for a in range(0, main.steps, 16)], 1).numpy()
            assert means.tobytes() == dev.reshape(means.shape).tobytes() and means.any()
            tr._flipped_map(main, train.Data(la, tr.device, prefix=tr.reach), rows, raw)
            assert tr._flipped(rows).sum() > 5 and train.MAP_DONE not in raw
            got[mode] = raw["self_bin"].copy(), raw["self_w"].copy()
            main.release()
        finally:
            tr.close()
    assert all(np.array_equal(a, b) for a, b in zip(got["host"], got["device"]))


def _spy(monkeypatch, owner, name: str, when=lambda *a: True) -> list:
    ran, real = [], getattr(owner, name)

    def call(*a, **k):
        if when(*a):
            ran.append(1)
        return real(*a, **k)

    monkeypatch.setattr(owner, name, call)
    return ran


@pytest.mark.parametrize("span", ["2", "4", "8"])
def test_ema_span_targets_close_032_r19(data, monkeypatch, span):
    from uranium.model import encoder, stage1, world

    monkeypatch.setenv(stage1.EMA_GROUP, "16")
    tr = make(data, lanes=4)
    try:
        win = tr._window()
        run = lambda: stage1.ema_targets(tr.model.wm, win, win.steps + tr.reach, tr.cfg.segment)
        ran = _spy(monkeypatch, world, "spanned_x")
        base = run()
        assert not ran
        monkeypatch.setenv(encoder.EMA_SPAN, span)
        torch.testing.assert_close(run(), base, rtol=1e-5, atol=1e-5)
        assert ran
    finally:
        tr.close()


def _grads(tr, win):
    from uranium.model.core import State
    from uranium.model.stage1 import window_forward

    m = tr.model
    g, h, n = tr._zero_state()
    n = torch.arange(n.numel()) * 3
    drop = torch.rand(tr.cfg.lanes, tr.cfg.steps, generator=torch.Generator().manual_seed(1)) < 0.5
    m.zero_grad(set_to_none=True)
    torch.manual_seed(3)
    loss, _, _, back = window_forward(m, win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop, tr.weights, 16)
    late = back()
    return (late[0] if loss is None else loss).detach(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("key,on", [("URANIUM_TRAIN_WRITE_ROWS", "on"), ("URANIUM_TRAIN_POS_GATHER", "on"), ("URANIUM_STEM_PAD", "on")])
def test_switch_keeps_loss_and_grads_032_r19(data, monkeypatch, key, on):
    from uranium.model import core, layers, wgrad

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv("URANIUM_TRAIN_GRAPH", "manual")
    monkeypatch.setenv("URANIUM_TRAIN_WGRAD_BATCH", "on")
    tr = make(data)
    try:
        win = tr._window()
        tr.model.train()
        tr.model.net.core.dense_writes = True
        convs = {p.shape for p in tr.model.parameters() if p.dim() == 4}
        ran = {"URANIUM_TRAIN_WRITE_ROWS": lambda: _spy(monkeypatch, wgrad, "rows_forward"),
               "URANIUM_TRAIN_POS_GATHER": lambda: _spy(monkeypatch, torch.Tensor, "scatter_add", lambda v, dim, *a: dim == 2),
               "URANIUM_STEM_PAD": lambda: _spy(monkeypatch, layers.F, "pad", lambda v, *a: v.shape in convs)}[key]()
        l0, g0 = _grads(tr, win)
        assert not ran
        monkeypatch.setenv(key, on)
        assert core.write_rows() is (key == "URANIUM_TRAIN_WRITE_ROWS")
        l1, g1 = _grads(tr, win)
        assert ran
        torch.testing.assert_close(l1, l0, rtol=1e-6, atol=1e-6)
        assert g0.keys() == g1.keys() and any(k.startswith("net.core.layers") and bool(v.any()) for k, v in g0.items())
        for k in g0:
            assert float((g1[k] - g0[k]).norm()) <= 1e-5 * float(g0[k].norm()) + 1e-9, k
    finally:
        tr.close()


def _compiled_core(monkeypatch) -> list:
    from uranium.model.core import Bank, Core, State, _seq_flat

    plain, ran = Core.seq_bank_eager, []
    fn = torch.compile(_seq_flat, backend="aot_eager", fullgraph=True)

    def through(self, x, s0, first, dense, batch=False, *a, **k):
        if torch.compiler.is_compiling() or not torch.is_grad_enabled():
            return plain(self, x, s0, first, dense, batch, *a, **k)
        ran.append(1)
        f = fn(self, x, s0.g, s0.h, s0.n, first, batch)
        return f[0], f[1], State(*f[2:7]), Bank(State(*f[7:12]), *f[12:16])

    monkeypatch.setattr(Core, "seq_bank_eager", through)
    return ran


@pytest.mark.parametrize("stage,compiled", [(1, False), (2, False), (1, True)])
def test_terms_in_one_forward_equal_separate_runs_035_r5_032_r19(data, monkeypatch, stage, compiled):
    from uranium.model import stage1
    from uranium.model.core import State

    tr = (make if stage == 1 else make2)(data, belief_mix=0.5, g_grad_cut=16, mem_grad_clip=0.001)
    try:
        win = tr._window()
        tr.model.train()
        g, h, n = tr._zero_state()
        st = State(g + 0.1, h + 0.1, h.new_empty(0), h.new_empty(0), n + 40)
        drop = torch.rand(tr.cfg.lanes, tr.cfg.steps, generator=torch.Generator().manual_seed(1)) < 0.5
        core = _compiled_core(monkeypatch) if compiled else []
        rng = torch.get_rng_state()
        want = tr._grad_terms(win, st, drop)
        assert torch.equal(torch.get_rng_state(), rng)
        ran = _spy(monkeypatch, stage1, "window_terms")
        monkeypatch.setenv(stage1.TERMS_ONCE, "on")
        core.clear()
        got = tr._grad_terms(win, st, drop)
        assert len(ran) == 1 and bool(core) is compiled
        assert torch.equal(torch.get_rng_state(), rng) and all(p.grad is None for p in tr.model.parameters())
        for a, b in zip(got, want):
            assert list(a) == list(b) and len(a) >= 9
            assert a == pytest.approx(b, rel=1e-4, abs=1e-9)
    finally:
        tr.close()


def test_stage2_check_in_the_graph_pool_leaves_no_segment_inputs_032_r19(data, monkeypatch):
    import gc
    import weakref

    from uranium.model import seggraph, stage1
    from uranium.model.core import State

    tr = make2(data, belief_mix=0.5, g_grad_cut=16, mem_grad_clip=0.001)
    try:
        win = tr._window()
        tr.model.train()
        g, h, n = tr._zero_state()
        st = State(g, h, h.new_empty(0), h.new_empty(0), n)
        drop = torch.zeros(tr.cfg.lanes, tr.cfg.steps, dtype=torch.bool)
        segs, made = tr.last_sw.segs, []

        class Pool:
            def in_pool(self, fn):
                assert not segs
                out = fn()
                made.extend(weakref.ref(v) for d in segs.values() for v in d.values() if isinstance(v, torch.Tensor) and v is not tr.last_sw.bc_count
                            and v is not tr.last_sw.critic_count)
                return out

        monkeypatch.setenv(stage1.TERMS_ONCE, "on")
        want = tr._grad_terms(win, st, drop)
        assert len(segs) == tr.cfg.steps // tr.cfg.segment
        segs.clear()
        monkeypatch.setattr(seggraph, "current", lambda m: Pool())
        got = tr._grad_terms(win, st, drop)
        gc.collect()
        assert got == want and made and not segs and all(r() is None for r in made)
    finally:
        tr.close()


@pytest.mark.gpu
def test_stage2_check_in_the_graph_pool_same_training_gpu_032_r19(data, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from uranium import train
    from uranium.model import seggraph, stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    monkeypatch.setenv(train.PAD_ENTITIES, "64")

    def run(once: str) -> list:
        monkeypatch.setenv(stage1.TERMS_ONCE, once)
        tr = make2(data, device="cuda", belief_mix=0.5, g_grad_cut=16, mem_grad_clip=0.001, grad_terms_every=2, epochs=8)
        check, pooled = tr._grad_terms, []

        def watched(*a):
            got = check(*a)
            if once == "on" and seggraph.current(tr.model) is not None:
                pooled.append(len(tr.last_sw.segs))
            return got

        tr._grad_terms = watched
        try:
            out = []
            for _ in range(4):
                assert tr.train()
                out.append((tr.last["loss"], tr.last["grad_norm"]))
            assert once == "off" or (pooled and not any(pooled))
            return out
        finally:
            seggraph.release(tr.model)
            tr.close()

    for a, b in zip(run("on"), run("off")):
        assert a[0] == pytest.approx(b[0], rel=2e-3) and a[1] == pytest.approx(b[1], rel=3e-2)


def test_new_switches_are_logged_060_r1():
    from uranium.device import IMPL_SWITCHES
    from uranium.kernels import feed, rows
    from uranium.model import belief, core, encoder, stage1
    from uranium.train import MAP_SUMMARY

    assert {belief.BELIEF_BATCH, core.POS_GATHER, encoder.EMA_SPAN, encoder.STEM_PAD, stage1.TERMS_ONCE, rows.WRITE_ROWS, feed.DROP_MASK, feed.FEED_MAP,
            MAP_SUMMARY} <= set(IMPL_SWITCHES)


def test_row_linear_gradcheck_060_r1():
    from uranium.model.wgrad import _RowLinear

    g = torch.Generator().manual_seed(5)
    r = lambda *s: torch.randn(s, dtype=torch.float64, generator=g)
    x, w, b, on = r(4, 16).requires_grad_(), r(6, 16), r(6), torch.tensor([True, False, True, True])
    assert torch.autograd.gradcheck(lambda x: _RowLinear.apply(x, w, b, on, r(4, 6), r(4, 16)), (x,))


def test_switches_without_their_partner_are_recorded_off_060_r1(monkeypatch):
    from uranium import train
    from uranium.imagine_cmp import CompareTrainer
    from uranium.kernels import feed, rows
    from uranium.model.belief import BELIEF_BATCH
    from uranium.model.encoder import EMA_SPAN, ENTITY_SPLIT
    from uranium.model.stage1 import EMA_GROUP, TRAIN_GRAPH
    from uranium.model.wgrad import WGRAD_BATCH, WGRAD_SEGMENTS

    monkeypatch.setattr(torch.version, "hip", None)
    gpu = torch.device("cuda")
    monkeypatch.setattr(feed, "drop_mask_on", lambda d: True)
    monkeypatch.setattr(rows, "load", lambda name: object())
    for k, v in {feed.DROP_MASK: "fused", feed.FEED_MAP: "torch", rows.WRITE_ROWS: "on", BELIEF_BATCH: "4", EMA_SPAN: "4", TRAIN_GRAPH: "on", ENTITY_SPLIT: "2",
                 WGRAD_BATCH: "on", WGRAD_SEGMENTS: "off", EMA_GROUP: "32", train.MAP_SUMMARY: "device", "URANIUM_TRAIN_COMPILE": "off"}.items():
        monkeypatch.setenv(k, v)
    at = lambda lanes=4, mix=0.5: train.opt4_applied(gpu, lanes, mix)
    assert at() == {feed.DROP_MASK: "fused", rows.WRITE_ROWS: "on"}
    assert at(lanes=9)[rows.WRITE_ROWS] == "off" and at(mix=0.0)[BELIEF_BATCH] == "off"
    for key, value, gone, off in ((ENTITY_SPLIT, "off", feed.DROP_MASK, "torch"), (WGRAD_BATCH, "off", rows.WRITE_ROWS, "off"), (EMA_GROUP, "off", EMA_SPAN, "off"),
                                  (TRAIN_GRAPH, "manual", BELIEF_BATCH, "off"), (TRAIN_GRAPH, "manual", rows.WRITE_ROWS, "off")):
        with monkeypatch.context() as m:
            m.setenv(key, value)
            assert at()[gone] == off
    assert train.opt4_applied(gpu, 4, 0.5, masks=False)[feed.DROP_MASK] == "torch"
    assert train.opt4_applied(gpu, 4, 0.5, core=False)[rows.WRITE_ROWS] == "off" and not CompareTrainer.trains_core
    monkeypatch.setenv(WGRAD_BATCH, "off")
    monkeypatch.setenv(WGRAD_SEGMENTS, "16")
    assert at()[rows.WRITE_ROWS] == "on"
    monkeypatch.setenv(TRAIN_GRAPH, "manual")
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", "default")
    assert at()[rows.WRITE_ROWS] == "off"
    monkeypatch.setenv(WGRAD_BATCH, "on")
    assert at()[rows.WRITE_ROWS] == "on" and train.opt4_applied(gpu, 4, 0.5, False)[rows.WRITE_ROWS] == "on" and at(lanes=9)[rows.WRITE_ROWS] == "off"


def test_stage1_defaults_that_do_not_run_are_recorded_off_060_r1(monkeypatch):
    from uranium import device, train
    from uranium.kernels import feed, rows

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(device, "train_applied", lambda d, on: {device.TRAIN_COMPILE: __import__("os").environ[device.TRAIN_COMPILE] if triton else "off"})
    monkeypatch.setattr(feed, "load", lambda name: object())
    monkeypatch.setattr(rows, "load", lambda name: object())
    env = {}
    train.train_defaults(env)
    train.stage1_defaults(env)
    for k, v in {**env, "URANIUM_TRAIN_COMPILE_PARTS": ""}.items():
        monkeypatch.setenv(k, v)

    triton = True

    def off(**change):
        with monkeypatch.context() as m:
            for k, v in change.items():
                m.setenv(f"URANIUM_TRAIN_{k}", v)
            got = train.opt4_applied(torch.device("cuda"), 4, 0.5)
        return {k.removeprefix("URANIUM_TRAIN_") for k, v in got.items() if v == "off"}

    graph = {"BF16_WEIGHTS", "WGRAD_SEGMENTS", "KEEP_LINEAR", "COPY_AHEAD", "BELIEF_BATCH"}
    assert off() == set()
    assert off(GRAPH="manual") == graph and off(GRAPH="off") == graph | {"STATE_FORWARD", "COMPILE_ENCODER", "ENTITY_SPLIT", "SPLIT_FLOOR"}
    assert off(COMPILE="off") == off(PAD_ENTITIES="off") == {"COMPILE_ENCODER", "COMPILE_EMA"}
    assert off(EMA_GROUP="off") == {"COMPILE_EMA", "EMA_SPAN"} and off(ENTITY_SPLIT="off") == {"SPLIT_FLOOR"}
    triton = False
    assert off() == {"COMPILE_ENCODER", "COMPILE_EMA"}


def test_fallbacks_are_recorded_as_applied_060_r1(monkeypatch):
    from uranium import train
    from uranium.device import FEED_HOST
    from uranium.kernels import feed, rows

    monkeypatch.setattr(torch.version, "hip", None)
    cpu, gpu = torch.device("cpu"), torch.device("cuda")
    for k in (feed.DROP_MASK, feed.FEED_MAP):
        monkeypatch.setenv(k, "fused")
    monkeypatch.setenv(rows.WRITE_ROWS, "on")
    monkeypatch.setenv(train.MAP_SUMMARY, "host")
    monkeypatch.setenv(FEED_HOST, "on")
    monkeypatch.setenv(train.PREFETCH, "off")
    assert feed.applied(cpu) == {feed.DROP_MASK: "torch", feed.FEED_MAP: "torch"}
    assert rows.applied(cpu) == {rows.WRITE_ROWS: "on"}
    assert train.summary_applied(gpu) == {train.MAP_SUMMARY: "host"} and train.summary_applied(cpu) == {train.MAP_SUMMARY: "device"}
    monkeypatch.setenv(train.PREFETCH, "on")
    assert train.summary_applied(cpu) == {train.MAP_SUMMARY: "host"}
    monkeypatch.setattr(torch.version, "hip", "7")
    assert rows.applied(gpu) == {rows.WRITE_ROWS: "off"} and not rows.write_rows()


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_stage1_defaults_match_the_reference_without_segment_graphs_032_r19(data, monkeypatch, graph):
    from uranium import train

    logs, grads = {}, {}
    for on in (False, True):
        env = {"URANIUM_TRAIN_GRAPH": graph, "URANIUM_TRAIN_PAD_ENTITIES": "64"}
        if on:
            train.stage1_defaults(env)
            assert env["URANIUM_TRAIN_KEEP_LINEAR"] == "on" and env["URANIUM_TRAIN_BELIEF_BATCH"] == "4"
        for k in train.STAGE1_CUDA_DEFAULTS:
            monkeypatch.setenv(k, env.get(k, ""))
        tr = make(data, belief_mix=0.5)
        step = tr.opt.step

        def keep(*a, on=on, tr=tr, step=step, **k):
            grads.setdefault(on, {n: p.grad.clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep
        try:
            logs[on] = []
            while tr.step < 2:
                assert tr.train()
                logs[on].append([tr.last[k] for k in ("loss", "wm", "belief", "recon", "grad_norm")])
        finally:
            tr.close()
    for a, b in zip(logs[True], logs[False], strict=True):
        assert a == pytest.approx(b, rel=1e-4)
    assert grads[True].keys() == grads[False].keys() and grads[False]
    top = max(float(v.norm()) for v in grads[False].values())
    for k, v in grads[False].items():
        assert float((grads[True][k] - v).norm()) <= 1e-3 * max(float(v.norm()), 1e-3 * top), k
