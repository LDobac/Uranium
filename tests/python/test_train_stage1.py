import gc
import json
import math
import weakref

import numpy as np
import pytest

from test_shard_feed import _write_game
from uranium import ckpt
from uranium.shard import loader as ld
from uranium.shard import trainfeed

pytestmark = pytest.mark.cpp

torch = pytest.importorskip("torch")

SOURCES = trainfeed.SOURCE_TABLE + ("test",)
TINY = {
    "entity": {"d_model": 32, "layers": 1, "heads": 2, "ffn": 64, "dropout": 0.1},
    "spatial": {"stem_channels": 16, "stages": [16, 16, 16, 16], "bottleneck": 1, "scatter_channels": 8},
    "scalar": {"hidden": 32},
    "summary": {"queries": 2, "pool": 32, "neutral_queries": 1, "neutral": 16, "map": 32, "x": 64},
    "core": {"hidden": 64, "input": 32},
    "memory": {"d_model": 32, "layers": 1, "heads": 2, "ffn": 64, "tokens": 8, "write_every": 8, "read_heads": 2},
    "heads": {"ar": 32, "key": 16, "loc_ar_channels": 4, "bypass": 16, "bypass_heads": 2, "imagine_hidden": [32], "imagine_grid": 8},
    "critic": {"hidden": 32, "layers": 1},
    "world": {"hidden": 32, "recon_hidden": 16},
}
BELIEF = {"d": 32, "blocks": 1, "heads": 2, "vector_hidden": 32, "vector_out": 16}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("stage1") / "data"
    for g in range(1, 9):
        _write_game(d, g, crowd=True)
    return d


def make(data, device="cpu", **over):
    from uranium import train
    from uranium.model.world import WMConfig

    torch.set_num_threads(1)
    kw = dict(lanes=2, steps=32, segment=16, warmup=2, epochs=3, seed=5, game_workers=2, label_threads=2)
    subset = over.pop("subset", "")
    kw.update(over)
    cfg = train.TrainCfg(**kw)
    items = ld.catalog([data])
    return train.Trainer(cfg, items, device, net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                         feed_opt={"sources": SOURCES}, provisional=True, subset=subset)


def digest(tr) -> str:
    return ckpt.digest({"model": tr.model.state_dict(), "opt": tr.opt.state_dict(), "lanes": list(tr.state)})


def run(tr, n):
    while tr.step < n:
        assert tr.train()
    return list(tr.counters["loss"]), digest(tr)


def test_smoke_trains_and_losses_finite_035_036_041_r2(data):
    tr = make(data)
    try:
        before = {k: v.clone() for k, v in tr.model.net.encoder.state_dict().items()}
        loss, _ = run(tr, 4)
        assert all(x is not None and math.isfinite(x) for x in loss)
        last = tr.last
        assert last["wm"] > 0 and last["belief"] > 0 and last["recon"] > 0
        after = tr.model.net.encoder.state_dict()
        assert any(not torch.equal(before[k], after[k]) for k in before)
        ema = tr.model.wm.ema.enc.state_dict()
        assert any(not torch.equal(ema[k], after[k]) for k in ema if ema[k].is_floating_point())
        assert tr.cache.built > 0
    finally:
        tr.close()


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_resume_in_process_is_bit_equal_032_ac25_035_ac9_041_r40(data, tmp_path, monkeypatch, graph):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
    tr = make(data)
    try:
        want = run(tr, 5)
    finally:
        tr.close()
    for n in (1, 2, 3):
        a = make(data)
        try:
            run(a, n)
            d = tmp_path / f"ck{n}"
            d.mkdir()
            a.save(d)
        finally:
            a.close()
        torch.manual_seed(123)
        b = make(data)
        try:
            torch.rand(3)
            b.load(d)
            assert b.step == n
            got = run(b, 5)
        finally:
            b.close()
        assert got == want, n


@pytest.mark.gpu
def test_resume_in_process_graph_on_gpu_032_ac25_041_r40(data, tmp_path, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")

    def finish(tr):
        loss = run(tr, 4)[0]
        return loss, {k: v.float().cpu() for k, v in tr.model.state_dict().items()}

    tr = make(data, "cuda", grad_terms_every=0)
    try:
        want = finish(tr)
    finally:
        tr.close()
    for n in (1, 2):
        a = make(data, "cuda", grad_terms_every=0)
        try:
            run(a, n)
            d = tmp_path / f"ck{n}"
            d.mkdir()
            a.save(d)
        finally:
            a.close()
        b = make(data, "cuda", grad_terms_every=0)
        try:
            b.load(d)
            got = finish(b)
        finally:
            b.close()
        assert got[0] == want[0], n
        for k, v in want[1].items():
            assert float((got[1][k] - v).abs().max()) <= 1e-6 * max(float(v.abs().max()), 1e-12), (n, k)


@pytest.mark.gpu
def test_graph_released_for_grad_terms_and_recaptured_gpu_032_r19(data, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from uranium.model import seggraph, stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    real = seggraph.release
    freed = []

    def release(model):
        gc.collect()
        before = torch.cuda.memory_reserved()
        done = real(model)
        freed.append((done, before, torch.cuda.memory_reserved()))
        return done

    monkeypatch.setattr(seggraph, "release", release)
    out = {}
    for every in (0, 3):
        tr = make(data, "cuda", grad_terms_every=every)
        try:
            seen = []
            for _ in range(5):
                assert tr.train()
                r = seggraph._RUNNERS.get(tr.model)
                seen.append(None if r is None else weakref.ref(r))
                del r
            gc.collect()
            out[every] = (list(tr.counters["loss"]), [None if w is None else w() for w in seen], seggraph._RUNNERS[tr.model].captures)
        finally:
            tr.close()
    r = out[0][1]
    assert r[0] is not None and all(x is r[0] for x in r)
    r = out[3][1]
    assert r[0] is None and r[1] is None and r[2] is not None and r[2] is r[3] is r[4]
    assert out[3][2] > 0
    assert [f[0] for f in freed] == [False, True]
    assert freed[1][2] < freed[1][1]
    assert out[3][0] == pytest.approx(out[0][0], rel=1e-6)


@pytest.mark.gpu
def test_graph_refuses_changed_trainable_params_gpu_032_r19(data, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    tr = make(data, "cuda", grad_terms_every=0)
    try:
        assert tr.train() and tr.train()
        next(tr.model.net.encoder.parameters()).requires_grad_(False)
        with pytest.raises(RuntimeError, match="trainable parameters changed"):
            tr.train()
    finally:
        tr.close()


@pytest.mark.gpu
def test_graph_host_state_same_as_device_gpu_032_r19(data, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from uranium.model import seggraph, stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    out = {}
    for mode in ("off", "on"):
        monkeypatch.setenv(seggraph.HOST_STATE, mode)
        tr = make(data, "cuda", grad_terms_every=0)
        try:
            loss = run(tr, 3)[0]
            out[mode] = (loss, {k: v.float().cpu() for k, v in tr.model.state_dict().items()}, len(seggraph._RUNNERS[tr.model].host))
        finally:
            tr.close()
    assert out["off"][2] == 0 and out["on"][2] > 0
    assert out["on"][0] == out["off"][0]
    for k, v in out["off"][1].items():
        assert float((out["on"][1][k] - v).abs().max()) <= 1e-6 * max(float(v.abs().max()), 1e-12), k


def test_resume_refuses_other_config_041_r40(data, tmp_path):
    a = make(data)
    try:
        run(a, 1)
        a.save(tmp_path)
    finally:
        a.close()
    b = make(data, lr=1e-3)
    try:
        with pytest.raises(RuntimeError, match="041-R40"):
            b.load(tmp_path)
    finally:
        b.close()


def test_resume_refuses_other_run_segment_or_padding_041_r40_041_r17(data, tmp_path, monkeypatch):
    from uranium import train
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    monkeypatch.setenv(stage1.TRAIN_GRAPH_SEGMENT, "8")
    monkeypatch.setenv(train.PAD_ENTITIES, "32")
    a = make(data)
    try:
        run(a, 1)
        a.save(tmp_path)
    finally:
        a.close()
    assert train.saved_layout(json.loads((tmp_path / train.STATE).read_text(encoding="utf-8"))) == (8, "32")
    for key, value in ((stage1.TRAIN_GRAPH_SEGMENT, "16"), (train.PAD_ENTITIES, "64"), (stage1.TRAIN_GRAPH, "off")):
        with monkeypatch.context() as m:
            m.setenv(key, value)
            b = make(data)
            try:
                with pytest.raises(RuntimeError, match="recompute segment and entity padding"):
                    b.load(tmp_path)
            finally:
                b.close()
    c = make(data)
    try:
        c.load(tmp_path)
        assert c.step == 1
    finally:
        c.close()


def test_segment_recompute_equals_whole_window_032_r19(data):
    from uranium.model.core import State
    from uranium.model.stage1 import window_loss

    tr = make(data)
    try:
        win = tr._window()
        m = tr.model
        m.eval()
        drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
        res = []
        for seg, recompute in ((16, True), (32, False), (16, False)):
            m.zero_grad(set_to_none=True)
            g, h, n = tr._zero_state()
            loss, parts, out = window_loss(m, win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop, tr.weights, seg, recompute)
            loss.backward()
            grads = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
            res.append((loss.detach(), grads, out.g.detach()))
        for loss, grads, g in res[1:]:
            torch.testing.assert_close(loss, res[0][0], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(g, res[0][2], rtol=1e-5, atol=1e-6)
            assert grads.keys() == res[0][1].keys()
            for k, v in grads.items():
                torch.testing.assert_close(v, res[0][1][k], rtol=1e-4, atol=1e-6)
    finally:
        tr.close()


def test_segment_runs_inside_train_scope_and_shared_casts_with_recompute_032_r19_r8(data, monkeypatch):
    import contextlib

    from uranium import device as dv
    from uranium.model import stage1
    from uranium.model.core import State

    inside, seen = [], []

    @contextlib.contextmanager
    def casts(model, g):
        inside.append(g)
        try:
            yield
        finally:
            inside.pop()

    body = stage1._segment_body

    def spy(*a):
        seen.append((dv.in_train_scope(), len(inside), torch.is_grad_enabled()))
        return body(*a)

    monkeypatch.setattr(stage1, "shared_casts", casts)
    monkeypatch.setattr(stage1, "_segment_body", spy)
    assert not stage1.shared_casts_on(torch.zeros(1))
    tr = make(data)
    try:
        win = tr._window()
        drop = torch.zeros(2, 32, dtype=torch.bool)
        for recompute, calls in ((True, 4), (False, 2)):
            seen.clear()
            g, h, n = tr._zero_state()
            loss, _, _ = stage1.window_loss(tr.model, win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop, tr.weights, 16, recompute)
            loss.backward()
            assert seen == [(True, 1, True)] * calls and not dv.in_train_scope() and not inside
    finally:
        tr.close()


def test_window_targets_shapes_and_masks_035_r9(data):
    from uranium import wmlabel

    tr = make(data)
    try:
        win = tr._window()
        L = 32 + tr.reach
        t = win.tgt
        assert t.valid.shape == (2, L) and t.amask.shape[:3] == (2, L, 3)
        assert win.belief.idx.shape == (2, L, 387) and win.unknown.shape == (2, 32)
        assert not bool(t.outcome_ok.any())
        assert int(win.first.sum()) >= 2
        ok = t.valid
        assert bool((t.priv_idx[ok] >= 0).all())
        lanes_valid = ok[:, :32].sum(1)
        assert bool((lanes_valid > 0).all())
        assert wmlabel.RESULT_NONE == 255
    finally:
        tr.close()


def test_iron_rows_unknown_and_flagged_k151_k454(data, tmp_path):
    d = tmp_path / "iron"
    for g in range(1, 4):
        _write_game(d, g, crowd=True, src="iron")
    from uranium import train
    from uranium.model.world import WMConfig

    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=1, seed=5, game_workers=1, label_threads=1)
    tr = train.Trainer(cfg, ld.catalog([d]), "cpu", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF, provisional=True)
    try:
        win = tr._window()
        ok = win.tgt.valid[:, :32]
        assert bool(win.unknown[ok].all()) and bool(win.tgt.iron[:, :32][ok].all())
    finally:
        tr.close()


def test_lr_schedule_warmup_constant_cosine_k323():
    from uranium import train

    c = train.TrainCfg(lr=3e-4, min_lr=3e-6, warmup=10, decay_start=100, decay_updates=20)
    assert train.lr_at(c, 0) == pytest.approx(3e-5)
    assert train.lr_at(c, 9) == pytest.approx(3e-4)
    assert train.lr_at(c, 50) == pytest.approx(3e-4)
    assert train.lr_at(c, 110) == pytest.approx(3e-6 + (3e-4 - 3e-6) * 0.5)
    assert train.lr_at(c, 120) == pytest.approx(3e-6)
    assert train.lr_at(c, 500) == pytest.approx(3e-6)
    assert train.lr_at(train.TrainCfg(warmup=0, lr=1e-3), 0) == 1e-3


def test_test_share_never_trained_k234_k321(tmp_path):
    from uranium import train
    from uranium.shard import split

    root = tmp_path / "root"
    hd = root / split.HASHES
    hd.mkdir(parents=True)
    import hashlib

    from uranium.shard.hashlist import write_hash_list

    (hd / split.HALF_ROUND_SEED.name).write_text("7\n")
    listed = hashlib.sha256(bytes([1])).hexdigest()
    write_hash_list(root / split.TEST_ONLY_GAMES, [listed])
    write_hash_list(root / split.TEST_ONLY_PROBE_TRUNKS, [])
    write_hash_list(root / split.TEST_ONLY_B1_TRUNKS, [])
    d = tmp_path / "parts"
    for g in range(1, 41):
        _write_game(d, g)
    items = train.train_items([d], root)
    rules = split.load_rules(root)
    shares = {it.key: split.share(it.meta, rules) for it in ld.catalog([d])}
    assert {it.key for it in items} == {k for k, s in shares.items() if s == split.TRAIN}
    assert shares[(listed, 0)] == split.TEST and (listed, 0) not in {it.key for it in items}
    assert {split.VAL, split.TEST} & set(shares.values()) and items
    units = sorted({split.unit_of(it.meta) for it in items})[:3]
    write_hash_list(root / "sub.txt", units)
    data = train.DataCfg(subset="sub.txt")
    sub = train.train_items([d], root, train.read_subset(data, root))
    assert {split.unit_of(it.meta) for it in sub} == set(units) and len(sub) < len(items)
    assert train.subset_path(train.DataCfg(), root) is None and train.read_subset(train.DataCfg(), root) is None
    assert train.subset_path(train.DataCfg(subset=str(root / "sub.txt")), tmp_path) == root / "sub.txt"
    other = next(k for k, s in shares.items() if s != split.TRAIN)
    write_hash_list(root / "bad.txt", units + [other[0]])
    with pytest.raises(ValueError, match="subset"):
        train.train_items([d], root, train.read_subset(train.DataCfg(subset="bad.txt"), root))


def _train_root(tmp_path):
    from uranium import train
    from uranium.shard import split
    from uranium.shard.hashlist import write_hash_list

    root = tmp_path / "root"
    (root / split.HASHES).mkdir(parents=True)
    (root / split.HASHES / split.HALF_ROUND_SEED.name).write_text("7\n")
    for name in (split.TEST_ONLY_GAMES, split.TEST_ONLY_PROBE_TRUNKS, split.TEST_ONLY_B1_TRUNKS):
        write_hash_list(root / name, [])
    for g in range(1, 9):
        _write_game(root / "shards" / "part_0", g)
    (root / "shards" / "part_1").mkdir()
    return root, train.data_folders(train.DataCfg(root="shards"), root)


def test_part_without_readable_index_refused_041_r13(tmp_path, monkeypatch):
    from pathlib import Path

    from uranium import train
    from uranium.shard import INDEX

    root, folders = _train_root(tmp_path)
    assert [d.name for d in folders] == ["part_0", "part_1"]
    with pytest.raises(FileNotFoundError, match="part_1"):
        train.train_items(folders, root)
    real = Path.stat

    def broken(self, **kw):
        if self.name == INDEX and self.parent.name == "part_0":
            raise OSError(5, "Input/output error")
        return real(self, **kw)

    monkeypatch.setattr(Path, "stat", broken)
    with pytest.raises(FileNotFoundError, match="part_0.*Input/output error"):
        train.train_items(folders[:1], root)


def test_part_with_empty_index_accepted_041_r13(tmp_path):
    from uranium import train
    from uranium.shard import INDEX_VERSION, INDEX, index_header

    root, folders = _train_root(tmp_path)
    (folders[1] / INDEX).write_bytes(index_header(INDEX_VERSION))
    got = train.train_items(folders, root)
    assert got and [it.key for it in got] == [it.key for it in train.train_items(folders[:1], root)]


def test_belief_mix_range_and_fingerprint_r5_k260_k203():
    import hashlib
    import json
    from dataclasses import asdict

    from uranium import train

    c = train.TrainCfg()
    d = {k: v for k, v in asdict(c).items() if k not in train.FINGERPRINT_SKIP and k != "belief_mix"}
    old = hashlib.sha256(json.dumps({"train": d, "net": {}, "bins": {}}, sort_keys=True).encode()).hexdigest()
    assert train.fingerprint(c, {}, {}) == old
    assert train.fingerprint(train.TrainCfg(belief_mix=0.5), {}, {}) != old
    assert train.subset_digest(None) == "" and train.fingerprint(c, {}, {}, train.subset_digest(None)) == old == train.fingerprint(c, {}, {}, "", "")
    a, b = train.subset_digest(frozenset({"u1", "u2"})), train.subset_digest(frozenset({"u2", "u1"}))
    assert a == b and a != train.subset_digest(frozenset({"u1"}))
    assert len({old, train.fingerprint(c, {}, {}, a), train.fingerprint(c, {}, {}, "", a), train.fingerprint(c, {}, {}, train.subset_digest(frozenset({"u1"})))}) == 4
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="belief_mix"):
            train.Trainer(train.TrainCfg(belief_mix=bad), [], "cpu", provisional=True)


def test_adam_eps_default_and_fingerprint_041_r3():
    from dataclasses import asdict

    from uranium import train

    c = train.TrainCfg()
    assert c.adam_eps == 1e-8 and train.EPS == 1e-8
    fps = {train.fingerprint(train.TrainCfg(adam_eps=e), {}, {}) for e in (1e-8, 1e-6, 1e-5)}
    assert len(fps) == 3 and train.fingerprint(c, {}, {}) in fps
    assert train.config_digest(asdict(c), {}) != train.config_digest({**asdict(c), "adam_eps": 1e-5}, {})
    for bad in (0.0, -1e-8, float("nan")):
        with pytest.raises(ValueError, match="adam_eps"):
            train.Trainer(train.TrainCfg(adam_eps=bad), [], "cpu", provisional=True)


def test_adam_eps_reaches_optimizer_and_resume_refuses_other_eps_041_r3_041_r40(data, tmp_path):
    a = make(data, adam_eps=1e-6)
    try:
        assert all(g["eps"] == 1e-6 for g in a.opt.param_groups)
        run(a, 1)
        a.save(tmp_path)
        assert json.loads((tmp_path / "train_state.json").read_text(encoding="utf-8"))["train"]["adam_eps"] == 1e-6
    finally:
        a.close()
    b = make(data)
    try:
        assert all(g["eps"] == 1e-8 for g in b.opt.param_groups)
        with pytest.raises(RuntimeError, match="Adam eps 1e-06 in the checkpoint, this run 1e-08"):
            b.load(tmp_path)
    finally:
        b.close()
    c = make(data, adam_eps=1e-6)
    try:
        c.load(tmp_path)
        assert c.step == 1 and all(g["eps"] == 1e-6 for g in c.opt.param_groups)
    finally:
        c.close()


def test_resume_of_checkpoint_without_adam_eps_refused_041_r40(data, tmp_path):
    a = make(data)
    try:
        run(a, 1)
        a.save(tmp_path)
    finally:
        a.close()
    st = tmp_path / "train_state.json"
    meta = json.loads(st.read_text(encoding="utf-8"))
    del meta["train"]["adam_eps"]
    st.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
    b = make(data)
    try:
        with pytest.raises(RuntimeError, match="Adam eps None in the checkpoint, this run 1e-08"):
            b.load(tmp_path)
    finally:
        b.close()


def test_belief_mix_trains_resumes_and_recomputes_r5_k260_k203(data, tmp_path):
    from uranium.model.belief import BeliefTarget
    from uranium.model.core import State
    from uranium.model.stage1 import window_loss

    base = make(data)
    try:
        assert base.weights.mix == 0.0
        run(base, 3)
        wm0 = base.last["wm"]
    finally:
        base.close()
    tr = make(data, belief_mix=0.5)
    try:
        assert tr.weights.mix == 0.5
        want = run(tr, 5)
        assert all(x is not None and math.isfinite(x) for x in want[0])
    finally:
        tr.close()
    a = make(data, belief_mix=0.5)
    try:
        run(a, 3)
        assert a.last["wm"] != wm0
        a.save(tmp_path)
    finally:
        a.close()
    b = make(data, belief_mix=0.5)
    try:
        torch.rand(5)
        b.load(tmp_path)
        assert run(b, 5) == want
    finally:
        b.close()
    from uranium import train

    c = make(data, belief_mix=0.5, subset=train.subset_digest(frozenset({"u1"})))
    try:
        with pytest.raises(RuntimeError, match="resume refused"):
            c.load(tmp_path)
    finally:
        c.close()
    tr = make(data, belief_mix=1.0)
    try:
        win = tr._window()
        m = tr.model
        m.eval()
        drop = torch.zeros(2, 32, dtype=torch.bool)
        res = []
        sample = m.belief.sample
        draws = []

        def counted(*a, **k):
            draws.append(1)
            return sample(*a, **k)

        m.belief.sample = counted
        try:
            for recompute in (True, False):
                m.zero_grad(set_to_none=True)
                torch.manual_seed(11)
                draws.clear()
                g, h, n = tr._zero_state()
                loss, _, _ = window_loss(m, win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop, tr.weights, 16, recompute)
                loss.backward()
                res.append((loss.detach(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, len(draws), torch.rand(3)))
        finally:
            del m.belief.sample
        torch.testing.assert_close(res[0][0], res[1][0], rtol=1e-5, atol=1e-6)
        for k, v in res[1][1].items():
            torch.testing.assert_close(res[0][1][k], v, rtol=1e-4, atol=1e-6)
        assert res[0][2] == res[1][2] == 32 // 16
        torch.testing.assert_close(res[0][3], res[1][3], rtol=0, atol=0)
        bel = m.belief
        rows = 2 * 16
        y = BeliefTarget(win.belief.idx[:, :16].reshape(rows, -1), win.belief.frac[:, :16].reshape(rows, -1), win.belief.mask[:, :16].reshape(rows))
        gr = torch.randn(rows, bel.cond.in_features)
        got = []
        cache: dict = {}
        for _ in range(2):
            torch.manual_seed(3)
            got.append((bel.condition(gr, y, 0.5, cache=cache).detach(), torch.rand(4)))
        assert set(cache) == {"s", "pick", "rng"}
        torch.testing.assert_close(got[0][0], got[1][0], rtol=0, atol=0)
        torch.testing.assert_close(got[0][1], got[1][1], rtol=0, atol=0)
        torch.manual_seed(3)
        torch.testing.assert_close(bel.condition(gr, y, 0.5).detach(), got[0][0], rtol=0, atol=0)
    finally:
        tr.close()


def test_bins_roundtrip_and_belief_reps_036_r6():
    from uranium.shard import wmtargets as wt

    ctx = wt.context()
    try:
        b = wt.provisional_bins(wt.tables_dims(ctx))
    finally:
        ctx.close()
    b2 = wt.Bins.from_dict(b.to_dict())
    assert b2.priv_bins() == b.priv_bins() and b2.self_bins() == b.self_bins()
    nrep = b.belief_nrep()
    assert nrep.shape == (387, max(b.belief_bins()))
    assert float(nrep[0, 0]) == 0.0 and float(nrep[386, 1]) == 1.0
    assert len(b.self_bins()) == 2247 and len(b.priv_bins()) == 383
    assert np.isfinite(nrep.numpy()).all()


PROC_TOTAL = 5


def _spawn(tmp_path, data, tick, *extra, env=None):
    import subprocess
    import sys
    from pathlib import Path

    from test_ckpt_resume import _cfg

    c = _cfg(tmp_path, "pc-a")
    script = Path(__file__).with_name("train_stage1_proc.py")
    cmd = [sys.executable, str(script), "--data", str(data), "--shared", str(c.shared), "--cache", str(c.cache), "--host", "pc-a",
           "--total", str(PROC_TOTAL), "--every", "1", "--tick", str(tick), *extra]
    return subprocess.Popen(cmd, stderr=subprocess.DEVNULL, env=env)


def _proc_result(d, data):
    import train_stage1_proc as tp

    tr = tp.build(data)
    try:
        tr.load(d)
        return list(tr.counters["loss"]), digest(tr)
    finally:
        tr.close()


def _proc_unbroken(data):
    import train_stage1_proc as tp

    tr = tp.build(data)
    try:
        return run(tr, PROC_TOTAL)
    finally:
        tr.close()


@pytest.mark.parametrize("push", ["off", "on"])
def test_killed_training_resumes_bit_equal_k277_032_ac25_061_ac1_r4(tmp_path, data, push):
    import os

    from storage_fake_train import kill_tree
    from test_ckpt_resume import _cfg, _final, _latest, _wait
    from uranium.storage import status
    from uranium.storage.session import ASYNC_PUSH

    want = _proc_unbroken(data)
    c = _cfg(tmp_path, "pc-a")
    env = {**os.environ, ASYNC_PUSH: push}
    p = _spawn(tmp_path, data, 1.0, env=env)
    _wait("a pushed checkpoint", 300, lambda: _latest(c) >= 2)
    kill_tree(p)
    before = _latest(c)
    assert 2 <= before < PROC_TOTAL and not status.is_done(c, "r")
    assert _spawn(tmp_path, data, 0.0, env=env).wait(timeout=600) == 0
    assert status.is_done(c, "r")
    st, d = _final(c)
    assert st["step"] == PROC_TOTAL
    assert _proc_result(d, data) == want
    starts = [x["step"] for x in status.read_devices(c, "r") if x["event"] == "start"]
    assert starts[0] == 0 and len(starts) == 2
    assert starts[1] == before if push == "off" else before <= starts[1] <= before + 1


def test_killed_during_async_push_resumes_bit_equal_061_r4_r11_ac2(tmp_path, data):
    import os

    from storage_fake_train import kill_tree
    from test_ckpt_resume import _cfg, _final, _latest, _wait
    from uranium.storage import status
    from uranium.storage.manifest import verify_dir
    from uranium.storage.session import ASYNC_PUSH

    want = _proc_unbroken(data)
    c = _cfg(tmp_path, "pc-a")
    marks = tmp_path / "marks"
    marks.mkdir()
    env = {**os.environ, ASYNC_PUSH: "on"}

    def step() -> int:
        try:
            return int((marks / "step").read_text())
        except (OSError, ValueError):
            return 0

    p = _spawn(tmp_path, data, 0.0, "--hold-push-from", "2", "--marks", str(marks), env=env)
    try:
        _wait("the held push of ckpt 2", 300, lambda: (marks / "pushing-2").exists())
        _wait("training past the held push", 300, lambda: step() >= 3)
    finally:
        kill_tree(p)
    run_dir = c.shared / "checkpoints" / "r"
    assert _latest(c) == 1 and not (run_dir / "ckpt-2").exists()
    assert any(n.startswith("ckpt-2.tmp-") for n in os.listdir(run_dir))
    verify_dir(run_dir / "ckpt-1")
    assert not status.is_done(c, "r")
    assert _spawn(tmp_path, data, 0.0, env=env).wait(timeout=600) == 0
    assert status.is_done(c, "r")
    st, d = _final(c)
    assert st["step"] == PROC_TOTAL
    assert _proc_result(d, data) == want
    starts = [x["step"] for x in status.read_devices(c, "r") if x["event"] == "start"]
    assert starts == [0, 2]


def test_stop_file_checkpoints_releases_and_resumes_k453_041_r40(tmp_path, data):
    from test_ckpt_resume import _cfg, _final, _latest, _wait
    from uranium.storage import status
    from uranium.storage.lock import peek_lock

    want = _proc_unbroken(data)
    c = _cfg(tmp_path, "pc-a")
    flag = tmp_path / "STOP"
    p = _spawn(tmp_path, data, 1.0, "--stop-file", str(flag))
    _wait("a pushed checkpoint", 300, lambda: _latest(c) >= 1)
    flag.write_text("")
    assert p.wait(timeout=600) == 0
    at = _latest(c)
    assert at < PROC_TOTAL and not status.is_done(c, "r") and peek_lock(c, "r") is None
    stops = [x for x in status.read_devices(c, "r") if x["event"] == "stop"]
    assert stops[-1]["reason"] == "stop-file" and stops[-1]["step"] == at
    flag.unlink()
    assert _spawn(tmp_path, data, 0.0, "--stop-file", str(flag)).wait(timeout=600) == 0
    st, d = _final(c)
    assert st["step"] == PROC_TOTAL and status.is_done(c, "r")
    assert _proc_result(d, data) == want


def test_loss_curve_compare_frame_032_r19(tmp_path):
    import json

    from uranium import train

    def curve(path, off):
        rows = [{"loss": 10 - 0.1 * i + off, "wm": 6 - 0.05 * i + off, "belief": 3 - 0.03 * i, "recon": 1.0} for i in range(30)]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    base, near, far, noise = curve(tmp_path / "a", 0.0), curve(tmp_path / "b", 0.001), curve(tmp_path / "c", 0.5), curve(tmp_path / "d", 0.01)
    assert train.compare_main([str(base), str(near), "--noise", str(noise)]) == 0
    assert train.compare_main([str(base), str(far), "--noise", str(noise)]) == 1
    res = train.compare_curves(train.read_curve(base), train.read_curve(far))
    assert res["loss"]["max_diff"] == pytest.approx(0.5) and "within" not in res
    with pytest.raises(ValueError, match="30"):
        train.compare_curves(train.read_curve(base)[:10], train.read_curve(far))


def test_map_summary_from_obs_equals_cpp_self_map_035_r8(data):
    from uranium import wmlabel
    from uranium.shard import trainfeed as tfm

    tr = make(data, augment=False)
    try:
        tr.start()
        main = tr._main()
        ms = torch.cat([main.map_summary(a, a + 16) for a in range(0, 32, 16)], 1).numpy()
        rows = main.rows
        ok = (rows["flags"] & tfm.ROW_VALID) != 0
        ids = rows["item"][ok].astype(np.int64)
        uniq, inv = np.unique(ids, return_inverse=True)
        games = [tr.cache.get(tr.feed.items[int(i)]) for i in uniq]
        got = wmlabel.targets(tr.ctx, games, inv.astype(np.uint32), rows["step"][ok], want=("self_map",))["self_map"]
        assert ok.sum() > 10
        assert ms[ok].tobytes() == got.reshape(got.shape[0], -1).tobytes()
    finally:
        tr.close()


def _full_window(tr):
    from uranium import train
    from uranium.shard import wmtargets as wt

    tr.start()
    main = tr._main()
    la = tr._lookahead()
    rows = np.concatenate([main.rows, la.rows], 1)
    raw = wt.window_targets(tr.cache, tr.bins, tr.feed.items, rows, threads=1)
    tr._flipped_map(main, la, rows, raw)
    win = train.make_window(main, la, raw, rows, tr.reach, tr.device)
    t = win.tgt
    ms = torch.cat([main.map_summary(0, 16), main.map_summary(16, 32)], 1).numpy()
    return rows, {k: getattr(t, k).cpu().numpy() for k in t.__dataclass_fields__}, win.acts.cell.cpu().numpy(), ms, _label_cells(tr, main)


def _label_cells(tr, main):
    from uranium.model.heads import coarse_label

    net = tr.model.net
    ob = main.obs(0, main.steps)
    got = coarse_label(main.actions(0, main.steps), net.table, ob.entity_cell, net.cfg.input.map_size, net.cfg.heads.imagine_grid, ob.entity_mask)
    return got.view(main.lanes, main.steps).cpu().numpy()


def _flip_blocks(m: np.ndarray, sym: int, nb: int) -> np.ndarray:
    from uranium import feat

    g = m.reshape(-1, 8, 8).copy()
    out = g.copy()
    if sym & feat.FLIP_X:
        out[:, :, :nb] = g[:, :, :nb][:, :, ::-1]
    g = out.copy()
    if sym & feat.FLIP_Y:
        out[:, :nb, :] = g[:, :nb, :][:, ::-1, :]
    return out.reshape(m.shape)


def test_augmented_targets_invariant_parts_and_flipped_map_035_r8_030_ac4(data):
    plain, aug = make(data, augment=False), make(data, augment=True)
    try:
        rp, tp, cp, mp, lp = _full_window(plain)
        ra, ta, ca, ma, la = _full_window(aug)
        ok = tp["valid"]
        assert np.array_equal(ok, ta["valid"]) and np.array_equal(rp["item"], ra["item"])
        n_map = aug.n_map
        for k in ("priv_idx", "priv_frac", "event", "terminal", "amask", "outcome", "outcome_ok", "first", "iron"):
            assert np.array_equal(tp[k][ok], ta[k][ok]), k
        assert np.array_equal(tp["self_idx"][ok][:, :-n_map], ta["self_idx"][ok][:, :-n_map])
        sym = ra["sym"]
        assert not rp["sym"].any() and ((sym != 0) & ok).sum() > 5
        nb = 96 // 16
        main_ok = ok[:, :32]
        flips = 0
        for lane in range(2):
            for s in range(32):
                if not main_ok[lane, s]:
                    continue
                sy = int(sym[lane, s])
                want = _flip_blocks(mp[lane, s], sy, nb)
                assert want.tobytes() == ma[lane, s].tobytes(), (lane, s, sy)
                b = aug.map_bins.bin(want[None], threads=1)[0][0]
                assert np.array_equal(ta["self_idx"][lane, s, -n_map:], b)
                flips += sy != 0
        assert flips > 3
        loc = main_ok & (lp != 64)
        assert loc.sum() > 3 and ((ca[:, :32] != cp[:, :32]) & loc).any()
        assert np.array_equal(cp[:, :32][main_ok], lp[main_ok]) and np.array_equal(ca[:, :32][main_ok], la[main_ok])
    finally:
        plain.close()
        aug.close()


def test_dropout_on_segment_recompute_equals_no_recompute_032_r19(data):
    from uranium.model.core import State
    from uranium.model.stage1 import window_loss

    tr = make(data)
    try:
        win = tr._window()
        m = tr.model
        m.train()
        drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
        res = []
        for recompute in (True, False):
            m.zero_grad(set_to_none=True)
            torch.manual_seed(77)
            g, h, n = tr._zero_state()
            loss, _, _ = window_loss(m, win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop, tr.weights, 16, recompute)
            loss.backward()
            res.append((loss.detach(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}))
        torch.testing.assert_close(res[0][0], res[1][0], rtol=0, atol=0)
        for k, v in res[0][1].items():
            torch.testing.assert_close(v, res[1][1][k], rtol=1e-6, atol=1e-8)
        assert m.net.encoder.entity.layers[0].ffn is not None
    finally:
        tr.close()


def test_grad_terms_recorded_without_changing_training_035_r5_k254(data):
    a = make(data, grad_terms_every=1)
    try:
        ra = run(a, 2)
        gt = a.last["grad_terms"]
        last, n = dict(a.last), len(a.counters["grad_terms"])
    finally:
        a.close()
    b = make(data, grad_terms_every=0)
    try:
        rb = run(b, 2)
        assert "grad_terms" not in b.last
    finally:
        b.close()
    assert ra == rb
    assert set(gt) == {"latent", "self", "priv", "event", "outcome", "terminal", "mask", "belief", "recon"}
    assert set(last["grad_term_loss"]) == set(gt) and all(math.isfinite(v) for v in last["grad_term_loss"].values())
    sizes = last["update_over_lr"]
    assert {"net.encoder", "net.core"} <= set(sizes) and sum(v["params"] for v in sizes.values()) == sum(
        p.numel() for p in a.params)
    assert all(math.isfinite(v["rms_over_lr"]) for v in sizes.values())
    assert sizes["net.encoder"]["update_over_lr"] > 0 and sizes["net.core"]["update_over_lr"] > 0 and sizes["net.heads"]["update_over_lr"] == 0.0
    assert gt["latent"] > 0 and gt["belief"] > 0 and gt["recon"] > 0 and gt["outcome"] == 0.0
    assert last["grad_ratio"] > 1.0 and isinstance(last["grad_ratio_over_10"], bool) and n == 2


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_simnorm_log_fields_and_training_bit_equal_035_r13(data, monkeypatch, graph):
    from uranium.model import stage1
    from uranium.model.core import State

    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
    real = stage1.simnorm_parts
    got = {}
    for on in (True, False):
        monkeypatch.setattr(stage1, "simnorm_parts", real if on else (lambda *a, **k: {}))
        tr = make(data)
        try:
            win = tr._window()
            m = tr.model
            m.zero_grad(set_to_none=True)
            g, h, n = tr._zero_state()
            drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
            torch.manual_seed(7)
            loss, parts, _ = stage1.window_loss(m, win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop, tr.weights, 16, True)
            loss.backward()
            grads = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
            assert (stage1.SIMNORM in parts) == on
            m.zero_grad(set_to_none=True)
        finally:
            tr.close()
        tr = make(data)
        try:
            losses, dg = run(tr, 3)
            last = dict(tr.last)
        finally:
            tr.close()
        got[on] = (loss.detach(), grads, losses, dg, last)
    a, b = got[True], got[False]
    assert torch.equal(a[0], b[0]) and a[1].keys() == b[1].keys()
    assert all(torch.equal(v, b[1][k]) for k, v in a[1].items())
    assert a[2] == b[2] and a[3] == b[3]
    assert "simnorm" not in b[4]
    sn = a[4]["simnorm"]
    assert list(sn) == ["enc", "wm1", "wm8", "wm32"]
    for site in sn.values():
        assert set(site) == {"max_p", "entropy", "sat", "logit_std"}
        assert 0.125 - 1e-6 <= site["max_p"] <= 1.0 and 0.0 <= site["entropy"] <= 1.0 + 1e-6 and 0.0 <= site["sat"] <= 1.0
        assert site["logit_std"] >= 0.0
    json.dumps(a[4])


@pytest.mark.gpu
@pytest.mark.parametrize("graph,compiled", [("on", "default"), ("on", "off"), ("manual", "default")])
def test_simnorm_log_training_unchanged_graph_compile_gpu_035_r13(data, monkeypatch, graph, compiled):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    import importlib.util

    if compiled != "off" and importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", compiled)
    real = stage1.simnorm_parts
    got = {}
    for on in (True, False):
        _fresh_compile(monkeypatch)
        monkeypatch.setattr(stage1, "simnorm_parts", real if on else (lambda *a, **k: {}))
        tr = make(data, "cuda", grad_terms_every=0)
        try:
            norms = []
            while tr.step < 3:
                assert tr.train()
                norms.append(tr.last["grad_norm"])
            got[on] = (list(tr.counters["loss"]), norms, {k: v.float().cpu() for k, v in tr.model.state_dict().items()}, dict(tr.last))
        finally:
            tr.close()
    a, b = got[True], got[False]
    assert a[0] == b[0] and a[1] == b[1]
    for k, v in b[2].items():
        assert float((a[2][k] - v).abs().max()) <= 1e-6 * max(float(v.abs().max()), 1e-12), k
    assert list(a[3]["simnorm"]) == ["enc", "wm1", "wm8", "wm32"] and "simnorm" not in b[3]
    assert all(v["max_p"] is not None and 0.0 <= v["sat"] <= 1.0 for v in a[3]["simnorm"].values())


def test_grad_terms_use_run_segment_041_r17_035_r5(data, monkeypatch):
    from uranium.model import stage1

    real = stage1.window_loss
    segs = []

    def spy(*a, **k):
        if k.get("with_terms"):
            segs.append(a[5])
        return real(*a, **k)

    monkeypatch.setattr(stage1, "window_loss", spy)
    monkeypatch.setenv(stage1.TRAIN_GRAPH_SEGMENT, "8")
    for mode, want in (("off", 16), ("manual", 16), ("on", 8)):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
        segs.clear()
        tr = make(data, grad_terms_every=1)
        try:
            run(tr, 1)
        finally:
            tr.close()
        assert segs and set(segs) == {want}, mode


def test_more_epochs_resume_and_auto_decay_k266_k323(data, tmp_path):
    from uranium import train

    one = make(data, epochs=1)
    try:
        while one.train():
            pass
        n = one.step
        one.save(tmp_path)
        assert one.per_epoch >= 1 and one.decay == max(1, math.ceil(0.05 * one.per_epoch))
    finally:
        one.close()
    two = make(data, epochs=2)
    try:
        two.load(tmp_path)
        assert two.step == n
        while two.train():
            pass
        got = (two.step, list(two.counters["loss"]), digest(two))
    finally:
        two.close()
    full = make(data, epochs=2)
    try:
        while full.train():
            pass
        want = (full.step, list(full.counters["loss"]), digest(full))
    finally:
        full.close()
    assert got == want and got[0] > n
    c = train.TrainCfg(decay_start=10, decay_updates=0, lr=1.0, min_lr=0.0)
    assert train.decay_len(c, 400) == 20 and train.lr_at(c, 20, 20) == pytest.approx(0.5)


def test_schema_mismatch_refused_and_weights_safetensors_032_r6_061_r10(data, tmp_path):
    import json

    from uranium import train
    from uranium.model.belief import BeliefConfig

    a = make(data)
    try:
        run(a, 1)
        a.save(tmp_path)
        (tmp_path / "again").mkdir()
        train.save_model(a.model, tmp_path / "again" / train.MODEL)
    finally:
        a.close()
    assert (tmp_path / train.MODEL).read_bytes() == (tmp_path / "again" / train.MODEL).read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == sorted([train.MODEL, train.OPTIM, train.LANES, train.STATE, train.BINS])
    from safetensors.torch import load_file

    opt = load_file(str(tmp_path / train.OPTIM))
    names = {n for n, p in a.model.named_parameters() if p.requires_grad and p.grad is not None}
    assert {k.rsplit(".", 1)[0] for k in opt} == names and len(names) > 100 and {k.rsplit(".", 1)[1] for k in opt} == {"step", "exp_avg", "exp_avg_sq"}
    st = json.loads((tmp_path / train.STATE).read_text())
    assert st["wm_config"]["distances"] == [1, 8, 32] and st["belief_config"] == BELIEF
    assert st["model_sizes"]["belief_shape"] == {"d": 32, "blocks": 1, "tokens_n": a.model.belief.n_tok}
    from uranium.diag.gate.load import model_settings

    wm_cfg, bel = model_settings(st, None, None, tmp_path)
    assert wm_cfg == a.model.wm.cfg and bel == BELIEF and BeliefConfig.from_net(a.model.net.cfg, **bel) == a.model.belief.cfg
    sz = st["model_sizes"]
    assert sz["self_bins"] == sum(a.bins.self_bins()) and sz["belief"] == sum(p.numel() for p in a.model.belief.parameters())
    assert st["bins_sha256"] == train.bins_digest(a.bins) and len(st["bins_sha256"]) == 64
    assert st["version"] == train.VERSION == 3
    bad = [({"feature_schema": st["feature_schema"] + 1}, "032-R6"), ({"version": 1}, "version 1"), ({"version": 2}, "version 2"),
           ({"wm_config": {**st["wm_config"], "distances": [1, 8]}}, "wm_config"), ({"belief_config": {**st["belief_config"], "blocks": 99}}, "belief_config"),
           ({"belief_config": {**st["belief_config"], "tokens_n": 46}}, "belief_config")]
    b = make(data)
    try:
        for change, msg in bad:
            (tmp_path / train.STATE).write_text(json.dumps({**st, **change}))
            with pytest.raises(RuntimeError, match=msg):
                b.load(tmp_path)
        (tmp_path / train.STATE).write_text(json.dumps(st))
        b.load(tmp_path)
    finally:
        b.close()


def test_alloc_conf_default_only_when_unset_on_cuda_user_2026_12_12(monkeypatch, tmp_path):
    from uranium import train

    env = {}
    want = "expandable_segments:True,pinned_max_round_threshold_mb:8"
    assert train.alloc_default(env) == want and env == {train.ALLOC_CONF: want}
    env = {train.ALLOC_CONF: "max_split_size_mb:512"}
    assert train.alloc_default(env) == "max_split_size_mb:512"
    missing = str(tmp_path / "none.toml")
    for k in (*train.CUDA_TRAIN_DEFAULTS, *train.STAGE1_CUDA_DEFAULTS, train.ALLOC_CONF):
        monkeypatch.setenv(k, "unset")
        monkeypatch.delenv(k)
    with pytest.raises(FileNotFoundError):
        train.main(["--run", "x", "--config", missing, "--backend", "cpu"])
    assert train.ALLOC_CONF not in __import__("os").environ
    with pytest.raises(FileNotFoundError):
        train.main(["--run", "x", "--config", missing])
    assert __import__("os").environ[train.ALLOC_CONF] == want
    monkeypatch.setenv(train.ALLOC_CONF, "max_split_size_mb:512")
    with pytest.raises(FileNotFoundError):
        train.main(["--run", "x", "--config", missing])
    assert __import__("os").environ[train.ALLOC_CONF] == "max_split_size_mb:512"


def test_train_speed_defaults_only_when_unset_on_cuda_k485(monkeypatch, tmp_path):
    import os

    from uranium import train

    env = {}
    assert train.train_defaults(env) == {"URANIUM_TRAIN_COMPILE": "default", "URANIUM_FEED_HOST": "on", "URANIUM_TRAIN_ASYNC_PUSH": "on"}
    assert env == train.CUDA_TRAIN_DEFAULTS
    env = {"URANIUM_TRAIN_COMPILE": "off", "URANIUM_FEED_HOST": "off", "URANIUM_TRAIN_ASYNC_PUSH": "off"}
    assert train.train_defaults(env) == {"URANIUM_TRAIN_COMPILE": "off", "URANIUM_FEED_HOST": "off", "URANIUM_TRAIN_ASYNC_PUSH": "off"}
    missing = str(tmp_path / "none.toml")
    for k in (*train.CUDA_TRAIN_DEFAULTS, *train.STAGE1_CUDA_DEFAULTS, train.ALLOC_CONF):
        monkeypatch.setenv(k, "unset")
        monkeypatch.delenv(k)
    with pytest.raises(FileNotFoundError):
        train.main(["--run", "x", "--config", missing, "--backend", "cpu"])
    assert not any(k in os.environ for k in (*train.CUDA_TRAIN_DEFAULTS, *train.STAGE1_CUDA_DEFAULTS))
    monkeypatch.setenv("URANIUM_FEED_HOST", "off")
    with pytest.raises(FileNotFoundError):
        train.main(["--run", "x", "--config", missing])
    assert os.environ["URANIUM_TRAIN_COMPILE"] == "default" and os.environ["URANIUM_FEED_HOST"] == "off"
    assert os.environ["URANIUM_TRAIN_ASYNC_PUSH"] == "on"


def test_stage1_graph_defaults_only_when_unset_on_cuda_k515(monkeypatch, tmp_path):
    import os

    from uranium import train
    from uranium.model import stage1

    env = {}
    assert train.stage1_defaults(env) == env == train.STAGE1_CUDA_DEFAULTS
    assert env["URANIUM_TRAIN_GRAPH"] == "on" and env["URANIUM_TRAIN_PAD_ENTITIES"] == "64"
    off = {"URANIUM_TRAIN_GRAPH": "off", "URANIUM_TRAIN_PAD_ENTITIES": "off"}
    env = dict(off)
    assert train.stage1_defaults(env) == {**train.STAGE1_CUDA_DEFAULTS, **off}
    assert stage1.TRAIN_GRAPH in train.STAGE1_CUDA_DEFAULTS
    missing = str(tmp_path / "none.toml")
    for k in (*train.CUDA_TRAIN_DEFAULTS, *train.STAGE1_CUDA_DEFAULTS, train.ALLOC_CONF):
        monkeypatch.setenv(k, "unset")
        monkeypatch.delenv(k)
    with pytest.raises(FileNotFoundError):
        train.main(["--run", "x", "--config", missing, "--backend", "cpu"])
    assert not any(k in os.environ for k in train.STAGE1_CUDA_DEFAULTS)
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "off")
    with pytest.raises(FileNotFoundError):
        train.main(["--run", "x", "--config", missing])
    assert os.environ[stage1.TRAIN_GRAPH] == "off" and os.environ[train.PAD_ENTITIES] == "64"


def test_stage1_speed_defaults_are_the_measured_set_032_r19():
    from uranium import device, train

    third = {"URANIUM_TRAIN_STATE_FORWARD": "on", "URANIUM_TRAIN_WGRAD_BATCH": "on", "URANIUM_TRAIN_WGRAD_SEGMENTS": "4", "URANIUM_TRAIN_KEEP_LINEAR": "on",
             "URANIUM_TRAIN_BF16_WEIGHTS": "on", "URANIUM_TRAIN_COMPILE_ENCODER": "on", "URANIUM_TRAIN_COMPILE_EMA": "on", "URANIUM_TRAIN_EMA_GROUP": "32",
             "URANIUM_TRAIN_ENTITY_SPLIT": "2", "URANIUM_TRAIN_SPLIT_FLOOR": "192", "URANIUM_TRAIN_COPY_AHEAD": "on", "URANIUM_BELIEF_SELECT": "on",
             "URANIUM_ATTN_TC": "on", "URANIUM_BELIEF_LOOP": "fused", "URANIUM_BELIEF_TC": "on"}
    fourth = {"URANIUM_TRAIN_BELIEF_BATCH": "4", "URANIUM_DROP_MASK": "fused", "URANIUM_FEED_MAP": "fused", "URANIUM_TRAIN_MAP_SUMMARY": "host",
              "URANIUM_TRAIN_POS_GATHER": "on", "URANIUM_STEM_PAD": "on", "URANIUM_TRAIN_EMA_SPAN": "4", "URANIUM_TRAIN_WRITE_ROWS": "on"}
    graph = {"URANIUM_TRAIN_GRAPH": "on", "URANIUM_TRAIN_PAD_ENTITIES": "64"}
    assert train.STAGE1_CUDA_DEFAULTS == {**graph, **third, **fourth} and train.STAGE2_CUDA_DEFAULTS == graph
    assert not {*third, *fourth, "URANIUM_TRAIN_TERMS_ONCE", train.PREFETCH} & {*train.CUDA_TRAIN_DEFAULTS, *device.IMPL_DEFAULTS["cuda"]}
    assert not {"URANIUM_TRAIN_TERMS_ONCE", train.PREFETCH} & train.STAGE1_CUDA_DEFAULTS.keys()
    assert device.INFER_DEFAULTS == {"cuda": {"URANIUM_BELIEF_LOOP": "fused", "URANIUM_SELECT_LOOP": "fused"}}


def test_stage1_defaults_keep_a_full_environment_032_r19():
    from uranium import train

    env = {**train.STAGE1_CUDA_DEFAULTS, "URANIUM_TRAIN_WGRAD_SEGMENTS": "16", "URANIUM_STEM_PAD": "off", "URANIUM_DROP_MASK": "torch"}
    before = dict(env)
    assert train.stage1_defaults(env) == before and env == before


@pytest.mark.parametrize("off,also", [
    ({"URANIUM_TRAIN_STATE_FORWARD": "off"}, {"URANIUM_TRAIN_KEEP_LINEAR", "URANIUM_TRAIN_BELIEF_BATCH"}),
    ({"URANIUM_TRAIN_STATE_FORWARD": ""}, {"URANIUM_TRAIN_KEEP_LINEAR", "URANIUM_TRAIN_BELIEF_BATCH"}),
    ({"URANIUM_TRAIN_WGRAD_BATCH": "off", "URANIUM_TRAIN_WGRAD_SEGMENTS": "off"}, {"URANIUM_TRAIN_KEEP_LINEAR"}),
    ({"URANIUM_TRAIN_WGRAD_BATCH": "off"}, set()),
    ({"URANIUM_TRAIN_WGRAD_SEGMENTS": "off"}, set()),
    ({"URANIUM_BELIEF_LOOP": "torch"}, {"URANIUM_TRAIN_BELIEF_BATCH"}),
])
def test_switching_one_default_off_drops_the_ones_that_need_it_032_r19(off, also):
    from uranium import train

    env = dict(off)
    train.stage1_defaults(env)
    assert env == {**train.STAGE1_CUDA_DEFAULTS, **dict.fromkeys(also, "off"), **off}
    env = {**off, **{k: train.STAGE1_CUDA_DEFAULTS[k] for k in also}}
    assert train.stage1_defaults(env) == {**train.STAGE1_CUDA_DEFAULTS, **off}


@pytest.mark.parametrize("belief,fits", [({}, True), ({"size": "S"}, True), ({"cond": "prepend"}, True), ({"size": "L"}, False), ({"cond": "cross5"}, False),
                                         ({"tokens": "value"}, False)])
def test_batch_default_only_where_the_belief_kernel_runs_032_r19(belief, fits):
    from uranium import train

    env = {}
    train.stage1_defaults(env)
    assert train.batch_default_fits({"belief": belief}, env) is fits
    assert env == {**train.STAGE1_CUDA_DEFAULTS, **({} if fits else {"URANIUM_TRAIN_BELIEF_BATCH": "off"})}


@pytest.mark.parametrize("given,want", [(None, "off"), ("8", "8"), ("", "")])
def test_train_drops_only_an_unset_batch_default_032_r19(monkeypatch, tmp_path, given, want):
    import os

    from uranium import train
    from uranium.storage.config import StorageConfig

    class Stop(Exception):
        pass

    def stop():
        raise Stop

    cfg = tmp_path / "c.toml"
    cfg.write_text("[train]\n[data]\nroot = 'x'\n[net]\nbelief.size = 'L'\n", encoding="utf-8")
    monkeypatch.setattr(StorageConfig, "from_env", stop)
    monkeypatch.delenv("URANIUM_TRAIN_BELIEF_BATCH", raising=False)
    if given is not None:
        monkeypatch.setenv("URANIUM_TRAIN_BELIEF_BATCH", given)
    with pytest.raises(Stop):
        train.main(["--run", "x", "--config", str(cfg)])
    assert os.environ["URANIUM_TRAIN_BELIEF_BATCH"] == want


def test_graph_segment_only_with_graph_on_041_r17(monkeypatch):
    from uranium.model import stage1

    monkeypatch.delenv(stage1.TRAIN_GRAPH_SEGMENT, raising=False)
    for mode in ("off", "manual"):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
        assert stage1.train_segment(16) == 16
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    assert stage1.train_segment(16) == 16 and stage1.train_segment(8) == 8
    monkeypatch.setenv(stage1.TRAIN_GRAPH_SEGMENT, "8")
    assert stage1.train_segment(16) == 8 and stage1.train_segment(8) == 8
    monkeypatch.setenv(stage1.TRAIN_GRAPH_SEGMENT, "16")
    assert stage1.train_segment(16) == 16 and stage1.train_segment(8) == 8
    monkeypatch.setenv(stage1.TRAIN_GRAPH_SEGMENT, "4")
    with pytest.raises(ValueError):
        stage1.train_segment(16)


def test_graph_on_cpu_segment_8_close_loss_same_fingerprint_041_r17(data, tmp_path, monkeypatch):
    import json

    from uranium import train
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH_SEGMENT, "8")
    out = {}
    for mode in ("off", "on"):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
        tr = make(data)
        try:
            loss, _ = run(tr, 2)
            d = tmp_path / mode
            d.mkdir()
            tr.save(d)
            meta = json.loads((d / train.STATE).read_text(encoding="utf-8"))
            out[mode] = (loss, tr.fp, meta["recompute"])
        finally:
            tr.close()
    assert out["off"][2] == "segment 16" and out["on"][2] == "segment 8 (manual, config 16)"
    assert out["off"][1] == out["on"][1]
    assert out["on"][0] == pytest.approx(out["off"][0], rel=1e-5)


def test_nonfinite_lane_state_reset_and_logged_o1(data):
    tr = make(data)
    try:
        run(tr, 1)
        g, h, n = tr.state
        tr.state = (torch.full_like(g, float("nan")), h, n)
        assert tr.train()
        assert tr.last["skipped"] and tr.last["lane_resets"] == 2 and tr.counters["lane_resets"] == 2
        assert torch.isfinite(tr.state[0]).all()
        assert tr.train() and not tr.last["skipped"]
    finally:
        tr.close()


def _weights(tr) -> str:
    return ckpt.digest({"model": tr.model.state_dict(), "opt": tr.opt.state_dict(), "ema": tr.model.wm.ema.enc.state_dict()})


def test_skip_norm_rule_041_r3_041_ac13_k545():
    from uranium import train

    assert train.SKIP_NORM == 1e3
    assert train.skip_norm(float("nan")) and train.skip_norm(float("inf")) and train.skip_norm(1000.001)
    assert not train.skip_norm(1e3) and not train.skip_norm(0.5) and not train.skip_norm(0.0)


@pytest.mark.parametrize("cause", ["over", "nonfinite"])
def test_bad_grad_norm_skips_whole_update_041_r3_041_ac13_k545(data, monkeypatch, cause):
    from uranium import train

    ref = make(data)
    try:
        run(ref, 2)
        want = (ref.pos_before, [t.clone() for t in ref.state], ref.last["lr"])
    finally:
        ref.close()
    tr = make(data)
    try:
        run(tr, 1)
        before = _weights(tr)
        if cause == "over":
            monkeypatch.setattr(train, "SKIP_NORM", 0.0)
        else:
            clip = torch.nn.utils.clip_grad_norm_
            monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: clip(*a, **k) * float("nan"))
        assert tr.train()
        last = tr.last
        assert last["skipped"] and tr.step == 2 and _weights(tr) == before
        assert math.isfinite(last["grad_norm"]) == (cause == "over")
        assert tr.counters["skipped"] == 1 and tr.counters["skipped_norm"] == 1 and math.isfinite(tr.counters["loss"][-1])
        assert tr.pos_before == want[0] and last["lr"] == want[2]
        assert all(torch.equal(a, b) for a, b in zip(tr.state, want[1]))
        monkeypatch.undo()
        assert tr.train() and not tr.last["skipped"] and _weights(tr) != before
        assert tr.counters["skipped"] == 1 and tr.counters["skipped_norm"] == 1
    finally:
        tr.close()


def _force_skips(monkeypatch, steps):
    from uranium import train

    cur = {}
    lr_now, rule = train.Trainer.lr_now, train.skip_norm

    def tracked(self):
        cur["step"] = self.step
        return lr_now(self)

    monkeypatch.setattr(train.Trainer, "lr_now", tracked)
    monkeypatch.setattr(train, "skip_norm", lambda norm: cur["step"] in steps or rule(norm))


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_resume_with_skipped_updates_bit_equal_041_r3_041_ac13_041_r40(data, tmp_path, monkeypatch, graph):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
    plain = make(data)
    try:
        base = run(plain, 5)
    finally:
        plain.close()
    _force_skips(monkeypatch, (1, 3))

    def finish(tr):
        return (*run(tr, 5), tr.counters["skipped"], tr.counters["skipped_norm"])

    tr = make(data)
    try:
        want = finish(tr)
    finally:
        tr.close()
    assert want[2:] == (2, 2) and want[0][:2] == base[0][:2] and want[1] != base[1]
    for n in (1, 2, 4):
        a = make(data)
        try:
            run(a, n)
            d = tmp_path / f"ck{n}"
            d.mkdir()
            a.save(d)
        finally:
            a.close()
        b = make(data)
        try:
            b.load(d)
            got = finish(b)
        finally:
            b.close()
        assert got == want, n


@pytest.mark.gpu
def test_skip_with_nan_grads_graph_on_gpu_041_r3_041_ac13(data, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    _force_skips(monkeypatch, (1,))
    clip = torch.nn.utils.clip_grad_norm_
    out = {}
    for poison in (False, True):
        tr = make(data, "cuda", grad_terms_every=0)

        def poisoned(ps, *a, **k):
            n = clip(ps, *a, **k)
            if poison and tr.step == 1:
                torch._foreach_mul_([p.grad for p in ps if p.grad is not None], float("nan"))
            return n

        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", poisoned)
        try:
            run(tr, 1)
            before = _weights(tr)
            assert tr.train() and tr.last["skipped"] and _weights(tr) == before
            loss = run(tr, 4)[0]
            assert not tr.last["skipped"] and tr.counters["skipped"] == 1
            out[poison] = (loss, {k: v.float().cpu() for k, v in tr.model.state_dict().items()})
        finally:
            tr.close()
    assert out[True][0] == out[False][0]
    for k, v in out[False][1].items():
        got = out[True][1][k]
        assert torch.isfinite(got).all() and float((got - v).abs().max()) <= 1e-6 * max(float(v.abs().max()), 1e-12), k


@pytest.mark.gpu
def test_skip_diagnostic_graph_on_gpu_replays_window_041_r3_041_ac15_k544(data, tmp_path, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from uranium import train
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")
    _force_skips(monkeypatch, (1,))
    diag, ck = tmp_path / "diag", tmp_path / "ck1"
    ck.mkdir()
    torch.cuda.reset_peak_memory_stats()
    tr = make(data, "cuda", grad_terms_every=0)
    seen = {}
    try:
        tr.diag = diag
        while tr.step < 3:
            assert tr.train()
            seen[tr.step] = (tr.last["loss"], tr.last["grad_norm"], [x.clone() for x in tr.state], tr.pos_before, tr.last.get("diag"), tr.last["skipped"])
            if tr.step == 1:
                tr.save(ck)
        peak = {"train": torch.cuda.max_memory_allocated()}
    finally:
        tr.close()
    assert [seen[u][4:] for u in (1, 2, 3)] == [(None, False), ("skip-00000002", True), (None, False)]
    d = diag / "skip-00000002"
    assert [p.name for p in diag.iterdir()] == [d.name]
    assert sorted(p.name for p in d.iterdir()) == sorted([train.MODEL, train.LANES, train.STATE, train.BINS])
    loss, norm, state, pos = seen[2][:4]
    got = {}
    load_optimizer = train.load_optimizer
    for name, src in (("checkpoint", ck), ("diag", d)):
        monkeypatch.setattr(train, "load_optimizer", load_optimizer if name == "checkpoint" else (lambda *a, **k: None))
        torch.cuda.reset_peak_memory_stats()
        b = make(data, "cuda", grad_terms_every=0)
        try:
            b.load(src)
            assert b.step == 1 and b.train() and b.last["skipped"] and b.pos_before == pos
            lanes = max(float((x.float() - y.float()).abs().max()) for x, y in zip(b.state, state))
            got[name] = (b.last["loss"], b.last["grad_norm"], lanes)
            peak[name] = torch.cuda.max_memory_allocated()
        finally:
            b.close()
    print(f"GPU_DIAG update 2 train loss {loss!r} grad_norm {norm!r}; replay {got}; peak MiB " + ", ".join(f"{k} {v / 2**20:.1f}" for k, v in peak.items()))
    for name, (l, n, lanes) in got.items():
        assert abs(l - loss) <= 1e-5 * max(abs(loss), 1.0), name
        assert abs(n - norm) <= 1e-3 * max(abs(norm), 1.0) and lanes <= 1e-3, name


@pytest.mark.parametrize("prefetch", ["off", "on"])
def test_skip_diagnostic_saved_and_replays_window_041_r3_041_ac15_k544(data, tmp_path, monkeypatch, prefetch):
    from uranium import train

    monkeypatch.setenv(train.PREFETCH, prefetch)
    _force_skips(monkeypatch, (1, 2))
    ref = make(data)
    try:
        want = run(ref, 4)
    finally:
        ref.close()
    diag = tmp_path / "diag"
    tr = make(data)
    seen = {}
    ahead_at_dump = []
    dump = train.Trainer._dump

    def watched(self, *a, **k):
        ahead_at_dump.append(self._ahead is not None)
        return dump(self, *a, **k)

    monkeypatch.setattr(train.Trainer, "_dump", watched)
    try:
        tr.diag = diag
        while tr.step < 4:
            assert tr.train()
            seen[tr.step] = (tr.last["loss"], tr.last["grad_norm"], [x.clone() for x in tr.state], tr.pos_before, tr.last.get("diag"))
        got = (list(tr.counters["loss"]), digest(tr))
    finally:
        tr.close()
    assert got == want
    assert len(ahead_at_dump) == 2 and any(ahead_at_dump) == (prefetch == "on")
    assert sorted(p.name for p in diag.iterdir()) == ["skip-00000002", "skip-00000003"]
    assert [seen[u][4] for u in (1, 2, 3, 4)] == [None, "skip-00000002", "skip-00000003", None]
    metas = {u: json.loads((diag / f"skip-{u:08d}" / train.STATE).read_text(encoding="utf-8")) for u in (2, 3)}
    assert [metas[u]["step"] for u in (2, 3)] == [1, 2] and metas[2]["fingerprint"] == metas[3]["fingerprint"]
    assert metas[2]["diag"]["from"] is None and metas[3]["diag"]["from"] == "skip-00000002"
    assert metas[3]["diag"]["log"]["skipped"] and metas[3]["diag"]["update"] == 3
    assert not (diag / "skip-00000002" / train.OPTIM).exists()
    assert (diag / "skip-00000002" / train.MODEL).read_bytes() == (diag / "skip-00000003" / train.MODEL).read_bytes()
    monkeypatch.setattr(train, "load_optimizer", lambda *a, **k: None)
    for u in (2, 3):
        b = make(data)
        try:
            b.load(diag / f"skip-{u:08d}")
            assert b.step == u - 1 and b.train()
            loss, norm, state, pos, _ = seen[u]
            assert b.last["skipped"] and (b.last["loss"], b.last["grad_norm"], b.pos_before) == (loss, norm, pos)
            assert all(torch.equal(x, y) for x, y in zip(b.state, state))
        finally:
            b.close()
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    c = make(data)
    try:
        c.diag = blocker / "diag"
        assert run(c, 4) == want and c.counters["skipped"] == 2
    finally:
        c.close()


def test_skip_diagnostic_cap_free_space_and_streak_warning_041_r3_041_ac15_k544(data, tmp_path, monkeypatch, capsys):
    from uranium import train

    _force_skips(monkeypatch, (1, 2, 3, 4))
    monkeypatch.setattr(train, "DIAG_MAX", 2)
    monkeypatch.setattr(train, "SKIP_WARN", 3)
    diag = tmp_path / "diag"
    tr = make(data)
    try:
        tr.diag = diag
        logs = {}
        while tr.step < 4:
            assert tr.train()
            logs[tr.step] = (tr.last.get("diag"), tr.last.get("skip_streak"))
        assert logs == {1: (None, None), 2: ("skip-00000002", 1), 3: ("skip-00000003", 2), 4: (None, 3)}
        err = capsys.readouterr().err
        assert "cap 2" in err and "3 updates in a row skipped (update 4" in err
        monkeypatch.setattr(train, "DIAG_MAX", 10)
        monkeypatch.setattr(train, "DIAG_RESERVE", 1 << 40)
        assert tr.train() and tr.last["skipped"] and tr.last["diag"] is None and tr.last["skip_streak"] == 4
        assert "GiB free" in capsys.readouterr().err
        assert tr.train() and not tr.last["skipped"] and "skip_streak" not in tr.last
    finally:
        tr.close()
    assert sorted(p.name for p in diag.iterdir()) == ["skip-00000002", "skip-00000003"]


def test_skip_diagnostic_sweeps_parts_and_copies_when_link_fails_041_r3_041_ac15_k544(data, tmp_path, monkeypatch):
    from uranium import train

    _force_skips(monkeypatch, (1, 2))
    diag = tmp_path / "diag"
    (diag / "skip-00000009.part").mkdir(parents=True)
    (diag / "keep.part").mkdir()
    calls = []
    room = train.Trainer._diag_room

    def spy(self, shared, lanes):
        calls.append((shared, lanes))
        return room(self, shared, lanes)

    def no_link(*a, **k):
        raise OSError("no hard links here")

    monkeypatch.setattr(train.Trainer, "_diag_room", spy)
    monkeypatch.setattr(train.os, "link", no_link)
    tr = make(data)
    try:
        tr.diag = diag
        while tr.step < 3:
            assert tr.train()
        lanes = sum(t.numel() * t.element_size() for t in tr.state)
    finally:
        tr.close()
    assert sorted(p.name for p in diag.iterdir()) == ["keep.part", "skip-00000002", "skip-00000003"]
    assert calls == [(False, lanes), (True, lanes), (False, lanes)]
    a, b = diag / "skip-00000002" / train.MODEL, diag / "skip-00000003" / train.MODEL
    assert a.read_bytes() == b.read_bytes() and b.stat().st_nlink == 1


def test_outcome_time_limit_and_branch_rows_k233_k452_k234(tmp_path):
    from uranium import wmlabel

    d = tmp_path / "g"
    _write_game(d, 1, crowd=True, end_reason="natural", result=1)
    _write_game(d, 2, crowd=True, end_reason="time_limit", result=0)
    _write_game(d, 3, crowd=True, src="branch", branch_frame=40, trunk=hashlib_hex(9), end_reason="natural", result=-1)
    tr = make(d, epochs=1, augment=False)
    try:
        tr.start()
        main = tr._main()
        win, t, _ = _window_np_from(tr, main)
        rows = np.concatenate([main.rows, np.zeros((2, tr.reach), main.rows.dtype)], 1)
        items = tr.feed.items
        seen = set()
        for lane in range(2):
            for s in range(32):
                r = rows[lane, s]
                if not r["flags"] & 1:
                    continue
                m = items[int(r["item"])].meta
                seen.add(m["end_reason"] + m["src"])
                if m["src"] == "branch":
                    assert bool(t["valid"][lane, s]) == (int(r["step"]) >= 6)
                    if t["valid"][lane, s]:
                        assert t["outcome_ok"][lane, s] and t["outcome"][lane, s] == wmlabel.RESULT_LOSS and not t["cut"][lane, s]
                elif m["end_reason"] == "natural":
                    assert t["valid"][lane, s] and t["outcome_ok"][lane, s] and t["outcome"][lane, s] == wmlabel.RESULT_WIN
                    assert not t["cut"][lane, s]
                else:
                    assert t["valid"][lane, s] and not t["outcome_ok"][lane, s] and t["cut"][lane, s]
        assert len(seen) == 3
        assert tr._opt().race_mask == 0.05 and tr._opt().race_seed == tr.cfg.seed
    finally:
        tr.close()


def hashlib_hex(n: int) -> str:
    import hashlib

    return hashlib.sha256(bytes([n, n])).hexdigest()


def _window_np_from(tr, main):
    from uranium import train

    r = tr.reach
    extra = np.zeros((main.lanes, r), main.rows.dtype)
    rows = np.concatenate([main.rows, extra], 1)
    from uranium.shard import wmtargets as wt

    raw = wt.window_targets(tr.cache, tr.bins, tr.feed.items, rows, threads=1)
    win = train.make_window(main, None, raw, rows, r, tr.device)
    t = win.tgt
    return win, {k: getattr(t, k).cpu().numpy() for k in t.__dataclass_fields__}, None


def test_cap_and_loc_names_match_cpp_tables():
    from uranium import feat, tables
    from uranium.model.heads import CAP_NAMES, LOC_CLASS_NAMES

    with feat.Features() as fx:
        d = fx.dims
    assert len(CAP_NAMES) == d["caps"] == len(set(CAP_NAMES)) and len(LOC_CLASS_NAMES) == d["loc_classes"]
    for r in tables.rows("actions"):
        for k in ("select_cap", "target_cap"):
            assert not r[k] or r[k] in CAP_NAMES, (r["id"], k)
        assert not r["loc_class"] or r["loc_class"] in LOC_CLASS_NAMES


def test_one_copy_data_equals_chunk_arrays_041_r16(data):
    from uranium import train
    from uranium.shard import trainfeed as tfm

    items = ld.catalog([data])
    with tfm.TrainFeed.create(items, 2, 32, seed=5, opt=tfm.Options(sources=SOURCES)) as f:
        buf = torch.empty(f.layout.bytes, dtype=torch.uint8)
        c = f.next()
        ref = {k: v.clone() for k, v in c.to("cpu").items()}
        ex = tfm.expand(ref)
        rows = c.rows.copy()
        d = train.Data(c, torch.device("cpu"), buf)
        c2 = f.next()
        p = train.Data(c2, torch.device("cpu"), prefix=8)
        ref2 = {k: v.clone() for k, v in c2.to("cpu").items()}
        c2.release()
    o = d.obs(0, 16)
    n = max(1, int(rows["n_self"][:, :16].max()))
    assert torch.equal(o.entity_cont, ref["self.entity_cont"][:, :16, :n].reshape(32, n, -1))
    assert torch.equal(o.spatial, ex["spatial"][:, :16].reshape(32, *ex["spatial"].shape[2:]))
    assert torch.equal(o.loc_class_mask, ex["loc_class_mask"][:, :16].reshape(32, *ex["loc_class_mask"].shape[2:]).bool())
    assert torch.equal(o.scalar, ref["self.scalar"][:, :16].reshape(32, -1))
    po = p.obs(0, 8)
    m = max(1, int(p.rows["n_self"].max()))
    assert torch.equal(po.entity_cat, ref2["self.entity_cat"][:, :8, :m].reshape(16, m, -1).long())
    assert torch.equal(po.spatial, tfm.expand(ref2)["spatial"][:, :8].reshape(16, *ex["spatial"].shape[2:]))


def test_no_bin_table_refused_without_provisional_k463(data):
    from uranium import train
    from uranium.model.world import WMConfig

    cfg = train.TrainCfg(lanes=2, steps=32, segment=16)
    with pytest.raises(ValueError, match="K463"):
        train.Trainer(cfg, ld.catalog([data]), "cpu", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                      feed_opt={"sources": SOURCES})
    assert train.TrainCfg().epochs == 0 and train.TrainCfg().checkpoint_every == 500


def test_check_report_flags_terms_seeds_and_updates_k254_d13_d14(tmp_path):
    import json

    from uranium import train

    def rows(off):
        out = []
        for u in range(1, 4):
            r = {"update": u, "loss": 5.0 - u + off, "wm": 3.0 - u + off, "belief": 1.0 + off, "recon": 0.5, "lr": 1e-4}
            if u in (1, 3):
                r["grad_terms"] = {"latent": 0.01, "self": 0.5, "belief": 2.0 if u == 1 else 0.05, "outcome": 0.0}
                r["update_over_lr"] = {"net.encoder": {"rms_over_lr": 1.0, "update_over_lr": 10.0, "relative": 1e-4, "params": 100},
                                       "net.core": {"rms_over_lr": 0.01, "update_over_lr": 0.1, "relative": 1e-6, "params": 100},
                                       "wm.heads": {"rms_over_lr": 0.8, "update_over_lr": 8.0, "relative": 1e-4, "params": 100},
                                       "net.heads": {"rms_over_lr": 0.0, "update_over_lr": 0.0, "relative": 0.0, "params": 100},
                                       "net.value": {"rms_over_lr": 0.0, "update_over_lr": 0.0, "relative": 0.0, "params": 100}}
            out.append(r)
        return out

    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    other = rows(0.2)
    stale = {**other[1], "loss": 99.0, "wm": 99.0, "belief": 99.0, "recon": 99.0}
    a.write_text("".join(json.dumps(r) + "\n" for r in rows(0.0) + [{"update": 4, "loss": 1.0, "wm": 1.0, "belief": 1.0, "recon": 0.5}]))
    b.write_text("".join(json.dumps(r) + "\n" for r in [other[0], stale, other[2], other[1]]))
    assert train.check_main([str(a), "--seed2", str(b), "--out", str(tmp_path / "r.json")]) == 0
    res = json.loads((tmp_path / "r.json").read_text())
    g1, g3 = res["grad_terms"]
    assert (g1["largest"], g1["smallest"], g1["over"]) == ("belief", "latent", True) and g1["ratio"] == pytest.approx(200.0)
    assert "belief/latent" in g1["over_pairs"] and "self/latent" in g1["over_pairs"] and "belief/self" not in g1["over_pairs"]
    assert g3["ratio"] == pytest.approx(50.0) and all("outcome" not in x for x in g3["over_pairs"])
    u = res["update_over_lr"][0]
    assert u["median_rms_over_lr"] == 0.8 and u["modules"]["net.core"]["over_median"] == pytest.approx(0.0125)
    s = res["seeds"]
    assert s["updates"] == 3 and s["loss"]["mean_diff"] == pytest.approx(0.2) and s["recon"]["max_diff"] == 0.0
    assert s["loss"]["last"] == [pytest.approx(2.0), pytest.approx(2.2)]
    assert u["modules"]["net.heads"]["over_median"] == 0.0
    from types import SimpleNamespace

    p = torch.nn.Parameter(torch.ones(4))
    fake = SimpleNamespace(params=[p], _module_names=lambda: ["net.core"])
    before = [p.detach().clone()]
    with torch.no_grad():
        p.add_(0.5)
    sz = train.Trainer._update_sizes(fake, before, 0.0)["net.core"]
    assert sz["rms_over_lr"] is None and sz["update_over_lr"] is None and sz["relative"] == pytest.approx(0.5)
    assert train.Trainer._update_sizes(fake, before, 0.5)["net.core"]["rms_over_lr"] == pytest.approx(1.0)
    zero = {"update": 9, "lr": 0.0, "update_over_lr": {"net.core": sz}}
    assert train.check_report([zero])["update_over_lr"][0]["modules"]["net.core"]["over_median"] is None


def test_formal_bin_table_loads_with_spec_widths_035_r2_k463():
    from uranium.shard import wmtargets as wt

    b = wt.table_bins()
    assert (len(b.self_bins()), sum(b.self_bins()), len(b.priv_bins()), sum(b.priv_bins())) == (2247, 31746, 383, 3473)
    assert b.source.startswith("wm_bins.toml sha256:")
    with wt.context() as ctx:
        d = wt.tables_dims(ctx)
        assert (len(b.self_bins()), len(b.priv_bins())) == (d["self_scalar"] + d["self_visible"] + d["self_map"], d["privileged"])
    assert wt.Bins.from_dict(b.to_dict()).to_dict() == b.to_dict()


def test_trainer_start_checks_requested_kernel_060_r1_ac8(data, monkeypatch):
    from uranium import kernels, train
    from uranium.model.world import WMConfig

    def fail(name):
        raise RuntimeError("simulated build failure")

    monkeypatch.setattr(kernels, "_LOADED", {})
    monkeypatch.setattr(kernels, "_ERRORS", {})
    monkeypatch.setattr(kernels, "build", fail)
    sizes = {**TINY, "entity": {**TINY["entity"], "d_model": 64, "heads": 2}}
    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=3, seed=5, game_workers=2, label_threads=2)

    def start():
        return train.Trainer(cfg, ld.catalog([data]), "cpu", net_sizes=sizes, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                             feed_opt={"sources": SOURCES}, provisional=True)

    monkeypatch.setenv(kernels.ENTITY_ATTN, "fused")
    tr = start()
    try:
        assert f"{kernels.ENTITY_ATTN}=torch" in tr.kernels and f"{kernels.REQUESTED}{kernels.ENTITY_ATTN}=fused" in tr.kernels
    finally:
        tr.close()
    monkeypatch.setattr(kernels, "on_gpu", lambda dev: True)
    with pytest.raises(kernels.KernelError):
        start()


def test_train_switch_meta_records_applied_values_060_r1_k485(data, monkeypatch):
    from uranium import device as dv
    from uranium import kernels

    monkeypatch.setenv(dv.TRAIN_COMPILE, "default")
    monkeypatch.setenv(dv.FEED_HOST, "on")
    monkeypatch.delenv(dv.TRAIN_COMPILE_PARTS, raising=False)
    monkeypatch.delenv(kernels.ENTITY_ATTN, raising=False)
    want = [f"{dv.TRAIN_COMPILE}=off", f"{kernels.REQUESTED}{dv.TRAIN_COMPILE}=default", f"{dv.FEED_HOST}=off",
            f"{kernels.REQUESTED}{dv.FEED_HOST}=on", f"{kernels.ENTITY_ATTN}=torch"]
    tr = make(data)
    try:
        assert tr.kernels == want and not tr.host
        assert kernels.meta(tr.model.net, tr.device) == want
    finally:
        tr.close()
    for mode in ("reduce-overhead", "max-autotune"):
        monkeypatch.setenv(dv.TRAIN_COMPILE, mode)
        with pytest.raises(ValueError, match=dv.TRAIN_COMPILE):
            make(data)


def test_train_main_passes_subset_to_fingerprint_k203(tmp_path, monkeypatch):
    import hashlib

    from uranium import train
    from uranium.storage import stop
    from uranium.shard.hashlist import write_hash_list

    units = [hashlib.sha256(bytes([g])).hexdigest() for g in (1, 2, 3)]
    write_hash_list(tmp_path / "sub.txt", units)
    cfg = tmp_path / "c.toml"
    cfg.write_text('[train]\nlanes = 2\n\n[data]\nsubset = "sub.txt"\n', encoding="utf-8")
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))
    seen = {}

    class Stop(Exception):
        pass

    def fake(*a, **k):
        seen.update(k)
        raise Stop

    monkeypatch.setattr(train, "data_folders", lambda c, r: [])
    def items(folders, root, sub):
        seen["units"] = sub
        return []

    monkeypatch.setattr(train, "train_items", items)
    monkeypatch.setattr(train, "map_pre_of", lambda: None)
    monkeypatch.setattr(train, "Trainer", fake)
    monkeypatch.setattr(stop, "install_stop_handler", lambda tag: None)
    with pytest.raises(Stop):
        train.main(["--run", "x", "--config", str(cfg), "--backend", "cpu", "--provisional", "--data-root", str(tmp_path)])
    assert seen["units"] == frozenset(units)
    assert seen["subset"] == train.subset_digest(frozenset(units)) != ""


def test_train_main_fixed_exclude_list_041_r40_031(data, tmp_path, monkeypatch, capsys):
    from dataclasses import replace
    from functools import partial

    from uranium import device, feat, maps, train
    from uranium.model.world import WMConfig
    from uranium.shard import split
    from uranium.shard.hashlist import write_hash_list
    from uranium.storage import stop

    items = ld.catalog([data])
    missing = "a" * 64
    items[0] = replace(items[0], meta={**items[0].meta, "map_hash": missing, "map_title": "Missing map"})
    folder = tmp_path / "maps"
    folder.mkdir()
    good = folder / f"{items[1].meta['map_hash']}.toml"
    feat.write_precompute(good, feat.Precompute())
    write_hash_list(tmp_path / "gone.txt", [split.unit_of(items[0].meta), "b" * 64])
    write_hash_list(tmp_path / "other.txt", [split.unit_of(items[0].meta)])
    write_hash_list(tmp_path / "short.txt", ["b" * 64])
    monkeypatch.setenv(maps.MAPS_DIR_KEY, str(folder))
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path))
    monkeypatch.setenv("URANIUM_SHARED_LOCAL", "1")
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("URANIUM_TRAIN_ASYNC_PUSH", "off")
    (tmp_path / "checkpoints").mkdir()
    monkeypatch.setattr(device, "configure", lambda *_: None)
    monkeypatch.setattr(stop, "install_stop_handler", lambda *_: None)
    monkeypatch.setattr(stop, "_state", None)
    torch.set_num_threads(1)
    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, epochs=2, seed=5, game_workers=1, label_threads=1, grad_terms_every=0, keep_half=False)
    monkeypatch.setattr(train, "Trainer", partial(train.Trainer, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF, feed_opt={"sources": SOURCES}))
    monkeypatch.setattr(train, "train_items", lambda *_: items)
    monkeypatch.setattr(train, "data_folders", lambda *_: [])

    def ckpt_dir(name, step):
        return tmp_path / "checkpoints" / name / f"ckpt-{step}"

    def state(name, step):
        return json.loads((ckpt_dir(name, step) / train.STATE).read_text(encoding="utf-8"))

    def cli(name, step, exclude=""):
        monkeypatch.setattr(train, "load_config", lambda *_: (cfg, train.DataCfg(exclude=exclude), TINY))
        return train.main(["--backend", "cpu", "--provisional", "--config", "unused.toml", "--run", name, "--total", str(step)])

    def same(a, b, step):
        x, y = state(a, step), state(b, step)
        assert x["fingerprint"] == y["fingerprint"] and x["feed"] == y["feed"] and x["counters"] == y["counters"]
        for file in (train.MODEL, train.OPTIM, train.LANES):
            assert (ckpt_dir(a, step) / file).read_bytes() == (ckpt_dir(b, step) / file).read_bytes()

    assert cli("plain", 2) == 2 and not ckpt_dir("plain", 2).exists() and not (tmp_path / "locks" / "plain.json").exists()
    err = capsys.readouterr().err
    assert "not started: 1 of 2 maps of the games (1 games)" in err and "Missing map" in err
    with monkeypatch.context() as m:
        m.setattr(train, "missing_precompute", lambda *_: None)
        assert cli("plain", 2) == 0 and cli("plain_cut", 1) == 0
    assert "Missing map" not in capsys.readouterr().err
    assert cli("plain_cut", 2) == 0
    err = capsys.readouterr().err
    assert "WARNING: 1 of 2 maps of the games (1 games)" in err and "so it goes on: Missing map" in err
    same("plain", "plain_cut", 2)
    assert "exclude" not in state("plain", 2) and "left out" not in err
    assert cli("gone", 2, "gone.txt") == 0 and cli("gone_cut", 1, "gone.txt") == 0
    assert "exclude gone.txt: 1 games (1 views) left out, 2 units listed" in capsys.readouterr().err
    for bad in ("", "other.txt"):
        with pytest.raises(RuntimeError, match="041-R40"):
            cli("gone_cut", 2, bad)
    with pytest.raises(RuntimeError, match="041-R40"):
        cli("plain_cut", 3, "gone.txt")
    assert cli("gone_cut", 2, "gone.txt") == 0
    same("gone", "gone_cut", 2)
    want = train.subset_digest(frozenset([split.unit_of(items[0].meta), "b" * 64]))
    assert state("gone", 2)["exclude"] == want and state("gone", 2)["feed"]["fingerprint"] != state("plain", 2)["feed"]["fingerprint"]
    with pytest.raises(ValueError, match=r"1 of 2 maps.*Missing map"):
        cli("left", 1, "short.txt")
    good.unlink()
    good.mkdir()
    with pytest.raises(ValueError, match=f"1 of 1 maps.*{items[1].meta['map_hash']}"):
        cli("left", 1, "gone.txt")
    with pytest.raises(FileNotFoundError):
        cli("left", 1, "absent.txt")
    monkeypatch.setenv(maps.MAPS_DIR_KEY, "")
    with pytest.raises(ValueError, match=maps.MAPS_DIR_KEY):
        cli("left", 1, "gone.txt")
    assert cli("plain_cut", 3) == 2 and maps.MAPS_DIR_KEY in capsys.readouterr().err and not ckpt_dir("plain_cut", 3).exists()
    assert cli("left", 1) == 2 and maps.MAPS_DIR_KEY in capsys.readouterr().err and not ckpt_dir("left", 1).exists()


def test_exclude_covers_dagger_games_and_names_failing_maps_041_r22_031(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from uranium import maps, train
    from uranium.shard.hashlist import write_hash_list

    def game(c, view=0, m="1"):
        return SimpleNamespace(key=(c * 64, view), meta={"rep_sha256": c * 64, "map_hash": m * 64, "map_title": f"map {m}"})

    monkeypatch.setenv(maps.MAPS_DIR_KEY, str(tmp_path))
    write_hash_list(tmp_path / "x.txt", ["a" * 64, "c" * 64])
    items = [game("a"), game("a", 1), game("b")]
    dagger = {"r1": [game("c", m="2"), game("d")]}
    c = train.DataCfg(exclude="x.txt")

    def pre_of(meta):
        if meta["map_hash"] == "2" * 64:
            raise OSError("share gone")
        return object()

    kept, rounds, sha = train.exclude_games("t", c, tmp_path, items, pre_of, dagger)
    assert kept == items[2:] and rounds == {"r1": dagger["r1"][1:]} and sha == train.subset_digest(frozenset(["a" * 64, "c" * 64]))
    dagger["r1"].append(game("e", m="2"))
    with pytest.raises(ValueError, match="map 2.*share gone"):
        train.exclude_games("t", c, tmp_path, items, pre_of, dagger)
    assert train.exclude_games("t", train.DataCfg(), tmp_path, items, None, dagger) == (items, dagger, "")
    listed, plain = train.start_check("t", c, items, pre_of, dagger), train.start_check("t", train.DataCfg(), items, pre_of, dagger)
    assert listed(True) is None and listed(False) is None
    capsys.readouterr()
    assert "1 of 2 maps of the games (2 games)" in plain(True) and "map 2" in plain(True)
    assert capsys.readouterr().err == "" and plain(False) is None
    assert "(2 games)" in (err := capsys.readouterr().err) and "map 2" in err
    assert train.start_check("t", train.DataCfg(), items, pre_of)(True) is None


def test_manual_recompute_reuses_belief_draw_r5_k260_032_r19(data, monkeypatch):
    from uranium.model import stage1

    out = {}
    for mode in ("off", "manual"):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
        tr = make(data, belief_mix=0.5, grad_terms_every=0)
        sample = tr.model.belief.sample
        draws = []

        def counted(*a, sample=sample, draws=draws, **k):
            draws.append(1)
            return sample(*a, **k)

        tr.model.belief.sample = counted
        try:
            out[mode] = (run(tr, 2)[0], len(draws))
        finally:
            tr.close()
    assert out["manual"][1] == out["off"][1] == 2 * (32 // 16)
    assert out["manual"][0][0] == out["off"][0][0]
    assert out["manual"][0][1:] == pytest.approx(out["off"][0][1:], rel=1e-6)


@pytest.mark.parametrize("chunk", [512, 8])
def test_manual_recompute_matches_checkpoint_cpu_032_r19(data, monkeypatch, chunk):
    import dataclasses

    from uranium.model import stage1

    losses, grads = {}, {}
    for mode in ("off", "manual"):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
        tr = make(data)
        tr.model.wm.cfg = dataclasses.replace(tr.model.wm.cfg, loss_chunk=chunk)
        step = tr.opt.step

        def keep(*a, mode=mode, tr=tr, step=step, **k):
            grads.setdefault(mode, {n: p.grad.clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep
        try:
            losses[mode] = run(tr, 3)[0]
        finally:
            tr.close()
    assert losses["manual"][0] == losses["off"][0]
    assert losses["manual"][1:] == pytest.approx(losses["off"][1:], rel=1e-6)
    assert grads["manual"].keys() == grads["off"].keys() and len(grads["off"]) > 0
    for k, v in grads["off"].items():
        assert float((grads["manual"][k] - v).abs().max()) <= 1e-6 * max(float(v.abs().max()), 1e-12), k


def _fresh_compile(monkeypatch):
    from uranium import device as dv

    torch._dynamo.reset()
    monkeypatch.setattr(dv, "_train_fns", {})


def _first_grads(data, monkeypatch, mode, device, updates, chunk=512, fp32=False):
    import dataclasses

    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
    if fp32:
        auto = torch.autocast

        def off(*a, **k):
            k["enabled"] = False
            return auto(*a, **k)

        monkeypatch.setattr(torch, "autocast", off)
    tr = make(data, device, grad_terms_every=0)
    tr.model.wm.cfg = dataclasses.replace(tr.model.wm.cfg, loss_chunk=chunk)
    grads = {}
    step = tr.opt.step

    def keep(*a, **k):
        if not grads:
            grads.update({n: p.grad.float().cpu() for n, p in tr.model.named_parameters() if p.grad is not None})
        return step(*a, **k)

    tr.opt.step = keep
    try:
        return run(tr, updates)[0], grads
    finally:
        tr.close()
        if fp32:
            monkeypatch.setattr(torch, "autocast", auto)


def _norm_rel(a, ref):
    num = sum(float((a[k] - v).pow(2).sum()) for k, v in ref.items())
    return (num / sum(float(v.pow(2).sum()) for v in ref.values())) ** 0.5


@pytest.mark.gpu
@pytest.mark.parametrize("compiled,chunk", [("off", 8), ("default", 8), ("default", 512)])
def test_manual_recompute_matches_checkpoint_gpu_032_r19(data, monkeypatch, compiled, chunk):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    import importlib.util

    if compiled != "off" and importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", compiled)
    _fresh_compile(monkeypatch)
    ref_loss, ref = _first_grads(data, monkeypatch, "off", "cuda", 2, chunk)
    got_loss, got = _first_grads(data, monkeypatch, "manual", "cuda", 2, chunk)
    assert got.keys() == ref.keys() and len(ref) > 0
    assert got_loss[0] == ref_loss[0]
    assert _norm_rel(got, ref) <= 2e-2


@pytest.mark.gpu
def test_manual_recompute_bf16_error_vs_f32_gpu_032_r19(data, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", "off")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    _, ref32 = _first_grads(data, monkeypatch, "off", "cuda", 1, 8, fp32=True)
    _, man32 = _first_grads(data, monkeypatch, "manual", "cuda", 1, 8, fp32=True)
    _, ck = _first_grads(data, monkeypatch, "off", "cuda", 1, 8)
    _, man = _first_grads(data, monkeypatch, "manual", "cuda", 1, 8)
    top = max(float(v.abs().max()) for v in ref32.values())
    for k, v in ref32.items():
        assert float((man32[k] - v).abs().max()) <= 1e-5 * max(float(v.abs().max()), 1e-3 * top), k
    assert _norm_rel(man, ref32) <= 1.2 * _norm_rel(ck, ref32)


@pytest.mark.gpu
@pytest.mark.parametrize("pad,compiled,gseg,mix", [("off", "off", "16", 0.0), ("16", "off", "16", 0.0), ("off", "default", "16", 0.0),
                                                   ("16", "default", "16", 0.0), ("32", "default", "8", 0.0), ("32", "default", "8", 0.5),
                                                   ("64", "default", "16", 0.0)])
def test_graph_replay_equals_eager_manual_without_autocast_cache_gpu_032_r19(data, monkeypatch, pad, compiled, gseg, mix):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    import importlib.util

    if compiled != "off" and importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    from uranium import train
    from uranium.model import seggraph, stage1

    monkeypatch.setenv(train.PAD_ENTITIES, pad)
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", compiled)
    _fresh_compile(monkeypatch)
    monkeypatch.setenv(stage1.TRAIN_GRAPH_SEGMENT, gseg)
    auto = torch.autocast

    class NoCache(auto):
        def __init__(self, *a, **k):
            k["cache_enabled"] = False
            super().__init__(*a, **k)

    out = {}
    for mode in ("manual", "on"):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
        monkeypatch.setattr(torch, "autocast", NoCache if mode == "manual" else auto)
        tr = make(data, "cuda", grad_terms_every=0, segment=int(gseg) if mode == "manual" else 16, belief_mix=mix)
        tr.model.net.core.dense_writes = True
        seen = []
        step = tr.opt.step

        def keep(*a, tr=tr, step=step, seen=seen, **k):
            seen.append({n: p.grad.float().cpu().clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep
        try:
            out[mode] = (run(tr, 4)[0], seen, seggraph._RUNNERS.get(tr.model))
        finally:
            tr.close()
    monkeypatch.setattr(torch, "autocast", auto)
    (ref_loss, ref, _), (got_loss, got, graphs) = out["manual"], out["on"]
    assert graphs is not None and graphs.captures == 2 * len(graphs.entries) > 0
    assert got_loss == ref_loss
    assert len(got) == len(ref) == 4
    for a, b in zip(ref, got):
        assert a.keys() == b.keys()
        for k, v in a.items():
            assert float((b[k] - v).abs().max()) <= 1e-6 * float(v.abs().max()), k


def test_segment_8_grads_match_segment_16_without_dropout_cpu_041_r17(data, monkeypatch):
    from uranium import train
    from uranium.model import stage1
    from uranium.model.world import WMConfig

    monkeypatch.setenv(stage1.TRAIN_GRAPH_SEGMENT, "8")
    sizes = {**TINY, "entity": {**TINY["entity"], "dropout": 0.0}}
    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=3, seed=5, game_workers=2, label_threads=2, grad_terms_every=0)
    losses, grads = {}, {}
    for mode in ("off", "on"):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
        torch.set_num_threads(1)
        tr = train.Trainer(cfg, ld.catalog([data]), "cpu", net_sizes=sizes, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                           feed_opt={"sources": SOURCES}, provisional=True)
        step = tr.opt.step

        def keep(*a, mode=mode, tr=tr, step=step, **k):
            grads.setdefault(mode, {n: p.grad.clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep
        try:
            losses[mode] = run(tr, 2)[0]
            assert tr._recompute_meta() == ("segment 16" if mode == "off" else "segment 8 (manual, config 16)")
        finally:
            tr.close()
    assert losses["on"] == pytest.approx(losses["off"], rel=1e-6)
    assert grads["on"].keys() == grads["off"].keys() and len(grads["off"]) > 0
    floor = 1e-3 * max(float(v.abs().max()) for v in grads["off"].values())
    for k, v in grads["off"].items():
        assert float((grads["on"][k] - v).abs().max()) <= 1e-3 * max(float(v.abs().max()), floor), k


@pytest.mark.parametrize("unit", ["32", "512"])
def test_entity_padding_matches_unpadded_cpu_032_r19(data, monkeypatch, unit):
    from uranium import train
    from uranium.model.world import WMConfig

    sizes = {**TINY, "entity": {**TINY["entity"], "dropout": 0.0}}
    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=3, seed=5, game_workers=2, label_threads=2)
    losses, grads = {}, {}
    for mode in ("off", unit):
        monkeypatch.setenv(train.PAD_ENTITIES, mode)
        torch.set_num_threads(1)
        tr = train.Trainer(cfg, ld.catalog([data]), "cpu", net_sizes=sizes, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                           feed_opt={"sources": SOURCES}, provisional=True)
        step = tr.opt.step

        def keep(*a, mode=mode, tr=tr, step=step, **k):
            grads.setdefault(mode, {n: p.grad.clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep
        try:
            losses[mode] = run(tr, 2)[0]
        finally:
            tr.close()
    for a, b in zip(losses[unit], losses["off"]):
        assert abs(a - b) <= 1e-6 * abs(b)
    assert grads[unit].keys() == grads["off"].keys()
    floor = 1e-3 * max(float(v.abs().max()) for v in grads["off"].values())
    for k, v in grads["off"].items():
        assert float((grads[unit][k] - v).abs().max()) <= 1e-5 * max(float(v.abs().max()), floor), k


def _cut_window(tr, win, seg, cut, recompute=None):
    from uranium.model import stage1
    from uranium.model.core import State

    m = tr.model
    m.zero_grad(set_to_none=True)
    g, h, n = tr._zero_state()
    st = State(g, h, h.new_empty(0), h.new_empty(0), n)
    drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
    torch.manual_seed(3)
    if recompute is None:
        loss, _, _, back = stage1.window_forward(m, win, st, drop, tr.weights, seg, cut)
        back()
    else:
        loss, _, _ = stage1.window_loss(m, win, st, drop, tr.weights, seg, recompute, cut=cut)
        loss.backward()
    return float(loss), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}


def test_g_grad_cut_validation_and_fingerprint_032_r5_041_r2_041_r40():
    from dataclasses import asdict
    from pathlib import Path

    from uranium import train

    c, on = train.TrainCfg(), train.TrainCfg(g_grad_cut=16)
    assert c.g_grad_cut == 0
    assert train.fingerprint(on, {}, {}) == train.fingerprint(c, {}, {})
    assert train.config_digest(asdict(on), {}) == train.config_digest(asdict(c), {})
    for bad in (-16, 8, 24):
        with pytest.raises(ValueError, match="g_grad_cut"):
            train.Trainer(train.TrainCfg(g_grad_cut=bad), [], "cpu", provisional=True)
    root = Path(__file__).resolve().parents[2]
    assert train.load_config(root / "config" / "compare" / "belief_s.toml")[0].g_grad_cut == 16
    assert train.load_config(root / "config" / "compare" / "base.toml")[0].g_grad_cut == 0


@pytest.mark.parametrize("seg", [16, 8])
def test_g_grad_cut_drops_only_g_grad_at_cut_boundary_032_r5_032_ac22_041_r2(data, monkeypatch, seg):
    tr = make(data, grad_terms_every=0)
    try:
        win = tr._window()
        tr.model.eval()
        real = torch.autograd.backward
        calls, res = {}, {}
        for cut in (0, 16):
            seen = calls[cut] = []

            def spy(outs, grads, seen=seen):
                seen.append([None if d is None else d.clone() for d in grads])
                return real(outs, grads)

            monkeypatch.setattr(torch.autograd, "backward", spy)
            res[cut] = _cut_window(tr, win, seg, cut)
            monkeypatch.setattr(torch.autograd, "backward", real)
    finally:
        tr.close()
    starts = list(range(0, 32, seg))
    assert len(calls[0]) == len(calls[16]) == len(starts)
    for j, (a, b) in enumerate(zip(calls[0], calls[16])):
        i = len(starts) - 1 - j
        if i == len(starts) - 1:
            assert len(a) == len(b) == 1
            continue
        nxt = starts[i + 1]
        same = not any(s % 16 == 0 for s in starts[i + 2:])
        assert len(a) == 3 and len(b) == (2 if nxt % 16 == 0 else 3)
        if nxt % 16 == 0:
            assert float(a[1].abs().max()) > 0
        if same:
            assert torch.equal(b[-1], a[-1])
            if len(b) == 3:
                assert torch.equal(b[1], a[1])
    assert res[0][0] == res[16][0]
    core = [k for k in res[0][1] if k.startswith("net.core.")]
    assert core and any(not torch.equal(res[0][1][k], res[16][1][k]) for k in core)


def test_g_grad_cut_same_in_manual_checkpoint_and_plain_backward_032_r5_032_ac22_041_r2(data):
    tr = make(data, grad_terms_every=0)
    try:
        win = tr._window()
        tr.model.eval()
        ref_loss, ref = _cut_window(tr, win, 16, 16, recompute=False)
        _, off = _cut_window(tr, win, 16, 0, recompute=False)
        out = {(seg, rc): _cut_window(tr, win, seg, 16, rc) for seg, rc in ((16, True), (8, True), (16, None), (8, None))}
    finally:
        tr.close()
    assert any(not torch.allclose(off[k], v, rtol=1e-3, atol=1e-7) for k, v in ref.items() if k.startswith("net.core."))
    for loss, got in out.values():
        assert abs(loss - ref_loss) <= 1e-5 * abs(ref_loss)
        assert got.keys() == ref.keys()
        for k, v in ref.items():
            torch.testing.assert_close(got[k], v, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_g_grad_cut_off_same_on_differs_and_resumes_032_ac22_041_r2_041_r40(data, tmp_path, monkeypatch, graph):
    import dataclasses

    from uranium import train
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
    out = {}
    for cut in (0, 64, 16):
        tr = make(data, grad_terms_every=0, g_grad_cut=cut)
        try:
            out[cut] = run(tr, 2)
        finally:
            tr.close()
    assert out[64] == out[0]
    assert out[16][0][0] == out[0][0][0] and out[16][1] != out[0][1]
    a = make(data, grad_terms_every=0)
    try:
        run(a, 1)
        (tmp_path / "a").mkdir()
        a.save(tmp_path / "a")
        a.cfg = dataclasses.replace(a.cfg, g_grad_cut=16)
        want = run(a, 2)
    finally:
        a.close()
    b = make(data, grad_terms_every=0, g_grad_cut=16)
    try:
        b.load(tmp_path / "a")
        assert b.step == 1
        assert run(b, 2) == want
        (tmp_path / "b").mkdir()
        b.save(tmp_path / "b")
    finally:
        b.close()
    assert json.loads((tmp_path / "b" / train.STATE).read_text(encoding="utf-8"))["train"]["g_grad_cut"] == 16


@pytest.mark.gpu
@pytest.mark.parametrize("gseg", ["16", "8"])
def test_g_grad_cut_graph_replay_equals_manual_gpu_032_r5_032_ac22_041_r2(data, monkeypatch, gseg):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from uranium.model import seggraph, stage1

    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", "off")
    _fresh_compile(monkeypatch)
    monkeypatch.setenv(stage1.TRAIN_GRAPH_SEGMENT, gseg)
    auto = torch.autocast

    class NoCache(auto):
        def __init__(self, *a, **k):
            k["cache_enabled"] = False
            super().__init__(*a, **k)

    out = {}
    for mode, cut in (("manual", 16), ("on", 16), ("on", 0)):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
        monkeypatch.setattr(torch, "autocast", NoCache if mode == "manual" else auto)
        tr = make(data, "cuda", grad_terms_every=0, segment=int(gseg) if mode == "manual" else 16, g_grad_cut=cut)
        tr.model.net.core.dense_writes = True
        seen = []
        step = tr.opt.step

        def keep(*a, tr=tr, step=step, seen=seen, **k):
            seen.append({n: p.grad.float().cpu().clone() for n, p in tr.model.named_parameters() if p.grad is not None})
            return step(*a, **k)

        tr.opt.step = keep
        try:
            out[mode, cut] = (run(tr, 3)[0], seen, seggraph._RUNNERS.get(tr.model))
        finally:
            tr.close()
    monkeypatch.setattr(torch, "autocast", auto)
    (ref_loss, ref, _), (got_loss, got, graphs), (_, uncut, _) = out["manual", 16], out["on", 16], out["on", 0]
    assert graphs is not None and graphs.captures > 0
    assert got_loss == ref_loss and len(got) == len(ref) == 3
    for a, b in zip(ref, got):
        assert a.keys() == b.keys()
        for k, v in a.items():
            assert float((b[k] - v).abs().max()) <= 1e-6 * float(v.abs().max()), k
    core = [k for k in ref[0] if k.startswith("net.core.")]
    assert core and any(float((uncut[0][k] - ref[0][k]).abs().max()) > 1e-4 * float(ref[0][k].abs().max()) for k in core)


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_g_grad_cut_reaches_grad_terms_032_ac22_041_r2_035_r5(data, monkeypatch, graph):
    from uranium.model import stage1
    from uranium.model.core import State

    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
    out = {}
    for cut in (0, 64, 16):
        tr = make(data, g_grad_cut=cut)
        try:
            win = tr._window()
            g, h, n = tr.state
            drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
            torch.manual_seed(3)
            out[cut] = tr._grad_terms(win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop)
        finally:
            tr.close()
    assert out[64] == out[0]
    assert out[16][1] == out[0][1]
    assert out[16][0].keys() == out[0][0].keys() and out[16][0] != out[0][0]
