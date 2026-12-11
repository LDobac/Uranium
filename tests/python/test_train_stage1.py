import math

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


def make(data, **over):
    from uranium import train
    from uranium.model.world import WMConfig

    torch.set_num_threads(1)
    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=3, seed=5, game_workers=2, label_threads=2, **over)
    items = ld.catalog([data])
    return train.Trainer(cfg, items, "cpu", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                         feed_opt={"sources": SOURCES})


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


def test_resume_in_process_is_bit_equal_032_ac25_035_ac9_041_r40(data, tmp_path):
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
    tr = train.Trainer(cfg, ld.catalog([d]), "cpu", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF)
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


def _spawn(tmp_path, data, tick, *extra):
    import subprocess
    import sys
    from pathlib import Path

    from test_ckpt_resume import _cfg

    c = _cfg(tmp_path, "pc-a")
    script = Path(__file__).with_name("train_stage1_proc.py")
    cmd = [sys.executable, str(script), "--data", str(data), "--shared", str(c.shared), "--cache", str(c.cache), "--host", "pc-a",
           "--total", str(PROC_TOTAL), "--every", "1", "--tick", str(tick), *extra]
    return subprocess.Popen(cmd, stderr=subprocess.DEVNULL)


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


def test_killed_training_resumes_bit_equal_k277_032_ac25_061_ac1(tmp_path, data):
    from storage_fake_train import kill_tree
    from test_ckpt_resume import _cfg, _final, _latest, _wait
    from uranium.storage import status

    want = _proc_unbroken(data)
    c = _cfg(tmp_path, "pc-a")
    p = _spawn(tmp_path, data, 1.0)
    _wait("a pushed checkpoint", 300, lambda: _latest(c) >= 2)
    kill_tree(p)
    before = _latest(c)
    assert 2 <= before < PROC_TOTAL and not status.is_done(c, "r")
    assert _spawn(tmp_path, data, 0.0).wait(timeout=600) == 0
    assert status.is_done(c, "r")
    st, d = _final(c)
    assert st["step"] == PROC_TOTAL
    assert _proc_result(d, data) == want
    starts = [x["step"] for x in status.read_devices(c, "r") if x["event"] == "start"]
    assert starts == [0, before]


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
