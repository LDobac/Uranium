import json

import numpy as np
import pytest

import test_shard_feed as tsf
from uranium.diag.gate import branch as gb
from uranium.diag.gate import stats as gs
from uranium.diag.gate import tables as gt
from uranium.measure import eval_common as ec

pytestmark = pytest.mark.cpp

torch = pytest.importorskip("torch")

GAME_STEPS = 70
BRANCH_GAMES = (5, 6)


def test_stats_ap_auc_known_050_r11():
    y = np.array([1, 0, 1, 0], bool)
    s = np.array([0.9, 0.8, 0.7, 0.1])
    assert gs.average_precision(y, s)[0] == pytest.approx((1 + 2 / 3) / 2)
    assert gs.auc(y, s)[0] == pytest.approx(0.75)
    yt, st = np.array([1, 0, 1], bool), np.array([0.5, 0.5, 0.2])
    assert gs.average_precision(yt, st)[0] == pytest.approx(0.5 * 0.5 + 0.5 * 2 / 3)
    assert gs.auc(np.array([1, 0], bool), np.array([0.3, 0.3]))[0] == pytest.approx(0.5)
    w = np.array([[2.0, 1.0, 1.0, 1.0]])
    dup_y, dup_s = np.r_[y[:1], y], np.r_[s[:1], s]
    assert gs.average_precision(y, s, w)[0] == pytest.approx(gs.average_precision(dup_y, dup_s)[0])
    assert gs.auc(y, s, w)[0] == pytest.approx(gs.auc(dup_y, dup_s)[0])
    assert np.isnan(gs.auc(np.zeros(0, bool), np.zeros(0))[0])
    assert np.isnan(gs.average_precision(np.zeros(0, bool), np.zeros(0))[0])
    assert gs.recall_at(y, s, 0.75)[0] == pytest.approx(0.5)


def test_stats_rank_crps_boot_050_r11():
    assert gs.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert gs.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert gs.spearman_brown(0.5) == pytest.approx(2 / 3)
    assert gs.sign_agreement([1, -1, 1], [2, 0, -1]) == pytest.approx(0.5)
    rng = np.random.default_rng(3)
    z = rng.integers(0, 20, (5, 7, 3)).astype(np.float64)
    y = rng.integers(0, 20, (5, 3)).astype(np.float64)
    brute = np.abs(z - y[:, None]).mean(1) - 0.5 * np.abs(z[:, :, None] - z[:, None, :]).mean((1, 2))
    np.testing.assert_allclose(gs.crps_bins(z, y), brute)
    w = gs.boot_weights(9, 20, 4)
    assert w.shape == (20, 9) and (w.sum(1) == 9).all()
    np.testing.assert_array_equal(w, gs.boot_weights(9, 20, 4))
    assert gs.wilson(54, 297) == ec.wilson(54, 297)
    assert gs.fisher_p(10, 50, 20, 50) == ec.fisher_p(10, 50, 20, 50)
    d = gs.paired(1.0, [0.9, 1.1, 1.0], 0.5, [0.4, 0.6, 0.5])
    assert d["diff"] == pytest.approx(0.5) and not d["within_noise"]


def _branch_games():
    out = []
    meas = {"none": (0.5, 0.5), "force_bunker": (0.8, 0.7), "ban_bunker_90s": (0.2, 0.1)}
    for p in range(6):
        for a, (hs, h8) in meas.items():
            for r in range(4):
                out.append(gb.Game(f"p{p}", f"t{p // 2}", a, r, f"{p}/{a}/{r}.rep", hs + 0.05 * ((r + p) % 2), h8))
    return out


def test_branch_effect_signs_k265_k321_k472():
    games = _branch_games()
    pred = {g: {"value": {"none": 0.0, "force_bunker": 0.3, "ban_bunker_90s": -0.2}[g.alt] + 0.01 * g.repeat,
                "event": {"none": 0.5, "force_bunker": 0.2, "ban_bunker_90s": 0.9}[g.alt]} for g in games}
    e = gb.effect(games, pred, "value", "held_8m", n_boot=50)
    assert e["pairs"] == 12 and e["trunks"] == 3
    assert e["sign_point"]["value"] == pytest.approx(1.0)
    assert e["spearman"]["value"] == pytest.approx(1.0)
    assert e["sign_alt"]["force_bunker"]["measured_nonzero"] and e["sign_alt"]["force_bunker"]["agree"]
    assert e["sign_alt_rate"] == pytest.approx(1.0)
    ev = gb.effect(games, pred, "event", "held_s", n_boot=50)
    assert ev["sign_point"]["value"] == pytest.approx(1.0)
    same = gb.effect(games, pred, "event", "held_s", n_boot=50, event_sign=1.0)
    assert same["sign_point"]["value"] == pytest.approx(0.0)


def test_trigger_steps_k470():
    from uranium.diag.gate import starts as gst

    ids, early = gst.trigger_table()
    assert len(ids) == 59 and set(early.values()) == {14400}
    scv = next(iter(early))
    build = min(i for i in ids if i not in early and i != 92)
    acts = np.zeros(3000, np.int64)
    acts[[10, 20, 30]] = [build, 92, scv]
    acts[2500] = scv
    acts[40] = 1
    assert gst.trigger_steps(acts, 0, 6).tolist() == [10, 20, 30]
    assert gst.trigger_steps(acts, 15, 6).tolist() == [20, 30]


def test_hidden_mask_k475():
    from uranium.diag.gate import hidden as gh

    pairs = (np.array([2, 4]), np.array([0, 1]), np.array([5, 5]))
    y = np.array([[0, 0, 3, 0, 5], [0, 0, 1, 0, 2]], np.uint16)
    me = np.array([[3, 5], [2, 2]], np.uint16)
    h = gh.hidden_mask(y, me, pairs, 5)
    assert h.tolist() == [[True, True, False, True, True], [True, True, True, True, False]]


def test_seen_pairs_real_table_k475():
    from types import SimpleNamespace

    from uranium import tables as ut
    from uranium import wmlabel as wl
    from uranium.diag import binstats as bs
    from uranium.diag.gate import hidden as gh

    t = bs.load_table()
    mode = {grp: [wl.BIN_REPS if m == bs.MODE_REPS else wl.BIN_INT for m in t[grp]["mode"]] for grp in ("priv", "self")}
    bins = SimpleNamespace(priv_mode=mode["priv"], self_mode=mode["self"], priv_n=t["priv"]["n_bins"], self_n=t["self"]["n_bins"])
    pc, sc, cap = gh.seen_pairs(bins, ut.sc_enemy_cols().stop)
    assert len(pc) == len(ut.observed()) and (cap >= 1).all()
    assert (pc == 115 + 2 * np.arange(len(pc))).all()


def test_model_settings_from_state_k475():
    from uranium.diag.gate import load as gl
    from uranium.model.world import WMConfig

    meta = {gl.WM_KEY: {"action": 16, "sample": 16}, gl.BELIEF_KEY: {"d": 32}}
    wm, bel = gl.model_settings(meta, None, None, "x")
    assert (wm.action, wm.sample, bel) == (16, 16, {"d": 32})
    with pytest.raises(RuntimeError):
        gl.model_settings(meta, WMConfig(), None, "x")
    wm, bel = gl.model_settings({}, None, {"d": 8}, "x")
    assert wm == WMConfig() and bel == {"d": 8}


def test_table_a_counts_050_r12():
    games = ([{"result": "won", "race": "zerg", "map": "fighting_spirit", "start": "adjacent", "bot": "ZZZKBot"}] * 3
             + [{"result": "lost", "race": "zerg", "map": "fighting_spirit", "start": "diagonal", "bot": "ZZZKBot"}] * 2
             + [{"result": "draw", "race": "terran", "map": "circuit_breaker", "start": "adjacent", "bot": "Iron"}]
             + [{"result": "invalid", "race": "terran", "map": "circuit_breaker", "start": "adjacent", "bot": "Iron"}])
    t = gt.table_a(games, {"cp4": (54, 297)})
    total = t["rows"][0]
    assert (total["won"], total["n"]) == (3, 5)
    assert total["wilson"] == list(ec.wilson(3, 5))
    assert total["cp4"]["p"] == pytest.approx(ec.fisher_p(3, 5, 54, 297))
    zfs = next(r for r in t["rows"] if r["row"] == "저그 × 투혼")
    assert (zfs["won"], zfs["n"]) == (3, 5) and zfs["cp4"]["p"] is None
    assert (t["draw"], t["invalid"]) == (1, 1)
    md = gt.md_table_a(t)
    assert "3/5(60.0)" in md and "무효 1" in md


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from test_train_stage1 import BELIEF, SOURCES, TINY
    from uranium import train
    from uranium.diag.gate import load as gl
    from uranium.model.world import WMConfig
    from uranium.shard import loader as ld

    base = tmp_path_factory.mktemp("gate")
    old = tsf.STEPS
    tsf.STEPS = GAME_STEPS
    try:
        for g in range(1, 7):
            extra = {"branch_frame": 120} if g in BRANCH_GAMES else {}
            tsf._write_game(base / "data", g, crowd=True, **extra)
    finally:
        tsf.STEPS = old
    items = ld.catalog([base / "data"])
    torch.set_num_threads(2)
    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=3, seed=5, game_workers=2, label_threads=2)
    wm = WMConfig(action=16, sample=16)
    tr = train.Trainer(cfg, items, "cpu", net_sizes=TINY, wm_cfg=wm, belief_kw=BELIEF, feed_opt={"sources": SOURCES}, provisional=True)
    try:
        for _ in range(2):
            assert tr.train()
        (base / "ckpt").mkdir()
        tr.save(base / "ckpt")
    finally:
        tr.close()
    loaded = gl.load(base / "ckpt", "cpu", wm, BELIEF)
    starts = [{"rep": it.key[0], "persp": it.key[1], "step": s, "group": "interval" if s % 2 else "trigger"} for it in items for s in (3, 20, 40)]
    return {"base": base, "items": items, "loaded": loaded, "starts": starts, "sources": SOURCES}


def _pass(t, out):
    from uranium.diag.gate import measure as gm

    cfg = gm.GateCfg(lanes=2, steps=32, segment=16, save_every=2, label_threads=2, game_workers=2)
    return gm.GatePass(t["loaded"], t["items"], "cpu", out, cfg, starts=t["starts"], feed_opt={"sources": t["sources"]})


def _read(out):
    from uranium.diag.gate import measure as gm

    meta = json.loads((out / gm.STATE).read_text(encoding="utf-8"))
    with np.load(out / gm.ACC) as z:
        acc = {k: z[k] for k in z.files}
    return meta, acc, {n: gm.load_parts(out, n, meta["parts"]) for n in gm.PARTS}


@pytest.fixture(scope="module")
def ref_run(tiny):
    out = tiny["base"] / "ref"
    p = _pass(tiny, out)
    try:
        assert p.run()
    finally:
        p.close()
    return out


def test_gate_pass_shapes_050_r11(tiny, ref_run):
    from uranium.diag.gate import measure as gm

    meta, acc, parts = _read(ref_run)
    assert meta["done"] and meta["units"] and len(meta["units"]) == len(tiny["items"])
    assert acc["exp_cnt"].sum() > 0 and acc["bel_cnt"].sum() > 0
    st = parts["starts"]
    assert len(st["unit"]) == len(tiny["starts"])
    trunk = np.array([meta["units"][u]["branch_frame"] is None for u in st["unit"]])
    early = trunk & (st["step"] <= 20)
    assert early.any() and st["ok"][early].all()
    assert not st["ok"][trunk & (st["step"] == 40)].all()
    assert float(st["gr_gap"].max()) < 1e-5
    assert st["z"].shape[1] == gm.SAMPLES
    br = parts["branch"]
    assert len(br["unit"]) == len(BRANCH_GAMES)
    assert br["value"].shape == (len(BRANCH_GAMES), len(meta["distances"]))


@pytest.mark.parametrize("stop", [1, 3])
def test_gate_pass_resume_same(tiny, ref_run, stop):
    out = tiny["base"] / f"res{stop}"
    p = _pass(tiny, out)
    try:
        assert not p.run(max_windows=stop)
    finally:
        p.close()
    p = _pass(tiny, out)
    try:
        assert p.resume()
        assert p.run()
    finally:
        p.close()
    _, a, pa = _read(ref_run)
    _, b, pb = _read(out)
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    for n in pa:
        assert set(pa[n]) == set(pb[n])
        for k in pa[n]:
            np.testing.assert_array_equal(pa[n][k], pb[n][k])


def _collect(tiny, out, **kw):
    from uranium.diag.gate import trainstats as ts

    items = [it for it in tiny["items"] if it.meta.get("branch_frame") is None]
    return ts.Collect(items, tiny["loaded"].bins, out, every=5, seed=3, save_every=3, workers=2, threads=2, **kw)


@pytest.fixture(scope="module")
def train_stats(tiny):
    from uranium.diag.gate import trainstats as ts

    out = tiny["base"] / "trainstats"
    c = _collect(tiny, out)
    try:
        assert c.run()
    finally:
        c.close()
    ts.fit(out, alphas=(1.0, 100.0))
    return out


def test_trainstats_resume_same_k471(tiny, train_stats):
    from uranium.diag.gate import trainstats as ts

    out = tiny["base"] / "trainstats_res"
    c = _collect(tiny, out)
    try:
        assert not c.run(max_games=1)
    finally:
        c.close()
    c = _collect(tiny, out)
    try:
        assert c.resume() and c.done == 1
        assert c.run()
    finally:
        c.close()
    fa, ya = ts.read_pool(train_stats)
    fb, yb = ts.read_pool(out)
    np.testing.assert_array_equal(fa, fb)
    np.testing.assert_array_equal(ya, yb)
    assert len(fa) and ya.shape[1] == 387
    na = sorted(p.name for p in train_stats.glob("ridge_stats_*.npz"))
    nb = sorted(p.name for p in out.glob("ridge_stats_*.npz"))
    assert len(na) == 1 and len(nb) == 1
    with np.load(train_stats / na[0]) as za, np.load(out / nb[0]) as zb:
        for k in za.files:
            np.testing.assert_array_equal(za[k], zb[k])
    w = ts.read_ridge(train_stats)
    assert set(w) == {1, 8, 16, 32} and np.isfinite(w[8]).all()


def test_gate_starts_k470(tiny):
    from uranium.diag.gate import starts as gst

    ids, _ = gst.trigger_table()
    trig = min(ids)

    def acts(it):
        a = np.zeros(int(it.steps(6)), np.int64)
        a[::7] = trig
        return a

    kw = dict(trigger=10, interval=8, every=10, seed=4, step_frames=6, actions_of=acts)
    s = gst.gate_starts(tiny["items"], **kw)
    assert s == gst.gate_starts(tiny["items"], **kw)
    groups = [x["group"] for x in s]
    assert groups.count("trigger") == 10 and groups.count("interval") == 8
    assert len({(x["rep"], x["persp"], x["step"]) for x in s}) == len(s)
    firsts = {it.key: (60 if it.meta.get("branch_frame") else 0) for it in tiny["items"]}
    for x in s:
        if x["group"] == "trigger":
            assert x["step"] % 7 == 0
    assert all(x["step"] >= 0 for x in s) and firsts


def test_gate_report_half_round_k321_k333(tiny, ref_run, train_stats):
    from uranium.diag.gate import marginal
    from uranium.diag.gate import report as gr
    from uranium.diag.gate import trainstats as ts

    run = gr.Run(ref_run)
    base = marginal.baseline(run, train_stats, 60.0, seed=1)
    rep = gr.strip(gr.report(run, baseline=base, n_boot=20, ridge=ts.read_ridge(train_stats)))
    assert np.isfinite(rep["①-7"]["value"]) and np.isfinite(rep["①-8"]["value"]) and np.isfinite(rep["①-10"]["value"])
    assert set(rep["①-9"]) == {"model.m32", "model.m4", "baseline.m32", "baseline.m4"}
    assert 0 < rep["①-9"]["model.m32"]["hidden_cells"] <= rep["①-9"]["model.m32"]["starts"] * 387
    ol = rep["①-1·①-2·①-3"]["interval"]
    assert "①-1.self.j8.ridge" in ol and np.isfinite(ol["①-1.self.j8.ridge"]["value"])
    hr = gr.half_round(run, run, n_boot=20)
    assert hr["stop_candidate"] and hr["①-7"]["diff"] == 0.0
    cmp = gr.compare_full(run, run, n_boot=20)
    assert cmp["diff"]["①-8"]["diff"] == 0.0
    rows = gt.table_b(cmp)
    assert rows[0]["metric"] == "①-7" and "①-8" in gt.md_table_b(rows)
    json.dumps(cmp, allow_nan=True)


def test_gate_branch_predictions_join(tiny, ref_run):
    from uranium.diag.gate import report as gr

    run = gr.Run(ref_run)
    rel_of = {f"g{i}.rep": (u["rep"], u.get("player_id")) for i, u in enumerate(run.units)}
    games = [gb.Game("p0", "t0", "none", 0, f"g{i}.rep", 1.0, 1.0) for i, u in enumerate(run.units)]
    pred, missing = gb.predictions(run, rel_of, games, 8)
    assert len(pred) == len(BRANCH_GAMES) and len(missing) == len(run.units) - len(BRANCH_GAMES)
