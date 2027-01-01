import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import test_shard_feed as tsf
from uranium.diag.gate import branch as gb
from uranium.diag.gate import stats as gs
from uranium.diag.gate import tables as gt
from uranium.diag.gate import understand as gu
from uranium.shard import loader as ld
from uranium.measure import eval_common as ec

pytestmark = pytest.mark.cpp

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[2]
GAME_STEPS = 70
BRANCH_GAMES = (5, 6)
ZERG_GAMES = (1, 2, 3)
PROBE_ROWS = 10
TEACHER_GAMES = (2, 4)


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
    one = SimpleNamespace(**{**vars(bins), "self_mode": list(bins.self_mode)})
    one.self_mode[ut.sc_seen_col(ut.observed()[0])] = wl.BIN_REPS
    with pytest.warns(UserWarning, match="1 unit types"):
        assert len(gh.seen_pairs(one, ut.sc_enemy_cols().stop)[0]) == len(pc) - 1
    none = SimpleNamespace(**{**vars(bins), "self_mode": [wl.BIN_REPS] * len(bins.self_mode)})
    with pytest.raises(RuntimeError, match="no unit type"):
        gh.seen_pairs(none, ut.sc_enemy_cols().stop)
    with pytest.warns(UserWarning, match="provisional"):
        gh.seen_pairs(SimpleNamespace(**vars(none), source="provisional"), ut.sc_enemy_cols().stop)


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
    assert (total["won"], total["n"]) == (3, 6)
    assert total["wilson"] == list(ec.wilson(3, 6))
    assert total["cp4"]["p"] == pytest.approx(ec.fisher_p(3, 6, 54, 297))
    zfs = next(r for r in t["rows"] if r["row"] == "저그 × 투혼")
    assert (zfs["won"], zfs["n"]) == (3, 5) and zfs["cp4"]["p"] is None
    tcb = next(r for r in t["rows"] if r["row"] == "테란 × 서킷브레이커")
    assert (tcb["won"], tcb["n"]) == (0, 1)
    assert (t["draw"], t["invalid"]) == (1, 1)
    md = gt.md_table_a(t)
    assert "3/6(50.0)" in md and "무효 1" in md and "- 무효 이유: 이유 안 적힘 1" in md
    zzz = gt.BOT_LABEL["ZZZKBot"]
    t2 = gt.table_a(games, {"cp4": {"전체": (54, 297), "ZZZKBot": (10, 50)}})
    zr = next(r for r in t2["rows"] if r["row"] == zzz)
    assert zr["cp4"]["p"] == pytest.approx(ec.fisher_p(3, 5, 10, 50)) and zzz in gt.md_table_a(t2, "표 A (탐색 켬)")
    tl = gt.table_a([{"result": "time_limit", "race": "zerg", "map": "fighting_spirit", "start": "adjacent", "bot": "Iron"}], {})
    assert (tl["rows"][0]["won"], tl["rows"][0]["n"], tl["time_limit"]) == (0, 1, 1)


def test_table_b_branch_rows_050_r11():
    e = {"sign_point": {"value": 0.6, "lo": 0.5, "hi": 0.7}, "spearman": {"value": 0.2, "lo": 0.0, "hi": 0.4}, "sign_alt_rate": 0.5,
         "sign_alt": {"ban": {"agree": True}, "force": {"agree": None}}}
    ref = {"k8": {"value~held_8m": {**e, "sign_point": {"value": 0.4, "lo": 0.3, "hi": 0.5}, "sign_alt_rate": 1.0}}}
    rows = gt.table_b({"cur": {}, "ref": {}, "diff": {}}, {"k8": {"value~held_8m": e}}, ref)
    by = {r["metric"].split("held_8m ")[1]: r for r in rows}
    assert set(by) == {"㉮ sign_point", "Spearman", "㉯ sign_alt_rate", "㉯ ban", "㉯ force"}
    assert by["㉮ sign_point"]["diff"]["diff"] == pytest.approx(0.2) and by["㉯ sign_alt_rate"]["diff"]["diff"] == pytest.approx(-0.5)
    assert by["㉯ ban"]["cur"]["value"] == 1.0 and by["㉯ force"]["diff"] == {}
    md = gt.md_table_b(rows)
    leaf = {"value": 1.0, "lo": 0.5, "hi": 1.5}
    cmp = {"cur": {k: leaf for k in ("①-7.iron", "①-6.iron", "BC", "agree", "agree_full")}, "ref": {"BC": {"value": 2.0, "lo": 1.0, "hi": 3.0}},
           "diff": {"BC": {"diff": -1.0, "lo": -1.5, "hi": -0.5}}}
    names = [r["metric"] for r in gt.table_b(cmp)]
    assert names == ["①-7 Iron 관점", "①-6 Iron 관점", "단계 ② BC 검증 NLL", "②-6 교사 일치율(행동 종류, 주)", "②-6 교사 일치율(전체 행동)"]
    assert "| 단계 ② BC 검증 NLL | 1.0000 | 0.5000~1.5000 | 2.0000 | -1.0000 | -1.5000~-0.5000 |" in gt.md_table_b(gt.table_b(cmp))
    assert "㉯ sign_alt_rate | 0.5000 |  | 1.0000 | -0.5000 |" in md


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
            if g in TEACHER_GAMES:
                extra["teacher_col"] = tsf.teacher_blob(tsf.teacher_dense_raws(GAME_STEPS), repeats=())
            tsf._write_game(base / "data", g, crowd=True, **extra)
    finally:
        tsf.STEPS = old
    items = ld.catalog([base / "data"])
    for it in items:
        it.meta["enemy_race"] = "Z" if it.key[0] in {tsf.hashlib.sha256(bytes([g])).hexdigest() for g in ZERG_GAMES} else "P"
    torch.set_num_threads(2)
    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=3, seed=5, game_workers=2, label_threads=2)
    wm = WMConfig(action=16, sample=16)
    tr = train.Trainer(cfg, items, "cpu", net_sizes=TINY, wm_cfg=wm, belief_kw=BELIEF, feed_opt={"sources": SOURCES}, provisional=True, exclude="e" * 64)
    try:
        for _ in range(2):
            assert tr.train()
        (base / "ckpt").mkdir()
        tr.save(base / "ckpt")
    finally:
        tr.close()
    loaded = gl.load(base / "ckpt", "cpu", wm, BELIEF)
    starts = [{"rep": it.key[0], "persp": it.key[1], "step": s, "group": "interval" if s % 2 else "trigger"} for it in items for s in (3, 20, 40)]
    first = sorted(items, key=lambda it: it.key)[0].key
    starts[0]["sets"] = {"all": starts[0]["group"], "human": "interval"}
    starts += [{"rep": first[0], "persp": first[1], "step": s, "group": "trigger", "sets": {"human": "trigger"}} for s in (10, 30)]
    return {"base": base, "items": items, "loaded": loaded, "starts": starts, "sources": SOURCES}


def _pass(t, out):
    from uranium.diag.gate import measure as gm

    cfg = gm.GateCfg(lanes=2, steps=32, segment=16, save_every=2, label_threads=2, game_workers=2, probe_rows=PROBE_ROWS)
    return gm.GatePass(t["loaded"], t["items"], "cpu", out, cfg, starts=t["starts"], feed_opt={"sources": t["sources"]})


def _read(out):
    from uranium.diag.gate import measure as gm

    meta = json.loads((out / gm.STATE).read_text(encoding="utf-8"))
    acc = gm.read_acc(out, meta)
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
    from uranium.shard.trainfeed import tally_total

    lab = tally_total(meta["labels"])
    assert lab["games"] == len(tiny["items"]) and lab["record"]["commands"] > 0 and sum(lab["bc_reason"].values()) == lab["rows"] > 0
    st = parts["starts"]
    assert len(st["unit"]) == len(tiny["starts"])
    trunk = np.array([meta["units"][u]["branch_frame"] is None for u in st["unit"]]) & (st["group"] >= 0)
    early = trunk & (st["step"] <= 20)
    assert early.any() and st["ok"][early].all()
    assert not st["ok"][trunk & (st["step"] == 40)].all()
    assert float(st["gr_gap"].max()) < 1e-5
    assert st["z"].shape[1] == gm.SAMPLES
    br = parts["branch"]
    assert len(br["unit"]) == len(BRANCH_GAMES)
    pr, tl = parts["probe"], parts["timeline"]
    assert len(pr["unit"]) == PROBE_ROWS * len(tiny["items"]) and pr["x"].ndim == 2 and np.isfinite(pr["x"]).all()
    assert len(set(zip(pr["unit"].tolist(), pr["step"].tolist()))) == len(pr["unit"])
    zerg = np.array([gu.is_zerg(u["enemy_race"]) for u in meta["units"]])
    have = np.isfinite(tl["p_bunker"])
    assert zerg.sum() == len(ZERG_GAMES) and (have == zerg[tl["unit"]]).all() and have.any()
    pb = tl["p_bunker"][have]
    assert ((pb >= 0) & (pb <= 1)).all() and (pb[tl["open"][have] == 0] == 0).all()
    per_unit = np.bincount(tl["unit"], minlength=len(meta["units"]))
    its = sorted(tiny["items"], key=lambda it: it.key)
    firsts = np.array([ld.branch_first_step(it.meta, meta["step_frames"]) for it in its])
    steps = np.array([it.steps(meta["step_frames"]) for it in its])
    np.testing.assert_array_equal(per_unit, steps - firsts)
    assert set(np.unique(tl["arrive"]).tolist()) <= {0, 1, gu.UNKNOWN}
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
    ma, a, pa = _read(ref_run)
    mb, b, pb = _read(out)
    assert ma["labels"] == mb["labels"]
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    for n in pa:
        assert set(pa[n]) == set(pb[n])
        for k in pa[n]:
            np.testing.assert_array_equal(pa[n][k], pb[n][k])


class _Kill(BaseException):
    pass


@pytest.mark.parametrize("where", ["window", "save"])
def test_gate_pass_kill_resume_same(tiny, ref_run, monkeypatch, where):
    from uranium.diag.gate import measure as gm

    out = tiny["base"] / f"kill_{where}"
    hits = {"n": 0}
    if where == "window":
        orig = gm.GatePass._specials

        def boom(self, win, c):
            orig(self, win, c)
            hits["n"] += 1
            if hits["n"] == 5:
                raise _Kill()

        monkeypatch.setattr(gm.GatePass, "_specials", boom)
    else:
        orig = gm._atomic

        def boom(path, write):
            if path.name == gm.STATE:
                hits["n"] += 1
                if hits["n"] == 2:
                    raise _Kill()
            orig(path, write)

        monkeypatch.setattr(gm, "_atomic", boom)
    p = _pass(tiny, out)
    try:
        with pytest.raises(_Kill):
            p.run()
    finally:
        p.close()
    monkeypatch.undo()
    if where == "save":
        assert len(list(out.glob(f"{gm.ACC}_*.npz"))) == 2
    p = _pass(tiny, out)
    try:
        assert p.resume()
        assert p.run()
    finally:
        p.close()
    _, a, pa = _read(ref_run)
    _, b, pb = _read(out)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    for n in pa:
        assert set(pa[n]) == set(pb[n])
        for k in pa[n]:
            np.testing.assert_array_equal(pa[n][k], pb[n][k])
    assert len(list(out.glob(f"{gm.ACC}_*.npz"))) == 1 and len(list(out.glob(f"{gm.LANES}_*.pt"))) == 1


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


def test_gate_starts_k470(tiny, monkeypatch):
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
    half = {it.key for it in sorted(tiny["items"], key=lambda it: it.key)[:3]}
    monkeypatch.setitem(gst.SET_RULES, "human", lambda it: it.key in half)
    s2 = gst.gate_starts(tiny["items"], sets=("all", "human"), **kw)
    for name in ("all", "human"):
        g = [x["sets"][name] for x in s2 if name in x["sets"]]
        assert g.count("trigger") == 10 and g.count("interval") == 8
    assert all((x["rep"], x["persp"]) in half for x in s2 if "human" in x["sets"])
    assert [{k: v for k, v in x.items() if k != "sets"} for x in s2 if "all" in x["sets"]] == [{k: v for k, v in x.items() if k != "sets"} for x in s]
    with pytest.raises(ValueError, match="'all'"):
        gst.gate_starts(tiny["items"], sets=("human",), **kw)
    from types import SimpleNamespace

    from uranium.diag.gate import measure as gm
    fake = SimpleNamespace(unit_of_key={(x["rep"], int(x["persp"])): 0 for x in s2})
    only_h = [x for x in s2 if "human" in x["sets"]]
    with pytest.raises(ValueError, match="'all' set"):
        gm.GatePass._start_keys(fake, [{**x, "sets": {"human": x["sets"]["human"]}} for x in only_h])
    assert gm.GatePass._start_keys(fake, s2)


@pytest.mark.parametrize("outcome_change,belief_change,worsened,stop_candidate", [
    ((1, 2), (2, 3), True, False),
    ((1, 2), (-1, 2), False, False),
    ((0, 2), (2, 3), False, False),
    ((-1, 2), (0, 2), False, True),
    ((-2, -1), (-3, -2), False, False),
])
def test_half_round_worsening_050_r11(outcome_change, belief_change, worsened, stop_candidate):
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import report as gr

    def run(outcome_delta, belief_delta):
        exp = np.full((2, len(gm.HEAD_K), len(gm.TERMS)), 3.0)
        exp[:, :, gm.TERMS.index("outcome")] += np.asarray(outcome_delta)[:, None]
        return SimpleNamespace(units=[{}, {}], keys=lambda: [("a", 0), ("b", 0)],
                               acc={"exp_sum": exp, "exp_cnt": np.ones_like(exp), "bel_sum": 5.0 + np.asarray(belief_delta),
                                    "bel_cnt": np.ones(2), "rec_sum": np.ones(2), "rec_cnt": np.ones(2)})

    result = gr.half_round(run((0, 0), (0, 0)), run(outcome_change, belief_change))
    assert result["both_primary_metrics_worsened"] is worsened
    assert result["stop_candidate"] is stop_candidate
    assert result["decides"] == ["①-7", "①-8"]
    assert result["①-7"]["diff"] == np.mean(outcome_change)
    assert result["①-8"]["diff"] == np.mean(belief_change)
    assert result["①-7.no_outcome"] == {"cur": 9.0, "prev": 9.0}


def _half_round_run(exp_sum, exp_cnt, bel_sum, bel_cnt):
    n = len(exp_sum)
    acc = {"exp_sum": exp_sum, "exp_cnt": exp_cnt, "bel_sum": bel_sum, "bel_cnt": bel_cnt,
           "rec_sum": np.ones(n), "rec_cnt": np.ones(n)}
    return SimpleNamespace(units=[{} for _ in range(n)], keys=lambda: [(str(i), 0) for i in range(n)],
                           acc={k: np.asarray(v, np.float64) for k, v in acc.items()})


def test_half_round_no_outcome_uneven_counts_050_r11_050_r3():
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import report as gr

    assert gm.TERMS == ("priv", "self", "event", "outcome") and len(gm.HEAD_K) == 2
    cur = _half_round_run([[[2, 6, 1, 5], [2, 8, 3, 0]], [[10, 2, 3, 0], [10, 1, 6, 9]]],
                          [[[2, 3, 1, 1], [1, 2, 1, 0]], [[4, 1, 3, 0], [3, 1, 2, 3]]], [6, 10], [2, 2])
    prev = _half_round_run([[[3, 2, 4, 0], [5, 4, 6, 6]], [[3, 6, 2, 8], [4, 2, 18, 0]]],
                           [[[1, 2, 2, 0], [2, 1, 2, 2]], [[2, 2, 1, 4], [1, 2, 4, 0]]], [4, 8], [2, 2])
    cur_near, cur_far = 12 / 6 + 8 / 4 + 4 / 4, 12 / 4 + 9 / 3 + 9 / 3
    prev_near, prev_far = 6 / 3 + 8 / 4 + 6 / 3, 9 / 3 + 6 / 3 + 24 / 6
    assert (cur_near, cur_far, prev_near, prev_far) == (5, 9, 6, 9)

    result = gr.half_round(prev, cur)
    assert result["①-7.no_outcome"] == {"cur": 7.0, "prev": 7.5}
    assert result["①-7"]["diff"] == ((5 + 5 / 1) + (9 + 9 / 3)) / 2 - ((6 + 8 / 4) + (9 + 6 / 2)) / 2 == 1.0
    assert result["①-8"]["diff"] == 16 / 4 - 12 / 4

    full = [gr.unit_stats(r, gs.boot_weights(2), np.ones(2, bool)) for r in (cur, prev)]
    rows = gt.table_b({"cur": gr.strip(full[0]), "ref": gr.strip(full[1]), "diff": {}})
    row = next(r for r in rows if r["metric"] == "①-7 승패 항 제외")
    assert (row["cur"]["value"], row["ref"]["value"]) == (7.0, 7.5)


@pytest.mark.parametrize("missing", ["explicit_nan", "belief_count_zero", "both"])
@pytest.mark.parametrize("change", [0.0, 1.0])
def test_half_round_no_finite_interval_050_r11(missing, change):
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import report as gr

    shape = (2, len(gm.HEAD_K), len(gm.TERMS))

    def run(delta):
        exp_bad, bel_bad = missing != "belief_count_zero", missing != "explicit_nan"
        return _half_round_run(np.full(shape, np.nan if exp_bad else 3.0 + delta), np.ones(shape),
                               np.zeros(2) if bel_bad else np.full(2, 5.0 + delta), np.zeros(2) if bel_bad else np.ones(2))

    result = gr.half_round(run(0.0), run(change))
    for metric, absent in (("①-7", missing != "belief_count_zero"), ("①-8", missing != "explicit_nan")):
        assert np.isnan([result[metric]["lo"], result[metric]["hi"]]).all() == absent
        assert result[metric]["within_noise"] is (None if absent else change == 0.0)
    assert result["stop_candidate"] is False
    assert result["both_primary_metrics_worsened"] is False


def test_gate_report_half_round_k321_k333_050_r11_050_r3(tiny, ref_run, train_stats):
    from uranium.diag.gate import marginal
    from uranium.diag.gate import report as gr
    from uranium.diag.gate import trainstats as ts

    run = gr.Run(ref_run)
    base = marginal.baseline(run, train_stats, 60.0, seed=1)
    rep = gr.strip(gr.report(run, baseline=base, n_boot=20, ridge=ts.read_ridge(train_stats)))
    assert np.isfinite(rep["①-7"]["value"]) and np.isfinite(rep["①-8"]["value"]) and np.isfinite(rep["①-10"]["value"])
    assert set(rep["①-9"]) == {"model.m32", "model.m4", "baseline.m32", "baseline.m4", "start_set"}
    n_all = sum("sets" not in x or "all" in x["sets"] for x in tiny["starts"])
    assert rep["①-9"]["model.m32"]["starts"] == n_all
    rh = gr.strip(gr.report(run, baseline=base, n_boot=20, start_set="human"))
    assert rh["①-9"]["model.m32"]["starts"] == 3 and rh["①-9"]["start_set"] == "human"
    assert sum(v["starts"] for k, v in rep["①-1·①-2·①-3"].items()) == n_all
    st = run.part("starts")
    only9 = st["group"] < 0
    assert only9.any() and not st["ok"][only9].any() and not st["ok_k"][only9].any() and not st["e_self"][only9].any()
    assert st["ok"][~only9].any() and (st["set_group"][only9, 1] >= 0).all()
    assert 0 < rep["①-9"]["model.m32"]["hidden_cells"] <= rep["①-9"]["model.m32"]["starts"] * 387
    ol = rep["①-1·①-2·①-3"]["interval"]
    assert "①-1.self.j8.ridge" in ol and np.isfinite(ol["①-1.self.j8.ridge"]["value"])
    hr = gr.half_round(run, run, n_boot=20)
    assert hr["stop_candidate"] and hr["①-7"]["diff"] == 0.0
    cmp = gr.compare_full(run, run, n_boot=20)
    assert cmp["diff"]["①-8"]["diff"] == 0.0
    rows = gt.table_b(cmp)
    assert rows[0]["metric"] == "①-7" and "①-8" in gt.md_table_b(rows)
    assert rows[1]["metric"] == "①-7 승패 항 제외"
    value = hr["①-7.no_outcome"]["cur"]
    assert rows[1]["cur"]["value"] == rows[1]["ref"]["value"] == value
    assert f"| ①-7 승패 항 제외 | {value:.4f} |  | {value:.4f} |  |  |" in gt.md_table_b(rows)
    json.dumps(cmp, allow_nan=True)


def test_gate_compare_needs_same_start_points_050_r11(tiny, ref_run):
    from uranium.diag.gate import report as gr

    def run(**meta):
        r = gr.Run(ref_run)
        r.meta = {k: v for k, v in {**r.meta, **meta}.items() if v is not None}
        return r

    a = run()
    assert a.meta["starts"] > 0 and a.meta["starts_sha256"]
    for cur, ref in ((a, run(starts_sha256="0" * 64)), (a, run(starts_sha256=None)), (run(starts_sha256=None), a)):
        with pytest.raises(ValueError, match="start points differ"):
            gr.compare_full(cur, ref, n_boot=20)
    want = json.dumps(gr.compare_full(a, a, n_boot=20))
    for cur, ref in ((a, run()), (run(starts_sha256=None), run(starts_sha256=None)), (a, run(starts=0, starts_sha256="0" * 64))):
        got = gr.compare_full(cur, ref, n_boot=20)
        assert json.dumps(got) == want and got["diff"]["①-9"]["model.m32"]["crps"]["diff"] == 0.0


def _quality_by_hand(z, y, hidden, m, events):
    from uranium.diag.gate import measure as gm

    got = {k: [] for k in ("cover", "expect", "calib", "crps", "brier")}
    for r in range(y.shape[0]):
        for c in range(y.shape[1]):
            if not hidden[r, c]:
                continue
            s = [float(z[r, k, c]) for k in range(m)]
            t, extra = float(y[r, c]), float(z[r, gm.SAMPLES - 1, c])
            cover, expect = float(min(s) <= t <= max(s)), float(min(s) <= extra <= max(s))
            got["cover"].append(cover)
            got["expect"].append(expect)
            got["calib"].append(cover - expect)
            if c >= y.shape[1] - events:
                got["brier"].append((sum(s) / m - t) ** 2)
            else:
                got["crps"].append(sum(abs(v - t) for v in s) / m - sum(abs(v - u) for v in s for u in s) / (2 * m * m))
    return {k: sum(v) / len(v) for k, v in got.items()}


def test_belief_quality_matches_hand_count_036_ac4():
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import report as gr

    rng = np.random.default_rng(11)
    events, plain, rows = len(gr.EVENTS), 4, 3
    z = rng.integers(4, 8, (rows, gm.SAMPLES, plain + events))
    z[:, :4, :plain] = np.arange(4, 8)[None, :, None]
    z[:, :, plain:] = rng.integers(0, 2, (rows, gm.SAMPLES, events))
    z[:, gm.SAMPLES - 1, 0] = (5, 9, 7)
    y_idx = np.zeros((rows, plain + events), np.int64)
    y_frac = np.zeros((rows, plain + events), np.float32)
    y_idx[:, :plain] = [[5, 7, 9, 60], [4, 7, 2, 60], [6, 4, 8, 60]]
    y_frac[0, 0], y_frac[2, 2] = 0.25, 0.5
    y_idx[:, plain] = 1
    y_idx[:, plain + 2] = 1 - z[:, :gm.M_BIG, plain + 2].mean(1).round().astype(np.int64)
    hidden = np.zeros((rows, plain + events), bool)
    hidden[:, :3] = hidden[:, plain:plain + 2] = True
    hidden[1, 1] = False

    def quality(mask):
        st = {"unit": np.array([0, 0, 1]), "set_group": np.zeros((rows, len(gm.SETS)), np.int64), "z": z, "y_idx": y_idx, "y_frac": y_frac, "hidden": mask}
        return gr.belief_quality(SimpleNamespace(part={"starts": st}.__getitem__, out="fake"), np.ones((5, 2)), np.ones(2, bool))

    seen = hidden.copy()
    seen[:, 3] = seen[:, plain + 2] = True
    got, leaked = quality(hidden), quality(seen)
    for m in (gm.M_BIG, gm.M_SMALL):
        for mask, out in ((hidden, got), (seen, leaked)):
            want = _quality_by_hand(z, y_idx + y_frac.astype(np.float64), mask, m, events)
            for k, v in want.items():
                assert out[f"model.m{m}"][k]["value"] == pytest.approx(v, abs=1e-12), (m, k)
            assert out[f"model.m{m}"]["hidden_cells"] == mask.sum()
        for k in ("cover", "expect", "calib", "crps", "brier"):
            assert got[f"model.m{m}"][k]["value"] != pytest.approx(leaked[f"model.m{m}"][k]["value"], abs=1e-6), (m, k)


@pytest.mark.parametrize("m", [4, 32])
def test_range_cover_expected_share_uniform_036_ac4(m):
    rng = np.random.default_rng(12)
    _, expect = gs.range_cover(rng.random((20000, m, 1)), rng.random((20000, 1)), rng.random((20000, 1)))
    assert expect.mean() == pytest.approx((m - 1) / (m + 1), abs=0.015)


def test_gate_branch_predictions_join(tiny, ref_run):
    from uranium.diag.gate import report as gr

    run = gr.Run(ref_run)
    rel_of = {f"g{i}.rep": (u["rep"], u.get("player_id")) for i, u in enumerate(run.units)}
    games = [gb.Game("p0", "t0", "none", 0, f"g{i}.rep", 1.0, 1.0) for i, u in enumerate(run.units)]
    pred, missing = gb.predictions(run, rel_of, games, 8)
    assert len(pred) == len(BRANCH_GAMES) and len(missing) == len(run.units) - len(BRANCH_GAMES)


def _tl(steps, **cols):
    tl = np.zeros(len(steps), gu.TIMELINE)
    tl["unit"], tl["step"] = 0, steps
    tl["p_bunker"] = np.nan
    for k, v in cols.items():
        tl[k] = v
    return tl


def test_understanding_labels_k476():
    sf = 6
    steps = np.arange(0, 1200)
    f = 1 + sf * steps
    pool = (f >= 1801).astype(int)
    town = 1 + (f >= 3001)
    arrive = np.zeros(len(steps), int)
    arrive[np.flatnonzero(f == 3001)] = 1
    arrive[-1] = gu.UNKNOWN
    army = steps // 100
    seen = steps // 200
    g = gu.Game(_tl(steps, pool=pool, town=town, arrive=arrive, army=army, seen=seen, scv=steps // 50, own_army=steps // 25, rax=2), sf)
    assert g.first_arrival == 3007 and g.known_until == 1 + sf * 1198 + sf
    rows = np.array([0, 299, 300, 400, 480, 501, 900, 1190])
    lb = gu.labels(g, rows, {"enemy_race": "Z", "result": 0})
    fr = 1 + sf * rows
    y, ok = lb["pool_time"]
    np.testing.assert_array_equal(ok, fr >= 1801)
    assert (y[ok] == 1801 / 24).all()
    assert lb["rush_z"][0][0] == 1.0 and lb["rush_z"][1].all()
    assert lb["exp_time"][1].tolist() == (fr >= 3001).tolist()
    np.testing.assert_array_equal(lb["hidden_army"][0], rows // 100 - rows // 200)
    y, ok = lb["ge1_in60"]
    np.testing.assert_array_equal(ok, fr < 3007)
    np.testing.assert_array_equal(y[ok], (3007 - fr[ok] <= 1440).astype(float))
    y, ok = lb["arrive_1m"]
    np.testing.assert_array_equal(y, ((fr < 3007) & (3007 <= fr + 1440)).astype(float))
    assert not ok[-1] and ok[:-1].all()
    y, ok = lb["dscv_1m"]
    j = (1440 + fr - 1 + sf - 1) // sf
    sel = j < 1200
    np.testing.assert_array_equal(ok, sel)
    np.testing.assert_array_equal(y[sel], j[sel] // 50 - rows[sel] // 50)
    assert lb["win"][1].all() and (lb["win"][0] == 1).all()
    assert not gu.labels(g, rows, {"enemy_race": "P", "result": 2})["win"][1].any()
    assert not gu.labels(g, rows, {"enemy_race": "P", "result": 2})["rush_z"][1].any()


def test_bunker_prior_values_k477():
    sf = 6
    steps = np.arange(0, 600)
    f = 1 + sf * steps
    zl = (f >= 1201).astype(int)
    arrive = np.zeros(len(steps), int)
    arrive[400] = 1
    p = np.where(steps % 10 == 0, 0.2, 0.01)
    op = (steps >= 250).astype(int)
    g = gu.Game(_tl(steps, zergling=zl, arrive=arrive, p_bunker=p, open=op), sf)
    v = gu.bunker_values(g)
    seen = (f >= 1201) & (f < 1201 + 1440)
    assert v["seen_n"] == seen.sum() and v["seen_p_max"] == pytest.approx(0.2)
    assert v["seen_open"] == pytest.approx(op[seen].mean()) and v["seen_p_mean"] == pytest.approx(p[seen].mean())
    pre = steps <= 400
    assert v["pre_n"] == pre.sum() and v["pre_open"] == pytest.approx(op[pre].mean())


def test_understanding_and_bunker_report_k476_k477(tiny, ref_run, monkeypatch):
    from uranium.diag.gate import report as gr

    monkeypatch.setattr(gu, "MIN_GAMES", 2)
    run = gr.Run(ref_run)
    res = gu.understanding(run, n_boot=20)
    assert set(res) == {q[1] for q in gu.QUESTIONS}
    assert res["arrive_1m"]["changed"] and res["time_s"]["rows"] > 0
    fitted = [k for k, v in res.items() if "x" in v]
    assert "time_s" in fitted
    assert all(np.isfinite(res[k]["x"]["value"]) for k in fitted)
    assert res == gu.understanding(run, n_boot=20)
    b = gu.bunker_prior(run, n_boot=20)
    assert b["games"] == len(ZERG_GAMES) and b["pre_n"]["n"] == len(ZERG_GAMES)


def test_bunker_p_matches_policy_forward_k477(tiny):
    from uranium import tables as ut
    from uranium.diag.gate import measure as gm
    from uranium.shard import trainfeed as tf

    gaps, seen = [], []

    class Check(gm.GatePass):
        def _bunker(self, c, tl, want):
            super()._bunker(c, tl, want)
            s0, s1 = c["s0"], c["s1"]
            u = c["units"][:, s0:s1]
            m = want[:, s0:s1] & self.zerg[u]
            if not m.any():
                return
            first = torch.from_numpy((c["rows"]["flags"][:, s0:s1] & tf.ROW_START) != 0)
            out = self.model.net.forward_seq(c["obs"], None, c["base"], s1 - s0, first)
            ref = out.heads["dists"]["action"].view(m.shape[0], m.shape[1], -1)[..., self.bunker_id].float().exp().numpy()
            gaps.append(float(np.abs(ref[m] - tl["p_bunker"][:, s0:s1][m]).max()))
            seen.append(float(tl["p_bunker"][:, s0:s1][m].max()))

    cfg = gm.GateCfg(lanes=2, steps=32, segment=16, save_every=2, label_threads=2, game_workers=2)
    p = Check(tiny["loaded"], tiny["items"], "cpu", tiny["base"] / "bunker_check", cfg, feed_opt={"sources": tiny["sources"]})
    p.bunker_id = ut.action_id("Move_Pos")
    try:
        with torch.no_grad():
            assert p.run()
    finally:
        p.close()
    assert gaps and max(gaps) < 1e-5 and max(seen) > 0


def test_army_types_k478():
    from uranium import tables as ut

    names = {ut.units()[t]["name"] for t in gu.army_types()}
    assert {"Zerg_Zergling", "Zerg_Lurker", "Protoss_Carrier", "Protoss_Reaver", "Terran_Medic", "Terran_Science_Vessel", "Zerg_Defiler"} <= names
    out = {"Zerg_Larva", "Zerg_Egg", "Zerg_Cocoon", "Zerg_Lurker_Egg", "Zerg_Overlord", "Protoss_Observer", "Terran_Dropship", "Protoss_Shuttle",
           "Protoss_Interceptor", "Protoss_Scarab", "Terran_Vulture_Spider_Mine", "Zerg_Drone", "Zerg_Hatchery", "Terran_Bunker"}
    assert not names & out
    c = gu.columns()
    assert len(c["army"]) == len(c["seen"]) == len(gu.army_types())


def test_policy_bc_nll_agree_half_round_dagger_050_r11(tiny):
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import report as gr
    from uranium.shard import trainfeed as tf

    gaps, flips, weights, deferred, missing, from_prev, from_prev_window, teacher_rows = [], [], [], [], [], [], [], []

    def found(rows, lane, js, r):
        return [j for j in js if rows["flags"][lane, j] & tf.ROW_VALID and rows["item"][lane, j] == r["item"] and rows["step"][lane, j] == r["bc_obs_step"]]

    class Check(gm.GatePass):
        prev = None

        def _score(self, sp, enc, obs, lab):
            net = self.model.net
            j = (-net.heads(sp, enc, obs, lab, 1.0, None)["joint"]).double().numpy()
            g = net.heads(sp, enc, obs, None, 0.0, None)["chosen"]
            kind = net.table.target_kind[lab.action.long()]
            same = (g["action"] == lab.action.long()).numpy()
            tu = (g["target_unit"] == lab.target_unit.long()).numpy() | (kind != 1).numpy()
            tl = (g["target_loc"] == lab.target_loc.long()).numpy() | (kind != 2).numpy()
            return j, same, same & tu & tl

        def _policy(self, win, c):
            before = {k: self.acc[k].copy() for k in ("bc_sum", "agree_sum", "agree_full_sum", "bc_deferred", "bc_no_obs")}
            super()._policy(win, c)
            s0, s1 = c["s0"], c["s1"]
            rows = c["rows"][:, s0:s1]
            w = rows["bc_weight"].astype(np.float64) * c["valid"][:, s0:s1]
            n = s1 - s0
            own, back, d, miss = [], [], 0.0, 0.0
            for lane in range(rows.shape[0]):
                for t in range(n):
                    r = rows[lane, t]
                    d += float(w[lane, t] > 0 and r["bc_obs_step"] != r["step"])
                    here = found(rows, lane, range(t + 1), r)
                    old = [] if here or self.prev is None else found(self.prev[3], lane, range(n), r)
                    if not here and not old:
                        miss += w[lane, t]
                        w[lane, t] = 0.0
                    if old and w[lane, t] > 0:
                        back.append((lane * n + t, lane * n + old[0]))
                    own.append(lane * n + (here[0] if here else t))
            first = torch.from_numpy((rows["flags"] & tf.ROW_START) != 0)
            lab, rec = win.bc_labels_of(s0, s1), win.labels_of(s0, s1)
            out = self.model.net.forward_seq(c["obs"], lab, c["base"], n, first)
            idx = torch.tensor(own)
            nll, same, full = self._score(out.sp[idx], self._enc_rows(out.enc, idx), c["obs"].index(idx), lab)
            if back:
                rr, pi = torch.tensor([a for a, _ in back]), torch.tensor([b for _, b in back])
                psp, penc, pobs, _ = self.prev
                for arr, v in zip((nll, same, full), self._score(psp[pi], self._enc_rows(penc, pi), pobs.index(pi), lab.index(rr))):
                    arr[rr.numpy()] = v
            self.prev = (out.sp, out.enc, c["obs"], rows)
            from_prev.append(len(back))
            if s0 == 0:
                from_prev_window.append(len(back))
            wf = w.reshape(-1)
            teacher_rows.append(int(((wf > 0) & ((lab.action != rec.action) | (lab.target_loc != rec.target_loc)).numpy()).sum()))
            ref = nll * wf
            units = c["units"][:, s0:s1].reshape(-1)
            got = self.acc["bc_sum"] - before["bc_sum"]
            exp = np.zeros_like(got)
            np.add.at(exp, units, np.where(np.isfinite(ref), ref, 0.0))
            gaps.append(float(np.abs(got - exp).max()))
            deferred.append((float((self.acc["bc_deferred"] - before["bc_deferred"]).sum()), d))
            missing.append((float((self.acc["bc_no_obs"] - before["bc_no_obs"]).sum()), miss))
            for k, v in (("agree_sum", same), ("agree_full_sum", full)):
                e = np.zeros_like(got)
                np.add.at(e, units, w.reshape(-1) * v)
                flips.append(float(np.abs(self.acc[k] - before[k] - e).max()))
            weights.append(float(w.sum()))

    cfg = gm.GateCfg(lanes=2, steps=32, segment=16, save_every=2, label_threads=2, game_workers=2, policy=True)
    p = Check(tiny["loaded"], tiny["items"], "cpu", tiny["base"] / "policy", cfg, starts=tiny["starts"], feed_opt={"sources": tiny["sources"]})
    try:
        assert p.run()
    finally:
        p.close()
    assert gaps and max(gaps) < 1e-6 and max(flips) == 0.0
    assert all(a == b for a, b in deferred + missing) and sum(b for _, b in deferred) > 0
    assert sum(from_prev) > 0 and sum(from_prev_window) > 0 and sum(teacher_rows) > 0
    assert sum(b for _, b in missing) == 0
    run = gr.Run(tiny["base"] / "policy")
    assert run.acc["bc_deferred"].sum() == sum(b for _, b in deferred) and run.acc["bc_no_obs"].sum() == 0
    assert run.acc["bc_cnt"].sum() == pytest.approx(sum(weights)) and run.acc["bc_bad"].sum() == 0
    assert (run.acc["agree_full_sum"] <= run.acc["agree_sum"]).all()
    u = gr.unit_stats(run, gs.boot_weights(len(run.units), 20, 0), gr.unit_mask(run))
    assert u["BC"]["value"] > 0 and 0 <= u["agree_full"]["value"] <= u["agree"]["value"] <= 1
    hr = gr.half_round(run, run, n_boot=20, stage=2)
    assert hr["decides"] == ["BC"] and hr["stop_candidate"] and hr["BC"]["diff"] == 0.0
    assert "both_primary_metrics_worsened" not in hr
    d = gr.dagger_round(run, run, n_boot=20)
    assert d["main"] == "②-6.agree" and d["②-6.agree"]["value"] == pytest.approx(u["agree"]["value"])
    assert d["②-6.agree_full"]["value"] == pytest.approx(u["agree_full"]["value"])
    assert all(d["vs_prev"][k]["paired"] and d["vs_prev"][k]["diff"] == 0.0 for k in ("agree", "agree_full"))


def test_policy_tail_survives_every_window_resume_048_r12_050_r20(tiny):
    from uranium.diag.gate import measure as gm

    cfg = gm.GateCfg(lanes=2, steps=32, segment=16, save_every=1, label_threads=2, game_workers=2, policy=True)

    def gate(out):
        return gm.GatePass(tiny["loaded"], tiny["items"], "cpu", out, cfg, starts=tiny["starts"], feed_opt={"sources": tiny["sources"]})

    ref = tiny["base"] / "policy_ref"
    p = gate(ref)
    try:
        assert p.run()
    finally:
        p.close()
    out = tiny["base"] / "policy_steps"
    stops, done = 0, False
    while not done:
        p = gate(out)
        try:
            p.resume()
            done = p.run(max_windows=1)
        finally:
            p.close()
        stops += 1
    _, a, _ = _read(ref)
    _, b, _ = _read(out)
    assert stops > 3 and a["bc_cnt"].sum() > 0 and a["bc_no_obs"].sum() == 0
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_policy_refuses_window_without_bc_labels_048_r7():
    from types import SimpleNamespace

    from uranium.diag.gate import measure as gm

    with pytest.raises(RuntimeError, match="bc_labels_of"):
        gm.GatePass._policy(SimpleNamespace(), SimpleNamespace(bc_labels_of=None, labels_of=lambda a, b: None), {})


def test_k483_dagger_list_and_gate_run_val_list_050_r11(tiny, capsys):
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import report as gr
    from uranium.diag.gate import round_eval
    from uranium.diag.gate.__main__ import main
    from uranium.shard import split
    from uranium.shard.hashlist import read_hash_list

    root = tiny["base"] / "dagger_root"
    hashes = root / split.HASHES
    hashes.mkdir(parents=True)
    for f in (split.TEST_ONLY_GAMES, split.TEST_ONLY_PROBE_TRUNKS, split.TEST_ONLY_B1_TRUNKS, split.HALF_ROUND_UNITS):
        (root / f).write_text("", encoding="utf-8")
    (root / split.HALF_ROUND_SEED).write_text("1\n", encoding="utf-8")
    rules = split.load_rules(root)

    def sha(g):
        return tsf.hashlib.sha256(bytes([g])).hexdigest()

    def share(g):
        return split.share({"rep_sha256": sha(g), "src": "dagger"}, rules)

    val = [g for g in range(7, 256) if share(g) == split.VAL]
    train_g = next(g for g in range(7, 256) if share(g) == split.TRAIN)
    assert len(val) >= 5
    first, later = tiny["base"] / "dagger_a", tiny["base"] / "dagger_b"
    old = tsf.STEPS
    tsf.STEPS = GAME_STEPS
    try:
        for g in val[:2] + [train_g]:
            tsf._write_game(first, g, crowd=True, src="dagger")
        tsf._write_game(first, val[2], crowd=True, src="botgen")
        tsf._write_game(first, val[3], crowd=True, src="dagger", bc_short=True)
        tsf._write_game(later, val[4], crowd=True, src="dagger")
    finally:
        tsf.STEPS = old
    listed = tiny["base"] / "dagger_val.txt"
    base = ["dagger-list", "--data-root", str(root), "--out", str(listed), "--folders", str(first)]
    assert main(base) == 0
    want = frozenset(sha(g) for g in val[:2])
    saved = listed.read_bytes()
    assert read_hash_list(listed) == want
    assert main(base) == 0 and listed.read_bytes() == saved
    with pytest.raises(ValueError, match="already holds other games"):
        main([*base, str(later)])
    assert listed.read_bytes() == saved

    def run(out, *folders):
        return main(["run", "--ckpt", str(tiny["base"] / "ckpt"), "--out", str(out), "--val-list", str(listed), "--data-root", str(root),
                     "--policy", "--no-maps", "--lanes", "2", "--steps", "32", "--segment", "16", "--folders", *map(str, folders)])

    out = tiny["base"] / "dagger_score"
    assert run(out, first, later) == 0
    score = gr.Run(out)
    assert score.meta["data"] == round_eval.list_tag(want) and score.meta["cfg"]["policy"]
    assert {u["rep"] for u in score.units} == want and {u["src"] for u in score.units} == {"dagger"}
    assert score.acc["bc_cnt"].sum() > 0 and score.acc["bc_no_obs"].sum() == 0
    assert score.meta["map_input"] is False and gr.report(score, n_boot=8)["map_input"] is False
    state = out / gm.STATE
    kept = state.read_text(encoding="utf-8")
    state.write_text(json.dumps({**score.meta, "map_input": True}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="with map precompute"):
        run(out, first, later)
    state.write_text(json.dumps({k: v for k, v in score.meta.items() if k != "map_input"}), encoding="utf-8")
    capsys.readouterr()
    assert run(out, first, later) == 0 and "does not say whether it was scored with map precompute" in capsys.readouterr().err
    state.write_text(kept, encoding="utf-8")
    for known in (False, None):
        part = tiny["base"] / f"dagger_part_{known}"
        assert run(part, first, later, "--max-windows", "1") == 0
        meta = json.loads((part / gm.STATE).read_text(encoding="utf-8"))
        assert not meta["done"]
        if known is None:
            del meta["map_input"]
            (part / gm.STATE).write_text(json.dumps(meta), encoding="utf-8")
        assert run(part, first, later) == 0
        assert gr.Run(part).meta["map_input"] is known
    swapped = tiny["base"] / "dagger_score_swapped"
    assert run(swapped, later, first) == 0
    assert gr.Run(swapped).meta["items"] == score.meta["items"] == gm.items_fingerprint(round_eval.fixed_val_items(
        ld.catalog([later, first]), rules, want)[0])
    stage = SimpleNamespace(record={"checkpoint_sha256": tiny["loaded"].sha256, "checkpoint_id": "ckpt"}, path=out)
    round_eval._check_score(score, stage)
    with pytest.raises(ValueError, match="not the checkpoint"):
        round_eval._check_score(score, SimpleNamespace(record={"checkpoint_sha256": "0" * 64, "checkpoint_id": "x"}, path=out))
    with pytest.raises(ValueError, match="listed games are not in the validation share"):
        run(tiny["base"] / "dagger_missing", later)


def test_gate_run_refuses_missing_maps_unless_counted_031(tiny, tmp_path, monkeypatch, capsys):
    from uranium import maps
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import report as gr
    from uranium.diag.gate.__main__ import main

    data = tiny["base"] / "data"
    games = {it.key[0]: it for it in ld.catalog([data])}
    listed = tmp_path / "two.txt"
    listed.write_text("\n".join(sorted(games)[:2]) + "\n", encoding="utf-8")
    shared = {str(games[g].meta["map_hash"]) for g in sorted(games)[:2]}
    title = games[sorted(games)[0]].meta
    title = title.get("map_title") or title["game_info"]["map_name"]
    folder = tmp_path / "maps"
    folder.mkdir()
    monkeypatch.setenv(maps.MAPS_DIR_KEY, str(folder))
    out = tmp_path / "run"

    def run(*extra):
        return main(["run", "--ckpt", str(tiny["base"] / "ckpt"), "--out", str(out), "--list", str(listed), "--lanes", "2", "--steps", "32",
                     "--segment", "16", "--extra-sources", "test", "--folders", str(data), *extra])

    for extra in ((), ("--missing-maps", "1"), ("--missing-maps", "3")):
        with pytest.raises(ValueError, match=r"\(2 games\) have no map precompute") as e:
            run(*extra)
        assert title in str(e.value) and "games without map precompute 2" in str(e.value)
    with pytest.raises(ValueError, match="exclusive"):
        run("--no-maps", "--missing-maps", "2")
    monkeypatch.setenv(maps.MAPS_DIR_KEY, "")
    for extra in ((), ("--missing-maps", "2")):
        with pytest.raises(ValueError, match=maps.MAPS_DIR_KEY):
            run(*extra)
    monkeypatch.setenv(maps.MAPS_DIR_KEY, str(folder))
    assert not out.exists() and run("--missing-maps", "2") == 0
    score = gr.Run(out)
    got = gr.report(score, n_boot=8)["missing_maps"]
    assert score.meta["map_input"] is True and got["games"] == 2 and len(got["maps"]) == len(shared) and all(title in x for x in got["maps"][:1])
    assert run("--missing-maps", "2") == 0 and gr.Run(out).meta["missing_maps"] == got
    capsys.readouterr()
    (out / gm.STATE).write_text(json.dumps({k: v for k, v in score.meta.items() if k != "missing_maps"}), encoding="utf-8")
    assert run("--missing-maps", "2") == 0 and "does not say how many games" in capsys.readouterr().err
    (out / gm.STATE).write_text(json.dumps({**score.meta, "missing_maps": {"games": 1, "maps": got["maps"]}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="had 1 games without map precompute, now 2"):
        run("--missing-maps", "2")


def test_k521_compare_val_subset_through_gate_to_judge(tiny, capsys):
    import shutil

    from uranium.diag import compare as cmp
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import round_eval
    from uranium.diag.gate import starts as gst
    from uranium.diag.gate.__main__ import main
    from uranium.shard import split
    from uranium.shard.hashlist import read_hash_list, write_hash_list
    from uranium.step import STEP_FRAMES

    root = tiny["base"] / "valsub_root"
    (root / split.HASHES).mkdir(parents=True)
    for f in (split.TEST_ONLY_GAMES, split.TEST_ONLY_PROBE_TRUNKS, split.TEST_ONLY_B1_TRUNKS, split.HALF_ROUND_UNITS):
        (root / f).write_text("", encoding="utf-8")
    (root / split.HALF_ROUND_SEED).write_text("1\n", encoding="utf-8")
    rules = split.load_rules(root)

    def sha(g):
        return tsf.hashlib.sha256(bytes([g])).hexdigest()

    def share(g):
        return split.share({"rep_sha256": sha(g), "src": "test"}, rules)

    val = [g for g in range(7, 256) if share(g) == split.VAL][:6]
    train_g = next(g for g in range(7, 256) if share(g) == split.TRAIN)
    test_g = next(g for g in range(7, 256) if share(g) == split.TEST)
    assert len(val) == 6
    src = {g: ("dagger" if k % 2 else "test") for k, g in enumerate(val)}
    folder = tiny["base"] / "valsub_data"
    old = tsf.STEPS
    tsf.STEPS = GAME_STEPS
    try:
        for g in val + [train_g, test_g]:
            tsf._write_game(folder, g, crowd=True, src=src.get(g, "test"))
    finally:
        tsf.STEPS = old
    steps = {it.key[0]: it.steps(STEP_FRAMES) for it in ld.catalog([folder])}
    half = sum(steps[sha(g)] for g in val) // 2
    sub = ["subset", "--share", "val", "--steps", str(half), "--seed", "20261213", "--out", "val_subset.txt", "--data-root", str(root),
           "--folders", str(folder)]
    capsys.readouterr()
    assert cmp.main(sub) == 0
    printed = json.loads(capsys.readouterr().out)
    listed = read_hash_list(root / "val_subset.txt")
    assert listed < {sha(g) for g in val} and sum(steps[u] for u in listed) >= half
    for s in ("test", "dagger"):
        assert listed & {sha(g) for g in val if src[g] == s}
    assert printed["share"] == "val" and printed["data"] == round_eval.list_tag(listed) and printed["steps"] == sum(steps[u] for u in listed)
    with pytest.raises(FileExistsError):
        cmp.main(sub)
    assert cmp.main(sub + ["--force"]) == 0 and read_hash_list(root / "val_subset.txt") == listed
    assert cmp.main(["subset", "--steps", "1", "--seed", "20261213", "--out", "train_subset.txt", "--data-root", str(root),
                     "--folders", str(folder)]) == 0
    assert read_hash_list(root / "train_subset.txt") == {sha(train_g)}

    def run(out, *extra):
        return main(["run", "--ckpt", str(tiny["base"] / "ckpt"), "--out", str(out), "--data-root", str(root), "--latent", "--no-maps",
                     "--lanes", "2", "--steps", "32", "--segment", "16", "--extra-sources", "test", "--folders", str(folder), *extra])

    def draw(out, *extra):
        return main(["starts", *extra, "--data-root", str(root), "--folders", str(folder), "--no-maps", "--sets", "all", "--trigger", "4",
                     "--interval", "6", "--every", "10", "--out", str(out)])

    starts = tiny["base"] / "valsub_starts.jsonl"
    assert draw(starts, "--val-list", str(root / "val_subset.txt")) == 0
    drawn = gst.read(starts)
    assert drawn and {x["rep"] for x in drawn} <= listed and {x["data"] for x in drawn} == {printed["data"]}
    other_list = tiny["base"] / "valsub_other.txt"
    write_hash_list(other_list, set(listed) - {min(listed)})
    for n, extra in enumerate((["--data", "val"], ["--val-list", str(other_list)])):
        wrong = tiny["base"] / f"valsub_starts_wrong{n}.jsonl"
        assert draw(wrong, *extra) == 0
        with pytest.raises(ValueError, match="start points drawn on"):
            run(tiny["base"] / f"valsub_wrong_run{n}", "--val-list", str(root / "val_subset.txt"), "--starts", str(wrong))
        assert not (tiny["base"] / f"valsub_wrong_run{n}" / gm.STATE).exists()
    with pytest.raises(ValueError, match="start points drawn on"):
        run(tiny["base"] / "valsub_wrong_run_full", "--data", "val", "--starts", str(starts))
    judge_root = tiny["base"] / "valsub_cmp"
    assert run(judge_root / "base" / cmp.GATE_END, "--val-list", str(root / "val_subset.txt"), "--starts", str(starts)) == 0
    plan = cmp.Plan(1, 1, 0.05, 3e-4, "base", "val_subset.txt")
    res = cmp.Results(judge_root, 8, 0, cmp.val_list_tag(plan, root))
    got = res.run("base", cmp.GATE_END)
    assert got.meta["data"] == printed["data"] and {u["rep"] for u in got.units} == listed and got.meta["starts"] == len(drawn)
    assert got.meta["starts_data"] == printed["data"]
    assert {"explicit", "belief", "latent"} <= set(res.metrics("base", cmp.GATE_END))
    other_tag = round_eval.list_tag(set(listed) - {min(listed)})
    for n, (key, val, want) in enumerate((("data", "val", "fixed validation subset"), ("data", other_tag, "not the validation subset"),
                                          ("starts_data", "val", "start points drawn on"), ("starts_data", other_tag, "start points drawn on"),
                                          ("starts_data", "", "start points drawn on"))):
        other = judge_root / f"cell{n}" / cmp.GATE_END
        shutil.copytree(judge_root / "base" / cmp.GATE_END, other)
        m = json.loads((other / gm.STATE).read_text(encoding="utf-8"))
        m[key] = val
        (other / gm.STATE).write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(ValueError, match=want):
            res.run(f"cell{n}", cmp.GATE_END)
    for g in (train_g, test_g):
        bad = tiny["base"] / f"valsub_bad_{g}.txt"
        write_hash_list(bad, set(listed) | {sha(g)})
        with pytest.raises(ValueError, match="not in the validation share"):
            run(tiny["base"] / f"valsub_bad_run_{g}", "--val-list", str(bad))
        assert not (tiny["base"] / f"valsub_bad_run_{g}" / gm.STATE).exists()


def _cpass(t, out, **kw):
    from uranium.diag.gate import measure as gm

    cfg = gm.GateCfg(lanes=2, steps=32, segment=16, save_every=2, label_threads=2, game_workers=2, **kw)
    return gm.GatePass(t["loaded"], t["items"], "cpu", out, cfg, feed_opt={"sources": t["sources"]}, data_tag=_ctag(t))


def _ctag(t):
    from uranium.diag.gate import round_eval
    from uranium.shard import split

    return round_eval.list_tag({split.unit_of(it.meta) for it in t["items"]})


def _cdone(t, out, stop=None, **kw):
    p = _cpass(t, out, **kw)
    try:
        if stop:
            assert not p.run(max_windows=stop)
        else:
            assert p.run()
    finally:
        p.close()


@pytest.fixture(scope="module")
def cond_runs(tiny):
    outs = {}
    for name, kw in (("truth", {}), ("latent", {"latent": True}), ("sample", {"cond": "sample", "latent": True})):
        outs[name] = tiny["base"] / f"c_{name}"
        _cdone(tiny, outs[name], **kw)
    return outs


@pytest.fixture(scope="module")
def val_cells(tiny):
    from uranium.diag import compare as cmp
    from uranium.shard import split
    from uranium.shard.hashlist import write_hash_list

    root = tiny["base"] / "cmp_root"
    root.mkdir()
    write_hash_list(root / "val_subset.txt", {split.unit_of(it.meta) for it in tiny["items"]})
    text = (REPO / cmp.CELLS).read_text(encoding="utf-8")
    line = 'val_list = "datasets/replays/build/hashes/compare_val_subset.txt"'
    assert line in text
    cells = tiny["base"] / "cells.toml"
    cells.write_text(text.replace(line, 'val_list = "val_subset.txt"'), encoding="utf-8")
    return ["--cells", str(cells), "--data-root", str(root)]


def test_gate_latent_and_sample_cond_k258_k260(tiny, cond_runs):
    _, t, _ = _read(cond_runs["truth"])
    _, lat, _ = _read(cond_runs["latent"])
    _, s, _ = _read(cond_runs["sample"])
    assert t["lat_cnt"].sum() == 0 and lat["lat_cnt"].sum() > 0 and np.isfinite(lat["lat_sum"]).all() and (lat["lat_sum"] > 0).any()
    for k in ("exp_sum", "exp_cnt", "bel_sum", "bel_cnt", "rec_sum", "rec_cnt"):
        np.testing.assert_array_equal(t[k], lat[k])
    np.testing.assert_array_equal(lat["lat_cnt"], lat["exp_cnt"][..., 0])
    for k in ("exp_cnt", "bel_sum", "bel_cnt", "lat_cnt"):
        np.testing.assert_array_equal(s[k], lat[k])
    assert not np.array_equal(s["exp_sum"], lat["exp_sum"]) and not np.array_equal(s["lat_sum"], lat["lat_sum"])
    with pytest.raises(ValueError, match="cond"):
        _cpass(tiny, tiny["base"] / "c_bad", cond="other")


def test_gate_sample_cond_resume_same_d33(tiny, cond_runs):
    out = tiny["base"] / "c_sample_res"
    _cdone(tiny, out, stop=1, cond="sample", latent=True)
    p = _cpass(tiny, out, cond="sample", latent=True)
    try:
        assert p.resume() and p.run()
    finally:
        p.close()
    _, a, _ = _read(cond_runs["sample"])
    _, b, _ = _read(out)
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_gate_resume_old_saved_run_without_new_keys(tiny, cond_runs):
    from uranium.diag.gate import measure as gm

    out = tiny["base"] / "c_old"
    _cdone(tiny, out, stop=1)
    meta = json.loads((out / gm.STATE).read_text(encoding="utf-8"))
    meta["cfg"].pop("cond")
    meta["cfg"].pop("latent")
    (out / gm.STATE).write_text(json.dumps(meta), encoding="utf-8")
    acc = gm.read_acc(out, meta)
    gm._save_npz(gm.snap_path(out, gm.ACC, meta["snap"]), {k: v for k, v in acc.items() if not k.startswith("lat_")})
    p = _cpass(tiny, out)
    try:
        assert p.resume() and p.run()
    finally:
        p.close()
    _, a, _ = _read(cond_runs["truth"])
    _, b, _ = _read(out)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_compare_metrics_and_mid_from_gate_runs_k258_k497_k521_k529_k533_k534(tiny, cond_runs, ref_run, val_cells, tmp_path):
    import shutil

    from uranium.diag import compare as cmp
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import report as gr
    from uranium.diag.gate import round_eval

    w = gs.boot_weights(len(tiny["items"]), 20, 0)
    q = cmp.quality_metrics(gr.Run(ref_run), w)
    assert set(q) == {f"q.human.{k}" for k in cmp.Q_MEASURES} and all(v[1].shape == (20,) for v in q.values())
    ref_q = gr.belief_quality(gr.Run(ref_run), w, np.ones(len(tiny["items"]), bool), start_set="human")[f"model.m{gm.M_BIG}"]
    assert q["q.human.crps"][0] == pytest.approx(ref_q["crps"]["value"]) and q["q.human.calib"][0] == pytest.approx(abs(ref_q["calib"]["value"]))
    meta = json.loads((cond_runs["truth"] / gm.STATE).read_text(encoding="utf-8"))
    assert meta["data"] == _ctag(tiny) and meta["train_step"] == 2 and cmp.train_step_of(meta) == 2
    assert meta["train_config"] == tiny["loaded"].meta["train"] and meta["train_net"] == tiny["loaded"].meta["net"]
    assert meta["train_stage"]["exclude"] == "e" * 64
    m = cmp.run_metrics(gr.Run(cond_runs["latent"]), w)
    assert set(m) == {"explicit", "explicit_all", "game_values", "event", "outcome", "belief", "recon", "latent"}
    assert "latent" not in cmp.run_metrics(gr.Run(cond_runs["truth"]), w)
    ref = gr.unit_stats(gr.Run(cond_runs["latent"]), w, np.ones(len(tiny["items"]), bool))
    assert m["explicit_all"][0] == pytest.approx(ref["①-7"]["value"]) and m["belief"][0] == pytest.approx(ref["①-8"]["value"])
    assert m["explicit"][0] <= m["explicit_all"][0] and m["explicit_all"][0] - m["explicit"][0] == pytest.approx(m["outcome"][0])
    assert m["latent"][1].shape == (20,) and all(np.isfinite(v[0]) for v in m.values())
    out = tmp_path / "mid.json"
    assert cmp.main(["mid", "--base", str(cond_runs["latent"]), "--cell", str(cond_runs["truth"]), "--boot", "20",
                     "--update", "2", "--out", str(out), *val_cells]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["stop"] is False and set(res["metrics"]) == {"explicit", "belief"} and res["update"] == 2 and "K529" in res["rule"]
    assert res["repro"].startswith("none") and res["metrics"]["explicit"]["repro"] is None
    with pytest.raises(ValueError, match="expected 814"):
        cmp.main(["mid", "--base", str(cond_runs["latent"]), "--cell", str(cond_runs["truth"]), "--boot", "20", "--update", "2",
                  "--repro", str(cond_runs["latent"]), str(cond_runs["latent"]), *val_cells])
    cells2 = tmp_path / "cells_rt.toml"
    cells2.write_text(Path(val_cells[1]).read_text(encoding="utf-8").replace("repro_update = 814", "repro_update = 2"), encoding="utf-8")
    assert cmp.main(["mid", "--base", str(cond_runs["latent"]), "--cell", str(cond_runs["truth"]), "--boot", "20", "--update", "2", "--out", str(out),
                     "--repro", str(cond_runs["latent"]), str(cond_runs["latent"]), "--cells", str(cells2), *val_cells[2:]]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["repro"] == "measured" and res["metrics"]["explicit"]["repro"] == 0.0
    with pytest.raises(ValueError, match="cond"):
        cmp.main(["mid", "--base", str(cond_runs["sample"]), "--cell", str(cond_runs["truth"]), "--boot", "20", *val_cells])
    with pytest.raises(ValueError, match="update"):
        cmp.main(["mid", "--base", str(cond_runs["latent"]), "--cell", str(cond_runs["truth"]), "--update", "3", *val_cells])
    with pytest.raises(FileNotFoundError, match="compare subset --share val"):
        cmp.main(["mid", "--base", str(cond_runs["latent"]), "--cell", str(cond_runs["truth"]), val_cells[0], val_cells[1],
                  "--data-root", str(tmp_path)])
    for n, (key, val, want) in enumerate((("data", "test", "fixed validation subset"), ("data", "val", "fixed validation subset"),
                                          ("data", "list:sub.txt", "fixed validation subset"),
                                          ("data", round_eval.list_tag(["0" * 64]), "not the validation subset"), ("train_step", 5, "same update"))):
        bad = tmp_path / f"bad_{n}"
        shutil.copytree(cond_runs["truth"], bad)
        m = json.loads((bad / gm.STATE).read_text(encoding="utf-8"))
        m[key] = val
        (bad / gm.STATE).write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(ValueError, match=want):
            cmp.main(["mid", "--base", str(cond_runs["latent"]), "--cell", str(bad), "--boot", "20", *val_cells])
    for n, key in enumerate(("lanes", "steps")):
        bad = tmp_path / f"bad_layout_{n}"
        shutil.copytree(cond_runs["truth"], bad)
        m = json.loads((bad / gm.STATE).read_text(encoding="utf-8"))
        m["cfg"][key] *= 2
        (bad / gm.STATE).write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(ValueError, match="same --lanes and --steps"):
            cmp.main(["mid", "--base", str(cond_runs["latent"]), "--cell", str(bad), "--boot", "20", *val_cells])
        with pytest.raises(ValueError, match="same --lanes and --steps"):
            cmp.main(["mid", "--base", str(bad), "--cell", str(cond_runs["truth"]), "--boot", "20", *val_cells])


def _sorted_part(d):
    if not d:
        return d
    o = np.lexsort((d["step"], d["unit"]))
    return {k: v[o] for k, v in d.items()}


COUNT_KEYS = ("exp_cnt", "exp_all_cnt", "bel_cnt", "rec_cnt", "bc_cnt", "s1_n")


def _live_starts(d):
    from uranium.diag.gate import measure as gm

    if not d:
        return d
    ok, ok_k = d["ok"], d["ok_k"]
    out = dict(d)
    for k in ("e_self", "e_priv", "lat"):
        out[k] = np.where(ok[:, None, :], d[k], 0)
    for k in ("pers_self", "pers_priv", "pers_priv_sample", "lat_den"):
        out[k] = np.where(ok, d[k], 0)
    for k in ("k_self", "k_priv", "k_lat"):
        out[k] = np.where(ok_k[:, None, :], d[k], 0)
    live = ok[:, [j - 1 for j in gm.S1_STEPS]]
    for k in ("fut_self", "fut_priv"):
        out[k] = np.where(live[:, :, None], d[k], 0)
    return out


def _assert_same_run(a_dir, b_dir, rtol=1e-4, atol=1e-5):
    ma, a, pa = _read(a_dir)
    mb, b, pb = _read(b_dir)
    pa["starts"], pb["starts"] = _live_starts(pa["starts"]), _live_starts(pb["starts"])
    assert ma["done"] and mb["done"] and ma["units"] == mb["units"]
    assert set(a) == set(b)
    for k in a:
        if k in COUNT_KEYS:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        else:
            np.testing.assert_allclose(a[k], b[k], rtol=rtol, atol=atol, err_msg=k)
    for n in pa:
        x, y = _sorted_part(pa[n]), _sorted_part(pb[n])
        assert set(x) == set(y), n
        for k in x:
            if x[k].dtype.kind in "biu":
                np.testing.assert_array_equal(x[k], y[k], err_msg=f"{n}.{k}")
            else:
                tol = 2e-3 if x[k].dtype == np.float16 else rtol
                np.testing.assert_allclose(x[k].astype(np.float64), y[k].astype(np.float64), rtol=tol, atol=max(atol, tol), equal_nan=True, err_msg=f"{n}.{k}")


def test_head_event_is_event_columns_032_r19(tiny):
    wm = tiny["loaded"].model.wm
    g = torch.Generator().manual_seed(3)
    rows = 7
    gr = torch.randn(rows, wm.state_width, generator=g)
    a = torch.randn(rows, wm.cfg.action, generator=g)
    b = torch.randn(rows, wm.cfg.sample, generator=g)
    with torch.no_grad():
        for k in wm.cfg.distances:
            torch.testing.assert_close(wm.head_event(gr, a, b, k), wm.heads(gr, a, b, k).event, rtol=1e-6, atol=1e-6)


def test_bank_step_same_as_core_step_032_r19(tiny):
    from uranium.diag.gate import measure as gm
    from uranium.model.core import State

    model = tiny["loaded"].model
    core = model.net.core
    g = torch.Generator().manual_seed(6)
    rows = 6
    st = core.zero_state(rows, "cpu")
    st = State(torch.randn(st.g.shape, generator=g), torch.randn(st.h.shape, generator=g), torch.randn(st.k.shape, generator=g),
               torch.randn(st.v.shape, generator=g), torch.tensor([core.every - 1, 0, 2 * core.every - 1, core.every - 1, core.every - 1, 3 * core.every]))
    x = torch.randn(rows, core.inp.in_features - core.read_o.out_features, generator=g)
    first = torch.tensor([False, False, True, False, False, False])
    live = torch.tensor([True, True, True, False, True, True])
    me = SimpleNamespace(model=model)
    with torch.no_grad():
        out, _, nxt = core.step(x, st, first)
        ref = State(*(torch.where(live.view(-1, *([1] * (getattr(st, f).dim() - 1))), getattr(nxt, f), getattr(st, f)) for f in ("g", "h", "k", "v", "n")))
        fo, _, got = gm.GatePass._bank_step(me, x, st.index(torch.arange(rows)), first, live)
        o2, _, nxt2 = core.step(x, st)
        _, _, got2 = gm.GatePass._bank_step(me, x, st.index(torch.arange(rows)))
    assert bool((nxt.n % core.every == 0).any())
    torch.testing.assert_close(fo, out, rtol=0, atol=0)
    for f in ("g", "h", "k", "v", "n"):
        torch.testing.assert_close(getattr(got, f), getattr(ref, f), rtol=0, atol=0)
        torch.testing.assert_close(getattr(got2, f), getattr(nxt2, f), rtol=0, atol=0)


def test_belief_sample_generators_same_032_r19(tiny):
    bel = tiny["loaded"].model.belief
    gr = torch.randn(5, tiny["loaded"].model.wm.state_width, generator=torch.Generator().manual_seed(4))
    seeds = [11, 12, 13, 14, 15]
    one = torch.stack([bel.sample(gr[i:i + 1], 3, 1.0, torch.Generator().manual_seed(s))[0] for i, s in enumerate(seeds)])
    many = bel.sample(gr, 3, 1.0, generators=[torch.Generator().manual_seed(s) for s in seeds])
    assert torch.equal(one, many)
    with pytest.raises(ValueError):
        bel.sample(gr, 3, 1.0, generators=[torch.Generator()])


def test_gate_records_used_belief_kernel_060_r1(tiny, monkeypatch):
    monkeypatch.setenv("URANIUM_BELIEF_LOOP", "fused")
    monkeypatch.setenv("URANIUM_SELECT_LOOP", "fused")
    monkeypatch.setenv("URANIUM_ENTITY_PACK", "on")
    monkeypatch.setenv("URANIUM_CORE_LOOP", "fused")
    monkeypatch.setenv("URANIUM_SMALL_LINEAR", "fused")
    monkeypatch.setenv("URANIUM_SPATIAL_FUSE", "fused")
    monkeypatch.setenv("URANIUM_BYPASS_FUSE", "fused")
    monkeypatch.setenv("URANIUM_GATE_FAST", "on")
    p = _pass(tiny, tiny["base"] / "belief_loop")
    try:
        assert p.used == {"URANIUM_CORE_LOOP": "torch", "URANIUM_ENTITY_PACK": "off", "URANIUM_SPATIAL_FUSE": "torch"}
        assert {"URANIUM_BYPASS_FUSE=torch", "requested:URANIUM_BYPASS_FUSE=fused", "URANIUM_SPATIAL_FUSE=torch", "requested:URANIUM_SPATIAL_FUSE=fused", "URANIUM_SMALL_LINEAR=torch", "URANIUM_CORE_LOOP=torch", "requested:URANIUM_CORE_LOOP=fused", "URANIUM_SELECT_LOOP=torch", "requested:URANIUM_SELECT_LOOP=fused", "URANIUM_ENTITY_PACK=off", "requested:URANIUM_ENTITY_PACK=on"} <= set(p.impl)
        assert "URANIUM_BELIEF_LOOP=torch" in p.impl and "requested:URANIUM_BELIEF_LOOP=fused" in p.impl
    finally:
        p.close()


def test_gate_fast_same_as_reference_032_r19(tiny, ref_run, monkeypatch):
    from uranium.device import GATE_FAST
    from uranium.diag.gate import measure as gm

    monkeypatch.setenv(GATE_FAST, "on")
    monkeypatch.setattr(gm, "ENC_ROWS", 8)
    monkeypatch.setattr(gm, "SAMPLE_STARTS", 2)
    out = tiny["base"] / "fast"
    p = _pass(tiny, out)
    try:
        assert p.run()
    finally:
        p.close()
    assert "URANIUM_GATE_FAST=on" in json.loads((out / "gate.json").read_text(encoding="utf-8"))["impl"]
    _assert_same_run(ref_run, out, rtol=1e-5, atol=1e-6)


def test_gate_fast_sample_cond_latent_same_032_r19_k258_k260(tiny, cond_runs, monkeypatch):
    from uranium.device import GATE_FAST
    from uranium.diag.gate import measure as gm

    monkeypatch.setenv(GATE_FAST, "on")
    monkeypatch.setattr(gm, "ENC_ROWS", 8)
    out = tiny["base"] / "c_sample_fast"
    _cdone(tiny, out, cond="sample", latent=True)
    assert "URANIUM_GATE_FAST=on" in json.loads((out / "gate.json").read_text(encoding="utf-8"))["impl"]
    _assert_same_run(cond_runs["sample"], out, rtol=1e-5, atol=1e-6)


def test_gate_lane_regroup_same_032_r19(tiny, ref_run):
    from uranium.diag.gate import measure as gm

    cfg = gm.GateCfg(lanes=3, steps=64, segment=8, save_every=2, label_threads=2, game_workers=2, probe_rows=PROBE_ROWS)
    out = tiny["base"] / "regroup"
    p = gm.GatePass(tiny["loaded"], tiny["items"], "cpu", out, cfg, starts=tiny["starts"], feed_opt={"sources": tiny["sources"]})
    try:
        assert p.run()
    finally:
        p.close()
    _assert_same_run(ref_run, out)


def test_gate_refuses_window_shorter_than_reach(tiny):
    from uranium.diag.gate import measure as gm

    cfg = gm.GateCfg(lanes=2, steps=16, segment=8, label_threads=2, game_workers=2)
    with pytest.raises(ValueError, match="reach"):
        gm.GatePass(tiny["loaded"], tiny["items"], "cpu", tiny["base"] / "short", cfg, feed_opt={"sources": tiny["sources"]})


def test_gate_defaults_gpu_only():
    from uranium.device import FEED_HOST, GATE_FAST, gate_defaults

    env = {}
    assert gate_defaults("cpu", env) == {} and env == {}
    assert gate_defaults("cuda", env) == {FEED_HOST: "on", GATE_FAST: "on"}
    env = {FEED_HOST: "off"}
    assert gate_defaults("cuda", env)[FEED_HOST] == "off" and env[GATE_FAST] == "on"


def test_inference_defaults_do_not_reach_training_032_r19_060_r1(monkeypatch):
    from uranium import device
    from uranium.agent import cli
    from uranium.agent import model as am

    keys = ("URANIUM_BELIEF_LOOP", "URANIUM_SELECT_LOOP")
    env = {}
    assert device.infer_defaults("cuda", env) == dict.fromkeys(keys, "fused") == env
    assert device.infer_defaults("cuda", env := {keys[0]: "torch"})[keys[0]] == "torch" and env[keys[1]] == "fused"
    assert device.infer_defaults("cpu", env := {}) == {} == device.infer_defaults("rocm", env) == env
    for k in (*keys, "URANIUM_ENTITY_PACK", *device.IMPL_DEFAULTS["cuda"]):
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    monkeypatch.setattr(device, "alloc_guard", lambda: None)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
    device.configure("cuda")
    assert not any(k in os.environ for k in keys)
    monkeypatch.setattr(device, "resolve", lambda backend: ("cuda", torch.device("cpu"), "bf16"))
    monkeypatch.setattr(am, "ModelPolicy", lambda *a, **k: [os.environ.get(x) for x in (*keys, "URANIUM_ENTITY_PACK")])
    a = SimpleNamespace(backend="auto", checkpoint="c", capacity=1, batch=1, feat_threads=1, sample="argmax", seed=0)
    assert cli.make_model(a) == ["fused", "fused", None]


def test_gate_run_rocm_refuses_expandable_060_r9(tmp_path, monkeypatch):
    import torch

    from uranium import device
    from uranium.diag.gate.__main__ import main

    for k in device.ALLOC_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(torch.version, "hip", "7.16.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with pytest.raises(RuntimeError, match="060-R9"):
        main(["run", "--ckpt", str(tmp_path / "ckpt"), "--out", str(tmp_path / "out"), "--device", "cuda"])


@pytest.mark.gpu
def test_gate_gpu_switches_same_032_r19_060_r1(tiny, monkeypatch):
    from uranium import kernels
    from uranium.device import FEED_HOST, GATE_FAST
    from uranium.diag.gate import load as gl
    from uranium.diag.gate import measure as gm
    from uranium.model.world import WMConfig
    from test_train_stage1 import BELIEF

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    loaded = gl.load(tiny["base"] / "ckpt", "cuda", WMConfig(action=16, sample=16), BELIEF)
    cfg = gm.GateCfg(lanes=2, steps=32, segment=16, save_every=2, label_threads=2, game_workers=2, probe_rows=PROBE_ROWS)

    def run(name, env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        out = tiny["base"] / name
        p = gm.GatePass(loaded, tiny["items"], "cuda", out, cfg, starts=tiny["starts"], feed_opt={"sources": tiny["sources"]})
        try:
            assert p.run()
        finally:
            p.close()
        return out

    ref = run("gpu_ref", {FEED_HOST: "off", GATE_FAST: "off", kernels.ENTITY_ATTN: "torch"})
    host = run("gpu_host", {FEED_HOST: "on"})
    _assert_same_run(ref, host, rtol=1e-6, atol=1e-6)
    fast = run("gpu_fast", {GATE_FAST: "on"})
    _assert_same_run(ref, fast, rtol=1e-5, atol=1e-6)
    impl = json.loads((fast / "gate.json").read_text(encoding="utf-8"))["impl"]
    assert "URANIUM_FEED_HOST=on" in impl and "URANIUM_GATE_FAST=on" in impl


@pytest.mark.gpu
def test_gate_act_kernels_same_as_reference_gpu_032_r19_060_r1(tiny, monkeypatch):
    from uranium import train
    from uranium.device import FEED_HOST, GATE_FAST
    from uranium.diag.gate import load as gl
    from uranium.diag.gate import measure as gm
    from uranium.model.world import WMConfig
    from test_train_stage1 import BELIEF, TINY

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    sizes = {k: dict(v) for k, v in TINY.items()}
    sizes["entity"].update(d_model=384, heads=12)
    sizes["spatial"].update(scatter_channels=32)
    sizes["summary"].update(x=256)
    sizes["core"].update(hidden=512, input=256, gru_norm=True, gru_form="dreamer", inp_norm=True)
    sizes["memory"].update(d_model=256, layers=2, heads=4, read_heads=4, ffn=512, tokens=32)
    wm = WMConfig(action=16, sample=16)
    tr = train.Trainer(train.TrainCfg(lanes=2, steps=32, segment=16, seed=5, game_workers=2, label_threads=2), tiny["items"], "cpu", net_sizes=sizes, wm_cfg=wm,
                       belief_kw=BELIEF, feed_opt={"sources": tiny["sources"]}, provisional=True)
    ckpt = tiny["base"] / "ckpt_kernels"
    try:
        ckpt.mkdir()
        tr.save(ckpt)
    finally:
        tr.close()
    loaded = gl.load(ckpt, "cuda", wm, BELIEF)
    cfg = gm.GateCfg(lanes=2, steps=32, segment=16, save_every=2, label_threads=2, game_workers=2, probe_rows=PROBE_ROWS)
    keys = {"URANIUM_CORE_LOOP": "fused", "URANIUM_ENTITY_PACK": "on", "URANIUM_SPATIAL_FUSE": "fused"}
    monkeypatch.setenv(FEED_HOST, "on")
    monkeypatch.setenv(GATE_FAST, "on")
    outs = []
    for on in (False, True):
        for k, v in keys.items():
            monkeypatch.setenv(k, v if on else {"fused": "torch", "on": "off"}[v])
        outs.append(tiny["base"] / f"acts_{on}")
        p = gm.GatePass(loaded, tiny["items"], "cuda", outs[-1], cfg, starts=tiny["starts"], feed_opt={"sources": tiny["sources"]})
        try:
            assert p.used == (keys if on else {})
            assert p.run()
        finally:
            p.close()
    impl = json.loads((outs[1] / "gate.json").read_text(encoding="utf-8"))["impl"]
    assert {f"{k}={v}" for k, v in keys.items()} <= set(impl)
    _assert_same_run(*outs, rtol=1e-4, atol=1e-5)


def test_gate_fast_resume_same_032_r19(tiny, monkeypatch):
    from uranium.device import GATE_FAST
    from uranium.diag.gate import measure as gm

    monkeypatch.setenv(GATE_FAST, "on")
    monkeypatch.setattr(gm, "ENC_ROWS", 8)
    cfg = gm.GateCfg(lanes=3, steps=32, segment=16, save_every=2, label_threads=2, game_workers=2, probe_rows=PROBE_ROWS)

    def gate(out):
        return gm.GatePass(tiny["loaded"], tiny["items"], "cpu", out, cfg, starts=tiny["starts"], feed_opt={"sources": tiny["sources"]})

    ref = tiny["base"] / "fast_ref"
    p = gate(ref)
    try:
        assert p.run()
    finally:
        p.close()
    out = tiny["base"] / "fast_cut"
    p = gate(out)
    try:
        assert not p.run(max_windows=3)
    finally:
        p.close()
    p = gate(out)
    try:
        assert p.resume()
        assert p.run()
    finally:
        p.close()
    _, a, pa = _read(ref)
    _, b, pb = _read(out)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    for n in pa:
        for k in pa[n]:
            np.testing.assert_array_equal(pa[n][k], pb[n][k], err_msg=f"{n}.{k}")


def test_gate_resume_refuses_other_impl_032_r19(tiny, monkeypatch):
    from uranium.device import GATE_FAST

    out = tiny["base"] / "impl_cut"
    monkeypatch.setenv(GATE_FAST, "on")
    _cdone(tiny, out, stop=1)
    monkeypatch.setenv(GATE_FAST, "off")
    p = _cpass(tiny, out)
    try:
        with pytest.raises(RuntimeError, match="implementation switches"):
            p.resume()
    finally:
        p.close()
