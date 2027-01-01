import dataclasses
import json
import math

import numpy as np
import pytest

from test_shard_feed import _write_game, teacher_blob, teacher_busy_raws, teacher_raws
from test_train_stage1 import BELIEF, SOURCES, TINY
from uranium import ckpt
from uranium.shard import loader as ld
from uranium.shard import trainfeed

pytestmark = pytest.mark.cpp

torch = pytest.importorskip("torch")

TARGET = ("fighting_spirit", "circuit_breaker")


def _meta_of(g: int) -> dict:
    fam = TARGET[g % 2] if g <= 8 else "other"
    end = ("natural", "time_limit", "unknown", "surrender")[g % 4]
    return {"map_family": fam, "end_reason": end, "result": (1, -1, 0)[g % 3]}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("stage2") / "data"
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


def s2cfg(**over):
    from uranium import train2

    kw = {"world": 0.5}
    kw.update(over)
    return train2.Stage2Cfg(**kw)


def make(data, s2=None, sources=("test",), dagger=None, device="cpu", exclude="", **over):
    from uranium import train, train2
    from uranium.model.world import WMConfig

    torch.set_num_threads(1)
    kw = dict(lanes=2, steps=32, segment=16, warmup=2, epochs=1, seed=5, game_workers=2, label_threads=2, grad_terms_every=0)
    kw.update(over)
    cfg = train.TrainCfg(**kw)
    items = ld.catalog([data])
    return train2.Stage2Trainer(cfg, items, device, s2 or s2cfg(), list(sources), dagger=dagger, net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16),
                                belief_kw=BELIEF, feed_opt={"sources": SOURCES}, provisional=True, exclude=exclude)


def digest(tr) -> str:
    return ckpt.digest({"model": tr.model.state_dict(), "opt": tr.opt.state_dict(), "lanes": list(tr.state)})


def run_out(tr, limit=None):
    while limit is None or tr.step < limit:
        if not tr.train():
            return False
    return True


def test_stage2_smoke_losses_finite_041_r1_r7_r33(data):
    tr = make(data)
    try:
        assert tr.train() and tr.train()
        last = tr.last
        for k in ("loss", "wm", "belief", "recon", "bc", "imagine", "critic"):
            assert last[k] is not None and math.isfinite(last[k]), k
        assert last["bc"] > 0 and last["imagine"] > 0 and last["critic"] > 0
        assert last["phase"] == "all"
        assert list(last["simnorm"]) == ["enc", "wm1", "wm8", "wm32"]
        assert all(0.0 <= v["sat"] <= 1.0 and v["max_p"] > 0.1 for v in last["simnorm"].values())
    finally:
        tr.close()


def _window_loss(tr, win, weights, recompute=True):
    from uranium.model.core import State
    from uranium.model.stage1 import window_loss

    m = tr.model
    m.eval()
    m.zero_grad(set_to_none=True)
    g, h, n = tr._zero_state()
    drop = torch.zeros(tr.cfg.lanes, tr.cfg.steps, dtype=torch.bool)
    loss, parts, _ = window_loss(m, win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop, weights, tr.cfg.segment, recompute)
    return loss, parts


def test_world_weight_scales_stage1_loss_only_041_r36(data):
    from dataclasses import replace

    from uranium.model.stage1 import LossWeights

    tr = make(data)
    try:
        win = tr._window()
        base = LossWeights(tr.weights.belief, tr.weights.recon, 1.0)
        a, pa = _window_loss(tr, win, base)
        b, pb = _window_loss(tr, win, replace(base, world=0.25))
        extra = lambda p: float(p["bc"] + p["imagine"] + tr.s2w.critic * p["critic"])  # noqa: E731
        assert base.recon * float(pa["recon"]) > 1e-3 * (float(a.detach()) - extra(pa))
        assert extra(pa) == pytest.approx(extra(pb), rel=1e-6)
        assert float(b.detach()) - extra(pb) == pytest.approx(0.25 * (float(a.detach()) - extra(pa)), rel=1e-5)
        assert float(pa["wm"]) == pytest.approx(float(pb["wm"]), rel=1e-6)
    finally:
        tr.close()


def test_head_imagine_critic_weights_and_trunk_grad_041_ac12(data):
    from uranium.model.heads import HEAD_NAMES
    from uranium.model.stage1 import LossWeights
    from uranium.model.stage2 import HEAD_WEIGHTS

    assert HEAD_NAMES == ("action", "queued", "selected", "target_unit", "target_loc") and "delay" not in HEAD_NAMES
    assert HEAD_WEIGHTS == {"action": 1.0, "queued": 0.2, "selected": 1.0, "target_unit": 1.0, "target_loc": 1.0}
    tr = make(data)
    try:
        win = tr._window()
        zero = LossWeights(0.0, 0.0, 0.0)
        enc = [p for p in tr.model.net.encoder.parameters() if p.requires_grad]
        for name, w in (("imagine", {"type": 1.0, "loc": 0.0}), ("imagine", {"type": 0.0, "loc": 1.0})):
            tr.s2w.heads = {k: 0.0 for k in HEAD_WEIGHTS}
            tr.s2w.imagine = w
            tr.s2w.critic = 0.0
            loss, parts = _window_loss(tr, win, zero)
            assert float(loss.detach()) == pytest.approx(float(parts[name]), rel=1e-6) and float(loss.detach()) > 0
            loss.backward()
            assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in enc), w
        tr.s2w.heads = dict(HEAD_WEIGHTS)
        tr.s2w.imagine = {"type": 1.0, "loc": 1.0}
        tr.s2w.critic = 0.5
        loss, parts = _window_loss(tr, win, zero)
        bc = sum(HEAD_WEIGHTS[h] * float(parts[f"bc.{h}"]) for h in HEAD_NAMES)
        assert float(parts["bc"]) == pytest.approx(bc, rel=1e-6)
        assert float(parts["imagine"]) == pytest.approx(float(parts["imagine.type"]) + float(parts["imagine.loc"]), rel=1e-6)
        assert float(loss.detach()) == pytest.approx(float(parts["bc"]) + float(parts["imagine"]) + 0.5 * float(parts["critic"]), rel=1e-5)
    finally:
        tr.close()


def test_unused_heads_masked_041_r1(data):
    tr = make(data)
    try:
        main = tr._main()
        net = tr.model.net
        obs = main.obs(0, 16)
        lab = main.bc_actions(0, 16)
        enc = net.encode(obs)
        sp = torch.randn(obs.rows, net.cfg.state_width())
        out = net.heads(sp, enc, obs, lab, 1.0, None)
        info = net.table.info(lab.action.long())
        lp = out["logp"]
        assert bool((lp[~info["target_loc"], 4] == 0).all()) and bool((lp[~info["target_unit"], 3] == 0).all())
        assert bool((lp[~info["uses_select"], 2] == 0).all()) and bool((lp[~info["uses_queued"], 1] == 0).all())
        assert bool(info["target_loc"].any())
    finally:
        tr.close()


def test_critic_target_masks_041_r7():
    from uranium import wmlabel
    from uranium.model.stage2 import critic_targets

    W, L, D, N = wmlabel.RESULT_WIN, wmlabel.RESULT_LOSS, wmlabel.RESULT_DRAW, wmlabel.RESULT_NONE
    res = np.array([[W, L, D, N, W]], np.uint8)
    lm = np.array([[trainfeed.LOSS_CRITIC, trainfeed.LOSS_CRITIC, trainfeed.LOSS_CRITIC, trainfeed.LOSS_CRITIC, 0]], np.uint32)
    valid = np.array([[True, True, True, True, True]])
    y, w = critic_targets(res, lm, valid)
    assert y.tolist() == [[1.0, -1.0, 0.0, 0.0, 0.0]]
    assert w.tolist() == [[1.0, 1.0, 1.0, 0.0, 0.0]]
    _, w2 = critic_targets(res, lm, np.array([[True, False, True, True, True]]))
    assert w2.tolist() == [[1.0, 0.0, 1.0, 0.0, 0.0]]
    assert trainfeed.loss_mask({"end_reason": "time_limit", "src": "test"}) & trainfeed.LOSS_CRITIC == 0
    assert trainfeed.loss_mask({"end_reason": "natural", "src": "test"}) & trainfeed.LOSS_CRITIC


def test_critic_rows_only_known_results_in_window_041_r7(data):
    tr = make(data)
    seen = []
    real = tr._finish_window

    def spy(win, main, raw):
        seen.append(main.rows.copy())
        return real(win, main, raw)

    tr._finish_window = spy
    try:
        kinds = set()
        for _ in range(3):
            if tr._window() is None:
                break
            rows, sw = seen[-1], tr.last_sw
            cw, y = sw.critic_w.numpy(), sw.critic_y.numpy()
            assert float(sw.critic_count) == float(cw.sum())
            for lane, t in zip(*np.nonzero((rows["flags"] & trainfeed.ROW_VALID) != 0)):
                meta = tr.feed.items[int(rows["item"][lane, t])].meta
                known = meta["end_reason"] in ("natural", "surrender")
                kinds.add((meta["end_reason"], known))
                assert cw[lane, t] == (1.0 if known else 0.0)
                assert y[lane, t] == ({1: 1.0, -1: -1.0, 0: 0.0}[meta["result"]] if known else 0.0)
        assert ("natural", True) in kinds and ("time_limit", False) in kinds and ("unknown", False) in kinds
    finally:
        tr.close()


def test_bc_rows_use_label_obs_step_041_r1_048_r12():
    from uranium.model.stage2 import bc_rows

    rows = np.zeros((1, 6), trainfeed.ROW)
    rows["flags"] = trainfeed.ROW_VALID
    rows["item"] = 3
    rows["step"] = np.arange(10, 16)
    rows["bc_obs_step"] = [10, 11, 11, 13, 9, 15]
    bw = np.array([[1, 1, 1, 0, 1, 1]], np.uint8)
    valid = np.ones((1, 6), bool)
    row, src, w, col = bc_rows(rows, bw, valid)
    assert row.tolist() == [0, 1, 2, 5] and src.tolist() == [0, 1, 1, 5] and col.tolist() == [0, 1, 1, 5]
    assert w.tolist() == [1.0, 1.0, 1.0, 1.0]
    valid[0, 2] = False
    row, _, _, _ = bc_rows(rows, bw, valid)
    assert row.tolist() == [0, 1, 5]


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_deferred_bc_label_scored_at_obs_row_041_r1(data, monkeypatch, graph):
    from uranium.model import stage1
    from uranium.model import stage2 as m2

    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)

    tr = make(data)
    calls = []
    real = m2.enc_rows

    def spy(enc, r):
        calls.append(r.clone())
        return real(enc, r)

    monkeypatch.setattr(m2, "enc_rows", spy)
    try:
        for _ in range(4):
            win = tr._window()
            if win is None:
                break
            sw = tr.last_sw
            if not bool((sw.bc_row != sw.bc_src).any()):
                continue
            assert bool((sw.bc_src <= sw.bc_row).all())
            calls.clear()
            with torch.no_grad():
                _window_loss(tr, win, tr.weights)
            seg = tr.cfg.segment
            got = torch.cat(calls)
            want, own = [], []
            for s0 in range(0, sw.steps, seg):
                a, b = np.searchsorted(sw.bc_col, [s0, s0 + seg], "left")
                src, row = sw.bc_src[a:b], sw.bc_row[a:b]
                cap = m2.pad_cap(int(b - a), sw.lanes * seg)
                assert cap >= b - a and (cap == 0) == (b == a)
                want.append(m2._padded((src // sw.steps) * seg + (src % sw.steps) % seg, cap))
                own.append(m2._padded((row // sw.steps) * seg + (row % sw.steps) % seg, cap))
            want, own = torch.cat(want), torch.cat(own)
            assert torch.equal(got, want) and not torch.equal(got, own)
            return
        pytest.fail("no deferred BC label in the first windows")
    finally:
        tr.close()


def _phase_run(data, tmp_path, cuts: tuple):
    tr = make(data)
    marks = []
    dues = []
    n = 0
    d = None
    try:
        while True:
            if not tr.train():
                if tr.phase == "all":
                    d = tmp_path / f"boundary_{n}"
                    d.mkdir(parents=True)
                    tr.save(d)
                    tr.close()
                    tr = make(data)
                    tr.load(d)
                    assert tr.phase == "all" and tr.lr_scale == 1.0
                    tr.to_target()
                    marks.append(("switch", tr.step))
                    continue
                break
            n += 1
            dues.append(tr.keep_due())
            if n in cuts:
                d = tmp_path / f"cut_{n}"
                d.mkdir(parents=True)
                tr.save(d)
                tr.close()
                tr = make(data)
                tr.load(d)
                assert tr.keep_due() == dues[-1]
                marks.append(("cut", tr.step, tr.phase))
        return list(tr.counters["loss"]), digest(tr), tr.counters["labels"], marks, dues
    finally:
        tr.close()


def _half_points(dues: list, start: int, h: int, phase: str) -> None:
    got = [(start + i + 1, v) for i, v in enumerate(dues) if v is not None]
    want = [(start + k * h, f"{phase}-half{k}-ckpt-{start + k * h}") for k in range(1, len(dues) // h + 1)]
    assert got == want


def test_resume_across_map_phase_boundary_041_r4_r40_ac10(data, tmp_path):
    tr = make(data)
    lrs = []
    dues = []
    try:
        while tr.train():
            dues.append(tr.keep_due())
        n_all = tr.step
        h_all = tr.half_updates()
        old_opt = tr.opt
        tr.to_target()
        assert tr.phase == "target" and tr.lr_scale == pytest.approx(0.1) and tr.epochs_cap == 1
        assert tr.phase_start == n_all and tr.keep_due() is None
        assert tr.opt is not old_opt and len(tr.opt.state) == 0
        assert all(g["eps"] == 1e-8 for g in [*old_opt.param_groups, *tr.opt.param_groups])
        h_target = tr.half_updates()
        fams = {str(it.meta["map_family"]) for it in tr.feed.items}
        assert fams <= set(TARGET) and len(tr.feed.items) == 8
        while tr.train():
            lrs.append(tr.last["lr"])
            dues.append(tr.keep_due())
            if len(lrs) == 1:
                assert {float(s["step"]) for s in tr.opt.state.values()} == {1.0}
        want = (list(tr.counters["loss"]), digest(tr), tr.counters["labels"])
    finally:
        tr.close()
    assert n_all >= 3 and len(want[0]) > n_all
    assert lrs and lrs[-1] == pytest.approx(0.1 * 3e-6) and all(0.1 * 3e-6 - 1e-12 <= v <= 0.1 * 3e-4 + 1e-12 for v in lrs)
    assert 1 <= h_target <= h_all
    _half_points(dues[:n_all], 0, h_all, "all")
    _half_points(dues[n_all:], n_all, h_target, "target")
    assert sum(v is not None for v in dues[n_all:]) >= 1
    for cuts in ((1,), (n_all - 1, n_all + 1), (n_all,)):
        got = _phase_run(data, tmp_path / f"c{'_'.join(map(str, cuts))}", cuts)
        assert got[:3] == want, cuts
        assert got[4] == dues, cuts


def test_label_counts_logged_once_per_game_resume_safe_048_r10(data, tmp_path):
    from uranium import train

    tr = make(data)
    try:
        assert run_out(tr) is False
        whole = json.loads(json.dumps(tr.counters["labels"]))
        line = train.label_line(tr)
    finally:
        tr.close()
    t = whole["test"]
    assert t["games"] == 16
    assert t["teacher"]["commands"] > 0 and t["teacher"]["teacher_drop_steps"] > 0
    assert t["record"]["commands"] > 0 and t["record"]["steps"] > 0
    assert sum(t["bc_reason"].values()) == t["rows"] == 16 * 14
    assert sum(v for k, v in t["bc_reason"].items() if k != "valid") > 0
    assert line["labels"]["games"] == 16 and line["checkpoint"] > 0
    with trainfeed.TrainFeed.create(ld.catalog([data]), 2, 32, seed=5,
                                    opt=trainfeed.Options(sources=SOURCES, privileged=True, compact=True)) as f:
        while (c := f.next()) is not None:
            c.release()
        ref_rec, ref_tea = {}, {}
        for i in range(len(f.items)):
            rec, tea = f.counts(i)
            trainfeed.add_counts(ref_rec, rec)
            if tea is not None:
                trainfeed.add_counts(ref_tea, tea)
    assert t["record"] == ref_rec and t["teacher"] == ref_tea
    a = make(data)
    try:
        run_out(a, 2)
        d = tmp_path / "ck"
        d.mkdir()
        a.save(d)
    finally:
        a.close()
    b = make(data)
    try:
        b.load(d)
        run_out(b)
        assert json.loads(json.dumps(b.counters["labels"])) == whole
    finally:
        b.close()


@pytest.mark.parametrize("sealed", [False, True])
def test_init_from_stage1_checkpoint_and_refusals_041_r33(data, tmp_path, sealed):
    from uranium import train
    from uranium.model.world import WMConfig
    from uranium.storage import manifest

    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=1, seed=5, game_workers=1, label_threads=1, grad_terms_every=0)
    s1 = train.Trainer(cfg, ld.catalog([data]), "cpu", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                       feed_opt={"sources": SOURCES}, provisional=True)
    d1 = tmp_path / "s1"
    d1.mkdir()
    try:
        assert s1.train()
        s1.save(d1)
        want = {k: v.clone() for k, v in s1.model.state_dict().items()}
    finally:
        s1.close()
    model = d1 / train.MODEL
    original_sha = manifest.sha256_file(model).sha256
    if sealed:
        manifest.Manifest.build(d1).write(d1)
        from safetensors.torch import load_file

        raw = bytearray(model.read_bytes())
        raw[-1] ^= 1
        model.write_bytes(raw)
        want = load_file(str(model))
    sha = manifest.sha256_file(model).sha256
    assert (sha != original_sha) == sealed
    tr = make(data)
    try:
        tr.init_weights(d1)
        got = tr.model.state_dict()
        assert all(torch.equal(got[k], want[k]) for k in want)
        assert tr.init_from["step"] == 1
        with pytest.raises(RuntimeError, match="resume refused|stage"):
            tr.load(d1)
        assert tr.train()
        d2 = tmp_path / "s2"
        d2.mkdir()
        tr.save(d2)
        meta = json.loads((d2 / train.STATE).read_text(encoding="utf-8"))
        assert meta["stage"] == 2 and meta["phase"] == "all" and meta["init_from"]["step"] == 1 and meta["stage2"]["world"] == 0.5
        assert meta["init_from"]["checkpoint_sha256"] == sha
        with pytest.raises(RuntimeError, match="stage 1"):
            tr.init_weights(d2)
    finally:
        tr.close()
    other = make(data, s2=s2cfg(world=1.0))
    try:
        with pytest.raises(RuntimeError, match="041-R40"):
            other.load(d2)
    finally:
        other.close()


def test_config_checks_041_r13_r37(tmp_path):
    from uranium import train2

    with pytest.raises(ValueError, match="TBD"):
        train2.Stage2Cfg().check()
    with pytest.raises(ValueError, match="named twice"):
        train2.DataCfg2(sources=["community", "community"]).check()
    with pytest.raises(ValueError, match="sources"):
        train2.DataCfg2().check()
    with pytest.raises(ValueError, match="source table"):
        train2.DataCfg2(sources=["nope"]).check()
    p = tmp_path / "c.toml"
    p.write_text('[train]\nlanes = 4\n[data]\nsources = ["community", "botgen"]\n[stage2]\nworld = 0.25\n', encoding="utf-8")
    cfg, data, _, s2 = train2.load_config(p)
    assert cfg.lanes == 4 and data.sources == ["community", "botgen"] and s2.world == 0.25 and s2.critic == 0.5
    assert s2.target_lr_scale == 0.1 and s2.target_epochs == 1
    p.write_text('[stage2]\nworld = 1.0\nbogus = 1\n[data]\nsources = ["community"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        train2.load_config(p)


def test_select_sources_and_target_items():
    from uranium import train2

    class It:
        def __init__(self, src, fam):
            self.meta = {"src": src, "map_family": fam}

    items = [It("community", "fighting_spirit"), It("iron", "fighting_spirit"), It("botgen", "other"), It("community", "circuit_breaker")]
    sel = train2.select_sources(items, ["community", "botgen"])
    assert [i.meta["src"] for i in sel] == ["community", "botgen", "community"]
    assert [i.meta["map_family"] for i in train2.target_items(sel)] == ["fighting_spirit", "circuit_breaker"]


def test_half_epoch_names_stage1_041_r14():
    from types import SimpleNamespace

    from uranium import train

    t = SimpleNamespace(step=0, phase_start=0, phase=train.PHASE, per_epoch=5, cfg=train.TrainCfg())
    t.half_updates = lambda: train.Trainer.half_updates(t)
    t.keep_due_at = lambda s: train.Trainer.keep_due_at(t, s)
    got = []
    for s in range(13):
        t.step = s
        got.append(train.Trainer.keep_due(t))
    assert t.half_updates() == 3
    assert [(s, v) for s, v in enumerate(got) if v] == [(3, "stage1-half1-ckpt-3"), (6, "stage1-half2-ckpt-6"), (9, "stage1-half3-ckpt-9"),
                                                        (12, "stage1-half4-ckpt-12")]
    assert train.Trainer.keep_due_at(t, 6) == "stage1-half2-ckpt-6"
    t.cfg = train.TrainCfg(keep_half=False)
    assert [train.Trainer.keep_due_at(t, s) for s in range(13)] == [None] * 13
    assert train.fingerprint(train.TrainCfg(), {}, {}) == train.fingerprint(train.TrainCfg(keep_half=False), {}, {})


def _grads(m) -> dict:
    return {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}


def test_stage2_loss_segment_recompute_on_off_same_041_r1_041_r17(data):
    tr = make(data)
    try:
        win = tr._window()
        a, pa = _window_loss(tr, win, tr.weights, True)
        a.backward()
        ga = _grads(tr.model)
        b, pb = _window_loss(tr, win, tr.weights, False)
        b.backward()
        gb = _grads(tr.model)
    finally:
        tr.close()
    assert float(a.detach()) == pytest.approx(float(b.detach()), rel=1e-6)
    for k in ("bc", "imagine", "critic"):
        assert float(pa[k]) == pytest.approx(float(pb[k]), rel=1e-6)
    assert ga.keys() == gb.keys() and len(ga) > 0
    assert all(torch.allclose(ga[k], gb[k], rtol=1e-5, atol=1e-7) for k in ga)


def _graph_run(data, monkeypatch, mode, updates, device="cpu", **over):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
    tr = make(data, device=device, **over)
    seen = []
    step = tr.opt.step

    def keep(*a, **k):
        seen.append({n: p.grad.float().cpu().clone() for n, p in tr.model.named_parameters() if p.grad is not None})
        return step(*a, **k)

    tr.opt.step = keep
    try:
        while tr.step < updates:
            assert tr.train()
        return list(tr.counters["loss"]), seen, digest(tr), tr._recompute_meta(), {k: tr.last[k] for k in ("bc", "imagine", "critic")}
    finally:
        tr.close()


def _same_grads(a: list, b: list) -> bool:
    return len(a) == len(b) and all(x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x) for x, y in zip(a, b))


def test_stage2_graph_switch_manual_matches_checkpoint_cpu_032_r19_041_r17(data, monkeypatch):
    from uranium import train

    off = _graph_run(data, monkeypatch, "off", 3)
    man = _graph_run(data, monkeypatch, "manual", 3)
    on = _graph_run(data, monkeypatch, "on", 3)
    assert off[3] == "segment 16" and man[3] == on[3] == "segment 16 (manual, config 16)"
    assert on[0] == man[0] and _same_grads(on[1], man[1]) and on[2] == man[2]
    assert man[4]["bc"] > 0 and man[4]["imagine"] > 0 and man[4]["critic"] > 0
    assert man[0][0] == pytest.approx(off[0][0], rel=1e-6)
    assert man[0][1:] == pytest.approx(off[0][1:], rel=1e-6)
    assert len(man[1]) == len(off[1]) == 3
    a, b = off[1][0], man[1][0]
    assert a.keys() == b.keys() and len(a) > 0
    floor = 1e-3 * max(float(v.abs().max()) for v in a.values())
    bad = {k: float((b[k] - v).abs().max()) for k, v in a.items() if float((b[k] - v).abs().max()) > 1e-5 * max(float(v.abs().max()), floor)}
    assert not bad, bad
    assert "URANIUM_TRAIN_GRAPH" not in train.CUDA_TRAIN_DEFAULTS


def test_stage2_state_forward_matches_full_forward_cpu_032_r19(data, monkeypatch):
    from uranium.model import stage1

    out = {}
    for mode in ("off", "on"):
        monkeypatch.setenv(stage1.STATE_FORWARD, mode)
        out[mode] = _graph_run(data, monkeypatch, "manual", 3)
    ref, got = out["off"], out["on"]
    assert got[0] == ref[0] and got[2] == ref[2] and got[4] == ref[4]
    assert _same_grads(ref[1], got[1])


def test_stage2_graph_defaults_only_when_unset_on_cuda_032_r19(monkeypatch, tmp_path):
    import os

    from uranium import train, train2
    from uranium.model import stage1

    env = {}
    assert train.stage2_defaults(env) == {"URANIUM_TRAIN_GRAPH": "on", "URANIUM_TRAIN_PAD_ENTITIES": "64"} and env == train.STAGE2_CUDA_DEFAULTS
    env = {"URANIUM_TRAIN_GRAPH": "off", "URANIUM_TRAIN_PAD_ENTITIES": "off"}
    assert train.stage2_defaults(env) == {"URANIUM_TRAIN_GRAPH": "off", "URANIUM_TRAIN_PAD_ENTITIES": "off"}
    missing = str(tmp_path / "none.toml")
    args = ["--run", "x", "--config", missing, "--init", str(tmp_path / "s1")]
    for k in (*train.CUDA_TRAIN_DEFAULTS, *train.STAGE2_CUDA_DEFAULTS, train.ALLOC_CONF):
        monkeypatch.setenv(k, "unset")
        monkeypatch.delenv(k)
    with pytest.raises(FileNotFoundError):
        train2.main([*args, "--backend", "cpu"])
    assert not any(k in os.environ for k in (*train.CUDA_TRAIN_DEFAULTS, *train.STAGE2_CUDA_DEFAULTS))
    with pytest.raises(FileNotFoundError):
        train2.main(args)
    assert os.environ[stage1.TRAIN_GRAPH] == "on" and os.environ[train.PAD_ENTITIES] == "64"
    assert os.environ["URANIUM_TRAIN_ASYNC_PUSH"] == "on"
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "off")
    monkeypatch.setenv(train.PAD_ENTITIES, "off")
    with pytest.raises(FileNotFoundError):
        train2.main(args)
    assert os.environ[stage1.TRAIN_GRAPH] == "off" and os.environ[train.PAD_ENTITIES] == "off"


def _segment_args(tr, win):
    from uranium.model import stage1
    from uranium.model.world import loss_counts

    m = tr.model
    seg, r = tr.cfg.segment, m.wm.cfg.reach()
    x_target = stage1.ema_targets(m.wm, win, win.steps + r, seg)
    counts = loss_counts(win.tgt, win.steps, m.wm.cfg)
    bel_count = win.belief.mask[:, :win.steps].float().sum() * win.belief.idx.shape[-1]
    drop = torch.rand(tr.cfg.lanes, tr.cfg.steps, generator=torch.Generator().manual_seed(1)) < 0.5
    return seg, r, x_target, counts, bel_count, drop


@pytest.mark.parametrize("rollout", ["off", "cut"])
def test_stage2_segment_graph_inputs_same_as_window_cpu_032_r19(data, monkeypatch, rollout):
    from uranium.model import seggraph, stage1, stage2

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")

    tr = make(data, s2=s2cfg(imagine_rollout=rollout))
    try:
        win = tr._window()
        m = tr.model
        seg, r, x_target, counts, bel_count, drop = _segment_args(tr, win)
        g, h, n = tr._zero_state()
        heads_rows = 0
        for s0 in range(0, win.steps, seg):
            inp = seggraph.segment_inputs(win, x_target, counts, bel_count, drop, s0, seg, r)
            static = seggraph._StaticWindow(win.lanes, seg, inp)
            nb = int(inp["extra"]["rows"].numel())
            sw = tr.last_sw
            a, b = np.searchsorted(sw.bc_col, [s0, s0 + seg], "left")
            assert static.extra is not None and nb == stage2.pad_cap(int(b - a), win.lanes * seg) and nb >= b - a
            heads_rows += nb
            out = []
            for w, xt, dr, a in ((static, inp["x_target"], inp["drop"], 0), (win, x_target, drop, s0)):
                m.zero_grad(set_to_none=True)
                torch.manual_seed(3)
                loss, parts, _, go, ho, no = stage1._segment(m, w, xt, counts, bel_count, dr, a, seg, tr.weights, g, h, n)
                loss.backward()
                out.append((loss.detach(), {k: v.clone() for k, v in parts.items()}, _grads(m), go.detach(), ho.detach(), no))
            (la, pa, ga, gx, hx, nx), (lb, pb, gb, gy, hy, ny) = out
            assert torch.equal(la, lb) and torch.equal(gx, gy) and torch.equal(hx, hy) and torch.equal(nx, ny)
            assert pa.keys() == pb.keys() and {"bc", "imagine", "critic"} <= set(pa) and ("imagine.rollout" in pa) == (rollout != "off")
            assert all(torch.equal(v, pb[k]) for k, v in pa.items())
            assert ga.keys() == gb.keys() and all(torch.equal(v, gb[k]) for k, v in ga.items())
            assert any(k.startswith("net.heads.") for k in ga) == (nb > 0) and any(k.startswith("net.imagine.") for k in ga) == (nb > 0)
            g, h, n = gx, hx, nx
        assert heads_rows > 0
        win.extra = lambda *a, **k: None
        with pytest.raises(RuntimeError, match="fixed-shape"):
            seggraph.segment_inputs(win, x_target, counts, bel_count, drop, 0, seg, r)
    finally:
        tr.close()


@pytest.mark.parametrize("cap", ["exact", "rows"])
def test_stage2_bc_padding_same_formula_032_r19(data, monkeypatch, cap):
    from uranium.model import stage1, stage2

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")

    real = stage2.bc_cap
    other = {"exact": lambda n, rows: n, "rows": lambda n, rows: 0 if n <= 0 else -(-n // rows) * rows}[cap]
    out = {}
    for name, fn in (("default", real), (cap, other)):
        monkeypatch.setattr(stage2, "bc_cap", fn)
        tr = make(data)
        try:
            win = tr._window()
            loss, parts = _window_loss(tr, win, tr.weights)
            loss.backward()
            sw = tr.last_sw
            for (s0, s1), v in sw.segs.items():
                a, b = np.searchsorted(sw.bc_col, [s0, s1], "left")
                n = int(b - a)
                assert v["rows"].numel() == fn(n, sw.lanes * (s1 - s0)), (name, s0)
                if v["rows"].numel() > n:
                    assert bool((v["rows"][n:] == v["rows"][0]).all()) and bool((v["w"][n:] == 0).all())
                    assert bool((v["labels"].action[n:] == v["labels"].action[0]).all())
            out[name] = (float(loss.detach()), {k: float(parts[k]) for k in ("bc", "imagine", "critic")}, _grads(tr.model))
        finally:
            tr.close()
    a, b = out["default"], out[cap]
    assert b[0] == pytest.approx(a[0], rel=1e-6)
    assert all(b[1][k] == pytest.approx(v, rel=1e-6) for k, v in a[1].items()) and a[1]["bc"] > 0
    assert a[2].keys() == b[2].keys()
    floor = 1e-3 * max(float(v.abs().max()) for v in a[2].values())
    bad = {k: (float((b[2][k] - v).abs().max()), float(v.abs().max())) for k, v in a[2].items()
           if float((b[2][k] - v).abs().max()) > 1e-5 * max(float(v.abs().max()), floor)}
    assert not bad, bad


def test_stage2_bc_cap_levels_032_r19():
    from uranium.model.stage2 import bc_cap

    assert [bc_cap(n, 64) for n in (0, 1, 32, 33, 64, 65, 72, 73, 129)] == [0, 32, 32, 64, 64, 72, 72, 80, 136]
    assert [bc_cap(n, 2) for n in (0, 1, 2, 3)] == [0, 1, 2, 3]


def test_stage2_graph_off_has_no_padding_rows_032_r19(data, monkeypatch):
    from uranium.model import stage1, stage2

    extra = {}
    for mode in ("off", "manual"):
        monkeypatch.setenv(stage1.TRAIN_GRAPH, mode)
        tr = make(data)
        try:
            pad = 0
            for _ in range(3):
                win = tr._window()
                if win is None:
                    break
                _window_loss(tr, win, tr.weights)
                sw = tr.last_sw
                for (s0, s1), v in sw.segs.items():
                    a, b = np.searchsorted(sw.bc_col, [s0, s1], "left")
                    n = int(b - a)
                    assert v["rows"].numel() == (n if mode == "off" else stage2.bc_cap(n, sw.lanes * (s1 - s0))), (mode, s0)
                    pad += v["rows"].numel() - n
            extra[mode] = pad
        finally:
            tr.close()
    assert extra["off"] == 0 and extra["manual"] > 0


def test_stage2_padding_never_reads_other_label_rows_032_r19(data, monkeypatch):
    from uranium.model import stage1
    from uranium.model.batch import ActionBatch
    from uranium.model.stage2 import HEAD_WEIGHTS

    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")

    tr = make(data)
    try:
        win = tr._window()
        sw = tr.last_sw
        base = _window_loss(tr, win, tr.weights)[1]
        keep = torch.zeros(sw.labels.action.shape[0], dtype=torch.bool)
        keep[sw.bc_row] = True
        bad = {k: getattr(sw.labels, k).clone() for k in ("action", "queued", "selected", "target_unit", "target_loc")}
        for k, v in bad.items():
            v[~keep] = 10 ** 7
        sw.labels = ActionBatch(**bad)
        sw.segs.clear()
        got = _window_loss(tr, win, tr.weights)[1]
    finally:
        tr.close()
    assert bool((~keep).any())
    for k in ("bc", "imagine", "critic", *(f"bc.{h}" for h in HEAD_WEIGHTS)):
        assert torch.equal(got[k], base[k]), k


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_stage2_window_without_bc_rows_leaves_bc_params_041_r1_032_r19(data, monkeypatch, graph):
    from uranium.model import stage1, stage2

    real = stage2.bc_rows

    def empty(rows, w, valid):
        return tuple(x[:0] for x in real(rows, w, valid))

    monkeypatch.setattr(stage2, "bc_rows", empty)
    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
    tr = make(data)
    try:
        bc = stage2.bc_params(tr.model)
        before = [p.detach().clone() for p in bc]
        enc = [p.detach().clone() for p in tr.model.net.encoder.parameters()]
        assert tr.train() and tr.train()
        assert tr.last_sw.bc_n == 0 and tr.last["bc"] == 0.0 and tr.last["imagine"] == 0.0 and tr.last["critic"] is not None
        assert bc and all(torch.equal(p, b) for p, b in zip(bc, before))
        held = {id(k) for k in tr.opt.state}
        assert not any(id(p) in held for p in bc)
        assert any(not torch.equal(p, b) for p, b in zip(tr.model.net.encoder.parameters(), enc))
    finally:
        tr.close()


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_stage2_resume_in_process_bit_equal_032_ac25_041_r40(data, tmp_path, monkeypatch, graph):
    from uranium.model import stage1

    monkeypatch.setenv(stage1.TRAIN_GRAPH, graph)
    tr = make(data)
    try:
        assert not run_out(tr)
        total = tr.step
        want = (list(tr.counters["loss"]), digest(tr))
    finally:
        tr.close()
    assert total >= 3
    for n in (1, total - 1):
        a = make(data)
        try:
            run_out(a, n)
            d = tmp_path / f"{graph}{n}"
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
            assert not run_out(b)
            got = (list(b.counters["loss"]), digest(b))
        finally:
            b.close()
        assert got == want, n


@pytest.mark.gpu
@pytest.mark.parametrize(("compiled", "rollout"), [("off", "off"), ("default", "off"), ("default", "cut")])
def test_stage2_graph_replay_equals_eager_manual_gpu_032_r19(data, monkeypatch, compiled, rollout):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    import importlib.util

    if compiled != "off" and importlib.util.find_spec("triton") is None:
        pytest.skip("torch.compile needs Triton")
    from test_train_stage1 import _fresh_compile
    from uranium import train

    monkeypatch.setenv(train.PAD_ENTITIES, "64")
    monkeypatch.setenv("URANIUM_TRAIN_COMPILE", compiled)
    _fresh_compile(monkeypatch)
    auto = torch.autocast

    class NoCache(auto):
        def __init__(self, *a, **k):
            k["cache_enabled"] = False
            super().__init__(*a, **k)

    out = {}
    for mode in ("manual", "on"):
        monkeypatch.setattr(torch, "autocast", NoCache if mode == "manual" else auto)
        out[mode] = _graph_run(data, monkeypatch, mode, 4, "cuda", s2=s2cfg(imagine_rollout=rollout))
    monkeypatch.setattr(torch, "autocast", auto)
    ref, res = out["manual"], out["on"]
    assert res[3] == "segment 16 (graph, config 16)" and ref[3] == "segment 16 (manual, config 16)"
    assert res[0] == ref[0]
    assert res[4]["bc"] > 0 and res[4]["imagine"] > 0 and res[4]["critic"] > 0
    assert len(res[1]) == len(ref[1]) == 4
    for a, b in zip(ref[1], res[1]):
        assert a.keys() == b.keys() and any(k.startswith("net.heads.") for k in a)
        for k, v in a.items():
            assert float((b[k] - v).abs().max()) <= 1e-6 * max(float(v.abs().max()), 1e-12), k


@pytest.mark.gpu
def test_stage2_graph_captures_extra_loss_and_resumes_gpu_032_ac25_041_r40(data, tmp_path, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")
    from uranium import train
    from uranium.model import seggraph, stage1

    monkeypatch.setenv(train.PAD_ENTITIES, "64")
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "on")

    def finish(tr, n):
        run_out(tr, n)
        return list(tr.counters["loss"]), {k: v.float().cpu() for k, v in tr.model.state_dict().items()}

    tr = make(data, device="cuda")
    try:
        want = finish(tr, 4)
        graphs = seggraph._RUNNERS.get(tr.model)
        assert graphs is not None and graphs.captures == 2 * len(graphs.entries) > 0
        assert all("extra" in e.inputs() for e in graphs.entries.values())
        assert {"bc", "imagine", "critic"} <= set(graphs.acc)
    finally:
        tr.close()
    for n in (1, 2):
        a = make(data, device="cuda")
        try:
            run_out(a, n)
            d = tmp_path / f"ck{n}"
            d.mkdir()
            a.save(d)
        finally:
            a.close()
        b = make(data, device="cuda")
        try:
            b.load(d)
            got = finish(b, 4)
        finally:
            b.close()
        assert got[0] == want[0], n
        for k, v in want[1].items():
            assert float((got[1][k] - v).abs().max()) <= 1e-6 * max(float(v.abs().max()), 1e-12), (n, k)


def test_stage2_loss_segment_16_vs_32_same_deferred_boundary_048_r12(data):
    t16, t32 = make(data, segment=16), make(data, segment=32)
    straddle = 0
    windows = 0
    try:
        while True:
            w16, w32 = t16._window(), t32._window()
            if w16 is None or w32 is None:
                assert w16 is None and w32 is None
                break
            windows += 1
            sw = t16.last_sw
            steps = sw.steps
            straddle += int(((sw.bc_row % steps) // 16 != (sw.bc_src % steps) // 16).sum())
            a, pa = _window_loss(t16, w16, t16.weights)
            b, pb = _window_loss(t32, w32, t32.weights)
            for k in ("bc", "imagine", "critic"):
                assert float(pa[k]) == pytest.approx(float(pb[k]), rel=1e-4, abs=1e-6), (windows, k)
    finally:
        t16.close()
        t32.close()
    assert windows >= 3 and straddle > 0


def test_lr_scale_restored_from_checkpoint_041_r40(data, tmp_path):
    from uranium import train

    tr = make(data)
    d = tmp_path / "c"
    d.mkdir()
    try:
        assert tr.train()
        tr.save(d)
    finally:
        tr.close()
    p = d / train.STATE
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["lr_scale"] = 0.37
    p.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
    tr = make(data)
    try:
        tr.load(d)
        assert tr.lr_scale == pytest.approx(0.37)
        assert tr.train()
        assert tr.last["lr"] == pytest.approx(0.37 * train.lr_at(tr.cfg, 1, tr.decay))
    finally:
        tr.close()


def test_target_from_recorded_refused_and_schedule_checked_041_r4(data, tmp_path):
    from uranium import train

    tr = make(data)
    d_all, d_t = tmp_path / "all", tmp_path / "target"
    d_all.mkdir()
    d_t.mkdir()
    try:
        assert run_out(tr) is False
        n_all = tr.step
        tr.save(d_all)
        fp = tr.fp
    finally:
        tr.close()
    tr = make(data)
    try:
        tr.load(d_all)
        tr.to_target(d_all)
        assert tr.target_from == {"dir": "all", "step": n_all, "fingerprint": fp}
        tr.check_schedule(0)
        tr.check_schedule(n_all + 3)
        with pytest.raises(ValueError, match="total"):
            tr.check_schedule(n_all)
        assert tr.train()
        tr.save(d_t)
    finally:
        tr.close()
    meta = json.loads((d_t / train.STATE).read_text(encoding="utf-8"))
    assert meta["target_from"] == {"dir": "all", "step": n_all, "fingerprint": fp} and meta["phase_start"] == n_all
    for ds, ok in ((n_all, False), (n_all + 1, False), (-1, True)):
        t = make(data, decay_start=ds)
        try:
            t.load(d_all)
            t.to_target(d_all)
            if ok:
                t.check_schedule(0)
            else:
                with pytest.raises(ValueError, match="decay_start"):
                    t.check_schedule(0)
        finally:
            t.close()
    tr = make(data)
    try:
        tr.load(d_t)
        assert tr.target_from["step"] == n_all and tr.phase == "target"
        with pytest.raises(RuntimeError, match="already in the target map phase"):
            tr.to_target(d_t)
    finally:
        tr.close()


def test_deferred_labels_with_obs_in_previous_window_counted_048_r10():
    from uranium.shard import trainfeed as tf

    rows = np.zeros((2, 3), tf.ROW)
    rows["flags"] = tf.ROW_VALID | tf.ROW_TRAIN
    rows["step"] = [[10, 11, 12], [0, 1, 2]]
    rows["bc_obs_step"] = [[9, 11, 11], [0, 0, 2]]
    rows["bc_weight"] = [[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]]
    rows["source"] = [[0, 0, 0], [1, 1, 1]]
    valid = np.ones((2, 3), bool)
    by = {}
    tf.tally_obs_outside(by, rows, valid, ("a", "b"))
    assert by["a"]["bc_obs_outside"] == 1 and "b" not in by
    valid[0, 0] = False
    by2 = {}
    tf.tally_obs_outside(by2, rows, valid, ("a", "b"))
    assert by2 == {}
    assert tf.tally_total(by)["bc_obs_outside"] == 1 and tf.tally_total({"x": {k: v for k, v in tf.label_tally().items() if k != "bc_obs_outside"}})[
        "bc_obs_outside"] == 0


def test_obs_outside_count_closes_the_bc_row_balance_048_r10(data, monkeypatch):
    from uranium import train2
    from uranium.shard import trainfeed as tf

    seen = []
    real = train2.Stage2Trainer._finish_window

    def spy(self, win, main, raw):
        out = real(self, win, main, raw)
        rows = main.rows
        valid = ((rows["flags"] & tf.ROW_VALID) != 0) & ((rows["flags"] & tf.ROW_TRAIN) != 0)
        seen.append((int((valid & (rows["bc_weight"] > 0)).sum()), int(self.last_sw.bc_row.numel())))
        return out

    monkeypatch.setattr(train2.Stage2Trainer, "_finish_window", spy)
    tr = make(data)
    try:
        run_out(tr)
        total = tf.tally_total(tr.counters["labels"])
    finally:
        tr.close()
    assert seen and sum(a for a, _ in seen) == sum(b for _, b in seen) + total["bc_obs_outside"]


def test_curve_compare_uses_stage2_terms_032_r19():
    from uranium import train

    def curve(off, stage2=True):
        out = []
        for i in range(30):
            r = {"loss": 10 - 0.1 * i, "wm": 6.0, "belief": 3.0, "recon": 1.0}
            if stage2:
                r.update({"bc": 4 - 0.01 * i + off, "imagine": 2.0, "critic": 0.5})
            out.append(r)
        return out

    res = train.compare_curves(curve(0.0), curve(0.3), curve(0.01))
    assert res["keys"] == list(train.CURVE_KEYS) and res["bc"]["max_diff"] == pytest.approx(0.3) and res["within"] is False
    res1 = train.compare_curves(curve(0.0, False), curve(0.0, False))
    assert res1["keys"] == ["loss", "wm", "belief", "recon"]


def test_target_run_must_differ_from_the_all_map_run_041_r4(tmp_path):
    from uranium import train2

    for root in (tmp_path / "shared", tmp_path / "cache", tmp_path / "mnt" / "other_mount"):
        for p in (root / "checkpoints" / "all" / "ckpt-9", root / "checkpoints" / "all" / "half" / "all-half1-ckpt-9",
                  root / "checkpoints" / "all" / "gate" / "bc-end", root / "checkpoints" / "all" / "promoted" / "x"):
            assert train2.target_run_of(p) == "all"
            with pytest.raises(ValueError, match="own --run"):
                train2.check_target_run(p, "all")
            train2.check_target_run(p, "target")
        train2.check_target_run(root / "checkpoints" / "all2" / "ckpt-1", "all")


class _Reached(Exception):
    pass


def test_train2_main_refuses_target_from_in_the_same_run_041_r4(tmp_path, monkeypatch, capsys):
    from uranium import device as dv
    from uranium import train, train2

    p = tmp_path / "c.toml"
    p.write_text('[data]\nsources = ["community"]\n[stage2]\nworld = 0.25\nteacher_share = 0.5\nrace_share = "cp4"\n', encoding="utf-8")
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))

    def reached(*a, **kw):
        raise _Reached

    monkeypatch.setattr(train, "data_folders", reached)
    monkeypatch.setattr(dv, "configure", lambda backend: None)
    src = tmp_path / "cache" / "checkpoints" / "all" / "ckpt-9"
    argv = ["--config", str(p), "--target-from", str(src), "--backend", "cpu", "--provisional"]
    assert train2.main(["--run", "all", *argv]) == 2
    assert "own --run" in capsys.readouterr().err
    with pytest.raises(_Reached):
        train2.main(["--run", "target", *argv])


def _host_runs(build, monkeypatch, n: int, start=None):
    from uranium import device as dv

    out = []
    for on in (False, True):
        monkeypatch.setattr(dv, "feed_host", lambda device, on=on: on)
        tr = build()
        try:
            if start is not None:
                start(tr)
            assert tr.host == on and tr.hosted == []
            for _ in range(n):
                assert tr.train()
                assert tr.hosted == []
            out.append((json.dumps(tr.counters, sort_keys=True, default=str), digest(tr)))
        finally:
            tr.close()
    return out


def test_stage2_host_feed_same_as_device_buffer_041_r16(data, monkeypatch):
    off, on = _host_runs(lambda: make(data), monkeypatch, 4)
    assert on == off


def test_stage2_belief_mix_carried_from_stage1_041_r36(data, tmp_path):
    from uranium import train, train2
    from uranium.model.world import WMConfig

    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=1, seed=5, game_workers=1, label_threads=1, grad_terms_every=0,
                         belief_mix=0.5)
    s1 = train.Trainer(cfg, ld.catalog([data]), "cpu", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                       feed_opt={"sources": SOURCES}, provisional=True)
    d1 = tmp_path / "s1"
    d1.mkdir()
    try:
        assert s1.train()
        s1.save(d1)
    finally:
        s1.close()
    tr = make(data)
    try:
        with pytest.raises(RuntimeError, match="041-R36"):
            tr.init_weights(d1)
    finally:
        tr.close()
    tr = make(data, belief_mix=0.5)
    try:
        tr.init_weights(d1)
        assert tr.weights.mix == 0.5 and tr.init_from["step"] == 1
        assert tr.train()
    finally:
        tr.close()
    train2.stage1_mix(d1, {}, train.TrainCfg())
    with pytest.raises(RuntimeError, match="belief_mix = 0.0"):
        train2.stage1_mix(d1, {}, train.TrainCfg(belief_mix=0.25))


def test_stage2_loss_weights_carried_from_stage1_041_r36(data, tmp_path):
    from uranium import train, train2
    from uranium.model.world import WMConfig

    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=1, seed=5, game_workers=1, label_threads=1, grad_terms_every=0,
                         belief=2.0, recon=0.1)
    s1 = train.Trainer(cfg, ld.catalog([data]), "cpu", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                       feed_opt={"sources": SOURCES}, provisional=True)
    d1 = tmp_path / "s1"
    d1.mkdir()
    try:
        assert s1.train()
        s1.save(d1)
    finally:
        s1.close()
    for over, name in (({}, "belief"), ({"belief": 2.0}, "recon"), ({"recon": 0.1}, "belief")):
        tr = make(data, **over)
        try:
            with pytest.raises(RuntimeError, match=f"set \\[train\\] {name} = .*041-R36"):
                tr.init_weights(d1)
        finally:
            tr.close()
    tr = make(data, belief=2.0, recon=0.1, s2=s2cfg(world=0.5))
    try:
        tr.init_weights(d1)
        assert (tr.weights.belief, tr.weights.recon, tr.weights.world) == (2.0, 0.1, 0.5)
        assert tr.train()
    finally:
        tr.close()
    train2.stage1_weights(d1, {}, train.TrainCfg())
    with pytest.raises(RuntimeError, match="recon = 0.5"):
        train2.stage1_weights(d1, {}, train.TrainCfg(recon=0.25))


def test_stage2_init_warns_when_gradient_limits_differ_041_r2(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from uranium import train, train2

    d = tmp_path / "ckpt-3"
    d.mkdir()
    (d / train.MODEL).write_bytes(b"x")
    meta = {"step": 3, "fingerprint": "f", "train": {"belief_mix": 0.0, "g_grad_cut": 16, "mem_grad_clip": 0.001}}
    monkeypatch.setattr(train2, "stage1_meta", lambda d, tr, new_head=False: meta)
    monkeypatch.setattr(train2, "check_net", lambda d, meta, tr, new_head=False: False)
    monkeypatch.setattr(train, "load_model", lambda model, path: None)
    for over, names in (({}, ["g_grad_cut", "mem_grad_clip"]), ({"g_grad_cut": 16}, ["mem_grad_clip"]), ({"g_grad_cut": 16, "mem_grad_clip": 0.001}, [])):
        tr = SimpleNamespace(cfg=train.TrainCfg(**over), model=None)
        train2.Stage2Trainer.init_weights(tr, d)
        lines = capsys.readouterr().err.splitlines()
        assert len(lines) == len(names) and all(x.startswith(f"[train2] warning: ckpt-3: checkpoint {n} ") for x, n in zip(lines, names))
        assert tr.init_from["step"] == 3
    train2.warn_grad_limits("x", {}, train.TrainCfg())
    assert capsys.readouterr().err == ""
    train2.warn_grad_limits("x", {}, train.TrainCfg(g_grad_cut=16))
    assert "checkpoint g_grad_cut 0, this config 16" in capsys.readouterr().err


def test_stage2_load_warns_when_gradient_limits_differ_041_r2_r40(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from uranium import train, train2

    d = tmp_path / "ckpt-3"
    d.mkdir()
    (d / train.STATE).write_text(json.dumps({"step": 3, "stage": train2.STAGE, "phase": "all", "train": {"g_grad_cut": 16, "mem_grad_clip": 0.001}}),
                                 encoding="utf-8")
    monkeypatch.setattr(train.Trainer, "load", lambda self, d: None)
    for over, n in (({}, 2), ({"g_grad_cut": 16, "mem_grad_clip": 0.001}, 0)):
        tr = object.__new__(train2.Stage2Trainer)
        vars(tr).update(vars(SimpleNamespace(cfg=train.TrainCfg(**over), limit=None, cell=None, phase="all", base_fp="f", fp="f")))
        tr.load(d)
        assert capsys.readouterr().err.count("[train2] warning: ckpt-3: checkpoint ") == n


def test_stage2_data_subset_and_main_fingerprint_k203(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    from uranium import train, train2
    from uranium.shard.hashlist import write_hash_list
    from uranium.storage import stop

    sha = [hashlib.sha256(bytes([g])).hexdigest() for g in range(4)]
    games = [SimpleNamespace(meta={"src": s, "rep_sha256": h}) for s, h in zip(["community", "community", "botgen", "iron"], sha)]
    seen = {}

    def items(folders, root, sub):
        seen["units"] = sub
        return [g for g in games if sub is None or g.meta["rep_sha256"] in sub]

    monkeypatch.setattr(train, "data_folders", lambda c, r: [])
    monkeypatch.setattr(train, "train_items", items)
    write_hash_list(tmp_path / "sub.txt", sha[:3])
    write_hash_list(tmp_path / "bad.txt", sha[1:])
    src = ["community", "botgen"]
    got, units = train2.stage2_items(train2.DataCfg2(sources=src, subset="sub.txt").check(), tmp_path)
    assert got == games[:3] and units == frozenset(sha[:3])
    got, units = train2.stage2_items(train2.DataCfg2(sources=src), tmp_path)
    assert got == games[:3] and units is None
    with pytest.raises(ValueError, match="K203"):
        train2.stage2_items(train2.DataCfg2(sources=src, subset="bad.txt"), tmp_path)
    p = tmp_path / "c.toml"
    p.write_text('[train]\nlanes = 2\n[data]\nsources = ["community", "botgen"]\nsubset = "sub.txt"\n[stage2]\nworld = 0.5\nteacher_share = 0.5\nrace_share = "cp4"\n',
                 encoding="utf-8")
    assert train2.load_config(p)[1].subset == "sub.txt"
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))

    class Stop(Exception):
        pass

    def fake(*a, **k):
        seen.update(k)
        raise Stop

    monkeypatch.setattr(train2, "Stage2Trainer", fake)
    monkeypatch.setattr(train, "map_pre_of", lambda: None)
    monkeypatch.setattr(stop, "install_stop_handler", lambda tag: None)
    with pytest.raises(Stop):
        train2.main(["--run", "x", "--config", str(p), "--init", str(tmp_path / "s1"), "--backend", "cpu", "--provisional",
                     "--data-root", str(tmp_path)])
    assert seen["units"] == frozenset(sha[:3]) and seen["subset"] == train.subset_digest(frozenset(sha[:3])) != ""


def test_stage2_exclude_list_resume_and_main_041_r40(data, tmp_path, monkeypatch, capsys):
    import hashlib
    from types import SimpleNamespace

    from uranium import maps, train, train2
    from uranium.shard.hashlist import write_hash_list
    from uranium.storage import stop

    tr = make(data, exclude="x" * 64)
    d = tmp_path / "s2"
    d.mkdir()
    try:
        assert tr.train()
        tr.save(d)
    finally:
        tr.close()
    for other in ("", "y" * 64, "x" * 64):
        tr = make(data, exclude=other)
        try:
            if other == "x" * 64:
                tr.load(d)
                assert tr.step == 1
            else:
                with pytest.raises(RuntimeError, match="041-R40"):
                    tr.load(d)
        finally:
            tr.close()
    sha = [hashlib.sha256(bytes([g])).hexdigest() for g in range(4)]
    games = [SimpleNamespace(key=(h, 0), meta={"src": s, "rep_sha256": h, "map_hash": h, "map_title": f"map {i}"})
             for i, (s, h) in enumerate(zip(["community", "community", "botgen", "botgen"], sha))]
    monkeypatch.setattr(train, "data_folders", lambda c, r: [])
    monkeypatch.setattr(train, "train_items", lambda folders, root, sub=None: [g for g in games if sub is None or g.meta["rep_sha256"] in sub])
    write_hash_list(tmp_path / "sub.txt", sha[:3])
    write_hash_list(tmp_path / "gone.txt", [sha[0], "b" * 64])
    p = tmp_path / "c.toml"
    p.write_text('[data]\nsources = ["community", "botgen"]\nsubset = "sub.txt"\nexclude = "gone.txt"\n[stage2]\nworld = 0.5\nteacher_share = 0.5\n'
                 'race_share = "cp4"\n', encoding="utf-8")
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv(maps.MAPS_DIR_KEY, str(tmp_path))
    seen = {}

    class Stop(Exception):
        pass

    def fake(cfg, items, *a, **k):
        seen.update(k, items=items)
        raise Stop

    monkeypatch.setattr(train2, "Stage2Trainer", fake)
    monkeypatch.setattr(stop, "install_stop_handler", lambda tag: None)
    argv = ["--run", "x", "--config", str(p), "--init", str(tmp_path / "s1"), "--backend", "cpu", "--provisional", "--data-root", str(tmp_path)]
    monkeypatch.setattr(train, "map_pre_of", lambda: lambda meta: None if meta["map_title"] == "map 0" else object())
    with pytest.raises(Stop):
        train2.main(argv)
    assert seen["items"] == games[1:3] and seen["exclude"] == train.subset_digest(frozenset([sha[0], "b" * 64]))
    assert seen["subset"] == train.subset_digest(frozenset(sha[:3]))
    seen.clear()
    monkeypatch.setattr(train, "map_pre_of", lambda: lambda meta: None if meta["map_title"] == "map 2" else object())
    assert train2.main(argv) == 2 and not seen
    assert "map 2" in capsys.readouterr().err


def test_stage2_lr_schedule_new_warmup_and_decay_places_041_r3_k506_k507():
    from types import SimpleNamespace

    from uranium import train, train2

    lr, lo = 3e-4, 3e-6

    def sched(phase, start, scale=1.0, ds=-1, per_epoch=40):
        t = SimpleNamespace(phase=phase, phase_start=start, per_epoch=per_epoch, epochs_cap=1, lr_scale=scale, step=start, cell=None,
                            cfg=train.TrainCfg(warmup=4, decay_start=ds))
        t.decay = train.decay_len(t.cfg, per_epoch)
        t.decay_at = lambda: train2.Stage2Trainer.decay_at(t)

        def at(p):
            t.step = start + p
            return train2.Stage2Trainer.lr_now(t)

        return at

    a = sched("all", 0, ds=10)
    assert [a(p) for p in (0, 3, 10, 500)] == pytest.approx([lr / 4, lr, lr, lr])
    tg = sched("target", 100, scale=0.1)
    assert [tg(p) for p in (0, 3, 36, 37, 39, 60)] == pytest.approx([0.1 * lr / 4, 0.1 * lr, 0.1 * lr, 0.1 * lr, 0.1 * lo, 0.1 * lo])
    assert 0.1 * lo < tg(38) < 0.1 * lr
    assert train2.Stage2Cfg().mix_lr_scale == 0.1

    def mix(start, epoch_start, n):
        t = SimpleNamespace(phase="mix", phase_start=start, epoch_start=epoch_start, epoch_len=n, lr_scale=0.1, step=start, cell=None,
                            cfg=train.TrainCfg(warmup=4, decay_start=-1))
        t.mix_lr = lambda: train2.Stage2Trainer.mix_lr(t)

        def at(p):
            t.step = epoch_start + p
            return train2.Stage2Trainer.lr_now(t)

        return at

    m40 = mix(200, 200, 40)
    assert [m40(p) for p in (0, 1, 2, 39, 60)] == pytest.approx([3e-5 / 2, 3e-5, 3e-5, 3e-7, 3e-7])
    got = [m40(p) for p in range(2, 40)]
    assert all(a > b for a, b in zip(got, got[1:]))
    m42 = mix(200, 400, 42)
    assert [m42(p) for p in (0, 1, 2, 22, 41)] == pytest.approx([1e-5, 2e-5, 3e-5, 0.1 * (3e-6 + 0.5 * (3e-4 - 3e-6)), 3e-7])
    m2 = mix(0, 7, 2)
    assert [m2(0), m2(1)] == pytest.approx([3e-5, 3e-7])
    s1 = SimpleNamespace(cfg=train.TrainCfg(warmup=4, decay_start=10), step=11, decay=2, lr_scale=1.0)
    assert train.Trainer.lr_now(s1) == train.lr_at(s1.cfg, 11, 2) and lo < train.Trainer.lr_now(s1) < lr


@pytest.fixture(scope="module")
def mixdata(tmp_path_factory):
    d = tmp_path_factory.mktemp("stage2mix") / "data"
    for g in range(1, 17):
        kw = _meta_of(g)
        kw["src"] = "botgen" if g % 4 == 0 else "community"
        kw["enemy_race"] = "TPZ"[g % 3]
        _write_game(d, g, crowd=True, **kw)
    return d


def make_mix(mixdata, share=0.5, **over):
    s2 = s2cfg(teacher_sources=["botgen"], teacher_share=share, mix_epochs=2)
    over.setdefault("lanes", 1)
    return make(mixdata, s2=s2, sources=("community", "botgen"), **over)


def test_teacher_mix_whole_teacher_and_race_kept_subsample_041_r34_k505(mixdata):
    from uranium import train2

    tr = make_mix(mixdata)
    try:
        assert len(tr.items) == 12 and {it.meta["src"] for it in tr.items} == {"community"}
        run_out(tr)
        with pytest.raises(RuntimeError, match="target map phase end|starts from the target"):
            tr.to_mix()
        tr.to_target()
        assert len(tr.items) == 6 and {it.meta["src"] for it in tr.items} == {"community"}
        with pytest.raises(RuntimeError, match="before its 1 epoch"):
            tr.to_mix()
        run_out(tr)
        n_t = tr.step
        tr.to_mix()
        assert tr.phase == "mix" and tr.phase_start == n_t and tr.lr_scale == 0.1 and tr.epochs_cap == 2 and len(tr.opt.state) == 0
        teacher = [it for it in tr.items if it.meta["src"] == "botgen"]
        human = [it for it in tr.items if it.meta["src"] == "community"]
        assert len(teacher) == 4 and {it.meta["map_family"] for it in teacher} == {"fighting_spirit", "other"}
        assert len(human) == 4 and {it.meta["map_family"] for it in human} <= set(TARGET)
        assert sorted(it.meta["enemy_race"] for it in human) == ["P", "P", "T", "Z"]
        info = tr.mix
        assert info["race_share"] == "cp4" and info["counted"] == "bc_steps"
        assert {k: (v["games"], v["kept_games"]) for k, v in info["strata"].items()} == {"community:P": (2, 2), "community:T": (2, 1),
                                                                                          "community:Z": (2, 1)}
        sf = tr.feed.step_frames
        assert info["teacher_steps"] == sum(it.steps(sf) for it in teacher) and info["human_kept_steps"] == sum(it.steps(sf) for it in human)
        pool = [it for it in tr.all_items if it.meta["src"] == "community" and it.meta["map_family"] in TARGET]
        assert info["human_steps"] == sum(it.steps(sf) for it in pool)
        assert info["fraction"] == pytest.approx(info["teacher_steps"] / info["human_steps"])
        keys = {it.key for it in tr.items}
        again, _ = train2.mix_items(list(reversed(tr.all_items)), ["botgen"], 0.5, tr.cfg.seed, sf)
        assert {it.key for it in again} == keys
        more, more_info = train2.mix_items(tr.all_items, ["botgen"], 0.25, tr.cfg.seed, sf)
        assert {it.key for it in more if it.meta["src"] == "community"} == {it.key for it in pool} and more_info["fraction"] == 1.0
        fewer, _ = train2.mix_items(tr.all_items, ["botgen"], 0.9, tr.cfg.seed, sf)
        assert {it.key for it in fewer if it.meta["src"] == "botgen"} == {it.key for it in teacher}
        assert not any(it.meta["src"] == "community" for it in fewer)
        cfg = tr.cfg
        tr.cfg = dataclasses.replace(cfg, decay_start=n_t + 1)
        with pytest.raises(ValueError, match="decays every epoch"):
            tr.check_schedule(0)
        tr.cfg = cfg
        tr.check_schedule(0)
        epochs = {}
        while tr.train():
            e = epochs.setdefault(tr.epoch, {"keys": {it.key for it in tr.feed.items}, "lr": [], "opt": [], "len": tr.epoch_len})
            e["lr"].append(tr.last["lr"])
            e["opt"].append({float(s["step"]) for s in tr.opt.state.values()})
        assert tr.epoch == 1 and sorted(epochs) == [0, 1] and all(v["keys"] == keys for v in epochs.values())
        for e in epochs.values():
            n = e["len"]
            w = max(1, math.ceil(0.05 * n))
            assert n >= 3 and len(e["lr"]) == n and e["opt"] == [{float(k)} for k in range(1, n + 1)]
            assert e["lr"][0] == pytest.approx(3e-5 / w) and e["lr"][-1] == pytest.approx(3e-7) and max(e["lr"]) == pytest.approx(3e-5)
    finally:
        tr.close()


def _three_phases(mixdata, tmp_path, cuts=(), reload=True, after_switch=False):
    tr = make_mix(mixdata)
    lrs, phases = [], []
    n = 0
    try:
        while True:
            if not tr.train():
                if tr.phase == "mix":
                    break
                nxt = tr.to_target if tr.phase == "all" else tr.to_mix
                if reload:
                    d = tmp_path / f"b{n}"
                    d.mkdir(parents=True)
                    tr.save(d)
                    tr.close()
                    tr = make_mix(mixdata)
                    tr.load(d)
                    nxt = tr.to_target if tr.phase == "all" else tr.to_mix
                nxt()
                if after_switch:
                    d = tmp_path / f"s{n}"
                    d.mkdir(parents=True)
                    tr.save(d)
                    tr.close()
                    tr = make_mix(mixdata)
                    tr.load(d)
                continue
            n += 1
            lrs.append(tr.last["lr"])
            phases.append(tr.phase)
            if n in cuts:
                d = tmp_path / f"c{n}"
                d.mkdir(parents=True)
                tr.save(d)
                tr.close()
                tr = make_mix(mixdata)
                tr.load(d)
        return list(tr.counters["loss"]), digest(tr), tr.counters["labels"], lrs, phases
    finally:
        tr.close()


def test_teacher_mix_epoch_len_longest_lane_and_short_race_041_r3_r34_k525(mixdata, capsys):
    tr = make_mix(mixdata, share=0.45, lanes=2, steps=64)
    try:
        run_out(tr)
        tr.to_target()
        run_out(tr)
        capsys.readouterr()
        tr.to_mix()
        assert "race pools short" in capsys.readouterr().err
        assert set(tr.mix["short"]) == {"community:P"} and tr.mix["short"]["community:P"] > 0 and "share_got" in tr.mix
        sf = tr.feed.step_frames
        loads = [0, 0]
        for it, lane in zip(tr.feed.items, tr.lanes_of):
            loads[lane] += it.steps(sf)
        assert loads[0] != loads[1]
        assert tr.epoch_len == math.ceil(max(loads) / 64) > math.ceil(sum(loads) / (2 * 64))
        epochs = {}
        while tr.train():
            epochs.setdefault(tr.epoch, []).append(tr.last["lr"])
        assert sorted(epochs) == [0, 1]
        for lrs in epochs.values():
            assert len(lrs) == tr.epoch_len and lrs[0] == pytest.approx(3e-5) and lrs[-1] == pytest.approx(3e-7)
    finally:
        tr.close()


def test_stage2_resume_refuses_checkpoint_without_epoch_start_041_r40_k525(data, tmp_path):
    from uranium import train

    tr = make(data)
    try:
        assert tr.train()
        tr.save(tmp_path)
    finally:
        tr.close()
    p = tmp_path / train.STATE
    meta = json.loads(p.read_text(encoding="utf-8"))
    del meta["epoch_start"]
    p.write_text(json.dumps(meta), encoding="utf-8")
    tr = make(data)
    try:
        with pytest.raises(RuntimeError, match="without epoch_start"):
            tr.load(tmp_path)
    finally:
        tr.close()


def test_resume_across_teacher_mix_boundary_041_r40_ac10_k506(mixdata, tmp_path):
    want = _three_phases(mixdata, tmp_path / "w", reload=False)
    phases, lrs = want[4], want[3]
    i = phases.index("mix")
    first_mix = i + 1
    assert phases.count("mix") >= 3 and phases.count("target") >= 1
    assert lrs[i - 1] < lrs[i]
    second = next(j for j in range(i + 1, len(lrs)) if lrs[j] > lrs[j - 1])
    assert lrs[second - 1] == pytest.approx(3e-7) and lrs[second] == pytest.approx(lrs[i])
    for k, kw in enumerate(({}, {"after_switch": True}, {"cuts": (first_mix - 1, first_mix, first_mix + 1)}, {"cuts": (second, second + 1)})):
        got = _three_phases(mixdata, tmp_path / f"g{k}", **kw)
        assert got == want, kw


def test_teacher_mix_config_checks_041_r26_r34(tmp_path):
    from uranium import train2

    with pytest.raises(ValueError, match="twice"):
        train2.Stage2Cfg(world=0.5, teacher_sources=["botgen", "botgen"]).check()
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        train2.Stage2Cfg(world=0.5, teacher_share=1.0).check()
    with pytest.raises(ValueError, match="TBD"):
        train2.Stage2Cfg(world=0.5, teacher_sources=["botgen"]).check_mix()
    with pytest.raises(ValueError, match="teacher_sources"):
        train2.Stage2Cfg(world=0.5, teacher_share=0.5).check_mix()
    p = tmp_path / "c.toml"
    p.write_text('[data]\nsources = ["community"]\n[stage2]\nworld = 0.5\nteacher_sources = ["botgen"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not in \\[data\\] sources"):
        train2.load_config(p)
    p.write_text('[data]\nsources = ["botgen"]\n[stage2]\nworld = 0.5\nteacher_sources = ["botgen"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no human source"):
        train2.load_config(p)
    p.write_text('[data]\nsources = ["community", "botgen"]\n[stage2]\nworld = 0.5\nteacher_sources = ["botgen"]\nteacher_share = 0.595\n',
                 encoding="utf-8")
    _, _, _, s2 = train2.load_config(p)
    assert s2.teacher_share == 0.595 and s2.mix_epochs == 7 and s2.teacher_sources == ["botgen"] and s2.race_share == "cp4"
    with pytest.raises(ValueError, match="race_share"):
        train2.Stage2Cfg(world=0.5, race_share="even").check()
    for r in train2.RACE_SHARES:
        assert train2.Stage2Cfg(world=0.5, race_share=r).check().race_share == r


def _fake(h, src, race, steps, fam="fighting_spirit", **meta):
    from types import SimpleNamespace

    m = {"src": src, "enemy_race": race, "map_family": fam, "rep_sha256": h, **meta}
    return SimpleNamespace(key=(h, 0), meta=m, steps=lambda sf, n=steps: n)


def test_teacher_mix_counts_bc_steps_041_r26_l1():
    from uranium import train2

    t = _fake("t", "botgen", "T", 3000, teacher="terran_react")
    assert train2.bc_steps(t, 6) == 1920
    assert train2.bc_steps(_fake("t2", "botgen", "T", 1000, teacher="terran_react"), 6) == 1000
    assert train2.bc_steps(_fake("d", "dagger", "T", 4000, teacher="terran_tp"), 6) == 2400
    assert train2.bc_steps(_fake("h", "ladder", "P", 700), 6) == 700
    assert train2.bc_steps(_fake("x", "ladder", "P", 700, bc_excluded="replay_bug"), 6) == 0
    assert train2.bc_steps(_fake("s", "ladder", "P", 700, bc_short=True), 6) == 0
    items = [t, _fake("u", "botgen", "Z", 3000, fam="other", teacher="terran_react")]
    items += [_fake(f"h{r}{k}", "ladder", r, 100) for r in "TPZ" for k in range(30)]
    items += [_fake("ex", "ladder", "T", 900, bc_excluded="replay_bug"), _fake("far", "ladder", "P", 100, fam="other")]
    out, info = train2.mix_items(items, ["botgen"], 0.5, 3, 6, "natural")
    assert info["teacher_steps"] == 3840 and info["human_steps"] == 9000
    keys = {it.key[0] for it in out}
    assert {"t", "u"} <= keys and "far" not in keys
    assert {k: v["kept_steps"] for k, v in info["strata"].items()} == {"ladder:P": 1300, "ladder:T": 1300, "ladder:Z": 1300}
    assert info["share_got"] == pytest.approx(3840 / (3840 + 3900))


def test_teacher_mix_human_race_ratio_cp4_default_041_r34_k519():
    from uranium import train2

    teacher = [_fake(f"t{k}", "botgen", "P", 3000, teacher="terran_react") for k in range(2)]
    even = teacher + [_fake(f"h{r}{k}", "ladder", r, 100) for r in "TPZ" for k in range(30)]
    _, info = train2.mix_items(even, ["botgen"], 0.5, 3, 6)
    assert info["race_share"] == "cp4"
    assert {k: v["kept_games"] for k, v in info["strata"].items()} == {"ladder:T": 6, "ladder:P": 19, "ladder:Z": 14}
    for r, f in train2.CP4_RACE_SHARE.items():
        assert abs(info["strata"][f"ladder:{r}"]["kept_steps"] - 3840 * f) <= 50
    odd = even + [_fake(f"q{k}", "ladder", "?", 100) for k in range(10)]
    _, q = train2.mix_items(odd, ["botgen"], 0.5, 3, 6)
    frac = 3840 / 10000
    assert q["strata"]["ladder:?"]["kept_steps"] == pytest.approx(frac * 1000, abs=50)
    assert q["strata"]["ladder:T"]["kept_steps"] == pytest.approx(frac * 9000 * train2.CP4_RACE_SHARE["T"], abs=50)
    counts = {"T": 40, "P": 30, "Z": 20}
    two = teacher + [_fake(f"{s}{r}{k}", s, r, 100) for s in ("ladder", "community") for r in "TPZ" for k in range(counts[r])]
    _, nat = train2.mix_items(two, ["botgen"], 0.5, 3, 6, "natural")
    _, uni = train2.mix_items(two, ["botgen"], 0.5, 3, 6, "uniform")
    for s in ("ladder", "community"):
        for got in (nat, uni):
            assert sum(v["kept_steps"] for k, v in got["strata"].items() if k.startswith(s + ":")) == pytest.approx(1920, abs=150)
        n = [nat["strata"][f"{s}:{r}"]["kept_games"] for r in "TPZ"]
        u = [uni["strata"][f"{s}:{r}"]["kept_games"] for r in "TPZ"]
        assert n[0] > n[1] > n[2] and max(u) - min(u) <= 1
    assert info["short"] == {} and nat["short"] == {}
    few = teacher + [_fake(f"s{r}{k}", "ladder", r, 100) for r, c in (("T", 2), ("P", 30), ("Z", 30)) for k in range(c)]
    _, sh = train2.mix_items(few, ["botgen"], 0.5, 3, 6)
    assert sh["short"] == {"ladder:T": round(3840 * train2.CP4_RACE_SHARE["T"] - 200)} and sh["strata"]["ladder:T"]["kept_steps"] == 200
    assert sh["share_got"] == pytest.approx(3840 / (3840 + sh["human_kept_steps"]))


def test_train2_main_mix_from_checks_041_r34(tmp_path, monkeypatch, capsys):
    from uranium import device as dv
    from uranium import train, train2

    p = tmp_path / "c.toml"
    p.write_text('[data]\nsources = ["community", "botgen"]\n[stage2]\nworld = 0.25\nteacher_sources = ["botgen"]\nteacher_share = 0.5\nrace_share = "cp4"\n',
                 encoding="utf-8")
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))

    def reached(*a, **kw):
        raise _Reached

    monkeypatch.setattr(train, "data_folders", reached)
    monkeypatch.setattr(dv, "configure", lambda backend: None)
    src = tmp_path / "cache" / "checkpoints" / "target" / "ckpt-9"
    argv = ["--config", str(p), "--backend", "cpu", "--provisional"]
    assert train2.main(["--run", "target", "--mix-from", str(src), *argv]) == 2
    err = capsys.readouterr().err
    assert "--mix-from" in err and "teacher mix phase its own --run" in err and "--target-from" not in err
    with pytest.raises(SystemExit):
        train2.main(["--run", "mix", "--mix-from", str(src), "--target-from", str(src), *argv])
    with pytest.raises(_Reached):
        train2.main(["--run", "mix", "--mix-from", str(src), *argv])


def test_all_map_phase_refuses_decay_start_041_r3_k507(data):
    tr = make(data, decay_start=1, epochs=2)
    try:
        with pytest.raises(ValueError, match="no decay in the all-map phase"):
            tr.check_schedule(0)
        lrs = []
        while tr.train():
            lrs.append(tr.last["lr"])
        assert len(lrs) >= 4 and lrs[0] == pytest.approx(1.5e-4) and lrs[1:] == [3e-4] * (len(lrs) - 1)
    finally:
        tr.close()
    ok = make(data)
    try:
        ok.check_schedule(0)
    finally:
        ok.close()


def _stage1_ckpt(data, d):
    from uranium import train
    from uranium.model.world import WMConfig

    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=1, seed=5, game_workers=1, label_threads=1, grad_terms_every=0)
    s1 = train.Trainer(cfg, ld.catalog([data]), "cpu", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                       feed_opt={"sources": SOURCES}, provisional=True)
    d.mkdir(parents=True)
    try:
        assert s1.train()
        s1.save(d)
    finally:
        s1.close()
    return d


def make_cell(data, cell, s2=None, sources=("community", "botgen"), **over):
    from uranium import train, train2
    from uranium.model.world import WMConfig

    torch.set_num_threads(1)
    kw = dict(lanes=1, steps=32, segment=16, warmup=2, epochs=0, seed=5, game_workers=2, label_threads=2, grad_terms_every=0)
    kw.update(over)
    s2 = s2 or s2cfg(teacher_sources=["botgen"], teacher_share=0.5, mix_epochs=2)
    return train2.Stage2Trainer(train.TrainCfg(**kw), ld.catalog([data]), "cpu", s2, list(sources), net_sizes=TINY,
                                wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF, feed_opt={"sources": SOURCES}, provisional=True, cell=cell)


def _cell_run(mixdata, s1, total, cut=None, tmp=None):
    tr = make_cell(mixdata, "mix")
    lrs = []
    try:
        tr.init_weights(s1)
        tr.to_cell()
        while tr.step < total:
            assert tr.train()
            lrs.append(tr.last["lr"])
            if tr.step == cut:
                d = tmp / f"cut{cut}"
                d.mkdir(parents=True)
                tr.save(d)
                tr.close()
                tr = make_cell(mixdata, "mix")
                tr.init_weights(s1)
                tr.to_cell()
                tr.load(d)
        return list(tr.counters["loss"]), digest(tr), lrs, tr.epoch
    finally:
        tr.close()


def test_short_cell_mix_from_stage1_flat_lr_no_epoch_cap_041_r37_ac14(mixdata, tmp_path):
    from uranium import train, train2

    s1 = _stage1_ckpt(mixdata, tmp_path / "s1")
    tr = make_cell(mixdata, "mix")
    try:
        with pytest.raises(RuntimeError, match="--init"):
            tr.to_cell()
        tr.init_weights(s1)
        tr.to_cell()
        assert tr.phase == "mix" and tr.lr_scale == 1.0 and tr.epochs_cap == 0 and tr.phase_start == 0
        sf = 6
        want, info = train2.mix_items(tr.all_items, ["botgen"], 0.5, tr.cfg.seed, sf)
        assert {it.key for it in tr.items} == {it.key for it in want} and tr.mix["teacher_share"] == 0.5
        assert {it.meta["src"] for it in tr.items} == {"botgen", "community"}
        with pytest.raises(ValueError, match="041-R37"):
            tr.check_schedule(0)
        tr.check_schedule(tr.per_epoch + 3)
        tr.cfg = dataclasses.replace(tr.cfg, epochs=2)
        with pytest.raises(ValueError, match="epochs 2"):
            tr.check_schedule(tr.per_epoch + 3)
        tr.cfg = dataclasses.replace(tr.cfg, epochs=0)
        assert tr.keep_due_at(tr.half_updates()) is None
        with pytest.raises(RuntimeError, match="never goes on"):
            tr.to_target()
        n = tr.per_epoch + 3
        while tr.step < n:
            assert tr.train()
        assert tr.epoch >= 1 and tr.last["cell"] == "mix" and "epoch_end" not in tr.last
        assert {float(s["step"]) for s in tr.opt.state.values()} == {float(n - tr.counters["skipped"])}
        d = tmp_path / "end"
        d.mkdir()
        tr.save(d)
        meta = json.loads((d / train.STATE).read_text(encoding="utf-8"))
        assert meta["cell"] == "mix" and meta["phase"] == "mix" and meta["lr_scale"] == 1.0 and meta["init_from"]["step"] == 1
    finally:
        tr.close()
    for other in (make_mix(mixdata), make_cell(mixdata, "bc")):
        try:
            with pytest.raises(RuntimeError, match="resume refused"):
                other.load(d)
        finally:
            other.close()
    with pytest.raises(ValueError, match="short cell kind"):
        make_cell(mixdata, "target")


def test_short_cell_resume_same_as_uncut_041_r37_r40_ac14(mixdata, tmp_path):
    s1 = _stage1_ckpt(mixdata, tmp_path / "s1")
    probe = make_cell(mixdata, "mix")
    try:
        probe.init_weights(s1)
        probe.to_cell()
        total = probe.per_epoch + 2
    finally:
        probe.close()
    loss, dig, lrs, epoch = _cell_run(mixdata, s1, total)
    assert epoch >= 1 and len(lrs) == total
    assert lrs[0] == pytest.approx(1.5e-4) and lrs[1:] == [pytest.approx(3e-4)] * (total - 1)
    cut = _cell_run(mixdata, s1, total, cut=total - 3, tmp=tmp_path)
    assert cut[0] == loss and cut[1] == dig and cut[2] == lrs


def test_short_cell_bc_all_map_human_041_r37(mixdata, tmp_path):
    s1 = _stage1_ckpt(mixdata, tmp_path / "s1")
    tr = make_cell(mixdata, "bc")
    try:
        tr.init_weights(s1)
        tr.to_cell()
        assert tr.phase == "all" and tr.mix is None and {it.meta["src"] for it in tr.items} == {"community"} and len(tr.items) == 12
        assert {it.meta["map_family"] for it in tr.items} > set(TARGET)
        n = 2 * tr.per_epoch + 1
        lrs = []
        while tr.step < n:
            assert tr.train()
            lrs.append(tr.last["lr"])
        assert tr.epoch >= 1 and lrs == [pytest.approx(1.5e-4)] + [pytest.approx(3e-4)] * (n - 1)
    finally:
        tr.close()


def test_short_cell_round_needs_round_keys_041_r37(mixdata, tmp_path):
    s1 = _stage1_ckpt(mixdata, tmp_path / "s1")
    tr = make_cell(mixdata, "round")
    try:
        tr.init_weights(s1)
        with pytest.raises(ValueError, match="dagger_shards"):
            tr.to_cell()
    finally:
        tr.close()


def test_train2_main_cell_flags_041_r37(tmp_path, monkeypatch, capsys):
    from uranium import device as dv
    from uranium import train, train2

    p = tmp_path / "c.toml"
    p.write_text('[data]\nsources = ["community", "botgen"]\n[stage2]\nworld = 0.25\nteacher_sources = ["botgen"]\nteacher_share = 0.5\n',
                 encoding="utf-8")
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))

    def reached(*a, **kw):
        raise _Reached

    monkeypatch.setattr(train, "data_folders", reached)
    monkeypatch.setattr(dv, "configure", lambda backend: None)
    src = tmp_path / "s1"
    argv = ["--config", str(p), "--backend", "cpu", "--provisional"]
    with pytest.raises(SystemExit):
        train2.main(["--run", "c", "--target-from", str(src), "--cell", "mix", *argv])
    assert "--cell starts from a stage 1 checkpoint" in capsys.readouterr().err
    assert train2.main(["--run", "c", "--init", str(src), "--cell", "round", *argv]) == 2
    assert "dagger_shards" in capsys.readouterr().err
    with pytest.raises(_Reached):
        train2.main(["--run", "c", "--init", str(src), "--cell", "mix", *argv])


def test_graph_learn_params_keeps_bc_params_without_grad_032_r19():
    from types import SimpleNamespace

    from uranium.model.seggraph import SegmentGraphs

    a, b, c = (torch.nn.Parameter(torch.ones(2)) for _ in range(3))
    a.grad = torch.ones(2)
    g = SimpleNamespace()
    SegmentGraphs.learn_params(g, [a, b, c], [b])
    assert [id(p) for p in g.params] == [id(a), id(b)] and len(g.gbuf) == 2 and g.trainable == [id(a), id(b), id(c)]


@pytest.mark.parametrize("gone", ["world", "teacher_share", "race_share"])
def test_main_run_needs_every_choice_from_its_start_041_r26_r37_r40_k655(tmp_path, monkeypatch, capsys, gone):
    from uranium import device as dv
    from uranium import train, train2

    vals = {"world": "0.25", "teacher_share": "0.5", "race_share": '"cp4"'}
    p = tmp_path / "c.toml"

    def write(keys):
        p.write_text('[data]\nsources = ["community", "botgen"]\n[stage2]\nteacher_sources = ["botgen"]\n' + "".join(f"{k} = {vals[k]}\n" for k in keys),
                     encoding="utf-8")

    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))

    def reached(*a, **kw):
        raise _Reached

    monkeypatch.setattr(train, "data_folders", reached)
    monkeypatch.setattr(dv, "configure", lambda backend: None)
    argv = ["--config", str(p), "--backend", "cpu", "--provisional"]
    write([k for k in vals if k != gone])
    for flag in ("--init", "--target-from", "--mix-from", "--round-from"):
        assert train2.main(["--run", "x", flag, str(tmp_path / "old" / "ckpt-1"), *argv]) == 2
        err = capsys.readouterr().err
        assert f"[stage2] {gone} not written" in err and "cannot change after the all-map phase" in err
    with pytest.raises(ValueError, match="TBD") if gone == "world" else pytest.raises(_Reached):
        train2.main(["--run", "x", "--init", str(tmp_path / "old" / "ckpt-1"), "--cell", "bc", *argv])
    write(vals)
    with pytest.raises(_Reached):
        train2.main(["--run", "x", "--init", str(tmp_path / "old" / "ckpt-1"), *argv])


def _sized(data, hidden, s2=None, **net):
    from uranium import train, train2
    from uranium.model.world import WMConfig

    torch.set_num_threads(1)
    sizes = {**TINY, "heads": {**TINY["heads"], "imagine_hidden": hidden}, **net}
    cfg = train.TrainCfg(lanes=2, steps=32, segment=16, warmup=2, epochs=1, seed=5, game_workers=2, label_threads=2, grad_terms_every=0)
    return train2.Stage2Trainer(cfg, ld.catalog([data]), "cpu", s2 or s2cfg(), ["test"], net_sizes=sizes, wm_cfg=WMConfig(action=16, sample=16),
                                belief_kw=BELIEF, feed_opt={"sources": SOURCES}, provisional=True)


def test_init_starts_only_a_resized_imagine_head_new_041_r35_r33_k655(data, tmp_path, capsys):
    from safetensors.torch import load_file, save_file

    from uranium import train
    from uranium.model.heads import ImagineHead

    d = _stage1_ckpt(data, tmp_path / "s1")
    saved = load_file(str(d / train.MODEL))
    same = _sized(data, [32])
    try:
        same.init_weights(d)
        assert all(torch.equal(v, saved[k]) for k, v in same.model.state_dict().items())
        assert "new_imagine_head" not in same.init_from and "imagine head" not in capsys.readouterr().err
    finally:
        same.close()
    tr = _sized(data, [48, 48])
    try:
        params = {k: id(p) for k, p in tr.model.named_parameters()}
        rng = torch.get_rng_state()
        tr.init_weights(d)
        assert torch.equal(torch.get_rng_state(), rng)
        assert "imagine head [32] in the checkpoint, [48, 48] in this config: started new from seed 5" in capsys.readouterr().err
        assert tr.init_from["new_imagine_head"] == {"from": [32], "to": [48, 48], "seed": 5}
        torch.manual_seed(5)
        head = ImagineHead(tr.model.net.cfg, tr.model.net.table).state_dict()
        got = tr.model.state_dict()
        assert {k for k in got if k.startswith("net.imagine.")} == {f"net.imagine.{k}" for k in head}
        assert all(torch.equal(got[f"net.imagine.{k}"], v) for k, v in head.items())
        assert all(torch.equal(v, saved[k]) for k, v in got.items() if not k.startswith("net.imagine."))
        assert params == {k: id(p) for k, p in tr.model.named_parameters()}
        assert tr.train() and not tr.last["skipped"]
        assert any(not torch.equal(v, head[k]) for k, v in tr.model.net.imagine.state_dict().items())
        d2 = tmp_path / "s2"
        d2.mkdir()
        tr.save(d2)
        want = digest(tr)
    finally:
        tr.close()
    again = _sized(data, [48, 48])
    try:
        again.load(d2)
        assert digest(again) == want
    finally:
        again.close()
    other = _sized(data, [32])
    try:
        with pytest.raises(RuntimeError, match="041-R40|041-R33"):
            other.load(d2)
    finally:
        other.close()
    for net in ({"critic": {"hidden": 48, "layers": 1}}, {"world": {"hidden": 32, "recon_hidden": 32}}):
        bad = _sized(data, [48, 48], **net)
        try:
            with pytest.raises(RuntimeError, match="model settings differ"):
                bad.init_weights(d)
        finally:
            bad.close()
    for name, change in (("missing", lambda s: s.pop(next(k for k in s if k.startswith("net.value.")))),
                         ("extra", lambda s: s.update(stray=torch.zeros(1)))):
        broken = dict(saved)
        change(broken)
        b = tmp_path / name
        b.mkdir()
        (b / train.STATE).write_bytes((d / train.STATE).read_bytes())
        (b / train.OPTIM).write_bytes((d / train.OPTIM).read_bytes())
        save_file(broken, str(b / train.MODEL))
        tr = _sized(data, [48, 48])
        try:
            with pytest.raises(RuntimeError, match="net.value|stray"):
                tr.init_weights(b)
        finally:
            tr.close()


def test_init_resizes_only_an_untrained_imagine_head_032_r28(data, tmp_path):
    from safetensors.torch import load_file, save_file

    from uranium import train, train2

    d = _stage1_ckpt(data, tmp_path / "s1")
    meta = json.loads((d / train.STATE).read_text(encoding="utf-8"))
    state = load_file(str(d / train.OPTIM))
    name = "net.imagine.type_out.bias"
    assert name in {n for g in meta["optimizer_groups"] for n in g["params"]} and not any(k.startswith("net.imagine.") for k in state)
    train2.check_untrained_imagine_head(d, meta)
    save_file({**state, f"{name}.exp_avg": torch.zeros(3)}, str(d / train.OPTIM))
    tr = _sized(data, [48, 48])
    try:
        before = {k: v.clone() for k, v in tr.model.state_dict().items()}
        with pytest.raises(RuntimeError, match="imagine head was trained"):
            tr.init_weights(d)
        assert all(torch.equal(v, before[k]) for k, v in tr.model.state_dict().items())
    finally:
        tr.close()
    same = _sized(data, [32])
    try:
        same.init_weights(d)
    finally:
        same.close()
    (d / train.OPTIM).unlink()
    with pytest.raises(RuntimeError, match="cannot tell"):
        train2.check_untrained_imagine_head(d, meta)
    save_file(state, str(d / train.OPTIM))
    with pytest.raises(RuntimeError, match="cannot tell"):
        train2.check_untrained_imagine_head(d, {**meta, "optimizer_groups": []})


def test_rollout_loss_off_leaves_fingerprint_and_meta_041_r35_r40_k655(data):
    from uranium import train2

    off, cut = s2cfg(), s2cfg(imagine_rollout="cut")
    assert off.imagine_rollout == "off" and "imagine_rollout" not in train2.stage2_record(off)
    assert train2.stage2_record(cut) == {**train2.stage2_record(off), "imagine_rollout": "cut"}
    assert train2.stage2_fingerprint("b", off, ["a"]) != train2.stage2_fingerprint("b", cut, ["a"])
    with pytest.raises(ValueError, match="imagine_rollout"):
        s2cfg(imagine_rollout="on").check()


def test_rollout_loss_same_as_compare_program_041_r35_k655(data):
    from uranium import imagine_cmp as ic
    from uranium.model import stage2
    from uranium.model.stage1 import LossWeights

    tr = make(data, s2=s2cfg(imagine_rollout="cut"))
    kept = {}
    finish = tr._finish_window

    def spy(win, main, raw):
        kept["cw"] = ic.cmp_window(main, tr.device)
        return finish(win, main, raw)

    tr._finish_window = spy
    try:
        seen = []
        for _ in range(3):
            win = tr._window()
            inner, cw = win.extra, kept["cw"]

            def both(model, s0, s1, obs, enc, gr, u, wm_out=None):
                loss, parts, terms = inner(model, s0, s1, obs, enc, gr, u, wm_out)
                got = ic.head_states(cw, model.net, s0, s1, obs, gr, wm_out, True)
                if got is not None:
                    lab, cell, tm, states, _ = got
                    per = []
                    for s, w in states.values():
                        t, loc = ic.head_nll(model.net.imagine, s, tm, lab, cell)
                        per.append((((t + loc) * w).sum() / cw.bc_count.clamp_min(1.0)).detach())
                    seen.append((float(parts["imagine"]), float(per[0] + torch.stack(per[1:]).mean()), float(parts["imagine.rollout"]), len(per)))
                return loss, parts, terms

            win.extra = both
            _window_loss(tr, win, LossWeights(0.0, 0.0, 0.0), False)
        assert len(seen) >= 3 and all(n == tr.model.wm.cfg.rollout for *_, n in seen) and any(r > 0 for _, _, r, _ in seen)
        assert all(a == pytest.approx(b, rel=1e-6) for a, b, _, _ in seen)
    finally:
        tr.close()
    assert ic.rollout_rows is stage2.rollout_rows


def test_rollout_loss_cut_reaches_only_the_imagine_head_041_r35_k655(data):
    out = {}
    for mode in ("off", "cut"):
        tr = make(data, s2=s2cfg(imagine_rollout=mode))
        try:
            loss, parts = _window_loss(tr, tr._window(), tr.weights)
            loss.backward()
            out[mode] = (float(loss.detach()), {k: float(v) for k, v in parts.items() if v.numel() == 1}, _grads(tr.model))
            assert tr.train()
            if mode == "off":
                assert "imagine_rollout" not in tr.last
            else:
                assert math.isfinite(tr.last["imagine_rollout"]) and tr.last["imagine_rollout"] > 0
        finally:
            tr.close()
    (la, pa, ga), (lb, pb, gb) = out["off"], out["cut"]
    assert "imagine.rollout" not in pa and pb["imagine.rollout"] > 0
    assert pb["imagine"] == pytest.approx(pa["imagine"] + pb["imagine.rollout"], rel=1e-6) and lb == pytest.approx(la + pb["imagine.rollout"], rel=1e-6)
    assert ga.keys() == gb.keys()
    differ = {k for k in ga if not torch.equal(ga[k], gb[k])}
    assert differ and all(k.startswith("net.imagine.") for k in differ)


def test_rollout_loss_graph_modes_and_resume_041_r35_r40_032_r19_k655(data, monkeypatch, tmp_path):
    from uranium.model import stage1

    s2 = s2cfg(imagine_rollout="cut")
    off = _graph_run(data, monkeypatch, "off", 3, s2=s2)
    man = _graph_run(data, monkeypatch, "manual", 3, s2=s2)
    assert man[0] == pytest.approx(off[0], rel=1e-6) and man[4]["imagine"] == pytest.approx(off[4]["imagine"], rel=1e-6)
    monkeypatch.setenv(stage1.TRAIN_GRAPH, "manual")
    tr = make(data, s2=s2)
    try:
        assert tr.train()
        d = tmp_path / "cut"
        d.mkdir()
        tr.save(d)
    finally:
        tr.close()
    plain = make(data)
    try:
        with pytest.raises(RuntimeError, match="041-R40"):
            plain.load(d)
    finally:
        plain.close()
    tr = make(data, s2=s2)
    try:
        tr.load(d)
        while tr.step < 3:
            assert tr.train()
        assert (list(tr.counters["loss"]), digest(tr)) == (man[0], man[2])
    finally:
        tr.close()


def test_main_run_configs_lack_only_undecided_choices_041_r2_r37_r40_k647_k655(tmp_path):
    import tomllib
    from pathlib import Path

    from uranium import train2

    folder = Path(__file__).resolve().parents[2] / "config" / "stage2"
    filled = {}
    for name in ("main", "round1"):
        text = (folder / f"{name}.toml").read_text(encoding="utf-8")
        with pytest.raises(ValueError, match="world, teacher_share, race_share not written"):
            train2.check_choices(folder / f"{name}.toml")
        assert list(tomllib.loads(text))[-1] == "stage2"
        p = tmp_path / f"{name}.toml"
        p.write_text(text + 'world = 1.0\nteacher_share = 0.5\nrace_share = "cp4"\n', encoding="utf-8")
        train2.check_choices(p)
        cfg, data, net, s2 = train2.load_config(p)
        assert (cfg.g_grad_cut, cfg.mem_grad_clip, cfg.belief_mix) == (16, 0.001, 0.5)
        assert net == {"core": {"gru_norm": True, "gru_form": "dreamer", "inp_norm": True}} and s2.teacher_sources == ["botgen"]
        filled[name] = (cfg, net, train2.stage2_fingerprint("b", s2, data.sources), s2)
    assert filled["main"][:3] == filled["round1"][:3]
    with pytest.raises(ValueError, match="round_share"):
        filled["round1"][3].check_round()
