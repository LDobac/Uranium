import json
import math

import pytest

from test_train_stage1 import BELIEF, SOURCES, TINY
from test_train_stage2 import _host_runs, data  # noqa: F401
from uranium import ckpt
from uranium.shard import loader as ld
from uranium.shard import split

pytestmark = pytest.mark.cpp

torch = pytest.importorskip("torch")


def tcfg(**over):
    from uranium import train

    kw = dict(lanes=2, steps=32, segment=16, warmup=2, epochs=1, seed=5, game_workers=2, label_threads=2, grad_terms_every=0)
    kw.update(over)
    return train.TrainCfg(**kw)


def make(data, mode="train", cc=None, **over):
    from uranium import imagine_cmp as ic
    from uranium.model.world import WMConfig

    torch.set_num_threads(1)
    return ic.CompareTrainer(tcfg(**over), ld.catalog([data]), "cpu", cc or ic.CompareCfg(), ["test"], mode, net_sizes=TINY,
                             wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF, feed_opt={"sources": SOURCES}, provisional=True)


@pytest.fixture(scope="module")
def stage1(data, tmp_path_factory):
    from uranium import train
    from uranium.model.world import WMConfig

    d = tmp_path_factory.mktemp("cmp_s1")
    s1 = train.Trainer(tcfg(), ld.catalog([data]), "cpu", net_sizes=TINY, wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                       feed_opt={"sources": SOURCES}, provisional=True)
    try:
        assert s1.train()
        s1.save(d)
    finally:
        s1.close()
    return d


def digest(tr) -> str:
    return ckpt.digest({"model": tr.model.state_dict(), "opt": tr.opt.state_dict(), "lanes": list(tr.state)})


def trunk(tr) -> dict:
    return {k: v.detach().clone() for k, v in tr.model.state_dict().items() if not k.startswith("cmp.")}


def test_candidate_head_sizes_041_r35_k207_k529():
    from uranium import imagine_cmp as ic
    from uranium.model.config import new_net_config
    from uranium.model.heads import ActionTable, ImagineHead, table_columns

    cfg = new_net_config()
    assert cfg.state_width() == 5120
    table = ActionTable(table_columns())
    want = {ic.BASE: 6.5e6, ic.SMALL: 2.7e6, ic.LARGE: 15.0e6, ic.ROLLOUT: 6.5e6}
    assert set(ic.HEADS) == set(want)
    for name, hidden in ic.HEADS.items():
        h = ImagineHead(cfg, table, hidden)
        n = sum(p.numel() for p in h.parameters())
        assert abs(n - want[name]) / want[name] < 0.03, (name, n)
        assert h.type_out.out_features + h.loc_out.out_features == 166


def test_optimizer_eps_from_train_config_041_r3(data):
    for over, want in (({}, 1e-8), ({"adam_eps": 1e-6}, 1e-6)):
        tr = make(data, **over)
        try:
            assert tr.opt.param_groups and all(g["eps"] == want for g in tr.opt.param_groups)
        finally:
            tr.close()


def test_trunk_frozen_heads_learn_041_r35_k279_k529(data, stage1):
    from uranium import imagine_cmp as ic

    tr = make(data)
    try:
        tr.init_weights(stage1)
        h = tr.heads
        same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))  # noqa: E731
        assert same(h[ic.BASE], h[ic.ROLLOUT]) and set(h) == set(ic.HEADS)
        assert all(not p.requires_grad for n, p in tr.model.named_parameters() if not n.startswith("cmp."))
        assert {id(p) for p in tr.params} == {id(p) for p in h.parameters()}
        assert not tr.cfg.keep_half and all(tr.keep_due_at(k * tr.half_updates()) is None for k in range(1, 5))
        before = trunk(tr)
        heads0 = {k: [p.detach().clone() for p in m.parameters()] for k, m in h.items()}
        seen = set()
        for _ in range(3):
            assert tr.train()
            seen |= set(tr.last["loss"])
        after = trunk(tr)
        assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
        for k, m in h.items():
            assert any(not torch.equal(a, b) for a, b in zip(heads0[k], m.parameters())), k
        assert not same(h[ic.BASE], h[ic.ROLLOUT])
        assert seen == set(ic.HEADS)
    finally:
        tr.close()


def test_any_head_bad_norm_skips_update_041_r3_041_ac13_k545(data, stage1, monkeypatch):
    from uranium import imagine_cmp as ic

    tr = make(data)
    try:
        tr.init_weights(stage1)
        assert tr.train() and not tr.last["skipped"]
        snap = lambda: ckpt.digest({"model": tr.model.state_dict(), "opt": tr.opt.state_dict()})  # noqa: E731
        before, step = snap(), tr.step
        bad = next(iter(tr.heads[ic.ROLLOUT].parameters()))
        clip = torch.nn.utils.clip_grad_norm_
        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda ps, *a, **k: clip(ps, *a, **k) * (float("nan") if ps[0] is bad else 1.0))
        assert tr.train()
        norms = tr.last["grad_norm"]
        assert tr.last["skipped"] and tr.step == step + 1 and set(norms) == set(ic.HEADS) and snap() == before
        assert math.isnan(norms[ic.ROLLOUT]) and all(math.isfinite(v) for k, v in norms.items() if k != ic.ROLLOUT)
        assert tr.counters["skipped"] == 1 and tr.counters["skipped_norm"] == 1
        monkeypatch.undo()
        assert tr.train() and not tr.last["skipped"] and snap() != before
    finally:
        tr.close()


def test_rollout_rows_041_r35_k278():
    from uranium import imagine_cmp as ic

    live = torch.tensor([[True, True, True, False], [True, True, True, True]])
    lane = torch.tensor([0, 0, 1, 1, 0])
    i = torch.tensor([0, 2, 3, 1, 3])
    pc, ok = ic.rollout_rows(lane, i, 2, live)
    assert pc.tolist() == [0, 1, 2, 0, 2]
    assert ok.tolist() == [False, True, True, True, True]
    pc, ok = ic.rollout_rows(lane, i, 4, live)
    assert pc.tolist() == [0, 0, 0, 0, 0]
    assert ok.tolist() == [False, False, True, False, True]


def test_rollout_states_are_the_world_model_rollout_041_r35_k278(data, stage1, monkeypatch):
    from uranium import imagine_cmp as ic

    seen = []
    real = ic.head_states

    def spy(cw, net, s0, s1, obs, gr, wm_out, rollout):
        out = real(cw, net, s0, s1, obs, gr, wm_out, rollout)
        if out is not None:
            seen.append((sorted(out[3]), sorted(wm_out["g"])))
        return out

    monkeypatch.setattr(ic, "head_states", spy)
    tr = make(data)
    try:
        tr.init_weights(stage1)
        assert tr.train()
        k = tr.model.wm.cfg.rollout
    finally:
        tr.close()
    rolled = [f"r{j}" for j in range(2, k + 1)]
    assert seen and all(keys == sorted([ic.REAL] + rolled) and g == sorted(rolled) for keys, g in seen)


def _run(data, mode, tmp_path, cuts, limit=None, init=None):
    tr = make(data, mode)
    n = 0
    try:
        if mode == "train":
            tr.init_weights(init)
        else:
            tr.init_trained(init)
        while limit is None or tr.step < limit:
            if not tr.train():
                break
            n += 1
            if n in cuts:
                d = tmp_path / f"{mode}_{n}"
                d.mkdir(parents=True)
                tr.save(d)
                tr.close()
                tr = make(data, mode)
                tr.load(d)
        return list(tr.counters["loss"]), digest(tr), json.loads(json.dumps(tr.counters["eval"]))
    finally:
        tr.close()


def test_train_and_eval_resume_same_041_r40_k529(data, stage1, tmp_path):
    from uranium import imagine_cmp as ic
    from uranium import train

    want = _run(data, "train", tmp_path / "a", (), 4, stage1)
    got = _run(data, "train", tmp_path / "b", (2,), 4, stage1)
    assert got == want
    tr = make(data)
    d = tmp_path / "trained"
    d.mkdir()
    try:
        tr.init_weights(stage1)
        for _ in range(4):
            assert tr.train()
        tr.save(d)
    finally:
        tr.close()
    meta = json.loads((d / train.STATE).read_text(encoding="utf-8"))
    assert meta["stage"] == "imagine-compare" and meta["mode"] == "train" and meta["init_from"]["step"] == 1
    e_want = _run(data, "eval", tmp_path / "c", (), None, d)
    e_got = _run(data, "eval", tmp_path / "e", (1, 3), None, d)
    assert e_got == e_want
    ev = e_want[2]
    assert ev and set(ev) <= {split.unit_of(it.meta) for it in ld.catalog([data])}
    assert all(set(v) == set(ic.HEADS) for v in ev.values())
    assert all(sum(v[name]["real"][2] for v in ev.values()) > 0 for name in ic.HEADS)
    t = ic.nll_table({"counters": {"eval": ev}, "heads": {}, "step": 0}, 50, 0)
    assert t["noise"]["units"] == len(ev) and all(len(r["vs_base_ci"]) == 2 for r in t["rows"].values())


def test_eval_leaves_heads_unchanged_and_refusals(data, stage1, tmp_path):
    from uranium import imagine_cmp as ic
    from uranium import train

    tr = make(data)
    d = tmp_path / "trained"
    d.mkdir()
    try:
        with pytest.raises(RuntimeError, match="resume refused|stage"):
            tr.load(stage1)
        tr.init_weights(stage1)
        assert tr.train()
        tr.save(d)
        with pytest.raises(RuntimeError, match="stage 1"):
            tr.init_weights(d)
    finally:
        tr.close()
    ev = make(data, "eval")
    try:
        with pytest.raises(RuntimeError, match="--from"):
            ev.init_trained(stage1)
        ev.init_trained(d)
        w0 = {k: v.clone() for k, v in ev.model.state_dict().items()}
        assert ev.train()
        assert all(torch.equal(w0[k], v) for k, v in ev.model.state_dict().items())
        with pytest.raises(RuntimeError, match="resume refused|resume takes"):
            ev.load(d)
    finally:
        ev.close()
    other = make(data, "eval", cc=ic.CompareCfg(seed=2))
    try:
        with pytest.raises(RuntimeError, match="compare"):
            other.init_trained(d)
    finally:
        other.close()
    assert json.loads((d / train.STATE).read_text(encoding="utf-8"))["heads"][ic.LARGE] > 0


def _meta(nll: dict, rolled: dict | None = None, spread: dict | None = None, games: int = 20) -> dict:
    from uranium import imagine_cmp as ic

    spread = spread or {}
    ev = {}
    for g in range(games):
        sign = 1.0 if g % 2 == 0 else -1.0
        per = {}
        for name in ic.HEADS:
            v = nll[name] + sign * spread.get(name, 0.0)
            per[name] = {"real": [v * 10.0, 2.0 * 10.0, 10.0]}
            if rolled is not None:
                per[name]["r2"] = [rolled[name] * 4.0, 4.0, 4.0]
                per[name]["r3"] = [rolled[name] * 2.0, 2.0, 2.0]
        ev[f"{g:064x}"] = per
    return {"counters": {"eval": ev}, "heads": {k: 1 for k in ic.HEADS}, "step": 7, "init_from": None, "sources": ["test"]}


def test_judgment_table_paired_game_bootstrap_041_r35_k529():
    from uranium import imagine_cmp as ic

    base = {ic.BASE: 2.00, ic.SMALL: 2.05, ic.LARGE: 1.98, ic.ROLLOUT: 2.005}
    t = ic.nll_table(_meta(base, {k: v + 0.5 for k, v in base.items()} | {ic.ROLLOUT: 2.3}, {ic.ROLLOUT: 0.05}))
    assert t["noise"]["units"] == 20 and t["noise"]["n_boot"] == 500 and "K529" in t["noise"]["rule"]
    assert t["size_verdict"] == "15.0M"
    assert t["rows"][ic.LARGE]["vs_base"] == pytest.approx(-0.02) and t["rows"][ic.LARGE]["vs_base_ci"] == pytest.approx([-0.02, -0.02])
    assert t["rows"][ic.BASE]["by_state"]["real"]["loc"] == pytest.approx(2.0) and t["rows"][ic.BASE]["type"] == pytest.approx(2.0)
    assert t["rows"][ic.BASE]["rolled_type"] == pytest.approx(2.5)
    lo, hi = t["rows"][ic.ROLLOUT]["vs_base_ci"]
    assert lo < 0 < hi and t["rollout"]["real_beyond_noise"] is False and t["rollout"]["rolled_beyond_noise"] is True
    assert t["rollout"]["rolled_vs_base"] == pytest.approx(-0.2)
    t2 = ic.nll_table(_meta(base | {ic.LARGE: 1.995}, spread={ic.LARGE: 0.05}))
    assert t2["size_verdict"] == "6.5M" and t2["rows"][ic.BASE]["rolled_type"] is None
    t3 = ic.nll_table(_meta(base | {ic.LARGE: 2.2}))
    assert t3["size_verdict"] == "6.5M"
    for over, spread, want in (({ic.SMALL: 1.97}, {}, "2.7M"), ({ic.SMALL: 1.995, ic.LARGE: 2.1}, {ic.SMALL: 0.05}, "6.5M"),
                               ({ic.SMALL: 1.97, ic.LARGE: 1.96}, {}, "15.0M"), ({ic.SMALL: 1.95, ic.LARGE: 1.96}, {}, "2.7M"),
                               ({ic.SMALL: 2.1, ic.LARGE: 2.1}, {}, "6.5M"),
                               ({ic.SMALL: 1.99, ic.LARGE: 2.1}, {ic.BASE: 0.05, ic.SMALL: 0.05}, "2.7M"),
                               ({ic.SMALL: 1.99, ic.LARGE: 2.1}, {ic.BASE: 0.05}, "6.5M")):
        assert ic.nll_table(_meta(base | over, spread=spread))["size_verdict"] == want, (over, spread)
    md = ic.markdown(t)
    assert "15.0M" in md and "K529" in md and "seed 2" not in md and md.count("\n|") >= 5
    empty = _meta(base)
    for per in empty["counters"]["eval"].values():
        per[ic.BASE]["real"][2] = 0.0
    with pytest.raises(ValueError, match="no BC label"):
        ic.nll_table(empty)
    with pytest.raises(ValueError, match="per-game"):
        ic.nll_table({"counters": {"eval": {ic.BASE: {"real": [1.0, 1.0, 1.0]}}}, "step": 0})


def test_config_and_cell_length_041_r37(tmp_path):
    from uranium import imagine_cmp as ic

    p = tmp_path / "c.toml"
    p.write_text('[train]\nlanes = 4\nsteps = 1024\n[data]\nsources = ["community"]\n[compare]\nseed = 3\nwarmup = 7\n', encoding="utf-8")
    cfg, data, _, cc = ic.load_config(p)
    assert ic.cell_updates(cfg) == 2442 and data.sources == ["community"] and cc.seeds() == dict.fromkeys(ic.HEADS, 3) and cc.warmup == 7
    p.write_text('[compare]\nimagine = {type = 1.0}\n[data]\nsources = ["community"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="imagine"):
        ic.load_config(p)
    p.write_text('[other]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown tables"):
        ic.load_config(p)


def test_cell_warmup_is_five_percent_of_the_cell_041_r37():
    from uranium import imagine_cmp as ic

    assert ic.cell_warmup(ic.CompareCfg(), 2442) == (123, 123)
    assert ic.cell_warmup(ic.CompareCfg(), 2000) == (100, 100)
    assert ic.cell_warmup(ic.CompareCfg(), 1) == (1, 1)
    assert ic.cell_warmup(ic.CompareCfg(warmup=50), 2442) == (50, 123)


def test_compare_host_feed_same_as_device_buffer_041_r16(data, stage1, tmp_path, monkeypatch):
    off, on = _host_runs(lambda: make(data), monkeypatch, 3, lambda tr: tr.init_weights(stage1))
    assert on == off
    d = tmp_path / "trained"
    d.mkdir()
    tr = make(data)
    try:
        tr.init_weights(stage1)
        assert tr.train()
        tr.save(d)
    finally:
        tr.close()
    off, on = _host_runs(lambda: make(data, "eval"), monkeypatch, 3, lambda tr: tr.init_trained(d))
    assert on == off and '"eval"' in on[0]


class _Built(Exception):
    pass


def _cell_cfg(tmp_path, monkeypatch, toml: str, total=None, units=None, kws=None):
    from types import SimpleNamespace

    from uranium import device as dv
    from uranium import imagine_cmp as ic
    from uranium.storage import stop

    p = tmp_path / "c.toml"
    p.write_text(toml, encoding="utf-8")
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(ic, "_items", lambda *a: ([], units))
    monkeypatch.setattr(ic.train, "map_pre_of", lambda: None)
    monkeypatch.setattr(stop, "install_stop_handler", lambda *a: None)
    monkeypatch.setattr(dv, "configure", lambda backend: None)
    seen = []

    def built(cfg, *a, **kw):
        seen.append(cfg)
        if kws is not None:
            kws.append(kw)
        raise _Built

    monkeypatch.setattr(ic, "CompareTrainer", built)
    a = SimpleNamespace(backend="cpu", config=p, bins=None, provisional=True, total=total, data_root=tmp_path / "shared")
    with pytest.raises(_Built):
        ic._run(a, "train")
    return seen[0]


def test_compare_train_passes_the_map_start_check_031(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from uranium import device as dv
    from uranium import imagine_cmp as ic
    from uranium.storage import session, stop

    p = tmp_path / "c.toml"
    p.write_text('[train]\nlanes = 4\nsteps = 1024\nwarmup = 1000\n[data]\nsources = ["community"]\n', encoding="utf-8")
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(ic, "_items", lambda *a: ([], None))
    monkeypatch.setattr(ic.train, "map_pre_of", lambda: None)
    monkeypatch.setattr(ic.train, "missing_precompute", lambda items, pre_of: ic.train.MissingMaps(1, "no maps", ["map 1"]))
    monkeypatch.setattr(stop, "install_stop_handler", lambda *a: None)
    monkeypatch.setattr(dv, "configure", lambda backend: None)
    monkeypatch.setattr(ic, "CompareTrainer", lambda *a, **kw: SimpleNamespace(
        init_weights=lambda d: None, init_trained=lambda d: None, train=lambda: True, close=lambda: None, kernels={}, bins=SimpleNamespace(source="x")))
    got = {}

    class Session:
        def __init__(self, *a, start_check, **kw):
            self.check = start_check

        def train(self, tr):
            got[mode] = self.check and self.check(True)
            return 0

    monkeypatch.setattr(session, "TrainSession", Session)
    for mode in ("train", "eval"):
        a = SimpleNamespace(backend="cpu", config=p, bins=None, provisional=True, total=None, data_root=tmp_path / "shared", run="r", init=None,
                            take_over=False, log=None, **{"from": None})
        assert ic._run(a, mode) == 0
    assert "no maps: map 1" in got["train"] and got["eval"] is None


def test_compare_run_applies_cell_warmup_and_warns_041_r37(tmp_path, monkeypatch, capsys):
    base = '[train]\nlanes = 4\nsteps = 1024\nwarmup = 1000\n[data]\nsources = ["community"]\n'
    assert _cell_cfg(tmp_path, monkeypatch, base).warmup == 123
    assert "WARNING" not in capsys.readouterr().err
    assert _cell_cfg(tmp_path, monkeypatch, base, total=200).warmup == 10
    assert "WARNING" not in capsys.readouterr().err
    assert _cell_cfg(tmp_path, monkeypatch, base + "[compare]\nwarmup = 50\n").warmup == 50
    err = capsys.readouterr().err
    assert "WARNING: [compare] warmup 50" in err and "123" in err


def test_eval_has_no_belief_mix_041_r35_r36(data, stage1, tmp_path):
    calls = []

    def spy(tr):
        inner = tr.model.belief.sample

        def counted(*a, **k):
            calls.append(tr.mode)
            return inner(*a, **k)

        tr.model.belief.sample = counted

    tr = make(data, "eval", belief_mix=0.5)
    try:
        assert tr.cfg.belief_mix == 0.0 and tr.weights.mix == 0.0
        spy(tr)
        assert tr.train()
    finally:
        tr.close()
    tr = make(data, belief_mix=1.0)
    try:
        assert tr.weights.mix == 1.0
        tr.init_weights(_with_mix(stage1, tmp_path, 1.0))
        spy(tr)
        assert tr.train()
    finally:
        tr.close()
    assert "eval" not in calls and "train" in calls


def _with_mix(src, tmp_path, mix):
    import shutil

    from uranium import train

    d = tmp_path / f"s1_mix{mix}"
    shutil.copytree(src, d)
    meta = json.loads((d / train.STATE).read_text(encoding="utf-8"))
    meta["train"]["belief_mix"] = mix
    (d / train.STATE).write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
    return d


def test_init_weights_takes_stage1_belief_mix_041_r36_k518(data, stage1, tmp_path):
    tr = make(data, belief_mix=0.5)
    try:
        with pytest.raises(RuntimeError, match="041-R36"):
            tr.init_weights(stage1)
        tr.init_weights(_with_mix(stage1, tmp_path, 0.5))
        assert tr.init_from["step"] == 1
    finally:
        tr.close()
    tr = make(data)
    try:
        with pytest.raises(RuntimeError, match="belief_mix = 0.5"):
            tr.init_weights(_with_mix(stage1, tmp_path / "b", 0.5))
    finally:
        tr.close()


def test_compare_run_passes_subset_digest_k203(tmp_path, monkeypatch):
    from uranium import train

    base = '[train]\nlanes = 4\nsteps = 1024\n[data]\nsources = ["community"]\n'
    kws = []
    _cell_cfg(tmp_path, monkeypatch, base, units=frozenset({"u2", "u1"}), kws=kws)
    assert kws[0]["subset"] == train.subset_digest(frozenset({"u1", "u2"})) != ""
    _cell_cfg(tmp_path, monkeypatch, base, kws=kws)
    assert kws[1]["subset"] == "" == kws[1]["exclude"]


def test_compare_run_uses_exclude_list_041_r40(tmp_path, monkeypatch, capsys):
    from uranium import maps, train
    from uranium.shard.hashlist import write_hash_list

    (tmp_path / "shared").mkdir()
    write_hash_list(tmp_path / "shared" / "gone.txt", ["a" * 64])
    monkeypatch.setenv(maps.MAPS_DIR_KEY, str(tmp_path))
    kws = []
    _cell_cfg(tmp_path, monkeypatch, '[train]\nlanes = 4\nsteps = 1024\n[data]\nsources = ["community"]\nexclude = "gone.txt"\n', kws=kws)
    assert kws[0]["exclude"] == train.subset_digest(frozenset(["a" * 64])) and "exclude gone.txt: 0 games" in capsys.readouterr().err
