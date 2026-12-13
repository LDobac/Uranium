import hashlib
import json
import math
import shutil
import tomllib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from uranium.diag import compare as cmp

ROOT = Path(__file__).resolve().parents[2]
CELLS = ROOT / cmp.CELLS
VAL_TAG = cmp.GATE_VAL_LIST + "0" * 64

EXPECTED_CHANGES = {
    "base_s1": set(),
    "base_s2": set(),
    "enc4x512": {"net.entity.d_model", "net.entity.heads", "net.entity.ffn", "train.segment"},
    "enc6x512": {"net.entity.d_model", "net.entity.heads", "net.entity.ffn", "net.entity.layers", "train.segment"},
    "belief_s": {"net.belief.size"},
    "belief_l": {"net.belief.size"},
    "belief_prepend": {"net.belief.cond"},
    "belief_cross5": {"net.belief.cond"},
    "w_belief05": {"train.belief"},
    "w_belief2": {"train.belief"},
    "w_recon01": {"train.recon"},
    "w_recon1": {"train.recon"},
    "mix50": {"train.belief_mix"},
    "mix25": {"train.belief_mix"},
}


def test_compare_cell_configs_k203_k261_k323_k495_k497():
    from uranium import train
    from uranium.kernels.attention import HEAD_DIM
    from uranium.model.config import InputDims, new_net_config

    plan = cmp.load_plan(CELLS)
    assert {c.name for c in plan.cells} == set(EXPECTED_CHANGES)
    out = cmp.check_plan(plan, ROOT)
    assert {k: v["problems"] for k, v in out.items() if v["problems"]} == {}
    assert {k: set(v["changes"]) for k, v in out.items()} == EXPECTED_CHANGES
    assert out["base_s2"]["changes"] == {} and out["w_belief05"]["changes"]["train.belief"] == [1.0, 0.5]
    assert out["w_belief2"]["changes"]["train.belief"] == [1.0, 2.0]
    assert out["w_recon01"]["changes"]["train.recon"] == [0.5, 0.1] and out["w_recon1"]["changes"]["train.recon"] == [0.5, 1.0]
    assert out["mix50"]["changes"]["train.belief_mix"] == [0.0, 0.5] and out["mix25"]["changes"]["train.belief_mix"] == [0.0, 0.25]
    assert out["enc6x512"]["changes"]["net.entity.layers"] == [4, 6] and out["enc4x512"]["changes"]["net.entity.d_model"] == [384, 512]
    assert out["enc4x512"]["changes"]["train.segment"] == out["enc6x512"]["changes"]["train.segment"] == [16, 8]
    assert out["belief_s"]["changes"]["net.belief.size"] == ["M", "S"] and out["belief_cross5"]["changes"]["net.belief.cond"] == ["cross", "cross5"]
    by = plan.by_name()
    assert by["enc6x512"].when == "if_adopted" and by["enc6x512"].after == "enc4x512"
    assert by["mix25"].when == "if_outside_noise" and by["mix25"].after == "mix50"
    assert by["w_recon01"].when == by["w_recon1"].when == "if_k480_changed"
    assert by["belief_prepend"].tie == by["belief_s"].tie == cmp.TIE_ADOPT
    assert by["belief_cross5"].tie == by["belief_l"].tie == cmp.TIE_KEEP
    assert not by["enc4x512"].same_encoder and not by["enc6x512"].same_encoder
    order = sorted(plan.cells, key=lambda c: c.order)
    assert [c.name for c in order[:3]] == ["base_s1", "base_s2", "enc4x512"]
    for c in plan.cells:
        cfg, data, net = train.load_config(ROOT / c.config)
        assert (cfg.lanes, cfg.steps, cfg.segment, cfg.total, cfg.warmup) == (4, 1024, 8 if c.axis == "encoder" else 16, 2442, 122)
        assert cfg.total * cfg.lanes * cfg.steps >= plan.steps > (cfg.total - 1) * cfg.lanes * cfg.steps
        assert 1221 % cfg.checkpoint_every == 0 and data.subset
        nc = new_net_config(net, InputDims())
        assert nc.entity.distance_bias and nc.entity.d_model // nc.entity.heads == HEAD_DIM
        assert nc.entity.ffn == 4 * nc.entity.d_model


def _copy_cells(tmp_path, edit=None):
    shutil.copytree(ROOT / "config" / "compare", tmp_path / "config" / "compare")
    if edit:
        name, old, new = edit
        p = tmp_path / "config" / "compare" / f"{name}.toml"
        text = p.read_text(encoding="utf-8")
        assert old in text
        p.write_text(text.replace(old, new), encoding="utf-8")
    return cmp.load_plan(tmp_path / cmp.CELLS)


@pytest.mark.parametrize("name,old,new,want", [
    ("enc4x512", "warmup = 122", "warmup = 1000", "warmup"),
    ("belief_s", "total = 2442", "total = 2441", "total"),
    ("w_belief2", "checkpoint_minutes = 0.0", "checkpoint_minutes = 60.0", "checkpoint_minutes"),
    ("w_belief2", "checkpoint_every = 407", "checkpoint_every = 500", "mid update"),
    ("w_belief2", "checkpoint_every = 407", "checkpoint_every = 111", "pruned"),
    ("mix50", 'subset = "datasets/replays/build/hashes/compare_subset.txt"', 'subset = ""', "subset"),
    ("base_s2", "seed = 2", "seed = 1", "same seed"),
    ("base_s2", "recon = 0.5", "recon = 0.1", "beyond the seed"),
    ("belief_l", 'size = "L"', 'size = "M"', "no change"),
    ("w_belief05", "lr = 0.0003", "lr = 0.0001", "lr"),
])
def test_compare_check_finds_bad_cell(tmp_path, name, old, new, want):
    plan = _copy_cells(tmp_path, (name, old, new))
    out = cmp.check_plan(plan, tmp_path)
    bad = {k: v["problems"] for k, v in out.items() if v["problems"]}
    assert list(bad) == [name] and any(want in p for p in bad[name])


def _m(**vals):
    return {k: (v, np.full(8, v) + np.linspace(-0.01, 0.01, 8)) for k, v in vals.items()}


def test_compare_judge_adopt_rule_k203_k205_k206():
    b1, b2 = _m(explicit=1.00, belief=2.00), _m(explicit=1.02, belief=2.04)
    j = cmp.judge(_m(explicit=0.95, belief=2.03), b1, b2, cmp.MAIN)
    assert j["explicit"]["verdict"] == cmp.BETTER and j["belief"]["verdict"] == cmp.WITHIN
    assert math.isclose(j["explicit"]["noise"], 0.02) and math.isclose(j["explicit"]["diff"], -0.06)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP) is True
    j = cmp.judge(_m(explicit=0.95, belief=2.10), b1, b2, cmp.MAIN)
    assert j["belief"]["verdict"] == cmp.WORSE and cmp.adopt_rule(j, cmp.TIE_ADOPT) is False
    j = cmp.judge(_m(explicit=1.015, belief=2.01), b1, b2, cmp.MAIN)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP) is False and cmp.adopt_rule(j, cmp.TIE_ADOPT) is True
    j = cmp.judge(_m(explicit=1.015), b1, b2, cmp.MAIN)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP) is None


def test_compare_mix_and_mid_stop_k496_k497():
    b1, b2 = _m(explicit=1.00, belief=2.00), _m(explicit=1.02, belief=2.04)
    s1, s2 = _m(explicit=1.50), _m(explicit=1.52)
    truth_ok = cmp.judge(_m(explicit=1.01, belief=2.02), b1, b2, cmp.MAIN)
    truth_bad = cmp.judge(_m(explicit=1.10, belief=2.02), b1, b2, cmp.MAIN)
    sample_better = cmp.judge(_m(explicit=1.40), s1, s2, ("explicit",))
    sample_within = cmp.judge(_m(explicit=1.51), s1, s2, ("explicit",))
    assert cmp.mix_rule(truth_ok, sample_better) is True
    assert cmp.mix_rule(truth_bad, sample_better) is False
    assert cmp.mix_rule(truth_ok, sample_within) is False
    assert cmp.mid_stop(cmp.judge(_m(explicit=1.10, belief=2.20), b1, b2, cmp.MAIN)) is True
    assert cmp.mid_stop(cmp.judge(_m(explicit=1.10, belief=2.03), b1, b2, cmp.MAIN)) is False
    assert cmp.mid_stop(cmp.judge(_m(explicit=0.90, belief=2.20), b1, b2, cmp.MAIN)) is False


def _units(n=300):
    out = {}
    for i in range(n):
        u = hashlib.sha256(f"u{i}".encode()).hexdigest()
        src = ("ladder", "bot", "self")[i % 3]
        out[u] = (src, 100 + (i * 37) % 900 + (2000 if src == "ladder" else 0))
    return out


def test_compare_subset_step_share_k175_k203():
    units = _units()
    total = sum(n for _, n in units.values())
    picked, rep = cmp.draw_subset(units, total // 5, seed=7)
    assert rep["steps"] >= total // 5 and len(picked) == len(set(picked)) == rep["units"]
    big = max(n for _, n in units.values())
    for src, r in rep["sources"].items():
        quota = (total // 5) * r["share_train"]
        assert quota <= r["steps"] < quota + big
        assert abs(r["share_subset"] - r["share_train"]) < 0.02
    assert cmp.draw_subset(units, total // 5, seed=7)[0] == picked
    assert cmp.draw_subset(units, total // 5, seed=8)[0] != picked
    with pytest.raises(ValueError):
        cmp.draw_subset(units, total + 1, seed=7)


def test_compare_derive_and_combine_k262_k263(tmp_path):
    from uranium import train

    src = ROOT / "config" / "compare"
    cmp.derive(src / "enc4x512.toml", tmp_path / "enc4x512_s2.toml", 2)
    a, da, na = train.load_config(src / "enc4x512.toml")
    b, db, nb = train.load_config(tmp_path / "enc4x512_s2.toml")
    assert b.seed == 2 and asdict(a) | {"seed": 2} == asdict(b) and da == db and na == nb
    took = cmp.combine(src / "base_s1.toml", [src / "enc4x512.toml", src / "w_belief05.toml"], tmp_path / "combo.toml")
    assert set(took) == {"net.entity.d_model", "net.entity.heads", "net.entity.ffn", "train.segment", "train.belief"}
    c, dc, nc = train.load_config(tmp_path / "combo.toml")
    assert c.belief == 0.5 and c.seed == 1 and c.segment == 8 and nc == na and dc == da
    with pytest.raises(ValueError):
        cmp.combine(src / "base_s1.toml", [src / "w_belief05.toml", src / "w_belief2.toml"], tmp_path / "bad.toml")
    with open(tmp_path / "combo.toml", "rb") as f:
        assert tomllib.load(f)["net"]["entity"]["d_model"] == 512


def _log(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _curve(n, f=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return [{"update": u, "loss": 5.0 - 0.01 * u + f * rng.normal(), "wm": 3.0 - 0.005 * u, "belief": 2.0, "recon": 1.0, "update_s": 27.0 + (u % 3),
             "max_alloc_gib": 10.0 + u / 1000} for u in range(1, n + 1)]


def test_compare_resume_check_d33(tmp_path):
    ref = _curve(40)
    _log(tmp_path / "ref.jsonl", ref)
    _log(tmp_path / "cut.jsonl", ref[:30] + [{**r, "loss": r["loss"] + 9} for r in ref[30:33]] + ref[25:])
    _log(tmp_path / "n1.jsonl", _curve(40, 0.05, 1))
    _log(tmp_path / "n2.jsonl", _curve(40, 0.05, 2))
    out = cmp.resume_check(tmp_path / "cut.jsonl", tmp_path / "ref.jsonl", (tmp_path / "n1.jsonl", tmp_path / "n2.jsonl"))
    assert out["updates"] == 40 and out["within"] and out["loss"]["bit_equal"]
    _log(tmp_path / "bad.jsonl", ref[:30] + [{**r, "loss": r["loss"] + 1} for r in ref[30:]])
    out = cmp.resume_check(tmp_path / "bad.jsonl", tmp_path / "ref.jsonl", (tmp_path / "n1.jsonl", tmp_path / "n2.jsonl"))
    assert not out["within"] and not out["loss"]["within"]
    _log(tmp_path / "gap.jsonl", ref[:10] + ref[12:])
    with pytest.raises(ValueError):
        cmp.resume_check(tmp_path / "gap.jsonl", tmp_path / "ref.jsonl", None)


def test_compare_log_stats_k204(tmp_path):
    rows = _curve(200)
    rows[150]["grad_terms"] = {"a": 1.0}
    rows[150]["update_s"] = 900.0
    rows[150]["max_alloc_gib"] = 99.0
    rows += [{**rows[180], "update_s": 27.0}]
    _log(tmp_path / "t.jsonl", rows)
    st = cmp.log_stats(tmp_path / "t.jsonl", 4, 1024, 10)
    assert st["updates"] == 200 and math.isclose(st["ms_per_step"], 28.0 * 1000 / 4096)
    assert math.isclose(st["max_alloc_gib"], 10.2)


def test_compare_toml_dump_roundtrip():
    d = {"train": {"lanes": 4, "lr": 3e-4, "checkpoint_minutes": 0.0, "augment": True, "belief": 2.0}, "data": {"subset": "a/b.txt", "parts": ["part_0"]},
         "net": {"entity": {"d_model": 512}, "belief": {"cond": "cross5"}}}
    text = cmp.dump_toml(d)
    assert tomllib.loads(text) == d and "#" not in text


class _Fake(cmp.Results):
    def __init__(self, root, table):
        self.root = Path(root)
        self.n_boot, self.seed = 8, 0
        self.table = table
        self.expect = {}
        self.expect_digest = {}
        self.data_tag = None
        self.layout = None

    def metrics(self, name, kind):
        return self.table.get((name, kind))

    def quality(self, name):
        return self.table.get((name, "quality"))


def _q(v):
    return _m(**{f"q.{s}.{k}": v for s in cmp.Q_SETS for k in cmp.Q_MEASURES})


def test_compare_table_flow_k203_k262_k263_k495_k496_k497(tmp_path):
    t = {}
    for kind in (cmp.GATE_END, cmp.GATE_MID):
        t[("base_s1", kind)] = _m(explicit=1.00, belief=2.00, latent=0.5, game_values=0.7, event=0.1, outcome=0.2, recon=0.3)
        t[("base_s2", kind)] = _m(explicit=1.02, belief=2.04, latent=0.52, game_values=0.71, event=0.1, outcome=0.2, recon=0.31)
    t[("base_s1", cmp.GATE_SAMPLE)] = _m(explicit=1.50, belief=2.00)
    t[("base_s2", cmp.GATE_SAMPLE)] = _m(explicit=1.52, belief=2.04)
    good = _m(explicit=0.95, belief=2.01, latent=0.9, game_values=0.6, event=0.1, outcome=0.2, recon=0.3)
    t[("enc4x512", cmp.GATE_END)] = good
    t[("enc4x512_s2", cmp.GATE_END)] = good
    t[("belief_s", cmp.GATE_END)] = _m(explicit=1.01, belief=2.02, latent=0.51)
    t[("belief_l", cmp.GATE_END)] = _m(explicit=0.90, belief=2.20)
    t[("base_s1", "quality")], t[("base_s2", "quality")], t[("belief_s", "quality")] = _q(0.10), _q(0.11), _q(0.105)
    t[("w_belief05", cmp.GATE_MID)] = _m(explicit=1.20, belief=2.20)
    t[("mix50", cmp.GATE_END)] = _m(explicit=1.01, belief=2.02, latent=0.51)
    t[("mix50", cmp.GATE_SAMPLE)] = _m(explicit=1.40, belief=2.02)
    t[("mix50_s2", cmp.GATE_END)] = _m(explicit=1.01, belief=2.02, latent=0.51)
    t[("mix50_s2", cmp.GATE_SAMPLE)] = _m(explicit=1.41, belief=2.02)
    (tmp_path / "enc4x512").mkdir()
    (tmp_path / "enc4x512" / cmp.TRAIN_LOG).write_text("".join(json.dumps(r) + "\n" for r in _curve(200)), encoding="utf-8")
    plan = cmp.load_plan(CELLS)
    tab = cmp.build_table(plan, ROOT, _Fake(tmp_path, t), k480_changed=True, extra={"belief_s": {"bc250_sample_ms": 120.0}})
    rows = {r["cell"]: r for r in tab["rows"]}
    assert rows["enc4x512"]["adopt_seed1"] and rows["enc4x512"]["adopt"] and "latent" not in rows["enc4x512"]["end"]
    assert rows["enc4x512"]["train"]["updates"] == 200 and rows["belief_s"]["bc250_sample_ms"] == 120.0
    assert rows["belief_s"]["adopt_seed1"] and rows["belief_s"]["adopt"] is None
    assert rows["belief_l"]["adopt"] is False and rows["belief_l"]["end"]["belief"]["verdict"] == cmp.WORSE
    assert rows["w_belief05"]["mid"]["stop"] and rows["w_belief05"]["adopt"] is False
    assert rows["mix50"]["adopt"] and rows["mix50"]["outside_noise"]
    assert tab["adopted"] == ["enc4x512", "mix50"] and tab["combo"]["cells"] == ["enc4x512", "mix50"] and tab["combo"]["run"]
    assert "combo" not in {d["cell"] for d in tab["due"]} and {"belief_s_s2", "belief_prepend"} <= set(tab["combo"]["waiting"])
    assert rows["belief_s"]["quality"]["verdict"] == cmp.WITHIN and rows["belief_l"]["quality"]["judge"] is None
    assert cmp.GATE_END in rows["base_s1"] and rows["base_s1"]["quality"]["q.human.crps"] == 0.10
    fake = _Fake(tmp_path, t)
    cmp.build_table(plan, ROOT, fake)
    assert fake.expect["base_s1"] == {cmp.GATE_MID: 1221, cmp.GATE_END: 2442, cmp.GATE_SAMPLE: 2442} == fake.expect["belief_s_s2"]
    due = {d["cell"] for d in tab["due"]}
    assert {"belief_s_s2", "enc6x512", "mix25", "w_recon01", "w_recon1", "belief_prepend", "belief_cross5", "w_belief2"} <= due
    assert not due & {"enc4x512", "enc4x512_s2", "w_belief05", "belief_l", "mix50", "mix50_s2", "base_s1", "base_s2"}
    assert any("K498" in d["why"] for d in tab["due"])
    tab2 = cmp.build_table(plan, ROOT, _Fake(tmp_path, t), k480_changed=False)
    due2 = {d["cell"] for d in tab2["due"]}
    assert not due2 & {"w_recon01", "w_recon1"} and not any("K498" in d["why"] for d in tab2["due"])
    md = cmp.markdown(tab)
    assert "| enc4x512 | encoder |" in md and "채택" in md and "mix50" in md.split("표본 섞기 칸")[1]
    assert "승패" in md.splitlines()[0] and "| belief_s | within | within |" in md.split("belief 축 칸")[1] and "①-9 없음" in md
    t[("mix50", cmp.GATE_SAMPLE)] = _m(explicit=1.51, belief=2.02)
    tab3 = cmp.build_table(plan, ROOT, _Fake(tmp_path, t))
    assert "mix25" not in {d["cell"] for d in tab3["due"]} and {r["cell"]: r for r in tab3["rows"]}["mix50"]["adopt"] is False


def test_compare_belief_quality_decides_within_nll_k205_k206_k259(tmp_path):
    b1, b2 = _m(explicit=1.00, belief=2.00), _m(explicit=1.02, belief=2.04)
    q1, q2 = _q(0.10), _q(0.11)
    keys = tuple(f"q.{s}.{k}" for s in cmp.Q_SETS for k in cmp.Q_MEASURES)
    j = cmp.judge(_m(explicit=1.01, belief=2.02), b1, b2, cmp.MAIN)
    assert j["belief"]["verdict"] == cmp.WITHIN
    better = cmp.quality_verdict(cmp.judge(_q(0.08), q1, q2, keys))
    worse = cmp.quality_verdict(cmp.judge(_q(0.13), q1, q2, keys))
    same = cmp.quality_verdict(cmp.judge(_q(0.105), q1, q2, keys))
    assert (better, worse, same) == (cmp.BETTER, cmp.WORSE, cmp.WITHIN)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP, quality=better) is True
    assert cmp.adopt_rule(j, cmp.TIE_ADOPT, quality=worse) is False
    assert cmp.adopt_rule(j, cmp.TIE_ADOPT, quality=same) is True and cmp.adopt_rule(j, cmp.TIE_KEEP, quality=same) is False
    assert cmp.adopt_rule(j, cmp.TIE_ADOPT, quality="unknown") is None and cmp.quality_verdict(None) == "unknown"
    mixed = cmp.judge({**_q(0.105), "q.human.crps": _m(x=0.05)["x"], "q.human.brier": _m(x=0.2)["x"]}, q1, q2, keys)
    assert cmp.quality_verdict(mixed) == cmp.WITHIN
    jb = cmp.judge(_m(explicit=1.01, belief=1.90), b1, b2, cmp.MAIN)
    assert cmp.adopt_rule(jb, cmp.TIE_KEEP, quality=worse) is True
    t = {("base_s1", cmp.GATE_END): {**b1, **_m(latent=0.5)}, ("base_s2", cmp.GATE_END): {**b2, **_m(latent=0.52)}, ("base_s1", "quality"): q1, ("base_s2", "quality"): q2,
         ("belief_l", cmp.GATE_END): _m(explicit=1.01, belief=2.02, latent=0.51), ("belief_l", "quality"): _q(0.08),
         ("belief_s", cmp.GATE_END): _m(explicit=1.01, belief=2.02), ("belief_s", "quality"): _q(0.13),
         ("belief_prepend", cmp.GATE_END): _m(explicit=1.01, belief=2.02)}
    tab = cmp.build_table(cmp.load_plan(CELLS), ROOT, _Fake(tmp_path, t))
    rows = {r["cell"]: r for r in tab["rows"]}
    assert rows["belief_l"]["adopt_seed1"] is True and rows["belief_s"]["adopt_seed1"] is False
    assert rows["belief_prepend"]["adopt_seed1"] is None and rows["belief_prepend"]["quality"]["verdict"] == "unknown"
    assert "quality" not in rows["w_belief2"]


def test_compare_check_one_axis_per_cell_k203_k324(tmp_path):
    plan = _copy_cells(tmp_path, ("enc4x512", "recon = 0.5", "recon = 0.1"))
    out = cmp.check_plan(plan, tmp_path)
    assert any("outside the encoder axis" in p and "train.recon" in p for p in out["enc4x512"]["problems"])
    plan = _copy_cells(tmp_path / "b", ("mix50", "belief = 1.0", "belief = 2.0"))
    out = cmp.check_plan(plan, tmp_path / "b")
    assert [k for k, v in out.items() if v["problems"]] == ["mix50"] and "train.belief" in out["mix50"]["problems"][0]
    plan = _copy_cells(tmp_path / "c", ("belief_s", "segment = 16", "segment = 8"))
    out = cmp.check_plan(plan, tmp_path / "c")
    assert out["enc4x512"]["problems"] == [] and out["enc4x512"]["changes"]["train.segment"] == [16, 8]
    assert any("outside the belief_size axis" in p and "train.segment" in p for p in out["belief_s"]["problems"])
    assert cmp.on_axis("encoder", "net.entity.layers") and not cmp.on_axis("belief_size", "net.belief.cond")


def test_compare_gate_meta_checks_k234_k261_k497_k521(tmp_path):
    good = {"data": VAL_TAG, "cfg": {"cond": "truth", "latent": True}, "train_step": 2442}
    cmp.check_gate(good, "x", cmp.GATE_END, 2442)
    cmp.check_gate({**good, "cfg": {"cond": "truth", "latent": False}}, "x", cmp.GATE_MID, None)
    for meta, kind, upd, want in (({**good, "data": "test"}, cmp.GATE_END, None, "fixed validation subset"),
                                  ({**good, "data": "half_round"}, cmp.GATE_MID, None, "fixed validation subset"),
                                  ({**good, "data": "val"}, cmp.GATE_END, None, "fixed validation subset"),
                                  ({**good, "data": "list:sub.txt"}, cmp.GATE_END, None, "val-list"),
                                  ({**good, "cfg": {"cond": "truth", "latent": False}}, cmp.GATE_END, None, "latent"),
                                  ({**good, "cfg": {"cond": "truth", "latent": True}}, cmp.GATE_SAMPLE, None, "cond"),
                                  ({**good, "cfg": {"cond": "sample", "latent": True}}, cmp.GATE_MID, None, "cond"),
                                  (good, cmp.GATE_MID, 1221, "update")):
        with pytest.raises(ValueError, match=want):
            cmp.check_gate(meta, "x", kind, upd)
    assert cmp.train_step_of({"checkpoint": "/a/cmp-x/ckpt-1221"}) == 1221 and cmp.train_step_of({"checkpoint": "/a/copy"}) is None
    assert cmp.train_step_of({"train_step": 7, "checkpoint": "/a/ckpt-1221"}) == 7
    d = tmp_path / "base_s1" / cmp.GATE_END
    d.mkdir(parents=True)
    from uranium.diag.gate import measure as gm

    (d / gm.STATE).write_text(json.dumps({**good, "done": False}), encoding="utf-8")
    assert cmp._open_run(d, cmp.GATE_END, 2442) is None
    (d / gm.STATE).write_text(json.dumps({**good, "data": "test", "done": False}), encoding="utf-8")
    res = cmp.Results(tmp_path, 8, 0)
    res.expect["base_s1"] = {cmp.GATE_END: 2442}
    with pytest.raises(ValueError, match="fixed validation subset"):
        res.metrics("base_s1", cmp.GATE_END)


def test_compare_subset_main_draws_train_share_only_k203_k234(tmp_path):
    from test_shard_feed import _write_game
    from uranium import train
    from uranium.shard import loader as ld
    from uranium.shard import split
    from uranium.shard.hashlist import read_hash_list, write_hash_list
    from uranium.step import STEP_FRAMES

    root = tmp_path / "root"
    (root / split.HASHES).mkdir(parents=True)
    (root / split.HASHES / split.HALF_ROUND_SEED.name).write_text("7\n")
    write_hash_list(root / split.TEST_ONLY_GAMES, [])
    write_hash_list(root / split.TEST_ONLY_PROBE_TRUNKS, [])
    write_hash_list(root / split.TEST_ONLY_B1_TRUNKS, [])
    d = tmp_path / "parts"
    for g in range(1, 41):
        _write_game(d, g)
    rules = split.load_rules(root)
    items = ld.catalog([d])
    shares = {split.unit_of(it.meta): split.share(it.meta, rules) for it in items}
    tr_units = {u for u, s in shares.items() if s == split.TRAIN}
    assert tr_units and set(shares.values()) - {split.TRAIN}
    total = sum(it.steps(STEP_FRAMES) for it in items if split.unit_of(it.meta) in tr_units)
    args = ["subset", "--steps", str(total // 2), "--seed", "3", "--out", "sub.txt", "--data-root", str(root), "--folders", str(d)]
    assert cmp.main(args) == 0
    got = read_hash_list(root / "sub.txt")
    assert got and got <= tr_units and len(got) < len(tr_units)
    assert sum(it.steps(STEP_FRAMES) for it in items if split.unit_of(it.meta) in got) >= total // 2 * 0.5
    with pytest.raises(FileExistsError):
        cmp.main(args)
    assert cmp.main(args + ["--force"]) == 0 and read_hash_list(root / "sub.txt") == got
    sub = train.train_items([d], root, train.read_subset(train.DataCfg(subset="sub.txt"), root))
    assert {split.unit_of(it.meta) for it in sub} == got


def test_compare_gate_accepts_validation_list_k234_k483_k521():
    from uranium.diag.gate import round_eval

    assert cmp.GATE_VAL_LIST == round_eval.VAL_LIST
    tag = round_eval.list_tag(["u1", "u2"])
    meta = {"data": tag, "cfg": {"cond": "truth", "latent": True}, "train_step": 2442}
    cmp.check_gate(meta, "x", cmp.GATE_END, 2442)
    cmp.check_gate({**meta, "cfg": {"cond": "truth"}}, "x", cmp.GATE_MID, None)
    cmp.check_gate(meta, "x", cmp.GATE_END, 2442, data_tag=tag)
    with pytest.raises(ValueError, match="not the validation subset"):
        cmp.check_gate(meta, "x", cmp.GATE_END, 2442, data_tag=round_eval.list_tag(["u1"]))
    cmp.check_gate({**meta, "starts": 5, "starts_data": tag}, "x", cmp.GATE_END, 2442, data_tag=tag)
    cmp.check_gate({**meta, "starts": 0, "starts_data": "val"}, "x", cmp.GATE_END, 2442, data_tag=tag)
    for st in ("val", "", None, round_eval.list_tag(["u1"])):
        with pytest.raises(ValueError, match="start points drawn on"):
            cmp.check_gate({**meta, "starts": 5, "starts_data": st}, "x", cmp.GATE_END, 2442, data_tag=tag)


def test_compare_gate_passes_share_lanes_and_t_k260(tmp_path):
    from uranium.diag.gate import measure as gm

    cfg = {"cond": "sample", "latent": True, "lanes": 8, "steps": 256}
    meta = {"data": VAL_TAG, "cfg": cfg, "train_step": 2442, "done": False}
    assert cmp.gate_layout(meta) == (8, 256)
    cmp.check_gate(meta, "x", cmp.GATE_SAMPLE, layout=(8, 256))
    for lanes, steps in ((4, 256), (8, 1024), (4, 1024)):
        with pytest.raises(ValueError, match="same --lanes and --steps"):
            cmp.check_gate({**meta, "cfg": {**cfg, "lanes": lanes, "steps": steps}}, "x", cmp.GATE_SAMPLE, layout=(8, 256))
    for name, lanes, steps in (("base_s1", 8, 256), ("base_s2", 8, 256), ("mix50", 4, 1024), ("mix25", 8, 1024)):
        d = tmp_path / name / cmp.GATE_SAMPLE
        d.mkdir(parents=True)
        (d / gm.STATE).write_text(json.dumps({**meta, "cfg": {**cfg, "lanes": lanes, "steps": steps}}), encoding="utf-8")
    res = cmp.Results(tmp_path, 8, 0, VAL_TAG)
    assert res.run("base_s1", cmp.GATE_SAMPLE) is None and res.run("base_s2", cmp.GATE_SAMPLE) is None
    for name in ("mix50", "mix25"):
        with pytest.raises(ValueError, match="same --lanes and --steps"):
            res.run(name, cmp.GATE_SAMPLE)


def test_gate_start_points_carry_their_list_k521():
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import round_eval

    tag = round_eval.list_tag(["u1"])
    assert gm.starts_data_of([]) == "" and gm.starts_data_of([{"rep": "a"}]) == ""
    assert gm.starts_data_of([{"data": tag}, {"data": tag}]) == tag
    with pytest.raises(ValueError, match="several data sets"):
        gm.starts_data_of([{"data": tag}, {"data": "val"}])
    gm.check_starts_data(tag, tag)
    gm.check_starts_data("test", "test")
    gm.check_starts_data("half_round", "")
    for data, st in ((tag, "val"), (tag, ""), (tag, round_eval.list_tag(["u2"])), ("val", tag)):
        with pytest.raises(ValueError, match="start points drawn on"):
            gm.check_starts_data(data, st)


def test_compare_plan_pins_validation_subset_k521(tmp_path):
    from uranium.diag.gate import round_eval
    from uranium.shard.hashlist import HASHES, write_hash_list

    plan = cmp.load_plan(CELLS)
    assert Path(plan.val_list) == HASHES / "compare_val_subset.txt"
    units = [hashlib.sha256(bytes([k])).hexdigest() for k in range(3)]
    (tmp_path / HASHES).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="--share val"):
        cmp.val_list_tag(plan, tmp_path)
    write_hash_list(tmp_path / plan.val_list, units)
    assert cmp.val_list_tag(plan, tmp_path) == round_eval.list_tag(units)
    text = CELLS.read_text(encoding="utf-8")
    line = f'val_list = "{plan.val_list}"\n'
    assert line in text
    (tmp_path / "cells.toml").write_text(text.replace(line, ""), encoding="utf-8")
    with pytest.raises(ValueError, match="val_list"):
        cmp.load_plan(tmp_path / "cells.toml")


def test_compare_table_needs_the_plan_validation_subset_k521(tmp_path):
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import round_eval
    from uranium.shard.hashlist import write_hash_list

    plan = cmp.load_plan(CELLS)
    data = tmp_path / "data"
    (data / plan.val_list).parent.mkdir(parents=True)
    write_hash_list(data / plan.val_list, ["a" * 64])
    state = tmp_path / "res" / "base_s1" / cmp.GATE_END / gm.STATE
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"data": round_eval.list_tag(["b" * 64]), "cfg": {"cond": "truth", "latent": True}, "train_step": 2442, "done": False}),
                     encoding="utf-8")
    with pytest.raises(ValueError, match="not the validation subset"):
        cmp.main(["table", "--cells", str(CELLS), "--root", str(tmp_path / "res"), "--data-root", str(data), "--cfg-root", str(ROOT)])
    state.write_text(json.dumps({"data": round_eval.list_tag(["a" * 64]), "cfg": {"cond": "truth", "latent": True}, "train_step": 2442, "done": False}),
                     encoding="utf-8")
    assert cmp.main(["table", "--cells", str(CELLS), "--root", str(tmp_path / "res"), "--data-root", str(data), "--cfg-root", str(ROOT)]) == 0


def test_compare_quality_needs_same_start_points_259(monkeypatch, tmp_path):
    from types import SimpleNamespace

    res = cmp.Results(tmp_path, 8, 0)
    runs = {"a": SimpleNamespace(meta={"starts": 3, "starts_sha256": "x"}), "b": SimpleNamespace(meta={"starts": 3, "starts_sha256": "x"}),
            "c": SimpleNamespace(meta={"starts": 3, "starts_sha256": "y"}), "d": SimpleNamespace(meta={"starts": 0, "starts_sha256": "z"}), "e": None}
    monkeypatch.setattr(res, "run", lambda name, kind: runs[name])
    monkeypatch.setattr(cmp, "quality_metrics", lambda run, w: {"q.human.crps": (1.0, np.zeros(8))})
    assert res.quality("a") and res.quality("b") and res.quality("d") is None and res.quality("e") is None
    with pytest.raises(ValueError, match="start points differ"):
        res.quality("c")


def test_compare_quality_rule_confirmed_k501(tmp_path):
    tab = cmp.build_table(cmp.load_plan(CELLS), ROOT, _Fake(tmp_path, {}))
    assert "K501" in tab["rule"]["quality_merge"] and "미확정" not in tab["rule"]["quality_merge"]
    md = cmp.markdown({"rows": [{"cell": "belief_s", "axis": "belief_size", "quality": {"judge": None, "verdict": "unknown"}, "lanes": 4, "T": 1024,
                                 "segment": 16}], "due": [], "combo": None})
    assert "K501" in md and "미확정" not in md


def test_compare_x_loss_vetoes_same_encoder_k502(tmp_path):
    b1, b2 = _m(explicit=1.00, belief=2.00, latent=0.50), _m(explicit=1.02, belief=2.04, latent=0.52)
    keys = cmp.MAIN + ("latent",)
    j = cmp.judge(_m(explicit=0.95, belief=2.02, latent=0.60), b1, b2, keys)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP) is True and cmp.adopt_rule(j, cmp.TIE_KEEP, x=True) is False
    j = cmp.judge(_m(explicit=1.01, belief=2.02, latent=0.40), b1, b2, keys)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP, x=True) is False and cmp.adopt_rule(j, cmp.TIE_ADOPT, x=True) is True
    j = cmp.judge(_m(explicit=0.95, belief=2.02), b1, b2, keys)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP, x=True) is None
    s1, s2 = _m(explicit=1.50), _m(explicit=1.52)
    jt = cmp.judge(_m(explicit=1.01, belief=2.02, latent=0.60), b1, b2, keys)
    js = cmp.judge(_m(explicit=1.40), s1, s2, ("explicit",))
    assert cmp.mix_rule(jt, js) is True and cmp.mix_rule(jt, js, x=True) is False
    bad_x = _m(explicit=0.95, belief=1.90, latent=0.60)
    t = {("base_s1", cmp.GATE_END): b1, ("base_s2", cmp.GATE_END): b2, ("belief_l", cmp.GATE_END): bad_x, ("enc4x512", cmp.GATE_END): bad_x,
         ("w_belief2", cmp.GATE_END): bad_x}
    tab = cmp.build_table(cmp.load_plan(CELLS), ROOT, _Fake(tmp_path, t))
    rows = {r["cell"]: r for r in tab["rows"]}
    assert rows["belief_l"]["adopt_seed1"] is False and rows["w_belief2"]["adopt_seed1"] is False
    assert rows["enc4x512"]["adopt_seed1"] is True and "latent" not in rows["enc4x512"]["end"]
    assert "K502" in tab["rule"]["x_loss"]
    with pytest.raises(SystemExit):
        cmp.main(["table", "--root", str(tmp_path), "--x-in-rule"])


def _row(cell, axis, v1, v2):
    b1, b2 = _m(explicit=1.00, belief=2.00), _m(explicit=1.02, belief=2.04)
    return {"cell": cell, "axis": axis, "end": cmp.judge(_m(explicit=v1, belief=2.02), b1, b2, cmp.MAIN),
            "seed2": {"end": cmp.judge(_m(explicit=v2, belief=2.02), b1, b2, cmp.MAIN)}}


def test_compare_combo_best_per_axis_k503():
    assert cmp.combo_cells([]) is None
    one = cmp.combo_cells([_row("belief_s", "belief_size", 0.97, 0.97), _row("belief_l", "belief_size", 0.90, 0.92)])
    assert not one["run"] and one["best"] == {"belief_size": "belief_l"} and one["dropped"] == ["belief_s"]
    rows = [_row("enc4x512", "encoder", 0.96, 0.96), _row("belief_s", "belief_size", 0.97, 0.97), _row("belief_l", "belief_size", 0.90, 0.92),
            _row("w_belief2", "weight_belief", 0.95, 0.95), _row("w_belief05", "weight_belief", 0.95, 0.95)]
    c = cmp.combo_cells(rows)
    assert c["run"] and c["cells"] == ["enc4x512", "belief_l", "w_belief2"] and c["best"]["belief_size"] == "belief_l"
    assert set(c["dropped"]) == {"belief_s", "w_belief05"} and c["scores"]["belief_l"] < c["scores"]["belief_s"]
    md = cmp.markdown({"rows": [], "due": [], "combo": c})
    assert "사용자 판단 필요" not in md and "enc4x512 + belief_l + w_belief2" in md and "K517" in md and "대기" not in md


def test_compare_combine_from_table_and_judge_combo_k503(tmp_path):
    from uranium import train

    b = {"base_s1": (1.00, 2.00, 0.50), "base_s2": (1.02, 2.04, 0.52)}
    t = {(n, cmp.GATE_END): _m(explicit=e, belief=bl, latent=x) for n, (e, bl, x) in b.items()}
    good = _m(explicit=0.95, belief=2.01, latent=0.51)
    for n in ("enc4x512", "enc4x512_s2", "w_belief05", "w_belief05_s2", "w_belief2", "w_belief2_s2"):
        t[(n, cmp.GATE_END)] = good
    t[("w_belief2", cmp.GATE_END)] = t[("w_belief2_s2", cmp.GATE_END)] = _m(explicit=0.90, belief=2.01, latent=0.51)
    plan = cmp.load_plan(CELLS)
    plan.cells = [c for c in plan.cells if c.name in {"base_s1", "base_s2", "enc4x512", "w_belief05", "w_belief2"}]
    root = tmp_path / "R"
    held = t.pop(("w_belief2_s2", cmp.GATE_END))
    tab = cmp.build_table(plan, ROOT, _Fake(root, t))
    assert tab["combo"]["cells"] == ["enc4x512", "w_belief05"] and tab["combo"]["waiting"] == ["w_belief2", "w_belief2_s2"]
    assert [d["cell"] for d in tab["due"]] == ["w_belief2_s2"] and "대기: 남은 칸 w_belief2, w_belief2_s2" in cmp.markdown(tab)
    t[("w_belief2_s2", cmp.GATE_END)] = held
    tab = cmp.build_table(plan, ROOT, _Fake(root, t))
    assert tab["combo"]["cells"] == ["enc4x512", "w_belief2"] and tab["combo"]["dropped"] == ["w_belief05"] and tab["combo"]["waiting"] == []
    assert [d["cell"] for d in tab["due"]] == ["combo"] and tab["due"][0]["combine"]["out"] == str(root / cmp.COMBO / cmp.COMBO_CONFIG)
    root.mkdir()
    (root / "table.json").write_text(json.dumps(tab, default=float), encoding="utf-8")
    out = root / cmp.COMBO / cmp.COMBO_CONFIG
    assert cmp.main(["combine", "--base", str(ROOT / "config/compare/base_s1.toml"), "--table", str(root / "table.json"), "--cfg-root", str(ROOT),
                     "--out", str(out)]) == 0
    c, _, _ = train.load_config(out)
    assert c.belief == 2.0 and c.seed == 1 and tomllib.loads(out.read_text(encoding="utf-8"))["net"]["entity"]["d_model"] == 512
    fake = _Fake(root, t)
    tab = cmp.build_table(plan, ROOT, fake)
    assert {d["cell"] for d in tab["due"]} >= {"combo"} and "combine" not in {d["cell"]: d for d in tab["due"]}["combo"]
    assert fake.expect_digest[cmp.COMBO] == cmp.config_digest_of(out) != fake.expect_digest[cmp.COMBO + cmp.SEED2] == cmp.config_digest_of(out, seed=2)
    t[(cmp.COMBO, cmp.GATE_END)] = _m(explicit=0.85, belief=2.01, latent=0.9)
    tab = cmp.build_table(plan, ROOT, _Fake(root, t))
    row = {r["cell"]: r for r in tab["rows"]}[cmp.COMBO]
    assert row["combo_of"] == ["enc4x512", "w_belief2"] and row["adopt_seed1"] is True and not row["same_encoder"] and "latent" not in row["end"]
    assert {d["cell"]: d for d in tab["due"]}["combo_s2"]["derive"]["from"] == str(out.resolve()) and "combo" not in {d["cell"] for d in tab["due"]}
    t[(cmp.COMBO + cmp.SEED2, cmp.GATE_END)] = _m(explicit=0.85, belief=2.01, latent=0.9)
    tab = cmp.build_table(plan, ROOT, _Fake(root, t))
    assert tab["combo"]["adopt"] is True and tab["adopted"] == ["enc4x512", "w_belief05", "w_belief2"]
    t[("w_belief2", cmp.GATE_END)] = t[("w_belief2_s2", cmp.GATE_END)] = good
    t[("w_belief05", cmp.GATE_END)] = t[("w_belief05_s2", cmp.GATE_END)] = _m(explicit=0.90, belief=2.01, latent=0.51)
    with pytest.raises(ValueError, match="not the combo"):
        cmp.build_table(plan, ROOT, _Fake(root, t))
    with pytest.raises(ValueError, match="no combo"):
        cmp.table_combo(_one_axis_table(tmp_path), ROOT)


def _one_axis_table(tmp_path):
    p = tmp_path / "one.json"
    p.write_text(json.dumps({"rows": [], "combo": {"cells": ["enc4x512"], "run": False}}), encoding="utf-8")
    return p


def test_compare_resume_weights_report_only_k504(tmp_path, monkeypatch, capsys):
    ref = _curve(40)
    _log(tmp_path / "ref.jsonl", ref)
    _log(tmp_path / "cut.jsonl", ref)
    _log(tmp_path / "n1.jsonl", _curve(40, 0.05, 1))
    _log(tmp_path / "n2.jsonl", _curve(40, 0.05, 2))
    monkeypatch.setattr(cmp, "weight_diff", lambda a, b: {"relative_l2": 0.9, "worst_tensor": "w", "worst_relative_l2": 5.0, "bit_equal": False})
    rc = cmp.main(["resume", "--cut", str(tmp_path / "cut.jsonl"), "--ref", str(tmp_path / "ref.jsonl"), "--noise", str(tmp_path / "n1.jsonl"),
                   str(tmp_path / "n2.jsonl"), "--ckpt", "a", "b", "--floor", "c", "d"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["within"] and out["weights"]["relative_l2"] == 0.9 and "K504" in out["rule"]
    assert "within" not in out["weights"] and "within" not in out["weights_floor"]


def test_compare_combo_gate_needs_combo_config_k503(tmp_path):
    from uranium import train
    from uranium.diag.gate import measure as gm

    out = tmp_path / cmp.COMBO / cmp.COMBO_CONFIG
    cmp.combine(ROOT / "config/compare/base_s1.toml", [ROOT / "config/compare/enc4x512.toml", ROOT / "config/compare/w_belief2.toml"], out)
    cfg, _, net = train.load_config(out)
    res = cmp.Results(tmp_path, 8, 0)
    res.expect_digest[cmp.COMBO] = cmp.config_digest_of(out)
    state = tmp_path / cmp.COMBO / cmp.GATE_END / gm.STATE
    state.parent.mkdir(parents=True)

    def gate(**over):
        meta = {"data": VAL_TAG, "cfg": {"cond": "truth", "latent": True}, "train_step": 2442, "done": False, **over}
        state.write_text(json.dumps(meta), encoding="utf-8")
        res.runs.clear()
        return res.run(cmp.COMBO, cmp.GATE_END)

    ok = json.loads(json.dumps(asdict(cfg)))
    assert gate(train_config=ok, train_net=json.loads(json.dumps(net))) is None
    assert gate(train_config={**ok, "checkpoint_every": 1}, train_net=json.loads(json.dumps(net))) is None
    with pytest.raises(ValueError, match="another config"):
        gate(train_config={**ok, "belief": 0.5}, train_net=json.loads(json.dumps(net)))
    with pytest.raises(ValueError, match="another config"):
        gate(train_config=ok, train_net={})
    with pytest.raises(ValueError, match="does not record"):
        gate()
    res.expect_digest.clear()
    assert gate() is None


def test_compare_mix_cell_x_veto_in_table_k502(tmp_path):
    b1, b2 = _m(explicit=1.00, belief=2.00, latent=0.50), _m(explicit=1.02, belief=2.04, latent=0.52)
    t = {("base_s1", cmp.GATE_END): b1, ("base_s2", cmp.GATE_END): b2,
         ("base_s1", cmp.GATE_SAMPLE): _m(explicit=1.50), ("base_s2", cmp.GATE_SAMPLE): _m(explicit=1.52),
         ("mix50", cmp.GATE_END): _m(explicit=1.00, belief=2.02, latent=0.60), ("mix50", cmp.GATE_SAMPLE): _m(explicit=1.40)}
    row = {r["cell"]: r for r in cmp.build_table(cmp.load_plan(CELLS), ROOT, _Fake(tmp_path, t))["rows"]}["mix50"]
    assert row["sample"]["explicit"]["verdict"] == cmp.BETTER and row["end"]["latent"]["verdict"] == cmp.WORSE and row["adopt_seed1"] is False
    t[("mix50", cmp.GATE_END)] = _m(explicit=1.00, belief=2.02, latent=0.51)
    row = {r["cell"]: r for r in cmp.build_table(cmp.load_plan(CELLS), ROOT, _Fake(tmp_path, t))["rows"]}["mix50"]
    assert row["adopt_seed1"] is True


def _mix_row(cell, truth, sample):
    b1, b2 = _m(explicit=1.00, belief=2.00), _m(explicit=1.02, belief=2.04)
    s1, s2 = _m(explicit=1.50), _m(explicit=1.52)
    end = cmp.judge(_m(explicit=truth, belief=2.02), b1, b2, cmp.MAIN)
    smp = cmp.judge(_m(explicit=sample), s1, s2, ("explicit",))
    return {"cell": cell, "axis": "mix", "end": end, "sample": smp, "seed2": {"end": end, "sample": smp}}


def test_compare_combo_score_mix_uses_sample_condition_k517():
    rows = [_row("enc4x512", "encoder", 0.96, 0.96), _mix_row("mix50", 0.90, 1.45), _mix_row("mix25", 1.00, 1.40)]
    c = cmp.combo_cells(rows)
    assert c["best"]["mix"] == "mix25" and c["dropped"] == ["mix50"]
    assert math.isclose(c["scores"]["mix25"], (1.40 - 1.51) / 0.02) and math.isclose(c["scores"]["mix50"], (1.45 - 1.51) / 0.02)


def test_compare_combo_score_averages_seeds_k517():
    a, b = _row("w_belief2", "weight_belief", 0.90, 1.00), _row("w_belief05", "weight_belief", 0.92, 0.92)
    c = cmp.combo_cells([_row("enc4x512", "encoder", 0.96, 0.96), a, b])
    assert c["best"]["weight_belief"] == "w_belief05"
    assert math.isclose(c["scores"]["w_belief2"], ((0.90 - 1.01) / 0.02 + (1.00 - 1.01) / 0.02 + 2 * (2.02 - 2.02) / 0.04) / 2)
