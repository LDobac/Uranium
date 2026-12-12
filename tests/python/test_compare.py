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

EXPECTED_CHANGES = {
    "base_s1": set(),
    "base_s2": set(),
    "enc4x512": {"net.entity.d_model", "net.entity.heads", "net.entity.ffn"},
    "enc6x512": {"net.entity.d_model", "net.entity.heads", "net.entity.ffn", "net.entity.layers"},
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
        assert (cfg.lanes, cfg.steps, cfg.segment, cfg.total, cfg.warmup) == (4, 1024, 16, 2442, 122)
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
    assert set(took) == {"net.entity.d_model", "net.entity.heads", "net.entity.ffn", "train.belief"}
    c, dc, nc = train.load_config(tmp_path / "combo.toml")
    assert c.belief == 0.5 and c.seed == 1 and nc == na and dc == da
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

    def metrics(self, name, kind):
        return self.table.get((name, kind))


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
    t[("belief_s", cmp.GATE_END)] = _m(explicit=1.01, belief=2.02)
    t[("belief_l", cmp.GATE_END)] = _m(explicit=0.90, belief=2.20)
    t[("w_belief05", cmp.GATE_MID)] = _m(explicit=1.20, belief=2.20)
    t[("mix50", cmp.GATE_END)] = _m(explicit=1.01, belief=2.02)
    t[("mix50", cmp.GATE_SAMPLE)] = _m(explicit=1.40, belief=2.02)
    t[("mix50_s2", cmp.GATE_END)] = _m(explicit=1.01, belief=2.02)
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
    assert tab["adopted"] == ["enc4x512", "mix50"] and tab["combo"]["cells"] == ["enc4x512", "mix50"]
    due = {d["cell"] for d in tab["due"]}
    assert {"belief_s_s2", "enc6x512", "mix25", "w_recon01", "w_recon1", "belief_prepend", "belief_cross5", "w_belief2"} <= due
    assert not due & {"enc4x512", "enc4x512_s2", "w_belief05", "belief_l", "mix50", "mix50_s2", "base_s1", "base_s2"}
    assert any("K498" in d["why"] for d in tab["due"])
    tab2 = cmp.build_table(plan, ROOT, _Fake(tmp_path, t), k480_changed=False)
    due2 = {d["cell"] for d in tab2["due"]}
    assert not due2 & {"w_recon01", "w_recon1"} and not any("K498" in d["why"] for d in tab2["due"])
    md = cmp.markdown(tab)
    assert "| enc4x512 | encoder |" in md and "채택" in md and "mix50" in md.split("표본 섞기 칸")[1]
    t[("mix50", cmp.GATE_SAMPLE)] = _m(explicit=1.51, belief=2.02)
    tab3 = cmp.build_table(plan, ROOT, _Fake(tmp_path, t))
    assert "mix25" not in {d["cell"] for d in tab3["due"]} and {r["cell"]: r for r in tab3["rows"]}["mix50"]["adopt"] is False
