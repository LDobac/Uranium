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
Z = np.linspace(-1.0, 1.0, 8)
HALF = 0.0095

EXPECTED_CHANGES = {
    "base": set(),
    "base_rt": set(),
    "enc4x512": {"net.entity.d_model", "net.entity.heads", "net.entity.ffn", "train.segment"},
    "enc6x512": {"net.entity.d_model", "net.entity.heads", "net.entity.ffn", "net.entity.layers", "train.segment"},
    "belief_s": {"net.belief.size", "train.g_grad_cut"},
    "belief_l": {"net.belief.size"},
    "belief_prepend": {"net.belief.cond"},
    "belief_cross5": {"net.belief.cond"},
    "w_belief2": {"train.belief"},
    "w_recon01": {"train.recon"},
    "w_recon1": {"train.recon"},
    "mix50": {"train.belief_mix"},
    "mix25": {"train.belief_mix"},
    "enc_partnorm": {"net.summary.part_norm"},
    "base_corenorm": {"train.g_grad_cut", "train.mem_grad_clip", "net.core.gru_norm", "net.core.gru_form", "net.core.inp_norm"},
}
CONTROL_REF = {"mix50", "mix25", "belief_prepend"}


def test_compare_cell_configs_k203_k261_k323_k495_k497_k529_k531_k532_k533_k535_k585_032_r37():
    from uranium import train
    from uranium.kernels.attention import HEAD_DIM
    from uranium.model.config import InputDims, new_net_config

    plan = cmp.load_plan(CELLS)
    assert {c.name for c in plan.cells} == set(EXPECTED_CHANGES)
    assert plan.base == "base" and not (ROOT / "config" / "compare" / "base_s2.toml").exists()
    out = cmp.check_plan(plan, ROOT)
    assert {k: v["problems"] for k, v in out.items() if v["problems"]} == {}
    grad = "train.grad_terms_every"
    assert {k: set(v["changes"]) - {grad} for k, v in out.items()} == EXPECTED_CHANGES
    assert all(out[c.name]["changes"][grad] == [500, 0] for c in plan.cells if c.axis not in ("base", cmp.REPRO) and not c.ref)
    assert {c.name for c in plan.cells if c.ref == "base_corenorm"} == CONTROL_REF and plan.by_name()["base_corenorm"].axis == cmp.CONTROL
    assert plan.by_name()["belief_prepend"].when == "if_rejected" and plan.by_name()["belief_prepend"].after == "belief_cross5"
    ctl = out["base_corenorm"]["changes"]
    assert ctl["train.mem_grad_clip"] == [0.0, 0.001] and ctl["net.core.gru_form"] == ["split", "dreamer"] and ctl["net.core.gru_norm"] == ctl["net.core.inp_norm"] == [False, True]
    assert out["base"]["changes"] == out["base_rt"]["changes"] == {} and "w_belief05" not in out and plan.repro() == "base_rt"
    assert plan.repro_update == 814 and plan.by_name()["base_rt"].config == plan.by_name()["base"].config
    assert out["w_belief2"]["changes"]["train.belief"] == [1.0, 2.0]
    assert out["w_recon01"]["changes"]["train.recon"] == [0.5, 0.1] and out["w_recon1"]["changes"]["train.recon"] == [0.5, 1.0]
    assert out["mix50"]["changes"]["train.belief_mix"] == [0.0, 0.5] and out["mix25"]["changes"]["train.belief_mix"] == [0.0, 0.25]
    assert out["enc6x512"]["changes"]["net.entity.layers"] == [4, 6] and out["enc4x512"]["changes"]["net.entity.d_model"] == [384, 512]
    assert out["enc4x512"]["changes"]["train.segment"] == out["enc6x512"]["changes"]["train.segment"] == [16, 8]
    assert out["belief_s"]["changes"]["train.g_grad_cut"] == [0, 16] and all("train.g_grad_cut" not in v["changes"] for k, v in out.items() if k not in ("belief_s", "base_corenorm"))
    assert out["belief_s"]["changes"]["net.belief.size"] == ["M", "S"] and out["belief_cross5"]["changes"]["net.belief.cond"] == ["cross", "cross5"]
    by = plan.by_name()
    assert by["enc6x512"].when == "if_adopted" and by["enc6x512"].after == "enc4x512"
    assert by["mix25"].when == "if_truth_worse" and by["mix25"].after == "mix50"
    assert by["w_recon01"].when == by["w_recon1"].when == "if_k480_changed"
    assert by["belief_prepend"].tie == by["belief_s"].tie == cmp.TIE_ADOPT
    assert by["belief_cross5"].tie == by["belief_l"].tie == cmp.TIE_KEEP
    assert not by["enc4x512"].same_encoder and not by["enc6x512"].same_encoder and not by["enc_partnorm"].same_encoder
    assert out["enc_partnorm"]["changes"]["net.summary.part_norm"] == [False, True] and by["enc_partnorm"].axis == "encoder_norm"
    order = sorted(plan.cells, key=lambda c: c.order)
    assert [c.name for c in order[:2]] == ["base", "base_rt"] and [c.order for c in order] == list(range(1, len(order) + 1))
    for c in plan.cells:
        cfg, data, net = train.load_config(ROOT / c.config)
        assert cfg.seed == 1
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
    ("enc4x512", "seed = 1", "seed = 2", "train.seed"),
    ("belief_l", 'size = "L"', 'size = "M"', "no change"),
    ("belief_s", "lr = 0.0003", "lr = 0.0001", "lr"),
    ("w_belief2", "grad_terms_every = 0", "grad_terms_every = 500", "grad_terms_every"),
    ("mix50", "belief_mix = 0.5", "belief_mix = 0.0", "no change from base_corenorm"),
    ("mix50", "inp_norm = true", "inp_norm = false", "core norm keys"),
    ("mix50", "mem_grad_clip = 0.001", "mem_grad_clip = 0.002", "train.mem_grad_clip"),
])
def test_compare_check_finds_bad_cell(tmp_path, name, old, new, want):
    plan = _copy_cells(tmp_path, (name, old, new))
    out = cmp.check_plan(plan, tmp_path)
    bad = {k: v["problems"] for k, v in out.items() if v["problems"]}
    assert list(bad) == [name] and any(want in p for p in bad[name])


def _m(**vals):
    return {k: (v, v + 0.01 * Z) for k, v in vals.items()}


def _b(**vals):
    return {k: (v, np.full(8, v)) for k, v in vals.items()}


def test_compare_judge_adopt_rule_k203_k205_k206_k529():
    b = _b(explicit=1.00, belief=2.00)
    j = cmp.judge(_m(explicit=0.95, belief=2.005), b, cmp.MAIN)
    assert j["explicit"]["verdict"] == cmp.BETTER and j["belief"]["verdict"] == cmp.WITHIN
    assert math.isclose(j["explicit"]["noise"], HALF) and math.isclose(j["explicit"]["diff"], -0.05) and j["explicit"]["base"] == 1.00
    assert math.isclose(j["explicit"]["boot_lo"], -0.05 - HALF) and math.isclose(j["explicit"]["boot_hi"], -0.05 + HALF)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP) is True
    j = cmp.judge(_m(explicit=0.95, belief=2.05), b, cmp.MAIN)
    assert j["belief"]["verdict"] == cmp.WORSE and cmp.adopt_rule(j, cmp.TIE_ADOPT) is False
    j = cmp.judge(_m(explicit=1.005, belief=2.005), b, cmp.MAIN)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP) is False and cmp.adopt_rule(j, cmp.TIE_ADOPT) is True
    j = cmp.judge(_m(explicit=1.005), b, cmp.MAIN)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP) is None


def test_compare_noise_is_paired_bootstrap_k321_k529():
    base = {"explicit": (1.00, 1.00 + 0.05 * Z)}
    paired = cmp.judge({"explicit": (1.02, 1.02 + 0.05 * Z)}, base, ("explicit",))["explicit"]
    assert paired["verdict"] == cmp.WORSE and math.isclose(paired["boot_lo"], 0.02) and math.isclose(paired["noise"], 0.0, abs_tol=1e-12)
    crossed = cmp.judge({"explicit": (1.02, 1.02 + 0.05 * Z[::-1])}, base, ("explicit",))["explicit"]
    assert crossed["verdict"] == cmp.WITHIN and crossed["boot_lo"] < 0 < crossed["boot_hi"] and math.isclose(crossed["noise"], 0.095)
    skew = cmp.judge({"explicit": (1.0, np.r_[np.full(7, 1.001), 0.9])}, _b(explicit=1.0), ("explicit",))["explicit"]
    assert skew["verdict"] == cmp.WITHIN and skew["boot_hi"] > 0 > skew["boot_lo"]
    gone = cmp.judge({"explicit": (1.0, np.full(8, np.nan))}, _b(explicit=1.0), ("explicit",))["explicit"]
    assert gone["verdict"] == "unknown" and gone["boot_excludes_0"] is None
    assert "K529" in cmp.NOISE_RULE and "half width" in cmp.NOISE_RULE


def test_compare_bootstrap_draws_whole_games_k529():
    g1, g2, g3, br = ("A" * 64, "b" * 64, "c" * 64, "d" * 64)
    units = [{"rep": g1, "persp": 0, "src": "ladder"}, {"rep": g1, "persp": 1, "src": "ladder"}, {"rep": g2, "persp": 0, "src": "bot"},
             {"rep": br, "persp": 0, "src": "branch", "trunk": g2.upper()}, {"rep": g3, "persp": 1, "src": "bot", "trunk": g2}]
    assert [cmp.game_of(u) for u in units] == [g1.lower(), g1.lower(), g2, g2, g3]
    w = cmp.game_weights(units, 50, 0)
    assert w.shape == (50, 5) and np.array_equal(w[:, 0], w[:, 1]) and np.array_equal(w[:, 2], w[:, 3])
    assert np.allclose(w[:, [0, 2, 4]].sum(1), 3) and not np.array_equal(w[:, 0], w[:, 4])
    with pytest.raises(ValueError, match="trunk"):
        cmp.game_of({"rep": br, "persp": 0, "src": "branch", "trunk": None})
    assert "game" in cmp.NOISE_RULE and "both perspectives" in cmp.NOISE_RULE


def test_compare_threshold_max_noise_and_repro_k533():
    b = _b(explicit=1.00, belief=2.00)
    c = _m(explicit=1.05, belief=1.95)
    j = cmp.judge(c, b, cmp.MAIN)
    assert j["explicit"]["verdict"] == cmp.WORSE and j["belief"]["verdict"] == cmp.BETTER and j["explicit"]["repro"] is None
    j = cmp.judge(c, b, cmp.MAIN, {"explicit": 0.06, "belief": 0.01})
    assert j["explicit"]["verdict"] == cmp.WITHIN and math.isclose(j["explicit"]["noise"], 0.06) and math.isclose(j["explicit"]["noise_boot"], HALF)
    assert j["belief"]["verdict"] == cmp.BETTER and math.isclose(j["belief"]["noise"], 0.01)
    j = cmp.judge(c, b, cmp.MAIN, {"belief": 0.06})
    assert j["explicit"]["verdict"] == cmp.WORSE and j["explicit"]["repro"] is None and j["belief"]["verdict"] == cmp.WITHIN
    assert cmp.judge(_m(explicit=1.005), _b(explicit=1.0), ("explicit",), {"explicit": 0.0})["explicit"]["verdict"] == cmp.WITHIN
    assert cmp.repro_diff(None, b) is None
    rd = cmp.repro_diff(_b(explicit=1.02, belief=1.99), b)
    assert math.isclose(rd["explicit"], 0.02) and math.isclose(rd["belief"], 0.01)
    assert "K533" in cmp.NOISE_RULE and "max(noise width, reproduction" in cmp.NOISE_RULE


def test_compare_explicit_drops_outcome_term_k534():
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    es, ec = rng.uniform(0.5, 1.5, (4, 3, 4)), np.ones((4, 3, 4))
    one = np.ones(4)
    acc = {"exp_sum": es, "exp_cnt": ec, "bel_sum": one, "bel_cnt": one, "rec_sum": one, "rec_cnt": one}
    run = SimpleNamespace(acc=acc, units=[{"rep": f"g{i}", "persp": 0} for i in range(4)])
    m = cmp.run_metrics(run, cmp.game_weights(run.units, 20, 0))
    per = es.sum(0) / ec.sum(0)
    assert math.isclose(m["explicit"][0], per[:, :3].sum(-1).mean()) and math.isclose(m["explicit_all"][0], per.sum(-1).mean())
    assert math.isclose(m["explicit_all"][0] - m["explicit"][0], m["outcome"][0]) and m["explicit"][1].shape == (20,)
    assert cmp.EXPLICIT_TERMS == ("priv", "self", "event") and "explicit_all" in cmp.AUX and "K534" in cmp.EXPLICIT_RULE


def test_compare_repro_cell_keeps_base_config_k533(tmp_path):
    shutil.copytree(ROOT / "config" / "compare", tmp_path / "config" / "compare")
    p = tmp_path / cmp.CELLS
    text = p.read_text(encoding="utf-8")
    old = 'name = "base_rt"\nconfig = "config/compare/base.toml"'
    assert old in text
    p.write_text(text.replace(old, 'name = "base_rt"\nconfig = "config/compare/w_belief2.toml"'), encoding="utf-8")
    out = cmp.check_plan(cmp.load_plan(p), tmp_path)
    assert [k for k, v in out.items() if v["problems"]] == ["base_rt"] and any("K533" in x for x in out["base_rt"]["problems"])
    p.write_text(text.replace("repro_update = 814", "repro_update = 600"), encoding="utf-8")
    out = cmp.check_plan(cmp.load_plan(p), tmp_path)
    assert [k for k, v in out.items() if v["problems"]] == ["base_rt"] and any("repro_update" in x for x in out["base_rt"]["problems"])
    p.write_text(text.replace("repro_update = 814\n", ""), encoding="utf-8")
    with pytest.raises(ValueError, match="repro_update"):
        cmp.load_plan(p)
    p.write_text(text + '\n[[cell]]\nname = "base_rt2"\nconfig = "config/compare/base.toml"\naxis = "repro"\norder = 99\n', encoding="utf-8")
    with pytest.raises(ValueError, match="at most one"):
        cmp.load_plan(p)


def test_compare_control_cell_ref_k585_k587(tmp_path):
    out = cmp.check_plan(_copy_cells(tmp_path / "c", ("base_corenorm", "belief = 1.0", "belief = 2.0")), tmp_path / "c")
    assert any("control cell changes judged keys" in x for x in out["base_corenorm"]["problems"])
    out = cmp.check_plan(_copy_cells(tmp_path / "e", ("enc4x512", "grad_terms_every = 0", "grad_terms_every = 0\n\n[net.core]\ngru_norm = true")), tmp_path / "e")
    assert [k for k, v in out.items() if v["problems"]] == ["enc4x512"] and "core norm keys" in out["enc4x512"]["problems"][0]
    text = CELLS.read_text(encoding="utf-8")
    old = 'order = 10\nref = "base_corenorm"'
    assert old in text
    (tmp_path / "bad_ref.toml").write_text(text.replace(old, 'order = 10\nref = "base"'), encoding="utf-8")
    with pytest.raises(ValueError, match="control cell"):
        cmp.load_plan(tmp_path / "bad_ref.toml")
    (tmp_path / "ctl_ref.toml").write_text(text.replace('axis = "control"\n', 'axis = "control"\nref = "base_corenorm"\n'), encoding="utf-8")
    with pytest.raises(ValueError, match="no ref"):
        cmp.load_plan(tmp_path / "ctl_ref.toml")
    plan = cmp.load_plan(CELLS)
    assert plan.ref_of("mix50") == "base_corenorm" and plan.ref_of("belief_cross5") == "base" and plan.ref_of("combo") == "base"
    t = {("base", cmp.GATE_END): _b(explicit=1.00, belief=2.00, latent=0.50), ("base", cmp.GATE_SAMPLE): _b(explicit=1.50),
         ("mix50", cmp.GATE_END): _m(explicit=1.00, belief=2.005, latent=0.505), ("mix50", cmp.GATE_SAMPLE): _m(explicit=1.40),
         ("belief_cross5", cmp.GATE_END): _m(explicit=1.00, belief=2.20, latent=0.505)}
    tab = cmp.build_table(plan, ROOT, _Fake(tmp_path, t))
    rows = {r["cell"]: r for r in tab["rows"]}
    assert "end" not in rows["mix50"] and rows["mix50"]["adopt"] is None and rows["mix50"]["ref"] == "base_corenorm"
    assert rows["belief_cross5"]["adopt"] is False and rows["belief_cross5"]["ref"] == "base"
    due = {d["cell"]: d["why"] for d in tab["due"]}
    assert "K585" in due["base_corenorm"] and "K587" in due["belief_prepend"]
    t[("base_corenorm", cmp.GATE_END)], t[("base_corenorm", cmp.GATE_SAMPLE)] = t[("base", cmp.GATE_END)], t[("base", cmp.GATE_SAMPLE)]
    t[("base", cmp.GATE_END)] = _b(explicit=0.50, belief=1.00, latent=0.25)
    rows = {r["cell"]: r for r in cmp.build_table(plan, ROOT, _Fake(tmp_path, t))["rows"]}
    assert rows["mix50"]["adopt"] is True and rows["mix50"]["end"]["explicit"]["verdict"] == cmp.WITHIN
    assert "adopt" not in rows["base_corenorm"] and rows["base_corenorm"][cmp.GATE_END]["explicit"] == 1.00


def test_compare_mix_and_mid_stop_k496_k497_k529():
    b = _b(explicit=1.00, belief=2.00)
    s = _b(explicit=1.50)
    truth_ok = cmp.judge(_m(explicit=1.005, belief=2.005), b, cmp.MAIN)
    truth_bad = cmp.judge(_m(explicit=1.10, belief=2.005), b, cmp.MAIN)
    sample_better = cmp.judge(_m(explicit=1.40), s, ("explicit",))
    gap = cmp.mix_gap(_m(explicit=1.005, belief=2.005), _m(explicit=1.40), b, s)
    assert cmp.mix_rule(gap, cmp.half_rule(truth_ok, sample_better), truth_ok) is True
    assert cmp.mix_rule(gap, cmp.half_rule(truth_bad, sample_better), truth_bad) is False
    assert cmp.mid_stop(cmp.judge(_m(explicit=1.10, belief=2.20), b, cmp.MAIN)) is True
    assert cmp.mid_stop(cmp.judge(_m(explicit=1.10, belief=2.005), b, cmp.MAIN)) is False
    assert cmp.mid_stop(cmp.judge(_m(explicit=0.90, belief=2.20), b, cmp.MAIN)) is False


def test_compare_plan_one_base_cell_k529(tmp_path):
    text = CELLS.read_text(encoding="utf-8")
    assert 'base = "base"' in text and "base_s2" not in text
    (tmp_path / "two.toml").write_text(text.replace('base = "base"', 'base = ["base", "base_s2"]'), encoding="utf-8")
    with pytest.raises(ValueError, match="one base cell"):
        cmp.load_plan(tmp_path / "two.toml")
    extra = '\n[[cell]]\nname = "base_s2"\nconfig = "config/compare/base.toml"\naxis = "base"\norder = 99\n'
    (tmp_path / "extra.toml").write_text(text + extra, encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        cmp.load_plan(tmp_path / "extra.toml")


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


def test_compare_combine_k263_no_seed_rerun_k529_k535(tmp_path):
    from uranium import train

    src = ROOT / "config" / "compare"
    assert not hasattr(cmp, "derive")
    with pytest.raises(SystemExit):
        cmp.main(["derive", "--src", str(src / "enc4x512.toml"), "--seed", "2", "--out", str(tmp_path / "x.toml")])
    _, da, na = train.load_config(src / "enc4x512.toml")
    took = cmp.combine(src / "base.toml", [src / "enc4x512.toml", src / "w_belief2.toml"], tmp_path / "combo.toml")
    assert set(took) == {"net.entity.d_model", "net.entity.heads", "net.entity.ffn", "train.segment", "train.belief", "train.grad_terms_every"}
    c, dc, nc = train.load_config(tmp_path / "combo.toml")
    assert c.belief == 2.0 and c.grad_terms_every == 0 and c.seed == 1 and c.segment == 8 and nc == na and dc == da
    with pytest.raises(ValueError):
        cmp.combine(src / "base.toml", [src / "mix50.toml", src / "mix25.toml"], tmp_path / "bad.toml")
    with open(tmp_path / "combo.toml", "rb") as f:
        assert tomllib.load(f)["net"]["entity"]["d_model"] == 512


def _log(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _curve(n, f=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return [{"update": u, "loss": 5.0 - 0.01 * u + f * rng.normal(), "wm": 3.0 - 0.005 * u, "belief": 2.0, "recon": 1.0, "update_s": 27.0 + (u % 3),
             "max_alloc_gib": 10.0 + u / 1000} for u in range(1, n + 1)]


def test_compare_resume_check_reports_only_d33_k530(tmp_path):
    ref = _curve(40)
    _log(tmp_path / "ref.jsonl", ref)
    _log(tmp_path / "cut.jsonl", ref[:30] + [{**r, "loss": r["loss"] + 9} for r in ref[30:33]] + ref[25:])
    out = cmp.resume_check(tmp_path / "cut.jsonl", tmp_path / "ref.jsonl")
    assert out["updates"] == 40 and out["loss"]["bit_equal"] and "within" not in out
    _log(tmp_path / "bad.jsonl", ref[:30] + [{**r, "loss": r["loss"] + 1} for r in ref[30:]])
    out = cmp.resume_check(tmp_path / "bad.jsonl", tmp_path / "ref.jsonl")
    assert math.isclose(out["loss"]["mean_diff"], 10 / 40) and math.isclose(out["loss"]["max_diff"], 1.0)
    assert "within" not in out and "within" not in out["loss"] and out["wm"]["bit_equal"]
    assert cmp.resume_check(tmp_path / "bad.jsonl", tmp_path / "ref.jsonl", upto=30)["loss"]["bit_equal"]
    _log(tmp_path / "gap.jsonl", ref[:10] + ref[12:])
    with pytest.raises(ValueError):
        cmp.resume_check(tmp_path / "gap.jsonl", tmp_path / "ref.jsonl")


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
        self.cache = {}

    def metrics(self, name, kind):
        return self.table.get((name, kind))

    def quality(self, name):
        return self.table.get((name, "quality"))


def _q(v):
    return _m(**{f"q.{s}.{k}": v for s in cmp.Q_SETS for k in cmp.Q_MEASURES})


def _qb(v):
    return _b(**{f"q.{s}.{k}": v for s in cmp.Q_SETS for k in cmp.Q_MEASURES})


def test_compare_table_flow_k203_k263_k495_k496_k497_k529_k532_k533_k538(tmp_path):
    t = {}
    for kind in (cmp.GATE_END, cmp.GATE_MID):
        t[("base", kind)] = _b(explicit=1.00, explicit_all=1.20, belief=2.00, latent=0.5, game_values=0.7, event=0.1, outcome=0.2, recon=0.3)
    t[("base", cmp.GATE_SAMPLE)] = _b(explicit=1.50, belief=2.00)
    for kind in (cmp.GATE_END, cmp.GATE_MID, cmp.GATE_SAMPLE):
        t[("base_corenorm", kind)] = t[("base", kind)]
    t[("enc4x512", cmp.GATE_END)] = _m(explicit=0.95, explicit_all=1.15, belief=2.005, latent=0.9, game_values=0.6, event=0.1, outcome=0.2, recon=0.3)
    t[("belief_s", cmp.GATE_END)] = _m(explicit=1.005, belief=2.005, latent=0.505)
    t[("belief_l", cmp.GATE_END)] = _m(explicit=0.90, belief=2.20)
    t[("base", "quality")], t[("belief_s", "quality")] = _qb(0.10), _q(0.105)
    t[("w_belief2", cmp.GATE_MID)] = _m(explicit=1.20, belief=2.20)
    t[("mix50", cmp.GATE_END)] = _m(explicit=1.005, belief=2.005, latent=0.505)
    t[("mix50", cmp.GATE_SAMPLE)] = {"explicit": (1.40, 1.40 + 0.01 * Z[::-1]), "belief": (2.005, 2.005 + 0.01 * Z)}
    (tmp_path / "enc4x512").mkdir()
    (tmp_path / "enc4x512" / cmp.TRAIN_LOG).write_text("".join(json.dumps(r) + "\n" for r in _curve(200)), encoding="utf-8")
    plan = cmp.load_plan(CELLS)
    tab = cmp.build_table(plan, ROOT, _Fake(tmp_path, t), k480_changed=True, extra={"belief_s": {"bc250_sample_ms": 120.0}})
    rows = {r["cell"]: r for r in tab["rows"]}
    assert rows["enc4x512"]["adopt"] and "latent" not in rows["enc4x512"]["end"]
    assert rows["enc4x512"]["end"]["explicit_all"]["value"] == 1.15 and rows["enc4x512"]["end"]["outcome"]["verdict"] == cmp.WITHIN
    assert not any(k in r for r in rows.values() for k in ("seed2", "adopt_seed1"))
    assert rows["enc4x512"]["train"]["updates"] == 200 and rows["belief_s"]["bc250_sample_ms"] == 120.0
    assert rows["belief_s"]["adopt"] is True and rows["belief_s"]["quality"]["verdict"] == cmp.WITHIN
    assert rows["belief_l"]["adopt"] is False and rows["belief_l"]["end"]["belief"]["verdict"] == cmp.WORSE
    assert rows["w_belief2"]["mid"]["stop"] and rows["w_belief2"]["adopt"] is False
    assert rows["mix50"]["adopt"] and rows["mix50"]["truth_worse"] is False and "adopt" not in rows["base_rt"]
    assert tab["adopted"] == ["enc4x512", "belief_s", "mix50"] and tab["combo"]["cells"] == ["enc4x512", "belief_s", "mix50"] and tab["combo"]["run"]
    assert "combo" not in {d["cell"] for d in tab["due"]} and "belief_cross5" in tab["combo"]["waiting"] and "belief_prepend" not in tab["combo"]["waiting"]
    assert rows["mix50"]["ref"] == "base_corenorm" and rows["enc4x512"]["ref"] == "base" and cmp.GATE_END in rows["base_corenorm"] and "adopt" not in rows["base_corenorm"]
    assert not any("_s2" in c for c in tab["combo"]["waiting"]) and not any("_s2" in d["cell"] or "derive" in d for d in tab["due"])
    assert rows["belief_l"]["quality"]["judge"] is None
    assert cmp.GATE_END in rows["base"] and rows["base"]["quality"]["q.human.crps"] == 0.10
    assert tab["repro"] == {"cell": "base_rt", "update": 814, "diff": None} and rows["enc4x512"]["end"]["explicit"]["repro"] is None
    fake = _Fake(tmp_path, t)
    cmp.build_table(plan, ROOT, fake)
    assert fake.expect["base"] == {cmp.GATE_MID: 1221, cmp.GATE_END: 2442, cmp.GATE_SAMPLE: 2442, cmp.GATE_REPRO: 814}
    assert set(fake.expect) == {c.name for c in plan.cells}
    due = {d["cell"] for d in tab["due"]}
    assert {"base_rt", "base", "enc6x512", "w_recon01", "w_recon1", "belief_cross5", "base_new"} <= due and not due & {"belief_prepend", "base_corenorm"}
    assert not due & {"enc4x512", "w_belief2", "belief_l", "belief_s", "mix50", "mix25", "w_belief05"}
    assert [d["cell"] for d in tab["due"]][:2] == ["base", "base_rt"] and all("K533" in d["why"] for d in tab["due"][:2])
    assert any("K498" in d["why"] and "seed 1 only" in d["why"] for d in tab["due"])
    tab2 = cmp.build_table(plan, ROOT, _Fake(tmp_path, t), k480_changed=False)
    due2 = {d["cell"] for d in tab2["due"]}
    assert not due2 & {"w_recon01", "w_recon1", "base_new"} and not any("K498" in d["why"] for d in tab2["due"])
    md = cmp.markdown(tab)
    assert "| enc4x512 | encoder |" in md and "채택" in md and "mix50" in md.split("표본 섞기 칸")[1]
    assert "승패 뺌" in md.splitlines()[0] and "승패 포함" in md.splitlines()[0] and "| base_rt | repro |" in md and "재현(K533)" in md
    assert "| belief_s | within | within |" in md.split("belief 축 칸")[1] and "①-9 없음" in md and "재현 차 없음" in md and "K534" in md
    assert "seed 1" not in md.splitlines()[0] and "K529" in md and "K529" in tab["rule"]["noise"] and "K533" in tab["rule"]["noise"]
    t[("base", cmp.GATE_REPRO)] = _b(explicit=1.00, belief=2.00)
    t[("base_rt", cmp.GATE_REPRO)] = _b(explicit=1.12, belief=2.00)
    tab4 = cmp.build_table(plan, ROOT, _Fake(tmp_path, t))
    r4 = {r["cell"]: r for r in tab4["rows"]}
    assert math.isclose(tab4["repro"]["diff"]["explicit"], 0.12) and tab4["repro"]["diff"]["belief"] == 0.0
    assert r4["enc4x512"]["end"]["explicit"]["verdict"] == cmp.WITHIN and r4["enc4x512"]["adopt"] is False
    assert not {"base_rt", "base"} & {d["cell"] for d in tab4["due"]} and "재현 차 없음" not in cmp.markdown(tab4)
    assert r4["mix50"]["sample"]["explicit"]["repro"] is None and r4["mix50"]["sample"]["explicit"]["verdict"] == cmp.BETTER and r4["mix50"]["adopt"]
    assert r4["mix50"]["end"]["explicit"]["repro"] == pytest.approx(0.12) and set(tab4["combo"]["cells"]) == {"belief_s", "mix50"}
    g4 = r4["mix50"]["gap"][cmp.GAP]
    assert g4["verdict"] == cmp.BETTER and math.isclose(tab4["combo"]["scores"]["mix50"], g4["diff"] / g4["noise"]) and math.isclose(g4["diff"], 0.395 - 0.50) and math.isclose(tab4["combo"]["scores"]["belief_s"], 0.005 / 0.12 + 0.005 / HALF)
    del t[("base", cmp.GATE_REPRO)], t[("base_rt", cmp.GATE_REPRO)]
    t[("mix50", cmp.GATE_SAMPLE)] = _m(explicit=1.505, belief=2.005)
    tab3 = cmp.build_table(plan, ROOT, _Fake(tmp_path, t))
    r3 = {r["cell"]: r for r in tab3["rows"]}["mix50"]
    assert r3["adopt"] is False and r3["truth_worse"] is True and r3["half"]["allow"] == 0.0 and "mix25" in {d["cell"] for d in tab3["due"]}
    t[("mix50", cmp.GATE_END)] = _m(explicit=1.10, belief=2.005, latent=0.505)
    tab5 = cmp.build_table(plan, ROOT, _Fake(tmp_path, t))
    assert {r["cell"]: r for r in tab5["rows"]}["mix50"]["truth_worse"] is True
    assert any(d["cell"] == "mix25" and "K590" in d["why"] for d in tab5["due"])
    del t[("mix50", cmp.GATE_END)], t[("mix50", cmp.GATE_SAMPLE)]
    t[("mix50", cmp.GATE_MID)] = _m(explicit=1.20, belief=2.20)
    tab6 = cmp.build_table(plan, ROOT, _Fake(tmp_path, t))
    r6 = {r["cell"]: r for r in tab6["rows"]}["mix50"]
    assert r6["mid"]["stop"] and r6["truth_worse"] is True and r6["adopt"] is False
    assert any(d["cell"] == "mix25" and "K590" in d["why"] for d in tab6["due"])


def test_compare_belief_quality_decides_within_nll_k205_k206_k259_k529(tmp_path):
    b = _b(explicit=1.00, belief=2.00)
    qb = _qb(0.10)
    keys = tuple(f"q.{s}.{k}" for s in cmp.Q_SETS for k in cmp.Q_MEASURES)
    j = cmp.judge(_m(explicit=1.005, belief=2.005), b, cmp.MAIN)
    assert j["belief"]["verdict"] == cmp.WITHIN
    better = cmp.quality_verdict(cmp.judge(_q(0.08), qb, keys))
    worse = cmp.quality_verdict(cmp.judge(_q(0.13), qb, keys))
    same = cmp.quality_verdict(cmp.judge(_q(0.105), qb, keys))
    assert (better, worse, same) == (cmp.BETTER, cmp.WORSE, cmp.WITHIN)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP, quality=better) is True
    assert cmp.adopt_rule(j, cmp.TIE_ADOPT, quality=worse) is False
    assert cmp.adopt_rule(j, cmp.TIE_ADOPT, quality=same) is True and cmp.adopt_rule(j, cmp.TIE_KEEP, quality=same) is False
    assert cmp.adopt_rule(j, cmp.TIE_ADOPT, quality="unknown") is None and cmp.quality_verdict(None) == "unknown"
    mixed = cmp.judge({**_q(0.105), "q.human.crps": _m(x=0.05)["x"], "q.human.brier": _m(x=0.2)["x"]}, qb, keys)
    assert cmp.quality_verdict(mixed) == cmp.WITHIN
    jb = cmp.judge(_m(explicit=1.005, belief=1.90), b, cmp.MAIN)
    assert cmp.adopt_rule(jb, cmp.TIE_KEEP, quality=worse) is True
    t = {("base", cmp.GATE_END): {**b, **_b(latent=0.5)}, ("base", "quality"): qb,
         ("belief_l", cmp.GATE_END): _m(explicit=1.005, belief=2.005, latent=0.505), ("belief_l", "quality"): _q(0.08),
         ("belief_s", cmp.GATE_END): _m(explicit=1.005, belief=2.005), ("belief_s", "quality"): _q(0.13),
         ("belief_prepend", cmp.GATE_END): _m(explicit=1.005, belief=2.005)}
    tab = cmp.build_table(cmp.load_plan(CELLS), ROOT, _Fake(tmp_path, t))
    rows = {r["cell"]: r for r in tab["rows"]}
    assert rows["belief_l"]["adopt"] is True and rows["belief_s"]["adopt"] is False
    assert rows["belief_prepend"]["adopt"] is None and rows["belief_prepend"]["quality"]["verdict"] == "unknown"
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
    d = tmp_path / "base" / cmp.GATE_END
    d.mkdir(parents=True)
    from uranium.diag.gate import measure as gm

    (d / gm.STATE).write_text(json.dumps({**good, "done": False}), encoding="utf-8")
    assert cmp._open_run(d, cmp.GATE_END, 2442) is None
    (d / gm.STATE).write_text(json.dumps({**good, "data": "test", "done": False}), encoding="utf-8")
    res = cmp.Results(tmp_path, 8, 0)
    res.expect["base"] = {cmp.GATE_END: 2442}
    with pytest.raises(ValueError, match="fixed validation subset"):
        res.metrics("base", cmp.GATE_END)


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
    for name, lanes, steps in (("base", 8, 256), ("mix25", 8, 256), ("mix50", 4, 1024), ("enc4x512", 8, 1024)):
        d = tmp_path / name / cmp.GATE_SAMPLE
        d.mkdir(parents=True)
        (d / gm.STATE).write_text(json.dumps({**meta, "cfg": {**cfg, "lanes": lanes, "steps": steps}}), encoding="utf-8")
    res = cmp.Results(tmp_path, 8, 0, VAL_TAG)
    assert res.run("base", cmp.GATE_SAMPLE) is None and res.run("mix25", cmp.GATE_SAMPLE) is None
    for name in ("mix50", "enc4x512"):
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


def test_compare_table_needs_the_plan_validation_subset_k521_k541(tmp_path):
    from uranium import train
    from uranium.diag.gate import measure as gm
    from uranium.diag.gate import round_eval
    from uranium.shard.hashlist import write_hash_list

    plan = cmp.load_plan(CELLS)
    data = tmp_path / "data"
    (data / plan.val_list).parent.mkdir(parents=True)
    write_hash_list(data / plan.val_list, ["a" * 64])
    state = tmp_path / "res" / "base" / cmp.GATE_END / gm.STATE
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"data": round_eval.list_tag(["b" * 64]), "cfg": {"cond": "truth", "latent": True}, "train_step": 2442, "done": False}),
                     encoding="utf-8")
    with pytest.raises(ValueError, match="not the validation subset"):
        cmp.main(["table", "--cells", str(CELLS), "--root", str(tmp_path / "res"), "--data-root", str(data), "--cfg-root", str(ROOT)])
    good = {"data": round_eval.list_tag(["a" * 64]), "cfg": {"cond": "truth", "latent": True}, "train_step": 2442, "done": False}
    state.write_text(json.dumps(good), encoding="utf-8")
    table = ["table", "--cells", str(CELLS), "--root", str(tmp_path / "res"), "--data-root", str(data), "--cfg-root", str(ROOT)]
    with pytest.raises(ValueError, match="does not record"):
        cmp.main(table)
    cfg, _, net = train.load_config(ROOT / plan.by_name()[plan.base].config)
    tc, tn = json.loads(json.dumps(asdict(cfg))), json.loads(json.dumps(net))
    old = {k: v for k, v in tc.items() if k != "adam_eps"}
    state.write_text(json.dumps({**good, "train_config": old, "train_net": tn}), encoding="utf-8")
    with pytest.raises(ValueError, match="another config"):
        cmp.main(table)
    state.write_text(json.dumps({**good, "train_config": tc, "train_net": tn}), encoding="utf-8")
    assert cmp.main(table) == 0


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


def test_compare_x_loss_vetoes_same_encoder_k502_k529(tmp_path):
    b = _b(explicit=1.00, belief=2.00, latent=0.50)
    keys = cmp.MAIN + ("latent",)
    j = cmp.judge(_m(explicit=0.95, belief=2.005, latent=0.60), b, keys)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP) is True and cmp.adopt_rule(j, cmp.TIE_KEEP, x=True) is False
    j = cmp.judge(_m(explicit=1.005, belief=2.005, latent=0.40), b, keys)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP, x=True) is False and cmp.adopt_rule(j, cmp.TIE_ADOPT, x=True) is True
    j = cmp.judge(_m(explicit=0.95, belief=2.005), b, keys)
    assert cmp.adopt_rule(j, cmp.TIE_KEEP, x=True) is None
    s = _b(explicit=1.50)
    jt = cmp.judge(_m(explicit=1.005, belief=2.005, latent=0.60), b, keys)
    js = cmp.judge(_m(explicit=1.40), s, ("explicit",))
    gap = cmp.mix_gap(_m(explicit=1.005, belief=2.005), _m(explicit=1.40), b, s)
    h = cmp.half_rule(jt, js)
    assert cmp.mix_rule(gap, h, jt) is True and cmp.mix_rule(gap, h, jt, x=True) is False
    bad_x = _m(explicit=0.95, belief=1.90, latent=0.60)
    t = {("base", cmp.GATE_END): b, ("belief_l", cmp.GATE_END): bad_x, ("enc4x512", cmp.GATE_END): bad_x, ("w_belief2", cmp.GATE_END): bad_x}
    tab = cmp.build_table(cmp.load_plan(CELLS), ROOT, _Fake(tmp_path, t))
    rows = {r["cell"]: r for r in tab["rows"]}
    assert rows["belief_l"]["adopt"] is False and rows["w_belief2"]["adopt"] is False
    assert rows["enc4x512"]["adopt"] is True and "latent" not in rows["enc4x512"]["end"]
    assert "K502" in tab["rule"]["x_loss"]
    with pytest.raises(SystemExit):
        cmp.main(["table", "--root", str(tmp_path), "--x-in-rule"])


def _row(cell, axis, v):
    return {"cell": cell, "axis": axis, "end": cmp.judge(_m(explicit=v, belief=2.005), _b(explicit=1.00, belief=2.00), cmp.MAIN)}


def test_compare_combo_best_per_axis_k503():
    assert cmp.combo_cells([]) is None
    one = cmp.combo_cells([_row("belief_s", "belief_size", 0.97), _row("belief_l", "belief_size", 0.90)])
    assert not one["run"] and one["best"] == {"belief_size": "belief_l"} and one["dropped"] == ["belief_s"]
    rows = [_row("enc4x512", "encoder", 0.96), _row("belief_s", "belief_size", 0.97), _row("belief_l", "belief_size", 0.90),
            _row("w_belief2", "weight_belief", 0.95), _row("w_belief05", "weight_belief", 0.95)]
    c = cmp.combo_cells(rows)
    assert c["run"] and c["cells"] == ["enc4x512", "belief_l", "w_belief2"] and c["best"]["belief_size"] == "belief_l"
    assert set(c["dropped"]) == {"belief_s", "w_belief05"} and c["scores"]["belief_l"] < c["scores"]["belief_s"]
    md = cmp.markdown({"rows": [], "due": [], "combo": c})
    assert "사용자 판단 필요" not in md and "enc4x512 + belief_l + w_belief2" in md and "K517" in md and "대기" not in md


def test_compare_combine_from_table_and_judge_combo_k503_k529(tmp_path):
    from uranium import train

    t = {("base", cmp.GATE_END): _b(explicit=1.00, belief=2.00, latent=0.50)}
    good = _m(explicit=0.95, belief=2.005, latent=0.505)
    for n in ("enc4x512", "w_recon01"):
        t[(n, cmp.GATE_END)] = good
    plan = cmp.load_plan(CELLS)
    plan.cells = [c if c.when == "always" else cmp.Cell(**{**asdict(c), "when": "always"}) for c in plan.cells if c.name in {"base", "enc4x512", "w_recon01", "w_recon1"}]
    root = tmp_path / "R"
    tab = cmp.build_table(plan, ROOT, _Fake(root, t))
    assert tab["combo"]["cells"] == ["enc4x512", "w_recon01"] and tab["combo"]["waiting"] == ["w_recon1"]
    assert [d["cell"] for d in tab["due"]] == ["w_recon1"] and "대기: 남은 칸 w_recon1" in cmp.markdown(tab)
    t[("w_recon1", cmp.GATE_END)] = _m(explicit=0.90, belief=2.005, latent=0.505)
    tab = cmp.build_table(plan, ROOT, _Fake(root, t))
    assert tab["combo"]["cells"] == ["enc4x512", "w_recon1"] and tab["combo"]["dropped"] == ["w_recon01"] and tab["combo"]["waiting"] == []
    assert [d["cell"] for d in tab["due"]] == ["combo"] and tab["due"][0]["combine"]["out"] == str(root / cmp.COMBO / cmp.COMBO_CONFIG)
    root.mkdir()
    (root / "table.json").write_text(json.dumps(tab, default=float), encoding="utf-8")
    out = root / cmp.COMBO / cmp.COMBO_CONFIG
    assert cmp.main(["combine", "--base", str(ROOT / "config/compare/base.toml"), "--table", str(root / "table.json"), "--cfg-root", str(ROOT),
                     "--out", str(out)]) == 0
    c, _, _ = train.load_config(out)
    assert c.recon == 1.0 and c.seed == 1 and tomllib.loads(out.read_text(encoding="utf-8"))["net"]["entity"]["d_model"] == 512
    fake = _Fake(root, t)
    tab = cmp.build_table(plan, ROOT, fake)
    assert {d["cell"] for d in tab["due"]} >= {"combo"} and "combine" not in {d["cell"]: d for d in tab["due"]}["combo"]
    assert fake.expect_digest[cmp.COMBO] == cmp.config_digest_of(out) and cmp.COMBO in fake.expect
    assert fake.expect_digest.keys() == {c.name for c in plan.cells} | {cmp.COMBO}
    assert all(fake.expect_digest[c.name] == cmp.config_digest_of(ROOT / c.config) for c in plan.cells)
    t[(cmp.COMBO, cmp.GATE_END)] = _m(explicit=0.85, belief=2.005, latent=0.9)
    tab = cmp.build_table(plan, ROOT, _Fake(root, t))
    row = {r["cell"]: r for r in tab["rows"]}[cmp.COMBO]
    assert row["combo_of"] == ["enc4x512", "w_recon1"] and row["adopt"] is True and not row["same_encoder"] and "latent" not in row["end"]
    assert tab["combo"]["adopt"] is True and tab["adopted"] == ["enc4x512", "w_recon01", "w_recon1"] and tab["due"] == []
    t[("w_recon1", cmp.GATE_END)] = good
    t[("w_recon01", cmp.GATE_END)] = _m(explicit=0.90, belief=2.005, latent=0.505)
    with pytest.raises(ValueError, match="not the combo"):
        cmp.build_table(plan, ROOT, _Fake(root, t))
    with pytest.raises(ValueError, match="no combo"):
        cmp.table_combo(_one_axis_table(tmp_path), ROOT)


def test_compare_combo_on_control_cell_k503_k585(tmp_path):
    from uranium import train

    plan = cmp.load_plan(CELLS)
    plan.cells = [c for c in plan.cells if c.name in {"base", "base_corenorm", "enc4x512", "mix50"}]
    b = _b(explicit=1.00, belief=2.00, latent=0.50)
    t = {("base", cmp.GATE_END): _b(explicit=1.02, belief=2.00, latent=0.50), ("base_corenorm", cmp.GATE_END): b, ("base_corenorm", cmp.GATE_SAMPLE): _b(explicit=1.50),
         ("enc4x512", cmp.GATE_END): _m(explicit=0.95, belief=2.005, latent=0.505),
         ("mix50", cmp.GATE_END): _m(explicit=1.00, belief=2.005, latent=0.505), ("mix50", cmp.GATE_SAMPLE): _m(explicit=1.40)}
    root = tmp_path / "R"
    tab = cmp.build_table(plan, ROOT, _Fake(root, t))
    assert tab["combo"]["cells"] == ["enc4x512", "mix50"] and tab["combo"]["waiting"] == []
    assert [d["cell"] for d in tab["due"]] == ["combo"] and tab["due"][0]["combine"]["base"] == "config/compare/base_corenorm.toml"
    root.mkdir()
    (root / "table.json").write_text(json.dumps(tab, default=float), encoding="utf-8")
    out = root / cmp.COMBO / cmp.COMBO_CONFIG
    with pytest.raises(SystemExit, match="built on"):
        cmp.main(["combine", "--base", str(ROOT / "config/compare/base.toml"), "--table", str(root / "table.json"), "--cfg-root", str(ROOT), "--out", str(out)])
    assert not out.exists()
    assert cmp.main(["combine", "--table", str(root / "table.json"), "--cfg-root", str(ROOT), "--out", str(out)]) == 0
    c, _, net = train.load_config(out)
    assert (c.segment, c.belief_mix, c.g_grad_cut, c.mem_grad_clip, c.grad_terms_every, c.seed) == (8, 0.5, 16, 0.001, 0, 1)
    assert net["core"] == {"gru_norm": True, "gru_form": "dreamer", "inp_norm": True} and net["entity"]["d_model"] == 512
    t[(cmp.COMBO, cmp.GATE_END)] = _m(explicit=0.90, belief=2.005, latent=0.9)
    t[(cmp.COMBO, cmp.GATE_SAMPLE)] = _m(explicit=1.40)
    tab = cmp.build_table(plan, ROOT, _Fake(root, t))
    row = {r["cell"]: r for r in tab["rows"]}[cmp.COMBO]
    assert row["ref"] == "base_corenorm" and row["adopt"] is True and tab["due"] == [] and row["end"]["explicit"]["diff"] == pytest.approx(-0.10)
    md = cmp.markdown(tab)
    assert "| base_corenorm | control |" in md and "대조 기준(K585)" in md and "(대 base_corenorm)" in md


def test_compare_dropped_cell_blocks_nothing_k586(tmp_path):
    plan = cmp.load_plan(CELLS)
    assert plan.by_name()["w_belief2"].when == cmp.DROPPED and plan.by_name()["w_belief2"].note == "K586"
    plan.cells = [c for c in plan.cells if c.name in {"base", "enc4x512", "belief_s", "w_belief2"}]
    good = _m(explicit=0.95, belief=2.005, latent=0.505)
    t = {("base", cmp.GATE_END): _b(explicit=1.00, belief=2.00, latent=0.50), ("enc4x512", cmp.GATE_END): good, ("belief_s", cmp.GATE_END): good,
         ("base", "quality"): _qb(0.10), ("belief_s", "quality"): _q(0.095)}
    tab = cmp.build_table(plan, ROOT, _Fake(tmp_path, t))
    assert tab["combo"]["cells"] == ["enc4x512", "belief_s"] and tab["combo"]["waiting"] == [] and [d["cell"] for d in tab["due"]] == ["combo"]
    t[("w_belief2", cmp.GATE_END)] = _m(explicit=0.90, belief=1.90, latent=0.40)
    tab = cmp.build_table(plan, ROOT, _Fake(tmp_path, t))
    assert "w_belief2" not in tab["adopted"] and "w_belief2" not in tab["combo"]["cells"] and [d["cell"] for d in tab["due"]] == ["combo"]
    assert "| w_belief2 | weight_belief |" in cmp.markdown(tab) and "뺌(K586)" in cmp.markdown(tab)
    text = CELLS.read_text(encoding="utf-8")
    (tmp_path / "ctl.toml").write_text(text.replace('axis = "control"\n', 'axis = "control"\nwhen = "dropped"\n'), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be dropped"):
        cmp.load_plan(tmp_path / "ctl.toml")
    (tmp_path / "after.toml").write_text(text.replace('after = "mix50"', 'after = "w_belief2"'), encoding="utf-8")
    with pytest.raises(ValueError, match="dropped cell"):
        cmp.load_plan(tmp_path / "after.toml")


def _one_axis_table(tmp_path):
    p = tmp_path / "one.json"
    p.write_text(json.dumps({"rows": [], "combo": {"cells": ["enc4x512"], "run": False}}), encoding="utf-8")
    return p


def test_compare_resume_weights_report_only_k504_k530(tmp_path, monkeypatch, capsys):
    ref = _curve(40)
    _log(tmp_path / "ref.jsonl", ref)
    _log(tmp_path / "cut.jsonl", ref[:30] + [{**r, "loss": r["loss"] + 1} for r in ref[30:]])
    monkeypatch.setattr(cmp, "weight_diff", lambda a, b: {"relative_l2": 0.9, "worst_tensor": "w", "worst_relative_l2": 5.0, "bit_equal": False})
    rc = cmp.main(["resume", "--cut", str(tmp_path / "cut.jsonl"), "--ref", str(tmp_path / "ref.jsonl"), "--ckpt", "a", "b", "--floor", "c", "d"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and "within" not in out and math.isclose(out["loss"]["max_diff"], 1.0) and out["weights"]["relative_l2"] == 0.9
    assert "K504" in out["rule"] and "K530" in out["rule"] and "within" not in out["weights"] and "within" not in out["weights_floor"]
    with pytest.raises(SystemExit):
        cmp.main(["resume", "--cut", str(tmp_path / "cut.jsonl"), "--ref", str(tmp_path / "ref.jsonl"), "--noise", "n1", "n2"])


def test_compare_combo_gate_needs_combo_config_k503(tmp_path):
    from uranium import train
    from uranium.diag.gate import measure as gm

    out = tmp_path / cmp.COMBO / cmp.COMBO_CONFIG
    cmp.combine(ROOT / "config/compare/base.toml", [ROOT / "config/compare/enc4x512.toml", ROOT / "config/compare/w_belief2.toml"], out)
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


def test_compare_mix_cell_x_veto_in_table_k502_k529(tmp_path):
    t = {("base_corenorm", cmp.GATE_END): _b(explicit=1.00, belief=2.00, latent=0.50), ("base_corenorm", cmp.GATE_SAMPLE): _b(explicit=1.50),
         ("mix50", cmp.GATE_END): _m(explicit=1.00, belief=2.005, latent=0.60), ("mix50", cmp.GATE_SAMPLE): _m(explicit=1.40)}
    row = {r["cell"]: r for r in cmp.build_table(cmp.load_plan(CELLS), ROOT, _Fake(tmp_path, t))["rows"]}["mix50"]
    assert row["sample"]["explicit"]["verdict"] == cmp.BETTER and row["end"]["latent"]["verdict"] == cmp.WORSE and row["adopt"] is False
    t[("mix50", cmp.GATE_END)] = _m(explicit=1.00, belief=2.005, latent=0.505)
    row = {r["cell"]: r for r in cmp.build_table(cmp.load_plan(CELLS), ROOT, _Fake(tmp_path, t))["rows"]}["mix50"]
    assert row["adopt"] is True


def _mix_row(cell, gap):
    return {"cell": cell, "axis": "mix", "gap": cmp.judge({cmp.GAP: (gap, gap + 0.01 * Z)}, {cmp.GAP: (0.50, np.full(8, 0.50))}, (cmp.GAP,))}


def test_compare_combo_score_mix_uses_gap_k517_k529_k590():
    rows = [_row("enc4x512", "encoder", 0.96), _mix_row("mix50", 0.45), _mix_row("mix25", 0.40)]
    c = cmp.combo_cells(rows)
    assert c["best"]["mix"] == "mix25" and c["dropped"] == ["mix50"]
    assert math.isclose(c["scores"]["mix25"], (0.40 - 0.50) / HALF) and math.isclose(c["scores"]["mix50"], (0.45 - 0.50) / HALF)


def test_compare_mix_gap_and_half_rule_k590_032_r37():
    bt, bs = _b(explicit=1.00, belief=2.00), _b(explicit=1.50)

    def run(truth, sample):
        jt, js = cmp.judge(truth, bt, cmp.MAIN), cmp.judge(sample, bs, ("explicit",))
        gap, half = cmp.mix_gap(truth, sample, bt, bs), cmp.half_rule(jt, js)
        return gap, half, cmp.mix_rule(gap, half, jt)

    gap, half, ok = run(_m(explicit=1.02, belief=2.01), {"explicit": (1.40, 1.40 + 0.01 * Z[::-1])})
    g = gap[cmp.GAP]
    assert g["verdict"] == cmp.BETTER and math.isclose(g["diff"], 0.38 - 0.50) and 0 < g["noise"] < -g["diff"]
    assert math.isclose(half["gain"], 0.10) and math.isclose(half["allow"], 0.05) and half["ok"] and ok is True
    gap, half, ok = run(_m(explicit=1.06, belief=2.00), _m(explicit=1.40))
    assert gap[cmp.GAP]["verdict"] == cmp.BETTER and math.isclose(half["worse"]["explicit"], 0.06) and not half["ok"] and ok is False
    gap, half, ok = run(_m(explicit=1.00, belief=2.06), _m(explicit=1.40))
    assert math.isclose(half["worse"]["belief"], 0.06) and not half["ok"] and ok is False
    noisy = {"explicit": (1.45, 1.45 + 0.2 * Z[::-1])}
    gap, half, ok = run(_m(explicit=1.00, belief=2.00), noisy)
    assert gap[cmp.GAP]["diff"] < 0 and gap[cmp.GAP]["verdict"] == cmp.WITHIN and half["ok"] and ok is False
    gap, half, ok = run(_m(explicit=1.00, belief=2.00), _m(explicit=1.52))
    assert half["allow"] == 0.0 and half["ok"] and ok is False
    gap, half, ok = run(_m(explicit=1.003, belief=2.00), _m(explicit=1.52))
    assert half["allow"] == 0.0 and not half["ok"] and ok is False
    assert cmp.mix_rule(None, half, {}) is False
    assert cmp.half_rule({"explicit": {"diff": 0.0}}, {"explicit": {"diff": -0.1}}) is None
    assert cmp.mix_rule(None, {"ok": True}, {}) is None and cmp.mix_rule(gap, None, {}) is None


def test_compare_mix_table_k590_032_r37(tmp_path):
    ctl = {("base_corenorm", cmp.GATE_END): _b(explicit=1.00, belief=2.00, latent=0.50), ("base_corenorm", cmp.GATE_SAMPLE): _b(explicit=1.50)}
    plan = cmp.load_plan(CELLS)

    def table(truth, sample):
        t = {**ctl, ("mix50", cmp.GATE_END): truth, ("mix50", cmp.GATE_SAMPLE): sample}
        tab = cmp.build_table(plan, ROOT, _Fake(tmp_path, t))
        return tab, {r["cell"]: r for r in tab["rows"]}["mix50"], {d["cell"] for d in tab["due"]}

    tab, row, due = table(_m(explicit=1.02, belief=2.01, latent=0.50), {"explicit": (1.40, 1.40 + 0.01 * Z[::-1])})
    assert row["gap"][cmp.GAP]["noise"] > 0 and row["adopt"] is True and row["truth_worse"] is False and "mix25" not in due and row["half"]["ok"]
    md = cmp.markdown(tab)
    assert "표본 − 정답 조건 명시 정답 손실 차" in md and "하한" in md and "K590" in md and " 통과 |" in md and "K590" in tab["rule"]["mix"]
    assert "lower bound" in tab["rule"]["short"] and "10,000,000" in tab["rule"]["short"]
    tab, row, due = table(_m(explicit=1.06, belief=2.00, latent=0.50), _m(explicit=1.40))
    assert row["adopt"] is False and row["truth_worse"] is True and "mix25" in due and " 넘음 |" in cmp.markdown(tab)
    assert "K590" in {d["cell"]: d["why"] for d in tab["due"]}["mix25"]
    tab, row, due = table(_m(explicit=1.00, belief=2.00, latent=0.50), {"explicit": (1.45, 1.45 + 0.2 * Z[::-1])})
    assert row["gap"][cmp.GAP]["verdict"] == cmp.WITHIN and row["adopt"] is False and row["truth_worse"] is False and "mix25" not in due


def test_compare_combo_score_seed1_over_bootstrap_half_width_k517_k529():
    a, b = _row("w_belief2", "weight_belief", 0.90), _row("w_belief05", "weight_belief", 0.92)
    c = cmp.combo_cells([_row("enc4x512", "encoder", 0.96), a, b])
    assert c["best"]["weight_belief"] == "w_belief2" and c["dropped"] == ["w_belief05"]
    assert math.isclose(c["scores"]["w_belief2"], (0.90 - 1.00) / HALF + (2.005 - 2.00) / HALF)
    other = cmp.judge(_m(explicit=2.0, belief=3.0), _b(explicit=1.00, belief=2.00), cmp.MAIN)
    assert cmp.combo_score({**a, "seed2": {"end": other}}) == cmp.combo_score(a)
    assert "seed 1 only" in cmp.COMBO_RULE and "K529" in cmp.COMBO_RULE


def test_compare_markdown_control_quality_row_k585_032_r37(tmp_path):
    plan = cmp.load_plan(CELLS)
    plan.cells = [c for c in plan.cells if c.name in {"base", "base_corenorm", "belief_s"}]
    t = {("base", cmp.GATE_END): _b(explicit=1.00, belief=2.00, latent=0.50), ("base", "quality"): _qb(0.30),
         ("base_corenorm", cmp.GATE_END): _b(explicit=1.01, belief=1.90, latent=0.50), ("base_corenorm", "quality"): _qb(0.29),
         ("belief_s", cmp.GATE_END): _m(explicit=0.95, belief=1.95, latent=0.50), ("belief_s", "quality"): _q(0.30)}
    tab = cmp.build_table(plan, ROOT, _Fake(tmp_path, t))
    rows = {r["cell"]: r for r in tab["rows"]}
    assert "judge" not in rows["base_corenorm"]["quality"] and rows["belief_s"]["quality"]["judge"] is not None
    md = cmp.markdown(tab)
    qtab = md[md.index("| belief 축 칸 |"):]
    assert "| belief_s |" in qtab and "| base_corenorm |" not in qtab.split("\n\n")[0]
