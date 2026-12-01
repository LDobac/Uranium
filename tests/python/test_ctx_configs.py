import json
import tomllib
from pathlib import Path

from uranium import _core

from uranium.model.config import CoreConfig, model_net, model_variant

ROOT = Path(__file__).resolve().parents[2] / "config"
BASE = "bc_m2b_teacher_t2"
CTX = "bc_m2b_ctx_t2"
CTX64 = "bc_m2b_ctx64_t2"
CTX_STEPS = {"steps.s2": 3376, "steps.s2_warmup": 168}
IRON = "bc_m2b_iron_t2"
IRON_STEPS = {"steps.s2": 9330, "steps.s2_warmup": 466}
IRONONLY = "bc_m2b_irononly_t2"
IRONONLY_STEPS = {"steps.s2": 5731, "steps.s2_warmup": 286}


def _flat(t, pre=""):
    out = {}
    for k, x in t.items():
        out.update(_flat(x, f"{pre}{k}.") if isinstance(x, dict) else {f"{pre}{k}": x})
    return out


def _toml(name):
    return tomllib.loads((ROOT / f"{name}.toml").read_text(encoding="utf-8"))


def _diff(a, b):
    return {k: (a.get(k), b.get(k)) for k in a.keys() | b.keys() if a.get(k) != b.get(k)}


def test_ctx_config_diff_046_r1_ac1():
    base, ctx = _flat(_toml(BASE)), _flat(_toml(CTX))
    assert _diff(base, ctx) == {"lanes": (32, 16), "seq_len": (64, 128), "net.core.gtrxl_memory": (None, 512),
                                "steps.s2": (3246, 3376), "steps.s2_warmup": (162, 168)}
    assert {k: ctx[k] for k in CTX_STEPS} == CTX_STEPS
    assert ctx["steps.s2_warmup"] == round(ctx["steps.s2"] * base["steps.s2_warmup"] / base["steps.s2"])
    assert ctx["lanes"] * ctx["seq_len"] == base["lanes"] * base["seq_len"] == 2048
    assert ctx["seq_len"] % ctx["model.outer"] == 0 and ctx["seq_len"] // ctx["model.outer"] == 4


def test_ctx64_config_is_checkpoint4_config_046_r1_ac1_ac5():
    assert _flat(_toml(CTX64)) == _flat(_toml(BASE))
    assert (_toml(CTX64)["steps"]["s2"], _toml(CTX64)["steps"]["s2_warmup"]) == (3246, 162)


def test_ctx_configs_load_046_r1():
    for name, (lanes, seq, mem) in ((CTX, (16, 128, 512)), (CTX64, (32, 64, None))):
        cfg = json.loads(_core.bc_config(str(ROOT / f"{name}.toml"), "s2")[0])
        ref = json.loads(_core.bc_config(str(ROOT / f"{BASE}.toml"), "s2")[0])
        assert (cfg["lanes"], cfg["seq_len"]) == (lanes, seq)
        same = ("lanes", "seq_len", "total_steps", "warmup_steps", "steps")
        assert {k: v for k, v in cfg.items() if k not in same} == {k: v for k, v in ref.items() if k not in same}
        steps = _toml(name)["steps"]
        assert (cfg["steps"]["s2"], cfg["steps"]["s2_warmup"]) == (steps["s2"], steps["s2_warmup"]) and {k: v for k, v in cfg["steps"].items() if k not in ("s2", "s2_warmup")} == {k: v for k, v in ref["steps"].items() if k not in ("s2", "s2_warmup")}
        assert (cfg["total_steps"], cfg["warmup_steps"]) == (steps["s2"], steps["s2_warmup"])
        variant, sizes = model_net(str(ROOT / f"{name}.toml"))
        assert vars(variant) == vars(model_variant(str(ROOT / f"{BASE}.toml")))
        assert sizes["core"].get("gtrxl_memory") == mem
        assert {s: {k: v for k, v in sub.items() if k != "gtrxl_memory"} for s, sub in sizes.items()} == model_net(str(ROOT / f"{BASE}.toml"))[1]


def test_other_configs_keep_memory_and_batch_046_r1_ac1():
    assert CoreConfig().gtrxl_memory == 64
    for p in sorted(ROOT.glob("*.toml")):
        if p.stem in (CTX, IRON, IRONONLY):
            continue
        t = tomllib.loads(p.read_text(encoding="utf-8"))
        assert "gtrxl_memory" not in t.get("net", {}).get("core", {}), p.name
        if "seq_len" in t or "lanes" in t:
            assert (t.get("lanes"), t.get("seq_len")) == (32, 64), p.name


def _iron_base():
    return CTX if _toml(IRON)["lanes"] == 16 else CTX64


def test_iron_config_diff_047_r8_ac10():
    base, iron, t2 = _flat(_toml(_iron_base())), _flat(_toml(IRON)), _flat(_toml(BASE))
    diff = _diff(base, iron)
    assert set(diff) == {"data.subsample.fraction_by_source.iron", *IRON_STEPS}
    assert diff["data.subsample.fraction_by_source.iron"] == (None, 1.0)
    assert _toml(IRON)["data"]["subsample"]["fraction_by_source"] == {"iron": 1.0}
    assert "iron" not in iron["data.subsample.keep_sources"]
    assert {k: iron[k] for k in IRON_STEPS} == IRON_STEPS
    assert iron["steps.s2_warmup"] == round(iron["steps.s2"] * t2["steps.s2_warmup"] / t2["steps.s2"])
    assert iron["data.seed"] == 18


def test_iron_config_loads_047_r8_ac10():
    cfg = json.loads(_core.bc_config(str(ROOT / f"{IRON}.toml"), "s2")[0])
    ref = json.loads(_core.bc_config(str(ROOT / f"{_iron_base()}.toml"), "s2")[0])
    steps = _toml(IRON)["steps"]
    assert (cfg["total_steps"], cfg["warmup_steps"]) == (steps["s2"], steps["s2_warmup"])
    assert cfg["data"]["subsample"] == {**ref["data"]["subsample"], "fraction_by_source": {"iron": 1.0}}
    same = ("total_steps", "warmup_steps", "steps", "data")
    assert {k: v for k, v in cfg.items() if k not in same} == {k: v for k, v in ref.items() if k not in same}
    assert {k: v for k, v in cfg["data"].items() if k != "subsample"} == {k: v for k, v in ref["data"].items() if k != "subsample"}
    assert model_net(str(ROOT / f"{IRON}.toml")) == model_net(str(ROOT / f"{_iron_base()}.toml"))


def test_irononly_config_diff_047_r14_ac14():
    iron, only, t2 = _flat(_toml(IRON)), _flat(_toml(IRONONLY)), _flat(_toml(BASE))
    assert set(_diff(iron, only)) <= set(IRONONLY_STEPS)
    assert {k: only[k] for k in IRONONLY_STEPS} == IRONONLY_STEPS
    assert only["steps.s2_warmup"] == round(only["steps.s2"] * t2["steps.s2_warmup"] / t2["steps.s2"])
    assert only["data.seed"] == 18 and (only["lanes"], only["seq_len"], only["micro_lanes"], only["net.core.gtrxl_memory"]) == (16, 128, 1, 512)
    assert _toml(IRONONLY)["data"]["subsample"]["fraction_by_source"] == {"iron": 1.0}


def test_irononly_config_loads_047_r14_ac14():
    cfg = json.loads(_core.bc_config(str(ROOT / f"{IRONONLY}.toml"), "s2")[0])
    ref = json.loads(_core.bc_config(str(ROOT / f"{IRON}.toml"), "s2")[0])
    steps = _toml(IRONONLY)["steps"]
    assert (cfg["total_steps"], cfg["warmup_steps"]) == (steps["s2"], steps["s2_warmup"])
    same = ("total_steps", "warmup_steps", "steps")
    assert {k: v for k, v in cfg.items() if k not in same} == {k: v for k, v in ref.items() if k not in same}
    assert model_net(str(ROOT / f"{IRONONLY}.toml")) == model_net(str(ROOT / f"{IRON}.toml"))
