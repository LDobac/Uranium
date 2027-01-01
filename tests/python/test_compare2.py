import json
import math
import re
import shutil
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from uranium.diag import compare as c1
from uranium.diag import compare2 as c2

ROOT = Path(__file__).resolve().parents[2]
CELLS = ROOT / c2.CELLS
Z = np.linspace(-1.0, 1.0, 8)

EXPECTED_CHANGES = {
    "w025": {"stage2.world"},
    "w050": {"stage2.world"},
    "w100": set(),
    "mix_base": set(),
    "mix_t40": {"stage2.teacher_share"},
    "mix_t75": {"stage2.teacher_share"},
    "race_natural": {"stage2.race_share"},
    "race_uniform": {"stage2.race_share"},
}


def test_compare2_cell_configs_041_r37_k549():
    plan = c2.load_plan(CELLS)
    assert {c.name for c in plan.cells} == set(EXPECTED_CHANGES)
    assert plan.steps == 10_000_000 and plan.warmup_share == 0.05 and plan.lr == 3e-4
    assert plan.exclude and all(c2.load_cell(ROOT / c.config)[1].exclude == plan.exclude for c in plan.cells)
    assert plan.human_sources() == ["community", "personal", "scr_ladder", "stardata"] and plan.teacher_sources == ["botgen"]
    out = c2.check_plan(plan, ROOT)
    assert {k: v["problems"] for k, v in out.items() if v["problems"]} == {}
    assert {k: set(v["changes"]) for k, v in out.items()} == EXPECTED_CHANGES
    assert plan.mix_world is None and {k for k, v in out.items() if v.get("waiting")} == {c.name for c in plan.cells if c.kind == "mix"}
    assert out["w025"]["changes"]["stage2.world"] == [1.0, 0.25] and out["w050"]["changes"]["stage2.world"] == [1.0, 0.5]
    assert out["mix_t40"]["changes"]["stage2.teacher_share"] == [0.595, 0.4] and out["mix_t75"]["changes"]["stage2.teacher_share"] == [0.595, 0.75]
    assert out["race_uniform"]["changes"]["stage2.race_share"] == ["cp4", "uniform"]
    by = plan.by_name()
    assert {c.kind for c in plan.cells if c.axis == "world"} == {"bc"} and by["mix_base"].axis == c2.BASE
    for c in plan.cells:
        cfg, data, _, s2 = c2.load_cell(ROOT / c.config)
        assert cfg.total == 2442 and cfg.warmup == 122 and cfg.decay_start == -1 and cfg.epochs == 0 and cfg.seed == 1
        assert data.subset == (plan.bc_subset if c.kind == "bc" else plan.mix_subset)


def test_compare2_cells_train_like_stage1_032_r37_041_r2_r36():
    want = tomllib.loads((ROOT / "config" / "compare" / "mix50.toml").read_text(encoding="utf-8"))
    for c in c2.load_plan(CELLS).cells:
        got = tomllib.loads((ROOT / c.config).read_text(encoding="utf-8"))
        assert got["net"] == want["net"], c.name
        assert got["train"] == want["train"], c.name


def _listed(text, name):
    return re.sub(r'(?m)^exclude = .*\n', f'exclude = "{name}"\n' if name else "", text)


def _copy(tmp_path, edit=None):
    shutil.copytree(ROOT / "config" / "compare2", tmp_path / "config" / "compare2")
    if edit:
        name, old, new = edit
        p = tmp_path / "config" / "compare2" / f"{name}.toml"
        text = p.read_text(encoding="utf-8")
        assert old in text
        p.write_text(text.replace(old, new), encoding="utf-8")
    return c2.load_plan(tmp_path / c2.CELLS)


@pytest.mark.parametrize("name,old,new,want", [
    ("w025", "total = 2442", "total = 2000", "total 2000"),
    ("mix_t40", "warmup = 122", "warmup = 1000", "warmup 1000"),
    ("w050", "lr = 0.0003", "lr = 0.00003", "lr"),
    ("mix_t75", "grad_terms_every = 0", "grad_terms_every = 0\ndecay_start = 2000", "no decay"),
    ("race_natural", "compare2_mix_subset", "compare2_bc_subset", "subset"),
    ("w025", "compare2_bc_subset", "compare2_mix_subset", "subset"),
    ("mix_t40", "seed = 1", "seed = 2", "outside the teacher_share axis"),
    ("race_uniform", "world = 1.0", "world = 0.5", "outside the race_share axis"),
    ("mix_t75", "teacher_share = 0.75", "teacher_share = 0.595", "no change"),
    ("w050", 'sources = ["community"', 'sources = ["iron"', "sources"),
])
def test_compare2_check_finds_bad_cell_041_r37(tmp_path, name, old, new, want):
    plan = _copy(tmp_path, (name, old, new))
    out = c2.check_plan(plan, tmp_path)
    bad = {k: v["problems"] for k, v in out.items() if v["problems"]}
    assert list(bad) == [name] and any(want in p for p in bad[name]), bad


def _plan_text(tmp_path, old, new):
    shutil.copytree(ROOT / "config" / "compare2", tmp_path / "config" / "compare2")
    p = tmp_path / c2.CELLS
    text = p.read_text(encoding="utf-8")
    assert old in text
    p.write_text(text.replace(old, new, 1), encoding="utf-8")
    return p


@pytest.mark.parametrize("old,new,want", [
    ('axis = "teacher_share"', 'axis = "base"', "only base cell"),
    ('kind = "bc"', 'kind = "mix"', "axis world cells are bc cells"),
    ('mix_base = "mix_base"', 'mix_base = "mix_t40"', "only base cell"),
    ('bc_base = "w100"', 'bc_base = "mix_base"', "must name a weight cell"),
    ('teacher_sources = ["botgen"]', 'teacher_sources = ["iron"]', "teacher_sources"),
    ('name = "w050"', 'name = "stage1"', "reserved"),
])
def test_compare2_plan_refusals_041_r37(tmp_path, old, new, want):
    with pytest.raises(ValueError, match=want):
        c2.load_plan(_plan_text(tmp_path, old, new))


def _m(**vals):
    return {k: (v, v + 0.01 * Z) for k, v in vals.items()}


def _b(**vals):
    return {k: (v, np.full(8, v)) for k, v in vals.items()}


class _Fake(c2.Results):
    def __init__(self, root, table):
        super().__init__(root, 8, 0, None)
        self.table = table

    def metrics(self, name):
        if name in self.table:
            self.init_checks.setdefault(name, "verified")
        return self.table.get(name)


S1 = dict(explicit=1.00, belief=2.00, explicit_all=1.2, recon=0.3, game_values=0.7, event=0.1, outcome=0.2)


def _cell(bc, explicit=1.0, belief=2.0):
    return _m(BC=bc, explicit=explicit, belief=belief, explicit_all=1.2, recon=0.3, game_values=0.7, event=0.1, outcome=0.2)


def _mixed(tmp_path, world):
    shutil.copytree(ROOT / "config" / "compare2", tmp_path / "config" / "compare2")
    plan = c2.load_plan(tmp_path / c2.CELLS)
    for c in plan.cells:
        if c.kind == "mix":
            p = tmp_path / c.config
            p.write_text(p.read_text(encoding="utf-8").replace("world = 1.0", f"world = {world}"), encoding="utf-8")
    p = tmp_path / c2.CELLS
    p.write_text(p.read_text(encoding="utf-8").replace('mix_base = "mix_base"\n', f'mix_base = "mix_base"\nmix_world = {world}\n'), encoding="utf-8")
    plan = c2.load_plan(p)
    assert plan.mix_world == world
    return plan


def test_compare2_table_winners_kept_and_combo_041_r37_k260_k263(tmp_path):
    t = {c2.STAGE1: _b(**S1), "w025": _cell(3.0), "w050": _cell(2.9, belief=1.95), "w100": _cell(2.8, explicit=1.05),
         "mix_base": _cell(2.5), "mix_t40": _cell(2.4), "mix_t75": _cell(2.6), "race_natural": _cell(2.395), "race_uniform": _cell(2.7)}
    plan = _mixed(tmp_path, 0.5)
    assert {k: v["problems"] for k, v in c2.check_plan(plan, tmp_path).items() if v["problems"] or v.get("waiting")} == {}
    res = _Fake(tmp_path, t)
    out = c2.build_table(plan, tmp_path, res)
    rows = {r["cell"]: r for r in out["rows"]}
    assert rows["w100"]["kept"] is False and rows["w050"]["kept"] is True and rows["w050"]["vs_stage1"]["belief"]["verdict"] == c1.BETTER
    g = out["groups"]
    assert g["world"]["winner"] == "w050" and g["world"]["dropped"] == ["w100"] and g["world"]["members"] == ["w025", "w050", "w100"]
    assert g["world"]["vs_winner"]["w025"]["verdict"] == c1.WORSE and math.isclose(g["world"]["vs_winner"]["w025"]["diff"], 0.1)
    assert g["teacher_share"]["members"] == ["mix_base", "mix_t40", "mix_t75"] and g["teacher_share"]["winner"] == "mix_t40"
    assert g["race_share"]["winner"] == "race_natural" and g["race_share"]["vs_winner"]["mix_base"]["verdict"] == c1.WORSE
    assert "round_share" not in g
    combo = out["combo"]
    assert combo["run"] and combo["from"] == ["mix_t40", "race_natural"]
    assert {k: v["value"] for k, v in combo["changes"].items()} == {"stage2.teacher_share": 0.4, "stage2.race_share": "natural"}
    assert [d["cell"] for d in out["due"]] == [c2.COMBO]
    j = tmp_path / "t.json"
    j.write_text(json.dumps(out, default=float), encoding="utf-8")
    dest = tmp_path / c2.COMBO / c2.COMBO_CONFIG
    args = SimpleNamespace(cells=tmp_path / c2.CELLS, cfg_root=tmp_path, table=j, out=dest)
    assert c2.combine_main(args) == 0
    cfg = tomllib.loads(dest.read_text(encoding="utf-8"))
    assert cfg["stage2"]["world"] == 0.5 and cfg["stage2"]["teacher_share"] == 0.4 and cfg["stage2"]["race_share"] == "natural"
    assert cfg["data"]["subset"] == plan.mix_subset and cfg["train"]["total"] == 2442 and "#" not in dest.read_text(encoding="utf-8")
    res = _Fake(tmp_path, t)
    out = c2.build_table(plan, tmp_path, res)
    assert [d["cell"] for d in out["due"]] == [c2.COMBO] and "train2 --init" in out["due"][0]["why"]
    t[c2.COMBO] = {k: (v, v + 0.01 * Z[::-1]) for k, (v, _) in _cell(2.39).items()}
    out = c2.build_table(plan, tmp_path, _Fake(tmp_path, t))
    assert out["due"] == [] and out["groups"][c2.COMBO]["winner"] == c2.COMBO and out["groups"][c2.COMBO]["ties"] == ["mix_t40", "race_natural"]
    md = c2.markdown(out)
    assert "승자 combo" in md and "잡음 폭 안 동률" in md and "K554" in md
    dest.write_text(dest.read_text(encoding="utf-8").replace("teacher_share = 0.4", "teacher_share = 0.75"), encoding="utf-8")
    with pytest.raises(ValueError, match="not the combo"):
        c2.build_table(plan, tmp_path, _Fake(tmp_path, t))


def test_compare2_mix_cells_wait_for_weight_winner_041_r37(tmp_path):
    t = {c2.STAGE1: _b(**S1), "w025": _cell(3.0), "w050": _cell(2.9), "w100": _cell(2.8), "mix_base": _cell(2.5), "mix_t40": _cell(2.4)}
    plan = c2.load_plan(CELLS)
    out = c2.build_table(plan, ROOT, _Fake(tmp_path, t))
    rows = {r["cell"]: r for r in out["rows"]}
    assert out["groups"]["world"]["winner"] == "w100"
    assert all(rows[c.name]["kept"] is None and "values" not in rows[c.name] and rows[c.name]["waiting"] == c2.WAIT_WORLD
               for c in plan.cells if c.kind == "mix")
    assert out["groups"]["teacher_share"]["waiting"] and out["groups"]["teacher_share"]["winner"] is None and out["combo"] is None
    assert [d["cell"] for d in out["due"]] == [c2.MIX_WAIT] and "대기(가중 칸 승자" in c2.markdown(out)
    early = _mixed(tmp_path / "a", 1.0)
    with pytest.raises(ValueError, match="before the weight cells name a winner"):
        c2.build_table(early, tmp_path / "a", _Fake(tmp_path, {"w025": _cell(3.0)}))
    other = _mixed(tmp_path / "b", 0.5)
    with pytest.raises(ValueError, match="not the \\[stage2\\] world 1.0 of the weight winner w100"):
        c2.build_table(other, tmp_path / "b", _Fake(tmp_path, t))
    p = tmp_path / "b" / other.by_name()["mix_t40"].config
    p.write_text(p.read_text(encoding="utf-8").replace("world = 0.5", "world = 1.0"), encoding="utf-8")
    bad = {k: v["problems"] for k, v in c2.check_plan(other, tmp_path / "b").items() if v["problems"]}
    assert any("common.mix_world" in x for x in bad["mix_t40"])
    with pytest.raises(ValueError, match="mix_t40.toml: \\[stage2\\] world 1.0"):
        c2.build_table(other, tmp_path / "b", _Fake(tmp_path, {**t, "w050": _cell(2.7)}))


def test_compare2_table_waits_and_no_combo_041_r37(tmp_path):
    plan = c2.load_plan(CELLS)
    t = {"w025": _cell(3.0)}
    out = c2.build_table(plan, ROOT, _Fake(tmp_path, t))
    assert out["due"][0]["cell"] == c2.STAGE1 and [d["cell"] for d in out["due"][1:]] == ["w050", "w100", c2.MIX_WAIT]
    assert out["groups"]["world"]["pending"] == ["w025", "w050", "w100"] and out["combo"] is None
    t = {c2.STAGE1: _b(**S1), "w025": _cell(3.0), "w050": _cell(2.9), "w100": _cell(2.8), "mix_base": _cell(2.5), "mix_t40": _cell(2.6),
         "mix_t75": _cell(2.6), "race_natural": _cell(2.55), "race_uniform": _cell(2.7, explicit=1.1)}
    plan = _mixed(tmp_path, 1.0)
    out = c2.build_table(plan, tmp_path, _Fake(tmp_path, t))
    assert out["groups"]["world"]["winner"] == "w100" and out["groups"]["teacher_share"]["winner"] == "mix_base"
    assert out["groups"]["race_share"]["dropped"] == ["race_uniform"] and out["combo"]["run"] is False and out["due"] == []
    assert out["combo"]["changes"] == {} and "조합 칸: 없음" in c2.markdown(out)


def test_compare2_results_check_cells_start_at_stage1_end_041_r37(tmp_path, monkeypatch):
    from dataclasses import asdict

    from uranium import train2

    plan = c2.load_plan(CELLS)
    cfg_path = ROOT / plan.by_name()["mix_t40"].config
    cfg, data, net, s2 = c2.load_cell(cfg_path)
    tag = c1.GATE_VAL_LIST + "0" * 64
    gate = {"cond": "truth", "policy": True, "lanes": 8, "steps": 256}
    metas = {c2.STAGE1: {"data": tag, "cfg": gate, "train_step": 4000, "checkpoint_sha256": "a" * 64}}
    monkeypatch.setattr(c1, "gate_meta", lambda path: metas.get(Path(path).parent.name))
    with pytest.raises(ValueError, match="train_stage"):
        c2.Results(tmp_path, 8, 0, tag).metrics(c2.STAGE1)
    metas[c2.STAGE1]["train_stage"] = {"stage": None, "fingerprint": "f1"}
    cell = {"data": tag, "cfg": gate, "train_step": 2442, "train_config": asdict(cfg), "train_net": net,
            "train_stage": {"stage": 2, "cell": "mix", "stage2": json.loads(json.dumps(train2.stage2_record(s2))), "sources": data.sources,
                            "init_from": {"fingerprint": "f1", "step": 3000}}}
    metas["mix_t40"] = cell
    for start, ok in (({"fingerprint": "f1", "step": 3000}, False), ({"fingerprint": "f0", "step": 4000}, False), ({"fingerprint": "f1", "step": 4000}, True)):
        cell["train_stage"]["init_from"] = start
        res = c2.Results(tmp_path, 8, 0, tag)
        res.expect["mix_t40"] = {"update": 2442, "digest": c2.gate_digest(cell), "config": str(cfg_path)}
        assert res.metrics(c2.STAGE1) is None and res.stage1 == {"fingerprint": "f1", "step": 4000}
        if ok:
            assert res.metrics("mix_t40") is None
        else:
            with pytest.raises(ValueError, match="the cell started from"):
                res.metrics("mix_t40")
    start = {"fingerprint": "f1", "step": 4000, "dir": "moved"}
    cell["train_stage"]["init_from"] = start
    for sha, status in (("b" * 64, None), ("a" * 64, "verified"), (None, "unverified")):
        start["checkpoint_sha256"] = sha
        res = c2.Results(tmp_path, 8, 0, tag)
        res.expect["mix_t40"] = {"update": 2442, "digest": c2.gate_digest(cell), "config": str(cfg_path)}
        res.metrics(c2.STAGE1)
        if status is None:
            with pytest.raises(ValueError, match="checkpoint_sha256"):
                res.metrics("mix_t40")
        else:
            assert res.metrics("mix_t40") is None
            row = c2._cell_row(plan, plan.by_name()["mix_t40"], ROOT, res, None)
            assert row["init_check"] == status
            table = {"rows": [row], "groups": {}, "due": []}
            assert ("확인 불가" in c2.markdown(table)) == (status == "unverified")
    del metas[c2.STAGE1]
    res = c2.Results(tmp_path, 8, 0, tag)
    res.expect["mix_t40"] = {"update": 2442, "digest": c2.gate_digest(cell), "config": str(cfg_path)}
    assert res.metrics(c2.STAGE1) is None and res.metrics("mix_t40") is None
    row = c2._cell_row(plan, plan.by_name()["mix_t40"], ROOT, res, None)
    assert "init_check" not in row and "확인 불가" not in c2.markdown({"rows": [row], "groups": {}, "due": []})
    assert c2.choose(["mix_t40"], {"mix_t40": row}, res)["winner"] is None


def test_compare2_only_verified_cells_can_win_041_r37(tmp_path):
    plan = c2.load_plan(CELLS)
    res = _Fake(tmp_path, {c2.STAGE1: _b(**S1), "w025": _cell(2.0), "w050": _cell(2.5), "w100": _cell(3.0)})
    res.init_checks["w025"] = "unverified"
    out = c2.build_table(plan, ROOT, res)
    g = out["groups"]["world"]
    assert g["winner"] == "w050" and g["unverified"] == ["w025"] and g["dropped"] == [] and "w025" not in g["vs_winner"]
    assert "승자 w050, 뺀 칸(시작 가중치 확인 불가) w025" in c2.markdown(out)
    res.init_checks.update(dict.fromkeys(("w050", "w100"), "unverified"))
    out = c2.build_table(plan, ROOT, res)
    assert out["groups"]["world"]["winner"] is None and "승자 없음, 뺀 칸(시작 가중치 확인 불가) w025, w050, w100" in c2.markdown(out)
    early = _mixed(tmp_path / "m", 0.5)
    with pytest.raises(ValueError, match="name a winner.*not verified, cannot win: w025, w050, w100"):
        c2.build_table(early, tmp_path / "m", res)
    res.init_checks.update(w100="verified")
    with pytest.raises(ValueError, match="weight winner w100.*not verified, cannot win: w025, w050"):
        c2.build_table(early, tmp_path / "m", res)


def test_compare2_cells_share_one_exclude_list_041_r37(tmp_path):
    from dataclasses import asdict

    from uranium import train2

    plan = _copy(tmp_path, ("mix_t40", c2.load_plan(CELLS).exclude, "gone.txt"))
    bad = {k: v["problems"] for k, v in c2.check_plan(plan, tmp_path).items() if v["problems"]}
    assert list(bad) == ["mix_t40"] and any("common.exclude" in p for p in bad["mix_t40"])
    p = tmp_path / c2.CELLS
    p.write_text(_listed(p.read_text(encoding="utf-8"), "gone.txt"), encoding="utf-8")
    for c in plan.cells:
        f = tmp_path / c.config
        f.write_text(_listed(f.read_text(encoding="utf-8"), "gone.txt"), encoding="utf-8")
    plan = c2.load_plan(p)
    assert plan.exclude == "gone.txt" and not any(v["problems"] for v in c2.check_plan(plan, tmp_path).values())
    path = tmp_path / plan.by_name()["mix_t40"].config
    cfg, data, net, s2 = c2.load_cell(path)
    meta = {"train_config": asdict(cfg), "train_net": net, "train_stage": {
        "stage": 2, "cell": "mix", "stage2": json.loads(json.dumps(train2.stage2_record(s2))), "sources": data.sources, "exclude": None}}
    assert c2.gate_digest(meta) == c2.cell_digest(path, "mix") != c2.cell_digest(path, "mix", "d" * 64)
    meta["train_stage"]["exclude"] = "d" * 64
    assert c2.gate_digest(meta) == c2.cell_digest(path, "mix", "d" * 64)


def test_compare2_gate_meta_checks_041_r37_k550(tmp_path):
    plan = c2.load_plan(CELLS)
    cfg_path = ROOT / plan.by_name()["mix_t40"].config
    want = c2.cell_digest(cfg_path, "mix")
    cfg, data, net, s2 = c2.load_cell(cfg_path)
    from dataclasses import asdict

    from uranium import train2

    meta = {"train_config": asdict(cfg), "train_net": net,
            "train_stage": {"stage": 2, "cell": "mix", "stage2": json.loads(json.dumps(train2.stage2_record(s2))), "sources": list(reversed(data.sources))}}
    assert c2.gate_digest(meta) == want
    meta["train_stage"]["cell"] = "bc"
    assert c2.gate_digest(meta) != want
    with pytest.raises(ValueError, match="gate again"):
        c2.gate_digest({"train_config": asdict(cfg)})
    tag = c1.GATE_VAL_LIST + "0" * 64
    ok = {"data": tag, "cfg": {"cond": "truth", "policy": True, "lanes": 8, "steps": 256}, "train_step": 2442}
    c2._gate_check(ok, "p", tag, (8, 256), True, 2442)
    with pytest.raises(ValueError, match="--policy"):
        c2._gate_check({**ok, "cfg": {"cond": "truth", "lanes": 8, "steps": 256}}, "p", tag, (8, 256), True, 2442)
    with pytest.raises(ValueError, match="validation subset"):
        c2._gate_check({**ok, "data": c1.GATE_VAL_LIST + "1" * 64}, "p", tag, (8, 256), True, 2442)
    with pytest.raises(ValueError, match="expected 2442"):
        c2._gate_check({**ok, "train_step": 2000}, "p", tag, (8, 256), True, 2442)
    c2._gate_check({**ok, "cfg": {"cond": "truth", "lanes": 8, "steps": 256}}, "p", tag, (8, 256), False, None)


def _fake(h, src, race, steps, fam="fighting_spirit", **meta):
    m = {"src": src, "enemy_race": race, "map_family": fam, "rep_sha256": h, **meta}
    return SimpleNamespace(key=(h, 0), meta=m, steps=lambda sf, n=steps: n)


def _hx(tag: str) -> str:
    import hashlib

    return hashlib.sha256(tag.encode()).hexdigest()


def test_compare2_mix_subset_sized_for_every_cell_041_r37(tmp_path):
    from uranium import train2

    teacher = [_fake(_hx(f"t{i}"), "botgen", "TPZ"[i % 3], 300, teacher="terran_react") for i in range(12)]
    human = [_fake(_hx(f"h{s}{r}{i}"), s, r, 100) for s in ("scr_ladder", "community") for r, n in (("T", 15), ("P", 50), ("Z", 35)) for i in range(n)]
    cells = sorted({(0.595, "cp4", 1), (0.4, "cp4", 1), (0.75, "cp4", 1), (0.595, "natural", 1), (0.595, "uniform", 1)})
    pick, rep = c2.draw_mix(human, teacher, cells, ["botgen"], 6, 7)
    assert all(not v["short"] and v["fraction"] < 1 and abs(v["steps_off"]) <= v["rounding"] for v in rep["cells"].values())
    need = c2.bc_need(teacher, cells, ["botgen"], 6)
    assert math.isclose(need, 3600 * 0.6 / 0.4) and rep["human"]["steps"] >= need
    assert rep["human"]["steps"] < rep["human_steps_available"]
    again, _ = c2.draw_mix(list(reversed(human)), teacher, cells, ["botgen"], 6, 7)
    assert again == pick
    kept = [it for it in human if it.meta["rep_sha256"] in set(pick)]
    for share, race, seed in cells:
        _, info = train2.mix_items(kept + teacher, ["botgen"], share, seed, 6, race)
        assert info["short"] == {} and abs(info["share_got"] - share) < 0.05
    few = human[:20]
    with pytest.raises(ValueError, match="every target map human game"):
        c2.draw_mix(few, teacher, cells, ["botgen"], 6, 7)
    with pytest.raises(ValueError, match="no mix cells"):
        c2.draw_mix(human, teacher, [], ["botgen"], 6, 7)


def test_compare2_subset_mix_refuses_steps_041_r37(tmp_path):
    a = SimpleNamespace(cells=CELLS, kind="mix", seed=3, out=tmp_path / "m.txt", steps=100, cfg_root=ROOT, data_root=tmp_path,
                        shard_root=None, folders=None, step_frames=0, force=False)
    with pytest.raises(ValueError, match="sized by the mix cells"):
        c2.subset_main(a)
    assert not (tmp_path / "m.txt").exists()


def _shared(tmp_path, folder):
    from uranium.shard import loader as ld
    from uranium.shard import split as sp

    root = tmp_path / "shared"
    (root / sp.HASHES).mkdir(parents=True)
    for p in (sp.TEST_ONLY_GAMES, sp.TEST_ONLY_PROBE_TRUNKS, sp.TEST_ONLY_B1_TRUNKS):
        sp.write_hash_list(root / p, [])
    (root / sp.HALF_ROUND_SEED).write_text("20261205\n", encoding="utf-8")
    metas = [it.meta for it in ld.catalog([folder])]
    sp.write_hash_list(root / sp.HALF_ROUND_UNITS, sp.draw_half_round(metas, sp.load_rules(root)))
    return root


@pytest.mark.cpp
def test_compare2_subset_main_kinds_041_r37_k550(tmp_path):
    from test_shard_feed import _write_game
    from uranium.shard import loader as ld
    from uranium.shard import split as sp
    from uranium.step import STEP_FRAMES

    folder = tmp_path / "f"
    for i in range(160):
        src = ("community", "scr_ladder", "botgen", "iron", "community", "scr_ladder", "community", "scr_ladder")[i % 8]
        fam = ("fighting_spirit", "other")[(i // 8) % 2]
        extra = {"teacher": "terran_react"} if src == "botgen" else {}
        _write_game(folder, i % 7, key=f"g{i}".encode(), src=src, map_family=fam, enemy_race="TPZ"[i % 3], **extra)
    root = _shared(tmp_path, folder)
    rules = sp.load_rules(root)
    items = ld.catalog([folder])
    share = {it.key[0]: sp.share(it.meta, rules) for it in items}
    src = {it.key[0]: it.meta["src"] for it in items}
    fam = {it.key[0]: it.meta["map_family"] for it in items}
    n = items[0].steps(STEP_FRAMES)
    assert n > 0 and {"train", "val"} <= set(share.values())

    every = tmp_path / "every.toml"
    every.write_text(_listed(CELLS.read_text(encoding="utf-8"), None), encoding="utf-8")

    def run(kind, out, steps=0, force=False, cells=every):
        a = SimpleNamespace(cells=cells, kind=kind, seed=3, out=Path(out), steps=steps, cfg_root=ROOT, data_root=root, shard_root=None,
                            folders=[str(folder)], step_frames=0, force=force)
        return c2.subset_main(a)

    assert run("val", "v.txt", steps=n * 3) == 0
    v = sp.read_hash_list(root / "v.txt")
    assert v and all(share[h] == "val" and src[h] != "iron" for h in v)
    with pytest.raises(FileExistsError):
        run("val", "v.txt", steps=n * 3)
    assert run("bc", "b.txt", steps=n * 30) == 0
    b = sp.read_hash_list(root / "b.txt")
    assert len(b) >= 30 and all(share[h] == "train" and src[h] in ("community", "scr_ladder") for h in b)
    assert {fam[h] for h in b} == {"fighting_spirit", "other"}
    with pytest.raises(ValueError, match="sized by the mix cells"):
        run("mix", "m.txt", steps=n * 30)
    assert run("mix", "m.txt") == 0
    m = sp.read_hash_list(root / "m.txt")
    teacher = {h for h in share if share[h] == "train" and src[h] == "botgen"}
    assert teacher and teacher <= m and m - teacher
    assert all(share[h] == "train" and src[h] in ("community", "scr_ladder", "botgen") for h in m)
    assert all(fam[h] == "fighting_spirit" for h in m - teacher)
    gone = [sorted(b)[0], sorted(m - teacher)[0], sorted(teacher)[0], sorted(v)[0]]
    sp.write_hash_list(root / "gone.txt", gone)
    cells = tmp_path / "cells.toml"
    cells.write_text(_listed(CELLS.read_text(encoding="utf-8"), "gone.txt"), encoding="utf-8")
    assert run("bc", "b2.txt", steps=n * 30, cells=cells) == 0 and run("mix", "m2.txt", cells=cells) == 0
    assert not (sp.read_hash_list(root / "b2.txt") | sp.read_hash_list(root / "m2.txt")) & set(gone)
    assert run("val", "v2.txt", steps=n * 3, cells=cells) == 0 and sp.read_hash_list(root / "v2.txt") == v
