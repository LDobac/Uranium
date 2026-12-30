import copy
import json
import os
import tomllib
from pathlib import Path

import pytest

from eval_helpers import (
    LIN,
    ROOT,
)

from uranium.measure import eval_common as ec
from uranium.measure import lineage, protocol
from uranium.measure import tables


FROZEN = {
    "rush_check": "ed79acba03b0cbfe09a2c5fba77384b82609e4bdabd419a505d95e711c996b2b",
    "macro": "8e17896f8f6dbd5ab2992a1a7cce0db82f2f1900ab22d921a9dd24021a91897d",
    "tvz_bc": "088e2bd81edc3549f31e0d186d871b9dc6f1083d8251fcbbab740ba6728c385a",
    "tvz_rl": "dad4a4ab104e18a9f09b86a73787d51bc939c2d7dc8a28c2b99e318b615d0b0e",
    "t0_100": "30f6dd8e691b6606b7b313a80d4a0878bc504220591fc431582bc2d98b4b0fc2",
    "t0_300": "54594ce9ccfaf84d22a4e6297c6324e62d7a9993b24d7474f6d9ef278e337f6d",
    "t0_600": "0b9c682411be9414b5afb9e461a379004987021ee1c1c57e3b5f2b5eecd70f0d",
    "t1_bc": "7d3f6fcd7f6eabc30ac3f37683aa28f5a916759575fb1daf15cedf4770117405",
    "t1_rl": "e625288dac81cc035158210b17adb66df6d3554a3ba0608b3a2dc5670d07f140",
    "ac1_stoch_lf0": "10c933d68c30d1d9537aa32814ddb81ce030933d1c51b0934a2e310e3cacc8f9",
    "ac1_stoch_real": "26b945e09943581885a45e4cde93f65fd8af45d48c830e0574a12fcf9076d849",
    "ac1_argmax_real": "d6419d130914f07aad97e99e480b0e72a4fab12180cfa9f99dada8902a688917",
    "t0_tp": "0e033d973095d2fa73d140c1385c0daa74a94b7e1173dbf09c108c07f5a9d4a5",
    "t0_tp_rl": "a176734c88b906a0852d474f1a2ca1fe2c92ccbee078ed4ea93daae68ff4bf98",
}

SHARED_PLANS = [
    ("rush_check", "eval/bc-check-20261105/plans/01-rush5check.toml"),
    ("rush_check", "eval/rush5-20261105/c0-ac1/plans/01-rush5check.toml"),
    ("macro", "eval/dagger-test-r1-20261107/plans/02-macro.toml"),
    ("macro", "eval/ac1-ck-20261108/plans/01-macro.toml"),
    ("tvz_bc", "eval/dagger-tvz-r1-20261108/plans/01-tvz.toml"),
    ("tvz_rl", "eval/ac1-ck-20261108/plans/02-tvz.toml"),
    ("t0_100", "eval/bc-mix-t0-e10-20261107/plans/01-t0.toml"),
    ("t0_300", "eval/bc-e2-final/plans/01-e2-final-vs-t0.toml"),
    ("t0_600", "eval/bc-main/plans/01-bc-vs-t0.toml"),
    ("t1_bc", "eval/t1-ck1-20261108/plans/01-t1.toml"),
    ("t1_rl", "eval/ac1-ck-20261108/plans/03-t1.toml"),
    ("ac1_stoch_lf0", "eval/ac1-20261101/plans/01-bc-stoch-lf0.toml"),
    ("ac1_stoch_real", "eval/ac1-20261101/ac1-vtrace-s1-3m/plans/01-ac1-vtrace-s1-3m-stoch.toml"),
    ("ac1_argmax_real", "eval/ac1-20261101/ac1-vtrace-s1-3m/plans/02-ac1-vtrace-s1-3m-argmax.toml"),
    ("t0_tp", "eval/jepa-diag-tp-20261109/plans/02-t0.toml"),
]


def with_legacy_key(pid: str) -> dict:
    plan = tomllib.loads((ROOT / LIN["plan"][pid]["template"]).read_text(encoding="utf-8"))
    return {**plan, "zero_last_failed": LIN["plan"][pid]["recorded_zero_last_failed"]}


def test_conditions_frozen_050_ac5():
    assert {p: s["legacy_conditions_sha256"] for p, s in LIN["plan"].items() if "legacy_conditions_sha256" in s} == FROZEN
    for pid in LIN["plan"]:
        plan = lineage.check_template(LIN, pid)
        assert plan["name"] == lineage.NAME and lineage.conditions_sha256(plan) == LIN["plan"][pid]["conditions_sha256"]
        assert "zero_last_failed" not in plan
    for pid, expected in FROZEN.items():
        old = with_legacy_key(pid)
        assert lineage.conditions_sha256(old) == expected and lineage.identify_all(LIN, old) == [pid], "old jobs stay identified"


def test_removed_key_pairs_share_conditions_050_r9():
    pairs = [("tvz_bc", "tvz_rl"), ("t1_bc", "t1_rl"), ("t0_tp", "t0_tp_rl"), ("ac1_stoch_lf0", "ac1_stoch_real")]
    for a, b in pairs:
        assert LIN["plan"][a]["conditions_sha256"] == LIN["plan"][b]["conditions_sha256"]
        plan = tomllib.loads(protocol.render(LIN, a, "c", "n"))
        assert lineage.identify_all(LIN, plan) == [a, b] and lineage.identify(LIN, plan, prefer={b}) == b
    assert len({s["conditions_sha256"] for s in LIN["plan"].values()}) == len(LIN["plan"]) - len(pairs)


@pytest.mark.host_env
def test_shared_drive_plans_050_ac5():
    ec.load_env()
    shared = os.environ.get("URANIUM_SHARED_DIR")
    found = [(pid, Path(shared) / rel) for pid, rel in SHARED_PLANS] if shared else []
    found = [(pid, f) for pid, f in found if f.is_file()]
    if not found:
        pytest.skip("Checkpoint 1 eval plans not on this host")
    for pid, f in found:
        assert protocol.identify(LIN, tomllib.loads(f.read_text(encoding="utf-8"))) == pid, f


def test_zero_last_failed_recorded_per_plan_050_r9():
    assert all("zero_last_failed" not in tomllib.loads(protocol.render(LIN, pid, "c", "n")) for pid in LIN["plan"])
    zlf = {pid: LIN["plan"][pid]["recorded_zero_last_failed"] for pid in FROZEN}
    assert zlf["rush_check"] is False and zlf["macro"] is False
    assert zlf["tvz_bc"] and zlf["t1_bc"] and zlf["t0_100"] and zlf["t0_300"] and zlf["t0_600"] and zlf["ac1_stoch_lf0"]
    assert not zlf["tvz_rl"] and not zlf["t1_rl"] and not zlf["ac1_stoch_real"] and not zlf["ac1_argmax_real"]


def test_edited_template_is_refused_050_ac5(tmp_path):
    lin = copy.deepcopy(LIN)
    text = (ROOT / lin["plan"]["tvz_bc"]["template"]).read_text(encoding="utf-8").replace("wall_timeout_s = 7200", "wall_timeout_s = 7201")
    f = tmp_path / "tvz.toml"
    f.write_text(text, encoding="utf-8")
    lin["plan"]["tvz_bc"]["template"] = str(f)
    with pytest.raises(protocol.Refused, match="conditions"):
        protocol.render(lin, "tvz_bc", "c", "n")
    f.write_text("zero_last_failed = true\n" + (ROOT / LIN["plan"]["tvz_bc"]["template"]).read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(protocol.Refused, match="removed key"):
        lineage.check_template(lin, "tvz_bc")


def test_template_needs_placeholders_050_ac5(tmp_path):
    lin = copy.deepcopy(LIN)
    text = (ROOT / lin["plan"]["tvz_bc"]["template"]).read_text(encoding="utf-8").replace('"@CHECKPOINT@"', '"checkpoints/x/ckpt-1"', 1)
    f = tmp_path / "tvz.toml"
    f.write_text(text, encoding="utf-8")
    lin["plan"]["tvz_bc"]["template"] = str(f)
    with pytest.raises(protocol.Refused, match="placeholders"):
        lineage.check_template(lin, "tvz_bc")


def test_pinned_value_mismatch_is_refused_050_ac5():
    lin = copy.deepcopy(LIN)
    lin["plan"]["macro"]["max_frames"] = 86400
    with pytest.raises(protocol.Refused, match="differs from lineage.toml"):
        lineage.check_template(lin, "macro")


def test_t0_tp_template_050_r10():
    plan = tomllib.loads(protocol.render(LIN, "t0_tp", "c", "n"))
    assert plan["seeds"] == [*range(41301, 41317), *range(41351, 41367), *range(41401, 41417), *range(41451, 41467)]
    assert [(m["map"], m["games"], m["p1"]) for m in plan["matchup"]] == [
        ("fighting_spirit", 16, {"kind": "t0", "race": "terran"}), ("circuit_breaker", 16, {"kind": "t0", "race": "terran"}),
        ("fighting_spirit", 16, {"kind": "t0", "race": "protoss"}), ("circuit_breaker", 16, {"kind": "t0", "race": "protoss"})]
    n = lineage.normalize(plan)
    assert "zero_last_failed" not in n and n["max_frames"] == 86400 and n["wall_timeout_s"] == 7200
    assert {m["p0"]["sample"] for m in n["matchup"]} == {"stochastic"}
    t300 = tables.game_keys(tomllib.loads(protocol.render(LIN, "t0_300", "c", "n")))
    assert set(tables.game_keys(plan)) <= set(t300)


def test_git_state_outside_a_checkout_refused_050_ac5(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(protocol.Refused, match="not a git checkout"):
        protocol.git_state()


def test_compare_marks_backend_and_t1_platform_differences_050_r9(capsys, tmp_path):
    def stage(backend, prec, platforms=None, kind="t1"):
        return {"kind": kind, "inference": {f"{backend}@h": {"games": 300, "precision": prec}},
                "protocol": {"t1_platforms": platforms}, "counts": {"total": {"won": [10, 300]}}}
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"x": stage("cuda", "bf16-mixed", ["windows"]), "y": stage("rocm", "f32", kind="winrate")}), encoding="utf-8")
    b.write_text(json.dumps({"x": stage("rocm", "f32", ["linux"]), "y": stage("rocm", "f32", kind="winrate")}), encoding="utf-8")
    protocol.main(["compare", str(a), str(b)])
    out = capsys.readouterr().out
    assert "NOTE x: inference backend differs: cuda (bf16-mixed) vs rocm (f32)" in out
    assert "NOTE x: T1 platform differs: ['windows'] vs ['linux']" in out
    assert "NOTE y" not in out and "x total won: 10/300 vs 10/300" in out
    z = stage("rocm", "f32", kind="winrate")
    assert protocol.backend_notes({**z, "inference": {}}, z) == ["inference backend not recorded on one side: not recorded vs rocm (f32)"]
    assert protocol.backend_notes({**z, "inference": {}}, {**z, "inference": {}}) == []


def test_t0_tp_rl_template_050_r9():
    bc = tomllib.loads(protocol.render(LIN, "t0_tp", "c", "n"))
    rl = tomllib.loads(protocol.render(LIN, "t0_tp_rl", "c", "n"))
    assert LIN["plan"]["t0_tp_rl"]["recorded_zero_last_failed"] is False and LIN["plan"]["t0_tp"]["recorded_zero_last_failed"] is True
    assert lineage.normalize(rl) == lineage.normalize(bc) and tables.game_keys(rl) == tables.game_keys(bc)
    assert protocol.identify(LIN, with_legacy_key("t0_tp_rl")) == "t0_tp_rl" and protocol.identify(LIN, with_legacy_key("t0_tp")) == "t0_tp"
    assert LIN["plan"]["t0_tp_rl"]["families"] == ["rl"]




def test_050_r9_run_name_of_kept_checkpoints():
    from uranium.measure import protocol

    for p in ("ckpt-9", "gate/mix-end", "half/stage1-half1-ckpt-9", "promoted/g"):
        assert protocol.run_of(f"checkpoints/wm-x/{p}") == "wm-x"
    assert protocol.run_of("wm-x/ckpt-9") == "wm-x" and protocol.run_of("ckpt-9") == "ckpt-9"
