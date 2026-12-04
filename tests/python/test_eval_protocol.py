import copy
import hashlib
import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from eval_helpers import (
    CLEAN_GIT,
    CUE,
    DEAD,
    HUMAN,
    HUMAN_DS,
    LIN,
    ROOT,
    SHA,
    TAILS,
    TEACHER,
    all_outputs,
    fake_game_order,
    record,
    set_outputs,
    train_log_output,
)

from uranium.measure import eval_common as ec
from uranium.measure import lineage, protocol
from uranium.measure import tables


@pytest.fixture(autouse=True)
def _game_order(monkeypatch):
    fake_game_order(monkeypatch)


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

CK1_POINTS = [p for p in LIN["point"] if p.get("ck1_checkpoint")]


def plan_file(name: str) -> dict:
    return tomllib.loads((ROOT / "config" / "plans" / name).read_text(encoding="utf-8"))


def test_conditions_frozen_050_ac5():
    assert {p: s["conditions_sha256"] for p, s in LIN["plan"].items()} == FROZEN
    for pid in LIN["plan"]:
        plan = lineage.check_template(LIN, pid)
        assert plan["name"] == lineage.NAME and lineage.conditions_sha256(plan) == FROZEN[pid]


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


def test_zero_last_failed_pinned_per_plan_050_r9():
    zlf = {pid: tomllib.loads(protocol.render(LIN, pid, "c", "n"))["zero_last_failed"] for pid in LIN["plan"]}
    assert zlf["rush_check"] is False and zlf["macro"] is False
    assert zlf["tvz_bc"] and zlf["t1_bc"] and zlf["t0_100"] and zlf["t0_300"] and zlf["t0_600"] and zlf["ac1_stoch_lf0"]
    assert not zlf["tvz_rl"] and not zlf["t1_rl"] and not zlf["ac1_stoch_real"] and not zlf["ac1_argmax_real"]


def test_edited_template_is_refused_050_ac5(tmp_path):
    lin = copy.deepcopy(LIN)
    text = (ROOT / lin["plan"]["tvz_bc"]["template"]).read_text(encoding="utf-8").replace("zero_last_failed = true", "zero_last_failed = false")
    f = tmp_path / "tvz.toml"
    f.write_text(text, encoding="utf-8")
    lin["plan"]["tvz_bc"]["template"] = str(f)
    with pytest.raises(protocol.Refused, match="conditions"):
        protocol.render(lin, "tvz_bc", "c", "n")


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
    assert n["zero_last_failed"] is True and n["max_frames"] == 86400 and n["wall_timeout_s"] == 7200
    assert {m["p0"]["sample"] for m in n["matchup"]} == {"stochastic"}
    t300 = tables.game_keys(tomllib.loads(protocol.render(LIN, "t0_300", "c", "n")))
    assert set(tables.game_keys(plan)) <= set(t300)


def test_val500_race_needs_per_race_output_050_r9(tmp_path):
    f = tmp_path / "v.json"
    base = {"split": "val", "games": 500, "selection_seed": 1, "action_top1": 0.72}
    f.write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(SystemExit, match="no `by_enemy_race` with terran, protoss, zerg"):
        protocol.main(["check-bc-eval", str(f), "--metric", "val500_race"])
    per = {r: {"steps": 10, "action_top1": 0.7, "nll": {"action": 0.9}} for r in ("terran", "protoss", "zerg")}
    f.write_text(json.dumps({**base, "by_enemy_race": per}), encoding="utf-8")
    protocol.main(["check-bc-eval", str(f), "--metric", "val500_race"])
    v, r = LIN["metric"]["val500"], LIN["metric"]["val500_race"]
    assert {k: v[k] for k in ("datasets", "split", "games", "seed", "backend", "config")} == {k: r[k] for k in ("datasets", "split", "games", "seed", "backend", "config")}


def fake_checkpoint(tmp_path: Path, run: str = "m2-s2e2") -> Path:
    d = tmp_path / "checkpoints" / run / "ckpt-1"
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"weights")
    return d


def accepted(bot: str) -> str:
    return tomllib.loads(protocol.BOTS.read_text(encoding="utf-8"))["bot"][bot]["sha256"][0]


def job_args(tmp_path, ck, metrics, hosts_text='[[host]]\naddr = "h:7700"\nmax_games = 3\n', point="s2e2", bot_lines=None):
    hosts = tmp_path / "hosts.toml"
    hosts.write_text(hosts_text, encoding="utf-8")
    args = ["job", "--lineage", "m2", "--point", point, "--checkpoint", str(ck), "--metrics", metrics, "--job", "j",
            "--hosts", str(hosts), "--out-root", str(tmp_path / "eval")]
    if bot_lines is not None:
        f = tmp_path / "bots.txt"
        f.write_text("".join(f"{line}\n" for line in bot_lines), encoding="utf-8")
        args += ["--bot-hashes", str(f)]
    return args


def test_git_state_outside_a_checkout_refused_050_ac5(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    with pytest.raises(protocol.Refused, match="not a git checkout"):
        protocol.git_state()


def test_check_bc_eval_refuses_other_metrics_050_r9(tmp_path):
    f = tmp_path / "x.json"
    f.write_text(json.dumps({"split": "val", "games": 500, "selection_seed": 1, "action_top1": 0.7}), encoding="utf-8")
    protocol.main(["check-bc-eval", str(f), "--metric", "val500"])
    with pytest.raises(SystemExit, match="REFUSED: per_action is not a bc-eval metric"):
        protocol.main(["check-bc-eval", str(f), "--metric", "per_action"])
    with pytest.raises(SystemExit, match="MISMATCH"):
        protocol.main(["check-bc-eval", str(f), "--metric", "test"])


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
    assert rl["zero_last_failed"] is False and bc["zero_last_failed"] is True
    assert {k: v for k, v in lineage.normalize(rl).items() if k != "zero_last_failed"} == {k: v for k, v in lineage.normalize(bc).items() if k != "zero_last_failed"}
    assert tables.game_keys(rl) == tables.game_keys(bc)
    assert protocol.identify(LIN, rl) == "t0_tp_rl" and protocol.identify(LIN, bc) == "t0_tp"
    assert LIN["plan"]["t0_tp_rl"]["families"] == ["rl"]


def test_game_rows_sha256_is_the_game_order_050_r9(tmp_path):
    import numpy as np

    d = tmp_path / "dump"
    d.mkdir()
    assert protocol.game_rows_sha256(d) is None
    np.savez_compressed(d / "rows_p000.npz", game=np.array([0, 0, 1, 2, 2, 2]), frame=np.zeros(6))
    np.savez_compressed(d / "rows_p001.npz", game=np.array([3, 1]), frame=np.zeros(2))
    assert protocol.game_rows_sha256(d) == hashlib.sha256(b"2,2,3,1").hexdigest()
    np.savez_compressed(d / "rows_p000.npz", game=np.array([1, 1, 0, 2, 2, 2]), frame=np.zeros(6))
    assert protocol.game_rows_sha256(d) == hashlib.sha256(b"1,3,3,1").hexdigest()


def test_teacher_link_trees_order_games_as_the_lambda_runs_050_r9():
    names = [h["name"] for h in TEACHER["holdout"]]
    assert protocol.data_tails(TEACHER) == names and sorted(names) == ["hold_macro2", "hold_orig"]
    assert TEACHER["dump"]["expect_game_rows_sha256"] == "a29f81c1580c83db17e056b45b28de871675b30985735d0c74a67be25371bdf6"


def fake_source(root: Path, parts: dict[str, list[int]]) -> Path:
    for p, sizes in parts.items():
        (root / p).mkdir(parents=True, exist_ok=True)
        for i, n in enumerate(sizes):
            (root / p / f"shard_{i:05d}.bin.zst").write_bytes(b"x" * n)
    return root


def test_holdout_link_trees_and_fingerprint_050_r9(tmp_path):
    shared = tmp_path / "shared"
    src = fake_source(shared / "datasets/replays/shards/botgen", {"teacher-20261106-a": [3, 4], "teacher-20261107-macro2": [5]})
    lin = copy.deepcopy(LIN)
    lin["metric"]["cue_diag"]["teacher"]["holdout"] = [
        {"name": "hold_orig", "source": "datasets/replays/shards/botgen", "parts": ["teacher-20261106-a"],
         "files": 2, "files_sha256": protocol.files_fingerprint(src, ["teacher-20261106-a"])[1]},
        {"name": "hold_macro2", "source": "datasets/replays/shards/botgen", "parts": ["teacher-20261107-macro2"],
         "files": 1, "files_sha256": protocol.files_fingerprint(src, ["teacher-20261107-macro2"])[1]}]
    work = tmp_path / "work"
    assert protocol.set_data(lin, "teacher", shared, work, create=False) == ["--shards", str(work / TAILS[0]), "--shards", str(work / TAILS[1])]
    assert not work.exists()
    args = protocol.set_data(lin, "teacher", shared, work)
    assert args == ["--shards", str(work / TAILS[0]), "--shards", str(work / TAILS[1])]
    assert sorted(f.name for f in (work / TAILS[0] / "teacher-20261106-a").iterdir()) == ["shard_00000.bin.zst", "shard_00001.bin.zst"]
    (work / TAILS[1] / "teacher-20261107-macro2" / "shard_00009.bin.zst").write_bytes(b"z")
    with pytest.raises(protocol.Refused, match="hold-out hold_macro2 \\(link tree"):
        protocol.set_data(lin, "teacher", shared, work)
    (src / "teacher-20261107-macro2" / "shard_00001.bin.zst").write_bytes(b"y")
    with pytest.raises(protocol.Refused, match="hold-out hold_macro2 .*2 files"):
        protocol.set_data(lin, "teacher", shared, work)


def fake_datasets(shared: Path, extra: str | None = None) -> None:
    for i, ds in enumerate(HUMAN_DS):
        d = shared / "datasets" / ds
        d.mkdir(parents=True, exist_ok=True)
        files = {f"p0/shard_{k:05d}.bin.zst": {"sha256": f"{i}{k}" * 8, "bytes": 10 + k} for k in range(2)}
        if extra and ds == extra:
            files["p0/shard_00099.bin.zst"] = {"sha256": "e" * 64, "bytes": 1}
        (d / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")


def test_human_holdout_manifest_fingerprint_050_r9(tmp_path):
    shared = tmp_path / "shared"
    fake_datasets(shared)
    lin = copy.deepcopy(LIN)
    n, sha = protocol.manifest_fingerprint(shared, HUMAN["datasets"])
    assert n == 8
    lin["metric"]["cue_diag"]["human"] |= {"files": n, "files_sha256": sha}
    assert protocol.set_data(lin, "human", shared) == [x for ds in HUMAN["datasets"] for x in ("--dataset", ds)]
    fake_datasets(shared, extra="replays/shards/scr_ladder")
    with pytest.raises(protocol.Refused, match="hold-out human \\(dataset manifests\\): 9 files"):
        protocol.set_data(lin, "human", shared)
    with pytest.raises(protocol.Refused, match="2069 files"):
        protocol.set_data(LIN, "human", shared)


def test_check_diag_accepts_the_pinned_outputs_050_r9(tmp_path, capsys):
    out = all_outputs(tmp_path / "d")
    assert protocol.check_diag(LIN, "cue_diag", out, SHA) == []
    assert protocol.check_diag(LIN, "dead_channels", out, SHA) == []
    protocol.main(["check-diag", str(out)])
    text = capsys.readouterr().out
    assert "NOTE" not in text and "conform to the protocol" in text


@pytest.mark.parametrize("name, edit, want", [
    ("teacher", {"manifest": {"passes": ["real"], "cf_starts": None}}, "made without --cf"),
    ("teacher", {"manifest": {"backend": "cuda", "precision": "bf16"}}, "teacher dump backend: 'cuda', pinned 'rocm'"),
    ("teacher", {"manifest": {"splits": ["val"]}}, "teacher dump splits"),
    ("teacher", {"manifest": {"lanes_per_group": 8}}, "teacher dump lanes_per_group"),
    ("teacher", {"manifest": {"games": 202, "stats": {"rows": 82148, "act_rows": 15553}}}, "teacher dump games: 202, pinned 433"),
    ("teacher", {"manifest": {"data": ["/h/some/other"]}}, "not the pinned hold-out"),
    ("teacher", {"manifest": {"data": ["/h/diag_holdout/hold_orig/botgen", "/h/diag_holdout/hold_macro2/botgen"]}}, "orders the games otherwise"),
    ("teacher", {"game_rows": "210c" + "0" * 60}, "teacher dump game order (game_rows_sha256)"),
    ("teacher", {"manifest": {"cf_starts": {"T": [1280.0, 2080.0], "P": [1720.0, 3030.0], "Z": [1500.0, 3240.0]}}}, "teacher dump cf_starts"),
    ("teacher", {"manifest": {"stages": ["token", "e_pool", "h"]}}, "no activations at ['x_in', 'L1.out']"),
    ("teacher", {"probes": {"gain_method": "joint"}}, "teacher probes gain_method"),
    ("teacher", {"probes": {"boot": 300}}, "teacher probes boot: 300, pinned 500"),
    ("teacher", {"probes": {"cap": 60}}, "teacher probes cap"),
    ("teacher", {"probes": {"races": {"T": {}, "Z": {}}}}, "teacher probes races"),
    ("teacher", {"intervene": {"window": [2160.0, 8640.0]}}, "teacher intervene window"),
    ("human", {"manifest": {"games_per_split": None}}, "human dump games_per_split: None, pinned 500"),
    ("human", {"manifest": {"seed": 2}}, "human dump seed"),
    ("human", {"manifest": {"act_every": 1, "act_until": 5760.0}}, "human dump act_until"),
    ("human", {"manifest": {"read_until": None}}, "human dump read_until: None, pinned 8640"),
    ("teacher", {"manifest": {"read_until": 8640.0}}, "teacher dump read_until: 8640.0, pinned None"),
    ("human", {"manifest": {"passes": ["real", "early"]}}, "counterfactual passes not pinned"),
    ("human", {"manifest": {"data": [f"<shared>/datasets/{x}" for x in HUMAN_DS[:3]]}}, "not the pinned hold-out"),
    ("human", {"probes": {"races": {"T": {}}}}, "human probes races"),
    ("human", {"probes": {"boot": 500, "cap": 0}}, "human probes boot: 500, pinned 300"),
])
def test_check_diag_refuses_other_settings_050_r9(tmp_path, name, edit, want):
    out = all_outputs(tmp_path / "d")
    set_outputs(out / name, name, **edit)
    problems = protocol.check_diag(LIN, "cue_diag", out, SHA)
    assert any(want in p for p in problems), problems
    with pytest.raises(SystemExit):
        protocol.main(["check-diag", str(out), "--metrics", "cue_diag"])


def test_check_diag_refuses_tasks_and_checkpoint_050_r9(tmp_path):
    out = all_outputs(tmp_path / "d")
    assert any("dump checkpoint_sha256" in p for p in protocol.check_diag(LIN, "cue_diag", out, "a" * 64))
    pr = json.loads((out / "teacher" / "probes.json").read_text(encoding="utf-8"))
    pr["races"]["Z"]["tasks"]["hp|unf_token"]["rows"] = 999
    pr["races"]["Z"]["tasks"]["count|focus_rows"] = {"rows": 1, "metric": "r2", "games": 1, "metrics": {}}
    pr["dump"]["checkpoint_sha256"] = "b" * 64
    (out / "teacher" / "probes.json").write_text(json.dumps(pr), encoding="utf-8")
    hp = json.loads((out / "human" / "probes.json").read_text(encoding="utf-8"))
    hp["races"]["P"]["tasks"]["count|focus_rows"] = {"rows": 9, "skipped": "constant target 1"}
    hp["races"]["T"]["tasks"]["count|focus_rows"] = {"rows": 9, "skipped": "constant target 1"}
    (out / "human" / "probes.json").write_text(json.dumps(hp), encoding="utf-8")
    problems = protocol.check_diag(LIN, "cue_diag", out)
    assert any("hp|unf_token rows / games" in p for p in problems), problems
    assert any("teacher probes Z count|focus_rows: expected skipped" in p for p in problems), problems
    assert any("teacher probes dump checkpoint_sha256" in p for p in problems), problems
    assert any("human probes P count|focus_rows: no values (constant target 1)" in p for p in problems), problems
    assert not any("human probes T count|focus_rows" in p for p in problems), problems
    (out / "teacher" / "intervene.json").unlink()
    assert any("no " in p and "intervene.json" in p for p in protocol.check_diag(LIN, "cue_diag", out))


@pytest.mark.parametrize("edit, want", [
    (None, "no "),
    ({"finished": None}, "not finished"),
    ({"metrics": ["dead_channels"]}, "cue_diag not among the measured metrics"),
    ({"git": {}}, "no git commit"),
    ({"checkpoint_sha256": "c" * 64}, "protocol.json checkpoint_sha256"),
])
def test_check_diag_needs_the_finished_record_050_r9(tmp_path, edit, want):
    out = all_outputs(tmp_path / "d")
    if edit is None:
        (out / "protocol.json").unlink()
    else:
        record(out, **edit)
    problems = protocol.check_diag(LIN, "cue_diag", out, SHA)
    assert any(want in p for p in problems), problems


def test_check_dead_channels_050_r9(tmp_path):
    out = all_outputs(tmp_path / "d")
    train_log_output(out, from_update=0)
    assert any("from_update 0, pinned 600" in p for p in protocol.check_diag(LIN, "dead_channels", out))
    train_log_output(out, sp_records_from=0)
    assert any("no sp_* record" in p for p in protocol.check_diag(LIN, "dead_channels", out))
    (out / "spatial_log.json").unlink()
    assert any("spatial_log.json" in p for p in protocol.check_diag(LIN, "dead_channels", out))


def fake_set_data(lin, name, shared=None, work=None, create=True):
    fake_set_data.calls.append((name, create))
    return ["--shards", "W/hold_orig/botgen", "--shards", "W/hold_macro2/botgen"] if name == "teacher" else [x for ds in HUMAN_DS for x in ("--dataset", ds)]


def test_human_data_consistency_across_folders_050_r9(tmp_path):
    root = tmp_path / "diag"
    a = all_outputs(root / "m2-s1__ckpt-1")
    b = all_outputs(root / "bc-dagger-r1__ckpt-1137")
    assert protocol.check_diag(LIN, "cue_diag", b) == []
    set_outputs(b / "human", "human", manifest={"games": 999})
    problems = protocol.check_diag(LIN, "cue_diag", b)
    assert any("human data differs from the finished m2-s1__ckpt-1: games 999 vs 1000" in p for p in problems), problems
    assert any("human dump games: 999, pinned 1000" in p for p in problems), problems
    hp = json.loads((a / "human" / "probes.json").read_text(encoding="utf-8"))
    hp["races"]["P"]["tasks"]["count|focus_rows"]["rows"] = 7
    (a / "human" / "probes.json").write_text(json.dumps(hp), encoding="utf-8")
    set_outputs(b / "human", "human")
    assert any("P count|focus_rows [100, 20] vs [7, 20]" in p for p in protocol.check_diag(LIN, "cue_diag", b))
    record(a, finished=None)
    assert protocol.check_diag(LIN, "cue_diag", b) == []
    shutil.copytree(a, root / "m2-s1__ckpt-1.failed-1")
    assert protocol.check_diag(LIN, "cue_diag", b) == []
