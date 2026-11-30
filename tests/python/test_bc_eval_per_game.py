import argparse
import functools
import json

import pytest

from uranium import _core

from testkit import CPU, tiny_make

HEADS = ("action", "delay", "queued", "selected", "target_unit", "target_loc")


@pytest.fixture
def trained(tiny_config, tmp_path):
    shards = tmp_path / "varied"
    _core.write_test_shards(str(shards), "varied", 4)
    out = tmp_path / "out"
    make = functools.partial(tiny_make, None, None)
    assert _core.run_bc(make, str(tiny_config), out=str(out), shards=[str(shards)], steps=1, synthetic_maps=True) == "done"
    return shards, out / "last"


def _reports(shards, ckpt, config, **kw):
    from uranium.bc.eval import evaluate

    reps = {}
    for split in ("train", "val", "test"):
        try:
            reps[split] = evaluate([str(shards)], str(ckpt), split, None, 1, str(config), CPU, "f32", synthetic_maps=True, **kw)
        except RuntimeError:
            continue
    return {k: v for k, v in reps.items() if v["games"]}


def _shape(tiny_config, tmp_path, lanes, seq_len):
    p = tmp_path / f"bc_{lanes}x{seq_len}.toml"
    text = tiny_config.read_text(encoding="utf-8")
    p.write_text(text.replace("lanes = 2\n", f"lanes = {lanes}\n", 1).replace("seq_len = 4\n", f"seq_len = {seq_len}\n", 1), encoding="utf-8")
    return p


def _check_rows_sum_to_report(rep):
    rows = rep["per_game"]
    assert rows and len(rows) == rep["games"]
    assert len({(r["replay_sha256"], r["perspective_slot"]) for r in rows}) == len(rows)
    assert [(r["replay_sha256"], r["perspective_slot"]) for r in rows] == sorted((r["replay_sha256"], r["perspective_slot"]) for r in rows)
    assert all(len(r["replay_sha256"]) == 64 for r in rows)
    steps = sum(r["steps"] for r in rows)
    top1 = sum(r["action_top1_count"] for r in rows)
    assert steps == rep["steps"] > 0
    assert top1 / steps == rep["action_top1"]
    for k in HEADS:
        n = sum(r["nll_steps"][k] for r in rows)
        assert n == rep["nll_steps"][k], k
        s = sum(r["nll_sum"][k] for r in rows)
        assert s / max(n, 1) == pytest.approx(rep["nll"][k], rel=1e-12, abs=1e-12), k
    per = rep["by_enemy_race"]
    assert sum(x["steps"] for x in per.values()) == steps
    return rows


@pytest.mark.parametrize("shape", [(2, 4), (3, 3)], ids=["2x4", "3x3"])
def test_per_game_rows_sum_to_the_step_average_047_ac11(tiny_config, tmp_path, trained, shape):
    shards, ckpt = trained
    config = tiny_config if shape == (2, 4) else _shape(tiny_config, tmp_path, *shape)
    reps = _reports(shards, ckpt, config, per_game=True)
    assert reps
    rows = [r for rep in reps.values() for r in _check_rows_sum_to_report(rep)]
    t = shape[1]
    assert max(r["steps"] for r in rows) > 2 * t, "a game spans chunk boundaries"
    assert any(rep["games"] > shape[0] for rep in reps.values()), "more games than lanes in a split"


def test_per_game_leaves_the_default_report_unchanged_047_ac11(tiny_config, trained):
    shards, ckpt = trained
    plain = _reports(shards, ckpt, tiny_config)
    with_rows = _reports(shards, ckpt, tiny_config, per_game=True)
    assert set(plain) == set(with_rows)
    for split, rep in plain.items():
        assert "per_game" not in rep and "per_game_unit" not in rep
        extra = with_rows[split]
        assert set(extra) - set(rep) == {"per_game", "per_game_unit"}
        assert json.dumps({k: extra[k] for k in rep}, sort_keys=True) == json.dumps(rep, sort_keys=True)


def test_per_game_option_of_the_cli_047_r10(tiny_config, trained, tmp_path, capsys):
    from uranium.bc import eval as bc_eval

    shards, ckpt = trained
    parser = argparse.ArgumentParser()
    bc_eval.add_parser(parser.add_subparsers())
    base = ["bc-eval", "--shards", str(shards), "--checkpoint", str(ckpt), "--split", "train", "--backend", "cpu",
            "--config", str(tiny_config), "--synthetic-maps"]
    a = parser.parse_args(base)
    assert a.per_game is False
    assert bc_eval.main(a) == 0
    plain = json.loads(capsys.readouterr().out)
    report = tmp_path / "r.json"
    a = parser.parse_args([*base, "--per-game", "--out", str(report)])
    assert bc_eval.main(a) == 0
    printed = json.loads(capsys.readouterr().out)
    assert json.loads(report.read_text(encoding="utf-8")) == printed
    assert {k: printed[k] for k in plain} == plain
    _check_rows_sum_to_report(printed)
