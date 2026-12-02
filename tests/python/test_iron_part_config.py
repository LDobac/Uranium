import json
import tomllib

import pytest

from uranium.bc import iron_part_config as ipc
from uranium.model.config import model_net


def _epoch(updates=4321, sources=("iron",), lanes=16, seq_len=128, seed=18):
    by = {s: {"P": {"games": 3, "steps": 100}} for s in sources}
    return {"lanes": lanes, "seq_len": seq_len, "seed": seed,
            "s1": {"updates": 0, "games": 0, "steps": 0, "by_source": {}},
            "s2": {"updates": updates, "games": 451, "steps": 9_000_000, "by_source": by},
            "ablation_a": {"updates": 0, "games": 0, "steps": 0, "by_source": {}}}


def _flat_toml(p):
    return ipc.flat(tomllib.loads(p.read_text(encoding="utf-8")))


def test_part_config_differs_only_in_steps_047_r16_ac17(tmp_path):
    out = tmp_path / "bc_m2b_ironp01_t2.toml"
    rec = ipc.write(_epoch(), out)
    a, b = _flat_toml(ipc.TEMPLATE), _flat_toml(out)
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} <= {"steps.s2", "steps.s2_warmup"}
    assert (b["steps.s2"], b["steps.s2_warmup"]) == (4321, round(4321 * 162 / 3246)) == (rec["s2"], rec["s2_warmup"])
    assert (b["lanes"], b["seq_len"], b["micro_lanes"], b["data.seed"], b["net.core.gtrxl_memory"]) == (16, 128, 1, 18, 512)
    assert (b["lr"], b["s2_lr_scale"], b["min_lr"]) == (a["lr"], a["s2_lr_scale"], a["min_lr"])
    assert tomllib.loads(out.read_text(encoding="utf-8"))["data"]["subsample"]["fraction_by_source"] == {"iron": 1.0}
    assert "#" not in out.read_text(encoding="utf-8")
    assert rec["games"] == 451 and len(rec["sha256"]) == 64
    assert ipc.write(_epoch(), out) == rec


def test_part_config_warmup_is_irononly_rule_047_r16():
    only = tomllib.loads(ipc.TEMPLATE.read_text(encoding="utf-8"))["steps"]
    assert ipc.warmup(only["s2"]) == only["s2_warmup"]
    assert [ipc.warmup(n) for n in (3246, 9330, 18371)] == [162, 466, 917]


@pytest.mark.parametrize("epoch, msg", [
    (_epoch(sources=("iron", "botgen")), "Iron mass part has iron games only"),
    (_epoch(sources=()), "Iron mass part has iron games only"),
    (_epoch(updates=0), "updates is 0"),
    (_epoch(lanes=32, seq_len=64), "not the template's"),
    (_epoch(seed=7), "not the template's"),
])
def test_part_config_refuses_wrong_count_047_r16_ac17(tmp_path, epoch, msg):
    out = tmp_path / "c.toml"
    with pytest.raises(SystemExit, match=msg):
        ipc.write(epoch, out)
    assert not out.exists()


def test_part_config_refuses_tracked_path_and_rewrite_047_r16(tmp_path):
    with pytest.raises(SystemExit, match="outside config/"):
        ipc.write(_epoch(), ipc.CONFIG / "bc_m2b_ironp01_t2.toml")
    assert not (ipc.CONFIG / "bc_m2b_ironp01_t2.toml").exists()
    out = tmp_path / "c.toml"
    ipc.write(_epoch(), out)
    with pytest.raises(SystemExit, match="written once"):
        ipc.write(_epoch(updates=5000), out)


def test_part_config_cli_047_r16(tmp_path, capsys):
    ep = tmp_path / "epoch.json"
    ep.write_text(json.dumps(_epoch()), encoding="utf-8")
    out = tmp_path / "run.toml"
    ipc.main(["--epoch", str(ep), "--out", str(out)])
    rec = json.loads(capsys.readouterr().out)
    assert rec["config"] == str(out.resolve()) and rec["s2"] == 4321 and out.is_file()


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_part_config_reads_bom_epoch_047_r16(tmp_path, capsys, encoding):
    ep = tmp_path / "epoch.json"
    ep.write_bytes(json.dumps(_epoch(), indent=2).encode(encoding))
    assert ipc.read_epoch(ep) == _epoch()
    out = tmp_path / "run.toml"
    ipc.main(["--epoch", str(ep), "--out", str(out)])
    assert json.loads(capsys.readouterr().out)["s2"] == 4321
    assert not out.read_bytes().startswith(b"\xef\xbb\xbf")


def test_part_config_loads_047_r16_ac17(tmp_path):
    from uranium import _core

    out = tmp_path / "run.toml"
    ipc.write(_epoch(), out)
    cfg = json.loads(_core.bc_config(str(out), "s2")[0])
    ref = json.loads(_core.bc_config(str(ipc.TEMPLATE), "s2")[0])
    assert (cfg["total_steps"], cfg["warmup_steps"]) == (4321, round(4321 * 162 / 3246))
    same = ("total_steps", "warmup_steps", "steps")
    assert {k: v for k, v in cfg.items() if k not in same} == {k: v for k, v in ref.items() if k not in same}
    assert model_net(str(out)) == model_net(str(ipc.TEMPLATE))
