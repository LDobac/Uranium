import json
import shutil

import pytest

import test_imagine_cmp as tic
import test_train_stage2 as ts2
from test_part_norm import on_sizes
from test_train_stage1 import BELIEF, SOURCES, TINY
from test_train_stage2 import data  # noqa: F401
from uranium.shard import loader as ld

pytestmark = pytest.mark.cpp

torch = pytest.importorskip("torch")

PART = "summary.part_norm"


@pytest.fixture(scope="module")
def stage1_on(data, tmp_path_factory):  # noqa: F811
    from uranium import train
    from uranium.model.world import WMConfig

    d = tmp_path_factory.mktemp("part_norm_s1")
    s1 = train.Trainer(tic.tcfg(), ld.catalog([data]), "cpu", net_sizes=on_sizes(TINY), wm_cfg=WMConfig(action=16, sample=16), belief_kw=BELIEF,
                       feed_opt={"sources": SOURCES}, provisional=True)
    try:
        assert s1.train()
        s1.save(d)
    finally:
        s1.close()
    return d


def flipped(src, dst):
    from uranium import train

    shutil.copytree(src, dst)
    meta = json.loads((dst / train.STATE).read_text(encoding="utf-8"))
    meta["net_config"]["summary"]["part_norm"] = not meta["net_config"]["summary"]["part_norm"]
    (dst / train.STATE).write_text(json.dumps(meta), encoding="utf-8")
    return dst


def test_train2_init_same_setting_loads_032_r31_8_041_r33(data, stage1_on, monkeypatch):  # noqa: F811
    from safetensors.torch import load_file

    from uranium import train

    monkeypatch.setattr(ts2, "TINY", on_sizes(TINY))
    tr = ts2.make(data)
    try:
        tr.init_weights(stage1_on)
        want = load_file(str(stage1_on / train.MODEL))
        got = tr.model.state_dict()
        assert tr.model.net.encoder.part_norm and tr.init_from["step"] == 1
        assert got.keys() == want.keys() and all(torch.equal(got[k], want[k]) for k in want)
    finally:
        tr.close()


def test_train2_init_other_setting_refused_032_r28_3_032_r31_8(data, stage1_on, tmp_path, monkeypatch):  # noqa: F811
    tr = ts2.make(data)
    try:
        assert not tr.model.net.encoder.part_norm
        with pytest.raises(RuntimeError, match=f"{PART}.*032-R31"):
            tr.init_weights(stage1_on)
    finally:
        tr.close()
    monkeypatch.setattr(ts2, "TINY", on_sizes(TINY))
    tr = ts2.make(data)
    try:
        with pytest.raises(RuntimeError, match=f"{PART}.*032-R31"):
            tr.init_weights(flipped(stage1_on, tmp_path / "off"))
    finally:
        tr.close()


def test_compare_init_other_setting_refused_032_r28_3_032_r31_8(data, stage1_on, tmp_path, monkeypatch):  # noqa: F811
    tr = tic.make(data)
    try:
        with pytest.raises(RuntimeError, match=f"{PART}.*032-R31"):
            tr.init_weights(stage1_on)
    finally:
        tr.close()
    monkeypatch.setattr(tic, "TINY", on_sizes(TINY))
    tr = tic.make(data)
    d = tmp_path / "trained"
    d.mkdir()
    try:
        tr.init_weights(stage1_on)
        assert tr.model.net.encoder.part_norm and tr.train()
        tr.save(d)
    finally:
        tr.close()
    monkeypatch.setattr(tic, "TINY", TINY)
    ev = tic.make(data, "eval")
    try:
        with pytest.raises(RuntimeError, match=f"{PART}.*032-R31"):
            ev.init_trained(d)
    finally:
        ev.close()
