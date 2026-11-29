import json
from dataclasses import replace

import pytest
import torch
from safetensors.torch import load_file

from uranium import ckpt
from uranium.bc.trainer import BcTrainer
from uranium.model.config import VariantConfig, memory_growth, net_sizes_of
from uranium.model.state import leaves

from testkit import CPU, VARIANTS, bc_cfg, feeder, make_net, net_of, params_of, tiny

OLD = 4
NEW = 32
REL = ckpt.REL_TABLE


def save_checkpoint(path, net):
    path.mkdir(parents=True)
    ckpt.save_model(path, net)
    ckpt.save_meta(path, net.cfg, {}, "f32")
    return path


def with_memory(sizes: dict, m: int, **core) -> dict:
    return {**sizes, "core": {**sizes["core"], "gtrxl_memory": m, **core}}


def tile(d: dict, b: int, t: int, start: int, n: int) -> dict:
    idx = torch.arange(start, start + n) % t
    return {k: x.view(b, t, *x.shape[1:])[:, idx].reshape(b * n, *x.shape[1:]) for k, x in d.items()}


@pytest.fixture
def gtrxl_ckpt(tmp_path):
    net = make_net(kind="Gtrxl")
    assert net.cfg.core.gtrxl_memory == OLD
    return net, save_checkpoint(tmp_path / "ck", net)


@pytest.mark.parametrize("old,new", [(OLD, NEW), (64, 512)])
def test_init_grows_rel_table_by_copy_032_r30_ac20(tiny_config, tmp_path, capsys, old, new):
    torch.manual_seed(7)
    cfg = make_net(kind="Gtrxl").cfg
    cfg.core.gtrxl_memory = old
    net = net_of(cfg)
    d = save_checkpoint(tmp_path / "ck", net)
    cfg_json = json.dumps(bc_cfg(tiny_config))
    sizes = with_memory(net_sizes_of(net.cfg), new)
    t = BcTrainer.make(cfg_json, "init", str(d), 0, "gtrxl", CPU, "f32", None, sizes)
    assert f"core.gtrxl_memory {old} -> {new}" in capsys.readouterr().out
    src = load_file(str(d / ckpt.WEIGHTS_FILE))
    assert src[REL].shape[0] == old + 1
    got = params_of(t.net)
    assert got.keys() == src.keys()
    table = got[REL]
    assert table.shape == (new + 1, src[REL].shape[1])
    assert torch.equal(table[:old + 1], src[REL])
    assert torch.equal(table[old + 1:], src[REL][old].expand(new - old, -1))
    assert all(torch.equal(got[k], src[k]) for k in src if k != REL)
    assert t.net.cfg.core.gtrxl_memory == t.net.core.memory == new


def test_new_rows_use_no_random_numbers_032_r30(gtrxl_ckpt):
    _, d = gtrxl_ckpt
    tables = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        tables.append(ckpt.load_model(d, memory=NEW)[0].core.rel_table.detach().clone())
    assert torch.equal(tables[0], tables[1])


@pytest.mark.parametrize("old,new", [(OLD, NEW), (64, 512)])
@pytest.mark.parametrize("variant", ["plain", "all"])
@pytest.mark.parametrize("new_rows", ["copy", "random"])
def test_first_steps_match_checkpoint_032_ac20(tmp_path, variant, new_rows, old, new):
    OLD, NEW = old, new
    cfg, b, t, obs, _, _ = tiny(None if variant == "plain" else VARIANTS["all"])
    cfg.core.gtrxl_memory = OLD
    base = net_of(cfg)
    d = save_checkpoint(tmp_path / "ck", base)
    grown, _ = ckpt.load_model(d, memory=NEW)
    grown.eval()
    if new_rows == "random":
        with torch.no_grad():
            grown.core.rel_table[OLD + 1:] = torch.randn(NEW - OLD, grown.core.rel_table.shape[1], generator=torch.Generator().manual_seed(9))
    steps = OLD + 2
    rows = tile(obs, b, t, 0, steps)
    sa, sb = base.init_state(b), grown.init_state(b)
    diffs = []
    with torch.no_grad():
        for k in range(steps):
            o = {key: x.view(b, steps, *x.shape[1:])[:, k] for key, x in rows.items()}
            oa, ob = base.act(o, sa, 0.0), grown.act(o, sb, 0.0)
            sa, sb = oa["state"], ob["state"]
            diffs.append(max((oa["value"] - ob["value"]).abs().max().item(), (oa["head_log_prob"] - ob["head_log_prob"]).abs().max().item()))
            if k <= OLD:
                assert all(torch.equal(oa["action"][h], ob["action"][h]) for h in oa["action"])
    assert max(diffs[:OLD + 1]) < 1e-5
    assert diffs[OLD + 1] > 1e-5


def test_meta_and_round_trip_after_growth_032_ac20(tiny_config, shards, gtrxl_ckpt, tmp_path):
    net, d = gtrxl_ckpt
    cfg_json = json.dumps(bc_cfg(tiny_config))
    sizes = with_memory(net_sizes_of(net.cfg), NEW)
    t = BcTrainer.make(cfg_json, "init", str(d), 0, "gtrxl", CPU, "f32", None, sizes)
    out = json.loads(t.train_batch(feeder(tiny_config, shards).next(), 3e-3, 0))
    assert out["total"] is not None
    t.save(str(tmp_path / "run"), json.dumps({"step": 1}))
    meta = json.loads((tmp_path / "run" / ckpt.META_FILE).read_text(encoding="utf-8"))
    assert meta["config"]["core"]["gtrxl_memory"] == NEW
    r = BcTrainer.make(cfg_json, "resume", str(tmp_path / "run"), 0, "gtrxl", CPU, "f32", None, sizes)
    pa, pr = params_of(t.net), params_of(r.net)
    assert pa.keys() == pr.keys() and all(torch.equal(pa[k], pr[k]) for k in pa)
    loaded, _ = ckpt.load_model(tmp_path / "run")
    assert loaded.core.memory == NEW and loaded.core.rel_table.shape[0] == NEW + 1


def test_growth_refusals_032_r30_ac20(tiny_config, gtrxl_ckpt, tmp_path):
    net, d = gtrxl_ckpt
    cfg_json = json.dumps(bc_cfg(tiny_config))
    sizes = net_sizes_of(net.cfg)
    grown = with_memory(sizes, NEW)
    with pytest.raises(ValueError, match="032-R28"):
        BcTrainer.make(cfg_json, "resume", str(d), 0, "gtrxl", CPU, "f32", None, grown)
    with pytest.raises(ValueError, match="032-R28"):
        BcTrainer.make(cfg_json, "init", str(d), 0, "gtrxl", CPU, "f32", None, with_memory(sizes, NEW, hidden=48))
    big = BcTrainer.make(cfg_json, "init", str(d), 0, "gtrxl", CPU, "f32", None, grown)
    big.save(str(tmp_path / "big"), json.dumps({"step": 0}))
    with pytest.raises(ValueError, match="032-R28"):
        BcTrainer.make(cfg_json, "init", str(tmp_path / "big"), 0, "gtrxl", CPU, "f32", None, sizes)
    with pytest.raises(ValueError, match="032-R28"):
        BcTrainer.make(cfg_json, "resume", str(tmp_path / "big"), 0, "gtrxl", CPU, "f32", None, sizes)
    with pytest.raises(ValueError, match="032-R30"):
        ckpt.load_model(d, memory=OLD)
    lstm = make_net()
    ld = save_checkpoint(tmp_path / "lstm", lstm)
    lstm_grown = with_memory(net_sizes_of(lstm.cfg), NEW)
    assert memory_growth(lstm.cfg, replace(lstm.cfg, core=replace(lstm.cfg.core, gtrxl_memory=NEW))) is None
    with pytest.raises(ValueError, match="032-R28"):
        BcTrainer.make(cfg_json, "init", str(ld), 0, "lstm", CPU, "f32", None, lstm_grown)
    with pytest.raises(ValueError, match="032-R30"):
        ckpt.load_model(ld, memory=NEW)


def test_same_memory_init_is_unchanged_032_r30_ac20(tiny_config, gtrxl_ckpt, capsys):
    net, d = gtrxl_ckpt
    cfg_json = json.dumps(bc_cfg(tiny_config))
    assert memory_growth(net.cfg, net.cfg) is None
    t = BcTrainer.make(cfg_json, "init", str(d), 0, "gtrxl", CPU, "f32", None, net_sizes_of(net.cfg))
    assert "032-R30" not in capsys.readouterr().out
    pa, pt = params_of(net), params_of(t.net)
    assert pa.keys() == pt.keys() and all(torch.equal(pa[k], pt[k]) for k in pa)
    assert t.net.core.memory == OLD


@pytest.mark.parametrize("variant", ["plain", "outer"])
def test_memory_512_step_matches_sequence_032_ac20(variant):
    cfg, b, t, obs, labels, _ = tiny(None if variant == "plain" else replace(VARIANTS["outer"], outer=32))
    cfg.core.gtrxl_memory = 512
    seq_len, batches = 128, 5
    net = net_of(cfg)
    with torch.no_grad():
        s = net.init_state(b)
        values = []
        for i in range(batches):
            out = net.forward_seq(tile(obs, b, t, i * seq_len, seq_len), tile(labels, b, t, i * seq_len, seq_len), None, s, seq_len)
            s = net.detach_state(out["state"])
            values.append(out["value"].view(b, seq_len, -1))
        seq_values = torch.cat(values, 1)
        n = batches * seq_len
        rows = tile(obs, b, t, 0, n)
        st = net.init_state(b)
        step_values = []
        for k in range(n):
            o = {key: x.view(b, n, *x.shape[1:])[:, k] for key, x in rows.items()}
            r = net.act(o, st, 0.0)
            st = r["state"]
            step_values.append(r["value"])
    assert torch.allclose(seq_values, torch.stack(step_values, 1), atol=1e-4)
    for x, y in zip(leaves(s), leaves(st)):
        assert x.dtype == y.dtype and torch.allclose(x.float(), y.float(), atol=1e-4)


def test_memory_grows_only_alone_032_r30():
    net = make_net(kind="Gtrxl")
    c = net.cfg
    longer = replace(c, core=replace(c.core, gtrxl_memory=NEW))
    assert memory_growth(c, longer) == (OLD, NEW)
    assert memory_growth(longer, c) is None
    assert memory_growth(c, replace(c, core=replace(c.core, gtrxl_memory=NEW, hidden=48))) is None
    assert memory_growth(c, replace(longer, variant=VariantConfig(outer=2))) == (OLD, NEW)
