import json
import math

import pytest
import torch
import torch.nn.functional as F

import model_kit as kit
import test_train_stage1 as ts1
from test_train_stage1 import data  # noqa: F401
from uranium.model.config import UraniumNetConfig, net_sizes_from_table
from uranium.model.layers import simnorm

ON = {"summary": {"part_norm": True}}


def on_sizes(base: dict) -> dict:
    out = {k: dict(v) for k, v in base.items()}
    out.setdefault("summary", {})["part_norm"] = True
    return out


def use_on(monkeypatch) -> None:
    monkeypatch.setattr(ts1, "TINY", on_sizes(ts1.TINY))


def reference_x(net, o, part_norm: bool):
    enc = net.encoder
    e_in, s8, _ = enc.front(o)
    e = enc.entity(e_in, o)
    parts = [enc.pool(e, o), enc.map(s8.flatten(1)), enc.scalar(o)]
    if part_norm:
        parts = [F.layer_norm(p, (p.shape[-1],), eps=1e-5) for p in parts]
    return simnorm(enc.x_norm(enc.x(torch.cat(parts, 1))), net.cfg.summary.simnorm)


def test_part_norm_key_default_off_and_strict_032_r31_8_032_r28():
    assert UraniumNetConfig().summary.part_norm is False
    assert net_sizes_from_table({"summary": {"part_norm": True}}) == {"summary": {"part_norm": True}}
    for bad in (1, "true", 0.0):
        with pytest.raises(ValueError, match="032-R28"):
            net_sizes_from_table({"summary": {"part_norm": bad}})
    old = kit.tiny_cfg().to_dict()
    del old["summary"]["part_norm"]
    assert UraniumNetConfig.from_dict(old).summary.part_norm is False


def test_part_norm_adds_no_parameters_032_r31_8_032_ac21_8():
    off, on = kit.tiny_net(3), kit.tiny_net(3, **ON)
    so, sn = off.state_dict(), on.state_dict()
    assert list(so) == list(sn)
    assert all(torch.equal(so[k], sn[k]) for k in so)
    assert sum(p.numel() for p in off.parameters()) == sum(p.numel() for p in on.parameters())
    assert on.encoder.part_norm and not off.encoder.part_norm


def test_part_norm_off_is_plain_concat_bit_equal_032_ac21_8():
    net = kit.tiny_net(4)
    o = kit.obs(net.cfg, 3, 9, seed=5)
    with torch.no_grad():
        assert torch.equal(net.encode(o).x, reference_x(net, o, False))
        explicit = kit.tiny_net(4, summary={"part_norm": False})
        assert torch.equal(explicit.encode(o).x, net.encode(o).x)


def test_part_norm_on_matches_reference_and_groups_sum_to_one_032_ac21_8():
    net = kit.tiny_net(4, **ON)
    off = kit.tiny_net(4)
    o = kit.obs(net.cfg, 3, 9, seed=5)
    g = net.cfg.summary.simnorm
    with torch.no_grad():
        x = net.encode(o).x
        torch.testing.assert_close(x, reference_x(net, o, True), rtol=0, atol=0)
        assert not torch.equal(x, off.encode(o).x)
    torch.testing.assert_close(x.view(3, -1, g).sum(2), torch.ones(3, x.shape[1] // g))


def test_part_norm_scale_of_one_part_does_not_change_x_032_r31_8():
    net = kit.tiny_net(5, **ON)
    o = kit.obs(net.cfg, 2, 7, seed=6)
    with torch.no_grad():
        a = net.encode(o).x
        net.encoder.map.weight.mul_(1000.0)
        net.encoder.map.bias.mul_(1000.0)
        b = net.encode(o).x
    torch.testing.assert_close(a, b, rtol=0, atol=1e-4)


def test_part_norm_backward_matches_reference_032_ac21_8():
    grads = {}
    for name in ("model", "reference"):
        net = kit.tiny_net(6, **ON)
        o = kit.obs(net.cfg, 3, 9, seed=7)
        w = torch.randn(3, net.cfg.summary.x, generator=torch.Generator().manual_seed(0))
        x = net.encode(o).x if name == "model" else reference_x(net, o, True)
        (x * w).sum().backward()
        grads[name] = {k: p.grad.clone() for k, p in net.encoder.named_parameters() if p.grad is not None}
    enc = grads["model"]
    assert enc.keys() == grads["reference"].keys()
    for k, v in grads["reference"].items():
        torch.testing.assert_close(enc[k], v, rtol=0, atol=0)
    for k in ("x.weight", "map.weight", "pool.out.weight", "pool.out_neutral.weight", "scalar.out.weight"):
        assert torch.isfinite(enc[k]).all() and float(enc[k].abs().sum()) > 0, k


def test_part_norm_ema_copy_same_032_r31_8():
    from uranium.model.world import EmaEncoder

    net = kit.tiny_net(7, **ON)
    ema = EmaEncoder(net.encoder)
    o = kit.obs(net.cfg, 2, 8, seed=8)
    assert ema.enc.part_norm
    with torch.no_grad():
        torch.testing.assert_close(ema(o), net.encode(o).x, rtol=1e-6, atol=1e-6)


@pytest.mark.cpp
def test_part_norm_trains_and_saves_meta_032_r31_8(data, tmp_path, monkeypatch):  # noqa: F811
    from uranium import train

    use_on(monkeypatch)
    tr = ts1.make(data)
    try:
        loss, _ = ts1.run(tr, 2)
        assert all(x is not None and math.isfinite(x) for x in loss)
        assert tr.model.net.encoder.part_norm and tr.model.wm.ema.enc.part_norm
        tr.save(tmp_path)
    finally:
        tr.close()
    meta = json.loads((tmp_path / train.STATE).read_text(encoding="utf-8"))
    assert meta["net_config"]["summary"]["part_norm"] is True
    assert meta["net"]["summary"]["part_norm"] is True


@pytest.mark.cpp
@pytest.mark.parametrize("graph", ["off", "manual"])
def test_part_norm_resume_bit_equal_032_ac25_041_r40(data, tmp_path, monkeypatch, graph):  # noqa: F811
    use_on(monkeypatch)
    ts1.test_resume_in_process_is_bit_equal_032_ac25_035_ac9_041_r40(data, tmp_path, monkeypatch, graph)


@pytest.mark.cpp
def test_part_norm_resume_refuses_other_setting_041_r40_032_r31_8(data, tmp_path, monkeypatch):  # noqa: F811
    off_sizes = ts1.TINY
    use_on(monkeypatch)
    on_dir, off_dir = tmp_path / "on", tmp_path / "off"
    for d, sizes in ((on_dir, ts1.TINY), (off_dir, off_sizes)):
        monkeypatch.setattr(ts1, "TINY", sizes)
        d.mkdir()
        tr = ts1.make(data)
        try:
            ts1.run(tr, 1)
            tr.save(d)
        finally:
            tr.close()
    for d, sizes in ((on_dir, off_sizes), (off_dir, on_sizes(off_sizes))):
        monkeypatch.setattr(ts1, "TINY", sizes)
        tr = ts1.make(data)
        try:
            with pytest.raises(RuntimeError, match="041-R40"):
                tr.load(d)
        finally:
            tr.close()


@pytest.mark.cpp
def test_part_norm_manual_recompute_matches_checkpoint_cpu_032_r19(data, monkeypatch):  # noqa: F811
    use_on(monkeypatch)
    ts1.test_manual_recompute_matches_checkpoint_cpu_032_r19(data, monkeypatch, 8)


@pytest.mark.cpp
def test_part_norm_segment_recompute_equals_whole_window_032_r19(data, monkeypatch):  # noqa: F811
    from uranium.model.core import State
    from uranium.model.stage1 import window_loss

    use_on(monkeypatch)
    tr = ts1.make(data)
    try:
        win = tr._window()
        m = tr.model
        m.eval()
        drop = torch.rand(2, 32, generator=torch.Generator().manual_seed(1)) < 0.5
        res = []
        for seg, recompute in ((16, True), (32, False), (16, False)):
            m.zero_grad(set_to_none=True)
            g, h, n = tr._zero_state()
            loss, _, out = window_loss(m, win, State(g, h, h.new_empty(0), h.new_empty(0), n), drop, tr.weights, seg, recompute)
            loss.backward()
            res.append((loss.detach(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, out.g.detach()))
        top = max(float(v.abs().max()) for v in res[0][1].values())
        for loss, grads, g in res[1:]:
            torch.testing.assert_close(loss, res[0][0], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(g, res[0][2], rtol=1e-5, atol=1e-6)
            assert grads.keys() == res[0][1].keys()
            for k, v in grads.items():
                ref = res[0][1][k]
                assert float((v - ref).abs().max()) <= 1e-4 * top + 1e-3 * float(ref.abs().max()), k
    finally:
        tr.close()


@pytest.mark.cpp
@pytest.mark.gpu
@pytest.mark.parametrize("pad,compiled,gseg,mix", [("off", "off", "16", 0.0), ("16", "default", "16", 0.0), ("32", "default", "8", 0.0)])
def test_part_norm_graph_replay_equals_eager_gpu_032_r19_032_r31_8(data, monkeypatch, pad, compiled, gseg, mix):  # noqa: F811
    use_on(monkeypatch)
    ts1.test_graph_replay_equals_eager_manual_without_autocast_cache_gpu_032_r19(data, monkeypatch, pad, compiled, gseg, mix)


@pytest.mark.cpp
@pytest.mark.gpu
@pytest.mark.parametrize("compiled,chunk", [("off", 8), ("default", 512)])
def test_part_norm_manual_recompute_matches_checkpoint_gpu_032_r19(data, monkeypatch, compiled, chunk):  # noqa: F811
    use_on(monkeypatch)
    ts1.test_manual_recompute_matches_checkpoint_gpu_032_r19(data, monkeypatch, compiled, chunk)


@pytest.mark.cpp
@pytest.mark.gpu
def test_part_norm_resume_graph_on_gpu_032_ac25_041_r40(data, tmp_path, monkeypatch):  # noqa: F811
    use_on(monkeypatch)
    ts1.test_resume_in_process_graph_on_gpu_032_ac25_041_r40(data, tmp_path, monkeypatch)
