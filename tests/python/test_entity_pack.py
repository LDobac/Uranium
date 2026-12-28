import numpy as np
import pytest
import torch

import model_kit as mk
from uranium import device as dv
from uranium import kernels
from uranium.agent.model import GraphedAct
from uranium.kernels import KernelError, pack
from uranium.model.config import UraniumNetConfig
from uranium.model.encoder import distance_buckets
from uranium.model.heads import table_columns
from uranium.model.net import UraniumNet


def set_lengths(obs, n):
    live = torch.arange(obs.entity_mask.shape[1], device=obs.entity_mask.device)[None] < torch.as_tensor(n, device=obs.entity_mask.device)[:, None]
    obs.entity_mask[:] = live
    obs.is_building[:] &= live
    return obs


def test_entity_pack_switch_default_off_and_listed_060_r1(monkeypatch):
    monkeypatch.delenv(pack.ENTITY_PACK, raising=False)
    assert not pack.requested()
    monkeypatch.setenv(pack.ENTITY_PACK, "fused")
    with pytest.raises(ValueError):
        pack.requested()
    assert pack.ENTITY_PACK in dv.IMPL_SWITCHES


def test_entity_pack_load_failure_is_start_error_060_r1(monkeypatch):
    def fail(name):
        raise RuntimeError(f"simulated {name}")

    monkeypatch.setattr(kernels, "_LOADED", {})
    monkeypatch.setattr(kernels, "_ERRORS", {})
    monkeypatch.setattr(kernels, "build", fail)
    ent = UraniumNet(UraniumNetConfig(), table_columns()).entity
    monkeypatch.setenv(pack.ENTITY_PACK, "off")
    assert pack.applied(ent, "cuda") == {}
    monkeypatch.setenv(pack.ENTITY_PACK, "on")
    assert pack.applied(ent, "cpu") == {pack.ENTITY_PACK: "off"}
    with pytest.raises(KernelError, match="simulated attn_pack"):
        pack.applied(ent, "cuda")
    monkeypatch.setitem(kernels._LOADED, "attn_pack", object())
    with pytest.raises(KernelError, match="simulated core_loop"):
        pack.applied(ent, "cuda")


def test_entity_pack_unsupported_shape_warns_once_060_r1(monkeypatch, capsys):
    monkeypatch.setattr(pack, "_WARNED", set())
    monkeypatch.setattr(pack, "load", lambda name: pytest.fail("loaded"))
    monkeypatch.setattr(pack, "entity_shape_unsupported", lambda *a: "head width 8 != 32")
    monkeypatch.setenv(pack.ENTITY_PACK, "on")
    ent = mk.tiny_net().entity
    assert pack.check(ent, "cuda") == "off" and pack.check(ent, "cuda") == "off"
    err = capsys.readouterr().err
    assert err.count("[kernels] WARNING") == 1 and "head width 8" in err


def test_entity_pack_plan_covers_every_live_token_032_r19():
    n = [0, 1, 64, 65, 130]
    tiles, index, pairs = pack.plan(n, 130)
    want = [r * 130 + j for r, k in enumerate(n) for j in range(k)]
    assert index.tolist() == want and pairs == sum(k * k for k in n)
    rows = [int(t + i) for t, k, first, _ in tiles for i in range(first, min(first + pack.TILE, k))]
    assert rows == list(range(sum(n)))
    assert tiles[:, 3].tolist() == [0, 1, 1 + 64 ** 2, 1 + 64 ** 2] + [1 + 64 ** 2 + 65 ** 2] * 3
    with pytest.raises(ValueError):
        pack.plan([131], 130)


def test_entity_pack_only_for_batches_without_gradient_032_r19(monkeypatch):
    seen = []
    monkeypatch.setattr(pack, "check", lambda ent, dev: "on")
    monkeypatch.setattr(pack, "encode", lambda ent, e0, obs, n: seen.append(list(n)) or ent(e0, obs))
    net = mk.tiny_net().eval()
    obs, one = mk.obs(net.cfg, 3, 6), mk.obs(net.cfg, 2, 6)
    want = net.act(obs, net.zero_state(3), 0.0)
    got = net.act(obs, net.zero_state(3), 0.0, lengths=np.array([6, 6, 6]))
    assert seen == [[6, 6, 6]] and torch.equal(want.state.g, got.state.g) and torch.equal(want.head_logp, got.head_logp)
    net.act(one, net.zero_state(2), 0.0, lengths=np.array([6, 6]))
    net.encode(obs, np.array([6, 6, 6]))
    assert seen == [[6, 6, 6]]
    net.train()
    net.act(obs, net.zero_state(3), 0.0, lengths=np.array([6, 6, 6]))
    assert seen == [[6, 6, 6]]


def gpu_net():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    torch.manual_seed(0)
    cfg = UraniumNetConfig()
    net = UraniumNet(cfg, table_columns()).cuda().eval()
    with torch.no_grad():
        net.entity.bias_table.normal_()
    return cfg, net


@pytest.mark.gpu
@pytest.mark.parametrize("n,width", [([1, 64, 65, 130, 0, 17], 192), ([256] * 3, 256), ([5, 3, 9], 64)])
def test_entity_pack_same_as_padded_gpu_032_r19_060_r1(monkeypatch, n, width):
    cfg, net = gpu_net()
    obs = set_lengths(mk.obs(cfg, len(n), width, seed=3).to("cuda"), n)
    obs.entity_mask[0, 0] = False
    obs.entity_mask[1, 2] = False
    with torch.no_grad():
        monkeypatch.setenv(pack.ENTITY_PACK, "off")
        want = net.encode(obs, np.array(n))
        monkeypatch.setenv(pack.ENTITY_PACK, "on")
        assert pack.wanted(net.entity, "cuda", n)
        got = net.encode(obs, np.array(n))
    m = obs.entity_mask
    torch.testing.assert_close(got.e[m], want.e[m], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got.x, want.x, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got.s8, want.s8, rtol=1e-4, atol=1e-4)
    tiles, index, pairs = pack.plan(n, width)
    ix = torch.from_numpy(index).cuda()
    have = kernels.load("attn_pack").buckets(torch.from_numpy(tiles).cuda(), obs.entity_pos.float().reshape(-1, 2)[ix],
                                             obs.entity_cat[..., 1].reshape(-1)[ix].long(), pairs, net.entity.buckets)
    ref = torch.cat([distance_buckets(obs.entity_pos[i:i + 1, :k], obs.entity_cat[i:i + 1, :k, 1], net.entity.buckets).flatten() for i, k in enumerate(n)])
    assert torch.equal(have.long(), ref)


@pytest.mark.gpu
def test_entity_pack_bf16_close_to_padded_gpu_032_r19_032_r8(monkeypatch):
    cfg, net = gpu_net()
    if torch.version.hip:
        pytest.skip("bf16 is the CUDA host precision (032-R8)")
    n = [40, 7, 63, 0]
    obs = set_lengths(mk.obs(cfg, 4, 64, seed=5).to("cuda"), n)
    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for mode in ("off", "on"):
            monkeypatch.setenv(pack.ENTITY_PACK, mode)
            out[mode] = net.encode(obs, np.array(n))
    monkeypatch.setenv(pack.ENTITY_PACK, "off")
    with torch.no_grad():
        exact = net.encode(obs).e[obs.entity_mask]
    m = obs.entity_mask
    assert out["on"].e.dtype == out["off"].e.dtype and out["on"].x.dtype == out["off"].x.dtype
    ref = (out["off"].e[m].float() - exact).abs().max()
    assert (out["on"].e[m].float() - exact).abs().max() <= 2 * ref + 1e-3


@pytest.mark.gpu
def test_entity_pack_act_runs_graph_parts_and_matches_graph_032_r19(monkeypatch):
    cfg, net = gpu_net()
    n = np.array([40, 7, 63])
    obs, st = set_lengths(mk.obs(cfg, 3, 64, seed=4).to("cuda"), n), net.zero_state(3, "cuda")
    ga = GraphedAct(net, torch.device("cuda"), "f32")
    monkeypatch.setenv(pack.ENTITY_PACK, "on")
    rows, packed = [], ga._packed
    monkeypatch.setattr(ga, "_packed", lambda o, s, t, lengths: rows.append((o.rows, list(lengths))) or packed(o, s, t, lengths))
    got = ga(obs, st, 0.0, n)
    assert not ga.graphs and list(ga.parts) == [(4, 64)] and not ga.eager_keys and rows == [(4, [40, 7, 63, 0])] and got.state.rows == 3 == got.head_logp.shape[0]
    monkeypatch.setenv(pack.ENTITY_PACK, "off")
    want = ga(obs, st, 0.0, n)
    assert len(ga.graphs) == 1
    assert all(torch.equal(got.chosen[k], want.chosen[k]) for k in want.chosen)
    torch.testing.assert_close(got.head_logp, want.head_logp, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(got.state.g, want.state.g, rtol=1e-4, atol=1e-4)
    ga.reset()


@pytest.mark.gpu
@pytest.mark.parametrize("n,width", [([1], 64), ([0, 64], 64), ([65, 130], 192), ([256, 3], 256), ([200, 384], 384), ([100], 100)])
def test_entity_pack_full_width_same_as_padded_gpu_032_r19_060_r1(monkeypatch, n, width):
    cfg, net = gpu_net()
    monkeypatch.setenv(pack.ENTITY_PACK, "on")
    if pack.full(net.entity, "cuda", "f32") is None:
        pytest.skip("lane path runs on HIP with 32 lanes")
    assert pack.full(net.entity, "cuda", "bf16") is None
    obs = set_lengths(mk.obs(cfg, len(n), width, seed=3).to("cuda"), n)
    obs.entity_mask[-1, 1] = False
    m = obs.entity_mask
    with torch.no_grad():
        want, got = net.encode(obs), net.encode(obs, pack.FULL)
        assert torch.isfinite(got.e).all()
        torch.testing.assert_close(got.e[m], want.e[m], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got.x, want.x, rtol=1e-4, atol=1e-4)
        tiles = kernels.load("attn_pack").live(pack.full_tiles(net.entity, len(n), width, "cuda"), m.reshape(-1)).cpu()
    live = [int(r.nonzero().max()) + 1 if r.any() else 0 for r in m.cpu()]
    assert tiles.tolist() == [[r * width, live[r], i, r * width * width] for r in range(len(n)) for i in range(0, width, pack.TILE)]


@pytest.mark.gpu
def test_entity_pack_graph_uses_full_width_and_follows_lengths_and_weights_032_r19_032_r16(monkeypatch):
    cfg, net = gpu_net()
    monkeypatch.setenv(pack.ENTITY_PACK, "on")
    if pack.full(net.entity, "cuda", "f32") is None:
        pytest.skip("lane path runs on HIP with 32 lanes")
    seen, encode = [], pack.encode
    monkeypatch.setattr(pack, "encode", lambda ent, e0, obs, n: seen.append(n) or encode(ent, e0, obs, n))
    ga = GraphedAct(net, torch.device("cuda"), "f32")
    for step, n in enumerate(([40, 7], [128, 1], [3, 90])):
        if step == 2:
            net.load_state_dict({k: v * 1.1 if k.startswith("encoder.entity.") and v.is_floating_point() else v for k, v in net.state_dict().items()})
            ga.reset()
        obs, st = set_lengths(mk.obs(cfg, 2, 128, seed=step).to("cuda"), n), net.zero_state(2, "cuda")
        got = ga(obs, st, 0.0, np.array(n))
        want = net.act(obs, st, 0.0)
        assert all(torch.equal(got.chosen[k], want.chosen[k]) for k in want.chosen)
        torch.testing.assert_close(got.head_logp, want.head_logp, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(got.state.g, want.state.g, rtol=1e-4, atol=1e-4)
    assert ga.captures == 2 and not ga.eager_keys and seen == [pack.FULL] * 6
    ga.reset()


def test_entity_pack_layer_weights_follow_weight_changes_032_r16_032_r19():
    ent = mk.tiny_net().entity
    first = pack.layer_weights(ent)
    assert pack.layer_weights(ent) is first
    y, h = ent.layers[-1], ent.heads
    qkv, bias, table, o, l1, l2 = first[-1]
    d = y.q.in_features
    assert torch.equal(qkv[:, d:2 * d], y.k.weight.t()) and torch.equal(bias[2 * d:], y.v.bias) and torch.equal(table, ent.bias_table[:, -h:].t())
    assert torch.equal(o, y.o.weight.t()) and torch.equal(l1, y.ffn.l1.weight.t()) and torch.equal(l2, y.ffn.l2.weight.t())
    for name in ("layers.0.q.weight", "layers.1.v.bias", "layers.1.ffn.l2.weight", "bias_table"):
        before = pack.layer_weights(ent)
        ent.load_state_dict({k: v + 1 if k == name else v.clone() for k, v in ent.state_dict().items()})
        now = pack.layer_weights(ent)
        assert now is not before and any(not torch.equal(a, b) for x, z in zip(before, now) for a, b in zip(x, z))
    assert not any("pack" in k for k in ent.state_dict())


def test_entity_pack_lane_path_only_for_f32_of_the_kernel_width_032_r19():
    class Mod:
        lanes = staticmethod(lambda: True)

    ent = UraniumNet(UraniumNetConfig(), table_columns()).entity
    x = torch.zeros(3, pack.WIDTH)
    assert pack.lanes(ent, x, Mod)
    assert not pack.lanes(ent, x.half(), Mod) and not pack.lanes(ent, x[:, :32], Mod)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert not pack.lanes(ent, x, Mod)
    Mod.lanes = staticmethod(lambda: False)
    assert not pack.lanes(ent, x, Mod)


@pytest.mark.gpu
def test_entity_pack_lane_path_same_as_packed_reference_gpu_032_r19_060_r1(monkeypatch):
    cfg, net = gpu_net()
    if not kernels.load("attn_pack").lanes():
        pytest.skip("lane path runs on HIP with 32 lanes")
    n, lane = [1, 64, 65, 130, 0, 17, 7, 8, 9], pack.lanes
    obs = set_lengths(mk.obs(cfg, len(n), 192, seed=6).to("cuda"), n)
    obs.entity_mask[0, 0] = False
    obs.entity_mask[3, 5:90] = False
    calls = []
    with torch.no_grad():
        e0 = net.entity.embed(obs)
        for step in range(2):
            monkeypatch.setattr(pack, "lanes", lambda *a: False)
            want = pack.encode(net.entity, e0, obs, n)
            monkeypatch.setattr(pack, "lanes", lambda *a: calls.append(lane(*a)) or calls[-1])
            got = pack.encode(net.entity, e0, obs, n)
            assert calls[-1] and torch.isfinite(got).all()
            torch.testing.assert_close(got, want, rtol=1e-4, atol=2e-5)
            net.entity.load_state_dict({k: v * 1.1 for k, v in net.entity.state_dict().items()})
        assert not torch.allclose(got, pack.encode(net.entity, e0, obs, n), rtol=1e-3, atol=1e-3)


@pytest.mark.gpu
def test_entity_pack_buckets_symmetric_per_row_gpu_032_r19():
    cfg, net = gpu_net()
    n = [1, 64, 65, 130, 9]
    obs = set_lengths(mk.obs(cfg, len(n), 192, seed=8).to("cuda"), n)
    tiles, index, pairs = pack.plan(n, 192)
    index = torch.from_numpy(index).cuda()
    got = kernels.load("attn_pack").buckets(torch.from_numpy(tiles).cuda(), obs.entity_pos.float().reshape(-1, 2)[index], obs.entity_cat[..., 1].reshape(-1)[index].long(), pairs, net.entity.buckets)
    at = 0
    for k in n:
        b = got[at:at + k * k].view(k, k)
        assert torch.equal(b, b.t())
        at += k * k
