import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import model_kit as kit
from uranium.kernels import MASKED
from uranium.model import sym
from uranium.model.encoder import EntityEncoder, cell8, distance_buckets
from uranium.model.layers import GROUP_NORM_EPS


def test_simnorm_groups_sum_to_one_032_ac21_1():
    net = kit.tiny_net()
    with torch.no_grad():
        x = net.encode(kit.obs(net.cfg, 4, 9)).x
    g = net.cfg.summary.simnorm
    torch.testing.assert_close(x.view(4, -1, g).sum(2), torch.ones(4, x.shape[1] // g))
    assert x.shape == (4, net.cfg.summary.x)


def test_x_ignores_core_state_032_ac21_2():
    net = kit.tiny_net()
    o = kit.obs(net.cfg, 2, 6, seed=1)
    with torch.no_grad():
        s = net.zero_state(1)
        for _ in range(5):
            _, _, s = net.core_step(torch.randn(1, net.cfg.summary.x), s)
        a = net.forward_seq(o, kit.labels_from(net.act(o, net.zero_state(2), 0.0).chosen), net.zero_state(1), 2)
        b = net.forward_seq(o, kit.labels_from(net.act(o, net.zero_state(2), 0.0).chosen), s, 2)
    assert torch.equal(a.x, b.x)
    assert not torch.equal(a.s, b.s)


def test_empty_group_pool_is_zero_032_ac21_3():
    net = kit.tiny_net()
    o = kit.obs(net.cfg, 3, 8, seed=2, empty_enemy=True)
    pool = net.encoder.pool
    captured = {}
    h = pool.out.register_forward_pre_hook(lambda m, a: captured.__setitem__("oe_in", a[0]))
    with torch.no_grad():
        enc = net.encode(o)
        res = pool(enc.e, o)
    h.remove()
    q = net.cfg.summary.queries
    d = net.cfg.entity.d_model
    enemy_part = captured["oe_in"].view(3, 2 * q, d)[:, q:]
    assert torch.equal(enemy_part, torch.zeros_like(enemy_part))
    counts = res[:, -3:]
    assert torch.equal(counts[:, 1], torch.zeros(3))
    own = ((o.entity_cat[..., 1] == 0) & o.entity_mask).sum(1).float()
    torch.testing.assert_close(counts[:, 0], torch.log1p(own))


def test_scatter_before_gather_and_gather_at_unit_cell_032_ac21_4():
    net = kit.tiny_net()
    o = kit.obs(net.cfg, 2, 10, seed=3)
    enc_mod = net.encoder
    seen = {}
    h1 = enc_mod.spatial.register_forward_pre_hook(lambda m, a: seen.__setitem__("spatial_e0", a[0]))
    h2 = enc_mod.entity.register_forward_pre_hook(lambda m, a: seen.__setitem__("entity_in", a[0]))
    with torch.no_grad():
        enc = net.encode(o)
        e0 = enc_mod.entity.embed(o)
    h1.remove()
    h2.remove()
    assert torch.equal(seen["spatial_e0"], e0)
    side = net.cfg.input.map_size
    b, ch = enc.s8.shape[:2]
    small = side // 16
    for r in range(b):
        for i in range(o.entity_cat.shape[1]):
            cell = int(o.entity_cell[r, i])
            y, x = cell // side // 16, cell % side // 16
            want = e0[r, i] + enc_mod.entity.gather(enc.s8[r, :, y, x])
            torch.testing.assert_close(seen["entity_in"][r, i], want, rtol=1e-5, atol=1e-6)
            assert int(cell8(o.entity_cell[r, i], side)) == y * small + x


def ref_cnn(sp, x):
    def gn(m, t):
        return F.group_norm(t, m.num_groups, m.weight, m.bias, GROUP_NORM_EPS)

    def conv(m, t):
        return F.conv2d(t, m.weight, m.bias, m.stride, m.padding)

    x = F.relu(gn(sp.stem.norm, conv(sp.stem.conv, x)))
    skips = []
    for d in sp.downs:
        x = F.relu(gn(d.norm, conv(d.conv, x)))
        x = x + conv(d.c2, F.relu(gn(d.n1, conv(d.c1, x))))
        skips.append(x)
    for r in sp.bottleneck:
        x = x + conv(r.c2, F.relu(gn(r.n1, conv(r.c1, F.relu(gn(r.n0, x))))))
    return x, skips[:3]


def test_cnn_blocks_match_reference_032_ac21_6():
    net = kit.tiny_net()
    sp = net.encoder.spatial
    for m in sp.modules():
        if isinstance(m, torch.nn.GroupNorm):
            assert m.num_groups * 16 == m.num_channels and m.eps == GROUP_NORM_EPS
            with torch.no_grad():
                m.weight.normal_()
                m.bias.normal_()
    torch.manual_seed(4)
    c_in = net.cfg.input.spatial_channels + net.cfg.spatial.scatter_channels
    x = torch.randn(2, c_in, net.cfg.input.map_size, net.cfg.input.map_size)
    xa = x.clone().requires_grad_(True)
    xb = x.clone().requires_grad_(True)
    a = sp.stem(xa)
    skips_a = []
    for d in sp.downs:
        a = d(a)
        skips_a.append(a)
    for r in sp.bottleneck:
        a = r(a)
    b, skips_b = ref_cnn(sp, xb)
    torch.testing.assert_close(a, b)
    for p, q in zip(skips_a[:3], skips_b):
        torch.testing.assert_close(p, q)
    (a.square().sum() + sum(s.sum() for s in skips_a[:3])).backward()
    ga = {k: p.grad.clone() for k, p in sp.named_parameters() if p.grad is not None}
    sp.zero_grad()
    b, skips_b = ref_cnn(sp, xb)
    (b.square().sum() + sum(s.sum() for s in skips_b)).backward()
    torch.testing.assert_close(xa.grad, xb.grad)
    for k, p in sp.named_parameters():
        if k.startswith("scatter"):
            continue
        torch.testing.assert_close(ga[k], p.grad, msg=k)


def ref_entity(enc: EntityEncoder, e0, o):
    x = e0
    bucket = distance_buckets(o.entity_pos, o.entity_cat[..., 1], enc.buckets)
    h = enc.heads
    for l, layer in enumerate(enc.layers):
        y = layer.ln1(x)
        b, n, d = y.shape
        q, k, v = (f(y).view(b, n, h, d // h).transpose(1, 2) for f in (layer.q, layer.k, layer.v))
        bias = enc.bias_table[:, l * h:(l + 1) * h][bucket].permute(0, 3, 1, 2)
        s = (q @ k.transpose(2, 3)) / math.sqrt(d // h) + bias
        p = torch.softmax(s.masked_fill(~o.entity_mask[:, None, None, :], MASKED), 3)
        x = x + layer.o((p @ v).transpose(1, 2).reshape(b, n, d))
        x = x + layer.ffn(layer.ln2(x))
    return enc.ln_out(x)


def test_distance_bias_attention_matches_reference_032_r13():
    net = kit.tiny_net()
    o = kit.obs(net.cfg, 2, 11, seed=5)
    ent = net.encoder.entity
    e0 = ent.embed(o).detach()
    a = ent(e0, o)
    b = ref_entity(ent, e0, o)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    pos = o.entity_pos
    bucket = distance_buckets(pos, o.entity_cat[..., 1], ent.buckets)
    assert bucket.max() < 2 * ent.buckets and bucket.shape == (2, 11, 11)
    assert ent.bias_table.shape == (32, net.cfg.entity.layers * net.cfg.entity.heads)


@pytest.mark.parametrize("over", [{"d_model": 512, "heads": 16, "ffn": 2048}, {"d_model": 512, "heads": 16, "ffn": 2048, "layers": 6}, {"distance_bias": False}])
def test_encoder_size_candidates_build_and_run_032_r2(over):
    net = kit.tiny_net(entity=over)
    o = kit.obs(net.cfg, 2, 6, seed=6)
    with torch.no_grad():
        enc = net.encode(o)
    assert enc.e.shape == (2, 6, net.cfg.entity.d_model)
    assert (net.encoder.entity.bias_table is None) == (over.get("distance_bias") is False)
    assert len(net.encoder.entity.layers) == over.get("layers", 2)


def test_last_action_unknown_scalar_learned_unit_values_kept_k388():
    net = kit.tiny_net()
    o = kit.obs(net.cfg, 2, 5, seed=7)
    o.last_action_unknown[:] = torch.tensor([True, False])
    a = net.cfg.input.actions
    o.scalar[0, -a:] = 0.0
    with torch.no_grad():
        net.encoder.scalar.unknown.fill_(0.5)
        s = net.encoder.scalar.last_action(o)
        e0 = net.encoder.entity.embed(o)
        o2 = kit.obs(net.cfg, 2, 5, seed=7)
        o2.last_action_unknown[:] = torch.tensor([False, False])
        o2.scalar[0, -a:] = 0.0
        e0_flag_off = net.encoder.entity.embed(o2)
        o2.entity_cat[0, :, 3] = (o2.entity_cat[0, :, 3] + 1) % a
        e0_changed = net.encoder.entity.embed(o2)
    assert net.encoder.entity.last_action.num_embeddings == a
    assert torch.equal(s[0, -a:], torch.full((a,), 0.5))
    assert torch.equal(s[1], o.scalar[1])
    assert torch.equal(e0, e0_flag_off)
    assert not torch.allclose(e0_changed[0], e0[0])


@pytest.mark.cpp
def test_symmetry_round_trip_matches_cpp_030_ac4():
    from uranium import feat

    side = 128
    g = torch.Generator().manual_seed(8)
    grid = torch.rand(3, 2, side, side, generator=g)
    for w, h in ((128, 128), (112, 96)):
        for s in feat.TRAINING_SYMMETRIES:
            mw, mh, sy = torch.full((3,), w), torch.full((3,), h), torch.full((3,), s)
            t = sym.augment_grid(grid, mw, mh, sy)
            want = feat.augment_grid((w, h), s, grid.numpy())
            assert np.array_equal(t.numpy(), want)
            back = sym.augment_grid(t, mw, mh, sy)
            inside = torch.zeros(side, side, dtype=torch.bool)
            inside[:h, :w] = True
            assert torch.equal(back, torch.where(inside, grid, torch.zeros_like(grid)))
            tiles = torch.tensor([0, 5 * side + 7, (h - 3) * side + w - 4])
            for fw, fh in ((1, 1), (4, 3), (2, 2)):
                moved = sym.augment_rect(tiles, mw, mh, sy, fw, fh, side)
                for tile, m in zip(tiles.tolist(), moved.tolist()):
                    nx, ny = feat.augment_rect((w, h), s, tile % side, tile // side, fw, fh)
                    assert m == ny * side + nx
                assert torch.equal(sym.augment_rect(moved, mw, mh, sy, fw, fh, side), tiles)


def test_symmetry_mixed_rows_and_location_logits_round_trip_030_ac4():
    side = 32
    g = torch.Generator().manual_seed(9)
    logits = torch.randn(4, 1, side, side, generator=g)
    mw = torch.tensor([32, 30, 20, 32])
    mh = torch.tensor([32, 28, 32, 16])
    sy = torch.tensor([0, 1, 2, 3])
    back = sym.augment_grid(sym.augment_grid(logits, mw, mh, sy), mw, mh, sy)
    for r in range(4):
        inside = torch.zeros(side, side, dtype=torch.bool)
        inside[:mh[r], :mw[r]] = True
        assert torch.equal(back[r, 0], torch.where(inside, logits[r, 0], torch.zeros(())))
    t = sym.augment_grid(logits, mw, mh, sy)
    assert t[1, 0, 0, 0] == logits[1, 0, 0, 29] and t[2, 0, 0, 0] == logits[2, 0, 31, 0] and t[3, 0, 0, 0] == logits[3, 0, 15, 31]


@pytest.mark.gpu
def test_entity_encoder_kernel_path_matches_reference_032_ac21_5(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA or ROCm device")
    from uranium.kernels.attention import available

    if not available("cuda"):
        pytest.skip("attn_bias kernel not built")
    if torch.version.hip:
        pytest.skip("ROCm runs the kernel forward only, covered by test_kernels (060-R1)")
    net = kit.tiny_net(entity={"d_model": 64, "heads": 2}).to("cuda")
    o = kit.obs(net.cfg, 2, 70, seed=10).to("cuda")
    ent = net.encoder.entity
    e0 = ent.embed(o).detach()
    out = {}
    for mode in ("torch", "fused"):
        monkeypatch.setenv("URANIUM_ENTITY_ATTN", mode)
        assert ent.use_kernel(e0) == (mode == "fused")
        x = e0.clone().requires_grad_(True)
        ent.zero_grad()
        y = ent(x, o)
        y.square().sum().backward()
        out[mode] = (y.detach(), x.grad, ent.bias_table.grad.clone())
    for a, b in zip(out["fused"], out["torch"]):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-3)


def group_entropy(x, g):
    p = x.float().view(*x.shape[:-1], -1, g).clamp_min(1e-12)
    return -(p * p.log()).sum(-1).mean()


def test_simnorm_input_is_layernorm_032_ac21_7():
    from uranium.model.layers import simnorm

    net = kit.tiny_net()
    enc = net.encoder
    assert isinstance(enc.x_norm, torch.nn.LayerNorm) and enc.x_norm.normalized_shape == (net.cfg.summary.x,)
    assert enc.x_norm.elementwise_affine
    seen = {}
    h = enc.x.register_forward_hook(lambda m, i, o: seen.__setitem__("logits", o.detach()))
    with torch.no_grad():
        x = net.encode(kit.obs(net.cfg, 4, 9, seed=3)).x
    h.remove()
    with torch.no_grad():
        want = simnorm(enc.x_norm(seen["logits"]), net.cfg.summary.simnorm)
    torch.testing.assert_close(x, want)


def test_simnorm_no_saturation_on_large_logits_032_ac21_7():
    from uranium.model.layers import simnorm

    net = kit.tiny_net()
    g = net.cfg.summary.simnorm
    o = kit.obs(net.cfg, 4, 9, seed=4)
    seen = {}
    h = net.encoder.x.register_forward_hook(lambda m, i, out: seen.__setitem__("logits", out.detach()))
    with torch.no_grad():
        before = group_entropy(net.encode(o).x, g)
        raw = seen["logits"]
        net.encoder.x.weight.mul_(100.0)
        net.encoder.x.bias.mul_(100.0)
        after = group_entropy(net.encode(o).x, g)
        bare = group_entropy(simnorm(raw / raw.std() * 100.0, g), g)
    h.remove()
    torch.testing.assert_close(after, before, rtol=1e-3, atol=1e-3)
    assert after > 0.5 * math.log(g)
    assert bare < 0.5 * after
