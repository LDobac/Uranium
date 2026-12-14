import time

import pytest
import torch

import model_kit as kit
from uranium.model.batch import ActionBatch
from uranium.model.bins import BinLayout, priv_bins
from uranium.model.world import LOSS, WIN, WMActions, WMConfig, WMTarget, WorldModel, target_masks, wm_loss

SELF_BINS = [64, 2, 4, 16, 16, 7, 2, 64]
WM_SMALL = dict(action=16, sample=16)
NET_SMALL = dict(memory={"tokens": 4, "write_every": 4}, world={"hidden": 32, "recon_hidden": 16})


def setup(seed=0, **wm):
    net = kit.tiny_net(seed, **NET_SMALL)
    torch.manual_seed(seed + 100)
    cfg = WMConfig(**{**WM_SMALL, **wm})
    model = WorldModel(net.cfg, net.table, SELF_BINS, priv_bins([3] * 268), cfg).make_ema(net.encoder)
    return net, model


def rand_actions(net, rows, n, g):
    a = net.cfg.input.actions
    side = net.cfg.input.map_size
    sel = torch.randint(0, n + 1, (rows, 12), generator=g)
    return ActionBatch(torch.randint(0, a, (rows,), generator=g), torch.randint(0, 2, (rows,), generator=g), sel,
                       torch.randint(0, n, (rows,), generator=g), torch.randint(0, side * side, (rows,), generator=g))


def rand_target(net, model, lanes, tp, g, first=None, valid=None, iron=None):
    a = net.cfg.input.actions
    s, p = model.self_layout, model.priv_layout

    def idx(layout):
        return (torch.rand(lanes, tp, layout.values, generator=g) * layout.count.float()).long()

    def bits(*shape):
        return torch.rand(*shape, generator=g) < 0.3

    first = torch.zeros(lanes, tp, dtype=torch.bool) if first is None else first
    valid = torch.ones(lanes, tp, dtype=torch.bool) if valid is None else valid
    iron = torch.zeros(lanes, tp, dtype=torch.bool) if iron is None else iron
    return WMTarget(idx(s), torch.rand(lanes, tp, s.values, generator=g), idx(p), torch.rand(lanes, tp, p.values, generator=g),
                    bits(lanes, tp, 3, 4), bits(lanes, tp, 3), bits(lanes, tp, 3, a), torch.randint(0, 3, (lanes, tp), generator=g),
                    torch.ones(lanes, tp, dtype=torch.bool), torch.zeros(lanes, tp, dtype=torch.bool), valid, first, iron)


def rand_acts(net, lanes, steps, tp, g):
    a = net.cfg.input.actions
    cells = model_cells(net)
    return WMActions(torch.randint(0, a, (lanes, tp), generator=g), torch.randint(0, cells, (lanes, tp), generator=g),
                     torch.randint(0, 4, (lanes, steps, 2, a), generator=g).float(), torch.randint(0, 4, (lanes, steps, 2, cells), generator=g).float())


def model_cells(net):
    return net.cfg.heads.imagine_grid ** 2 + 1


def segment(net, model, lanes=2, steps=12, n=6, seed=0, first=None, valid=None, iron=None):
    g = torch.Generator().manual_seed(seed)
    tp = steps + 32
    obs = kit.obs(net.cfg, lanes * tp, n, seed)
    seg_rows = torch.arange(lanes * tp).view(lanes, tp)[:, :steps].reshape(-1)
    first_t = torch.zeros(lanes, tp, dtype=torch.bool) if first is None else first
    labels = rand_actions(net, lanes * steps, n, g)
    return dict(obs=obs, seg_rows=seg_rows, labels=labels, tgt=rand_target(net, model, lanes, tp, g, first_t, valid, iron),
                acts=rand_acts(net, lanes, steps, tp, g), lanes=lanes, steps=steps, tp=tp, unknown=torch.zeros(lanes, steps, dtype=torch.bool))


def run_loss(net, model, d, generator_seed=0, **kw):
    lanes, steps = d["lanes"], d["steps"]
    sub = d["obs"].index(d["seg_rows"])
    enc = net.encode(sub)
    first = d["tgt"].first[:, :steps]
    s, _, _, bank = net.core.seq_bank(enc.x.view(lanes, steps, -1), net.zero_state(lanes), first)
    x_target = model.ema_targets(d["obs"], lanes)
    b = torch.zeros(lanes, steps, model.cfg.sample)
    gen = torch.Generator().manual_seed(generator_seed)
    return wm_loss(model, net, s, enc, d["labels"], bank, x_target, b, d["tgt"], d["acts"], d["unknown"], gen, **kw)


def test_heads_shapes_and_simnorm_035_ac1():
    net, model = setup()
    rows = 5
    gr = torch.randn(rows, net.cfg.state_width())
    a = torch.randn(rows, model.cfg.action)
    b = torch.randn(rows, model.cfg.sample)
    for k in (1, 8, 32):
        out = model.heads(gr, a, b, k)
        assert out.x.shape == (rows, net.cfg.summary.x)
        torch.testing.assert_close(out.x.view(rows, -1, 8).sum(-1), torch.ones(rows, net.cfg.summary.x // 8))
        assert out.self_logits.shape == (rows, sum(SELF_BINS))
        assert out.priv_logits.shape == (rows, model.priv_layout.width)
        assert out.event.shape == (rows, 4) and out.outcome.shape == (rows, 3)
        assert out.terminal.shape == (rows,) and out.mask.shape == (rows, net.cfg.input.actions)
    assert model.recon(torch.randn(rows, net.cfg.summary.x)).shape == (rows, sum(SELF_BINS))


def test_heads_simnorm_input_is_layernorm_035_ac1():
    from uranium.model.layers import simnorm

    net, model = setup()
    rows, dx = 5, net.cfg.summary.x
    g = torch.Generator().manual_seed(7)
    gr = torch.randn(rows, net.cfg.state_width(), generator=g)
    a = torch.randn(rows, model.cfg.action, generator=g)
    b = torch.randn(rows, model.cfg.sample, generator=g)
    for k, head in zip((1, 8, 32), model.heads_k):
        assert isinstance(head.x_norm, torch.nn.LayerNorm) and head.x_norm.normalized_shape == (dx,)
        seen = {}
        h = head.out.register_forward_hook(lambda m, i, o: seen.__setitem__("raw", o.detach()))
        with torch.no_grad():
            out = model.heads(gr, a, b, k)
            want = simnorm(head.x_norm(seen["raw"][:, :dx]), 8)
        h.remove()
        torch.testing.assert_close(out.x, want)


def test_heads_simnorm_no_saturation_on_large_logits_035_ac1():
    net, model = setup()
    rows = 6
    g = torch.Generator().manual_seed(8)
    gr = torch.randn(rows, net.cfg.state_width(), generator=g)
    a = torch.randn(rows, model.cfg.action, generator=g)
    b = torch.randn(rows, model.cfg.sample, generator=g)

    def ent(x):
        p = x.view(rows, -1, 8).clamp_min(1e-12)
        return -(p * p.log()).sum(-1).mean()

    for k, head in zip((1, 8, 32), model.heads_k):
        with torch.no_grad():
            before = ent(model.heads(gr, a, b, k).x)
            head.out.weight.mul_(100.0)
            head.out.bias.mul_(100.0)
            after = ent(model.heads(gr, a, b, k).x)
        torch.testing.assert_close(after, before, rtol=1e-3, atol=1e-3)
        assert after > 0.5 * torch.log(torch.tensor(8.0))


def test_simnorm_stats_one_hot_uniform_mask_and_logit_std_035_r13():
    from uranium.model.layers import simnorm, simnorm_sums, simnorm_summary

    rows, d = 4, 64
    one = torch.zeros(rows, d // 8, 8)
    one[..., 3] = 1.0
    one = one.view(rows, d)
    uni = torch.full((rows, d), 1.0 / 8)
    keep = torch.ones(2, rows, dtype=torch.bool)
    s = simnorm_sums(torch.stack([one, uni]), 8, keep)
    assert s.shape == (2, 5) and float(s[0, 0]) == rows * d // 8
    a, b = simnorm_summary(s[0]), simnorm_summary(s[1])
    assert a["max_p"] == 1.0 and a["sat"] == 1.0 and a["entropy"] == 0.0 and a["logit_std"] > 20.0
    assert b["max_p"] == pytest.approx(0.125) and b["sat"] == 0.0 and b["entropy"] == pytest.approx(1.0, abs=1e-6)
    assert b["logit_std"] == pytest.approx(0.0, abs=1e-6)
    half = torch.cat([one[:2], uni[2:]])[None]
    m = simnorm_summary(simnorm_sums(half, 8, torch.tensor([[True, True, False, False]]))[0])
    assert m["max_p"] == 1.0 and m["sat"] == 1.0
    assert simnorm_summary(simnorm_sums(half, 8, torch.zeros(1, rows, dtype=torch.bool))[0]) == dict.fromkeys(m)
    g = torch.Generator().manual_seed(3)
    z = torch.randn(rows, d, generator=g) * 2.5 + torch.randn(rows, d // 8, 1, generator=g).expand(rows, d // 8, 8).reshape(rows, d) * 5.0
    want = z.view(rows, -1, 8).var(-1, correction=0).mean().sqrt()
    got = simnorm_summary(simnorm_sums(simnorm(z, 8)[None], 8, keep[:1])[0])
    assert got["logit_std"] == pytest.approx(float(want), rel=1e-4)
    ent = -(simnorm(z, 8).view(rows, -1, 8) * simnorm(z, 8).view(rows, -1, 8).log()).sum(-1).mean() / torch.log(torch.tensor(8.0))
    assert got["entropy"] == pytest.approx(float(ent), rel=1e-5)


def test_old_checkpoint_without_simnorm_layernorm_refused_032_r31(tmp_path):
    from safetensors.torch import save_file

    from uranium import train

    net, model = setup()
    sd = net.state_dict()
    save_file({k: sd[k].contiguous() for k in sorted(sd) if "x_norm" not in k}, str(tmp_path / "old.safetensors"))
    with pytest.raises(RuntimeError, match="LayerNorm ahead of SimNorm"):
        train.load_model(net, tmp_path / "old.safetensors")


def test_other_load_errors_keep_their_message_032_r31(tmp_path):
    from safetensors.torch import save_file

    from uranium import train

    net, model = setup()
    sd = {k: v.contiguous() for k, v in net.state_dict().items()}
    k = next(k for k in sorted(sd) if k.endswith(".weight") and sd[k].dim() == 2)
    sd[k] = torch.zeros(sd[k].shape[0] + 1, sd[k].shape[1])
    save_file(sd, str(tmp_path / "bad.safetensors"))
    with pytest.raises(RuntimeError, match="size mismatch") as e:
        train.load_model(net, tmp_path / "bad.safetensors")
    assert "LayerNorm" not in str(e.value)


def test_head_layernorm_touches_only_latent_035_ac1():
    net, model = setup()
    rows = 4
    g = torch.Generator().manual_seed(9)
    gr = torch.randn(rows, net.cfg.state_width(), generator=g)
    a = torch.randn(rows, model.cfg.action, generator=g)
    b = torch.randn(rows, model.cfg.sample, generator=g)
    for k, head in zip((1, 8, 32), model.heads_k):
        with torch.no_grad():
            before = model.heads(gr, a, b, k)
            head.x_norm.weight.copy_(torch.rand(head.x_norm.weight.shape, generator=g) * 3)
            head.x_norm.bias.copy_(torch.randn(head.x_norm.bias.shape, generator=g))
            after = model.heads(gr, a, b, k)
        assert not torch.allclose(after.x, before.x)
        for name in ("self_logits", "priv_logits", "event", "outcome", "terminal", "mask"):
            assert torch.equal(getattr(after, name), getattr(before, name)), name


def test_ema_copy_has_layernorm_and_follows_updates_035_r2():
    net, model = setup()
    ema = model.ema.enc.x_norm
    assert isinstance(ema, torch.nn.LayerNorm) and not ema.weight.requires_grad
    torch.testing.assert_close(ema.weight, net.encoder.x_norm.weight.detach())
    with torch.no_grad():
        net.encoder.x_norm.weight.fill_(3.0)
        net.encoder.x_norm.bias.fill_(-1.0)
    w0, b0 = ema.weight.clone(), ema.bias.clone()
    model.ema.update(net.encoder, 0.25)
    torch.testing.assert_close(ema.weight, w0 + 0.25 * (3.0 - w0))
    torch.testing.assert_close(ema.bias, b0 + 0.25 * (-1.0 - b0))


def test_unknown_action_replaces_whole_input_035_ac1():
    net, model = setup()
    a = torch.randn(4, model.cfg.action)
    out = model.unknown(a, torch.tensor([True, False, True, False]))
    assert torch.equal(out[0], model.unknown_action.detach()) and torch.equal(out[2], model.unknown_action.detach())
    assert torch.equal(out[1], a[1]) and torch.equal(out[3], a[3])


def test_detail_drop_zeros_only_detail_parts_035_ac1():
    net, model = setup()
    g = torch.Generator().manual_seed(1)
    rows, n = 64, 6
    obs = kit.obs(net.cfg, rows, n, 1)
    with torch.no_grad():
        enc = net.encode(obs)
        act = rand_actions(net, rows, n, g)
        cell = torch.randint(0, model_cells(net), (rows,), generator=g)
        drop = torch.ones(rows, dtype=torch.bool)
        dropped = model.action_full(enc, act, cell, drop)
        info = net.table.info(act.action)
        q = act.queued * info["uses_queued"].long()
        want = model.act.kind(act.action) + model.act.queued(q) + model.act.cell(cell)
        torch.testing.assert_close(dropped, want)
        kept = model.action_full(enc, act, cell, ~drop)
        has_detail = info["target_unit"] | info["target_loc"] | (info["uses_select"] & (act.selected < n).any(1))
        diff = (kept - dropped).abs().sum(1)
        assert bool((diff[has_detail] > 0).all()) and bool((diff[~has_detail] == 0).all())
        torch.testing.assert_close(model.action_coarse(act.action, cell), model.act.kind(act.action) + model.act.cell(cell))


def test_leaf_value_is_win_minus_loss_with_unknown_035_ac7():
    net, model = setup()
    gr = torch.randn(3, net.cfg.state_width())
    b = torch.randn(3, model.cfg.sample)
    with torch.no_grad():
        out = model.heads(gr, model.unknown_action.expand(3, -1), b, 1)
        p = torch.softmax(out.outcome, -1)
        torch.testing.assert_close(model.leaf_value(gr, b), p[:, WIN] - p[:, LOSS])
        assert out.allowed().dtype == torch.bool


def test_imagine_step_feeds_predicted_x_to_core_035_r10():
    net, model = setup()
    s = net.zero_state(2)
    gr = torch.randn(2, net.cfg.state_width())
    b = torch.randn(2, model.cfg.sample)
    kind = torch.tensor([3, 5])
    cell = torch.tensor([0, model_cells(net) - 1])
    with torch.no_grad():
        out, s2, st = model.imagine_step(net, s, gr, kind, cell, b)
        want, _, _ = net.core_step(out.x, s)
    torch.testing.assert_close(s2, want)
    assert int(st.n[0]) == 1


def test_ema_update_rule_and_eval_mode_035_r7():
    net, model = setup()
    model.train()
    assert not model.ema.enc.training
    before = [p.clone() for p in model.ema.enc.parameters()]
    with torch.no_grad():
        for p in net.encoder.parameters():
            p.add_(1.0)
    model.ema.update(net.encoder, 0.05)
    for p0, pe, p in zip(before, model.ema.enc.parameters(), net.encoder.parameters()):
        torch.testing.assert_close(pe, 0.95 * p0 + 0.05 * p)
        assert not pe.requires_grad


def test_distance32_target_across_segment_equals_whole_game_035_ac3():
    net, model = setup()
    t = 8
    tp = t + 32
    obs = kit.obs(net.cfg, 2 * t + 32, 5, 3)
    with torch.no_grad():
        whole = model.ema_targets(obs, 1)
        seg2 = model.ema_targets(obs.index(torch.arange(t, t + tp)), 1)
    torch.testing.assert_close(seg2[0, 32:32 + t], whole[0, t + 32:t + 32 + t], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(whole[0, 32:32 + t], model.ema_targets(obs.index(torch.arange(0, tp)), 1)[0, 32:32 + t], rtol=1e-5, atol=1e-6)


def test_target_masks_stop_at_game_end_035_r9():
    lanes, steps = 1, 10
    tp = steps + 32
    first = torch.zeros(lanes, tp, dtype=torch.bool)
    first[0, 6] = True
    valid = torch.ones(lanes, tp, dtype=torch.bool)
    valid[0, 14:] = False
    cut = torch.zeros(lanes, tp, dtype=torch.bool)
    cut[0, 6:] = True
    z = torch.zeros(lanes, tp)
    tgt = WMTarget(z, z, z, z, z, z, z, z, torch.ones(lanes, tp, dtype=torch.bool), cut, valid, first, torch.zeros(lanes, tp, dtype=torch.bool))
    m = target_masks(tgt, steps, WMConfig())
    rows = list(range(steps))
    assert m["d1"]["state"][0].tolist() == [t not in (5, 13) and t < 13 for t in rows]
    assert m["d8"]["state"][0].tolist() == [False] * steps
    assert m["d1"]["interval"][0].tolist() == [t != 5 for t in rows]
    assert m["d8"]["interval"][0].tolist() == [t != 5 for t in rows]
    assert m["d8"]["terminal"][0].tolist() == [t < 5 for t in rows]
    assert m["r3"]["state"][0].tolist() == [t + 3 <= 5 or 6 <= t <= 10 for t in rows]
    assert m["d32"]["outcome"][0].tolist() == [True] * steps


def test_game_end_mask_isolates_lane_tail_035_r9():
    net, model = setup()
    lanes, steps = 1, 10
    tp = steps + 32
    valid = torch.ones(lanes, tp, dtype=torch.bool)
    valid[0, 7:] = False
    d = segment(net, model, lanes, steps, valid=valid, seed=5)
    with torch.no_grad():
        base = run_loss(net, model, d)
        tg = d["tgt"]
        tg.self_idx[0, 7:] = (tg.self_idx[0, 7:] + 1) % 2
        tg.priv_idx[0, 7:] = (tg.priv_idx[0, 7:] + 1) % 2
        tg.amask[0, 7:] = ~tg.amask[0, 7:]
        tg.event[0, 7:] = ~tg.event[0, 7:]
        tg.terminal[0, 7:] = ~tg.terminal[0, 7:]
        tg.outcome[0, 7:] = (tg.outcome[0, 7:] + 1) % 3
        d["obs"].spatial.view(lanes, tp, -1)[0, 7:] += 5.0
        after = run_loss(net, model, d)
    for name, parts in base["terms"].items():
        for part, v in parts.items():
            torch.testing.assert_close(v, after["terms"][name][part])
    torch.testing.assert_close(base["recon"], after["recon"])


def test_iron_steps_drop_rollout_and_long_distance_losses_035_ac5():
    net, model = setup()
    lanes, steps = 2, 10
    tp = steps + 32
    iron = torch.ones(lanes, tp, dtype=torch.bool)
    d = segment(net, model, lanes, steps, iron=iron, seed=6)
    out = run_loss(net, model, d)
    for name, parts in out["terms"].items():
        total = sum(parts.values()).detach()
        if name == "d1":
            assert float(total) > 0
        else:
            assert float(total) == 0.0
    assert bool(out["unknown"].all())
    model.zero_grad()
    out["wm"].backward()
    assert model.unknown_action.grad is not None and float(model.unknown_action.grad.abs().sum()) > 0
    assert model.heads_k[1].l1.weight.grad is None or float(model.heads_k[1].l1.weight.grad.abs().sum()) == 0.0


def test_unknown_comes_from_feed_flag_only_035_ac5_k454():
    net, model = setup()
    lanes, steps = 4, 8
    d = segment(net, model, lanes, steps, seed=7)
    g = torch.Generator().manual_seed(3)
    d["unknown"] = torch.rand(lanes, steps, generator=g) < 0.3
    with torch.no_grad():
        outs = [run_loss(net, model, d, generator_seed=s) for s in range(3)]
    for out in outs:
        assert torch.equal(out["unknown"], d["unknown"])
    with pytest.raises(ValueError, match="unknown"):
        run_loss(net, model, {**d, "unknown": d["unknown"][:, :3]})


def test_loss_backprops_into_encoder_and_core_not_ema_035_r5():
    net, model = setup()
    d = segment(net, model, 2, 10, seed=8)
    out = run_loss(net, model, d)
    (out["wm"] + 0.5 * out["recon"]).backward()
    assert float(net.core.gru.x.weight.grad.abs().sum()) > 0
    assert float(net.encoder.x.weight.grad.abs().sum()) > 0
    assert float(net.core.layers[0].q.weight.grad.abs().sum()) > 0
    assert all(p.grad is None for p in model.ema.enc.parameters())
    assert set(out["terms"]) == {"d1", "d8", "d32", "r2", "r3", "r4", "r5"}


def test_bin_layout_two_bin_ce():
    lay = BinLayout([3, 2, 3])
    logits = torch.randn(4, lay.width)
    idx = torch.tensor([[0, 1, 2]] * 4)
    frac = torch.tensor([[0.25, 0.0, 0.0]] * 4)
    ce = lay.ce(logits, idx, frac)
    lp0 = torch.log_softmax(logits[:, 0:3], -1)
    torch.testing.assert_close(ce[:, 0], -(0.75 * lp0[:, 0] + 0.25 * lp0[:, 1]))
    torch.testing.assert_close(ce[:, 1], -torch.log_softmax(logits[:, 3:5], -1)[:, 1])
    torch.testing.assert_close(ce[:, 2], -torch.log_softmax(logits[:, 5:8], -1)[:, 2])


def test_detail_drop_rate_matches_setting_035_ac1():
    net, model = setup()
    d = segment(net, model, 4, 8, seed=9)
    hits, total = 0, 0
    with torch.no_grad():
        for s in range(40):
            out = run_loss(net, model, d, generator_seed=s)
            hits += int(out["drop"].sum())
            total += out["drop"].numel()
    sigma = (0.25 / total) ** 0.5
    assert abs(hits / total - 0.5) < 4 * sigma


def test_chunked_recomputed_loss_equals_one_pass_032_r19():
    net, model = setup(loss_chunk=0)
    d = segment(net, model, 2, 10, seed=10)
    grads = []
    for chunk in (0, 7):
        model.cfg.loss_chunk = chunk
        net.zero_grad()
        model.zero_grad()
        out = run_loss(net, model, d)
        (out["wm"] + 0.5 * out["recon"]).backward()
        grads.append((out["wm"].detach(), out["recon"].detach(), {n: p.grad.clone() for n, p in list(net.named_parameters()) + list(model.named_parameters())
                                                                if p.grad is not None}))
    torch.testing.assert_close(grads[0][0], grads[1][0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grads[0][1], grads[1][1], rtol=1e-5, atol=1e-6)
    assert grads[0][2].keys() == grads[1][2].keys()
    for n, g in grads[0][2].items():
        torch.testing.assert_close(grads[1][2][n], g, rtol=1e-4, atol=1e-6)


def test_rollout_wiring_matches_imagine_step_chain_035_r6():
    net, model = setup(detail_drop=0.0)
    lanes, steps = 2, 9
    d = segment(net, model, lanes, steps, seed=11)
    with torch.no_grad():
        out = run_loss(net, model, d)
        enc = net.encode(d["obs"].index(d["seg_rows"]))
        acts = d["acts"]
        b = torch.zeros(lanes, model.cfg.sample)
        s = net.zero_state(lanes)
        for t in range(steps):
            gr, _, s = net.core_step(enc.x.view(lanes, steps, -1)[:, t], s)
            rows = torch.arange(lanes) * steps + t
            enc_t = type(enc)(enc.x[rows], enc.e[rows], enc.s8[rows], [k[rows] for k in enc.skips], enc.c[rows], enc.s_raw[rows])
            a1 = model.action_full(enc_t, d["labels"].index(rows), acts.cell[:, t], torch.zeros(lanes, dtype=torch.bool))
            o = model.heads(gr, a1, b, 1)
            torch.testing.assert_close(o.x, out["x"]["d1"][:, t], rtol=1e-5, atol=1e-6)
            g_j, _, st = net.core_step(o.x, s)
            for j in range(2, model.cfg.rollout + 1):
                o, g_j, st = model.imagine_step(net, st, g_j, acts.kind[:, t + j - 1], acts.cell[:, t + j - 1], b)
                torch.testing.assert_close(o.x, out["x"][f"r{j}"][:, t], rtol=1e-4, atol=1e-5)


def test_loss_weights_distance_groups_one_to_one_035_k447():
    net, model = setup()
    d = segment(net, model, 2, 10, seed=12)
    with torch.no_grad():
        out = run_loss(net, model, d)
    t = {k: sum(p.values()) for k, p in out["terms"].items()}
    near = (t["d1"] + t["r2"] + t["r3"] + t["r4"] + t["r5"]) / 5
    torch.testing.assert_close(out["wm"], (near + t["d8"] + t["d32"]) / 3)


def test_unknown_rows_keep_unknown_through_rollout_035_k448():
    net, model = setup(detail_drop=0.0)
    d = segment(net, model, 2, 9, seed=13)
    d["unknown"] = torch.ones(2, 9, dtype=torch.bool)
    with torch.no_grad():
        base = run_loss(net, model, d)
        acts = d["acts"]
        g = torch.Generator().manual_seed(5)
        acts.kind = torch.randint(0, net.cfg.input.actions, acts.kind.shape, generator=g)
        acts.cell = torch.randint(0, model.act.cells, acts.cell.shape, generator=g)
        after = run_loss(net, model, d)
    assert bool(base["unknown"].all())
    for j in range(2, model.cfg.rollout + 1):
        torch.testing.assert_close(base["x"][f"r{j}"], after["x"][f"r{j}"])


def test_some_rows_unknown_keep_unknown_through_rollout_others_follow_actions_035_k448():
    net, model = setup(detail_drop=0.0)
    lanes, steps = 2, 9
    d = segment(net, model, lanes, steps, seed=14)
    unknown = torch.zeros(lanes, steps, dtype=torch.bool)
    unknown[0, 1] = unknown[0, 4] = unknown[1, 0] = unknown[1, 6] = True
    d["unknown"] = unknown
    with torch.no_grad():
        base = run_loss(net, model, d)
        acts = d["acts"]
        g = torch.Generator().manual_seed(6)
        acts.kind = (acts.kind + 1 + torch.randint(0, net.cfg.input.actions - 1, acts.kind.shape, generator=g)) % net.cfg.input.actions
        acts.sum_kind = acts.sum_kind + 1
        after = run_loss(net, model, d)
    assert torch.equal(base["unknown"], unknown)
    for name in ["d8", "d32"] + [f"r{j}" for j in range(2, model.cfg.rollout + 1)]:
        same = (base["x"][name] - after["x"][name]).abs().amax(-1) == 0
        assert bool(same[unknown].all()), name
        assert not bool(same[~unknown].any()), name
    torch.testing.assert_close(base["x"]["d1"], after["x"]["d1"])


def test_target_lengths_checked_035_r7():
    net, model = setup()
    d = segment(net, model, 2, 10, seed=12)
    d["acts"].kind = d["acts"].kind[:, :20]
    with pytest.raises(ValueError, match="actions.kind"):
        run_loss(net, model, d)
    d = segment(net, model, 2, 10, seed=12)
    d["tgt"].amask = d["tgt"].amask[:, :30]
    with pytest.raises(ValueError, match="target.amask"):
        run_loss(net, model, d)


def test_ema_made_after_initial_weights_035_r7():
    net = kit.tiny_net(0, **NET_SMALL)
    model = WorldModel(net.cfg, net.table, SELF_BINS, priv_bins([3] * 268), WMConfig(**WM_SMALL))
    with pytest.raises(RuntimeError):
        model.ema_targets(kit.obs(net.cfg, 2, 3, 0), 1)
    with torch.no_grad():
        for p in net.encoder.parameters():
            p.add_(0.5)
    model.make_ema(net.encoder)
    for pe, p in zip(model.ema.enc.parameters(), net.encoder.parameters()):
        assert torch.equal(pe, p)


FULL_SELF_BINS = [32] * 449 + [32] * 134 + [16] * 1664
GIB = 1024 ** 3


def measure_wm_memory(chunk: int, lanes: int = 4, steps: int = 1024, n: int = 64, rollout: int = 5) -> dict:
    from uranium.model.config import InputDims, UraniumNetConfig
    from uranium.model.encoder import Encoded
    from uranium.model.layers import simnorm
    from uranium.model.net import UraniumNet

    dev = torch.device("cuda")
    cfg = UraniumNetConfig()
    cfg.input = InputDims()
    cfg.check()
    torch.manual_seed(0)
    with dev:
        net = UraniumNet(cfg, kit.cols())
        model = WorldModel(cfg, net.table, FULL_SELF_BINS, priv_bins([32] * 268), WMConfig(loss_chunk=chunk, rollout=rollout)).make_ema(net.encoder)
    rows, tp = lanes * steps, steps + 32
    g = torch.Generator(device=dev).manual_seed(1)
    amp = torch.autocast("cuda", torch.bfloat16)
    with torch.no_grad(), amp:
        x = simnorm(torch.randn(lanes, steps, cfg.summary.x, device=dev, generator=g), 8)
        gr, _, _, bank = net.core.seq_bank(x, net.zero_state(lanes, dev))
    gr = gr.detach().requires_grad_()
    side = cfg.input.map_size

    def rnd(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device=dev, generator=g, dtype=dtype)

    skips = [rnd(1, 64, side // 2, side // 2).expand(rows, -1, -1, -1), rnd(1, 64, side // 4, side // 4).expand(rows, -1, -1, -1),
             rnd(1, 128, side // 8, side // 8).expand(rows, -1, -1, -1)]
    enc = Encoded(simnorm(rnd(rows, cfg.summary.x, dtype=torch.float32), 8).requires_grad_(), rnd(rows, n, cfg.entity.d_model).requires_grad_(),
                  rnd(rows, 128, side // 16, side // 16), skips, rnd(rows, cfg.scalar.hidden), rnd(rows, 5))
    a = cfg.input.actions

    def ri(hi, *shape):
        return torch.randint(0, hi, shape, device=dev, generator=g)

    labels = ActionBatch(ri(a, rows), ri(2, rows), ri(n + 1, rows, 12), ri(n, rows), ri(side * side, rows))
    s_l, p_l = model.self_layout, model.priv_layout

    def idx(layout):
        return (torch.rand(lanes, tp, layout.values, device=dev, generator=g) * layout.count.float()).long()

    def bits(*shape):
        return torch.rand(*shape, device=dev, generator=g) < 0.3

    ones = torch.ones(lanes, tp, dtype=torch.bool, device=dev)
    tgt = WMTarget(idx(s_l), torch.rand(lanes, tp, s_l.values, device=dev, generator=g), idx(p_l), torch.rand(lanes, tp, p_l.values, device=dev, generator=g),
                   bits(lanes, tp, 3, 4), bits(lanes, tp, 3), bits(lanes, tp, 3, a), ri(3, lanes, tp), ones, ~ones, ones, ~ones, ~ones)
    cells = model.act.cells
    acts = WMActions(ri(a, lanes, tp), ri(cells, lanes, tp), ri(4, lanes, steps, 2, a).float(), ri(4, lanes, steps, 2, cells).float())
    x_target = simnorm(torch.randn(lanes, tp, cfg.summary.x, device=dev, generator=g), 8)
    b = rnd(lanes, steps, model.cfg.sample, dtype=torch.float32).requires_grad_()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with amp:
        out = wm_loss(model, net, gr, enc, labels, bank, x_target, b, tgt, acts, torch.zeros(lanes, steps, dtype=torch.bool, device=dev),
                      torch.Generator(device=dev).manual_seed(2))
    fwd = torch.cuda.max_memory_allocated()
    (out["wm"] + 0.5 * out["recon"]).backward()
    torch.cuda.synchronize()
    return {"chunk": chunk, "rows": rows, "base_gib": base / GIB, "fwd_peak_gib": (fwd - base) / GIB,
            "peak_gib": (torch.cuda.max_memory_allocated() - base) / GIB, "total_peak_gib": torch.cuda.max_memory_allocated() / GIB,
            "seconds": time.perf_counter() - t0, "loss": float(out["wm"].detach())}


@pytest.mark.gpu
def test_wm_loss_peak_memory_full_size_032_r19():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA or ROCm device")
    r = measure_wm_memory(512)
    print(r)
    assert r["peak_gib"] < 4.0 and r["total_peak_gib"] < 14.0
