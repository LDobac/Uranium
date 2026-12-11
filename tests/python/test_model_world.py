import torch

import model_kit as kit
from uranium.model.batch import ActionBatch
from uranium.model.bins import BinLayout, priv_bins
from uranium.model.world import LOSS, WIN, WMActions, WMConfig, WMTarget, WorldModel, target_masks, wm_loss

SELF_BINS = [64, 2, 4, 16, 16, 7, 2, 64]
WM_SMALL = dict(hidden=32, action=16, sample=16, recon_hidden=16)


def setup(seed=0, **wm):
    net = kit.tiny_net(seed, memory={"tokens": 4, "write_every": 4})
    torch.manual_seed(seed + 100)
    cfg = WMConfig(**{**WM_SMALL, **wm})
    model = WorldModel(net.cfg, net.table, SELF_BINS, priv_bins([3] * 268), net.encoder, cfg)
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
                acts=rand_acts(net, lanes, steps, tp, g), lanes=lanes, steps=steps, tp=tp)


def run_loss(net, model, d, generator_seed=0):
    lanes, steps = d["lanes"], d["steps"]
    sub = d["obs"].index(d["seg_rows"])
    enc = net.encode(sub)
    first = d["tgt"].first[:, :steps]
    s, _, _, bank = net.core.seq_bank(enc.x.view(lanes, steps, -1), net.zero_state(lanes), first)
    x_target = model.ema_targets(d["obs"], lanes)
    b = torch.zeros(lanes, steps, model.cfg.sample)
    gen = torch.Generator().manual_seed(generator_seed)
    return wm_loss(model, net, s, enc, d["labels"], bank, x_target, b, d["tgt"], d["acts"], gen)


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


def test_unknown_rate_matches_setting_035_ac5():
    net, model = setup()
    lanes, steps = 4, 8
    d = segment(net, model, lanes, steps, seed=7)
    hits, total = 0, 0
    with torch.no_grad():
        for s in range(40):
            out = run_loss(net, model, d, generator_seed=s)
            hits += int(out["unknown"].sum())
            total += out["unknown"].numel()
            drop = out["drop"].float().mean()
    rate = hits / total
    sigma = (0.1 * 0.9 / total) ** 0.5
    assert abs(rate - 0.1) < 4 * sigma
    assert 0.0 <= float(drop) <= 1.0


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
