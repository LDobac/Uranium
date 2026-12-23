import inspect
from dataclasses import fields

import pytest
import torch

import model_kit as kit
from uranium import tables
from uranium.model.batch import ActionBatch, ObsBatch
from uranium.model.config import UraniumNetConfig
from uranium.model.encoder import Encoded
from uranium.model.heads import HEAD_NAMES, ActionTable, ImagineHead, coarse_label, gather_cap, gather_loc, threshold_mask
from uranium.model.net import UraniumNet


def check_masks(net, o, chosen):
    t = net.table
    info = t.info(chosen["action"])
    b, n = o.entity_mask.shape
    assert o.type_mask.gather(1, chosen["action"][:, None]).all()
    sel = chosen["selected"]
    is_self = (o.entity_cat[..., 1] == 0) & o.entity_mask
    base = gather_cap(o.unit_cap, info["select_cap"]) & is_self
    real = sel < n
    count = real.sum(1)
    picked = torch.zeros(b, n + 1, dtype=torch.long).scatter_add(1, sel, real.long())[:, :n]
    assert (picked <= 1).all() and torch.equal(picked.sum(1), count)
    picked = picked.bool()
    assert (count[~info["uses_select"]] == 0).all()
    assert (count <= info["max_select"]).all()
    assert not (picked & ~base).any()
    assert not (picked & o.is_building)[count > 1].any()
    assert (count[~base.any(1)] == 0).all()
    cap_ok = gather_cap(o.unit_cap, info["target_cap"]) & o.entity_mask
    free = cap_ok & ~(picked & ~info["self_target"][:, None])
    allowed = torch.where(free.any(1, keepdim=True), free, cap_ok)
    tu = chosen["target_unit"]
    rows = info["target_unit"] & allowed.any(1)
    assert allowed[rows].gather(1, tu[rows][:, None]).all()
    loc_ok = gather_loc(o.loc_class_mask, info["loc_class"])
    rows = info["target_loc"] & loc_ok.any(1)
    assert loc_ok[rows].gather(1, chosen["target_loc"][rows][:, None]).all()


def random_encoded(cfg, b, n, g):
    side = cfg.input.map_size
    st = cfg.spatial.stages

    def r(*shape):
        return torch.randn(*shape, generator=g)

    skips = [r(b, st[0], side // 2, side // 2), r(b, st[1], side // 4, side // 4), r(b, st[2], side // 8, side // 8)]
    return Encoded(x=r(b, cfg.summary.x), e=r(b, n, cfg.entity.d_model), s8=r(b, st[3], side // 16, side // 16), skips=skips,
                   c=r(b, cfg.scalar.hidden), s_raw=r(b, cfg.s_raw_width()))


def test_sampled_actions_satisfy_masks_100k_032_ac4():
    net = kit.tiny_net(side=16)
    for m in (net.heads.bypass.out, net.core_skip):
        torch.nn.init.normal_(m.weight)
    total = 0
    with torch.no_grad():
        for chunk in range(10):
            g = torch.Generator().manual_seed(chunk)
            o = kit.obs(net.cfg, 10000, 8, seed=100 + chunk)
            sp = torch.randn(10000, net.cfg.state_width(), generator=g) * 3
            out = net.heads(sp, random_encoded(net.cfg, 10000, 8, g), o, None, 1.0, g)
            check_masks(net, o, out["chosen"])
            total += o.rows
    assert total == 100000


def test_heads_have_five_log_probs_no_delay_032_ac23_1():
    net = kit.tiny_net()
    o = kit.obs(net.cfg, 4, 6)
    with torch.no_grad():
        out = net.act(o, net.zero_state(4), 1.0)
    assert HEAD_NAMES == ("action", "queued", "selected", "target_unit", "target_loc")
    assert out.head_logp.shape == (4, 5)
    torch.testing.assert_close(out.logp, out.head_logp.sum(1))
    assert not any("delay" in k for k, _ in net.named_parameters())


def test_joint_log_prob_sums_used_heads_only_032_r10():
    net = kit.tiny_net()
    o = kit.obs(net.cfg, 64, 6, seed=1)
    with torch.no_grad():
        out = net.act(o, net.zero_state(64), 1.0, torch.Generator().manual_seed(1))
        info = net.table.info(out.chosen["action"])
    assert (out.head_logp[~info["uses_queued"], 1] == 0).all()
    torch.testing.assert_close(out.logp, out.head_logp.sum(1))
    assert (out.head_logp[~info["uses_select"], 2] == 0).all()
    assert (out.head_logp[~info["target_unit"], 3] == 0).all()
    assert (out.head_logp[~info["target_loc"], 4] == 0).all()


def test_bypass_and_core_skip_start_at_zero_032_ac23_2():
    net = kit.tiny_net()
    o = kit.obs(net.cfg, 3, 5, seed=2)
    with torch.no_grad():
        enc = net.encode(o)
        s, u, _ = net.core_step(enc.x, net.zero_state(3))
        assert torch.equal(net.core_skip(u), torch.zeros(3, net.cfg.state_width()))
        assert torch.equal(net.heads.bypass(s, enc, o.entity_mask), torch.zeros(3, net.cfg.heads.ar))


def test_act_takes_no_privileged_input_032_ac5():
    names = {f.name for f in fields(ObsBatch)}
    assert not any("priv" in n for n in names)
    params = list(inspect.signature(UraniumNet.act).parameters)
    assert params == ["self", "obs", "state", "temp", "generator", "lengths"]
    net = kit.tiny_net()
    o = kit.obs(net.cfg, 3, 5, seed=3)
    with torch.no_grad():
        a = net.act(o, net.zero_state(3), 0.0)
        for p in net.value.parameters():
            p.fill_(float("nan"))
        b = net.act(o, net.zero_state(3), 0.0)
    assert torch.equal(a.head_logp, b.head_logp)
    for k in a.chosen:
        assert torch.equal(a.chosen[k], b.chosen[k])


def test_critic_gradient_skips_policy_heads_032_ac23_4():
    net = kit.tiny_net()
    net.train()
    b, t = 2, 3
    o = kit.obs(net.cfg, b * t, 5, seed=4)
    with torch.no_grad():
        lab = kit.labels_from(net.act(o, net.zero_state(b * t), 1.0).chosen)
    out = net.forward_seq(o, lab, net.zero_state(b), t)
    v = net.critic(out.sp, kit.priv(net.cfg, b * t))
    assert v.shape == (b * t,) and v.dtype == torch.float32
    v.sum().backward()
    for k, p in net.heads.named_parameters():
        assert p.grad is None or not p.grad.any(), k
    assert any(p.grad is not None and p.grad.any() for p in net.value.parameters())


def test_bypass_empty_entity_set_attention_is_zero_032_ac23_5():
    net = kit.tiny_net()
    o = kit.obs(net.cfg, 2, 4, seed=5, empty=True)
    bp = net.heads.bypass
    q = torch.randn(2, net.cfg.heads.bypass)
    e = torch.randn(2, 4, net.cfg.entity.d_model)
    assert torch.equal(bp.attend(q, e, o.entity_mask), torch.zeros(2, net.cfg.heads.bypass))
    with torch.no_grad():
        out = net.act(o, net.zero_state(2), 1.0)
    assert torch.isfinite(out.head_logp).all()


def test_teacher_forcing_returns_labels_032_r3():
    net = kit.tiny_net()
    b, t = 2, 4
    o = kit.obs(net.cfg, b * t, 6, seed=6)
    with torch.no_grad():
        chosen = net.act(o, net.zero_state(b * t), 1.0, torch.Generator().manual_seed(6)).chosen
        lab = kit.labels_from(chosen)
        out = net.forward_seq(o, lab, net.zero_state(b), t)
        info = net.table.info(lab.action)
    got = out.heads["chosen"]
    assert torch.equal(got["action"], lab.action)
    assert torch.equal(got["selected"][info["uses_select"]], lab.selected[info["uses_select"]])
    assert torch.equal(got["target_loc"], lab.target_loc)
    assert torch.isfinite(out.heads["logp"]).all() and out.heads["entropy"].shape == (b * t, 5)


def test_location_used_rows_match_all_rows_032_r19():
    net = kit.tiny_net()
    b, t = 2, 4
    o = kit.obs(net.cfg, b * t, 6, seed=7)
    with torch.no_grad():
        lab = kit.labels_from(net.act(o, net.zero_state(b * t), 1.0, torch.Generator().manual_seed(7)).chosen)
        rows = net.table.info(lab.action)["target_loc"].nonzero().squeeze(1)
        full = net.forward_seq(o, lab, net.zero_state(b), t)
        part = net.forward_seq(o, lab, net.zero_state(b), t, loc_rows=rows)
    torch.testing.assert_close(full.heads["logp"], part.heads["logp"])


def test_imagine_head_location_conditioned_on_type_k257():
    net = kit.tiny_net()
    head = net.imagine
    cells = head.cells
    torch.manual_seed(8)
    s = torch.randn(4000, net.cfg.state_width())
    tm = torch.rand(4000, net.cfg.input.actions) < 0.5
    tm[:, 0] = True
    with torch.no_grad():
        out = head(s, tm, generator=torch.Generator().manual_seed(8))
        info = net.table.info(out["action"])
        targeted = info["target_unit"] | info["target_loc"]
        assert (out["loc"][~targeted] == cells).all()
        assert (out["loc"][targeted] < cells).all()
        assert tm.gather(1, out["action"][:, None]).all()
        a = torch.full((4,), 1)
        b = torch.full((4,), 3)
        la = head(s[:4], tm[:4] | True, labels={"action": a, "loc": torch.zeros(4, dtype=torch.long)})["dists"]["loc"]
        lb = head(s[:4], tm[:4] | True, labels={"action": b, "loc": torch.zeros(4, dtype=torch.long)})["dists"]["loc"]
    assert not torch.allclose(la, lb)
    assert out["logp"].shape == (4000, 2)


def test_imagine_head_predicted_mask_threshold_k280():
    net = kit.tiny_net()
    prob = torch.rand(500, net.cfg.input.actions, generator=torch.Generator().manual_seed(9))
    prob[:, 0] = 0.9
    prob[:, 5] = 0.5
    mask = threshold_mask(prob)
    assert not mask[:, 5].any()
    with torch.no_grad():
        out = net.imagine(torch.randn(500, net.cfg.state_width()), mask, generator=torch.Generator().manual_seed(9))
    assert (prob.gather(1, out["action"][:, None]) > 0.5).all()
    cell_ok = torch.zeros(500, net.imagine.cells, dtype=torch.bool)
    cell_ok[:, 1] = True
    with torch.no_grad():
        out = net.imagine(torch.randn(500, net.cfg.state_width()), mask, cell_ok=cell_ok)
    info = net.table.info(out["action"])
    targeted = info["target_unit"] | info["target_loc"]
    assert (out["loc"][targeted] == 1).all()


def test_coarse_location_labels_k257():
    net = kit.tiny_net()
    side, grid = net.cfg.input.map_size, net.cfg.heads.imagine_grid
    names = [r["name"] for r in sorted(tables.rows("actions"), key=lambda r: r["id"])]
    a = torch.tensor([names.index("NoOp"), names.index("Move_Pos"), names.index("Move_Unit")])
    cell = torch.tensor([[0, 3 * side + 20, 20 * side + 5]] * 3)
    lab = ActionBatch(a, torch.zeros(3, dtype=torch.long), torch.zeros(3, 12, dtype=torch.long), torch.tensor([0, 0, 2]), torch.tensor([0, 17 * side + 30, 0]))
    got = coarse_label(lab, net.table, cell, side, grid)
    assert got.tolist() == [grid * grid, 1 * grid + 1, 1 * grid + 0]
    missing = ActionBatch(a[[2, 2]], torch.zeros(2, dtype=torch.long), torch.zeros(2, 12, dtype=torch.long), torch.tensor([3, 1]), torch.zeros(2, dtype=torch.long))
    mask = torch.tensor([[True, False, True]] * 2)
    assert coarse_label(missing, net.table, cell[:2], side, grid, mask).tolist() == [grid * grid, grid * grid]
    assert coarse_label(missing, net.table, cell[:2], side, grid).tolist() == [grid * grid, (3 * grid // side) * grid + 20 * grid // side]
    no_loc = ActionBatch(a[[1, 1]], torch.zeros(2, dtype=torch.long), torch.zeros(2, 12, dtype=torch.long), torch.zeros(2, dtype=torch.long),
                         torch.tensor([-1, (side - 1) * side + side - 1]))
    assert coarse_label(no_loc, net.table, cell[:2], side, grid).tolist() == [grid * grid, grid * grid - 1]


@pytest.mark.parametrize("hidden,approx", [([1024, 1024], 6.5e6), ([512], 2.7e6), ([2048, 2048], 15.0e6)])
def test_imagine_head_size_candidates_k207(hidden, approx):
    cfg = UraniumNetConfig()
    head = ImagineHead(cfg, ActionTable(kit.cols()), hidden)
    n = sum(p.numel() for p in head.parameters())
    assert abs(n - approx) / approx < 0.06


def test_temperature_sample_matches_reported_log_prob_032_r15():
    from uranium.model.layers import gumbel_argmax, tempered

    raw = torch.log_softmax(torch.tensor([[2.0, 0.0, -1.0]]), -1).expand(200000, 3).contiguous()
    for temp in (0.5, 1.0, 2.0):
        lp = tempered(raw, temp)
        torch.testing.assert_close(lp[0], torch.log_softmax(raw[0] / temp, -1))
        c = gumbel_argmax(lp, temp, torch.Generator().manual_seed(0))
        emp = torch.bincount(c, minlength=3).float() / c.numel()
        torch.testing.assert_close(emp, lp[0].exp(), rtol=0, atol=0.005)
    assert torch.equal(gumbel_argmax(tempered(raw[:2], 0.0), 0.0), torch.zeros(2, dtype=torch.long))


def test_heads_sample_from_reported_distribution_at_temperature_032_r15():
    net = kit.tiny_net(side=16)
    rows = 20000
    o = kit.obs(net.cfg, 1, 6, seed=11).index(torch.zeros(rows, dtype=torch.long))
    g = torch.Generator().manual_seed(11)
    one = random_encoded(net.cfg, 1, 6, g)

    def rep(t):
        return t.expand(rows, *t.shape[1:])

    enc = Encoded(x=rep(one.x), e=rep(one.e), s8=rep(one.s8), skips=[rep(k) for k in one.skips], c=rep(one.c), s_raw=rep(one.s_raw))
    sp = torch.randn(1, net.cfg.state_width(), generator=g).expand(rows, -1) * 3
    for temp in (0.5, 2.0):
        with torch.no_grad():
            out = net.heads(sp, enc, o, None, temp, g)
        p = out["dists"]["action"][0].exp()
        emp = torch.bincount(out["chosen"]["action"], minlength=p.numel()).float() / rows
        assert (emp - p).abs().max() < 0.02
        torch.testing.assert_close(out["logp"][:, 0], out["dists"]["action"].gather(1, out["chosen"]["action"][:, None]).squeeze(1))
