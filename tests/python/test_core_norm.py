import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call

import model_kit as kit
import test_model_core as tmc
import test_model_rollout as tmr
from uranium.model.config import UraniumNetConfig, checkpoint_mismatch, net_sizes_from_table
from uranium.model.layers import GRU_DREAMER, GRU_FORMS, GRU_X, GruCell
from uranium.model.net import param_counts
from uranium.model.stage1 import MemClip

ON = {"core": {"gru_norm": True, "inp_norm": True}}


def on_tiny(monkeypatch, **over) -> None:
    sizes = {k: dict(v) for k, v in kit.TINY.items()}
    sizes["core"].update(ON["core"] if not over else over)
    monkeypatch.setattr(kit, "TINY", sizes)


def ref_gru(cell, x, h, norm: bool):
    gx, gh = F.linear(x, cell.x.weight, cell.x.bias), F.linear(h, cell.h.weight, cell.h.bias)
    if norm:
        gx = F.layer_norm(gx, (gx.shape[-1],), cell.ln_x.weight, cell.ln_x.bias, 1e-5)
        gh = F.layer_norm(gh, (gh.shape[-1],), cell.ln_h.weight, cell.ln_h.bias, 1e-5)
    xr, xz, xc = gx.chunk(3, -1)
    hr, hz, hc = gh.chunk(3, -1)
    r = torch.sigmoid(xr + hr)
    z = torch.sigmoid(xz + hz)
    return z * h + (1.0 - z) * torch.tanh(xc + r * hc)


def test_core_norm_keys_default_off_and_strict_032_r37_032_r28():
    c = UraniumNetConfig().core
    assert c.gru_norm is False and c.inp_norm is False
    assert net_sizes_from_table(ON) == ON
    for key in ("gru_norm", "inp_norm"):
        for bad in (1, "true", 0.0):
            with pytest.raises(ValueError, match="032-R28"):
                net_sizes_from_table({"core": {key: bad}})
    old = kit.tiny_cfg().to_dict()
    del old["core"]["gru_norm"], old["core"]["inp_norm"]
    back = UraniumNetConfig.from_dict(old).core
    assert back.gru_norm is False and back.inp_norm is False


def test_core_norm_off_same_parameters_and_bits_032_r37_032_ac26_1():
    off = kit.tiny_net(3)
    explicit = kit.tiny_net(3, core={"gru_norm": False, "inp_norm": False})
    so, se = off.state_dict(), explicit.state_dict()
    assert list(so) == list(se) and all(torch.equal(so[k], se[k]) for k in so)
    assert not any(k.startswith(("core.gru.ln_", "core.inp_ln")) for k in so)
    core = off.core
    assert not core.gru.norm and not core.inp_norm
    torch.manual_seed(4)
    x = torch.randn(5, core.inp.in_features)
    h = torch.randn(5, core.hidden)
    with torch.no_grad():
        assert torch.equal(core.gru_input(x), core.inp(x))
        u = core.inp(x)
        assert torch.equal(core.gru(u, h), ref_gru(core.gru, u, h, False))
        b = 3
        s = off.zero_state(b)
        s2 = explicit.zero_state(b)
        for i in range(6):
            xi = torch.randn(b, off.cfg.summary.x)
            oa, ua, s = off.core_step(xi, s)
            ob, ub, s2 = explicit.core_step(xi, s2)
            assert torch.equal(oa, ob) and torch.equal(ua, ub)


def test_core_norm_on_parameters_and_reference_032_r37_032_ac26_2():
    off, on = kit.tiny_net(3), kit.tiny_net(3, **ON)
    so, sn = off.state_dict(), on.state_dict()
    extra = [k for k in sn if k not in so]
    assert sorted(extra) == sorted(["core.gru.ln_x.weight", "core.gru.ln_x.bias", "core.gru.ln_h.weight", "core.gru.ln_h.bias",
                                    "core.inp_ln.weight", "core.inp_ln.bias"])
    hid, inp = on.cfg.core.hidden, on.cfg.core.input
    assert sum(p.numel() for p in on.parameters()) - sum(p.numel() for p in off.parameters()) == 4 * 3 * hid + 2 * inp
    po, pn = param_counts(off), param_counts(on)
    assert pn["core_in"] - po["core_in"] == 2 * inp and pn["gru"] - po["gru"] == 4 * 3 * hid
    assert all(pn[k] == po[k] for k in po if k not in ("core_in", "gru", "total"))
    for k in extra:
        assert torch.equal(sn[k], torch.ones_like(sn[k]) if k.endswith("weight") else torch.zeros_like(sn[k]))
    cells = {n: m for n, m in on.named_modules() if isinstance(m, GruCell)}
    assert cells["core.gru"].norm and len(cells) > 1 and not any(m.norm for n, m in cells.items() if n != "core.gru")
    core = on.core
    own = dict(core.named_parameters())
    with torch.no_grad():
        for k in extra:
            own[k[len("core."):]].add_(torch.randn_like(own[k[len("core."):]]) * 0.3)
    torch.manual_seed(5)
    x = torch.randn(4, core.inp.in_features)
    h = torch.randn(4, core.hidden)
    with torch.no_grad():
        u = core.gru_input(x)
        torch.testing.assert_close(u, F.layer_norm(core.inp(x), (inp,), core.inp_ln.weight, core.inp_ln.bias, 1e-5), rtol=0, atol=0)
        torch.testing.assert_close(core.gru(u, h), ref_gru(core.gru, u, h, True), rtol=0, atol=0)
        big = core.gru(u * 100.0, h * 100.0)
    assert torch.isfinite(big).all()


def test_core_norm_gradcheck_032_r37_032_ac26_3():
    torch.manual_seed(6)
    cell = GruCell(5, 4, True).double()
    with torch.no_grad():
        for p in cell.parameters():
            p.add_(torch.randn_like(p) * 0.2)
    names = [n for n, _ in cell.named_parameters()]
    params = [p.detach().clone().requires_grad_() for p in cell.parameters()]
    x = torch.randn(3, 5, dtype=torch.double, requires_grad=True)
    h = torch.randn(3, 4, dtype=torch.double, requires_grad=True)

    def f(x, h, *ps):
        return functional_call(cell, dict(zip(names, ps)), (x, h))

    assert torch.autograd.gradcheck(f, (x, h, *params))
    wrap = _GruInput(kit.tiny_net(2, **ON).double().core)
    keys = ["core.inp.weight", "core.inp.bias", "core.inp_ln.weight", "core.inp_ln.bias"]
    full = dict(wrap.named_parameters())
    with torch.no_grad():
        full["core.inp_ln.weight"].add_(0.3)
    ps = [full[k].detach().clone().requires_grad_() for k in keys]
    xr = torch.randn(2, wrap.core.inp.in_features, dtype=torch.double, requires_grad=True)

    def g(xr, *ps):
        return functional_call(wrap, dict(zip(keys, ps)), (xr,))

    assert torch.autograd.gradcheck(g, (xr, *ps))


class _GruInput(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, xr):
        return self.core.gru_input(xr)


def test_core_norm_step_equals_seq_032_ac22_1_032_r37(monkeypatch):
    on_tiny(monkeypatch)
    net, _ = tmc.setup()
    assert net.core.gru.norm and net.core.inp_norm
    tmc.test_core_step_equals_seq_with_fifo_reset_and_segments_032_ac22_1()


def test_core_norm_imagined_equals_real_step_032_ac22_5_032_r37(monkeypatch):
    on_tiny(monkeypatch)
    tmc.test_imagined_step_with_real_x_equals_real_step_032_ac22_5()
    tmc.test_sparse_writes_equal_dense_writes_032_r19()


def test_core_norm_rollout_matches_step_035_ac4_032_r37(monkeypatch):
    on_tiny(monkeypatch)
    assert tmr.net_for_rollout().core.gru.norm
    tmr.test_rollout_memory_writes_match_step_reference_035_ac4()
    tmr.test_rollout_fresh_state_and_short_games_035_ac4()


@pytest.mark.parametrize("over", [{"gru_norm": True, "inp_norm": False}, {"gru_norm": False, "inp_norm": True}])
def test_core_norm_each_switch_alone_032_r37(monkeypatch, over):
    on_tiny(monkeypatch, **over)
    net, _ = tmc.setup()
    assert net.core.gru.norm == over["gru_norm"] and net.core.inp_norm == over["inp_norm"]
    tmc.test_core_step_equals_seq_with_fifo_reset_and_segments_032_ac22_1()


def test_mem_clip_keeps_direction_past_f32_norm_overflow_032_r5():
    d = torch.full((3, 4, 1000), 1e20)
    d[1] = 1e-6
    d[2, :, ::2] = -1e20
    clip = MemClip(1e-3)
    out = clip(d)
    assert torch.isfinite(out).all()
    n = torch.linalg.vector_norm(out.double().reshape(3, -1), dim=1)
    assert abs(float(n[0]) - 1e-3) < 1e-9 and abs(float(n[2]) - 1e-3) < 1e-9
    assert torch.equal(out[1], d[1])
    assert torch.equal(torch.sign(out), torch.sign(d))
    s = clip.stats()
    assert s["rows"] == 3 and s["frac"] == 2 / 3 and s["max_ratio"] > 6e24


@pytest.mark.parametrize("key", ["gru_norm", "inp_norm"])
def test_core_norm_other_setting_is_a_checkpoint_mismatch_032_r37_032_r28_3(key):
    off = kit.tiny_net(3).cfg
    on = kit.tiny_net(3, core={key: True}).cfg
    assert checkpoint_mismatch({"net_config": off.to_dict()}, off) == []
    assert checkpoint_mismatch({"net_config": on.to_dict()}, on) == []
    for have, want in ((off, on), (on, off)):
        bad = checkpoint_mismatch({"net_config": have.to_dict()}, want)
        assert len(bad) == 1 and bad[0].startswith(f"core.{key}:")


def ref_form(cell, x, h):
    if cell.form == GRU_DREAMER:
        p = F.linear(torch.cat([h, x], -1), cell.xh.weight)
        reset, cand, update = F.layer_norm(p, (p.shape[-1],), cell.ln.weight, cell.ln.bias, 1e-3).chunk(3, -1)
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update - 1.0)
        return update * cand + (1.0 - update) * h
    gx, gh = F.linear(x, cell.x.weight, cell.x.bias), F.linear(h, cell.h.weight, cell.h.bias)
    gx = F.layer_norm(gx, (gx.shape[-1],), cell.ln_x.weight, cell.ln_x.bias, 1e-5)
    if cell.form != GRU_X:
        gh = F.layer_norm(gh, (gh.shape[-1],), cell.ln_h.weight, cell.ln_h.bias, 1e-5)
    xr, xz, xc = gx.chunk(3, -1)
    hr, hz, hc = gh.chunk(3, -1)
    r = torch.sigmoid(xr + hr)
    z = torch.sigmoid(xz + hz)
    return z * h + (1.0 - z) * torch.tanh(xc + r * hc)


FORM_PARAMS = {
    "split": ["x.weight", "x.bias", "h.weight", "h.bias", "ln_x.weight", "ln_x.bias", "ln_h.weight", "ln_h.bias"],
    "x": ["x.weight", "x.bias", "h.weight", "h.bias", "ln_x.weight", "ln_x.bias"],
    "dreamer": ["xh.weight", "ln.weight", "ln.bias"],
}


def test_gru_form_key_strict_and_needs_norm_032_r37_032_r28():
    assert UraniumNetConfig().core.gru_form == "split"
    for form in GRU_FORMS:
        t = {"core": {"gru_norm": True, "gru_form": form}}
        assert net_sizes_from_table(t) == t
    for bad in ("lstm", 1, True):
        with pytest.raises(ValueError, match="032-R28"):
            net_sizes_from_table({"core": {"gru_norm": True, "gru_form": bad}})
    for form in ("x", "dreamer"):
        with pytest.raises(ValueError, match="032-R37"):
            kit.tiny_net(3, core={"gru_form": form})
    old = kit.tiny_net(3, **ON).cfg.to_dict()
    del old["core"]["gru_form"]
    assert UraniumNetConfig.from_dict(old).core.gru_form == "split"


@pytest.mark.parametrize("form", GRU_FORMS)
def test_gru_form_parameters_and_reference_032_r37_032_ac26_2(form):
    off = kit.tiny_net(3)
    on = kit.tiny_net(3, core={"gru_norm": True, "gru_form": form})
    cell = on.core.gru
    assert cell.form == form and [n for n, _ in cell.named_parameters()] == FORM_PARAMS[form]
    hid, inp = on.cfg.core.hidden, on.cfg.core.input
    extra = {"split": 4 * 3 * hid, "x": 2 * 3 * hid, "dreamer": 0}[form]
    assert sum(p.numel() for p in on.parameters()) - sum(p.numel() for p in off.parameters()) == extra
    assert param_counts(on)["gru"] - param_counts(off)["gru"] == extra
    if form == "dreamer":
        assert cell.ln.eps == 1e-3 and torch.equal(cell.ln.weight, torch.ones_like(cell.ln.weight)) and torch.equal(cell.ln.bias, torch.zeros_like(cell.ln.bias))
    with torch.no_grad():
        for n, p in cell.named_parameters():
            if n.startswith("ln"):
                p.add_(torch.randn_like(p) * 0.3)
    torch.manual_seed(7)
    x = torch.randn(4, inp)
    h = torch.randn(4, hid)
    with torch.no_grad():
        torch.testing.assert_close(cell(x, h), ref_form(cell, x, h), rtol=0, atol=0)
        assert torch.isfinite(cell(x * 100.0, h * 100.0)).all()


@pytest.mark.parametrize("form", ["x", "dreamer"])
def test_gru_form_gradcheck_032_r37_032_ac26_3(form):
    torch.manual_seed(8)
    cell = GruCell(5, 4, True, form).double()
    with torch.no_grad():
        for p in cell.parameters():
            p.add_(torch.randn_like(p) * 0.2)
    names = [n for n, _ in cell.named_parameters()]
    params = [p.detach().clone().requires_grad_() for p in cell.parameters()]
    x = torch.randn(3, 5, dtype=torch.double, requires_grad=True)
    h = torch.randn(3, 4, dtype=torch.double, requires_grad=True)

    def f(x, h, *ps):
        return functional_call(cell, dict(zip(names, ps)), (x, h))

    assert torch.autograd.gradcheck(f, (x, h, *params))


@pytest.mark.parametrize("form", ["x", "dreamer"])
def test_gru_form_step_seq_imagined_rollout_032_ac22_1_035_ac4_032_r37(monkeypatch, form):
    on_tiny(monkeypatch, gru_norm=True, gru_form=form, inp_norm=True)
    net, _ = tmc.setup()
    assert net.core.gru.form == form
    tmc.test_core_step_equals_seq_with_fifo_reset_and_segments_032_ac22_1()
    tmc.test_imagined_step_with_real_x_equals_real_step_032_ac22_5()
    tmr.test_rollout_memory_writes_match_step_reference_035_ac4()


def test_gru_form_other_setting_is_a_checkpoint_mismatch_032_r37_032_r28_3():
    cfgs = {f: kit.tiny_net(3, core={"gru_norm": True, "gru_form": f}).cfg for f in GRU_FORMS}
    for a in GRU_FORMS:
        for b in GRU_FORMS:
            bad = checkpoint_mismatch({"net_config": cfgs[a].to_dict()}, cfgs[b])
            assert (bad == []) == (a == b)
            if a != b:
                assert len(bad) == 1 and bad[0].startswith("core.gru_form:")
