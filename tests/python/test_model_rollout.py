import torch

import model_kit as kit
from uranium.model import rollout
from uranium.model.layers import simnorm
from uranium.model.rollout import Imaginer, step_counts


def net_for_rollout(seed=0):
    return kit.tiny_net(seed, memory={"tokens": 4, "write_every": 4})


def prime_state(net, b, steps, seed):
    g = torch.Generator().manual_seed(seed)
    s = net.zero_state(b)
    for _ in range(steps):
        _, _, s = net.core_step(torch.randn(b, net.cfg.summary.x, generator=g), s)
    return s


def run_case(net, b, t, k, first, s0, seed=5, chunk=0):
    g = torch.Generator().manual_seed(seed)
    dx = net.cfg.summary.x
    xs = simnorm(torch.randn(b, t, dx, generator=g), 8)
    xi = simnorm(torch.randn(b, t, k, dx, generator=g), 8)
    with torch.no_grad():
        outs, _, _, bank = net.core.seq_bank(xs, s0, first)
        im = Imaginer(net.core, bank, outs, first, k, chunk)
        got = [im.step(xi[:, :, j]) for j in range(k)]
        got = torch.stack(got, 2)
        want = torch.zeros_like(got)
        s = s0
        for i in range(t):
            _, _, s = net.core_step(xs[:, i], s, first[:, i])
            si = s
            for j in range(k):
                o, _, si = net.core_step(xi[:, i, j], si)
                want[:, i, j] = o
    return got, want


def test_rollout_memory_writes_match_step_reference_035_ac4():
    net = net_for_rollout()
    b, t, k = 3, 29, 4
    s0 = prime_state(net, b, 23, 1)
    s0 = net.core.reset_rows(s0, torch.tensor([False, True, False]))
    first = torch.zeros(b, t, dtype=torch.bool)
    first[1, 0] = True
    first[2, 11] = True
    first[0, 26] = True
    got, want = run_case(net, b, t, k, first, s0)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    chunked, _ = run_case(net, b, t, k, first, s0, chunk=4)
    torch.testing.assert_close(chunked, got, rtol=1e-5, atol=1e-6)


def test_rollout_fresh_state_and_short_games_035_ac4():
    net = net_for_rollout(3)
    b, t, k = 2, 17, 4
    first = torch.zeros(b, t, dtype=torch.bool)
    first[:, 0] = True
    first[0, 5] = True
    first[0, 7] = True
    first[1, 16] = True
    got, want = run_case(net, b, t, k, first, net.zero_state(b), seed=9)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_rollout_rejects_two_writes_035_r6():
    net = net_for_rollout()
    with torch.no_grad():
        outs, _, _, bank = net.core.seq_bank(torch.zeros(1, 4, net.cfg.summary.x), net.zero_state(1))
    try:
        Imaginer(net.core, bank, outs, None, 5)
    except ValueError:
        return
    raise AssertionError("expected an error")


def test_step_counts_follow_resets():
    n0 = torch.tensor([5, 0])
    first = torch.tensor([[False, False, True, False], [True, False, False, True]])
    n, game = step_counts(n0, first, 4)
    assert n.tolist() == [[5, 6, 0, 1], [0, 1, 2, 0]]
    assert game.tolist() == [[0, 0, 1, 1], [1, 1, 1, 2]]


def _step_with_query_grad(core, x, g, n, wc_real, game, ek, ev, e_widx, e_ok, k, v, widx, gid, ok, pk, pv):
    b, t, _ = x.shape
    wc = n // core.every
    age, vis = rollout._visible(core, wc, wc_real, game, widx, gid, ok)
    lv = core.levels - 1
    r = core.read_o(rollout.window_attend(core.read_q(g), k[:, :, lv], v[:, :, lv], pk[lv], pv[lv], age, vis, core.read_heads, (ek, ev, e_ok), wc - 1 - e_widx))
    u = core.inp(torch.cat([x, r.to(x.dtype)], -1))
    g = core.gru(u.reshape(b * t, -1), g.reshape(b * t, -1)).view(b, t, -1)
    write = (n % core.every == core.every - 1)[..., None]
    nk, nv = rollout._new_token(core, g, wc, wc_real, game, k, v, widx, gid, ok, pk, pv)
    ek = torch.where(write, nk.to(ek.dtype), ek)
    ev = torch.where(write, nv.to(ev.dtype), ev)
    return torch.cat([g, r.to(g.dtype)], -1), g, ek, ev


def test_imagined_read_query_input_gets_no_gradient_032_r32_032_ac22_6_k551(monkeypatch):
    net = net_for_rollout(4)
    net.train()
    b, t = 2, 9
    s0 = prime_state(net, b, 6, 2)
    first = torch.zeros(b, t, dtype=torch.bool)
    g = torch.Generator().manual_seed(3)
    dx = net.cfg.summary.x
    with torch.no_grad():
        outs, _, _, bank = net.core.seq_bank(simnorm(torch.randn(b, t, dx, generator=g), 8), s0, first)
    xi = simnorm(torch.randn(b, t, dx, generator=g), 8)
    hid = net.core.hidden

    def run():
        net.core.zero_grad()
        gr = outs.clone().requires_grad_(True)
        out = Imaginer(net.core, bank, gr, first, 2).step(xi)
        out[..., hid:].square().sum().backward()
        return out.detach(), gr.grad, net.core.read_q.weight.grad

    out, g_grad, w = run()
    assert g_grad is None or not g_grad[..., :hid].any()
    assert w is not None and w.abs().sum() > 0 and torch.isfinite(w).all()
    monkeypatch.setattr(rollout, "_step", _step_with_query_grad)
    ref, g_ref, w_ref = run()
    assert g_ref is not None and g_ref[..., :hid].abs().sum() > 0
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(w, w_ref, rtol=0, atol=0)
