import math

import pytest
import torch
import torch.nn.functional as F

import model_kit as kit
from uranium.model.layers import call_linear


def mha(q, k, v, heads):
    d = q.shape[-1]
    dh = d // heads
    qh = q.view(heads, dh)
    kh = k.view(-1, heads, dh).transpose(0, 1)
    vh = v.view(-1, heads, dh).transpose(0, 1)
    p = torch.softmax((kh @ qh[:, :, None]).squeeze(2) / math.sqrt(dh), 1)
    return (p[:, None, :] @ vh).reshape(d)


def ref_read(core, g, tokens):
    if not tokens:
        return core.read_o(torch.zeros(core.d))
    m = len(tokens)
    y = torch.stack([core.ln_out(t[-1]) + core.pos[m - 1 - i] for i, t in enumerate(tokens)])
    return core.read_o(mha(core.read_q(g), core.read_k(y), core.read_v(y), core.read_heads))


def ref_new_token(core, g, old):
    h = core.write(g)
    levels = [h]
    m = len(old)
    for lv, layer in enumerate(core.layers):
        mine = layer.ln1(h) + core.pos[0]
        keys = [layer.ln1(t[lv]) + core.pos[m - i] for i, t in enumerate(old)] + [mine]
        y = torch.stack(keys)
        h = h + layer.o(mha(layer.q(mine), layer.k(y), layer.v(y), layer.heads))
        h = h + layer.l2(F.gelu(layer.l1(layer.ln2(h))))
        levels.append(h)
    return levels


def ref_run(core, xs, firsts, every, tokens_max):
    g = torch.zeros(core.hidden)
    n, tokens, outs = 0, [], []
    for x, first in zip(xs, firsts):
        if first:
            g, n, tokens = torch.zeros(core.hidden), 0, []
        r = ref_read(core, g, tokens)
        g = core.gru(core.inp(torch.cat([x, r]))[None], g[None])[0]
        if n % every == every - 1:
            if len(tokens) == tokens_max:
                tokens.pop(0)
            tokens.append(ref_new_token(core, g, tokens))
        n += 1
        outs.append(torch.cat([g, r]))
    return torch.stack(outs), tokens


def setup(seed=0):
    net = kit.tiny_net(seed)
    core = net.core
    return net, core


def test_core_new_tokens_only_match_reference_032_ac22_4():
    net, core = setup()
    m = net.cfg.memory
    t = 41
    torch.manual_seed(1)
    xs = torch.randn(t, net.cfg.summary.x)
    firsts = [i == 0 or i == 30 for i in range(t)]
    with torch.no_grad():
        want, tokens = ref_run(core, xs, firsts, m.write_every, m.tokens)
        s = net.zero_state(1)
        got = []
        for i in range(t):
            out, _, s = net.core_step(xs[i][None], s, torch.tensor([firsts[i]]))
            got.append(out[0])
    torch.testing.assert_close(torch.stack(got), want, rtol=1e-5, atol=1e-5)
    wc = int(s.n) // m.write_every
    slots = [(wc - len(tokens) + i) % m.tokens for i in range(len(tokens))]
    for tok, slot in zip(tokens, slots):
        torch.testing.assert_close(s.h[0, slot], torch.stack(tok), rtol=1e-5, atol=1e-5)


def test_core_old_token_layer_inputs_never_recomputed_032_r32():
    net, core = setup()
    m = net.cfg.memory
    torch.manual_seed(2)
    s = net.zero_state(1)
    seen = {}
    with torch.no_grad():
        for i in range(m.tokens * m.write_every):
            _, _, s = net.core_step(torch.randn(1, net.cfg.summary.x), s)
            wc = int(s.n) // m.write_every
            for slot in range(min(wc, m.tokens)):
                if slot in seen:
                    assert torch.equal(seen[slot], s.h[0, slot])
                seen[slot] = s.h[0, slot].clone()


def test_core_step_equals_seq_with_fifo_reset_and_segments_032_ac22_1():
    net, core = setup()
    m = net.cfg.memory
    b, t = 3, 40
    torch.manual_seed(3)
    xs = torch.randn(b, t, net.cfg.summary.x)
    first = torch.zeros(b, t, dtype=torch.bool)
    first[0, 0] = True
    first[1, 13] = True
    first[2, 27] = True
    with torch.no_grad():
        s0 = net.zero_state(b)
        for _ in range(5):
            _, _, s0 = net.core_step(torch.randn(b, net.cfg.summary.x), s0)
        s0 = net.core.reset_rows(s0, torch.tensor([True, False, False]))
        s0.n[2] = 7
        s = s0
        steps = []
        for i in range(t):
            out, _, s = net.core_step(xs[:, i], s, first[:, i])
            steps.append(out)
        steps = torch.stack(steps, 1)
        seq, _, sq = net.core_seq(xs, s0, first)
        a, _, sa = net.core_seq(xs[:, :20], s0, first[:, :20])
        c, _, sc = net.core_seq(xs[:, 20:], sa, first[:, 20:])
    assert int(s.n.max()) >= m.tokens * m.write_every
    torch.testing.assert_close(seq, steps, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.cat([a, c], 1), steps, rtol=1e-5, atol=1e-5)
    for name in ("g", "h", "k", "v", "n"):
        torch.testing.assert_close(getattr(sq, name), getattr(s, name), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(getattr(sc, name), getattr(s, name), rtol=1e-5, atol=1e-5)


def test_core_reset_and_empty_slots_032_ac22_2():
    net, core = setup()
    torch.manual_seed(4)
    with torch.no_grad():
        s = net.zero_state(2)
        for _ in range(9):
            _, _, s = net.core_step(torch.randn(2, net.cfg.summary.x), s)
        x = torch.randn(2, net.cfg.summary.x)
        out, _, s2 = net.core_step(x, s, torch.tensor([True, False]))
        fresh, _, _ = net.core_step(x[:1], net.zero_state(1))
    torch.testing.assert_close(out[:1], fresh, rtol=1e-6, atol=1e-6)
    r_empty = out[0, net.cfg.core.hidden:]
    torch.testing.assert_close(r_empty, core.read_o.bias.detach(), rtol=0, atol=1e-6)
    assert int(s2.n[0]) == 1 and int(s2.n[1]) == 10
    z = net.zero_state(1)
    assert not z.g.any() and int(z.n) == 0 and not net.state_to_host(z).valid.any()


def test_core_segment_boundary_cuts_gradient_032_ac22_3():
    net, core = setup()
    net.train()
    torch.manual_seed(5)
    b, t = 2, 12
    x1 = torch.randn(b, t, net.cfg.summary.x, requires_grad=True)
    x2 = torch.randn(b, t, net.cfg.summary.x, requires_grad=True)
    _, _, s1 = net.core_seq(x1, net.zero_state(b))
    out2, _, _ = net.core_seq(x2, s1)
    out2.square().sum().backward()
    assert x1.grad is None
    assert x2.grad is not None and x2.grad.abs().sum() > 0
    g_with = {k: p.grad.clone() for k, p in core.named_parameters() if p.grad is not None}
    core.zero_grad()
    x2b = x2.detach().clone().requires_grad_(True)
    out3, _, _ = net.core_seq(x2b, s1.detach())
    out3.square().sum().backward()
    for k, p in core.named_parameters():
        if p.grad is not None:
            torch.testing.assert_close(p.grad, g_with[k], rtol=1e-6, atol=1e-7)
    assert core.write.weight.grad.abs().sum() > 0 and core.layers[0].k.weight.grad.abs().sum() > 0


def test_core_memory_gradient_flows_inside_segment_032_r5():
    net, core = setup()
    m = net.cfg.memory
    torch.manual_seed(6)
    t = m.write_every * 3
    x = torch.randn(1, t, net.cfg.summary.x, requires_grad=True)
    out, _, _ = net.core_seq(x, net.zero_state(1))
    out[0, -1, net.cfg.core.hidden:].sum().backward()
    assert x.grad[0, m.write_every - 1].abs().sum() > 0


def _read_with_query_grad(self, g, kc, vc, pk, pv, wc, ok, ext=None, ext_age=None, lin=call_linear):
    q = lin(self.read_q, g)
    lv = self.levels - 1
    return lin(self.read_o, self.attend_mem(q, kc[:, lv], vc[:, lv], pk[lv], pv[lv], wc, ok, self.read_heads, ext, ext_age))


def _filled(net, b, seed):
    m = net.cfg.memory
    torch.manual_seed(seed)
    with torch.no_grad():
        _, _, s = net.core_seq(torch.randn(b, m.write_every * 2 + 3, net.cfg.summary.x), net.zero_state(b))
    return s


def test_read_query_input_gets_no_gradient_032_r32_032_ac22_6_k551(monkeypatch):
    net, core = setup()
    net.train()
    s = _filled(net, 2, 8)
    x = torch.randn(2, net.cfg.summary.x)

    def run(gru_part=False):
        core.zero_grad()
        g0 = s.g.detach().clone().requires_grad_(True)
        out, _, _ = net.core_step(x, type(s)(g0, s.h, s.k, s.v, s.n))
        (out[:, :core.hidden] if gru_part else out[:, core.hidden:]).square().sum().backward()
        return g0.grad, core.read_q.weight.grad

    g_gru, _ = run(gru_part=True)
    assert g_gru is not None and g_gru.abs().sum() > 0
    g_grad, q_grad = run()
    q_grad = q_grad.clone()
    assert g_grad is None or not g_grad.any()
    assert q_grad.abs().sum() > 0 and torch.isfinite(q_grad).all()
    monkeypatch.setattr(type(core), "read", _read_with_query_grad)
    g_ref, q_ref = run()
    assert g_ref is not None and g_ref.abs().sum() > 0
    torch.testing.assert_close(q_grad, q_ref, rtol=0, atol=0)


def test_read_query_cut_keeps_forward_bits_032_r32_032_ac22_6_k551(monkeypatch):
    net, core = setup()
    net.train()
    s = _filled(net, 2, 9)
    torch.manual_seed(10)
    x = torch.randn(2, 13, net.cfg.summary.x)
    out, u, s2 = net.core_seq(x, s)
    monkeypatch.setattr(type(core), "read", _read_with_query_grad)
    ref, u_ref, s_ref = net.core_seq(x, s)
    for a, b in ((out, ref), (u, u_ref), (s2.g, s_ref.g), (s2.h, s_ref.h), (s2.k, s_ref.k), (s2.v, s_ref.v)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with torch.no_grad():
        o1, _, _ = net.core_step(x[:, 0], s)
    monkeypatch.undo()
    with torch.no_grad():
        o2, _, _ = net.core_step(x[:, 0], s)
    torch.testing.assert_close(o1, o2, rtol=0, atol=0)


def test_imagined_step_with_real_x_equals_real_step_032_ac22_5():
    net, core = setup()
    o = kit.obs(net.cfg, 2, 5, seed=7)
    with torch.no_grad():
        s = net.zero_state(2)
        enc = net.encode(o)
        real = net.act(o, s, 0.0)
        out, u, s_im = net.core_step(enc.x.clone(), s)
    torch.testing.assert_close(s_im.g, real.state.g, rtol=0, atol=0)
    torch.testing.assert_close(s_im.h, real.state.h, rtol=0, atol=0)


def test_sparse_writes_equal_dense_writes_032_r19():
    net, core = setup()
    b, t = 3, 30
    torch.manual_seed(12)
    xs = torch.randn(b, t, net.cfg.summary.x)
    first = torch.zeros(b, t, dtype=torch.bool)
    first[1, 9] = True
    res = {}
    with torch.no_grad():
        for dense in (False, True):
            core.dense_writes = dense
            s = net.zero_state(b)
            steps = []
            for i in range(t):
                out, _, s = net.core_step(xs[:, i], s, first[:, i])
                steps.append(out)
            seq, _, sq = net.core_seq(xs, net.zero_state(b), first)
            res[dense] = (torch.stack(steps, 1), s, seq, sq)
    core.dense_writes = False
    a, b2 = res[False], res[True]
    torch.testing.assert_close(a[0], b2[0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(a[2], b2[2], rtol=1e-6, atol=1e-6)
    for name in ("h", "k", "v", "n"):
        torch.testing.assert_close(getattr(a[1], name), getattr(b2[1], name), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(getattr(a[3], name), getattr(b2[3], name), rtol=1e-6, atol=1e-6)


def test_seq_writes_only_writing_rows_step_stays_dense_032_r9_r32():
    net, core = setup()
    every = net.cfg.memory.write_every
    calls = []
    orig = core.new_token
    core.new_token = lambda g, *a: calls.append(g.shape[0]) or orig(g, *a)
    try:
        with torch.no_grad():
            s = net.zero_state(2)
            s.n[1] = 1
            for _ in range(4 * every):
                _, _, s = net.core_step(torch.randn(2, net.cfg.summary.x), s)
            s2 = net.zero_state(2)
            s2.n[1] = 1
            net.core_seq(torch.randn(2, 4 * every, net.cfg.summary.x), s2)
    finally:
        del core.new_token
    assert calls == [2] * 8 + [1] * 8


def test_position_projection_cache_follows_weights_032_r16():
    net, core = setup()
    with torch.no_grad():
        a = core.pos_kv_cached()
        assert core.pos_kv_cached()[0] is a[0]
        core.layers[0].k.weight.add_(0.1)
        b = core.pos_kv_cached()
        want = core.pos_kv()
    assert b[0] is not a[0]
    torch.testing.assert_close(b[0], want[0])
    torch.testing.assert_close(b[1], want[1])
    with torch.enable_grad():
        pk, _ = core.pos_kv_cached()
    assert pk.requires_grad


def test_step_never_reads_state_on_host_032_r9(monkeypatch):
    net, core = setup()

    def boom(*a, **k):
        raise AssertionError("host read in core.step")

    monkeypatch.setattr(core, "write_rows", boom)
    monkeypatch.setattr(torch.Tensor, "cpu", boom)
    monkeypatch.setattr(torch.Tensor, "tolist", boom)
    monkeypatch.setattr(torch.Tensor, "item", boom)
    o = kit.obs(net.cfg, 2, 5, seed=13)
    with torch.no_grad():
        s = net.zero_state(2)
        for _ in range(3 * net.cfg.memory.write_every):
            _, _, s = net.core_step(torch.randn(2, net.cfg.summary.x), s, torch.tensor([False, True]))
        net.act(o, s, 1.0)


def test_position_cache_keyed_on_autocast_032_r8():
    net, core = setup()
    with torch.no_grad():
        f32 = core.pos_kv_cached()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            half = core.pos_kv_cached()
        again = core.pos_kv_cached()
    assert half[0].dtype == torch.bfloat16 and f32[0].dtype == torch.float32
    assert again[0].dtype == torch.float32
    torch.testing.assert_close(again[0], core.pos_kv()[0])


@pytest.mark.gpu
def test_step_has_no_sync_and_captures_in_cuda_graph_032_r9():
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA host check")
    net = kit.tiny_net().to("cuda")
    assert not net.core.dense_writes
    b = 3
    o = kit.obs(net.cfg, b, 6, seed=14).to("cuda")
    s = net.zero_state(b)
    with torch.no_grad():
        net.act(o, s, 1.0)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for _ in range(4):
                s = net.act(o, s, 1.0).state
        finally:
            torch.cuda.set_sync_debug_mode("default")
        static_x = torch.randn(b, net.cfg.summary.x, device="cuda")
        static_s = net.zero_state(b)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                net.core_step(static_x, static_s)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, _, nxt = net.core_step(static_x, static_s)
        eager = net.zero_state(b)
        for i in range(2 * net.cfg.memory.write_every + 1):
            static_x.copy_(torch.randn(b, net.cfg.summary.x, device="cuda"))
            graph.replay()
            want, _, eager = net.core_step(static_x, eager)
            torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-5)
            for name in ("g", "h", "k", "v", "n"):
                getattr(static_s, name).copy_(getattr(nxt, name))
