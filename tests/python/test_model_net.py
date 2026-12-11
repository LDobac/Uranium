import pytest
import torch

import model_kit as kit
from uranium.model.config import (
    UraniumNetConfig, apply_net, check_rl_table, net_sizes_from_table, size_mismatch,
)
from uranium.model.net import UraniumNet, param_counts
from test_model_core import ref_new_token, ref_read


def test_net_defaults_without_table_032_ac18_1():
    assert net_sizes_from_table(None) == {}
    cfg = apply_net(UraniumNetConfig(), net_sizes_from_table(None))
    assert cfg == UraniumNetConfig()
    assert (cfg.entity.d_model, cfg.entity.layers, cfg.entity.heads) == (384, 4, 12)
    assert (cfg.core.hidden, cfg.memory.d_model, cfg.memory.tokens, cfg.memory.write_every) == (4096, 1024, 128, 8)
    assert cfg.state_width() == 5120 and cfg.heads.max_select == 12


@pytest.mark.parametrize("table,needle", [
    ({"bogus": {}}, "unknown table"),
    ({"entity": {"width": 3}}, "unknown key"),
    ({"entity": {"layers": 2.0}}, "integer > 0"),
    ({"entity": {"layers": 0}}, "integer > 0"),
    ({"entity": {"layers": True}}, "integer > 0"),
    ({"spatial": {"stages": [64, 0, 128, 128]}}, "list of 4"),
    ({"spatial": {"stages": [64, 64, 128]}}, "list of 4"),
    ({"heads": {"imagine_hidden": []}}, "one or more"),
    ({"entity": {"dropout": 1.0}}, "[0, 1)"),
    ({"entity": {"dropout": -0.1}}, "[0, 1)"),
    ({"entity": {"distance_bias": 1}}, "true or false"),
    ({"input": {"scalar": 10}}, "feature schema"),
    ({"entity": 3}, "expected a table"),
])
def test_net_strict_parser_rejects_032_ac18_2(table, needle):
    with pytest.raises(ValueError, match=None) as e:
        net_sizes_from_table(table)
    assert needle in str(e.value)


def test_rl_config_with_net_is_error_032_r28_4():
    with pytest.raises(ValueError, match="RL"):
        check_rl_table({"net": {}})
    check_rl_table({"rl": {}})


def test_size_mismatch_and_dropout_rule_032_ac18_3():
    have = UraniumNetConfig()
    want = apply_net(UraniumNetConfig(), net_sizes_from_table({"entity": {"layers": 6}}))
    assert size_mismatch(have, want) == ["entity.layers: checkpoint 4 != requested 6"]
    drop = net_sizes_from_table({"entity": {"dropout": 0.0}})
    want = apply_net(UraniumNetConfig(), drop)
    assert size_mismatch(have, want, drop) == ["entity.dropout: checkpoint 0.1 != requested 0.0"]
    assert size_mismatch(have, want) == []


def test_config_round_trip_builds_same_model_032_ac18_4():
    cfg = kit.tiny_cfg()
    back = UraniumNetConfig.from_dict(cfg.to_dict())
    assert back == cfg
    a = UraniumNet(cfg, kit.cols())
    b = UraniumNet(back, kit.cols())
    b.load_state_dict(a.state_dict())
    assert [k for k, _ in a.named_parameters()] == [k for k, _ in b.named_parameters()]


def test_default_size_parameter_budget_032_s4():
    net = UraniumNet(UraniumNetConfig(), kit.cols())
    c = param_counts(net)
    assert abs(c["gru"] - 62.94e6) < 0.02e6
    assert abs(c["core_in"] - 2.10e6) < 0.01e6
    assert abs(c["slow_memory"] - 62.06e6) < 0.05e6
    assert abs(c["imagine_head"] - 6.5e6) / 6.5e6 < 0.03
    assert 4.5e6 < c["critic"] < 5.5e6
    o = kit.obs(net.cfg, 2, 6, seed=1)
    with torch.no_grad():
        out = net.act(o, net.zero_state(2), 1.0)
    assert out.head_logp.shape == (2, 5) and torch.isfinite(out.head_logp).all()
    assert out.state.h.shape == (2, 128, 5, 1024) and out.state.g.shape == (2, 4096)


def run_steps(net, b, steps, seed):
    s = net.zero_state(b)
    outs = []
    with torch.no_grad():
        for i in range(steps):
            o = kit.obs(net.cfg, b, 5, seed=seed + i)
            a = net.act(o, s, 0.0)
            s = a.state
            outs.append(a)
    return s, outs


def test_batch_equals_per_session_032_ac24_1():
    net = kit.tiny_net()
    b, steps = 3, 6
    s, outs = run_steps(net, b, steps, 10)
    for r in range(b):
        sr = net.zero_state(1)
        with torch.no_grad():
            for i in range(steps):
                o = kit.obs(net.cfg, b, 5, seed=10 + i).index(slice(r, r + 1))
                a = net.act(o, sr, 0.0)
                sr = a.state
                torch.testing.assert_close(a.head_logp[0], outs[i].head_logp[r], rtol=1e-5, atol=1e-5)
                for k in a.chosen:
                    assert torch.equal(a.chosen[k][0], outs[i].chosen[k][r])
        torch.testing.assert_close(sr.g[0], s.g[r], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(sr.h[0], s.h[r], rtol=1e-5, atol=1e-5)


def test_select_scatter_rows_keep_sessions_apart_032_r14():
    net = kit.tiny_net()
    s, _ = run_steps(net, 4, 5, 20)
    rows = torch.tensor([1, 3])
    sub = UraniumNet.select_rows(s, rows)
    o = kit.obs(net.cfg, 2, 5, seed=99)
    with torch.no_grad():
        a = net.act(o, sub, 0.0)
    full = UraniumNet.scatter_rows(s, rows, a.state)
    for name in ("g", "h", "k", "v", "n"):
        f, before, part = getattr(full, name), getattr(s, name), getattr(a.state, name)
        assert torch.equal(f[0], before[0]) and torch.equal(f[2], before[2])
        assert torch.equal(f[1], part[0]) and torch.equal(f[3], part[1])
    reset = net.reset_rows(s, torch.tensor([False, True, False, False]))
    assert not reset.g[1].any() and int(reset.n[1]) == 0 and torch.equal(reset.g[0], s.g[0])
    with torch.no_grad():
        x = torch.randn(1, net.cfg.summary.x)
        a1, _, _ = net.core_step(x, reset.index(slice(1, 2)))
        a2, _, _ = net.core_step(x, net.zero_state(1))
    torch.testing.assert_close(a1, a2, rtol=1e-6, atol=1e-6)


def test_host_state_round_trip_bit_exact_032_ac24_2():
    net = kit.tiny_net()
    s, _ = run_steps(net, 2, 23, 30)
    h1 = net.state_to_host(s)
    r1 = net.state_from_host(h1)
    h2 = net.state_to_host(r1)
    r2 = net.state_from_host(h2)
    for name in ("g", "h", "n", "valid"):
        assert torch.equal(getattr(h1, name), getattr(h2, name))
    assert h1.valid.sum(1).tolist() == [min(23 // net.cfg.memory.write_every, net.cfg.memory.tokens)] * 2
    o = kit.obs(net.cfg, 2, 5, seed=77)
    with torch.no_grad():
        a = net.act(o, r1, 1.0, torch.Generator().manual_seed(5))
        b = net.act(o, r2, 1.0, torch.Generator().manual_seed(5))
        c = net.act(o, s, 1.0, torch.Generator().manual_seed(5))
    assert torch.equal(a.head_logp, b.head_logp)
    for k in a.chosen:
        assert torch.equal(a.chosen[k], b.chosen[k])
    torch.testing.assert_close(a.head_logp, c.head_logp, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="032-R16"):
        bad = net.state_to_host(s)
        bad.h = bad.h[:, :, :2]
        net.state_from_host(bad)


def test_weight_swap_rebuilds_kv_from_layer_inputs_032_ac24_3():
    net = kit.tiny_net()
    s, _ = run_steps(net, 1, 21, 40)
    core = net.core
    with torch.no_grad():
        for p in core.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        fresh = net.refresh_state(s)
        g = torch.randn(1, net.cfg.core.hidden)
        m = net.cfg.memory
        wc = int(s.n) // m.write_every
        count = min(wc, m.tokens)
        slots = [(wc - count + i) % m.tokens for i in range(count)]
        tokens = [list(s.h[0, slot]) for slot in slots]
        want_r = ref_read(core, g[0], tokens)
        pk, pv = core.pos_kv()
        _, valid = core.ages(fresh.n // m.write_every)
        got_r = core.read(g, fresh.k, fresh.v, pk, pv, fresh.n // m.write_every, valid)
        torch.testing.assert_close(got_r[0], want_r, rtol=1e-5, atol=1e-5)
        evict = tokens[1:] if count == m.tokens else tokens
        want_tok = torch.stack(ref_new_token(core, g[0], evict))
        slot = wc % m.tokens
        ok = valid & (torch.arange(m.tokens)[None] != slot)
        got_tok, _, _ = core.new_token(g, fresh.k, fresh.v, pk, pv, fresh.n // m.write_every + 1, ok)
        torch.testing.assert_close(got_tok[0], want_tok, rtol=1e-5, atol=1e-5)
        stale = core.read(g, s.k, s.v, pk, pv, s.n // m.write_every, valid)
    assert not torch.allclose(stale, got_r)


@pytest.mark.gpu
def test_cuda_forward_matches_cpu_032_ac1():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA or ROCm device")
    net = kit.tiny_net()
    b, t = 2, 6
    o = kit.obs(net.cfg, b * t, 7, seed=50)
    with torch.no_grad():
        lab = kit.labels_from(net.act(o, net.zero_state(b * t), 1.0, torch.Generator().manual_seed(1)).chosen)
        cpu = net.forward_seq(o, lab, net.zero_state(b), t)
        v_cpu = net.critic(cpu.sp, kit.priv(net.cfg, b * t))
        gnet = net.to("cuda")
        gpu = gnet.forward_seq(o.to("cuda"), lab.to("cuda"), gnet.zero_state(b), t)
        v_gpu = gnet.critic(gpu.sp, kit.priv(net.cfg, b * t).to("cuda"))
    tol = 1e-4 if torch.version.hip else 1e-2
    torch.testing.assert_close(gpu.heads["logp"].cpu(), cpu.heads["logp"], rtol=tol, atol=tol)
    torch.testing.assert_close(v_gpu.cpu(), v_cpu, rtol=tol, atol=tol)


def copy_into(dst, src):
    for name in dst.__dataclass_fields__:
        getattr(dst, name).copy_(getattr(src, name))


@pytest.mark.gpu
def test_act_captures_in_cuda_graph_with_empty_entity_rows_032_r19_ac23_5():
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA graph check runs on the CUDA training host")
    net = kit.tiny_net().to("cuda")
    b, n = 3, 6
    static_o = kit.obs(net.cfg, b, n, seed=60).to("cuda")
    static_o.entity_mask[1] = False
    static_s = net.zero_state(b)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            net.act(static_o, static_s, 0.0)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = net.act(static_o, static_s, 0.0)
    s_eager = net.zero_state(b)
    for i in range(10):
        o = kit.obs(net.cfg, b, n, seed=61 + i).to("cuda")
        o.entity_mask[1] = False
        copy_into(static_o, o)
        graph.replay()
        want = net.act(o, s_eager, 0.0)
        torch.testing.assert_close(out.head_logp, want.head_logp, rtol=1e-4, atol=1e-4)
        for k in want.chosen:
            assert torch.equal(out.chosen[k], want.chosen[k])
        copy_into(static_s, out.state)
        s_eager = want.state
    assert torch.isfinite(out.head_logp).all()
