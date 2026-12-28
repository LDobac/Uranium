import pytest
import torch

from test_model_belief import GR, small
from test_train_stage1 import data, make  # noqa: F401
from uranium import device as dv
from uranium import kernels
from uranium.kernels import KernelError
from uranium.kernels import belief as bk
from uranium.model.belief import Belief, BeliefConfig
from uranium.model.bins import belief_bins, belief_kinds


def real(size="M", cond="cross", sharp=True, **kw):
    torch.manual_seed(0)
    bins = belief_bins([2 + (i * 7) % 11 for i in range(268)])
    m = max(bins)
    nrep = torch.tensor([[j / max(1, b - 1) if j < b else 0.0 for j in range(m)] for b in bins])
    bel = Belief(BeliefConfig(size=size, cond=cond, **kw), GR, bins, nrep, belief_kinds()).eval()
    if sharp:
        with torch.no_grad():
            bel.out_w.mul_(8.0)
            bel.value_emb.mul_(20.0)
    return bel


@pytest.fixture
def tc_flag():
    before = bk.tc_on()
    yield
    bk.set_tc(before)


def test_belief_tc_start_check_rules_060_r1_032_r19(monkeypatch, capsys, tc_flag):
    bel = real("S")
    monkeypatch.setattr(bk, "load", lambda name: object())
    monkeypatch.setattr(bk, "tc_supported", lambda device: True)
    monkeypatch.setenv(bk.BELIEF_LOOP, "fused")
    monkeypatch.delenv(bk.BELIEF_TC, raising=False)
    assert bk.applied(bel, "cuda", train=True) == {bk.BELIEF_LOOP: "fused", bk.BELIEF_TC: "off"} and not bk.tc_on()
    monkeypatch.setenv(bk.BELIEF_TC, "on")
    assert bk.applied(bel, "cuda") == {bk.BELIEF_LOOP: "fused", bk.BELIEF_TC: "off"} and not bk.tc_on()
    assert bk.applied(bel, "cuda", train=True) == {bk.BELIEF_LOOP: "fused", bk.BELIEF_TC: "on"} and bk.tc_on()
    assert bk.applied(bel, "cuda") == {bk.BELIEF_LOOP: "fused", bk.BELIEF_TC: "on"}
    monkeypatch.setattr(bk, "tc_supported", lambda device: False)
    assert bk.applied(bel, "cuda", train=True)[bk.BELIEF_TC] == "off" and not bk.tc_on()
    assert "sm80" in capsys.readouterr().err
    monkeypatch.setenv(bk.BELIEF_LOOP, "torch")
    assert bk.applied(bel, "cuda", train=True) == {bk.BELIEF_TC: "off"} and capsys.readouterr().err == ""
    monkeypatch.setenv(bk.BELIEF_TC, "yes")
    monkeypatch.setenv(bk.BELIEF_LOOP, "fused")
    with pytest.raises(ValueError):
        bk.applied(bel, "cuda", train=True)
    assert bk.BELIEF_TC in dv.IMPL_SWITCHES


def test_belief_tc_passes_live_bf16_weights_032_r19(monkeypatch, tc_flag):
    seen = {}

    class Mod:
        @staticmethod
        def sample(x0, blocks, adds, head, emb, pos, offs, bins, ranges, noise, bmax, temp, weights):
            seen.update(blocks=blocks, weights=weights)
            return torch.zeros(x0.shape[0], 1)

    bel = real("S")
    monkeypatch.setattr(bk, "load", lambda name: Mod)
    gr = torch.zeros(2, GR)
    bk.set_tc(False)
    bk.sample(bel, gr, 1, 1.0, None)
    assert seen["weights"] == [] and [b.numel() for b in seen["blocks"]].count(0) == 0
    bk.set_tc(True)
    bk.sample(bel, gr, 1, 1.0, None)
    want = [m.weight for b in bel.blocks for m in (b.qkv, b.o, b.ffn.l1, b.ffn.l2)]
    assert len(seen["weights"]) == len(want) and all(torch.equal(a, w.to(torch.bfloat16)) for a, w in zip(seen["weights"], want))
    assert [i % 12 for i, b in enumerate(seen["blocks"]) if b.numel() == 0] == [2, 4, 8, 10] * len(bel.blocks)
    assert all(b.dtype == torch.float32 for b in seen["blocks"])


def tc_or_skip():
    if not torch.cuda.is_available() or not bk.tc_supported("cuda"):
        pytest.skip("CUDA sm80+ training host")


@pytest.mark.gpu
@pytest.mark.parametrize("size,cond", [("M", "cross"), ("S", "prepend")])
@pytest.mark.parametrize("n,m", [(64, 1), (33, 1), (3, 5), (1, 8), (32, 4)])
def test_belief_tc_is_as_close_to_fp32_as_bf16_reference_gpu_032_r19(monkeypatch, tc_flag, size, cond, n, m):
    tc_or_skip()
    bel = real(size, cond).cuda()
    gr = torch.randn(n, GR, device="cuda", generator=torch.Generator("cuda").manual_seed(n))

    def run(mode, tc=False, amp=False):
        monkeypatch.setenv(bk.BELIEF_LOOP, mode)
        bk.set_tc(tc)
        g = torch.Generator("cuda").manual_seed(5)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
            return bel.sample(gr, m, 1.0, generator=g), g.get_state()

    full, s0 = run("fused")
    ref, _ = run("torch", amp=True)
    got, s1 = run("fused", tc=True, amp=True)
    again, _ = run("fused", tc=True, amp=True)
    near = [(x == full).float().mean().item() for x in (got, ref)]
    print(f"[belief_tc] {size} {cond} {n}x{m}: same values as fp32 {near[0]:.4f}, bf16 reference {near[1]:.4f}")
    assert got.shape == full.shape and got.dtype == full.dtype and torch.equal(got, again) and torch.equal(s0, s1)
    assert near[0] >= near[1] - 0.02


@pytest.mark.gpu
def test_belief_tc_graph_replay_reads_live_weights_gpu_032_r19(monkeypatch, tc_flag):
    tc_or_skip()
    monkeypatch.setenv(bk.BELIEF_LOOP, "fused")
    bk.set_tc(True)
    bel = real("M").cuda()
    gr = torch.randn(64, GR, device="cuda")

    def run():
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return bel.sample(gr, 1, 1.0)

    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        run()
    side.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    seen = []
    for step in range(2):
        torch.cuda.manual_seed(30 + step)
        want = run()
        torch.cuda.manual_seed(30 + step)
        graph.replay()
        assert torch.equal(out, want)
        seen.append(want)
        with torch.no_grad():
            for p in bel.parameters():
                p.mul_(-1.0)
    assert not torch.equal(*seen)


def test_belief_loop_switch_default_reference_and_listed_060_r1(monkeypatch):
    monkeypatch.delenv(bk.BELIEF_LOOP, raising=False)
    assert bk.requested() == "torch"
    monkeypatch.setenv(bk.BELIEF_LOOP, "fused")
    assert bk.requested() == "fused"
    monkeypatch.setenv(bk.BELIEF_LOOP, "on")
    with pytest.raises(ValueError):
        bk.requested()
    assert bk.BELIEF_LOOP in dv.IMPL_SWITCHES and bk.BELIEF_LOOP_MODES == ("torch", "fused")


def test_belief_loop_load_failure_is_start_error_060_r1(monkeypatch):
    calls = []

    def fail(name):
        calls.append(name)
        raise RuntimeError("simulated")

    monkeypatch.setattr(kernels, "_LOADED", {})
    monkeypatch.setattr(kernels, "_ERRORS", {})
    monkeypatch.setattr(kernels, "build", fail)
    bel = real("S")
    monkeypatch.setenv(bk.BELIEF_LOOP, "torch")
    assert bk.applied(bel, "cuda") == {} and calls == []
    monkeypatch.setenv(bk.BELIEF_LOOP, "fused")
    assert bk.applied(bel, "cpu") == {bk.BELIEF_LOOP: "torch"} and calls == []
    with pytest.raises(KernelError, match="simulated"):
        bk.applied(bel, "cuda")
    assert calls == ["belief_loop"]


@pytest.mark.parametrize("kw,why", [({"size": "L"}, "width 1024"), ({"tokens": "value"}, "387 tokens"), ({"heads": 4}, "heads 4"), ({"group": 32}, "values in a token")])
def test_belief_loop_unsupported_shape_warns_once_060_r1(monkeypatch, capsys, kw, why):
    monkeypatch.setattr(bk, "_WARNED", set())
    monkeypatch.setattr(bk, "load", lambda name: pytest.fail("loaded"))
    monkeypatch.setenv(bk.BELIEF_LOOP, "fused")
    bel = real(sharp=False, **kw)
    assert bk.check(bel, "cuda") == "torch" and bk.check(bel, "cuda") == "torch"
    err = capsys.readouterr().err
    assert err.count("[kernels] WARNING") == 1 and why in err
    five = small("group", "cross5")
    five.d, five.cfg.heads = bk.WIDTH, bk.HEADS
    assert "cross5" in bk.unsupported(five)


@pytest.mark.parametrize("many", [False, True])
def test_belief_loop_noise_same_draws_as_reference_032_r19(monkeypatch, many):
    bel = small("group", "cross", seed=2).eval()
    n, m, bmax = 3, 2, max(bel.layout.bins)

    def gens():
        return [torch.Generator().manual_seed(i) for i in range(n)] if many else [torch.Generator().manual_seed(4)]

    a, b = gens(), gens()
    kw = {"generators": a} if many else {"generator": a[0]}
    got = bel.sample_noise(n * m, m, torch.device("cpu"), **kw)
    for v0, v1 in bel.ranges:
        shape = ((m if many else n * m), v1 - v0, bmax)
        want = torch.cat([torch.empty(shape).uniform_(1e-6, 1.0 - 1e-6, generator=g) for g in b])
        assert torch.equal(got[n * m * v0 * bmax:n * m * v1 * bmax].view(want.shape), want)
    bel.sample(torch.randn(n, GR), m, 1.0, **({"generators": (c := gens())} if many else {"generator": (c := gens())[0]}))
    for x, y, z in zip(a, b, c):
        assert torch.equal(x.get_state(), y.get_state()) and torch.equal(x.get_state(), z.get_state())


@pytest.mark.gpu
@pytest.mark.parametrize("size,cond", [("M", "cross"), ("S", "prepend")])
@pytest.mark.parametrize("n,m,temp,kind", [(1, 1, 1.0, "gpu"), (2, 1, 0.7, "many"), (1, 2, 1.0, "default"), (3, 1, 1.0, "gpu"), (1, 8, 1.0, "gpu"), (3, 5, 0.7, "cpu"), (4, 2, 1.0, "many"), (24, 1, 1.0, "gpu"), (25, 1, 0.7, "gpu"), (31, 1, 1.0, "gpu"), (33, 1, 1.0, "default"), (5, 1, 0.0, "gpu"), (64, 1, 1.0, "gpu")])
def test_belief_loop_same_samples_and_rng_gpu_032_r19_060_r1(monkeypatch, size, cond, n, m, temp, kind):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    bel = real(size, cond).cuda()
    gr = torch.randn(n, GR, device="cuda", generator=torch.Generator("cuda").manual_seed(n))
    out, state = {}, {}
    for mode in bk.BELIEF_LOOP_MODES:
        monkeypatch.setenv(bk.BELIEF_LOOP, mode)
        assert bk.check(bel, "cuda") == mode
        gens = {"gpu": [torch.Generator("cuda").manual_seed(5)], "cpu": [torch.Generator().manual_seed(5)],
                "many": [torch.Generator().manual_seed(i) for i in range(n)], "default": []}[kind]
        torch.cuda.manual_seed(7)
        out[mode] = bel.sample(gr, m, temp, **({"generators": gens} if kind == "many" else {"generator": gens[0]} if gens else {}))
        state[mode] = [g.get_state() for g in gens] or [torch.cuda.get_rng_state()]
    assert out["torch"].shape == out["fused"].shape and out["torch"].dtype == out["fused"].dtype
    assert out["torch"].unique().numel() > 10
    assert (out["torch"] == out["fused"]).all(-1).float().mean() >= 0.98
    assert all(torch.equal(a, b) for a, b in zip(state["torch"], state["fused"]))


def test_belief_loop_shared_generator_same_draws_032_r19():
    bel = small("group", "cross", seed=2).eval()
    g, h = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    got = bel.sample_noise(4, 2, torch.device("cpu"), generators=[g, g])
    want = torch.cat([torch.empty(2 * (b - a) * max(bel.layout.bins)).uniform_(1e-6, 1.0 - 1e-6, generator=h) for a, b in bel.ranges for _ in range(2)])
    assert torch.equal(got, want)


@pytest.mark.gpu
@pytest.mark.parametrize("temp", [0.0, 1.0])
def test_belief_loop_graph_replay_reads_live_weights_gpu_032_r19(monkeypatch, temp):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    amp = torch.version.hip is None
    bel = real("M").cuda()
    gr = torch.randn(64, GR, device="cuda")

    def run():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
            return bel.sample(gr, 1, temp)

    monkeypatch.setenv(bk.BELIEF_LOOP, "fused")
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        run()
    side.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    seen = []
    for step in range(2):
        torch.cuda.manual_seed(30 + step)
        monkeypatch.setenv(bk.BELIEF_LOOP, "torch")
        want = bel.sample(gr, 1, temp)
        torch.cuda.manual_seed(30 + step)
        graph.replay()
        assert (out == want).all(-1).float().mean() >= 0.98
        seen.append(want)
        with torch.no_grad():
            for p in bel.parameters():
                p.mul_(-1.0)
    assert not torch.equal(*seen)


@pytest.mark.cpp
def test_belief_loop_start_checks_record_used_kernel_060_r1(data, monkeypatch):  # noqa: F811
    monkeypatch.setenv(bk.BELIEF_LOOP, "fused")
    monkeypatch.setenv("URANIUM_SELECT_LOOP", "fused")
    monkeypatch.setenv("URANIUM_ENTITY_PACK", "on")
    tr = make(data)
    try:
        assert f"{bk.BELIEF_LOOP}=torch" in tr.kernels and f"requested:{bk.BELIEF_LOOP}=fused" in tr.kernels
        assert f"{bk.BELIEF_LOOP}=fused" not in tr.kernels
        assert "URANIUM_SELECT_LOOP=torch" in tr.kernels and "URANIUM_ENTITY_PACK=off" in tr.kernels
    finally:
        tr.close()
