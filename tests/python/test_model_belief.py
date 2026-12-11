import itertools
import math

import pytest
import torch

from uranium.model.belief import Belief, BeliefConfig, BeliefTarget, token_ranges
from uranium.model.bins import BELIEF_VALUES, KIND_COUNT, KIND_EVENT, KIND_RESOURCE, KIND_TECH, belief_bins, belief_kinds

KINDS = [KIND_RESOURCE, KIND_RESOURCE, KIND_TECH, KIND_TECH, KIND_TECH, KIND_COUNT, KIND_COUNT, KIND_COUNT, KIND_COUNT, KIND_EVENT, KIND_EVENT]
BINS = [5, 3, 2, 2, 2, 4, 6, 3, 4, 2, 2]
GR = 20


def small(tokens="group", cond="cross", seed=0, kinds=KINDS, bins=BINS, d=32, blocks=2):
    torch.manual_seed(seed)
    m = max(bins)
    nrep = torch.tensor([[j / max(1, b - 1) if j < b else 0.0 for j in range(m)] for b in bins])
    cfg = BeliefConfig(tokens=tokens, cond=cond, group=2, d=d, blocks=blocks, heads=4, vector_hidden=16, vector_out=8)
    return Belief(cfg, GR, bins, nrep, kinds)


def target(model, n, seed):
    g = torch.Generator().manual_seed(seed)
    lay = model.layout
    idx = (torch.rand(n, lay.values, generator=g) * lay.count.float()).long()
    frac = torch.where(idx < lay.count - 1, torch.rand(n, lay.values, generator=g), torch.zeros(n, lay.values))
    return BeliefTarget(idx, frac, torch.ones(n, dtype=torch.bool))


def test_real_layout_has_46_group_tokens_036_r3():
    kinds = belief_kinds()
    assert len(kinds) == BELIEF_VALUES
    assert len(token_ranges(kinds, "group", 9)) == 46
    assert len(token_ranges(kinds, "value", 9)) == 387
    for a, b in token_ranges(kinds, "group", 9):
        assert len(set(kinds[a:b])) == 1 and b - a <= 9
    assert len(belief_bins([5] * 268)) == BELIEF_VALUES


@pytest.mark.parametrize("tokens,cond", [("group", "cross"), ("group", "prepend"), ("group", "cross5"), ("value", "cross"), ("value", "prepend")])
def test_autoregressive_causal_036_ac1(tokens, cond):
    model = small(tokens, cond).eval()
    gr = torch.randn(3, GR)
    y = target(model, 3, 1)
    with torch.no_grad():
        base = model.value_nll(gr, y)
        for t, (a, b) in enumerate(model.ranges):
            y2 = BeliefTarget(y.idx.clone(), y.frac.clone(), y.mask)
            y2.idx[:, a:b] = (y2.idx[:, a:b] + 1) % model.layout.count[a:b]
            y2.frac[:, a:b] = 0.0
            got = model.logits(gr, y2.idx, y2.frac)
            ref = model.logits(gr, y.idx, y.frac)
            cols_before = model.layout.col_value < b
            torch.testing.assert_close(got[:, cols_before], ref[:, cols_before])
            if t + 1 < model.n_tok:
                c0, c1 = model.ranges[t + 1]
                after = (model.layout.col_value >= c0) & (model.layout.col_value < c1)
                assert not torch.allclose(got[:, after], ref[:, after])
    assert base.shape == (3, model.layout.values)


@pytest.mark.parametrize("tokens", ["group", "value"])
def test_sum_nll_equals_per_value_ce_036_ac1(tokens):
    model = small(tokens).eval()
    gr = torch.randn(4, GR)
    y = target(model, 4, 2)
    with torch.no_grad():
        logits = model.logits(gr, y.idx, y.frac)
        off = model.layout.offset.tolist()
        want = torch.zeros(4)
        for v, b in enumerate(BINS):
            lp = torch.log_softmax(logits[:, off[v]:off[v] + b], -1)
            i = y.idx[:, v]
            f = y.frac[:, v]
            hi = (i + 1).clamp(max=b - 1)
            want -= (1 - f) * lp.gather(1, i[:, None]).squeeze(1) + f * lp.gather(1, hi[:, None]).squeeze(1)
        torch.testing.assert_close(model.nll(gr, y), want)
        torch.testing.assert_close(model.loss(gr, y), want.sum() / (4 * len(BINS)))


@pytest.mark.parametrize("tokens,cond", [("group", "cross"), ("value", "prepend"), ("group", "cross5")])
def test_cached_sampling_matches_teacher_forced_argmax_036_r5(tokens, cond):
    model = small(tokens, cond, seed=3).eval()
    gr = torch.randn(5, GR)
    s = model.sample(gr, 2, 0.0)
    assert s.shape == (5, 2, len(BINS))
    flat = s.view(10, -1)
    with torch.no_grad():
        logits = model.logits(gr.repeat_interleave(2, 0), flat, torch.zeros(10, len(BINS)))
        off = model.layout.offset.tolist()
        for v, b in enumerate(BINS):
            assert torch.equal(logits[:, off[v]:off[v] + b].argmax(-1), flat[:, v])


def test_sample_distribution_matches_known_joint_036_ac3():
    kinds = [KIND_COUNT, KIND_COUNT, KIND_COUNT]
    bins = [3, 2, 3]
    model = small("value", "cross", seed=4, kinds=kinds, bins=bins, d=32, blocks=1)
    p0 = torch.tensor([0.5, 0.3, 0.2])
    p1 = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
    p2 = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    joint = p0[:, None, None] * p1[:, :, None] * p2[None]
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    gr = torch.zeros(1, GR)
    cells = torch.tensor(list(itertools.product(range(3), range(2), range(3))))
    probs = joint.flatten()
    y = BeliefTarget(cells, torch.zeros(18, 3), torch.ones(18, dtype=torch.bool))
    for _ in range(500):
        loss = (model.nll(gr.expand(18, -1), y) * probs).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    n = 6000
    s = model.sample(gr, n, 1.0, torch.Generator().manual_seed(1))[0]
    code = s[:, 0] * 6 + s[:, 1] * 3 + s[:, 2]
    obs = torch.bincount(code, minlength=18).float()
    exp = probs * n
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    assert chi2 < 40.8


def test_condition_mixes_detached_samples_036_r5():
    model = small(seed=5)
    gr = torch.randn(6, GR, requires_grad=True)
    y = target(model, 6, 3)
    v0 = model.condition(gr, y, 0.0)
    torch.testing.assert_close(v0, model.vector(model.normalize_target(y)))
    v1 = model.condition(gr, y, 1.0, torch.Generator().manual_seed(2))
    v1.sum().backward()
    assert gr.grad is None
    assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith("vec."))
    assert v1.shape == (6, 8)


def test_vector_normalization_same_function_for_truth_and_samples_036_r6():
    model = small(seed=6)
    bins = torch.tensor([[1, 2, 0, 1, 1, 3, 5, 2, 0, 1, 0]])
    y = BeliefTarget(bins, torch.zeros(1, len(BINS)), torch.ones(1, dtype=torch.bool))
    torch.testing.assert_close(model.normalize_target(y), model.normalize_bins(bins))
    half = BeliefTarget(torch.zeros(1, len(BINS), dtype=torch.long), torch.full((1, len(BINS)), 0.5), torch.ones(1, dtype=torch.bool))
    want = 0.5 * model.nrep[:, 0] + 0.5 * model.nrep[:, 1]
    torch.testing.assert_close(model.normalize_target(half)[0], want)


def test_nll_grad_reaches_condition_036_r4():
    model = small(seed=7)
    gr = torch.randn(3, GR, requires_grad=True)
    model.loss(gr, target(model, 3, 4)).backward()
    assert float(gr.grad.abs().sum()) > 0


def test_cross5_condition_is_five_piece_tokens_036_r3():
    model = small("group", "cross5", seed=4).eval()
    gr = torch.randn(3, GR)
    _, ckv = model.start(gr)
    assert ckv.shape == (3, 5, 32)
    piece = GR // 5
    for p in range(5):
        want = gr[:, p * piece:(p + 1) * piece] @ model.cond.weight[p] + model.cond.bias[p]
        torch.testing.assert_close(ckv[:, p], want)
    gr2 = gr.clone()
    gr2[:, 2 * piece:3 * piece] += 1.0
    _, ckv2 = model.start(gr2)
    changed = [not torch.allclose(ckv[:, p], ckv2[:, p]) for p in range(5)]
    assert changed == [False, False, True, False, False]
    y = target(model, 3, 5)
    model.train()
    model.loss(gr.requires_grad_(), y).backward()
    assert float(model.blocks[0].cq.weight.grad.abs().sum()) > 0


def test_belief_config_from_net_table_036_r3():
    from uranium.model.config import UraniumNetConfig, apply_net, net_sizes_from_table

    cfg = apply_net(UraniumNetConfig(), net_sizes_from_table({"belief": {"size": "L", "tokens": "value", "cond": "cross5"}}))
    b = BeliefConfig.from_net(cfg)
    assert (b.size, b.tokens, b.cond, b.dims()) == ("L", "value", "cross5", (1024, 4))


def test_piece_cond_init_matches_linear_default_036():
    from uranium.model.belief import PieceCond

    torch.manual_seed(0)
    pc = PieceCond(5 * 64, 5, 48)
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 48)
    bound = 1.0 / math.sqrt(64)
    for p in (pc.weight, pc.bias):
        assert float(p.abs().max()) <= bound
        assert float(p.abs().max()) > 0.9 * bound
    torch.testing.assert_close(pc.weight.std(), lin.weight.std(), rtol=0.05, atol=0.0)
    torch.testing.assert_close(pc.bias.std(), lin.bias.std(), rtol=0.25, atol=0.0)
    for i in range(5):
        assert not torch.equal(pc.weight[0], pc.weight[i]) or i == 0


@pytest.mark.gpu
def test_sample_cpu_generator_on_gpu_model_matches_cpu_036_r5():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    model = small(seed=5).eval()
    gr = torch.randn(16, GR)
    with torch.no_grad():
        a = model.sample(gr, 4, 1.0, torch.Generator().manual_seed(7))
        dev = torch.device("cuda")
        b = model.to(dev).sample(gr.to(dev), 4, 1.0, torch.Generator().manual_seed(7))
        c = model.sample(gr.to(dev), 4, 1.0)
    assert b.device.type == "cuda" and c.device.type == "cuda" and c.shape == a.shape
    assert (a == b.cpu()).float().mean() >= 0.99
