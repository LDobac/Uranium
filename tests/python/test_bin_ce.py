import itertools

import pytest
import torch

from uranium.diag import binstats as bs
from uranium.model.bins import BIN_CE, FUSED_BUCKETS, BinLayout, pad_buckets


def table_layouts():
    t = bs.load_table()
    return {"self": t["self"]["n_bins"], "priv": t["priv"]["n_bins"], "belief": t["priv"]["n_bins"] + [2] * 4}


def pair(lay, lead, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    logits = (torch.randn(*lead, lay.width, generator=g) * 4).to(dtype)
    hi = torch.tensor(lay.bins)
    idx = (torch.rand(*lead, lay.values, generator=g) * (hi + 3)).long() - 1
    frac = torch.rand(*lead, lay.values, generator=g)
    frac[..., ::5] = 0.0
    return logits, idx, frac


def run(fn, logits, idx, frac):
    x = logits.detach().clone().requires_grad_(True)
    out = fn(x, idx, frac)
    w = torch.linspace(0.5, 1.5, out.numel(), device=out.device).view_as(out)
    (out * w).sum().backward()
    return out.detach(), x.grad


@pytest.mark.parametrize("name", ["self", "priv", "belief"])
def test_fused_ce_matches_groups_on_table_032_r19(name):
    lay = BinLayout(table_layouts()[name])
    logits, idx, frac = pair(lay, (6,), torch.float32, 1)
    ref, gref = run(lay.ce_groups, logits, idx, frac)
    out, gout = run(lay.ce_fused, logits, idx, frac)
    assert torch.isfinite(out).all() and torch.isfinite(gout).all()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gout, gref, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("dtype,lead", [(torch.float32, (3, 5)), (torch.bfloat16, (7,))])
def test_fused_ce_matches_groups_shapes_dtypes_032_r19(dtype, lead):
    lay = BinLayout([2, 64, 3, 16, 16, 5, 2, 389, 7, 4, 16, 2, 33])
    logits, idx, frac = pair(lay, lead, dtype, 2)
    ref, gref = run(lay.ce_groups, logits, idx, frac)
    out, gout = run(lay.ce_fused, logits, idx, frac)
    assert gout.dtype == dtype
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gout.float(), gref.float(), rtol=1e-5, atol=1e-7)


def test_bin_ce_switch_default_fused_032_r19(monkeypatch):
    lay = BinLayout([3, 2, 3, 16])
    logits, idx, frac = pair(lay, (4,), torch.float32, 3)
    monkeypatch.setenv(BIN_CE, "fused")
    torch.testing.assert_close(lay.ce(logits, idx, frac), lay.ce_fused(logits, idx, frac), rtol=0, atol=0)
    monkeypatch.setenv(BIN_CE, "groups")
    torch.testing.assert_close(lay.ce(logits, idx, frac), lay.ce_groups(logits, idx, frac), rtol=0, atol=0)
    monkeypatch.delenv(BIN_CE)
    torch.testing.assert_close(lay.ce(logits, idx, frac), lay.ce_fused(logits, idx, frac), rtol=0, atol=0)
    monkeypatch.setenv(BIN_CE, "bogus")
    with pytest.raises(ValueError):
        lay.ce(logits, idx, frac)


def brute(bins, most):
    sizes = sorted(set(bins))
    best = None
    for k in range(1, min(most, len(sizes)) + 1):
        for tops in itertools.combinations(sizes[:-1], k - 1):
            t = list(tops) + [sizes[-1]]
            cost = sum(min(x for x in t if x >= b) for b in bins)
            best = cost if best is None else min(best, cost)
    return best


@pytest.mark.parametrize("bins,most", [([2, 3, 4, 16, 16, 16, 64, 389], 3), ([2, 2, 5, 9, 9, 9, 10, 40, 41], 4), ([7, 7], 8), ([2, 3, 5, 8, 13, 21], 8)])
def test_pad_buckets_optimal_032_r19(bins, most):
    tops = pad_buckets(bins, most)
    assert tops == sorted(set(tops)) and tops[-1] == max(bins) and len(tops) <= most
    assert sum(min(t for t in tops if t >= b) for b in bins) == brute(bins, most)


def test_fused_layout_covers_every_column_once_032_r19():
    lay = BinLayout(table_layouts()["self"])
    assert len(lay.fused_shapes) <= FUSED_BUCKETS
    real = []
    counts = [n for n, _ in lay.fused_shapes]
    for c, v, top, ((n, b), pad) in zip(lay.fcols.split([n * b for n, b in lay.fused_shapes]), lay.fperm.split(counts), lay.ftop.split(counts),
                                        lay.fused_parts()):
        c, pad = c.view(n, b), torch.isinf(pad)
        real += c[~pad].tolist()
        assert (c[pad] == c[:, :1].expand(n, b)[pad]).all()
        assert (c[:, 0] == lay.offset[v]).all()
        assert ((~pad).sum(-1) == top + 1).all()
    vals = lay.fperm.tolist()
    assert sorted(real) == list(range(lay.width))
    assert sorted(vals) == list(range(lay.values))


def test_fused_ce_nan_inf_like_groups_032_r19():
    lay = BinLayout([3, 2, 16, 5, 16, 2, 64])
    logits, idx, frac = pair(lay, (4,), torch.float32, 4)
    off = lay.offset.tolist()
    logits[0, off[0] + 1] = float("nan")
    logits[1, off[2] + 3] = float("inf")
    logits[2, off[4]] = float("-inf")
    logits[3, off[6] + 2] = float("-inf")
    idx[3, 6] = 5
    ref, gref = run(lay.ce_groups, logits, idx, frac)
    out, gout = run(lay.ce_fused, logits, idx, frac)
    assert torch.isnan(ref).any() and torch.isfinite(ref[3]).all()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5, equal_nan=True)
    torch.testing.assert_close(gout, gref, rtol=1e-5, atol=1e-7, equal_nan=True)
    assert torch.isfinite(out[0, 1:]).all() and torch.isfinite(gout[0, off[1]:]).all()


def test_fused_ce_nan_inf_on_padded_values_032_r19():
    lay = BinLayout([2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 64, 5, 7, 2, 9])
    top = {}
    counts = [n for n, _ in lay.fused_shapes]
    for (n, b), v in zip(lay.fused_shapes, lay.fperm.split(counts)):
        top.update({int(x): b for x in v})
    padded = [v for v in range(lay.values) if top[v] > lay.bins[v]]
    assert len(set(lay.bins)) > FUSED_BUCKETS and len(padded) >= 3
    logits, idx, frac = pair(lay, (5,), torch.float32, 6)
    off = lay.offset.tolist()
    a, b, c = padded[:3]
    logits[0, off[a]] = float("nan")
    logits[1, off[b]] = float("-inf")
    idx[1, b], frac[1, b] = 1, 0.5
    logits[2, off[c]] = float("-inf")
    idx[2, c], frac[2, c] = 0, 0.0
    logits[3, off[a]] = float("inf")
    logits[4, off[b]] = float("nan")
    logits[4, off[c]] = float("-inf")
    idx[4, c], frac[4, c] = 1, 0.25
    ref, gref = run(lay.ce_groups, logits, idx, frac)
    out, gout = run(lay.ce_fused, logits, idx, frac)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5, equal_nan=True)
    torch.testing.assert_close(gout, gref, rtol=1e-5, atol=1e-7, equal_nan=True)
    assert torch.isnan(out[0, a]) and torch.isnan(out[3, a]) and torch.isnan(out[4, b]) and torch.isinf(out[2, c])
    for row, bad in ((0, {a}), (1, set()), (3, {a}), (4, {b})):
        keep = [v for v in range(lay.values) if v not in bad]
        assert torch.isfinite(out[row, keep]).all()
        cols = [off[v] + j for v in keep for j in range(lay.bins[v])]
        assert torch.isfinite(gout[row, cols]).all()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name", ["self", "priv"])
def test_fused_ce_matches_groups_on_device_032_r19(name, dtype):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA or ROCm device")
    dev = torch.device("cuda")
    lay = BinLayout(table_layouts()[name]).to(dev)
    logits, idx, frac = (t.to(dev) for t in pair(lay, (64,), dtype, 5))
    ref, gref = run(lay.ce_groups, logits, idx, frac)
    out, gout = run(lay.ce_fused, logits, idx, frac)
    cpu = BinLayout(table_layouts()[name])
    cref, cgref = run(cpu.ce_groups, logits.cpu(), idx.cpu(), frac.cpu())
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gout.float(), gref.float(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out.cpu(), cref, rtol=1e-5, atol=1e-4)
    tol = dict(rtol=1e-4, atol=1e-6) if dtype == torch.float32 else dict(rtol=1.6e-2, atol=1e-5)
    torch.testing.assert_close(gout.float().cpu(), cgref.float(), **tol)
