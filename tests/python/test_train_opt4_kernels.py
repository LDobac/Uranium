import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.gpu


def cuda():
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n,widths", [(64, (64, 64)), (192, (64, 192)), (320, (128, 320))])
def test_drop_mask_equals_dropout_bits_gpu_032_r19(dtype, n, widths):
    cuda()
    from uranium.kernels.feed import drop_masks

    rows, c, size = 64, 1536, 32
    order = torch.randperm(rows, device="cuda")
    ones = torch.ones((rows, n, c), dtype=dtype, device="cuda")

    def want():
        full = [torch.nn.functional.dropout(ones, 0.1) != 0 for _ in range(4)]
        return [torch.stack([m[order[i * size:(i + 1) * size], :k] for m in full]) for i, k in enumerate(widths)]

    torch.cuda.manual_seed(11)
    torch.rand(7, device="cuda")
    at = torch.cuda.get_rng_state()
    ref, end = want(), torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(at)
    got = drop_masks(order, widths, n, c, 0.1, 4, dtype)
    assert torch.equal(torch.cuda.get_rng_state(), end)
    assert all(torch.equal(a, b) for a, b in zip(got, ref)) and 0.88 < got[1].float().mean() < 0.92
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        held = drop_masks(order, widths, n, c, 0.1, 4, dtype)
    for seed in (3, 4):
        torch.cuda.manual_seed(seed)
        ref, end = want(), torch.cuda.get_rng_state()
        torch.cuda.manual_seed(seed)
        graph.replay()
        assert torch.equal(torch.cuda.get_rng_state(), end) and all(torch.equal(a, b) for a, b in zip(held, ref))


def test_feed_map_equals_reference_gpu_032_r19(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("GPU host")
    from uranium import feat
    from uranium.kernels.feed import FEED_MAP, feed_map_on
    from uranium.shard import trainfeed as tf

    g = torch.Generator().manual_seed(0)
    lead, side = (2, 5), feat.MAP
    u8 = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, generator=g).cuda()
    slot = torch.randint(0, 3, lead, generator=g)
    slot[0, 1] = tf.NO_STATIC
    args = (u8(*lead, tf.BIT_CHANNELS, tf.PLANE_BYTES), u8(*lead, tf.COUNT_CHANNELS, side, side), torch.rand((*lead, side, side), generator=g).cuda(),
            u8(3, tf.STATIC_CHANNELS, tf.PLANE_BYTES), slot.cuda())
    loc = u8(*lead, feat.LOC_CLASSES, tf.PLANE_BYTES)
    got = []
    for mode in ("torch", "fused"):
        monkeypatch.setenv(FEED_MAP, mode)
        assert feed_map_on(loc.device) is (mode == "fused")
        got.append((tf.expand_spatial(*args), tf.expand_spatial(*args[:3], args[3][:0], torch.full_like(args[4], tf.NO_STATIC)), tf.expand_loc(loc)))
    for a, b in zip(*got):
        assert a.dtype == b.dtype and torch.equal(a, b) and a.any()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("i,o", [(1024, 1024), (1024, 4096), (4096, 1024), (64, 40)])
@pytest.mark.parametrize("on", [(0, 1, 0, 0), (1, 1, 1, 1), (0, 0, 0, 0), (1, 0, 0, 1)])
def test_write_rows_kernel_close_to_linear_gpu_032_r19(dtype, i, o, on):
    cuda()
    from uranium.kernels.rows import rows_backward, rows_forward

    g = torch.Generator("cuda").manual_seed(i + o)
    r = lambda *s: torch.randn(s, device="cuda", generator=g).to(dtype)
    x, w, b, dy, on = r(4, i), r(o, i) / 32, r(o), r(4, o), torch.tensor(on, dtype=torch.bool, device="cuda")
    exact = lambda t: t.double().masked_fill(~on[:, None], 0.0)
    for got, plain, ref in ((rows_forward(x, w, b, on), torch.nn.functional.linear(x, w, b), x.double() @ w.double().t() + b.double()),
                            (rows_backward(dy, w, on), dy.mm(w), dy.double() @ w.double())):
        assert got.dtype == dtype and not got[~on].any()
        err, base = ((t.double() - exact(ref)).norm() for t in (got, exact(plain)))
        assert float(err) <= 1.1 * float(base) + 1e-6 * float(exact(ref).norm())
