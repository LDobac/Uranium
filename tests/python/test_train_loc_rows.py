import dataclasses

import numpy as np
import pytest

import model_kit as kit
import test_train_stage1 as stage1_kit
from test_train_all_switches import _assert_ends, _follow, _switches, _trainer
from test_train_stage2 import _grads, _window_loss, data, digest, make, run_out
from uranium import train
from uranium.model.heads import LocationHead
from uranium.model.stage2 import LOC_ROWS, bc_cap, location_rows, location_uses

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cpp
assert data
KINDS = {"none": lambda n: np.zeros(n, bool), "some": lambda n: np.arange(n) % 5 == 2, "most": lambda n: np.arange(n) % 4 != 1, "all": lambda n: np.ones(n, bool)}


def _want(used: int, cap: int, mode: str, fixed: bool) -> int:
    n = max(1, used)
    if mode == "pow2":
        low = max(n, cap / 4) if fixed else n
        n = next(2 ** i for i in range(20) if 2 ** i >= low)
    return cap if mode == "off" else min(n, cap)


@pytest.mark.parametrize("mode", ["exact", "pow2"])
@pytest.mark.parametrize("fixed", [False, True])
def test_location_rows_hold_every_used_row_once_032_r19(mode, fixed):
    rng = np.random.default_rng(1)
    shapes: dict = {}
    for rows in (2, 32, 64):
        for n in range(1, 2 * rows + 9):
            cap = bc_cap(n, rows) if fixed else n
            for k in {0, 1, n // 7, n // 4, n // 3, n // 2, n}:
                used = np.zeros(n, bool)
                used[rng.permutation(n)[:k]] = True
                got = location_rows(used, cap, mode, fixed)
                size = cap if got is None else got.size
                assert size == _want(k, cap, mode, fixed), (n, cap, k)
                shapes.setdefault(cap, set()).add(size)
                if got is not None:
                    assert np.unique(got).size == got.size and got.min() >= 0 and got.max() < cap
                    assert set(np.flatnonzero(used)) <= set(got.tolist())
    assert location_rows(np.zeros(0, bool), 0, mode, fixed) is None and location_rows(np.ones(4, bool), 8, "off", fixed) is None
    if mode == "pow2" and fixed:
        assert max(len(v) for v in shapes.values()) == 3


def test_location_uses_reads_the_action_table_032_r19():
    net = kit.tiny_net()
    kind = net.table.target_kind.numpy()
    a = np.arange(-1, kind.size + 2)
    want = net.table.info(torch.from_numpy(a).clamp(0, kind.size - 1))["target_loc"].numpy()
    assert np.array_equal(location_uses(a.astype(np.int16), kind), want) and want.any() and not want.all()


def test_location_flag_follows_the_label_row_not_the_observation_row_041_r1_032_r19(data):
    from types import SimpleNamespace

    from uranium.model.stage2 import make_stage2_window
    from uranium.shard import trainfeed as tf

    rows = np.zeros((1, 6), tf.ROW)
    rows["flags"] = tf.ROW_VALID
    rows["item"] = 3
    rows["step"] = np.arange(10, 16)
    rows["bc_obs_step"] = [10, 11, 11, 13, 13, 15]
    rows["bc_weight"] = 1
    uses = np.array([[False, False, True, True, False, True]])
    sw = make_stage2_window(SimpleNamespace(), rows, np.ones((1, 6), bool), np.zeros((1, 6), np.int64), None, None, "cpu", uses)
    assert sw.bc_row.tolist() == [0, 1, 2, 3, 4, 5] and sw.bc_src.tolist() == [0, 1, 1, 3, 3, 5]
    assert sw.bc_loc.tolist() == uses[0].tolist() != uses[0][sw.bc_src.numpy()].tolist()
    tr = make(data)
    try:
        seen = 0
        while tr._window() is not None:
            sw = tr.last_sw
            want = tr.model.net.table.info(sw.labels.action[sw.bc_row])["target_loc"].numpy()
            assert np.array_equal(sw.bc_loc, want)
            seen += int(want.sum())
        assert seen > 0
    finally:
        tr.close()


def _place(tr, win, kind: str) -> None:
    sw, table = tr.last_sw, tr.model.net.table
    plain = table.uses_select == 0
    loc, other = (int((plain & (table.target_kind == k)).nonzero()[0]) for k in (2, 0)) if bool((plain & (table.target_kind == 2)).any()) else \
        (int((table.target_kind == 2).nonzero()[0]), int((plain & (table.target_kind == 0)).nonzero()[0]))
    action = sw.labels.action.clone()
    action[sw.bc_row] = torch.where(torch.from_numpy(KINDS[kind](sw.bc_n)), loc, other)
    sw.labels = dataclasses.replace(sw.labels, action=action)
    sw.bc_loc = location_uses(action[sw.bc_row].numpy(), tr.target_kind)
    assert sw.bc_loc.sum() == KINDS[kind](sw.bc_n).sum()
    real = win.obs_of

    def opened(a, b):
        o = real(a, b)
        return dataclasses.replace(o, type_mask=torch.ones_like(o.type_mask), loc_class_mask=torch.ones_like(o.loc_class_mask))

    win.obs_of = opened


def _spy(monkeypatch) -> list:
    sizes, real = [], LocationHead.forward

    def forward(self, ar, s8, skips):
        sizes.append(ar.shape[0])
        return real(self, ar, s8, skips)

    monkeypatch.setattr(LocationHead, "forward", forward)
    return sizes


@pytest.mark.parametrize("graph,mode", [("off", "exact"), ("off", "pow2"), ("manual", "pow2")])
@pytest.mark.parametrize("kind", list(KINDS))
def test_used_rows_keep_loss_and_grads_032_r19(data, monkeypatch, graph, mode, kind):
    monkeypatch.setenv("URANIUM_TRAIN_GRAPH", graph)
    sizes = _spy(monkeypatch)
    tr = make(data)
    try:
        win = tr._window()
        _place(tr, win, kind)
        sw, out = tr.last_sw, {}
        for m in ("off", mode):
            monkeypatch.setenv(LOC_ROWS, m)
            sw.segs.clear()
            sizes.clear()
            torch.manual_seed(3)
            loss, parts = _window_loss(tr, win, tr.weights, False)
            want = []
            for s0, s1 in sorted(sw.segs):
                a, b = np.searchsorted(sw.bc_col, [s0, s1], "left")
                n = int(b - a)
                cap = n if graph == "off" else bc_cap(n, sw.lanes * (s1 - s0))
                if cap:
                    want.append(_want(int(sw.bc_loc[a:b].sum()), cap, m, graph != "off"))
            assert sizes == want and want
            loss.backward()
            out[m] = float(loss.detach()), {f'{k}.{i}' if v.numel() > 1 else k: x for k, v in parts.items() for i, x in enumerate(v.detach().reshape(-1).tolist())}, _grads(tr.model), sum(sizes)
    finally:
        tr.close()
    a, b = out["off"], out[mode]
    assert b[3] < a[3] or kind in ("all", "most")
    assert b[0] == pytest.approx(a[0], rel=1e-6) and b[1] == pytest.approx(a[1], rel=1e-5, abs=1e-7)
    assert (a[1]["bc.target_loc"] > 0) is (kind != "none")
    assert a[2].keys() == b[2].keys() and any(k.startswith("net.heads.location.") for k in a[2])
    assert any(bool(v.any()) for k, v in b[2].items() if k.startswith("net.heads.location.")) is (kind != "none")
    zero = "net.heads.location.out.bias"
    top = max(float(v.abs().max()) for v in a[2].values())
    for g in (a[2], b[2]):
        assert float(g.pop(zero).abs().max()) <= 1e-6 * top
    floor = 1e-3 * top
    bad = {k: (float((b[2][k] - v).abs().max()), float(v.abs().max())) for k, v in a[2].items()
           if float((b[2][k] - v).abs().max()) > 1e-5 * max(float(v.abs().max()), floor)}
    assert not bad, bad


def test_filler_rows_add_no_gradient_and_a_repeated_row_would_032_r19():
    net = kit.tiny_net()
    b = 8
    o = kit.obs(net.cfg, b, 6, seed=7)
    o = dataclasses.replace(o, type_mask=torch.ones_like(o.type_mask), loc_class_mask=torch.ones_like(o.loc_class_mask))
    with torch.no_grad():
        lab = kit.labels_from(net.act(o, net.zero_state(b), 1.0, torch.Generator().manual_seed(7)).chosen)
    kind = net.table.target_kind
    action = torch.full_like(lab.action, int((kind == 0).nonzero()[0]))
    action[5] = int((kind == 2).nonzero()[0])
    lab = dataclasses.replace(lab, action=action)

    def grads(rows):
        net.zero_grad(set_to_none=True)
        out = net.forward_seq(o, lab, net.zero_state(b), 1, loc_rows=rows)
        out.heads["logp"][:, 4].sum().backward()
        return torch.cat([p.grad.reshape(-1) for p in net.heads.location.parameters()])

    used = location_uses(action.numpy(), kind.numpy())
    filled = location_rows(used, 16, "pow2", True)
    assert used.sum() == 1 and filled.size == 4 and filled[0] == 5
    base = grads(None)
    assert float(base.norm()) > 0
    tol = 1e-5 * float(base.abs().max())
    torch.testing.assert_close(grads(torch.from_numpy(filled)), base, rtol=0, atol=tol)
    torch.testing.assert_close(grads(torch.tensor([5, 5])), 2 * base, rtol=0, atol=2 * tol)


@pytest.mark.parametrize("graph,mode", [("off", "exact"), ("off", "pow2"), ("manual", "pow2")])
def test_resume_with_used_rows_032_ac25_032_r19_041_r40(data, tmp_path, monkeypatch, graph, mode):
    monkeypatch.setenv("URANIUM_TRAIN_GRAPH", graph)

    def run(first: str, then: str, cut: int | None):
        monkeypatch.setenv(LOC_ROWS, first)
        tr = make(data)
        try:
            run_out(tr, cut)
            assert (f"{LOC_ROWS}={first}" in tr.kernels) and tr.last_sw is not None
            if cut is None:
                return list(tr.counters["loss"]), digest(tr)
            d = tmp_path / f"{first}{then}{cut}"
            d.mkdir()
            tr.save(d)
        finally:
            tr.close()
        monkeypatch.setenv(LOC_ROWS, then)
        torch.manual_seed(123)
        tr = make(data)
        try:
            tr.load(d)
            assert tr.step == cut and not run_out(tr)
            return list(tr.counters["loss"]), digest(tr)
        finally:
            tr.close()

    off, on = run("off", "off", None), run(mode, mode, None)
    assert len(on[0]) >= 3 and on[0] == pytest.approx(off[0], rel=1e-4)
    assert run(mode, mode, 1) == on
    assert run("off", mode, 1)[0] == pytest.approx(off[0], rel=1e-4)
    assert run(mode, "off", 1)[0] == pytest.approx(off[0], rel=1e-4)


def test_exact_needs_the_segment_graph_off_032_r19(data, monkeypatch, tmp_path, capsys):
    from uranium import train2

    monkeypatch.setenv(LOC_ROWS, "exact")
    monkeypatch.setattr(train2, "load_config", lambda p: (train.TrainCfg(), None, None, None))
    monkeypatch.setattr(train2, "check_choices", lambda p: None)
    args = ["--run", "x", "--config", "c", "--init", str(tmp_path), "--backend", "cpu", "--provisional"]
    for graph in ("on", "manual"):
        monkeypatch.setenv("URANIUM_TRAIN_GRAPH", graph)
        with pytest.raises(ValueError, match="URANIUM_LOC_ROWS=exact needs URANIUM_TRAIN_GRAPH=off"):
            make(data)
        monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path))
        monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path))
        assert train2.main(args) == 2 and "URANIUM_LOC_ROWS=exact" in "".join(capsys.readouterr())
    monkeypatch.setenv(LOC_ROWS, "mult8")
    with pytest.raises(ValueError, match="mult8"):
        make(data)


@pytest.mark.parametrize("graph", ["off", "manual"])
def test_stage1_ignores_the_switch_and_records_it_off_032_r19_041_r15(monkeypatch, tmp_path_factory, graph):
    from test_shard_feed import _write_game

    d = tmp_path_factory.mktemp("s1") / "data"
    for g in range(1, 7):
        _write_game(d, g, crowd=True)
    monkeypatch.setenv("URANIUM_TRAIN_GRAPH", graph)
    got = {}
    for mode in (None, "exact", "pow2"):
        monkeypatch.delenv(LOC_ROWS, raising=False)
        if mode:
            monkeypatch.setenv(LOC_ROWS, mode)
        tr = stage1_kit.make(d)
        try:
            assert tr.train() and tr.train()
            meta = [s for s in tr.kernels if LOC_ROWS in s]
            assert meta == ([] if mode is None else [f"{LOC_ROWS}=off", f"requested:{LOC_ROWS}={mode}"])
            got[mode] = list(tr.counters["loss"]), digest(tr), [s for s in tr.kernels if LOC_ROWS not in s]
        finally:
            tr.close()
    assert got["exact"] == got[None] == got["pow2"]


def test_switch_is_off_by_default_in_both_stages_032_r19():
    from uranium import device

    for fill in (train.train_defaults, train.stage1_defaults, train.stage2_defaults):
        env: dict = {}
        fill(env)
        assert env and LOC_ROWS not in env
    assert all(LOC_ROWS not in v for v in device.IMPL_DEFAULTS.values())


def _gpu_run(data, monkeypatch, mode: str, until: int, lead=None, load=None, save=None, fp32: bool = True):
    from uranium.model import seggraph

    _switches(monkeypatch, False, fp32)
    monkeypatch.setenv(LOC_ROWS, mode)
    tr = _trainer(data, 2)
    try:
        if load is not None:
            tr.load(load)
        out = _follow(tr, until, lead)
        if save is not None:
            save.mkdir()
            tr.save(save)
        r = seggraph.current(tr.model)
        out["shapes"] = {}
        for e in r.entries.values():
            x = e.inputs()["extra"]
            cap = x["rows"].numel()
            out["shapes"].setdefault(cap, set()).add(cap if x["loc_rows"] is None else x["loc_rows"].numel())
        out["captures"] = r.captures, len(r.entries)
        return out
    finally:
        tr.close()


def _gpu_only() -> None:
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA training host check")


@pytest.mark.gpu
@pytest.mark.parametrize("fp32", [True, False])
def test_used_rows_in_segment_graphs_match_all_rows_gpu_032_r19(data, monkeypatch, fp32):
    from grad_close import assert_grads_close

    _gpu_only()
    off = _gpu_run(data, monkeypatch, "off", 4, fp32=fp32)
    got = _gpu_run(data, monkeypatch, "pow2", 4, lead=off, fp32=fp32)
    print(f"[loc rows] fp32 {fp32} shapes off {off['shapes']} pow2 {got['shapes']} captures {off['captures']} {got['captures']}")
    assert all(v == {k} for k, v in off["shapes"].items()) and any(min(v) < k for k, v in got["shapes"].items())
    assert all(len(v) <= 3 for v in got["shapes"].values())
    whole, each = (1e-5, 1e-4) if fp32 else (3e-2, 0.1)
    for a, b in zip(got["grads"], off["grads"], strict=True):
        assert_grads_close(a, b, whole, each)
    assert got["losses"] == pytest.approx(off["losses"], rel=1e-5 if fp32 else 2e-3)
    _assert_ends(got["ends"], off["ends"], whole, 1e-5 if fp32 else 2e-3)


@pytest.mark.gpu
def test_used_rows_in_segment_graphs_resume_gpu_032_ac25_041_r40(data, tmp_path, monkeypatch):
    _gpu_only()
    want = _gpu_run(data, monkeypatch, "pow2", 4)
    _gpu_run(data, monkeypatch, "pow2", 2, save=tmp_path / "ckpt")
    got = _gpu_run(data, monkeypatch, "pow2", 4, load=tmp_path / "ckpt")
    assert got["losses"] == pytest.approx(want["losses"][2:], rel=1e-6)
    back = _gpu_run(data, monkeypatch, "off", 4, load=tmp_path / "ckpt")
    assert back["losses"] == pytest.approx(want["losses"][2:], rel=1e-3)
