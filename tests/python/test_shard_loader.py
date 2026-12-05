import json

import pytest

from uranium import cpp
from uranium import shard as sh
from uranium.shard import loader as ld

from test_shard_format import _encode, _game

pytestmark = pytest.mark.cpp

ARENA = 4 << 20


def _write(folder, games):
    f = sh.BundleFolder(folder)
    want = {}
    for seed, steps in games:
        obs = _game(seed, steps)
        sha = bytes([seed]) * 32
        meta = {"src": "test", "rep_sha256": sha.hex()}
        f.append(sh.PerspectiveData(sha, 0, 1, steps, _encode(obs), b"", b"", meta))
        grid = [(s, o) for s, o in obs if sh.is_grid_frame(sh.parse_obs(s)[0].frame)]
        want[(sha.hex(), 0)] = grid
    return want


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("loader")
    want = _write(root / "a", [(1, 300), (2, 40), (3, 7)])
    want |= _write(root / "b", [(4, 513), (5, 1), (6, 90)])
    return [root / "a", root / "b"], want


def _drain(loader):
    out = []
    for b in loader:
        out.append((b.buffer[:b.used].tobytes(), b))
        rows = [[(int(r["item"]), int(r["step"]), int(r["frame"]), int(r["flags"])) for r in lane] for lane in b.rows]
        obs = [[(b.obs(l, t, 0), b.obs(l, t, 1)) for t in range(loader.steps)] for l in range(loader.lanes)]
        out[-1] = (out[-1][0], rows, obs, int(b.head["batch"]))
        b.release()
    return out


def test_decode_equals_build_input_lanes_in_order_041_r2_r32(data):
    folders, want = data
    items = ld.catalog(folders)
    with ld.ShardLoader.create(items, 7, 3, 50, ARENA, depth=2) as L:
        lane_of = ld.lanes_of([it.entry.n_steps for it in L.items], 3)
        batches = _drain(L)
    got = {it.key: [] for it in items}
    lane_seq = [[] for _ in range(3)]
    for _, rows, obs, _ in batches:
        for l in range(3):
            for t in range(50):
                item, step, frame, flags = rows[l][t]
                if not flags & ld.ROW_VALID:
                    assert (item, step, frame, flags) == (0, 0, 0, 0)
                    continue
                key = L.items[item].key
                assert lane_of[item] == l
                assert step == len(got[key])
                assert frame == 1 + 6 * step
                assert bool(flags & ld.ROW_START) == (step == 0)
                got[key].append(obs[l][t])
                if not lane_seq[l] or lane_seq[l][-1] != item:
                    lane_seq[l].append(item)
    assert got == want
    for seq in lane_seq:
        assert seq == sorted(seq)
    assert sorted(i for s in lane_seq for i in s) == list(range(len(items)))


def test_lane_assignment_takes_next_game_when_lane_frees_041_r2():
    assert ld.lanes_of([10, 3, 4, 1, 5], 2) == [0, 1, 1, 1, 1]
    assert ld.lanes_of([5, 5, 5], 3) == [0, 1, 2]
    assert ld.lanes_of([2, 2, 1, 1], 2) == [0, 1, 0, 1]


def test_same_seed_same_batches_bit_identical_041_r13(data):
    folders, _ = data
    runs = []
    for seed, order in ((11, folders), (11, folders[::-1]), (12, folders)):
        with ld.ShardLoader.create(ld.catalog(order), seed, 2, 64, ARENA, depth=1) as L:
            runs.append([b for b, *_ in _drain(L)])
    assert runs[0] == runs[1]
    assert runs[0] != runs[2]


def test_resume_from_saved_position_041_r40(data):
    folders, _ = data
    items = ld.catalog(folders)
    with ld.ShardLoader.create(items, 3, 2, 40, ARENA, depth=2) as L:
        full = [(b, h) for b, _, _, h in _drain(L)]
    for cut in (1, 5, len(full) - 1):
        with ld.ShardLoader.create(items, 3, 2, 40, ARENA, depth=2) as L:
            for _ in range(cut):
                b = L.next()
                b.release()
            state = json.loads(json.dumps(L.state()))
        assert state["pos"][0] == cut
        with ld.ShardLoader.resume(ld.catalog(folders[::-1]), state, ARENA, depth=3) as R:
            rest = [(b, h) for b, _, _, h in _drain(R)]
        assert rest == full[cut:]


@pytest.mark.parametrize("lanes", [1, 2])
def test_resume_when_game_ends_at_batch_end_041_r40(tmp_path, lanes):
    _write(tmp_path / "e", [(7, 200), (8, 200), (9, 400)])
    items = ld.catalog([tmp_path / "e"])
    with ld.ShardLoader.create(items, 1, lanes, 200, ARENA, depth=1) as L:
        full = [(b, h) for b, _, _, h in _drain(L)]
        steps = [it.entry.n_steps for it in L.items]
    per_lane = [[n for n, lane in zip(steps, ld.lanes_of(steps, lanes)) if lane == l] for l in range(lanes)]
    old_form = 0
    for cut in range(len(full) + 1):
        with ld.ShardLoader.create(items, 1, lanes, 200, ARENA, depth=1) as L:
            for _ in range(cut):
                L.next().release()
            state = json.loads(json.dumps(L.state()))
        with ld.ShardLoader.resume(items, state, ARENA, depth=2) as R:
            assert [(b, h) for b, _, _, h in _drain(R)] == full[cut:]
        raw = list(state["pos"])
        for l in range(lanes):
            c, s = raw[1 + 2 * l], raw[2 + 2 * l]
            if s == 0 and c > 0:
                raw[1 + 2 * l], raw[2 + 2 * l] = c - 1, per_lane[l][c - 1]
        if raw != state["pos"]:
            old_form += 1
            with ld.ShardLoader.resume(items, {**state, "pos": raw}, ARENA, depth=1) as R:
                assert [(b, h) for b, _, _, h in _drain(R)] == full[cut:]
    assert old_form > 0


def test_resume_refuses_other_data_041_r40(data, tmp_path):
    folders, _ = data
    with ld.ShardLoader.create(ld.catalog(folders), 3, 2, 40, ARENA) as L:
        state = L.state()
    with pytest.raises(sh.ShardError, match="not in the data"):
        ld.ShardLoader.resume(ld.catalog(folders[:1]), state, ARENA)
    state["fingerprint"] = "0" * 64
    with pytest.raises(sh.ShardError, match="fingerprint"):
        ld.ShardLoader.resume(ld.catalog(folders), state, ARENA)


def test_catalog_rejects_same_source_twice_041_r13(data):
    folders, _ = data
    with pytest.raises(sh.ShardError):
        ld.catalog([folders[0], folders[0]])


def test_arena_too_small_and_held_buffers_041_r16(data):
    folders, _ = data
    with ld.ShardLoader.create(ld.catalog(folders), 1, 2, 64, 1024, depth=1) as L:
        with pytest.raises(cpp.NativeError, match="arena"):
            L.next()
    with ld.ShardLoader.create(ld.catalog(folders), 1, 2, 8, ARENA, depth=1) as L:
        a, b = L.next(), L.next()
        with pytest.raises(cpp.NativeError, match="held"):
            L.next()
        a.release()
        b.release()
        assert L.next() is not None


def test_batch_layout_matches_cpp_041_r16():
    for lanes, steps in ((1, 1), (4, 1024), (3, 50)):
        n = ld.HEAD.itemsize + ld.ROW.itemsize * lanes * steps
        assert ld.arena_offset(lanes, steps) == (n + 63) // 64 * 64
    assert ld.HEAD.itemsize == 32 and ld.ROW.itemsize == 48


def test_prefetch_depth_env_041_r16(monkeypatch):
    monkeypatch.delenv(ld.PREFETCH_KEY, raising=False)
    assert ld.prefetch_depth() == 2
    monkeypatch.setenv(ld.PREFETCH_KEY, "4")
    assert ld.prefetch_depth() == 4
    monkeypatch.setenv(ld.PREFETCH_KEY, "0")
    with pytest.raises(ValueError):
        ld.prefetch_depth()


@pytest.mark.gpu
def test_pinned_buffer_one_h2d_matches_cpu_041_r16(data):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA or ROCm device")
    folders, _ = data
    items = ld.catalog(folders)
    with ld.ShardLoader.create(items, 5, 2, 64, ARENA, depth=1) as L:
        cpu = [b for b, *_ in _drain(L)]
    with ld.ShardLoader.create(items, 5, 2, 64, ARENA, depth=1, pinned=True) as L:
        assert all(t.is_pinned() for t in L._bufs.tensors)
        gpu = []
        for b in L:
            d = b.to("cuda")
            b.release()
            gpu.append(d.cpu().numpy().tobytes())
    assert gpu == cpu


def test_bc_excluded_reasons_040_r30():
    assert ld.bc_excluded({"bc_apm_low": False, "bc_short": False}) == ()
    assert ld.bc_excluded({"bc_apm_low": False, "bc_short": False, "bc_excluded": None}) == ()
    assert ld.bc_excluded({"bc_apm_low": True, "bc_short": True, "bc_excluded": "teacher_v1_below_022_ac3"}) == (
        "apm_low", "short", "teacher_v1_below_022_ac3")
    for bad in ("", 1, True):
        with pytest.raises(sh.ShardError):
            ld.bc_excluded({"bc_excluded": bad})
