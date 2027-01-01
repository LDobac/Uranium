import json

import pytest

from uranium import cpp
from uranium import shard as sh
from uranium.shard import loader as ld

from shard_kit import perspective
from test_shard_format import _encode, _game

pytestmark = pytest.mark.cpp

ARENA = 4 << 20


def _write(folder, games):
    f = sh.BundleFolder(folder)
    want = {}
    for seed, steps in games:
        obs = _game(seed, steps)
        sha = bytes([seed]) * 32
        f.append(perspective(sha, steps=steps, bundles=_encode(obs)))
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


@pytest.mark.parametrize("how", ["missing", "unseen", "zero", "short_head", "cut_tail", "bad_last_crc"])
def test_catalog_refuses_index_not_read_whole_048_r8(tmp_path, monkeypatch, how):
    _write(tmp_path / "a", [(1, 40)])
    _write(tmp_path / "b", [(2, 40), (3, 7)])
    idx = tmp_path / "b" / sh.INDEX
    raw = idx.read_bytes()
    if how == "missing":
        idx.unlink()
    elif how == "unseen":
        real = type(idx).is_file
        monkeypatch.setattr(type(idx), "is_file", lambda self, **kw: self != idx and real(self, **kw))
        assert idx.stat().st_size == len(raw)
    else:
        idx.write_bytes({"zero": b"", "short_head": raw[:5], "cut_tail": raw[:-3], "bad_last_crc": raw[:-1] + bytes([raw[-1] ^ 1])}[how])
    with pytest.raises(sh.ShardError, match="index.bin missing, unreadable, empty or cut short") as e:
        ld.catalog([tmp_path / "a", tmp_path / "b"])
    assert str(tmp_path / "b") in str(e.value)


def test_catalog_accepts_empty_part_048_r8(tmp_path):
    want = _write(tmp_path / "a", [(1, 40), (2, 7)])
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / sh.INDEX).write_bytes(sh.index_header(sh.INDEX_VERSION))
    assert {it.key for it in ld.catalog([tmp_path / "a", tmp_path / "b"])} == set(want)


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


def test_bc_cutoff_frame_040_r21():
    assert ld.bc_cutoff_frame({"src": "botgen", "teacher": "terran_react", "bc_excluded": None}) == 11520
    assert ld.bc_cutoff_frame({"src": "botgen", "teacher": "terran_tp", "bc_excluded": None}) == 14400
    assert ld.bc_cutoff_frame({"src": "dagger_m3", "teacher": "terran_tp", "bc_excluded": None}) == 14400
    assert ld.bc_cutoff_frame({"src": "botgen", "teacher": "terran_tp", "bc_excluded": "teacher_v1_below_022_ac3"}) == 0
    assert ld.bc_cutoff_frame({"src": "dagger_m2", "teacher": "terran_react", "bc_excluded": "old_model_world_only"}) == 0
    for m in ({"src": "community", "teacher": ""}, {"src": "iron", "teacher": ""}, {"src": "branch", "teacher": None}):
        assert ld.bc_cutoff_frame(m) == 0
    for bad in ({"src": "botgen", "teacher": "terran_new"}, {"src": "iron", "teacher": "terran_tp"}):
        with pytest.raises(sh.ShardError):
            ld.bc_cutoff_frame(bad)


def test_branch_first_step_040_r5():
    assert ld.branch_first_step({"branch_frame": None}, 6) == 0
    assert ld.branch_first_step({}, 6) == 0
    for s in (6, 12):
        for f_t in range(3450, 3450 + 2 * s):
            k = ld.branch_first_step({"branch_frame": f_t}, s)
            assert ld.command_step(f_t + 2, s) == k
            assert all(ld.command_step(f, s) < k for f in range(1, s * k + 1))
            assert s * k <= f_t + 1
    assert ld.branch_first_step({"branch_frame": 3454}, 6) == 575
    assert ld.branch_first_step({"branch_frame": 3451}, 6) == 575
    assert ld.branch_first_step({"branch_frame": 3}, 6) == 0
    for bad in (1, "3451", 3451.0):
        with pytest.raises(sh.ShardError):
            ld.branch_first_step({"branch_frame": bad}, 6)


def test_branch_first_step_record_delay_048_r13():
    from uranium import proto
    from uranium.shard import relabel
    assert ld.record_delay_of(None) == ld.record_delay_of(6) == 2
    assert ld.record_delay_of(proto.PROTOCOL_VERSION) == relabel.RECORD_DELAY == 3
    with pytest.raises(sh.ShardError):
        ld.record_delay_of(5)
    for s in (6, 12):
        for f_t in range(3450, 3450 + 2 * s):
            for d in (2, 3):
                k = ld.branch_first_step({"branch_frame": f_t, "record_delay": d}, s)
                assert k == ld.command_step(f_t + d, s)
                assert all(ld.command_step(f, s) < k for f in range(1, s * k + 1))
                assert s * k <= f_t + d - 1
            assert ld.branch_first_step({"branch_frame": f_t, "record_delay": None}, s) == ld.branch_first_step({"branch_frame": f_t}, s)
    assert ld.branch_first_step({"branch_frame": 3452, "record_delay": 3}, 6) == 575
    assert ld.branch_first_step({"branch_frame": 3452}, 6) == 575
    assert ld.branch_first_step({"branch_frame": 3454, "record_delay": 3}, 6) == 576
    for bad in (1, 4, "3", 3.0):
        with pytest.raises(sh.ShardError):
            ld.branch_first_step({"branch_frame": 3451, "record_delay": bad}, 6)


def _write_last(folder, games):
    f = sh.BundleFolder(folder)
    want = {}
    for seed, steps, tail in games:
        obs = _game(seed, steps, tail)
        sha = bytes([seed]) * 32
        last = 1 + 6 * (steps - 1) + 2 * tail
        meta = [{"last_frame": last + 1, "observations": len(obs)}, {"last_frame": last + 1}, {"last_frame": last}][seed % 3]
        f.append(perspective(sha, steps=steps, bundles=_encode(obs), **{"observations": None, **meta}))
        want[(sha.hex(), 0)] = {sh.parse_obs(s)[0].frame: (s, o) for s, o in obs}
    f.close()
    return want


def _by_item(loader):
    got = {}
    for b in loader:
        for l in range(loader.lanes):
            for t in range(loader.steps):
                r = b.rows[l, t]
                if int(r["flags"]) & ld.ROW_VALID:
                    got.setdefault(loader.items[int(r["item"])].key, []).append((int(r["step"]), int(r["frame"]), b.obs(l, t, 0), b.obs(l, t, 1)))
        b.release()
    return got


def test_any_even_step_length_reads_same_shard_048_ac10(tmp_path):
    games = [(21, 300, 2), (22, 40, 1), (23, 7, 0), (24, 257, 2), (25, 1, 1), (26, 90, 0)]
    want = _write_last(tmp_path / "a", games)
    items = ld.catalog([tmp_path / "a"])
    assert cpp.load().ur_step_frames() == sh.step.STEP_FRAMES
    for s in (6, 8, 10, 12, 24):
        with ld.ShardLoader.create(items, 5, 3, 37, 32 << 20, depth=2, step_frames=s) as L:
            got = _by_item(L)
            assert L.state()["step_frames"] == s
        assert set(got) == set(want)
        for key, rows in got.items():
            frames = sorted(want[key])
            n = (frames[-1] - 1) // s + 1
            assert [(st, f) for st, f, _, _ in rows] == [(j, 1 + s * j) for j in range(n)], (s, key)
            assert all((a, b) == want[key][f] for _, f, a, b in rows)
    for f in (tmp_path / "a").glob("mid.zst"):
        f.unlink()
    with ld.ShardLoader.create(ld.catalog([tmp_path / "a"]), 5, 2, 50, 32 << 20, depth=1, step_frames=12) as L:
        assert sum(len(v) for v in _by_item(L).values()) == sum((6 * (n - 1)) // 12 + 1 for _, n, _ in games)
    with pytest.raises(sh.ShardError):
        ld.ShardLoader.create(ld.catalog([tmp_path / "a"]), 5, 2, 50, 32 << 20, depth=1, step_frames=8)
    with pytest.raises(ValueError):
        ld.ShardLoader.create(ld.catalog([tmp_path / "a"]), 5, 2, 50, 32 << 20, depth=1, step_frames=7)


def test_step_length_kept_on_resume_048_ac10(tmp_path):
    _write_last(tmp_path / "r", [(31, 120, 2), (32, 60, 1)])
    items = ld.catalog([tmp_path / "r"])
    with ld.ShardLoader.create(items, 2, 2, 16, ARENA, depth=1, step_frames=8) as L:
        full = [b.buffer[:b.used].tobytes() for b in _released(L)]
    with ld.ShardLoader.create(items, 2, 2, 16, ARENA, depth=1, step_frames=8) as L:
        L.next().release()
        state = json.loads(json.dumps(L.state()))
    with ld.ShardLoader.resume(items, state, ARENA, depth=1) as R:
        assert R.step_frames == 8 and [b.buffer[:b.used].tobytes() for b in _released(R)] == full[1:]
    with pytest.raises(sh.ShardError):
        ld.ShardLoader.resume(items, state, ARENA, depth=1, step_frames=6)


def _released(loader):
    for b in loader:
        yield b
        b.release()


def test_last_stored_frame_from_build_meta_048_r1():
    assert sh.last_stored_frame({"last_frame": 35606, "observations": 17803}) == 35605
    assert sh.last_stored_frame({"last_frame": 35605, "observations": 17803}) == 35605
    assert sh.last_stored_frame({"last_frame": 35606}) == 35605
    assert sh.last_stored_frame({"last_frame": 35605}) == 35605
    assert sh.last_stored_frame({}) is None
    n = (35605 - 1) // 6 + 1
    assert sh.train_steps(n, 8, sh.last_stored_frame({"last_frame": 35606, "observations": 17803})) == (35605 - 1) // 8 + 1


def test_catalog_shares_equal_strings_and_keeps_meta_060_r3(data):
    folders, _ = data
    items = ld.catalog(folders)
    assert len(items) == 6 and [json.dumps(it.meta) for it in items] == [json.dumps(sh.Reader(it.folder).meta(it.entry)) for it in items]
    seen = {}

    def walk(x):
        if type(x) is str:
            assert seen.setdefault(x, x) is x
        for v in [*x.keys(), *x.values()] if type(x) is dict else x if type(x) is list else ():
            walk(v)

    for it in items:
        walk(it.meta)


def test_game_cache_reads_games_without_a_second_index_060_r3(data, monkeypatch):
    from uranium.shard import wmtargets as wt

    folders, _ = data
    items = ld.catalog(folders)
    cache = wt.GameCache(None)
    try:
        with monkeypatch.context() as m:
            m.setattr(sh, "read_index", lambda folder: pytest.fail("index read again"))
            r = cache._reader(items[0].folder)
            assert r.entries == [] and cache._reader(items[0].folder) is r
        want = sh.Reader(items[0].folder)
        mine = [it for it in items if it.folder == items[0].folder]
        for it in mine:
            e = it.entry
            assert r.cmd(e) == want.cmd(e) and r.event(e) == want.event(e) and r.meta(e) == want.meta(e)
            assert [r.bundle(e, i) for i in range(len(e.bundles))] == [want.bundle(e, i) for i in range(len(e.bundles))]
        assert len(wt.RetryReader(items[0].folder).entries) == len(mine) == 3
    finally:
        cache.close()
