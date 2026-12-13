import hashlib

import numpy as np
import pytest

from test_shard_feed import ARENA, _write_game, teacher_blob, teacher_busy_raws, teacher_raws
from uranium import feat, label
from uranium import shard as sh
from uranium.shard import feed, split, trainfeed
from uranium.shard import loader as ld
from uranium.shard.trainfeed import Options, TrainFeed

pytestmark = pytest.mark.cpp


def _obs_bytes(o: feat.Obs) -> bytes:
    return b"".join(np.ascontiguousarray(getattr(o, n)).tobytes() for n in feat.OBS_ARRAYS)


def _chunk_obs(arrays: dict, r: int) -> bytes:
    return b"".join(np.ascontiguousarray(arrays[n][r]).tobytes() for n in feat.OBS_ARRAYS)


def _reference(items, s, lanes=2, steps=4, bc_obs=None, **kw):
    fd = feed.BatchFeed(opt=feed.Options(step_frames=s, enemy=True, privileged=True, **kw))
    out = {}
    with ld.ShardLoader.create(items, 5, lanes, steps, ARENA, depth=1, step_frames=s) as L:
        for b in L:
            for _, _, r in fd.rows(b):
                out[(r.item.key, r.step)] = (_obs_bytes(r.obs), r.label.tobytes(), _obs_bytes(r.enemy), r.privileged.tobytes(), r.obs_step,
                                             r.bc_weight, r.train, bool(r.bc_excluded), r.bc_label.tobytes(), r.bc_obs_step)
                if bc_obs is not None:
                    bc_obs[(r.item.key, r.step)] = _obs_bytes(r.bc_label_obs)
            b.release()
    fd.close()
    return out


def _rows(tf: TrainFeed, stop: int | None = None) -> tuple[list, dict | None]:
    out, n, st = [], 0, None
    for c in tf:
        priv_n = tf.dims["privileged"]
        for lane in range(tf.lanes):
            for t in range(tf.steps):
                row = c.rows[lane, t]
                r = lane * tf.steps + t
                if not int(row["flags"]) & trainfeed.ROW_VALID:
                    empty = np.zeros((), trainfeed.ROW)
                    empty["static_slot"] = trainfeed.NO_STATIC
                    assert row.tobytes() == empty.tobytes()
                    continue
                it = tf.items[int(row["item"])]
                out.append(((it.key, int(row["step"])), (_chunk_obs(c.self_obs, r), c.label[lane, t].tobytes(), _chunk_obs(c.enemy_obs, r),
                                                          c.privileged[r][:priv_n].tobytes(), int(row["obs_step"]), int(row["bc_weight"]),
                                                          bool(int(row["flags"]) & trainfeed.ROW_TRAIN),
                                                          bool(int(row["flags"]) & (trainfeed.ROW_BC_EXCLUDED | trainfeed.ROW_INVALID_RATIO)),
                                                          c.bc_label[lane, t].tobytes(), int(row["bc_obs_step"])),
                            int(row["flags"]), int(row["loss_mask"]), int(row["frame"])))
        c.release()
        n += 1
        if stop is not None and n == stop:
            st = tf.state()
            break
    return out, st


SOURCES = trainfeed.SOURCE_TABLE + ("test",)


def _opt(s=6, **kw):
    kw.setdefault("sources", SOURCES)
    kw.setdefault("unknown_ratio", 0.0)
    kw.setdefault("compact", False)
    kw.setdefault("enemy", not kw["compact"])
    return Options(step_frames=s, privileged=True, **kw)


@pytest.mark.parametrize("s", [6, 12, 8])
@pytest.mark.parametrize("threads", [0, 2])
def test_train_feed_equals_python_rows_048_r10_032_r19(tmp_path, s, threads):
    for g in (1, 2, 3):
        _write_game(tmp_path / "f", g, crowd=True)
    _write_game(tmp_path / "f", 4, sel=(999,))
    _write_game(tmp_path / "f", 5, crowd=True, teacher_col=teacher_blob(teacher_raws()))
    _write_game(tmp_path / "f", 6, teacher_col=teacher_blob(teacher_raws(sel=(999,))))
    _write_game(tmp_path / "f", 7, sel=(999,), teacher_col=teacher_blob(teacher_raws()))
    _write_game(tmp_path / "f", 8, crowd=True, teacher_col=teacher_blob(teacher_busy_raws(), repeats=(19,)))
    items = ld.catalog([tmp_path / "f"])
    bc_obs = {}
    want = _reference(items, s, bc_obs=bc_obs)
    with TrainFeed.create(items, 2, 8, seed=5, opt=_opt(s, prepass_threads=threads)) as tf:
        got, _ = _rows(tf)
    assert len(got) == len(want) == sum(it.steps(s) for it in items)
    obs_at = {key: vals[0] for key, vals, *_ in got}
    for key, vals, flags, _, frame in got:
        assert vals == want[key], key
        assert frame == 1 + s * key[1]
        assert bool(flags & trainfeed.ROW_START) == (key[1] == 0)
        assert (vals[8] != vals[1]) <= (key[0] in {items[i].key for i in (4, 5, 6, 7)})
        assert obs_at[(key[0], vals[9])] == bc_obs[key], key
    assert any(vals[9] != key[1] for key, vals, *_ in got)
    busy = [(key[1], vals) for key, vals, *_ in got if key[0] == items[7].key]
    assert sum(v[9] != st for st, v in busy) >= 2 and any(v[9] != st and obs_at[(items[7].key, v[9])] != v[0] for st, v in busy)
    bad = {k[0] for k, v, *_ in got if v[7]}
    assert bad == {items[3].key, items[5].key}


def test_train_feed_resume_equals_unbroken_032_r19_k277(tmp_path):
    for g in (1, 2, 3):
        _write_game(tmp_path / "f", g, crowd=True)
    items = ld.catalog([tmp_path / "f"])
    with TrainFeed.create(items, 2, 4, seed=9, opt=_opt()) as tf:
        full, _ = _rows(tf)
    for stop in (1, 2, 3):
        with TrainFeed.create(items, 2, 4, seed=9, opt=_opt()) as tf:
            head, st = _rows(tf, stop=stop)
        with TrainFeed.resume(items, st, opt=_opt()) as tf:
            tail, _ = _rows(tf)
        assert head + tail == full
    with pytest.raises(sh.ShardError, match="fingerprint"):
        TrainFeed.resume(items[:2], st, opt=_opt())
    with pytest.raises(sh.ShardError, match="step length"):
        TrainFeed.resume(items, st, opt=_opt(12))


def test_train_feed_order_by_seed_and_epoch(tmp_path):
    for g in range(1, 7):
        _write_game(tmp_path / "f", g)
    items = ld.catalog([tmp_path / "f"])
    a = [it.key for it in trainfeed.order(items, 1, 0)]
    assert a == [it.key for it in trainfeed.order(list(reversed(items)), 1, 0)]
    assert a != [it.key for it in trainfeed.order(items, 1, 1)] or a != [it.key for it in trainfeed.order(items, 2, 0)]
    with TrainFeed.fixed(items, 1, 4, opt=_opt()) as tf:
        got, _ = _rows(tf)
    seen = []
    for (key, _), *_ in got:
        if not seen or seen[-1] != key:
            seen.append(key)
    assert seen == [it.key for it in items]


def test_known_invalid_skips_prepass_and_is_returned_040_r30(tmp_path):
    _write_game(tmp_path / "f", 1)
    _write_game(tmp_path / "f", 2, sel=(999,))
    items = ld.catalog([tmp_path / "f"])
    with TrainFeed.create(items, 1, 4, seed=1, opt=_opt()) as tf:
        first, _ = _rows(tf)
        known = tf.known_invalid()
        st = tf.stats()
    assert known == {items[0].key: False, items[1].key: True}
    assert st["prepass_items"] == 2
    with TrainFeed.create(items, 1, 4, seed=1, opt=_opt(known_invalid=known)) as tf:
        again, _ = _rows(tf)
        assert tf.stats()["prepass_items"] == 0
    assert again == first
    with TrainFeed.create(items, 1, 4, seed=1, opt=_opt(prepass=False, validity_unchecked=True)) as tf:
        off, _ = _rows(tf)
    assert not any(f & trainfeed.ROW_INVALID_RATIO for *_, f, _, _ in off)


def test_loss_mask_by_source_k151_k158_k233():
    base = {"src": "stardata", "bc_excluded": None, "end_reason": "natural"}
    m = trainfeed.loss_mask
    assert m(base) == trainfeed.LOSS_WORLD | trainfeed.LOSS_BC | trainfeed.LOSS_ACTION_EFFECT | trainfeed.LOSS_OUTCOME
    assert not m(dict(base, src="iron", bc_excluded="iron_world_only")) & (trainfeed.LOSS_ACTION_EFFECT | trainfeed.LOSS_BC)
    old = m(dict(base, src="self", bc_excluded="old_model_world_only"))
    assert old & trainfeed.LOSS_ACTION_EFFECT and not old & trainfeed.LOSS_BC
    for end in ("unknown", "time_limit"):
        assert not m(dict(base, end_reason=end)) & trainfeed.LOSS_OUTCOME
    assert m(dict(base, end_reason="surrender")) & trainfeed.LOSS_OUTCOME
    assert not m(dict(base, bc_apm_low=True)) & trainfeed.LOSS_BC


def test_loss_mask_and_source_reach_rows(tmp_path):
    trunk = hashlib.sha256(b"trunk").hexdigest()
    _write_game(tmp_path / "f", 1, src="iron", bc_excluded="iron_world_only", end_reason="time_limit")
    _write_game(tmp_path / "f", 2, src="branch", trunk=trunk, branch_frame=20, end_reason="natural")
    items = ld.catalog([tmp_path / "f"])
    with TrainFeed.create(items, 2, 4, seed=3, opt=_opt()) as tf:
        assert tf.sources == SOURCES
        rows = []
        for c in tf:
            v = c.rows[c.rows["flags"] & trainfeed.ROW_VALID != 0]
            rows += [(tf.items[int(r["item"])].meta["src"], int(r["source"]), int(r["loss_mask"]), int(r["step"]), int(r["flags"]), int(r["bc_weight"]))
                     for r in v]
            c.release()
    first = ld.branch_first_step({"branch_frame": 20}, 6)
    for src, code, mask, step, flags, w in rows:
        assert code == tf.sources.index(src) and mask == trainfeed.loss_mask(next(it.meta for it in items if it.meta["src"] == src))
        if src == "iron":
            assert flags & trainfeed.ROW_BC_EXCLUDED and w == 0
        else:
            assert bool(flags & trainfeed.ROW_TRAIN) == (step >= first)


def test_split_shares_and_half_round_feed_k234_k321(tmp_path):
    for g in (1, 2, 3, 4, 59, 61):
        _write_game(tmp_path / "f", g)
    items = ld.catalog([tmp_path / "f"])
    val = sorted(split.unit_of(it.meta) for it in items if split.share(it.meta, split.SplitRules()) == split.VAL)
    parts = split.select(items, split.SplitRules(seed=1, half_round=frozenset(val[:2])))
    assert [len(parts[k]) for k in (split.TRAIN, split.VAL, split.TEST, split.HALF_ROUND)] == [2, 3, 1, 2]
    with TrainFeed.fixed(parts[split.HALF_ROUND], 1, 8, opt=_opt()) as tf:
        got, _ = _rows(tf)
    assert {k[0] for (k, *_ ) in got} == {it.key for it in parts[split.HALF_ROUND]}
    with TrainFeed.create(parts[split.TRAIN], 2, 8, seed=1, opt=_opt()) as tf:
        got, _ = _rows(tf)
    assert {k[0] for (k, *_ ) in got} == {it.key for it in parts[split.TRAIN]}


def test_chunk_layout_and_torch_views(tmp_path):
    torch = pytest.importorskip("torch")
    _write_game(tmp_path / "f", 1)
    items = ld.catalog([tmp_path / "f"])
    with TrainFeed.create(items, 1, 8, seed=1, opt=_opt()) as tf:
        lay = tf.layout
        assert all(f.offset % 64 == 0 for f in lay.fields.values())
        c = tf.next()
        t = c.to("cpu")
        assert t["self.spatial"].shape == (1, 8, feat.SPATIAL, feat.MAP, feat.MAP) and t["self.spatial"].dtype == torch.float32
        assert np.array_equal(t["self.scalar"][0].numpy(), c.self_obs["scalar"].reshape(1, 8, -1)[0])
        c.release()
    assert trainfeed.layout_mismatches() == []


def test_bad_config_rejected(tmp_path):
    _write_game(tmp_path / "f", 1)
    items = ld.catalog([tmp_path / "f"])
    with pytest.raises(Exception, match="steps x"):
        TrainFeed.create(items, 1, 2, seed=1, opt=_opt(buffers=2))


def test_prepass_failure_reaches_the_consumer(tmp_path):
    import threading
    import time

    for g in (1, 2):
        _write_game(tmp_path / "f", g)
    _write_game(tmp_path / "f", 3, teacher_col=teacher_blob(teacher_raws(frames=(20, 8))))
    items = ld.catalog([tmp_path / "f"])
    tf = TrainFeed.fixed(items, 1, 4, opt=_opt(prepass_threads=1, ahead=2, buffers=3))
    out = []

    def consume():
        try:
            c = tf.next()
            time.sleep(1.0)
            c.release()
            while (x := tf.next()) is not None:
                out.append(x.chunk)
                x.release()
            out.append("end")
        except Exception as e:
            out.append(e)

    t = threading.Thread(target=consume, daemon=True)
    t.start()
    t.join(60)
    assert not t.is_alive(), "next() hangs after a prepass failure"
    assert isinstance(out[-1], Exception) and "teacher label steps" in str(out[-1])
    tf.close()


def _flags(tf):
    out = []
    for c in tf:
        for r in c.rows[c.rows["flags"] & trainfeed.ROW_VALID != 0]:
            out.append((tf.items[int(r["item"])].meta["src"], int(r["item"]), int(r["step"]), bool(r["flags"] & trainfeed.ROW_ACTION_UNKNOWN),
                        int(r["last_action_unknown"])))
        c.release()
    return out


def test_unknown_action_iron_and_ratio_047_r19_k253_k292(tmp_path):
    _write_game(tmp_path / "f", 1, src="iron", bc_excluded="iron_world_only")
    for g in (2, 3, 4):
        _write_game(tmp_path / "f", g, crowd=True)
    items = ld.catalog([tmp_path / "f"])
    with TrainFeed.fixed(items, 1, 8, opt=_opt(unknown_ratio=0.5)) as tf:
        a = _flags(tf)
    with TrainFeed.fixed(items, 1, 8, opt=_opt(unknown_ratio=0.5)) as tf:
        assert _flags(tf) == a
    with TrainFeed.fixed(items, 1, 8, opt=_opt(unknown_ratio=0.5, unknown_seed=1)) as tf:
        b = _flags(tf)
    with TrainFeed.fixed(items, 1, 8, opt=_opt(unknown_ratio=0.0)) as tf:
        z = _flags(tf)
    assert all(x[3] for x in a if x[0] == "iron") and all(x[3] for x in z if x[0] == "iron")
    others = [x[3] for x in a if x[0] != "iron"]
    assert 0.2 < sum(others) / len(others) < 0.8
    assert [x[3] for x in a] != [x[3] for x in b]
    assert not any(x[3] for x in z if x[0] != "iron")
    for rows in (a, b, z):
        by = {(x[1], x[2]): x for x in rows}
        for (item, step), x in by.items():
            if step:
                assert x[4] == int(by[(item, step - 1)][3]), (item, step)
    with pytest.raises(ValueError):
        TrainFeed.fixed(items, 1, 8, opt=_opt(unknown_unit="game"))


def test_source_table_fixed_across_feeds_and_unknown_source_rejected(tmp_path):
    _write_game(tmp_path / "f", 1, src="iron")
    _write_game(tmp_path / "f", 2, src="stardata")
    _write_game(tmp_path / "g", 3, src="stardata")
    a = ld.catalog([tmp_path / "f"])
    b = ld.catalog([tmp_path / "g"])
    codes = []
    for items in (a, b):
        with TrainFeed.fixed(items, 1, 8, opt=_opt(sources=trainfeed.SOURCE_TABLE)) as tf:
            for c in tf:
                codes += [(tf.items[int(r["item"])].meta["src"], int(r["source"])) for r in c.rows[c.rows["flags"] & trainfeed.ROW_VALID != 0]]
                c.release()
    assert set(codes) == {("iron", trainfeed.SOURCE_TABLE.index("iron")), ("stardata", trainfeed.SOURCE_TABLE.index("stardata"))}
    _write_game(tmp_path / "h", 4)
    with pytest.raises(sh.ShardError, match="source table"):
        TrainFeed.fixed(ld.catalog([tmp_path / "h"]), 1, 8, opt=_opt(sources=trainfeed.SOURCE_TABLE))


def test_prepass_off_needs_known_validity_040_r30(tmp_path):
    _write_game(tmp_path / "f", 1)
    items = ld.catalog([tmp_path / "f"])
    with pytest.raises(sh.ShardError, match="prepass off"):
        TrainFeed.fixed(items, 1, 8, opt=_opt(prepass=False))
    with TrainFeed.fixed(items, 1, 8, opt=_opt(prepass=False, known_invalid={items[0].key: False})) as tf:
        assert tf.next() is not None


def test_feed_saved_at_epoch_end_resumes_to_end_k277(tmp_path):
    for g in (1, 2, 3):
        _write_game(tmp_path / "f", g)
    items = ld.catalog([tmp_path / "f"])
    states = []
    with TrainFeed.create(items, 2, 4, seed=4, opt=_opt()) as tf:
        for c in tf:
            c.release()
            states.append(tf.state())
    last = states[-1]
    assert all(last["pos"][1 + 2 * l] >= 1 for l in range(2))
    with TrainFeed.resume(items, last, opt=_opt()) as tf:
        assert tf.next() is None
        assert tf.state()["pos"] == last["pos"]


def test_to_selected_fields_and_unsigned_ids(tmp_path):
    torch = pytest.importorskip("torch")
    _write_game(tmp_path / "f", 1)
    items = ld.catalog([tmp_path / "f"])
    with TrainFeed.fixed(items, 1, 8, opt=_opt()) as tf:
        c = tf.next()
        t = c.to("cpu", names=("self.scalar", "self.entity_id"))
        assert set(t) == {"self.scalar", "self.entity_id"} and t["self.entity_id"].dtype == torch.uint32
        assert np.array_equal(t["self.entity_id"].view(torch.int32).numpy().view(np.uint32).reshape(8, -1), c.self_obs["entity_id"])
        with pytest.raises(KeyError):
            c.to("cpu", names=("rows",))
        c.release()


def _compact_pairs(items, lanes, steps, s=6, **kw):
    torch = pytest.importorskip("torch")
    with TrainFeed.create(items, lanes, steps, seed=3, opt=_opt(s, **kw)) as tf, \
            TrainFeed.create(items, lanes, steps, seed=3, opt=_opt(s, compact=True, **kw)) as tc:
        for a, b in zip(tf, tc):
            ta, tb = a.to("cpu"), b.to("cpu")
            yield a, b, ta, tb, trainfeed.expand(tb), torch
            a.release()
            b.release()
        assert tf.next() is None and tc.next() is None


def test_compact_rows_expand_to_cpp_f32_bit_equal_k455(tmp_path):
    for g in (1, 2, 3, 5, 6):
        _write_game(tmp_path / "f", g, crowd=True)
    _write_game(tmp_path / "f", 4, sel=(999,))
    items = ld.catalog([tmp_path / "f"])
    slots = 0
    for a, b, ta, tb, ex, torch in _compact_pairs(items, 3, 8, enemy=False):
        assert ex["spatial"].dtype == torch.float32 and ex["spatial"].numpy().tobytes() == ta["self.spatial"].numpy().tobytes()
        assert ex["loc_class_mask"].numpy().tobytes() == ta["self.loc_class_mask"].numpy().tobytes()
        for k, v in tb.items():
            if k in ta:
                assert v.numpy().tobytes() == ta[k].numpy().tobytes(), k
        assert a.label.tobytes() == b.label.tobytes()
        ra, rb = a.rows.copy(), b.rows.copy()
        valid = rb["flags"] & trainfeed.ROW_VALID != 0
        assert np.all(rb["static_slot"][~valid] == trainfeed.NO_STATIC) and np.all(rb["static_slot"][valid] < b.head["n_static"])
        ra["static_slot"] = rb["static_slot"] = 0
        assert ra.tobytes() == rb.tobytes()
        assert b.head["n_static"] == len({(lane, int(r["item"])) for lane in range(3) for r in b.rows[lane] if r["flags"] & trainfeed.ROW_VALID})
        slots += int(b.head["n_static"])
        assert int(tb["self.map_count"].max()) >= 1
    assert slots > 3


def test_compact_rejects_enemy_view_and_resumes_k455_k277(tmp_path):
    for g in (1, 2, 3):
        _write_game(tmp_path / "f", g, crowd=True)
    items = ld.catalog([tmp_path / "f"])
    with pytest.raises(ValueError, match="enemy"):
        TrainFeed.create(items, 2, 4, seed=9, opt=_opt(compact=True, enemy=True))

    def rows(tf, stop=None):
        out, n, st = [], 0, None
        for c in tf:
            out.append(bytes(c.buffer[:tf.layout.of("static").offset + tf.layout.of("static").row_bytes * int(c.head["n_static"])]))
            c.release()
            n += 1
            if stop == n:
                st = tf.state()
                break
        return out, st

    with TrainFeed.create(items, 2, 4, seed=9, opt=_opt(compact=True)) as tf:
        full, _ = rows(tf)
    for stop in (1, 3):
        with TrainFeed.create(items, 2, 4, seed=9, opt=_opt(compact=True)) as tf:
            head, st = rows(tf, stop)
        with TrainFeed.resume(items, st, opt=_opt(compact=True)) as tf:
            tail, _ = rows(tf)
        assert [h[64:] for h in head + tail] == [f[64:] for f in full]


def test_compact_expand_on_gpu_equals_cpu_k455(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    for g in (1, 2):
        _write_game(tmp_path / "f", g, crowd=True)
    items = ld.catalog([tmp_path / "f"])
    with TrainFeed.fixed(items, 2, 8, opt=_opt(compact=True, pinned=True)) as tf:
        for c in tf:
            cpu = trainfeed.expand(c.to("cpu"))
            gpu = trainfeed.expand(c.to("cuda"))
            torch.cuda.synchronize()
            for k in cpu:
                assert gpu[k].cpu().numpy().tobytes() == cpu[k].numpy().tobytes(), k
            c.release()


test_compact_expand_on_gpu_equals_cpu_k455 = pytest.mark.gpu(test_compact_expand_on_gpu_equals_cpu_k455)


def test_input_bytes_table_k455():
    with feat.Features() as fe:
        dims = dict(fe.dims)
    full = sum(trainfeed.input_bytes(dims, 4, 16, 0, compact=False).values())
    small = trainfeed.input_bytes(dims, 4, 16, 8)
    assert "self.spatial" not in small and small["static"] == 8 * trainfeed.STATIC_CHANNELS * trainfeed.PLANE_BYTES
    assert sum(small.values()) * 3 < full


def _used(tf):
    out = []
    st = tf.layout.of("static")
    for c in tf:
        out.append(bytes(c.buffer[:st.offset + st.row_bytes * int(c.head["n_static"])]))
        c.release()
    return out


def test_read_retry_reopens_missing_file_k450(tmp_path, monkeypatch):
    import threading
    import time
    from pathlib import Path

    for g in (1, 2):
        _write_game(tmp_path / "f", g)
    for g in (3, 4):
        _write_game(tmp_path / "g", g)
    items = ld.catalog([tmp_path / "f", tmp_path / "g"])
    with TrainFeed.fixed(items, 1, 8, opt=_opt(compact=True)) as tf:
        want = _used(tf)
    grid = tmp_path / "g" / sh.GRID
    away = grid.with_name("away")
    real = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: True if p == grid else real(p))
    grid.rename(away)
    threading.Timer(1.0, lambda: away.rename(grid)).start()
    with TrainFeed.fixed(items, 1, 8, opt=_opt(compact=True, retry_ms=100, read_tries=30)) as tf:
        got = _used(tf)
        assert tf.stats()["read_retries"] >= 1
    assert got == want
    time.sleep(0.1)
    grid.rename(away)
    try:
        with TrainFeed.fixed(items, 1, 8, opt=_opt(compact=True, retry_ms=10, read_tries=3)) as tf:
            with pytest.raises(Exception, match="3 tries"):
                for c in tf:
                    c.release()
    finally:
        away.rename(grid)


OVER_FILE_LIMIT = 600


def _many_folders(tmp_path, n=OVER_FILE_LIMIT):
    folders = [tmp_path / f"p{g:03d}" for g in range(n)]
    for g, f in enumerate(folders):
        _write_game(f, 1 + g % 3, key=b"fd" + g.to_bytes(4, "little"))
    items = ld.catalog(folders)
    assert len(items) == n
    return items


FEED_KEEP_FILES = 2
LOADER_MAX_OPEN = 64


def test_feed_open_files_bounded_past_os_limit_048_r9(tmp_path):
    items = _many_folders(tmp_path)
    lanes, threads, rows = 2, 2, 0
    with TrainFeed.fixed(items, lanes, 8, opt=_opt(8, compact=True, prepass_threads=threads, retry_ms=1, read_tries=2)) as tf:
        for c in tf:
            rows += c.valid_rows
            c.release()
        assert tf.stats()["read_retries"] == 0
        now, peak = tf.open_files()
    assert rows == sum(it.steps(8) for it in items)
    assert 1 <= peak <= FEED_KEEP_FILES * (lanes + threads)
    assert now <= peak


@pytest.mark.parametrize("lanes", [2, 40])
def test_loader_open_files_bounded_past_os_limit_048_r9(tmp_path, lanes):
    items = _many_folders(tmp_path)
    rows = 0
    with ld.ShardLoader.create(items, 5, lanes, 8, ARENA, depth=1, step_frames=8) as L:
        for b in L:
            rows += int(b.head["valid_rows"])
            b.release()
        now, peak = L.open_files()
    assert rows == sum(it.steps(8) for it in items)
    assert 1 <= peak <= min(2 * lanes + 2, LOADER_MAX_OPEN)
    assert now <= peak


def test_unknown_ratio_train_only_by_default_k454(tmp_path):
    for g in (1, 2):
        _write_game(tmp_path / "f", g)
    items = ld.catalog([tmp_path / "f"])
    o = _opt(compact=True, unknown_ratio=None)
    with TrainFeed.create(items, 1, 8, seed=1, opt=o) as tf:
        assert tf.unknown_ratio == trainfeed.UNKNOWN_RATIO == 0.10
        tf.next().release()
        st = tf.state()
    with TrainFeed.fixed(items, 1, 8, opt=o) as tf:
        assert tf.unknown_ratio == trainfeed.MEASURE_UNKNOWN_RATIO == 0.0
    with TrainFeed.resume(items, st, opt=o) as tf:
        assert tf.unknown_ratio == 0.10
    with pytest.raises(sh.ShardError, match="unknown action ratio"):
        TrainFeed.resume(items, st, opt=_opt(compact=True, unknown_ratio=0.2))


def test_source_table_file_k453(tmp_path):
    assert trainfeed.load_sources() == trainfeed.SOURCE_TABLE and len(trainfeed.SOURCE_TABLE) == 13
    assert trainfeed.SOURCE_TABLE.index("iron") == 8 and trainfeed.SOURCE_TABLE[0] == "botgen"
    bad = tmp_path / "s.toml"
    bad.write_text("[sources]\na = 0\nb = 2\n")
    with pytest.raises(ValueError, match="gaps"):
        trainfeed.load_sources(bad)


def test_time_limit_masks_world_result_and_critic_k452_k457():
    m = trainfeed.loss_mask
    base = {"src": "botgen", "bc_excluded": None}
    assert trainfeed.LOSS_RESULT == trainfeed.LOSS_CRITIC == trainfeed.LOSS_OUTCOME
    t = m(dict(base, end_reason="time_limit"))
    assert t & trainfeed.LOSS_WORLD and not t & trainfeed.LOSS_CRITIC and not t & trainfeed.LOSS_RESULT
    for end in ("natural", "surrender"):
        assert m(dict(base, end_reason=end)) & trainfeed.LOSS_CRITIC


def test_read_tries_first_plus_eight_retries_k459():
    assert trainfeed.READ_RETRIES == 8
    assert trainfeed.READ_TRIES == 9
    assert trainfeed.RETRY_MS == 500
    assert trainfeed.Options().read_tries == 9


def test_expand_channel_index_cached_k459():
    torch = pytest.importorskip("torch")
    dev = torch.device("cpu")
    a = trainfeed._channel_index("bit_channels", dev)
    assert trainfeed._channel_index("bit_channels", dev) is a
    assert a.dtype == torch.int64
    assert a.tolist() == trainfeed.map_spec()["bit_channels"].astype("int64").tolist()


def _obs_of(arrays: dict, r: int, row, dims: dict, spatial=None, loc=None) -> feat.Obs:
    o = feat.Obs(dims)
    for n in feat.OBS_ARRAYS:
        if n == "spatial" and spatial is not None:
            o.spatial[...] = spatial
        elif n == "loc_class_mask" and loc is not None:
            o.loc_class_mask[...] = loc
        else:
            getattr(o, n)[...] = arrays[n][r]
    for k, v in (("n", row["n_self"]), ("frame", row["frame"]), ("map_w", row["map_w"]), ("map_h", row["map_h"]),
                 ("last_action_unknown", row["last_action_unknown"])):
        o.rec[0][k] = v
    return o


@pytest.mark.parametrize("compact", [False, True])
def test_augmented_feed_equals_cpp_augment_of_plain_feed_030_ac4_035_r8(tmp_path, compact):
    torch = pytest.importorskip("torch")
    for g in range(1, 9):
        _write_game(tmp_path / "f", g, crowd=True, teacher_col=teacher_blob(teacher_raws()) if g % 2 else None)
    items = ld.catalog([tmp_path / "f"])
    dims = None
    fes: dict = {}
    syms = set()
    checked = 0
    a_opt = _opt(6)
    b_opt = _opt(6, compact=compact, augment=True, augment_seed=11)
    with TrainFeed.create(items, 2, 8, seed=3, opt=a_opt) as fa, TrainFeed.create(items, 2, 8, seed=3, opt=b_opt) as fb:
        dims = fa.dims
        for a, b in zip(fa, fb):
            ex = trainfeed.expand(b.to("cpu")) if compact else None
            for lane in range(2):
                for t in range(8):
                    ra, rb = a.rows[lane, t], b.rows[lane, t]
                    if not int(ra["flags"]) & trainfeed.ROW_VALID:
                        continue
                    r = lane * 8 + t
                    it = fa.items[int(ra["item"])]
                    sym = int(rb["sym"])
                    assert sym == trainfeed.augment_sym(it.meta, 11, 0) and int(ra["sym"]) == 0
                    syms.add(sym)
                    if it.key not in fes:
                        fs, fe = feat.Features(), feat.Features()
                        fs.begin(feed.game_info_msg(it.meta, feed.SELF))
                        fe.begin(feed.game_info_msg(it.meta, feed.ENEMY))
                        fes[it.key] = (fs, fe)
                    fs, fe = fes[it.key]
                    want = fs.augment(_obs_of(a.self_obs, r, ra, dims), sym) if sym else _obs_of(a.self_obs, r, ra, dims)
                    sp = ex["spatial"][lane, t].numpy() if compact else None
                    lc = ex["loc_class_mask"][lane, t].numpy() if compact else None
                    got = _obs_of(b.self_obs, r, rb, dims, sp, lc)
                    assert _obs_bytes(got) == _obs_bytes(want)
                    if sym:
                        size = (int(ra["map_w"]), int(ra["map_h"]))
                        back = feat.augment_grid(size, sym, got.spatial)
                        assert back.tobytes() == a.self_obs["spatial"][r].tobytes()
                    if not compact:
                        ea = _obs_of(a.enemy_obs, r, {**{k: ra[k] for k in ("frame", "map_w", "map_h")}, "n_self": ra["n_enemy"],
                                                      "last_action_unknown": ra["enemy_last_action_unknown"]}, dims)
                        eb = _obs_of(b.enemy_obs, r, {**{k: rb[k] for k in ("frame", "map_w", "map_h")}, "n_self": rb["n_enemy"],
                                                      "last_action_unknown": rb["enemy_last_action_unknown"]}, dims)
                        assert _obs_bytes(eb) == _obs_bytes(fe.augment(ea, sym) if sym else ea)
                        assert a.privileged[r].tobytes() == b.privileged[r].tobytes()
                    for name in ("label", "bc_label"):
                        la, lb = getattr(a, name)[lane, t].copy(), getattr(b, name)[lane, t].copy()
                        if sym and int(la["target_loc"]) >= 0:
                            try:
                                loc = fs.augment_loc(int(la["action"]), int(la["target_loc"]), (int(ra["map_w"]), int(ra["map_h"])), sym)
                            except Exception:
                                loc = -1
                            assert int(lb["target_loc"]) == loc
                        la["target_loc"] = lb["target_loc"] = 0
                        assert la.tobytes() == lb.tobytes()
                    x, y = np.array(ra), np.array(rb)
                    x["sym"] = y["sym"] = 0
                    x["static_slot"] = y["static_slot"] = 0
                    if compact:
                        x["n_enemy"] = x["enemy_last_action_unknown"] = 0
                    assert x.tobytes() == y.tobytes()
                    checked += 1
            a.release()
            b.release()
    assert checked > 50 and len(syms - {0}) >= 2
    assert torch is not None


def test_augment_state_checked_on_resume_035_r8(tmp_path):
    for g in (1, 2, 3):
        _write_game(tmp_path / "f", g)
    items = ld.catalog([tmp_path / "f"])
    with TrainFeed.create(items, 2, 4, seed=3, opt=_opt(6, augment=True, augment_seed=2)) as tf:
        tf.next().release()
        st = tf.state()
    assert st["augment"] is True and st["augment_seed"] == 2
    with pytest.raises(sh.ShardError, match="augmentation"):
        TrainFeed.resume(items, st, opt=_opt(6))
    with pytest.raises(sh.ShardError, match="augmentation"):
        TrainFeed.resume(items, st, opt=_opt(6, augment=True, augment_seed=3))
    TrainFeed.resume(items, st, opt=_opt(6, augment=True, augment_seed=2)).close()


def _feed_rows(folder, s=6, **kw):
    items = ld.catalog([folder])
    with TrainFeed.fixed(items, 1, 8, opt=_opt(s, **kw)) as tf:
        got, _ = _rows(tf)
    return {k: v for k, v, *_ in got}


def _host(b: bytes):
    return np.frombuffer(b, label.HOST)[0]


def _without_weight(h) -> bytes:
    h = h.copy()
    h["weight"] = 0
    return h.tobytes()


@pytest.mark.parametrize("s", [6, 12])
def test_teacher_column_is_bc_label_model_record_is_input_048_r7_041_ac5(tmp_path, s):
    raws = teacher_raws()
    _write_game(tmp_path / "dagger", 1, teacher_col=teacher_blob(raws, repeats=(19, 43)))
    _write_game(tmp_path / "model", 1)
    _write_game(tmp_path / "teacher", 1, cmds=raws)
    d, m, t = (_feed_rows(tmp_path / n, s) for n in ("dagger", "model", "teacher"))
    assert d.keys() == m.keys() == t.keys()
    n = len(d)
    drop = set(np.flatnonzero(sh.teacher_drop_steps([19, 43], n, s)).tolist())
    assert drop == {(19 - 1) // s, (43 - 1) // s}
    cmd_on_drop = False
    for k in d:
        step = k[1]
        assert d[k][0] == m[k][0] and d[k][2] == m[k][2] and d[k][3] == m[k][3]
        assert d[k][1] == m[k][1] and d[k][4] == m[k][4]
        assert m[k][8] == m[k][1] and m[k][9] == m[k][4]
        hb, ht = _host(d[k][8]), _host(t[k][1])
        assert _without_weight(hb) == _without_weight(ht) and d[k][9] == t[k][4]
        want = 0 if step in drop else int(ht["weight"])
        assert int(hb["weight"]) == d[k][5] == want
        cmd_on_drop |= step in drop and int(ht["action"]) != 0 and int(ht["weight"]) == 1
    assert cmd_on_drop
    assert any(d[k][8] != d[k][1] for k in d)
    cut = _feed_rows(tmp_path / "dagger", s, cutoff_of=lambda meta: 37)
    for k, v in cut.items():
        frame = 1 + s * k[1]
        assert v[5] == (0 if frame >= 37 or k[1] in drop else int(_host(t[k][1])["weight"]))
        assert _without_weight(_host(v[1])) == _without_weight(_host(d[k][1]))


def test_teacher_validity_decides_bc_exclusion_040_r19_048_r7(tmp_path):
    _write_game(tmp_path / "a", 1, sel=(999,), teacher_col=teacher_blob(teacher_raws()))
    _write_game(tmp_path / "b", 2, teacher_col=teacher_blob(teacher_raws(sel=(999,))))
    a, b = _feed_rows(tmp_path / "a"), _feed_rows(tmp_path / "b")
    assert not any(v[7] for v in a.values()) and any(v[5] for v in a.values())
    assert all(v[7] and v[5] == 0 for v in b.values())


def test_v1_folder_reads_like_v2_without_teacher_048_r8(tmp_path):
    for g in (1, 2):
        _write_game(tmp_path / "v1", g, crowd=True, v1=True)
        _write_game(tmp_path / "v2", g, crowd=True)
    assert [e.version for e in sh.Reader(tmp_path / "v1").entries] == [1, 1]
    assert not (tmp_path / "v1" / sh.TEACHER).exists()
    for s in (6, 8):
        a, b = _feed_rows(tmp_path / "v1", s), _feed_rows(tmp_path / "v2", s)
        assert a == b and all(v[8] == v[1] and v[9] == v[4] for v in a.values())
    items = ld.catalog([tmp_path / "v1"])
    assert trainfeed.fingerprint(items, 6) == trainfeed.fingerprint(ld.catalog([tmp_path / "v2"]), 6)


def test_teacher_feed_resume_equals_unbroken_k277(tmp_path):
    for g in (1, 2, 3):
        _write_game(tmp_path / "f", g, crowd=True, teacher_col=teacher_blob(teacher_raws()) if g != 2 else None)
        _write_game(tmp_path / "p", g, crowd=True)
    items = ld.catalog([tmp_path / "f"])
    assert trainfeed.fingerprint(items, 6) != trainfeed.fingerprint(ld.catalog([tmp_path / "p"]), 6)
    with TrainFeed.create(items, 2, 4, seed=9, opt=_opt()) as tf:
        full, _ = _rows(tf)
    for stop in (1, 2, 3):
        with TrainFeed.create(items, 2, 4, seed=9, opt=_opt()) as tf:
            head, st = _rows(tf, stop=stop)
        with TrainFeed.resume(items, st, opt=_opt()) as tf:
            tail, _ = _rows(tf)
        assert head + tail == full
    with pytest.raises(sh.ShardError, match="fingerprint"):
        TrainFeed.resume(ld.catalog([tmp_path / "p"]), st, opt=_opt())


def test_train_data_bc_actions_are_teacher_labels_048_r7(tmp_path):
    torch = pytest.importorskip("torch")
    from uranium.train import Data

    _write_game(tmp_path / "f", 1, teacher_col=teacher_blob(teacher_raws()))
    _write_game(tmp_path / "f", 2)
    items = ld.catalog([tmp_path / "f"])
    with TrainFeed.fixed(items, 2, 8, opt=_opt(6, compact=True)) as tf:
        c = tf.next()
        lab, bc = c.label.copy(), c.bc_label.copy()
        d = Data(c, torch.device("cpu"))
        a, b = d.actions(0, 8), d.bc_actions(0, 8)
    assert a.action.tolist() == lab["action"].astype(np.int64).reshape(-1).tolist()
    assert b.action.tolist() == bc["action"].astype(np.int64).reshape(-1).tolist()
    assert b.target_loc.tolist() == bc["target_loc"].astype(np.int64).reshape(-1).tolist()
    assert a.target_loc.tolist() != b.target_loc.tolist()


def test_train_data_bc_actions_same_with_host_feed_048_r7_041_r16(tmp_path):
    torch = pytest.importorskip("torch")
    from uranium.train import Data

    _write_game(tmp_path / "f", 1, teacher_col=teacher_blob(teacher_raws()))
    _write_game(tmp_path / "f", 2)
    items = ld.catalog([tmp_path / "f"])
    res = []
    for host in (False, True):
        with TrainFeed.fixed(items, 2, 8, opt=_opt(6, compact=True)) as tf:
            d = Data(tf.next(), torch.device("cpu"), host=host)
            res.append((d.actions(0, 8), d.bc_actions(0, 8), d.bc_actions(2, 6)))
            d.release()
    for x, y in zip(*res):
        for k in x.__dataclass_fields__:
            assert torch.equal(getattr(x, k), getattr(y, k)), k
    assert res[0][0].target_loc.tolist() != res[0][1].target_loc.tolist()


def _bc_weights(items, opt) -> dict:
    out = {}
    with TrainFeed.fixed(items, len(items), 8, opt=opt) as tf:
        for c in tf:
            for row in c.rows.reshape(-1):
                if int(row["flags"]) & trainfeed.ROW_VALID:
                    out[(tf.items[int(row["item"])].key, int(row["step"]))] = int(row["bc_weight"])
    return out


@pytest.mark.parametrize("who", ["train", "gate"])
def test_train_and_gate_cut_bc_labels_by_game_kind_040_r21(tmp_path, monkeypatch, who):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from uranium import train
    from uranium.diag.gate import measure as gm

    monkeypatch.setattr(ld, "TEACHER_BC_CUTOFF", {"terran_react": 25, "terran_tp": 49})
    monkeypatch.setattr(ld, "DAGGER_BC_CUTOFF", 37)
    f = tmp_path / "f"
    _write_game(f, 1, teacher_col=teacher_blob(teacher_raws()), src="dagger", teacher="terran_tp")
    _write_game(f, 2, src="botgen", teacher="terran_react")
    _write_game(f, 3, src="botgen", teacher="terran_tp")
    _write_game(f, 4, src="dagger", teacher="terran_tp", bc_excluded="old_model_world_only")
    _write_game(f, 5)
    items = ld.catalog([f])
    feed_opt = {"sources": SOURCES, "unknown_ratio": 0.0}
    cpu = torch.device("cpu")
    if who == "train":
        cfg = SimpleNamespace(race_mask=0.0, seed=1, augment=False)
        opt = train.Trainer._opt(SimpleNamespace(cfg=cfg, known_invalid={}, device=cpu, feed_opt=feed_opt))
    else:
        opt = gm.GatePass._opt(SimpleNamespace(cfg=gm.GateCfg(), device=cpu, feed_opt=feed_opt))
    cut = _bc_weights(items, opt)
    opt.cutoff_of = None
    whole = _bc_weights(items, opt)
    assert cut.keys() == whole.keys()
    table = {("dagger", "terran_tp", None): 37, ("botgen", "terran_react", None): 25, ("botgen", "terran_tp", None): 49,
             ("dagger", "terran_tp", "old_model_world_only"): 0, ("test", None, None): 0}
    cutoff = {it.key: table[(it.meta["src"], it.meta.get("teacher") or None, it.meta.get("bc_excluded"))] for it in items}
    assert sorted(cutoff.values()) == [0, 0, 25, 37, 49]
    late_kept = {c: 0 for c in cutoff.values()}
    for (key, step), w in cut.items():
        c = cutoff[key]
        late = c > 0 and 1 + 6 * step >= c
        assert w == (0 if late else whole[(key, step)])
        late_kept[c] += late and whole[(key, step)] == 1
    assert late_kept[25] and late_kept[37] and late_kept[49]
    assert any(w for (key, _), w in cut.items() if cutoff[key] == 0)


def test_bc_obs_cols_reuse_label_observation_row_048_r12():
    rows = np.zeros((3, 6), trainfeed.ROW)
    rows["flags"] = trainfeed.ROW_VALID
    rows["item"] = [[4] * 6, [4] * 6, [7, 7, 7, 9, 9, 9]]
    rows["step"] = [[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25], [5, 6, 7, 0, 1, 2]]
    rows["bc_obs_step"] = [[10, 11, 11, 10, 14, 11], [18, 21, 22, 22, 24, 24], [5, 6, 6, 0, 0, 2]]
    rows["flags"][1, 2] = 0
    col, hit = trainfeed.bc_obs_cols(rows)
    assert col.tolist() == [[0, 1, 1, 0, 4, 1], [0, 1, 2, 3, 4, 4], [0, 1, 1, 3, 3, 5]]
    assert hit.tolist() == [[True] * 6, [False, True, False, False, True, True], [True] * 6]
    rows["item"][2, 3] = 7
    col, hit = trainfeed.bc_obs_cols(rows)
    assert not hit[2, 4] and col[2, 4] == 4
    cur = np.zeros((2, 3), trainfeed.ROW)
    cur["flags"] = trainfeed.ROW_VALID
    cur["item"] = [[4, 4, 4], [7, 7, 7]]
    cur["step"] = [[16, 17, 18], [0, 1, 2]]
    cur["bc_obs_step"] = [[13, 15, 18], [0, 0, 1]]
    lead = rows[:2, 3:]
    col, hit = trainfeed.bc_obs_cols(cur)
    assert hit.tolist() == [[False, False, True], [True, True, True]]
    col, hit = trainfeed.bc_obs_cols(np.concatenate([lead, cur], 1), 3)
    assert col.tolist() == [[0, 2, 5], [3, 3, 4]] and hit.tolist() == [[True, True, True], [True, True, True]]
    lead["item"][0] = 5
    col, hit = trainfeed.bc_obs_cols(np.concatenate([lead, cur], 1), 3)
    assert hit.tolist() == [[False, False, True], [True, True, True]] and col[0].tolist() == [3, 4, 5]
    with pytest.raises(ValueError, match="lead"):
        trainfeed.bc_obs_cols(cur, 4)
