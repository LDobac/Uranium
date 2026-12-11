import hashlib

import numpy as np
import pytest

from test_shard_feed import ARENA, _write_game
from uranium import feat
from uranium import shard as sh
from uranium.shard import feed, split, trainfeed
from uranium.shard import loader as ld
from uranium.shard.trainfeed import Options, TrainFeed

pytestmark = pytest.mark.cpp


def _obs_bytes(o: feat.Obs) -> bytes:
    return b"".join(np.ascontiguousarray(getattr(o, n)).tobytes() for n in feat.OBS_ARRAYS)


def _chunk_obs(arrays: dict, r: int) -> bytes:
    return b"".join(np.ascontiguousarray(arrays[n][r]).tobytes() for n in feat.OBS_ARRAYS)


def _reference(items, s, lanes=2, steps=4, **kw):
    fd = feed.BatchFeed(opt=feed.Options(step_frames=s, enemy=True, privileged=True, **kw))
    out = {}
    with ld.ShardLoader.create(items, 5, lanes, steps, ARENA, depth=1, step_frames=s) as L:
        for b in L:
            for _, _, r in fd.rows(b):
                out[(r.item.key, r.step)] = (_obs_bytes(r.obs), r.label.tobytes(), _obs_bytes(r.enemy), r.privileged.tobytes(), r.obs_step,
                                             r.bc_weight, r.train, bool(r.bc_excluded))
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
                    assert row.tobytes() == bytes(trainfeed.ROW.itemsize)
                    continue
                it = tf.items[int(row["item"])]
                out.append(((it.key, int(row["step"])), (_chunk_obs(c.self_obs, r), c.label[lane, t].tobytes(), _chunk_obs(c.enemy_obs, r),
                                                          c.privileged[r][:priv_n].tobytes(), int(row["obs_step"]), int(row["bc_weight"]),
                                                          bool(int(row["flags"]) & trainfeed.ROW_TRAIN),
                                                          bool(int(row["flags"]) & (trainfeed.ROW_BC_EXCLUDED | trainfeed.ROW_INVALID_RATIO))),
                            int(row["flags"]), int(row["loss_mask"]), int(row["frame"])))
        c.release()
        n += 1
        if stop is not None and n == stop:
            st = tf.state()
            break
    return out, st


def _opt(s=6, **kw):
    return Options(step_frames=s, enemy=True, privileged=True, **kw)


@pytest.mark.parametrize("s", [6, 12, 8])
@pytest.mark.parametrize("threads", [0, 2])
def test_train_feed_equals_python_rows_048_r10_032_r19(tmp_path, s, threads):
    for g in (1, 2, 3):
        _write_game(tmp_path / "f", g, crowd=True)
    _write_game(tmp_path / "f", 4, sel=(999,))
    items = ld.catalog([tmp_path / "f"])
    want = _reference(items, s)
    with TrainFeed.create(items, 2, 8, seed=5, opt=_opt(s, prepass_threads=threads)) as tf:
        got, _ = _rows(tf)
    assert len(got) == len(want) == sum(it.steps(s) for it in items)
    for key, vals, flags, _, frame in got:
        assert vals == want[key], key
        assert frame == 1 + s * key[1]
        assert bool(flags & trainfeed.ROW_START) == (key[1] == 0)
    bad = [k for k, v, *_ in got if v[7]]
    assert bad and all(k[0] == items[3].key for k in bad)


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
    with TrainFeed.create(items, 1, 4, seed=1, opt=_opt(prepass=False)) as tf:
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
        assert tf.sources == ("branch", "iron")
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
