import numpy as np
import pytest
import torch

import feat_kit as kit
from test_feat import two_rooms
from uranium import feat, maps, proto
from uranium.agent.batch import FeatBatch
from uranium.agent.policies import T0Policy, map_hints
from uranium.agent.server import Game

pytestmark = pytest.mark.cpp

FIELDS = ("entity_cat", "entity_cont", "entity_mask", "entity_cell", "entity_pos", "spatial", "scalar", "scalar_cat", "type_mask", "unit_cap",
          "loc_class_mask")
ENTITY = ("entity_cat", "entity_cont", "entity_mask", "entity_cell", "entity_pos", "unit_cap")


def _frames(step: int) -> list[bytes]:
    b = kit.rich_units()
    small = kit.Builder()
    small.add(kit.SELF, "Terran_SCV", (12, 12))
    return [kit.frame(100 + step * 8, b, True), kit.frame(100 + step * 8, small), kit.frame(100 + step * 8, b, False)]


def _sessions(n: int) -> list[feat.Features]:
    out = []
    for _ in range(n):
        f = feat.Features()
        f.begin(kit.game_info())
        out.append(f)
    return out


def _same(t: dict, n: int, refs: list[feat.Obs]) -> None:
    assert t["n"].tolist() == [r.n for r in refs]
    for i, r in enumerate(refs):
        for name in FIELDS:
            got, want = t[name][i].cpu().numpy(), getattr(r, name)
            if name in ENTITY:
                got, want = got[:r.n], want[:r.n]
            assert np.array_equal(got, want), name


@pytest.mark.parametrize("threads", [1, 3])
def test_batch_write_matches_single_steps_062_ac5(threads):
    batched, single = _sessions(3), _sessions(3)
    fb = FeatBatch(batched[0].dims, batch=4, threads=threads)
    for step in range(3):
        frames = _frames(step)
        assert fb.write(batched, frames).tolist() == [0, 0, 0]
        t, meta = fb.upload()
        refs = [f.step(m) for f, m in zip(single, frames)]
        _same(t, 3, refs)
        assert meta["frame"].tolist() == [r.frame for r in refs]
        assert all(np.array_equal(meta["entity_id"][i][:r.n], r.entity_id[:r.n]) for i, r in enumerate(refs))
    assert fb.copies == 0


def _whole(fb: FeatBatch, k: int) -> bytes:
    meta = fb.recs[k][["n", "frame", "map_w", "map_h", "last_action_unknown"]]
    return fb.host[k].numpy().tobytes() + b"".join(a.tobytes() for a in fb.extra[k].values()) + repr(meta.tolist()).encode()


def test_batch_threads_same_bytes_062_r7_062_ac5():
    runs = []
    for t in (1, 2, 3, 5):
        ss = _sessions(3)
        runs.append((ss, FeatBatch(ss[0].dims, batch=4, threads=t)))
    for step in range(3):
        frames = _frames(step)
        whole = set()
        for ss, fb in runs:
            k = fb.slot
            fb.write(ss, frames)
            fb.upload()
            whole.add(_whole(fb, k))
        assert len(whole) == 1


def test_batch_byte_limit_and_owned_copy_062_ac5():
    s = _sessions(1)
    with pytest.raises(ValueError, match="over the limit"):
        FeatBatch(s[0].dims, batch=2, max_bytes=1000)
    fb = FeatBatch(s[0].dims, batch=1, buffers=1, max_bytes=None)
    assert fb.bytes == fb.record
    fb.write(s, _frames(0)[:1])
    kept, _ = fb.upload(copy=True)
    view_spatial = kept["spatial"].clone()
    fb.write(s, [kit.frame(500, kit.Builder())])
    fb.upload()
    assert torch.equal(kept["spatial"], view_spatial) and kept["n"][0] > 0


def test_batch_is_one_buffer_view_062_ac5():
    s = _sessions(2)
    fb = FeatBatch(s[0].dims, batch=2)
    fb.write(s, _frames(0)[:2])
    t, _ = fb.upload()
    base, size = fb.host[0].data_ptr(), fb.host[0].numel()
    assert all(base <= v.data_ptr() < base + size for v in t.values())
    assert fb.slot == 1


def test_batch_bad_session_and_duplicates_062_ac5():
    s = _sessions(2)
    idle = feat.Features()
    fb = FeatBatch(s[0].dims, batch=3)
    rc = fb.write([s[0], idle, s[1]], _frames(0))
    assert rc.tolist() == [0, -4, 0]
    t, _ = fb.upload()
    assert t["n"].tolist()[1] == 0 and not t["entity_mask"][1].any() and not t["spatial"][1].any()
    assert fb.recs[0][1]["frame"] == 0 and not fb.extra[0]["entity_id"][1].any()
    assert t["n"][0] > 0 and t["n"][2] > 0
    with pytest.raises(feat.FeatError):
        fb.write([s[0], s[0]], _frames(0)[:2])
    with pytest.raises(ValueError):
        fb.write(s, _frames(0))


@pytest.mark.gpu
def test_batch_one_h2d_copy_per_batch_062_ac5():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from torch.profiler import ProfilerActivity, profile

    batched, single = _sessions(3), _sessions(3)
    fb = FeatBatch(batched[0].dims, batch=8, device="cuda")
    assert fb.host[0].is_pinned()
    batches = 4
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for step in range(batches):
            frames = _frames(step)
            fb.write(batched, frames)
            t, _ = fb.upload()
            torch.cuda.synchronize()
            _same(t, 3, [f.step(m) for f, m in zip(single, frames)])
    if torch.version.hip is None:
        h2d = [e for e in prof.events() if "HtoD" in e.name]
        assert len(h2d) == batches, [e.name for e in h2d]
    assert fb.copies == batches


@pytest.mark.gpu
def test_batch_double_buffer_waits_without_sync_062_ac5():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    batched, single = _sessions(3), _sessions(3)
    fb = FeatBatch(batched[0].dims, batch=4, device="cuda", buffers=2)
    kept, refs = [], []
    for step in range(6):
        frames = _frames(step)
        fb.write(batched, frames)
        kept.append(fb.upload(copy=True)[0])
        refs.append([f.step(m) for f, m in zip(single, frames)])
    torch.cuda.synchronize()
    for t, r in zip(kept, refs):
        _same(t, 3, r)
    assert fb.copies == 6


def _info(name: bytes, msg: bytes | None = None) -> bytes:
    _, body, arrays = proto.decode(msg or kit.game_info())
    b = np.zeros(1, proto.GAME_INFO)
    b[0] = body
    b[0]["map_name"] = name
    b[0]["map_hash"] = np.frombuffer(bytes([7]) * 32, np.uint8)
    return proto.encode(proto.MSG_GAME_INFO, b, {k: v for k, v in arrays.items()})


def test_map_families_classify_040_r15():
    assert maps.classify("| iCCup | Fighting Spirit") == "fighting_spirit"
    assert maps.classify("투혼 1.3") == "fighting_spirit"
    assert maps.classify("\x03Circuit Breakers \x051.0") == "circuit_breaker"
    assert maps.classify("Python") == "other"
    assert maps.family_index(maps.classify("Python")) == 2


def test_target_map_without_precompute_refuses_the_session_031_021_r8(tmp_path, monkeypatch):
    info = _info(b"Fighting Spirit")
    monkeypatch.delenv(maps.MAPS_DIR_KEY, raising=False)
    with pytest.raises(maps.MapRefused, match=maps.MAPS_DIR_KEY):
        maps.for_session(info)
    with pytest.raises(maps.MapRefused, match="no precompute generator"):
        maps.for_session(info, tmp_path)
    other = maps.for_session(_info(b"Python"), tmp_path)
    assert (other.pre, other.source, other.family) == (None, maps.MISSING, "other")
    h = "07" * 32
    (tmp_path / f"{h}.toml").write_text("base_locs = []\nchokes = []\nwall_candidates = []\n", encoding="utf-8")
    with pytest.raises(maps.MapRefused):
        maps.for_session(info, tmp_path)
    cur = feat.Precompute(base_locs=[(1, 2)], chokes=[(3, 4)])
    feat.write_precompute(tmp_path / f"{h}.toml", cur)
    m = maps.for_session(info, tmp_path)
    assert (m.pre, m.source, m.family, m.map_hash) == (cur, maps.CACHED, "fighting_spirit", h)


def test_live_precompute_from_resources_matches_map_precompute_031(tmp_path):
    msg, res = two_rooms()
    info = _info(b"Circuit Breaker", msg)
    h = "07" * 32
    feat.write_resources(tmp_path / f"{h}.resources.toml", "cb.scx", "ab" * 32, res)
    m = maps.for_session(info, tmp_path)
    with feat.Features() as f:
        assert m.source == maps.RESOURCES and m.pre == f.map_precompute(info, res)
    built = feat.Precompute(base_locs=[(5, 5)])
    feat.write_precompute(tmp_path / f"{'ab' * 32}.toml", built)
    m = maps.for_session(info, tmp_path)
    assert (m.source, m.pre) == (maps.REPLAY_BUILD, built)


def test_t0_policy_gets_hints_or_refuses_021_r8(tmp_path, monkeypatch, capsys):
    msg, res = two_rooms()
    h = "07" * 32
    monkeypatch.setenv(maps.MAPS_DIR_KEY, str(tmp_path))
    pol = T0Policy("terran_react")
    target = Game(1, 1, 0, 0, _info(b"Fighting Spirit", msg))
    with pytest.raises(maps.MapRefused) as e:
        pol.start(target)
    assert e.value.rejected
    feat.write_resources(tmp_path / f"{h}.resources.toml", "fs.scx", "", res)
    hints = map_hints(target)
    with feat.Features() as f:
        p = f.map_precompute(target.info, res)
    assert hints == (p.base_locs, p.chokes) and p.base_locs
    pol.start(target)
    assert pol.bots[1].build == "terran_react"
    other = Game(2, 2, 0, 0, _info(b"Python", msg))
    (tmp_path / f"{h}.resources.toml").unlink()
    pol.start(other)
    assert "no map hints for terran_react" in capsys.readouterr().err
    zerg = Game(3, 3, 0, 0, _info(b"Fighting Spirit", kit.game_info()))
    _, body, arrays = proto.decode(zerg.info)
    arrays = {k: v.copy() for k, v in arrays.items()}
    arrays["players"]["race"][0] = 0
    b = np.zeros(1, proto.GAME_INFO)
    b[0] = body
    zerg.info = proto.encode(proto.MSG_GAME_INFO, b, arrays)
    pol.start(zerg)
    assert 3 in pol.bots
