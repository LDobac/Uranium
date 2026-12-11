import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from shard_kit import perspective
from uranium import cpp, proto
from uranium import shard as sh

pytestmark = pytest.mark.cpp

TILE_BYTES = 64 * 64 // 8


def _obs(rng, frame: int, ids: list[int], view: int) -> sh.Obs:
    units = np.zeros(len(ids), proto.UNIT)
    raw = rng.integers(0, 256, (len(ids), proto.UNIT.itemsize), dtype=np.uint8)
    units = raw.view(proto.UNIT).reshape(len(ids)).copy()
    for f in ("reserved", "reserved2", "reserved3"):
        units[f] = 0
    units["id"] = sorted(ids)
    ne = int(rng.integers(0, 4))
    effects = rng.integers(0, 256, (ne, proto.EFFECT.itemsize), dtype=np.uint8).view(proto.EFFECT).reshape(ne).copy()
    effects["reserved"] = 0
    effects["reserved2"] = 0
    state = rng.integers(0, 256, (1, proto.PLAYER_STATE.itemsize), dtype=np.uint8).view(proto.PLAYER_STATE).reshape(1).copy()
    state["reserved"] = 0
    state["minerals"] = 50 + frame + view
    state["upgrades"] = rng.integers(0, 3, (1, 63))
    state["tech"] = int(rng.integers(0, 1 << 40))
    score = rng.integers(0, 256, (1, proto.PLAYER_SCORE.itemsize), dtype=np.uint8).view(proto.PLAYER_SCORE).reshape(1).copy()
    priv = rng.integers(0, 256, (1, proto.PLAYER_STATE.itemsize), dtype=np.uint8).view(proto.PLAYER_STATE).reshape(1).copy()
    priv["reserved"] = 0
    comp = np.zeros(rng.integers(0, 3), proto.TYPE_COUNT)
    comp["type"] = np.arange(len(comp))
    comp["count"] = rng.integers(1, 9, len(comp))
    prod = np.zeros(rng.integers(0, 2), proto.TYPE_COUNT)
    prod["type"] = rng.integers(0, 234, len(prod))
    prod["count"] = rng.integers(0, 65536, len(prod))
    killed = rng.integers(0, 65536, sh.UNIT_TYPES).astype("<u2")
    grid = lambda: rng.integers(0, 256, TILE_BYTES, dtype=np.uint8).tobytes()
    return sh.Obs(frame, state, score, killed, killed[::-1].copy(), units, effects, grid(), grid(), grid(), priv, comp, prod)


def _game(seed: int, steps: int, tail_mid: int = 2):
    rng = np.random.default_rng(seed)
    last = 1 + 6 * (steps - 1) + 2 * tail_mid
    alive = set(range(1, 30))
    out = []
    for f in range(1, last + 1, 2):
        if len(alive) > 2 and rng.random() < 0.3:
            alive.discard(int(rng.choice(sorted(alive))))
        if rng.random() < 0.3:
            alive.add(int(rng.integers(1, 400)))
        out.append((_obs(rng, f, sorted(alive), 0).to_bytes(), _obs(rng, f, sorted(alive)[::2], 1).to_bytes()))
    return out


def _encode(obs):
    enc = cpp.ShardEncoder(9)
    for s, o in obs:
        enc.push(s, o)
    bundles = enc.finish()
    enc.close()
    return bundles


@pytest.mark.parametrize("steps,tail", [(1, 0), (255, 1), (256, 0), (256, 2), (257, 1), (513, 2)])
def test_round_trip_bundle_bounds_048_ac1(steps, tail):
    obs = _game(steps, steps, tail)
    bundles = _encode(obs)
    assert [b[1] for b in bundles] == [min(256, steps - 256 * i) for i in range((steps + 255) // 256)]
    assert [b[0] for b in bundles] == [256 * i for i in range(len(bundles))]
    for v in (0, 1):
        got = b"".join(cpp.shard_decode(g, m, v)[0] for _, _, g, m in bundles)
        assert got == b"".join(o[v] for o in obs)
        grid = b"".join(cpp.shard_decode(g, None, v)[0] for _, _, g, _ in bundles)
        want = [o[v] for o in obs if sh.is_grid_frame(sh.parse_obs(o[v])[0].frame)]
        assert grid == b"".join(want)


def test_frames_odd_and_grid_048_ac2():
    assert [sh.grid_step_of_frame(f) for f in (0, 1, 6, 7, 12, 13)] == [0, 0, 0, 1, 1, 2]
    assert [f for f in range(1, 40, 2) if sh.is_grid_frame(f)] == [1, 7, 13, 19, 25, 31, 37]
    obs = _game(1, 3)
    enc = cpp.ShardEncoder(9)
    with pytest.raises(cpp.NativeError, match="frame"):
        enc.push(obs[1][0], obs[1][1])
    enc.push(*obs[0])
    with pytest.raises(cpp.NativeError, match="frame"):
        enc.push(*obs[2])
    rng = np.random.default_rng(0)
    even = _obs(rng, 2, [1], 0).to_bytes()
    with pytest.raises(cpp.NativeError, match="even"):
        enc.push(even, even)
    enc.close()


def test_pack_unpack_and_checksum_048_r8():
    cols = {"a": bytes(range(200)) * 10, "empty": b"", "b": b"\x01\x02"}
    blob = cpp.shard_pack(cols, 9)
    assert cpp.shard_unpack(blob) == cols
    bad = bytearray(blob)
    bad[-3] ^= 0xFF
    with pytest.raises(cpp.NativeError):
        cpp.shard_unpack(bytes(bad))
    with pytest.raises(cpp.NativeError, match="magic"):
        cpp.shard_unpack(b"XXXX" + blob[4:])


def _perspective(seed: int, steps: int):
    obs = _game(seed, steps)
    slot = seed % 8
    return perspective(bytes([seed]) * 32, slot, (slot + 1) % 8, steps, _encode(obs), end_reason="natural",
                       bc_short=False, automation_frames=seed % 3), obs


def test_folder_write_read_random_step_048_ac1(tmp_path):
    f = sh.BundleFolder(tmp_path)
    data = [_perspective(s, n) for s, n in ((1, 300), (2, 40), (3, 520))]
    for d, _ in data:
        f.append(d)
    r = sh.Reader(tmp_path)
    assert [e.key for e in r.entries] == [((bytes([s]) * 32).hex(), s % 8) for s in (1, 2, 3)]
    for e, (d, obs) in zip(r.entries, data):
        assert r.meta(e) == d.meta and r.cmd(e) == d.cmd and r.event(e) == d.event and e.n_steps == d.n_steps
        for v in (0, 1):
            got = b"".join(cpp.shard_decode(*r.bundle(e, i), v)[0] for i in range(len(e.bundles)))
            assert got == b"".join(o[v] for o in obs)
        step = e.n_steps - 1
        i = r.bundle_of_step(e, step)
        g, _ = r.bundle(e, i, mid=False)
        dec = sh.parse_obs_stream(cpp.shard_decode(g, None, 0)[0])
        assert dec[step - e.bundles[i].first_step].frame == 1 + 6 * step


def _snapshot(p):
    return {n: (p / n).read_bytes() for n in (sh.INDEX, *sh.DATA_FILES)}


def _wait_for_cut(marker):
    marker.touch()
    while True:
        time.sleep(0.1)


def _cut_append(folder, marker, cut):
    from builtins import open as builtin_open

    class CutWrite:
        def __init__(self, f):
            self.f = f

        def __getattr__(self, key):
            return getattr(self.f, key)

        def write(self, data):
            self.f.write(data[:len(data) // 2])
            self.f.flush()
            _wait_for_cut(marker)

    def cut_open(path, mode):
        f = builtin_open(path, mode)
        return CutWrite(f) if Path(path).name == sh.GRID and mode == "r+b" else f

    with sh.BundleFolder(folder) as writer:
        if cut == "write":
            sh.open = cut_open
        writer.append(_perspective(2, 30)[0], lambda: _wait_for_cut(marker))


def _start_cut(*args):
    exe, env = sys.executable, None
    if sys.platform == "win32":
        exe = sys._base_executable
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    return subprocess.Popen([exe, str(Path(__file__).resolve()), *map(str, args)], env=env)


def _kill_at_marker(p, marker):
    try:
        deadline = time.monotonic() + 30
        while not marker.exists() and p.poll() is None and time.monotonic() < deadline:
            time.sleep(0.03)
        assert marker.is_file(), f"child did not reach the cut point (status {p.poll()})"
    finally:
        if p.poll() is None:
            p.kill()
        p.wait(timeout=10)


@pytest.mark.parametrize("stage", ["write", "fsync"])
def test_resume_after_kill_048_ac7(tmp_path, stage):
    data = [_perspective(s, n)[0] for s, n in ((1, 260), (2, 30), (3, 100))]
    ref = tmp_path / "ref"
    with sh.BundleFolder(ref) as f:
        for d in data:
            f.append(d)
    cut = tmp_path / "cut"
    with sh.BundleFolder(cut) as f:
        f.append(data[0])
    marker = tmp_path / "ready"
    child = _start_cut("append", cut, marker, stage)
    _kill_at_marker(child, marker)
    assert (cut / sh.GRID).stat().st_size > sh.Reader(cut).entries[0].ends()[sh.GRID]
    with sh.BundleFolder(cut) as f:
        assert f.done() == {(data[0].rep_sha256.hex(), data[0].perspective)}
        for d in data[1:]:
            f.append(d)
    assert _snapshot(cut) == _snapshot(ref)


def test_append_reread_and_short_indexed_file_048_r15(tmp_path):
    def corrupt():
        with (tmp_path / sh.MID).open("r+b") as f:
            f.seek(-1, os.SEEK_END)
            value = f.read(1)[0]
            f.seek(-1, os.SEEK_END)
            f.write(bytes([value ^ 1]))

    with sh.BundleFolder(tmp_path) as f:
        first, _ = _perspective(1, 2)
        second, _ = _perspective(2, 2)
        f.append(first)
        before = _snapshot(tmp_path)
        with pytest.raises(sh.ShardError, match="perspective reread differs"):
            f.append(second, corrupt)
        assert _snapshot(tmp_path) == before
    p = tmp_path / sh.GRID
    with p.open("r+b") as grid:
        grid.truncate(len(before[sh.GRID]) - 1)
    damaged = _snapshot(tmp_path)
    for _ in range(2):
        with pytest.raises(sh.ShardError, match="shorter than completed index"):
            sh.BundleFolder(tmp_path)
        assert _snapshot(tmp_path) == damaged


def test_publish_verified_copy_040_r17(tmp_path):
    from uranium.shard import publish

    local, shared = tmp_path / "local", tmp_path / "shared"
    with sh.BundleFolder(local) as f:
        f.append(_perspective(5, 20)[0])
    want = _snapshot(local)
    (shared).mkdir()
    (shared / sh.GRID).write_bytes(b"\0" * 10)
    (shared / (sh.MID + ".tmp")).write_bytes(b"stale")
    hashes = publish.publish(local, shared)
    assert not local.exists()
    assert _snapshot(shared) == want and set(hashes) == {sh.INDEX, *sh.DATA_FILES}
    assert not (shared / (sh.MID + ".tmp")).exists()


def test_manifest_jobs_and_all_bad_files_040_r17(tmp_path, capfd):
    from uranium.__main__ import main
    from uranium.shard.publish import publish
    from uranium.storage.manifest import MANIFEST_FILE, Manifest

    root = tmp_path / "dataset"
    part = root / "part_0"
    with sh.BundleFolder(part) as writer:
        writer.append(_perspective(1, 20)[0])
    (root / "pending.tmp").write_bytes(b"partial")
    (part / "mid.zst.tmp").write_bytes(b"partial")
    args = ["manifest", str(root), "--work", str(tmp_path / "verify")]
    with pytest.raises(SystemExit) as exc:
        main(args + ["--jobs", "0"])
    assert exc.value.code == 2
    assert main(args + ["--jobs", "1"]) == 0
    expected = (root / MANIFEST_FILE).read_bytes()
    assert not any(p.endswith(".tmp") for p in Manifest.read(root).files)
    assert main(args + ["--jobs", "3"]) == 0
    assert (root / MANIFEST_FILE).read_bytes() == expected
    (root / MANIFEST_FILE).unlink()
    for filename in (sh.CMD, sh.EVENT, sh.MID, sh.META):
        p = part / filename
        p.write_bytes(b"!" + p.read_bytes()[1:])
    with pytest.raises(sh.ShardError) as error:
        publish(part, tmp_path / "published")
    assert all(filename in str(error.value) for filename in (sh.CMD, sh.EVENT, sh.MID, sh.META))
    assert not (tmp_path / "published").exists() and part.exists()
    assert main(args + ["--jobs", "3"]) == 1
    err = capfd.readouterr().err
    assert all(filename in err for filename in (sh.CMD, sh.EVENT, sh.MID, sh.META))
    assert not (root / MANIFEST_FILE).exists()


def _flip_byte(path):
    data = path.read_bytes()
    path.write_bytes(bytes([data[0] ^ 1]) + data[1:])


def test_manifest_checks_content_when_stamps_match_040_r17(tmp_path, monkeypatch):
    from uranium.shard import verify
    from uranium.storage.manifest import Manifest

    root, work = tmp_path / "dataset", tmp_path / "verify"
    with sh.BundleFolder(root) as writer:
        writer.append(_perspective(1, 3)[0])
    stamps = {p: verify._stamp(p) for p in root.iterdir()}
    monkeypatch.setattr(verify, "_stamp", lambda p: stamps.get(p))
    Manifest.build_dataset(root, 2, work)
    cmd = root / sh.CMD
    initial = cmd.stat()
    _flip_byte(cmd)
    os.utime(cmd, ns=(initial.st_atime_ns, initial.st_mtime_ns))
    assert (cmd.stat().st_size, cmd.stat().st_mtime_ns) == (initial.st_size, initial.st_mtime_ns)
    with pytest.raises(sh.ShardError, match="cmd.zst"):
        Manifest.build_dataset(root, 3, work)


@pytest.mark.parametrize("column", ["cmd", "event", "bundles", "meta", "crc"])
def test_append_validates_before_index_commit_048_r15(tmp_path, monkeypatch, column):
    data, _ = _perspective(1, 3)
    with sh.BundleFolder(tmp_path) as writer:
        before = _snapshot(tmp_path)
        if column in ("cmd", "event"):
            bad = replace(data, **{column: b"bad zstd blob"})
        elif column == "bundles":
            _, n, g, m = data.bundles[0]
            bad = replace(data, bundles=[(1, n, g, m)])
        elif column == "meta":
            bad = replace(data, meta={})
        else:
            encode = sh.Entry.encode
            monkeypatch.setattr(sh.Entry, "encode", lambda e: encode(e)[:-1] + bytes([encode(e)[-1] ^ 1]))
            bad = data
        with pytest.raises(sh.ShardError, match="048-R15"):
            writer.append(bad)
        assert writer.done() == set() and _snapshot(tmp_path) == before
    with sh.BundleFolder(tmp_path) as resumed:
        assert resumed.done() == set()


@pytest.mark.parametrize("corruption", ["blank", "other_perspective", "bad_start"])
def test_manifest_metadata_matches_index_040_r17_048_r13(tmp_path, corruption):
    from uranium.storage.manifest import Manifest

    root, work = tmp_path / "dataset", tmp_path / "verify"
    data, _ = _perspective(1, 3)
    with sh.BundleFolder(root) as writer:
        e = writer.append(data)
    path = root / sh.META
    meta = data.meta
    if corruption == "blank":
        meta = {}
    elif corruption == "other_perspective":
        meta["perspective"] = 0
    else:
        meta["game_info"]["players"][0]["start"] = []
        _flip_byte(root / sh.EVENT)
    body = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(body.ljust(e.meta[1] - 1) + b"\n")
    match = {"blank": "missing metadata fields", "other_perspective": "metadata perspective differs",
             "bad_start": "IndexError"}[corruption]
    with pytest.raises(sh.ShardError, match=match) as error:
        Manifest.build_dataset(root, 3, work)
    if corruption == "bad_start":
        assert sh.EVENT in str(error.value)


def test_manifest_reports_unindexed_columns_independently_040_r17(tmp_path):
    from uranium.storage.manifest import Manifest

    root, work = tmp_path / "dataset", tmp_path / "verify"
    with sh.BundleFolder(root) as writer:
        writer.append(_perspective(1, 3)[0])
    for name in (sh.INDEX, sh.CMD, sh.MID):
        _flip_byte(root / name)
    with pytest.raises(sh.ShardError) as error:
        Manifest.build_dataset(root, 3, work)
    by_name = {name: next(line for line in str(error.value).splitlines() if f"{name}:" in line) for name in (sh.INDEX, *sh.DATA_FILES)}
    assert all("bad packed column header" in by_name[n] for n in (sh.CMD, sh.MID))
    assert all("index unavailable" in by_name[n] for n in (sh.GRID, sh.EVENT, sh.META))


def test_publish_restarts_hash_after_unbuffered_denial_040_r17(tmp_path, monkeypatch):
    from uranium.shard import publish
    from uranium.storage.manifest import sha256_file

    p = tmp_path / "file"
    p.write_bytes(b"abcdef")

    def read_refused(path, each):
        each(path.read_bytes()[:3])
        error = OSError("unbuffered read denied")
        error.winerror = 87
        raise error

    monkeypatch.setattr(publish.share_io, "read_uncached_with", read_refused)
    assert publish.sha_from_server(p) == sha256_file(p).sha256


def _cut_manifest(root, marker, work):
    from uranium.shard import verify
    from uranium.storage.manifest import Manifest

    write_atomic = verify.write_atomic

    def cut_write(path, data):
        write_atomic(path, data)
        _wait_for_cut(marker)

    verify.write_atomic = cut_write
    Manifest.build_dataset(root, 1, work).write(root)


def test_manifest_resumes_after_kill_040_r17(tmp_path, monkeypatch):
    from uranium.shard import verify
    from uranium.storage.manifest import MANIFEST_FILE, Manifest

    root, work = tmp_path / "dataset", tmp_path / "verify"
    part = root / "part_0"
    with sh.BundleFolder(part) as writer:
        writer.append(_perspective(1, 20)[0])
    (part / sh.LOCK).unlink()
    expected = Manifest.build_dataset(root, 3, tmp_path / "ref").compact_bytes()
    marker = tmp_path / "ready"
    child = _start_cut("manifest", root, marker, work)
    _kill_at_marker(child, marker)
    assert len(list(work.glob("*.json"))) == 1
    assert not (root / MANIFEST_FILE).exists()

    check_data = verify._check_data

    def check_uncached(path, entries):
        assert path.name != sh.CMD
        return check_data(path, entries)

    monkeypatch.setattr(verify, "_check_data", check_uncached)
    assert Manifest.build_dataset(root, 2, work).compact_bytes() == expected


def test_rewrite_meta_keeps_data_and_resumes_048_r13(tmp_path):
    data = [_perspective(s, n)[0] for s, n in ((1, 30), (2, 20), (3, 10))]
    f = sh.BundleFolder(tmp_path)
    for d in data:
        f.append(d)
    before = _snapshot(tmp_path)

    def fn(m):
        if m["automation_frames"] == 2:
            m["stage"] = "B"
        return m

    assert sh.rewrite_meta(tmp_path, fn) == 1
    after = _snapshot(tmp_path)
    assert all(after[n] == before[n] for n in (sh.GRID, sh.MID, sh.CMD, sh.EVENT))
    r = sh.Reader(tmp_path)
    assert [r.meta(e).get("stage") for e in r.entries] == ["S1", "B", "S1"]
    assert [r.meta(e)["src"] for e in r.entries] == ["test"] * 3
    assert sh.rewrite_meta(tmp_path, fn) == 0
    with open(tmp_path / sh.META, "ab") as x:
        x.write(b"partial")
    sh.BundleFolder(tmp_path)
    assert (tmp_path / sh.META).read_bytes() == after[sh.META]


def test_index_checksum_in_middle_is_an_error_048_r15(tmp_path):
    f = sh.BundleFolder(tmp_path)
    for s_, n in ((1, 10), (2, 10)):
        f.append(_perspective(s_, n)[0])
    b = bytearray((tmp_path / sh.INDEX).read_bytes())
    b[12] ^= 0xFF
    (tmp_path / sh.INDEX).write_bytes(bytes(b))
    with pytest.raises(sh.ShardError, match="checksum"):
        sh.read_index(tmp_path)


def test_append_failure_rolls_back_048_r15(tmp_path):
    f = sh.BundleFolder(tmp_path)
    f.append(_perspective(1, 10)[0])
    before = _snapshot(tmp_path)

    def die():
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        f.append(_perspective(2, 10)[0], after_data=die)
    assert _snapshot(tmp_path) == before


def test_unpack_rejects_size_mismatch_048_r8():
    blob = bytearray(cpp.shard_pack({"a": bytes(100)}, 9))
    at = 8 + 1 + 1
    blob[at] = 99
    with pytest.raises(cpp.NativeError, match="content size"):
        cpp.shard_unpack(bytes(blob))


def test_one_writer_per_folder_048_r15(tmp_path):
    import subprocess
    import sys

    code = "import sys; from uranium import shard; f = shard.BundleFolder(sys.argv[1]); print('held', flush=True); sys.stdin.read()"
    child = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "held"
        with pytest.raises(sh.ShardError, match="another process"):
            sh.BundleFolder(tmp_path)
        with pytest.raises(sh.ShardError, match="another process"):
            sh.rewrite_meta(tmp_path, lambda m: m)
    finally:
        child.stdin.close()
        child.wait(30)
    with sh.BundleFolder(tmp_path) as a, sh.BundleFolder(tmp_path) as b:
        a.append(_perspective(1, 10)[0])
        assert b.folder == a.folder


def test_remeta_only_listed_and_no_lifting_040_r21(tmp_path):
    from uranium.shard import remeta

    def sha(seed):
        return (bytes([seed]) * 32).hex()

    folder = tmp_path / "f"
    with sh.BundleFolder(folder) as f:
        for seed, frames, limit, end in ((1, 20000, None, "natural"), (2, 30000, None, "natural"), (3, 20000, 14400, "time_limit")):
            d = _perspective(seed, 10)[0]
            d.meta.update(frames=frames, time_limit=limit, end_reason=end, result=1, result_source="bridge")
            f.append(d)
    man = tmp_path / "m.tsv"
    man.write_text("\t".join(["x", "a", sha(1), "0", "14400"]) + "\n", encoding="utf-8")
    assert remeta.main(["--manifest", str(man), str(folder)]) == 0
    r = sh.Reader(folder)
    got = [(m["time_limit"], m["end_reason"], m["result"]) for m in (r.meta(e) for e in r.entries)]
    assert got == [(14400, "time_limit", 0), (None, "natural", 1), (14400, "time_limit", 1)]
    man.write_text("\t".join(["x", "a", sha(3), "0", ""]) + "\n", encoding="utf-8")
    with pytest.raises(sh.ShardError, match="040-R21"):
        remeta.main(["--manifest", str(man), str(folder)])
    assert [r.meta(e)["time_limit"] for e in sh.Reader(folder).entries] == [14400, None, 14400]


if __name__ == "__main__":
    _, action, folder, marker, stage = sys.argv
    if action == "append":
        _cut_append(Path(folder), Path(marker), stage)
    elif action == "manifest":
        _cut_manifest(Path(folder), Path(marker), Path(stage))


def _teacher(d, repeats=(19, 43)):
    cols = cpp.shard_unpack(d.cmd)
    cols["t.repeat_frame"] = np.asarray(repeats, "<u4").tobytes()
    return cpp.shard_pack(cols, 9)


def test_teacher_column_v2_write_read_verify_publish_048_r7(tmp_path):
    from uranium.shard import publish
    from uranium.shard.verify import verified_files

    local, shared = tmp_path / "local", tmp_path / "shared"
    a, b = _perspective(1, 20)[0], _perspective(2, 30)[0]
    a = replace(a, teacher=_teacher(a))
    with sh.BundleFolder(local) as f:
        f.append(a)
        f.append(b)
    assert (local / sh.INDEX).read_bytes()[:8] == sh.index_header(2)
    r = sh.Reader(local)
    assert [e.version for e in r.entries] == [2, 2]
    assert r.teacher(r.entries[0]) == a.teacher and r.teacher(r.entries[1]) is None
    assert r.entries[1].teacher == (len(a.teacher), 0)
    assert set(verified_files(local, [sh.INDEX], 1)) == {sh.INDEX, *sh.DATA_FILES}
    want = _snapshot(local)
    publish.publish(local, shared)
    assert _snapshot(shared) == want and sh.Reader(shared).teacher(sh.Reader(shared).entries[0]) == a.teacher


def test_teacher_column_corrupt_is_reported_048_r15(tmp_path):
    from uranium.shard.verify import verified_files

    a = _perspective(1, 20)[0]
    with sh.BundleFolder(tmp_path) as f:
        f.append(replace(a, teacher=_teacher(a)))
    _flip_byte(tmp_path / sh.TEACHER)
    with pytest.raises(sh.ShardError, match=sh.TEACHER):
        verified_files(tmp_path, [sh.INDEX], 1)
    bad = cpp.shard_pack(cpp.shard_unpack(a.cmd), 9)
    with sh.BundleFolder(tmp_path / "b") as f, pytest.raises(sh.ShardError, match="teacher block columns"):
        f.append(replace(a, teacher=bad))


def test_v1_folder_reads_appends_and_verifies_without_teacher_048_r8(tmp_path):
    from uranium.shard import publish
    from uranium.shard.verify import verified_files

    local = tmp_path / "local"
    local.mkdir()
    (local / sh.INDEX).write_bytes(sh.index_header(1))
    a, b = _perspective(1, 20)[0], _perspective(2, 30)[0]
    with sh.BundleFolder(local) as f:
        f.append(a)
        with pytest.raises(sh.ShardError, match="no teacher column"):
            f.append(replace(b, teacher=_teacher(b)))
        f.append(b)
    assert not (local / sh.TEACHER).exists()
    r = sh.Reader(local)
    assert [e.version for e in r.entries] == [1, 1] and r.teacher(r.entries[0]) is None
    assert sh.rewrite_meta(local, lambda m: {**m, "stage": "B"}) == 2
    assert (local / sh.INDEX).read_bytes()[:8] == sh.index_header(1)
    assert set(verified_files(local, [sh.INDEX], 1)) == {sh.INDEX, *sh.DATA_FILES_V1}
    hashes = publish.publish(local, tmp_path / "shared")
    assert set(hashes) == {sh.INDEX, *sh.DATA_FILES_V1}


def test_teacher_drop_whole_step_048_r7(tmp_path):
    assert sh.teacher_drop_steps([], 4, 6).tolist() == [0, 0, 0, 0]
    assert sh.teacher_drop_steps([4, 6, 7, 12, 13, 40], 4, 6).tolist() == [1, 1, 1, 0]
    assert sh.teacher_drop_steps([7, 9, 30], 3, 8).tolist() == [1, 1, 0]
    assert sh.teacher_drop_steps([0, 1], 2, 6).tolist() == [1, 0]
    a = _perspective(1, 20)[0]
    with sh.BundleFolder(tmp_path) as f:
        f.append(replace(a, teacher=_teacher(a, (19, 43))))
        f.append(_perspective(2, 20)[0])
    r = sh.Reader(tmp_path)
    drop = r.teacher_drop(r.entries[0], 20, 6)
    assert np.flatnonzero(drop).tolist() == [3, 7]
    assert r.teacher_drop(r.entries[1], 20, 6) is None


def test_format_tag_names_index_version_048():
    assert sh.FORMAT_TAG == f"048-v{sh.INDEX_VERSION}" == "048-v2"
