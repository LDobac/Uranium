import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from uranium.storage import disk, manifest, share_io, status
from uranium.storage.config import StorageConfig, check_name
from uranium.storage.keep import is_kept, keep_gate
from uranium.storage.keep import main as keep_main
from uranium.storage.lock import Held, LockBusy, Lost, TakeOver, Unreachable, peek_lock
from uranium.storage.manifest import Manifest, ManifestMismatch, open_dataset, pull_tree, verify_dir
from uranium.storage.run import Deferred, LockLost, PushStage, Pushed, Run, ckpt_name


def cfg(root: Path, host: str, **kw) -> StorageConfig:
    (root / "shared" / "checkpoints").mkdir(parents=True, exist_ok=True)
    return StorageConfig(root / "shared", root / f"cache-{host}", host, **kw)


def write_ckpt(run: Run, step: int) -> Path:
    d = run.stage_dir(step)
    (d / "model.safetensors").write_text(f"weights {step}")
    (d / "config").mkdir()
    (d / "config" / "rl.toml").write_text("x = 1")
    return run.seal(step)


def latest_verified(run: Run):
    step = run.latest()
    if step is None:
        return None
    verify_dir(run.shared_dir() / ckpt_name(step))
    return step


def age(p: Path, secs: float) -> None:
    t = time.time() - secs
    os.utime(p, (t, t))


def ckpt_names(d: Path) -> list[str]:
    return sorted(n for n in os.listdir(d) if n.startswith("ckpt-"))


def test_lock_refuses_other_pc_and_needs_take_over_061_ac3(tmp_path):
    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    with pytest.raises(LockBusy, match="locked by pc-a"):
        Run.acquire(cfg(tmp_path, "pc-b"), "run1")
    assert a.heartbeat() == Held()
    age(a.lock_path(), 11 * 60)
    with pytest.raises(LockBusy, match="--take-over"):
        Run.acquire(cfg(tmp_path, "pc-b"), "run1")
    age(a.lock_path(), 0)
    assert a.heartbeat() == Held()
    b = Run.acquire(cfg(tmp_path, "pc-b"), "run1", take_over=True)
    assert b.previous.host == "pc-a"
    hb = a.heartbeat()
    assert isinstance(hb, Lost) and hb.holder.host == "pc-b"
    b.release()
    Run.acquire(cfg(tmp_path, "pc-a"), "run1")


def test_same_host_takes_its_lock_back_after_a_crash_061_r5(tmp_path):
    Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    again = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    assert again.previous.host == "pc-a"


def test_lock_file_format_061_r5(tmp_path):
    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    v = json.loads(a.lock_path().read_bytes())
    assert list(v) == ["host", "pid", "started", "heartbeat"]
    assert v["host"] == "pc-a" and v["pid"] == os.getpid()
    assert peek_lock(cfg(tmp_path, "x"), "run1") == a.me
    assert peek_lock(cfg(tmp_path, "x"), "nope") is None
    a.release()
    assert not a.lock_path().exists()


@pytest.mark.parametrize("stage", [PushStage.COPIED, PushStage.MANIFESTED, PushStage.RENAMED])
def test_push_is_atomic_under_faults_and_recovers_061_ac2(tmp_path, stage):
    run = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    assert run.begin() is None
    write_ckpt(run, 10)
    assert run.push(10) == Pushed()
    write_ckpt(run, 20)
    assert run.push(20, stage) == Pushed()
    assert latest_verified(run) == 10
    run = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    r = run.begin()
    assert (r.step, r.recovered) == (20, True)
    assert latest_verified(run) == 20
    assert run.unpushed() == []
    assert not (run.shared_dir() / f"{ckpt_name(20)}.tmp-pc-a").exists()


def test_other_pc_pulls_latest_into_its_cache_061_r3(tmp_path):
    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    write_ckpt(a, 5)
    a.push(5)
    a.release()
    b = Run.acquire(cfg(tmp_path, "pc-b"), "run1")
    r = b.begin()
    assert (r.step, r.recovered) == (5, False)
    assert r.dir.is_relative_to(tmp_path / "cache-pc-b")
    assert (r.dir / "model.safetensors").read_text() == "weights 5"


def test_unreachable_share_defers_and_take_over_stops_push_061_ac6(tmp_path):
    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    write_ckpt(a, 1)
    a.push(1)
    write_ckpt(a, 2)
    shared, away = tmp_path / "shared", tmp_path / "shared-away"
    os.replace(shared, away)
    assert isinstance(a.push(2), Deferred)
    assert isinstance(a.heartbeat(), Unreachable)
    a.prune()
    assert (a.cache_dir() / ckpt_name(2)).exists()
    os.replace(away, shared)
    assert a.push_pending() == Pushed()
    assert latest_verified(a) == 2
    write_ckpt(a, 3)
    age(a.lock_path(), 11 * 60)
    Run.acquire(cfg(tmp_path, "pc-b"), "run1", take_over=True)
    out = a.push(3)
    assert isinstance(out, LockLost) and out.holder.host == "pc-b"
    assert latest_verified(a) == 2


def test_retention_keeps_newest_promoted_and_gate_061_r6(tmp_path):
    run = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    for step in range(1, 8):
        write_ckpt(run, step)
        run.push(step)
    run.promote(2, "gen1")
    run.keep_gate(1, "g1")
    run.prune()
    assert ckpt_names(run.shared_dir()) == ["ckpt-3", "ckpt-4", "ckpt-5", "ckpt-6", "ckpt-7"]
    assert ckpt_names(run.cache_dir()) == ["ckpt-7"]
    verify_dir(run.shared_dir() / "promoted" / "gen1")
    verify_dir(run.shared_dir() / "gate" / "g1")
    with pytest.raises(FileExistsError):
        run.keep_gate(3, "g1")
    assert [n for n in os.listdir(run.shared_dir() / "gate") if ".tmp-" in n] == []
    assert latest_verified(run) == 7


@pytest.mark.parametrize("keep,want", [(0, ["ckpt-1", "ckpt-2", "ckpt-3", "ckpt-4"]), (2, ["ckpt-3", "ckpt-4"])])
def test_keep_checkpoints_sets_retention_and_zero_keeps_all_061_r6(tmp_path, keep, want):
    run = Run.acquire(cfg(tmp_path, "pc-a", keep_latest=keep), "run1")
    for step in range(1, 5):
        write_ckpt(run, step)
        assert run.push(step) == Pushed()
    assert run.prune() == 0
    assert ckpt_names(run.shared_dir()) == want
    assert ckpt_names(run.cache_dir()) == ["ckpt-4"]


def test_failed_prune_delete_is_a_warning_061_r6(tmp_path):
    run = Run.acquire(cfg(tmp_path, "pc-a", keep_latest=1), "run1")
    for step in range(1, 4):
        write_ckpt(run, step)
        run.push(step)

    def flaky(p: Path):
        if p.name == "ckpt-1":
            raise OSError("injected SMB delete failure")
        shutil.rmtree(p)

    run.remove_dir = flaky
    assert run.prune() == 2
    assert ckpt_names(run.shared_dir()) == ["ckpt-1", "ckpt-3"]
    assert ckpt_names(run.cache_dir()) == ["ckpt-1", "ckpt-3"]
    run.remove_dir = shutil.rmtree
    assert run.prune() == 0
    assert ckpt_names(run.shared_dir()) == ["ckpt-3"]
    assert latest_verified(run) == 3


def test_pull_skips_done_files_and_rejects_corruption_061_r11(tmp_path):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "a.bin").write_bytes(b"\x01" * 4096)
    (src / "sub" / "b.bin").write_bytes(b"\x02" * 100)
    Manifest.build(src).write(src)
    dst = tmp_path / "dst"
    (dst / "sub").mkdir(parents=True)
    shutil.copyfile(src / "a.bin", dst / "a.bin")
    (dst / "sub" / "b.bin.part").write_bytes(b"half")
    pull_tree(src, dst)
    verify_dir(dst)
    assert not (dst / "sub" / "b.bin.part").exists()
    (src / "sub" / "b.bin").write_bytes(b"tampered")
    shutil.rmtree(dst)
    with pytest.raises(ManifestMismatch):
        pull_tree(src, dst)


def test_push_check_reads_the_share_061_r4(tmp_path):
    d = tmp_path / "ckpt"
    (d / "sub").mkdir(parents=True)
    (d / "model.bin").write_bytes(bytes(i % 253 for i in range((5 << 20) + 7)))
    (d / "sub" / "empty.bin").write_bytes(b"")
    m = Manifest.build(d)
    m.verify_on_server(d)
    (d / "model.bin").write_bytes(b"\x00" * 4096)
    with pytest.raises(ManifestMismatch):
        m.verify_on_server(d)


def test_uncached_read_returns_the_file_040_r17(tmp_path):
    for n in [0, 1, 4095, 4096, 4097, share_io.CHUNK - 1, share_io.CHUNK, share_io.CHUNK + 3, 2 * share_io.CHUNK + share_io.ALIGN + 17]:
        p = tmp_path / f"f{n}"
        data = bytes(i * 31 % 251 for i in range(n))
        p.write_bytes(data)
        share_io.sync_file(p)
        assert share_io.read_uncached(p) == data, n


def test_local_mode_reads_in_place_and_verifies_061_ac7(tmp_path):
    c = cfg(tmp_path, "pc-a", shared_local=True)
    ds = c.shared / "datasets" / "shards" / "s1"
    ds.mkdir(parents=True)
    (ds / "shard_0.bin.zst").write_bytes(b"data")
    Manifest.build(ds).write(ds)
    assert open_dataset(c, Path("shards/s1")) == ds
    assert not (c.cache / "datasets").exists()
    (ds / "shard_0.bin.zst").write_bytes(b"tampered")
    with pytest.raises(ManifestMismatch):
        open_dataset(c, Path("shards/s1"))
    run = Run.acquire(c, "run1")
    write_ckpt(run, 4)
    assert latest_verified(run) == 4
    assert run.push(4) == Pushed()
    assert run.begin().dir == run.shared_dir() / ckpt_name(4)


def test_names_avoid_smb_forbidden_characters_061_r9():
    for bad in ["a:b", "a/b", "a\\b", "a?", "a*", "a|b", "<a>", '"a"', "", ".hidden", "a\x01"]:
        with pytest.raises(ValueError):
            check_name(bad)
    check_name("main-exploiter_2026-10-17")


def test_unpushed_checkpoint_of_an_old_lineage_is_not_recovered_061_r14(tmp_path):
    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    assert a.begin() is None
    write_ckpt(a, 1)
    assert a.push(1) == Pushed()
    write_ckpt(a, 7)
    b = Run.acquire(cfg(tmp_path, "pc-b"), "run1", take_over=True)
    assert b.begin().step == 1
    write_ckpt(b, 5)
    assert b.push(5) == Pushed()
    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1", take_over=True)
    r = a.begin()
    assert (r.step, r.recovered) == (5, False)
    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    r = a.begin()
    assert (r.step, r.recovered) == (5, False)
    assert a.unpushed() == []
    write_ckpt(a, 9)
    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    r = a.begin()
    assert (r.step, r.recovered) == (9, True)
    assert latest_verified(a) == 9


def test_manifest_json_matches_the_rust_format_061_r10(tmp_path):
    d = tmp_path / "d"
    (d / "sub").mkdir(parents=True)
    (d / "b.bin").write_bytes(b"b")
    (d / "a.bin").write_bytes(b"")
    (d / "sub" / "c.bin").write_bytes(b"cc")
    (d / "x.part").write_bytes(b"skip")
    m = Manifest.build(d)
    m.write(d)
    text = (d / "manifest.json").read_text()
    assert list(json.loads(text)["files"]) == ["a.bin", "b.bin", "sub/c.bin"]
    assert text.startswith('{\n  "files": {\n    "a.bin": {\n      "sha256": "e3b0c442')
    assert m.compact_bytes().startswith(b'{"files":{"a.bin":{"sha256":"e3b0c442')
    assert m.compact_bytes().endswith(b'"bytes":2}}}')
    assert Manifest.read(d) == m


def test_device_spans_follow_the_line_format_061_r15():
    def start(h, s, b):
        return {"event": "start", "host": h, "step": s, "time": 1, "backend": b, "precision": "f32", "core": "Lstm", "stage": "S1"}

    def ck(h, s):
        return {"event": "checkpoint", "host": h, "step": s, "time": 1}

    def stop(h, s, r):
        return {"event": "stop", "host": h, "step": s, "time": 1, "reason": r}

    lines = [
        start("a", 0, "rocm"), ck("a", 10), ck("a", 20), start("b", 20, "cuda"), ck("b", 30), stop("b", 35, "ctrl-c"),
        start("a", 35, "rocm"), ck("a", 50), start("b", 50, "cuda"), stop("a", 55, "lock lost"), stop("b", 60, "yield"),
        start("a", 60, "rocm"), ck("a", 70), stop("a", 75, "ctrl-c"), start("b", 70, "cuda"),
    ]
    got = [(s.host, s.backend, s.start, s.to, s.end) for s in status.device_spans(lines)]
    assert got == [("a", "rocm", 0, 20, "crash"), ("b", "cuda", 20, 35, "ctrl-c"), ("a", "rocm", 35, 50, "lock lost"),
                   ("b", "cuda", 50, 60, "yield"), ("a", "rocm", 60, 70, "ctrl-c"), ("b", "cuda", 70, 70, "crash")]


def test_device_log_lines_061_r15(tmp_path):
    c = cfg(tmp_path, "pc-a")
    status.log_device(c, "r", {"event": "start", "step": 0, "backend": "cpu"})
    status.log_device(c, "r", {"event": "stop", "step": 3, "reason": "done"})
    lines = status.read_devices(c, "r")
    assert [(l["event"], l["host"], l["step"]) for l in lines] == [("start", "pc-a", 0), ("stop", "pc-a", 3)]
    assert all(isinstance(l["time"], int) for l in lines)


def test_device_log_does_not_create_a_missing_share_root_061_r11(tmp_path):
    c = StorageConfig(tmp_path / "shared", tmp_path / "cache", "pc-a")
    status.log_device(c, "r", {"event": "checkpoint", "step": 8})
    assert not c.shared.exists()


def test_run_does_not_create_share_folders_on_an_empty_mount_point_061_r11(tmp_path):
    c = StorageConfig(tmp_path / "mnt", tmp_path / "cache", "pc-a")
    c.shared.mkdir()
    with pytest.raises(OSError):
        Run.acquire(c, "run1")
    assert list(c.shared.iterdir()) == []


def test_disk_usage_like_df_061_r8(tmp_path):
    s = disk.DiskSpace(100, 15, 80)
    assert abs(s.usage() - 80 / 95) < 1e-12
    assert disk.DiskSpace(0, 0, 0).usage() == 0.0
    s = disk.space(tmp_path)
    assert s.total > 0 and s.used <= s.total and s.available <= s.total and 0 <= s.usage() <= 1
    c = disk.warn_disks("test", [("missing", tmp_path / "no" / "x")])
    assert c[0].state == "unknown"


def test_logging_survives_a_closed_stderr_060_r6(tmp_path):
    marker = tmp_path / "marker"
    code = (
        "import sys, time\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / 'python')!r})\n"
        "from uranium.storage.config import elog\n"
        "time.sleep(0.3)\n"
        "for i in range(2000):\n"
        "    elog(f'line {i} after the watchdog died')\n"
        f"open({str(marker)!r}, 'w').write('saved')\n"
    )
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    p.stderr.close()
    assert p.wait(timeout=60) == 0
    assert marker.read_text() == "saved"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows SMB client")
def test_share_rename_retries_a_brief_access_denied_061_r11(tmp_path, monkeypatch):
    real, calls, deny = os.replace, [], [2]

    def flaky(src, dst):
        calls.append(src)
        if len(calls) <= deny[0]:
            raise PermissionError(5, "denied")
        real(src, dst)

    (tmp_path / "a").write_text("x")
    monkeypatch.setattr(share_io.os, "replace", flaky)
    share_io.replace(tmp_path / "a", tmp_path / "b")
    assert len(calls) == 3 and (tmp_path / "b").read_text() == "x"
    monkeypatch.setattr(share_io, "DENIED_RETRY_SECS", 0.2)
    calls.clear()
    deny[0] = 10 ** 6
    with pytest.raises(PermissionError):
        share_io.replace(tmp_path / "b", tmp_path / "c")
    assert len(calls) > 1 and (tmp_path / "b").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows SMB client")
@pytest.mark.parametrize("taken", [False, True])
def test_heartbeat_retries_the_whole_read_check_write_061_r5(tmp_path, monkeypatch, taken):
    from uranium.storage import lock as lockmod

    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    real, calls = lockmod._swap, []

    def flaky(tmp, path):
        calls.append(path)
        if len(calls) == 1:
            if taken:
                path.write_bytes(json.dumps({"host": "pc-b", "pid": 1, "started": 1, "heartbeat": 1}).encode())
            raise PermissionError(5, "denied")
        real(tmp, path)

    monkeypatch.setattr(lockmod, "_swap", flaky)
    hb = a.heartbeat()
    if taken:
        assert isinstance(hb, Lost) and hb.holder.host == "pc-b" and len(calls) == 1
        assert peek_lock(cfg(tmp_path, "x"), "run1").host == "pc-b"
    else:
        assert hb == Held() and len(calls) == 2
    if not taken:
        def denied(tmp, path):
            raise PermissionError(5, "denied")

        monkeypatch.setattr(share_io, "DENIED_RETRY_SECS", 0.2)
        monkeypatch.setattr(lockmod, "_swap", denied)
        assert isinstance(a.heartbeat(), Unreachable)


def test_prune_spares_protected_half_epoch_steps_041_r14_061_r6(tmp_path):
    run = Run.acquire(cfg(tmp_path, "pc-a", keep_latest=1), "run1")
    for step in range(1, 5):
        write_ckpt(run, step)
        if step != 2:
            assert run.push(step) == Pushed()
    run.prune(protect={1, 2})
    assert ckpt_names(run.shared_dir()) == ["ckpt-1", "ckpt-4"]
    assert ckpt_names(run.cache_dir()) == ["ckpt-1", "ckpt-2", "ckpt-4"]
    assert not run.half_kept("stage1-half1-ckpt-1")
    run.keep_half(1, "stage1-half1-ckpt-1")
    assert run.half_kept("stage1-half1-ckpt-1")
    verify_dir(run.shared_dir() / "half" / "stage1-half1-ckpt-1")
    run.prune()
    assert ckpt_names(run.shared_dir()) == ["ckpt-4"] and ckpt_names(run.cache_dir()) == ["ckpt-4"]
    assert run.half_kept("stage1-half1-ckpt-1")


def test_heartbeat_does_not_overwrite_a_take_over_between_read_and_write_061_r5(tmp_path, monkeypatch):
    from uranium.storage import lock as lockmod

    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    real, n = lockmod.Lease.read, [0]
    taker = {"host": "pc-b", "pid": 7, "started": 9, "heartbeat": 9}

    def read_then_taken(self):
        held = real(self)
        n[0] += 1
        if n[0] == 1:
            self.path().write_bytes(json.dumps(taker).encode())
        return held

    monkeypatch.setattr(lockmod.Lease, "read", read_then_taken)
    hb = a.heartbeat()
    assert isinstance(hb, Lost) and hb.holder.host == "pc-b"
    assert json.loads(a.path().read_bytes()) == taker
    assert not list(a.path().parent.glob("*.part"))


def take_in_the_gap(monkeypatch, root: Path, take):
    from uranium.storage import lock as lockmod

    settling, written = threading.Event(), threading.Event()

    def settle(_):
        settling.set()
        written.wait(10)

    monkeypatch.setattr(lockmod, "time", SimpleNamespace(sleep=settle))
    a = Run.acquire(cfg(root, "pc-a"), "run1")
    take = take(a)
    real, got = lockmod._swap, []

    def taker():
        try:
            got.append(Run(cfg(root, "pc-b"), "run1", take))
        except LockBusy as e:
            got.append(e)

    t = threading.Thread(target=taker)

    def gap(tmp, path):
        if not t.ident:
            t.start()
            settling.wait(10)
        real(tmp, path)
        written.set()

    monkeypatch.setattr(lockmod, "_swap", gap)
    first = a.heartbeat()
    t.join(20)
    return a, first, got[0]


def test_forced_take_over_survives_a_heartbeat_already_writing_061_r5(tmp_path, monkeypatch):
    a, first, b = take_in_the_gap(monkeypatch, tmp_path, lambda _: TakeOver.force())
    assert isinstance(first, (Held, Lost)) and isinstance(b, Run)
    assert peek_lock(a.cfg, "run1").host == "pc-b"
    write_ckpt(a, 1)
    write_ckpt(b, 2)
    assert isinstance(a.push(1), LockLost) and isinstance(a.heartbeat(), Lost)
    assert b.heartbeat() == Held() and b.push(2) == Pushed() and ckpt_names(b.shared_dir()) == ["ckpt-2"]


def test_automatic_take_over_gives_way_to_an_owner_that_writes_again_061_r5(tmp_path, monkeypatch):
    a, first, b = take_in_the_gap(monkeypatch, tmp_path, lambda run: TakeOver.if_unchanged(run.read()))
    assert first == Held() and isinstance(b, LockBusy)
    assert peek_lock(a.cfg, "run1").host == "pc-a" and a.heartbeat() == Held()


def taken_during_push(monkeypatch, root: Path, when: str) -> tuple[Run, Run]:
    from uranium.storage import lock as lockmod
    from uranium.storage import run as runmod

    monkeypatch.setattr(lockmod, "TAKE_SETTLE_S", 0.0)
    a = Run.acquire(cfg(root, "pc-a"), "run1")
    write_ckpt(a, 1)
    assert a.push(1) == Pushed()
    write_ckpt(a, 5)
    got = []
    copy, replace = shutil.copyfile, share_io.replace

    def take():
        if not got:
            got.append(None)
            got[0] = Run.acquire(cfg(root, "pc-b"), "run1", True)
            assert got[0].begin().step == 1
            assert got[0].latest() == 1
            write_ckpt(got[0], 2)
            assert got[0].push(2) == Pushed()

    def copyfile(src, dst):
        out = copy(src, dst)
        if when == "copy" and "ckpt-5" in str(dst) and "pc-a" in str(dst):
            take()
        return out

    def moved(src, dst):
        replace(src, dst)
        if when == "rename" and Path(dst).name == "ckpt-5":
            take()

    with monkeypatch.context() as m:
        m.setattr(runmod.shutil, "copyfile", copyfile)
        m.setattr(share_io, "replace", moved)
        out = a.push(5)
    assert isinstance(out, LockLost) and out.holder.host == "pc-b"
    return a, got[0]


@pytest.mark.parametrize("when", ["copy", "rename"])
def test_push_stops_when_the_lock_is_taken_while_it_copies_061_r11(tmp_path, monkeypatch, when):
    a, b = taken_during_push(monkeypatch, tmp_path, when)
    assert sorted(n for n in os.listdir(b.shared_dir()) if n.startswith("ckpt")) == ["ckpt-1", "ckpt-2"]
    assert latest_verified(b) == 2
    verify_dir(a.cache_dir() / "ckpt-5")
    d = b.stage_dir(5)
    (d / "model.safetensors").write_text("weights of b")
    b.seal(5)
    assert b.push(5) == Pushed() and latest_verified(b) == 5
    assert (b.shared_dir() / "ckpt-5" / "model.safetensors").read_text() == "weights of b"


@pytest.mark.parametrize("left", ["some files", PushStage.COPIED, PushStage.MANIFESTED])
def test_half_copied_checkpoint_is_not_seen_and_the_next_push_replaces_it_061_r11(tmp_path, monkeypatch, left):
    from uranium.storage import lock as lockmod
    from uranium.storage import run as runmod

    monkeypatch.setattr(lockmod, "TAKE_SETTLE_S", 0.0)
    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    write_ckpt(a, 1)
    assert a.push(1) == Pushed()
    write_ckpt(a, 5)
    if left == "some files":
        copy, n = shutil.copyfile, []

        def broken(src, dst):
            n.append(dst)
            if len(n) == 2:
                Path(dst).write_bytes(b"half")
                raise OSError("share gone")
            return copy(src, dst)

        with monkeypatch.context() as m:
            m.setattr(runmod.shutil, "copyfile", broken)
            assert isinstance(a.push(5), Deferred)
    else:
        a.push(5, left)
    tmp = a.shared_dir() / a.stage_name(5)
    assert tmp.is_dir() and not (a.shared_dir() / "ckpt-5").exists()
    assert runmod.ckpt_steps(a.shared_dir()) == [1] and a.unpushed() == [5] and latest_verified(a) == 1
    (tmp / "stray").write_text("not in the manifest")
    other = Run.acquire(cfg(tmp_path, "pc-b"), "run1", True)
    assert other.begin().step == 1
    other.release()
    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    a.lineage = runmod.read_lineage(a.cache_dir() / "ckpt-5")
    assert a.push(5) == Pushed() and latest_verified(a) == 5
    assert not tmp.exists() and not (a.shared_dir() / "ckpt-5" / "stray").exists()


@pytest.mark.parametrize("host,latest", [("pc-a", 1), ("pc-b", 5)])
def test_stopped_push_keeps_a_checkpoint_the_new_owner_uses_061_r11(tmp_path, monkeypatch, host, latest):
    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    write_ckpt(a, 1)
    assert a.push(1) == Pushed()
    write_ckpt(a, 5)
    replace = share_io.replace

    def moved(src, dst):
        replace(src, dst)
        if Path(dst).name == "ckpt-5":
            a.path().write_bytes(json.dumps({"host": host, "pid": 1, "started": 1, "heartbeat": 1}).encode())
            (a.shared_dir() / "LATEST").write_text(f"ckpt-{latest}\n")
            read = a.latest
            monkeypatch.setattr(a, "latest", lambda: 1 if not seen.append(1) and len(seen) == 1 else read())

    seen: list = []
    monkeypatch.setattr(share_io, "replace", moved)
    assert isinstance(a.push(5), LockLost)
    verify_dir(a.shared_dir() / "ckpt-5")


def test_take_over_racing_with_a_release_is_busy_061_r5(tmp_path, monkeypatch):
    from uranium.storage import lock as lockmod

    a = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    monkeypatch.setattr(lockmod, "time", SimpleNamespace(sleep=lambda _: a.path().unlink()))
    with pytest.raises(LockBusy):
        Run.acquire(cfg(tmp_path, "pc-b"), "run1", True)
    monkeypatch.undo()
    assert Run.acquire(cfg(tmp_path, "pc-b"), "run1").heartbeat() == Held()


def gate_run(tmp_path, steps=(1, 2)) -> Run:
    run = Run.acquire(cfg(tmp_path, "pc-a"), "run1")
    for step in steps:
        d = run.stage_dir(step)
        (d / "model.safetensors").write_text(f"weights {step}")
        (d / "optim.safetensors").write_text(f"optim {step}")
        (d / "train_state.json").write_text(json.dumps({"step": step}))
        run.seal(step)
        assert run.push(step) == Pushed()
    return run


def test_061_r6_keep_gate_needs_no_lock_and_repeats_only_for_the_same_checkpoint(tmp_path, monkeypatch, capsys):
    run = gate_run(tmp_path)
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache-b"))
    monkeypatch.setenv("URANIUM_HOST_NAME", "pc-b")
    args = ["--run", "run1", "--step", "1", "--name", "mix-end"]
    assert keep_main(args) == 0 and run.heartbeat() == Held(), "the trainer keeps its lock"
    path = capsys.readouterr().out.strip()
    assert path == "checkpoints/run1/gate/mix-end" and is_kept(path)
    dst = tmp_path / "shared" / path
    assert verify_dir(dst).files == Manifest.read(run.shared_dir() / ckpt_name(1)).files
    before = {p.name: p.stat().st_mtime_ns for p in dst.iterdir()}
    assert keep_main(args) == 0 and {p.name: p.stat().st_mtime_ns for p in dst.iterdir()} == before
    assert keep_main([*args[:3], "2", *args[4:]]) == 2 and "another checkpoint" in capsys.readouterr().err
    shutil.rmtree(run.shared_dir() / ckpt_name(1))
    assert keep_main(args) == 0, "the source may be pruned after the copy"
    assert keep_main([*args[:3], "7", *args[4:]]) == 2 and "not 7" in capsys.readouterr().err
    (dst / "model.safetensors").write_text("weights X")
    assert keep_main(args) == 2 and "does not match" in capsys.readouterr().err
    assert keep_main(["--run", "none", "--step", "1", "--name", "x"]) == 2
    assert not (tmp_path / "shared" / "checkpoints" / "none").exists()
    with pytest.raises(ValueError, match="unfinished copy"):
        keep_gate(run.shared_dir(), 2, "a.tmp-b", "pc-b")


def test_061_r6_keep_gate_continues_an_interrupted_copy(tmp_path, monkeypatch):
    run = gate_run(tmp_path)
    copied: list[str] = []
    real = shutil.copyfile

    def copy(src, dst, die=None):
        if Path(src).name == die:
            Path(dst).write_text("half")
            raise KeyboardInterrupt
        copied.append(Path(src).name)
        return real(src, dst)

    monkeypatch.setattr(manifest.shutil, "copyfile", lambda s, d: copy(s, d, "optim.safetensors"))
    with pytest.raises(KeyboardInterrupt):
        keep_gate(run.shared_dir(), 1, "g", "pc-b")
    left = os.listdir(run.shared_dir() / "gate")
    assert len(left) == 1 and not is_kept(f"checkpoints/run1/gate/{left[0]}")
    assert not (run.shared_dir() / "gate" / left[0] / "manifest.json").exists(), "an unfinished copy has no manifest"
    first = list(copied)
    copied.clear()
    monkeypatch.setattr(manifest.shutil, "copyfile", copy)
    dst = keep_gate(run.shared_dir(), 1, "g", "pc-b")
    assert first and not set(first) & set(copied), "finished files are not copied again"
    assert verify_dir(dst).files == Manifest.read(run.shared_dir() / ckpt_name(1)).files
    assert os.listdir(run.shared_dir() / "gate") == ["g"]


@pytest.mark.parametrize("gone", ["model.safetensors", "all"])
def test_061_r6_keep_gate_keeps_nothing_when_the_source_is_pruned_during_the_copy(tmp_path, monkeypatch, gone):
    run = gate_run(tmp_path)
    src = run.shared_dir() / ckpt_name(1)
    real = shutil.copyfile

    def copy(s, d):
        if gone == "all":
            shutil.rmtree(src, ignore_errors=True)
        else:
            (src / gone).unlink(missing_ok=True)
        return real(s, d)

    monkeypatch.setattr(manifest.shutil, "copyfile", copy)
    with pytest.raises(FileNotFoundError):
        keep_gate(run.shared_dir(), 1, "g", "pc-b")
    assert not (run.shared_dir() / "gate" / "g").exists()
    with pytest.raises(FileNotFoundError):
        keep_gate(run.shared_dir(), 1, "g", "pc-b")
    assert not (run.shared_dir() / "gate" / "g").exists()


def test_061_r6_is_kept_paths(tmp_path):
    for p in ("checkpoints/r/half/stage1-half1-ckpt-5", "checkpoints/r/gate/g", "checkpoints/r/promoted/x"):
        assert is_kept(p) and is_kept(str(tmp_path / p), tmp_path)
    for p in ("checkpoints/r/ckpt-5", "checkpoints/r/gate", "checkpoints/r/gate/g.tmp-ckpt-5-pc", "checkpoints/r/gate/..", "checkpoints/r/gate/g/x", "x"):
        assert not is_kept(p)


def test_061_r6_keep_gate_finishes_a_complete_copy_after_the_source_is_pruned(tmp_path, monkeypatch):
    run = gate_run(tmp_path)
    real = share_io.replace

    def stop_before_rename(src, dst):
        if Path(dst).name == "g":
            raise KeyboardInterrupt
        real(src, dst)

    monkeypatch.setattr(share_io, "replace", stop_before_rename)
    with pytest.raises(KeyboardInterrupt):
        keep_gate(run.shared_dir(), 1, "g", "pc-b")
    monkeypatch.setattr(share_io, "replace", real)
    want = Manifest.read(run.shared_dir() / ckpt_name(1)).files
    shutil.rmtree(run.shared_dir() / ckpt_name(1))
    assert verify_dir(keep_gate(run.shared_dir(), 1, "g", "pc-b")).files == want
    assert os.listdir(run.shared_dir() / "gate") == ["g"]


def test_061_r6_keep_gate_refuses_stray_files_and_reads_back_from_the_server(tmp_path, monkeypatch):
    run = gate_run(tmp_path)
    tmp = run.shared_dir() / "gate" / "g.tmp-ckpt-1-pc-b"
    tmp.mkdir(parents=True)
    (tmp / "old.bin").write_text("x")
    with pytest.raises(ManifestMismatch, match="delete that folder"):
        keep_gate(run.shared_dir(), 1, "g", "pc-b")
    assert not (run.shared_dir() / "gate" / "g").exists()
    (tmp / "old.bin").unlink()
    real = share_io.read_uncached_with

    def damaged(path, each):
        each(b"?")
        return real(path, each)

    monkeypatch.setattr(share_io, "read_uncached_with", damaged)
    with pytest.raises(ManifestMismatch, match="on the share"):
        keep_gate(run.shared_dir(), 1, "g", "pc-b")
    assert not (run.shared_dir() / "gate" / "g").exists()


def test_061_r6_keep_gate_another_host_finished_first(tmp_path, monkeypatch):
    run = gate_run(tmp_path)
    real = share_io.replace
    other = {"done": False}

    def late(src, dst):
        if Path(dst).name == "g" and not other["done"]:
            other["done"] = True
            keep_gate(run.shared_dir(), 1, "g", "pc-c")
            raise PermissionError("the folder exists")
        real(src, dst)

    monkeypatch.setattr(share_io, "replace", late)
    dst = keep_gate(run.shared_dir(), 1, "g", "pc-b")
    assert other["done"] and verify_dir(dst) and os.listdir(run.shared_dir() / "gate") == ["g"]


def test_061_r6_keep_gate_does_not_call_a_lost_share_pruned(tmp_path):
    with pytest.raises(OSError) as e:
        keep_gate(tmp_path / "away" / "checkpoints" / "run1", 1, "g", "pc-b")
    assert "pruned" not in str(e.value)
