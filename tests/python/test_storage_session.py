import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from storage_fake_train import FakeTrainer, kill_tree
from uranium.storage import share_io, stop, status
from uranium.storage.config import StorageConfig
from uranium.storage.lock import peek_lock
from uranium.storage.run import Deferred, Run, ckpt_name
from uranium.storage.session import EXIT_LOCK_BUSY, EXIT_REFUSED, EXIT_YIELDED, TrainSession
from uranium.storage.yields import request_yield

SCRIPT = Path(__file__).with_name("storage_fake_train.py")


def cfg(root: Path, host: str, **kw) -> StorageConfig:
    (root / "shared" / "checkpoints").mkdir(parents=True, exist_ok=True)
    return StorageConfig(root / "shared", root / f"cache-{host}", host, **kw)


def session(c: StorageConfig, total=20, every=5) -> TrainSession:
    return TrainSession(c, "r", total, every, 0, {"backend": "cpu", "precision": "f32"}, tag="t")


def uninterrupted(total: int) -> str:
    t = FakeTrainer()
    while t.step < total:
        t.train()
    return t.digest


def final_state(c: StorageConfig) -> dict:
    run_dir = c.shared / "checkpoints" / "r"
    latest = (run_dir / "LATEST").read_text().strip()
    return json.loads((run_dir / latest / "train_state.json").read_text())


@pytest.fixture(autouse=True)
def no_stop(monkeypatch):
    monkeypatch.setattr(stop, "_state", None)


def test_session_runs_to_done_and_releases_061_r3_r13(tmp_path):
    c = cfg(tmp_path, "pc-a")
    t = FakeTrainer()
    assert session(c).train(t) == 0
    assert status.is_done(c, "r")
    assert peek_lock(c, "r") is None
    st = final_state(c)
    assert (st["step"], st["digest"]) == (20, uninterrupted(20))
    ev = [(l["event"], l["step"]) for l in status.read_devices(c, "r")]
    assert ev == [("start", 0), ("checkpoint", 5), ("checkpoint", 10), ("checkpoint", 15), ("checkpoint", 20), ("stop", 20)]


def test_start_check_sees_new_or_resumed_and_refusal_releases_031(tmp_path):
    c = cfg(tmp_path, "pc-a")
    seen = []

    def run(total, why):
        s = session(c, total)
        s.start_check = lambda fresh: seen.append(fresh) or why
        t = FakeTrainer()
        return s.train(t), t.step

    assert run(5, "no map") == (EXIT_REFUSED, 0) and peek_lock(c, "r") is None
    assert run(5, None) == (0, 5)
    assert run(10, "no map") == (EXIT_REFUSED, 0) and peek_lock(c, "r") is None
    assert run(10, None) == (0, 10)
    assert seen == [True, True, False, False]
    assert final_state(c)["digest"] == uninterrupted(10)


def test_resume_after_ctrl_c_is_the_same_run_061_ac1(tmp_path):
    c = cfg(tmp_path, "pc-a")
    t = FakeTrainer()
    s = stop.StopState()
    orig = t.train

    def train():
        ok = orig()
        if t.step == 7:
            s.press()
        return ok

    t.train = train
    stop._state = s
    assert session(c).train(t) == 0
    stop._state = None
    assert not status.is_done(c, "r")
    assert final_state(c)["step"] == 7
    assert peek_lock(c, "r") is None
    c2 = cfg(tmp_path, "pc-b")
    assert session(c2).train(FakeTrainer()) == 0
    st = final_state(c2)
    assert (st["step"], st["digest"]) == (20, uninterrupted(20))


def test_yield_request_checkpoints_and_exits_76_061_r14(tmp_path):
    c = cfg(tmp_path, "low")
    t = FakeTrainer()
    orig = t.train

    def train():
        ok = orig()
        if t.step == 3:
            request_yield(cfg(tmp_path, "high"), "r", 10)
        return ok

    t.train = train
    assert session(c).train(t) == EXIT_YIELDED
    assert final_state(c)["step"] == 3
    assert peek_lock(c, "r") is None
    assert session(cfg(tmp_path, "other")).train(FakeTrainer()) == EXIT_LOCK_BUSY
    h = cfg(tmp_path, "high")
    assert session(h).train(FakeTrainer()) == 0
    assert final_state(h)["digest"] == uninterrupted(20)
    assert not (h.shared / "locks" / "r.yield").exists()


def test_other_pc_lock_is_exit_75_061_ac3(tmp_path):
    Run.acquire(cfg(tmp_path, "pc-a"), "r")
    assert session(cfg(tmp_path, "pc-b")).train(FakeTrainer()) == EXIT_LOCK_BUSY


def test_data_exhausted_ends_the_run_061_r13(tmp_path):
    c = cfg(tmp_path, "pc-a")
    t = FakeTrainer(data=12)
    assert session(c).train(t) == 0
    assert status.is_done(c, "r")
    assert final_state(c)["step"] == 12


def spawn(tmp_path: Path, host: str, total: int, tick: float, *extra: str) -> subprocess.Popen:
    c = cfg(tmp_path, host)
    cmd = [sys.executable, str(SCRIPT), "--shared", str(c.shared), "--cache", str(c.cache), "--host", host, "--run", "r",
           "--total", str(total), "--every", "4", "--tick", str(tick), *extra]
    return subprocess.Popen(cmd, stderr=subprocess.DEVNULL)


def wait_for(what: str, secs: float, f) -> None:
    end = time.monotonic() + secs
    while True:
        try:
            if f():
                return
        except OSError:
            pass
        assert time.monotonic() < end, f"timed out waiting for {what}"
        time.sleep(0.02)


def latest(c: StorageConfig) -> int:
    try:
        return int((c.shared / "checkpoints" / "r" / "LATEST").read_text().strip().removeprefix("ckpt-"))
    except (OSError, ValueError):
        return -1


@pytest.mark.parametrize("unpushed", [False, True])
def test_killed_training_resumes_to_the_same_result_061_ac1_060_ac3(tmp_path, unpushed):
    c = cfg(tmp_path, "pc-a")
    p = spawn(tmp_path, "pc-a", 40, 0.03)
    wait_for("a pushed checkpoint", 60, lambda: latest(c) >= 8)
    if unpushed:
        share_io.replace(c.shared, tmp_path / "away")
        pushed = latest(StorageConfig(tmp_path / "away", c.cache, "pc-a"))
        wait_for("an unpushed checkpoint", 60, lambda: any(int(n[5:]) > pushed for n in os.listdir(c.cache / "checkpoints" / "r") if n.startswith("ckpt-") and n[5:].isdigit()))
    kill_tree(p)
    if unpushed:
        share_io.replace(tmp_path / "away", c.shared)
    before = latest(c)
    assert not status.is_done(c, "r")
    p = spawn(tmp_path, "pc-a", 40, 0.0)
    assert p.wait(timeout=120) == 0
    assert status.is_done(c, "r")
    st = final_state(c)
    assert (st["step"], st["digest"]) == (40, uninterrupted(40))
    starts = [l["step"] for l in status.read_devices(c, "r") if l["event"] == "start"]
    assert len(starts) == 2 and starts[1] >= before
    if unpushed:
        assert starts[1] > before


def test_killed_training_resumes_on_another_pc_with_take_over_061_ac1(tmp_path):
    c = cfg(tmp_path, "pc-a")
    p = spawn(tmp_path, "pc-a", 40, 0.03)
    wait_for("a pushed checkpoint", 60, lambda: latest(c) >= 8)
    kill_tree(p)
    assert spawn(tmp_path, "pc-b", 40, 0.0).wait(timeout=120) == EXIT_LOCK_BUSY
    assert spawn(tmp_path, "pc-b", 40, 0.0, "--take-over").wait(timeout=120) == 0
    st = final_state(c)
    assert (st["step"], st["digest"]) == (40, uninterrupted(40))
    assert status.is_done(c, "r")
    assert final_state(c)["step"] == 40 and (c.shared / "checkpoints" / "r" / ckpt_name(40)).is_dir()


def test_stop_file_defaults_to_local_run_folder_k453(tmp_path):
    c = cfg(tmp_path, "pc-a")
    s = session(c)
    assert s.stop_file == c.cache / "checkpoints" / "r" / "STOP"
    s.stop_file.parent.mkdir(parents=True)
    s.stop_file.write_text("")
    t = FakeTrainer()
    assert s.train(t) == 0 and t.step == 0 and peek_lock(c, "r") is None


class HalfTrainer(FakeTrainer):
    def __init__(self, half: int = 6, **kw):
        super().__init__(**kw)
        self.half = half

    def keep_due_at(self, step):
        if step <= 0 or step % self.half:
            return None
        return f"stage1-half{step // self.half}-ckpt-{step}"


def kept(c: StorageConfig) -> dict:
    d = c.shared / "checkpoints" / "r" / "half"
    if not d.exists():
        return {}
    return {n: json.loads((d / n / "train_state.json").read_text())["digest"] for n in sorted(os.listdir(d))}


def half_digests(*steps: int) -> dict:
    return {f"stage1-half{s // 6}-ckpt-{s}": uninterrupted(s) for s in steps}


def test_half_epoch_checkpoints_kept_never_pruned_041_r14_061_r6(tmp_path):
    c = cfg(tmp_path, "pc-a", keep_latest=1)
    assert session(c).train(HalfTrainer()) == 0
    assert kept(c) == half_digests(6, 12, 18)
    run_dir = c.shared / "checkpoints" / "r"
    assert sorted(n for n in os.listdir(run_dir) if n.startswith("ckpt-")) == ["ckpt-20"]
    ev = [l["step"] for l in status.read_devices(c, "r") if l["event"] == "checkpoint"]
    assert ev == [5, 6, 10, 12, 15, 18, 20]


def test_half_epoch_keep_waits_for_a_deferred_push_041_r14(tmp_path, monkeypatch):
    c = cfg(tmp_path, "pc-a", keep_latest=1)
    orig = Run.push
    failed = []

    def push(self, step, *a, **kw):
        if step == 6 and not failed:
            failed.append(step)
            return Deferred("share down")
        return orig(self, step, *a, **kw)

    monkeypatch.setattr(Run, "push", push)
    assert session(c).train(HalfTrainer()) == 0
    assert failed == [6]
    assert kept(c) == half_digests(6, 12, 18)


def test_half_epoch_keep_after_restart_041_r14_041_r40(tmp_path, monkeypatch):
    c = cfg(tmp_path, "pc-a", keep_latest=1)
    orig = Run.keep_half
    calls = []

    def keep_half(self, step, name):
        calls.append(step)
        if step == 6 and calls.count(6) == 1:
            raise OSError("share hiccup")
        return orig(self, step, name)

    monkeypatch.setattr(Run, "keep_half", keep_half)
    t = HalfTrainer()
    s = stop.StopState()
    inner = t.train

    def train():
        ok = inner()
        if t.step == 6:
            s.press()
        return ok

    t.train = train
    stop._state = s
    assert session(c).train(t) == 0
    stop._state = None
    assert final_state(c)["step"] == 6 and kept(c) == {}
    c2 = cfg(tmp_path, "pc-b", keep_latest=1)
    t2 = HalfTrainer()
    assert session(c2).train(t2) == 0
    assert calls == [6, 6, 12, 18]
    assert kept(c2) == half_digests(6, 12, 18)
    assert final_state(c2)["digest"] == uninterrupted(20)


def _stop_at(t, step: int) -> stop.StopState:
    s = stop.StopState()
    inner = t.train

    def train():
        ok = inner()
        if t.step == step:
            s.press()
        return ok

    t.train = train
    return s


def test_unkept_half_epoch_checkpoint_on_share_kept_after_restart_041_r14(tmp_path, monkeypatch):
    c = cfg(tmp_path, "pc-a", keep_latest=1)
    orig = Run.keep_half

    def broken(self, step, name):
        raise OSError("share hiccup")

    monkeypatch.setattr(Run, "keep_half", broken)
    t = HalfTrainer()
    stop._state = _stop_at(t, 10)
    assert session(c).train(t) == 0
    stop._state = None
    assert final_state(c)["step"] == 10 and kept(c) == {}
    assert (c.shared / "checkpoints" / "r" / "ckpt-6").exists()
    monkeypatch.setattr(Run, "keep_half", orig)
    c2 = cfg(tmp_path, "pc-b", keep_latest=1)
    assert session(c2).train(HalfTrainer()) == 0
    assert kept(c2) == half_digests(6, 12, 18)


def test_unpushed_half_epoch_checkpoint_in_cache_kept_after_restart_041_r14(tmp_path, monkeypatch):
    c = cfg(tmp_path, "pc-a", keep_latest=1)
    orig = Run.push

    def push(self, step, *a, **kw):
        if step == 6:
            return Deferred("share down")
        return orig(self, step, *a, **kw)

    monkeypatch.setattr(Run, "push", push)
    t = HalfTrainer()
    stop._state = _stop_at(t, 10)
    assert session(c).train(t) == 0
    stop._state = None
    assert final_state(c)["step"] == 10 and kept(c) == {}
    assert not (c.shared / "checkpoints" / "r" / "ckpt-6").exists()
    assert (c.cache / "checkpoints" / "r" / "ckpt-6").exists()
    monkeypatch.setattr(Run, "push", orig)
    assert session(c).train(HalfTrainer()) == 0
    assert kept(c) == half_digests(6, 12, 18)


def test_cache_checkpoint_outside_the_lineage_not_kept_after_restart_041_r14_061_r11(tmp_path, monkeypatch):
    import shutil

    old = cfg(tmp_path / "old", "pc-a")
    t_old = HalfTrainer(seed=8)
    stop._state = _stop_at(t_old, 6)
    assert session(old).train(t_old) == 0
    stop._state = None
    c = cfg(tmp_path, "pc-a", keep_latest=1)
    orig = Run.push

    def push(self, step, *a, **kw):
        if step == 6:
            return Deferred("share down")
        return orig(self, step, *a, **kw)

    monkeypatch.setattr(Run, "push", push)
    t = HalfTrainer()
    stop._state = _stop_at(t, 10)
    assert session(c).train(t) == 0
    stop._state = None
    stale = c.cache / "checkpoints" / "r" / "ckpt-6"
    shutil.rmtree(stale)
    shutil.copytree(old.cache / "checkpoints" / "r" / "ckpt-6", stale)
    monkeypatch.setattr(Run, "push", orig)
    assert session(c).train(HalfTrainer()) == 0
    assert kept(c) == half_digests(12, 18)
    assert not (c.shared / "checkpoints" / "r" / "ckpt-6").exists()
    assert final_state(c)["digest"] == uninterrupted(20)


def _async(monkeypatch, on: bool = True) -> None:
    from uranium.storage import session as sm

    monkeypatch.setenv(sm.ASYNC_PUSH, "on" if on else "off")


def _push_threads(monkeypatch) -> list:
    import threading

    seen = []
    orig = Run.push

    def push(self, step, *a, **kw):
        seen.append((step, threading.current_thread().name.startswith("ckpt-push")))
        return orig(self, step, *a, **kw)

    monkeypatch.setattr(Run, "push", push)
    return seen


@pytest.mark.parametrize("on", [False, True])
def test_async_push_same_run_and_events_061_r4(tmp_path, monkeypatch, on):
    _async(monkeypatch, on)
    seen = _push_threads(monkeypatch)
    c = cfg(tmp_path, "pc-a", keep_latest=1)
    assert session(c).train(HalfTrainer()) == 0
    assert status.is_done(c, "r") and peek_lock(c, "r") is None
    st = final_state(c)
    assert (st["step"], st["digest"]) == (20, uninterrupted(20))
    assert kept(c) == half_digests(6, 12, 18)
    ev = [(l["event"], l["step"]) for l in status.read_devices(c, "r")]
    assert ev == [("start", 0)] + [("checkpoint", s) for s in (5, 6, 10, 12, 15, 18, 20)] + [("stop", 20)]
    assert seen == [(s, on) for s in (5, 6, 10, 12, 15, 18, 20)]


def test_async_push_trains_on_during_the_push_061_r4(tmp_path, monkeypatch):
    import threading

    _async(monkeypatch)
    c = cfg(tmp_path, "pc-a")
    t = FakeTrainer()
    went_on = threading.Event()
    inner = t.train

    def train():
        ok = inner()
        if t.step == 7:
            went_on.set()
        return ok

    t.train = train
    orig = Run.push
    waited = []

    def push(self, step, *a, **kw):
        if step == 5:
            waited.append(went_on.wait(30))
        return orig(self, step, *a, **kw)

    monkeypatch.setattr(Run, "push", push)
    assert session(c).train(t) == 0
    assert waited == [True]
    assert final_state(c)["digest"] == uninterrupted(20)
    ev = [(l["event"], l["step"]) for l in status.read_devices(c, "r") if l["event"] == "checkpoint"]
    assert ev == [("checkpoint", s) for s in (5, 10, 15, 20)]


def test_async_push_error_raised_in_the_training_thread_061_r4(tmp_path, monkeypatch):
    _async(monkeypatch)
    c = cfg(tmp_path, "pc-a")
    orig = Run.push

    def push(self, step, *a, **kw):
        if step == 10:
            raise RuntimeError("push boom")
        return orig(self, step, *a, **kw)

    monkeypatch.setattr(Run, "push", push)
    t = FakeTrainer()
    s = session(c)
    with pytest.raises(RuntimeError, match="push boom"):
        s.train(t)
    assert 10 < t.step <= 15 and s._pending is None and s._pool is None
    assert latest(c) == 5


def test_async_push_lock_lost_stops_without_release_061_r4_r11(tmp_path, monkeypatch):
    from uranium.storage.run import LockLost

    _async(monkeypatch)
    c = cfg(tmp_path, "pc-a")
    orig = Run.push

    def push(self, step, *a, **kw):
        if step == 10:
            return LockLost(self.me)
        return orig(self, step, *a, **kw)

    monkeypatch.setattr(Run, "push", push)
    t = FakeTrainer()
    assert session(c).train(t) == 0
    assert 10 < t.step <= 15 and latest(c) == 5
    stops = [l for l in status.read_devices(c, "r") if l["event"] == "stop"]
    assert stops[-1]["reason"] == "lock lost"


def test_async_push_bad_value_refused(monkeypatch):
    from uranium.storage import session as sm

    monkeypatch.setenv(sm.ASYNC_PUSH, "yes")
    with pytest.raises(ValueError):
        sm.async_push_on()


def test_async_push_default_on_061_r4(monkeypatch):
    from uranium.storage import session as sm

    monkeypatch.delenv(sm.ASYNC_PUSH, raising=False)
    assert sm.async_push_on()
    monkeypatch.setenv(sm.ASYNC_PUSH, "off")
    assert not sm.async_push_on()


def test_async_push_recorded_in_kernels_meta_061_r4(monkeypatch):
    from uranium import device as dv
    from uranium.storage import session as sm

    assert sm.ASYNC_PUSH in dv.IMPL_SWITCHES
    monkeypatch.setenv(sm.ASYNC_PUSH, "on")
    assert f"{sm.ASYNC_PUSH}=on" in dv.impl_settings()
    monkeypatch.setenv(sm.ASYNC_PUSH, "off")
    assert f"{sm.ASYNC_PUSH}=off" in dv.impl_settings()
