import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest

from storage_fake_train import FakeTrainer, kill_tree
from uranium.storage import status
from uranium.storage.config import StorageConfig
from uranium.storage.lock import Held, LockBusy, LockInfo, Lost, TakeOver, peek_lock
from uranium.storage.run import Run
from uranium.storage.watch import Absent, ContentObserver, Expired, Fresh, Unknown
from uranium.storage.yields import clear_yield, read_yield, request_yield, yield_by_other
from uranium.worker import queue as wq
from uranium.worker.supervise import (EXIT_DEVICE_FATAL, Exited, Fatal, GiveUp, Hung, Liveness, Restart, Stop, SuperviseArgs,
                                      Watch, decide, fatal_match)


def local_cfg(root: Path, host: str) -> StorageConfig:
    return StorageConfig(root / "shared", root / f"cache-{host}", host, shared_local=True)


def wargs(queue: Path, priority: int) -> wq.WorkerArgs:
    return wq.WorkerArgs(queue, "cpu", priority, True, 0.1, 60.0, SuperviseArgs(3, 3600.0, 0.01, 600.0))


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


class Fake:
    def __init__(self, cfg, target, tick, owners, events, stop, lock):
        self.cfg, self.target, self.tick = cfg, target, tick
        self.owners, self.events, self.stop, self.lock = owners, events, stop, lock

    def event(self, e):
        with self.lock:
            self.events.append(e)

    def launch(self, r, d, take):
        me = self.cfg.host
        try:
            run = Run(self.cfg, r.id, take)
        except LockBusy:
            return Exited(75)
        y = read_yield(self.cfg, r.id)
        if y is not None and y.host != me:
            run.release()
            return Exited(75)
        if y is not None:
            clear_yield(self.cfg, r.id)
        with self.lock:
            other = self.owners.get(r.id)
            assert other is None, f"{me} took {r.id} while {other} owned it"
            self.owners[r.id] = me
        progress = self.cfg.shared / "checkpoints" / r.id / "fake_step"
        try:
            step = int(progress.read_text().strip())
        except (OSError, ValueError):
            step = 0
        self.event(f"{me} start {r.id} at {step}")

        def end(why, code):
            with self.lock:
                self.owners.pop(r.id, None)
            self.event(f"{me} {why} {r.id} at {step}")
            run.release()
            return Exited(code)

        while True:
            if step >= self.target:
                status.mark_done(self.cfg, r.id, step)
                return end("done", 0)
            time.sleep(self.tick)
            step += 1
            progress.write_text(str(step))
            run.heartbeat()
            if self.stop.is_set():
                return end("stopped", 0)
            if yield_by_other(self.cfg, r.id) is not None:
                return end("yielded", 76)


def spawn_worker(cfg, a, launcher, stop: threading.Event, notes: list) -> threading.Thread:
    def body():
        def wait(d):
            time.sleep(d)
            return not stop.is_set()

        wq.work(cfg, a, launcher, stop.is_set, notes.append, wait)

    t = threading.Thread(target=body, daemon=True)
    t.start()
    return t


def test_two_workers_share_a_queue_061_ac8(tmp_path):
    (tmp_path / "shared").mkdir()
    queue = tmp_path / "queue.toml"
    queue.write_text('[[run]]\nid = "c"\n')
    owners, events, notes, lock = {}, [], [], threading.Lock()

    def has(e):
        with lock:
            return any(x.startswith(e) for x in events)

    def spawn(host, priority, stop):
        fake = Fake(local_cfg(tmp_path, host), 60, 0.04, owners, events, stop, lock)
        return spawn_worker(local_cfg(tmp_path, host), wargs(queue, priority), fake, stop, notes)

    low_stop = threading.Event()
    low = spawn("low", 0, low_stop)
    wait_for("low to start c", 10, lambda: has("low start c"))
    high_stop = threading.Event()
    high = spawn("high", 10, high_stop)
    wait_for("low to yield", 10, lambda: has("low yielded c"))
    wait_for("high to take c", 10, lambda: has("high start c"))
    time.sleep(0.3)
    high_stop.set()
    high.join()
    wait_for("c done", 20, lambda: status.is_done(local_cfg(tmp_path, "low"), "c"))
    low_stop.set()
    low.join()
    names = [e.split(" at ")[0] for e in events]
    assert names == ["low start c", "low yielded c", "high start c", "high stopped c", "low start c", "low done c"], events
    steps = [int(e.rsplit(" ", 1)[1]) for e in events]
    assert steps == sorted(steps) and steps[-1] == 60
    assert read_yield(local_cfg(tmp_path, "low"), "c") is None
    assert peek_lock(local_cfg(tmp_path, "low"), "c") is None


def test_two_workers_two_runs_at_once_061_ac8(tmp_path):
    (tmp_path / "shared").mkdir()
    queue = tmp_path / "queue.toml"
    queue.write_text('[[run]]\nid = "a"\n[[run]]\nid = "b"\n')
    owners, events, notes, lock = {}, [], [], threading.Lock()
    both = threading.Event()
    stops = [threading.Event(), threading.Event()]
    hs = []
    for host, st in zip(["pc1", "pc2"], stops):
        fake = Fake(local_cfg(tmp_path, host), 25, 0.04, owners, events, st, lock)
        hs.append(spawn_worker(local_cfg(tmp_path, host), wargs(queue, 1), fake, st, notes))
    c = local_cfg(tmp_path, "check")

    def done():
        with lock:
            if len(owners) == 2:
                both.set()
        return status.is_done(c, "a") and status.is_done(c, "b")

    wait_for("both runs done", 30, done)
    for st in stops:
        st.set()
    for h in hs:
        h.join()
    assert both.is_set(), events
    sa = [e.split(" ")[0] for e in events if " start a " in e]
    sb = [e.split(" ")[0] for e in events if " start b " in e]
    assert (len(sa), len(sb)) == (1, 1) and sa[0] != sb[0], events


def q(text: str) -> wq.Queue:
    return wq.Queue.parse(text)


def picked_id(p):
    return None if p.pick is None else p.pick.run.id


def test_init_run_not_done_is_not_taken_061_r13(tmp_path):
    c = local_cfg(tmp_path, "me")
    (tmp_path / "shared" / "checkpoints").mkdir(parents=True)
    qq = q('[[run]]\nid = "s1"\n[[run]]\nid = "s2"\nstage = "s2"\ninit_run = "s1"\n')
    s1 = Run.acquire(local_cfg(tmp_path, "other"), "s1")
    obs = wq.Observers()
    assert wq.pick(c, qq, {}, obs, time.monotonic()).pick is None
    s1.release()
    assert picked_id(wq.pick(c, qq, {}, obs, time.monotonic())) == "s1"
    assert wq.pick(c, qq, {"s1": time.monotonic()}, obs, time.monotonic()).pick is None
    status.mark_done(c, "s1", 10)
    assert picked_id(wq.pick(c, qq, {}, obs, time.monotonic())) == "s2"


def test_unknown_share_state_takes_nothing_061_r13(tmp_path):
    c = local_cfg(tmp_path, "me")
    qq = q('[[run]]\nid = "r"\n[[run]]\nid = "s"\n')
    obs = wq.Observers()
    with pytest.raises(OSError):
        wq.pick(c, qq, {}, obs, time.monotonic())
    locks = tmp_path / "shared" / "locks"
    (tmp_path / "shared" / "checkpoints").mkdir(parents=True)
    locks.mkdir()
    (locks / "r.json").write_bytes(b"{")
    p = wq.pick(c, qq, {}, obs, time.monotonic())
    assert picked_id(p) == "s" and [i for i, _ in p.unknown] == ["r"]
    (locks / "r.json").unlink()
    (locks / "r.yield").write_bytes(b"not json")
    p = wq.pick(c, qq, {}, obs, time.monotonic())
    assert (picked_id(p), len(p.unknown)) == ("s", 1)
    (locks / "r.yield").unlink()
    assert picked_id(wq.pick(c, qq, {}, obs, time.monotonic())) == "r"


def test_yield_request_expires_on_the_own_clock_061_r14(tmp_path):
    c = local_cfg(tmp_path, "me")
    (tmp_path / "shared" / "checkpoints").mkdir(parents=True)
    qq = q('[[run]]\nid = "r"\n')
    other = local_cfg(tmp_path, "other")
    request_yield(other, "r", 5)
    path = tmp_path / "shared" / "locks" / "r.yield"
    t = time.time() - 7200
    os.utime(path, (t, t))
    obs = wq.Observers()
    t0 = time.monotonic()
    for m in [0, 10, 20, 29]:
        p = wq.pick(c, qq, {}, obs, t0 + m * 60)
        assert p.pick is None and not p.expired, m
    p = wq.pick(c, qq, {}, obs, t0 + 30 * 60)
    assert p.expired == [("r", "other")]
    assert read_yield(c, "r") is None
    assert picked_id(wq.pick(c, qq, {}, obs, t0 + 31 * 60)) == "r"
    request_yield(other, "r", 5)
    assert wq.pick(c, qq, {}, obs, t0 + 40 * 60).pick is None


def test_manual_runs_are_not_asked_to_yield_061_r14(tmp_path):
    c = local_cfg(tmp_path, "fast")
    (tmp_path / "shared" / "checkpoints").mkdir(parents=True)
    qq = q('[[run]]\nid = "r"\n')
    slow = local_cfg(tmp_path, "slow")
    Run.acquire(slow, "r")
    assert wq.preempt_target(c, qq, 10, {}) is None
    status.write_worker(slow, 0, "rocm", None)
    assert wq.preempt_target(c, qq, 10, {}) is None
    status.write_worker(slow, 0, "rocm", "other")
    assert wq.preempt_target(c, qq, 10, {}) is None
    status.write_worker(slow, 0, "rocm", "r")
    assert wq.preempt_target(c, qq, 10, {}).id == "r"
    assert wq.preempt_target(c, qq, 0, {}) is None
    assert wq.preempt_target(c, qq, 10, {"r": time.monotonic()}) is None


class Instant0:
    def __init__(self, cfg):
        self.cfg = cfg
        self.started = []

    def launch(self, r, d, take):
        run = Run(self.cfg, r.id, take)
        self.started.append(r.id)
        status.mark_done(self.cfg, r.id, 1)
        run.release()
        return Exited(0)


def test_slow_poll_is_refused_061_r5(tmp_path):
    c = local_cfg(tmp_path, "me")
    a = wargs(tmp_path / "queue.toml", 1)
    a.poll = c.stale_after / 2
    with pytest.raises(ValueError, match="--poll-seconds"):
        wq.work(c, a, Instant0(c), lambda: False, lambda m: None, lambda d: False)


class Busy:
    def __init__(self):
        self.calls = 0

    def launch(self, r, d, take):
        self.calls += 1
        return Exited(75)


def test_request_removed_when_the_child_does_not_take_the_run_061_r14(tmp_path):
    c = local_cfg(tmp_path, "high")
    (tmp_path / "shared" / "checkpoints").mkdir(parents=True)
    queue = tmp_path / "queue.toml"
    queue.write_text('[[run]]\nid = "a"\n')
    low = local_cfg(tmp_path, "low")
    status.write_worker(low, 0, "rocm", "a")
    lk = Run.acquire(low, "a")
    busy, notes, stop = Busy(), [], threading.Event()
    w = spawn_worker(c, wargs(queue, 10), busy, stop, notes)
    wait_for("request", 10, lambda: read_yield(c, "a") is not None)
    lk.release()
    wait_for("child ran", 10, lambda: busy.calls >= 1)
    stop.set()
    w.join()
    assert read_yield(c, "a") is None, notes


class Outage:
    def __init__(self, cfg, away):
        self.cfg, self.away, self.calls = cfg, away, 0

    def launch(self, r, d, take):
        n = self.calls
        self.calls += 1
        if n < 4:
            rename_retry(self.cfg.shared, self.away)
            return Exited(1)
        status.mark_done(self.cfg, r.id, 1)
        return Exited(0)


def rename_retry(a: Path, b: Path) -> None:
    for _ in range(200):
        if b.exists():
            shutil.rmtree(b, ignore_errors=True)
        try:
            os.replace(a, b)
            return
        except OSError:
            time.sleep(0.01)
    raise AssertionError(f"could not rename {a} to {b}")


def test_share_outage_keeps_the_worker_alive_061_r13(tmp_path):
    c = local_cfg(tmp_path, "me")
    (tmp_path / "shared").mkdir()
    away = tmp_path / "shared-away"
    queue = tmp_path / "queue.toml"
    notes, stop = [], threading.Event()
    a = wargs(queue, 1)
    a.supervise.max_restarts = 1
    a.poll = 0.05
    launcher = Outage(c, away)
    w = spawn_worker(c, a, launcher, stop, notes)
    time.sleep(0.3)
    assert w.is_alive()
    queue.write_text('[[run]]\nid = "r"\n')

    def restore():
        while not stop.is_set():
            if away.exists():
                time.sleep(0.15)
                rename_retry(away, c.shared)
            time.sleep(0.01)

    rt = threading.Thread(target=restore, daemon=True)
    rt.start()

    def done():
        try:
            return status.is_done(c, "r")
        except OSError:
            return False

    wait_for("r done", 30, done)
    stop.set()
    w.join()
    rt.join()
    assert launcher.calls == 5, notes
    assert any("queue unreadable" in n for n in notes), notes
    assert any("not counted as a restart" in n for n in notes), notes
    assert not any("skipping it for an hour" in n for n in notes), notes


def lk(host, beat):
    return LockInfo(host, 7, 1, beat)


def test_expiry_is_watched_on_the_own_clock_061_ac3():
    stale = 600.0
    o = ContentObserver()

    def obs(v, s):
        return o.watch("r", v, s, stale)

    for s in [0, 299, 598]:
        assert isinstance(obs(lk("pc", 100), s), Fresh)
    assert obs(lk("pc", 100), 600) == Expired(lk("pc", 100))
    assert isinstance(obs(lk("pc", 160), 660), Fresh)
    assert isinstance(obs(lk("pc", 160), 900), Fresh)
    assert isinstance(obs(OSError("share gone"), 1000), Unknown)
    for s in [1100, 1500, 1750, 2000, 2099]:
        assert isinstance(obs(lk("pc", 160), s), Fresh)
    assert isinstance(obs(lk("pc", 160), 2100), Expired)
    assert obs(None, 2101) == Absent()


def test_auto_take_over_ignores_file_times_061_ac3(tmp_path):
    c = local_cfg(tmp_path, "me")
    (tmp_path / "shared" / "checkpoints").mkdir(parents=True)
    qq = q('[[run]]\nid = "r"\n')
    other = Run.acquire(local_cfg(tmp_path, "other"), "r")
    path = other.lock_path()

    def set_mtime(age):
        t = time.time() - age
        os.utime(path, (t, t))

    t0 = time.monotonic()
    obs = wq.Observers()
    set_mtime(3600)
    assert wq.pick(c, qq, {}, obs, t0).pick is None
    set_mtime(0)
    assert wq.pick(c, qq, {}, obs, t0 + 240).pick is None
    assert wq.pick(c, qq, {}, obs, t0 + 480).pick is None
    p = wq.pick(c, qq, {}, obs, t0 + 600).pick
    assert p.take.kind == "if_unchanged"
    time.sleep(1.1)
    assert other.heartbeat() == Held()
    with pytest.raises(LockBusy):
        Run(c, "r", p.take)
    mine = Run(c, "r", TakeOver.if_unchanged(peek_lock(c, "r")))
    assert mine.previous.host == "other"
    hb = other.heartbeat()
    assert isinstance(hb, Lost) and hb.holder.host == "me"


def test_yield_request_is_withdrawn_061_r14(tmp_path):
    (tmp_path / "shared" / "checkpoints").mkdir(parents=True)
    queue = tmp_path / "queue.toml"
    queue.write_text('[[run]]\nid = "a"\n[[run]]\nid = "b"\ninit_run = "pre"\n')
    low = local_cfg(tmp_path, "low")
    status.write_worker(low, 0, "rocm", "a")
    Run.acquire(low, "a")
    high = local_cfg(tmp_path, "high")
    launcher, notes, stop = Instant0(high), [], threading.Event()
    a = wargs(queue, 10)
    a.status_every = 0.1

    def req_on_a():
        y = read_yield(high, "a")
        return y is not None and y.host == "high"

    w = spawn_worker(high, a, launcher, stop, notes)
    wait_for("a yield request", 10, req_on_a)
    t1 = status.read_worker(high, "high").time
    wait_for("status refresh", 5, lambda: (s := status.read_worker(high, "high")) is not None and s.time > t1)
    status.mark_done(high, "pre", 1)
    wait_for("b taken", 10, lambda: "b" in launcher.started)
    wait_for("request withdrawn", 10, lambda: any("withdrew the yield request on a" in n for n in notes))
    wait_for("a asked again", 10, req_on_a)
    stop.set()
    w.join()
    assert not req_on_a()
    assert status.read_worker(high, "high").run is None
    request_yield(low, "a", 0)
    clear_yield(high, "a")
    assert read_yield(high, "a") is not None


def test_queue_file_and_child_args_061_r13(tmp_path):
    qq = q('[defaults]\ndatasets = ["replays/shards/x"]\nconfig = "config/bc.toml"\n[[run]]\nid = "s1"\n[[run]]\nid = "s2"\nstage = "s2"\ninit_run = "s1"\nsteps = 9\ndatasets = ["d"]\ncore = "lstm"\n')
    sh = tmp_path / "sh"
    assert wq.bc_args(qq.run[0], qq.defaults, "cuda", sh, TakeOver()) == ["bc", "--run", "s1", "--backend", "cuda", "--core", "gtrxl", "--config", "config/bc.toml", "--dataset", "replays/shards/x"]
    a = wq.bc_args(qq.run[1], qq.defaults, "cpu", sh, TakeOver.if_unchanged(LockInfo("h", 1, 2, 3)))
    assert a == ["bc", "--run", "s2", "--backend", "cpu", "--core", "lstm", "--config", "config/bc.toml", "--s2", "--init", str(sh / "checkpoints" / "s1"),
                 "--dataset", "d", "--steps", "9", "--take-over-if", '{"host":"h","pid":1,"started":2,"heartbeat":3}']
    assert wq.bc_args(qq.run[0], qq.defaults, "cpu", sh, TakeOver.force())[-1] == "--take-over"
    for bad in ['[[run]]\nid = "a:b"\n', '[[run]]\nconfig = "x"\n', '[[run]]\nid = "a"\nsteps = -1\n']:
        with pytest.raises(ValueError):
            q(bad)


def sargs(**kw) -> SuperviseArgs:
    return SuperviseArgs(**{"max_restarts": 3, "window": 3600.0, "delay": 60.0, "hang": 1800.0, "args": ["bc"], **kw})


def test_restart_policy_060_r6():
    a = sargs()
    assert decide(Exited(0), False, 0, a) == Stop()
    assert decide(Exited(130), False, 0, a) == Stop()
    assert decide(Exited(101), False, 0, a) == Restart(60.0)
    assert decide(Exited(None), False, 1, a) == Restart(120.0)
    assert decide(Hung(), False, 2, a) == Restart(240.0)
    assert decide(Hung(), False, 9, sargs(max_restarts=20)) == Restart(600.0)
    assert decide(Exited(1), False, 3, a) == GiveUp()
    assert decide(Exited(1), True, 0, a) == Stop()
    assert decide(Hung(), True, 0, a) == Stop()


def test_lock_busy_and_yield_are_not_restarted_060_r6():
    assert decide(Exited(75), False, 0, sargs()) == Stop()
    assert decide(Exited(76), False, 0, sargs()) == Stop()


def test_fatal_endings_restart_like_a_crash_060_r6_060_ac6():
    a = sargs()
    assert EXIT_DEVICE_FATAL == 70
    assert decide(Exited(70), False, 0, a) == Restart(60.0)
    assert decide(Fatal(), False, 1, a) == Restart(120.0)
    assert decide(Fatal(), False, 3, a) == GiveUp()
    assert decide(Exited(70), False, 3, a) == GiveUp()
    assert decide(Fatal(), True, 0, a) == Stop()


def test_progress_file_alone_is_progress_060_ac6():
    hang = 30 * 60.0

    def at(m):
        return m * 60.0

    l = Liveness(0.0, True, 100)
    for m in range(1, 40):
        l.line(at(m))
        l.file(100, at(m))
    assert not l.hung(at(29), hang) and l.hung(at(30), hang)
    l = Liveness(0.0, True, 100)
    l.file(160, at(20))
    assert not l.hung(at(49), hang) and l.hung(at(50), hang)
    l.file(160, at(45))
    assert l.hung(at(50), hang)
    l = Liveness(0.0, True, None)
    l.file(None, at(10))
    assert l.hung(at(30), hang)
    l.file(5, at(25))
    assert not l.hung(at(54), hang) and l.hung(at(55), hang)
    l = Liveness(0.0, False)
    l.line(at(20))
    assert not l.hung(at(49), hang) and l.hung(at(50), hang)


def test_fatal_patterns_match_060_ac6():
    p = [re.compile("illegal memory access"), re.compile(r"^Sticky error")]
    line = '[infer] main@db6f05ce3992: AcceleratorError("CUDA error: an illegal memory access was encountered'
    assert fatal_match(p, line).pattern == "illegal memory access"
    assert fatal_match(p, "Sticky error detected").pattern == r"^Sticky error"
    assert fatal_match(p, "[rl] note: Sticky error is mentioned mid-line") is None
    assert fatal_match(p, "[rl] checkpoint ckpt-7307566 Pushed") is None
    assert fatal_match([], line) is None


def py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_watched_children_fatal_line_and_progress_file_060_ac6(tmp_path):
    w = Watch("test", ctrl_c=False)
    fatal = [re.compile("illegal memory access")]
    t = time.monotonic()
    e = w.watch_child(py("import sys,time\nprint('step 1', file=sys.stderr, flush=True)\nprint('CUDA error: an illegal memory access was encountered', file=sys.stderr, flush=True)\ntime.sleep(30)"),
                      600.0, None, fatal, 0.05)
    assert e == Fatal() and time.monotonic() - t < 10
    printer = "import sys,time\nwhile True:\n    print('inference failed', file=sys.stderr, flush=True)\n    time.sleep(0.05)"
    t = time.monotonic()
    assert w.watch_child(py(printer), 0.7, tmp_path / "missing.csv", [], 0.05) == Hung()
    assert time.monotonic() - t < 10
    lines = "import sys,time\nfor i in range(20):\n    print('x', file=sys.stderr, flush=True)\n    time.sleep(0.1)"
    assert w.watch_child(py(lines), 0.7, None, [], 0.05) == Exited(0)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_child_runs_in_its_own_process_group_060_r6():
    w = Watch("test", ctrl_c=False)
    holder = {}

    def watch():
        holder["e"] = w.watch_child(["/bin/sleep", "2"], 600.0, None, [], 0.05)

    t = threading.Thread(target=watch)
    t.start()
    wait_for("child", 5, lambda: w.child is not None)
    pid = w.child.pid
    assert os.getpgid(pid) == pid != os.getpgrp()
    os.kill(pid, 9)
    t.join()


WATCHER = """import os, pathlib, sys
from uranium.worker.supervise import Watch
d = pathlib.Path(sys.argv[1])
(d / "watch.pid").write_text(str(os.getpid()))
child = "import os, pathlib, sys, time\\npathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\\ntime.sleep(120)"
Watch("t", ctrl_c=False).watch_child([sys.executable, "-c", child, str(d / "child.pid")], 600.0, None, [], 0.05)
"""


def read_pid(f: Path) -> int | None:
    try:
        return int(f.read_text())
    except (OSError, ValueError):
        return None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object")
def test_child_dies_when_the_watcher_is_force_killed_060_r6(tmp_path):
    import ctypes
    import subprocess
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.WaitForSingleObject.restype = wintypes.DWORD
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / "python"))
    p = subprocess.Popen([sys.executable, "-c", WATCHER, str(tmp_path)], env=env, stderr=subprocess.DEVNULL)
    h = None
    try:
        wait_for("child pid", 30, lambda: read_pid(tmp_path / "child.pid") is not None and read_pid(tmp_path / "watch.pid") is not None)
        h = k.OpenProcess(0x00100000, False, read_pid(tmp_path / "child.pid"))
        assert h, ctypes.get_last_error()
        assert k.WaitForSingleObject(h, 0) == 0x102
        r = subprocess.run(["taskkill", "/F", "/PID", str(read_pid(tmp_path / "watch.pid"))], capture_output=True)
        assert r.returncode == 0, r.stderr
        assert k.WaitForSingleObject(h, 15000) == 0
    finally:
        kill_tree(p)
        if h:
            if k.WaitForSingleObject(h, 0) == 0x102:
                subprocess.run(["taskkill", "/F", "/PID", str(read_pid(tmp_path / "child.pid"))], capture_output=True)
            k.CloseHandle(h)


class ScriptLauncher:
    def __init__(self, cfg, watch, total):
        self.cfg, self.watch, self.total = cfg, watch, total
        self.calls = 0

    def launch(self, r, d, take):
        self.calls += 1
        script = Path(__file__).with_name("storage_fake_train.py")
        cmd = [sys.executable, str(script), "--shared", str(self.cfg.shared), "--cache", str(self.cfg.cache), "--host", self.cfg.host,
               "--run", r.id, "--total", str(self.total), "--every", "4", "--tick", "0.03" if self.calls == 1 else "0"]
        if take.kind == "if_unchanged":
            cmd += ["--take-over-if", take.seen.compact()]
        return self.watch.watch_child(cmd, 600.0, None, [], 0.05)


def test_worker_restarts_a_killed_child_and_resumes_060_r6_061_ac9(tmp_path):
    c = StorageConfig(tmp_path / "shared", tmp_path / "cache", "pc-a")
    (c.shared / "checkpoints").mkdir(parents=True)
    queue = tmp_path / "queue.toml"
    queue.write_text('[[run]]\nid = "r"\n')
    w = Watch("test", ctrl_c=False)
    launcher, notes, stop = ScriptLauncher(c, w, 40), [], threading.Event()
    t = spawn_worker(c, wargs(queue, 1), launcher, stop, notes)
    latest = c.shared / "checkpoints" / "r" / "LATEST"
    wait_for("a pushed checkpoint", 60, lambda: latest.exists() and int(latest.read_text().strip()[5:]) >= 8)
    kill_tree(w.child)
    wait_for("r done", 120, lambda: status.is_done(c, "r"))
    stop.set()
    t.join()
    assert launcher.calls == 2, notes
    assert any("restarting in" in n for n in notes), notes
    st = json.loads((c.shared / "checkpoints" / "r" / latest.read_text().strip() / "train_state.json").read_text())
    ref = FakeTrainer()
    while ref.step < 40:
        ref.train()
    assert (st["step"], st["digest"]) == (40, ref.digest)
    assert status.read_worker(c, "pc-a").run is None
