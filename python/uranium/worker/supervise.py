import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from uranium.storage.config import elog

EXIT_DEVICE_FATAL = 70
NO_RESTART = (0, 130, 75, 76)
PARENT_KEY = "URANIUM_WATCH_PARENT"


@dataclass
class SuperviseArgs:
    max_restarts: int = 5
    window: float = 3600.0
    delay: float = 60.0
    hang: float = 1800.0
    progress_file: Path | None = None
    fatal_patterns: list = field(default_factory=list)
    log: Path | None = None
    args: list = field(default_factory=list)


@dataclass(frozen=True)
class Exited:
    code: int | None


@dataclass(frozen=True)
class Hung:
    pass


@dataclass(frozen=True)
class Fatal:
    pass


Ending = Exited | Hung | Fatal


@dataclass(frozen=True)
class Stop:
    pass


@dataclass(frozen=True)
class Restart:
    delay: float


@dataclass(frozen=True)
class GiveUp:
    pass


def decide(ending: Ending, stopping: bool, recent: int, a: SuperviseArgs):
    if stopping:
        return Stop()
    if isinstance(ending, Exited) and ending.code in NO_RESTART:
        return Stop()
    if recent >= a.max_restarts:
        return GiveUp()
    return Restart(min(a.delay * 2 ** recent, 600.0))


def _mtime(p: Path | None):
    if p is None:
        return None
    try:
        return os.stat(p).st_mtime_ns
    except OSError:
        return None


class Liveness:
    def __init__(self, now: float, by_file: bool, file_seen=None):
        self.last = now
        self.by_file = by_file
        self.file_seen = file_seen

    def line(self, now: float) -> None:
        if not self.by_file:
            self.last = now

    def file(self, m, now: float) -> None:
        if m is not None and m != self.file_seen:
            self.file_seen = m
            self.last = now

    def hung(self, now: float, hang: float) -> bool:
        return now - self.last >= hang


def fatal_match(patterns: list, line: str):
    return next((p for p in patterns if p.search(line)), None)


def utc_time() -> str:
    return time.strftime("%H:%M:%SZ", time.gmtime())


def python_exe() -> str:
    p = os.environ.get("URANIUM_PYTHON")
    if not p:
        raise RuntimeError("URANIUM_PYTHON is not set: put the training venv's python in .env (001-R9)")
    return p


def adopt_parent_death() -> None:
    parent = os.environ.pop(PARENT_KEY, None)
    if parent is None or not sys.platform.startswith("linux"):
        return
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, int(signal.SIGINT), 0, 0, 0) != 0:
        return
    if os.getppid() != int(parent):
        os.kill(os.getpid(), signal.SIGINT)


class Watch:
    def __init__(self, tag: str, log: Path | None = None, ctrl_c: bool = True):
        self.tag = tag
        self.stop = threading.Event()
        self.child: subprocess.Popen | None = None
        self.log = open(log, "a", encoding="utf-8") if log is not None else None
        self.log_lock = threading.Lock()
        if ctrl_c:
            if sys.platform == "win32":
                import ctypes

                ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
            signal.signal(signal.SIGINT, self._on_int)

    def _on_int(self, signum, frame):
        self.stop.set()
        c = self.child
        if c is not None and sys.platform != "win32":
            try:
                os.kill(c.pid, signal.SIGINT)
            except OSError:
                pass

    def stopping(self) -> bool:
        return self.stop.is_set()

    def _write(self, line: str) -> None:
        elog(line)
        if self.log is not None:
            with self.log_lock:
                try:
                    self.log.write(line + "\n")
                    self.log.flush()
                except (OSError, ValueError):
                    pass

    def note(self, msg: str) -> None:
        self._write(f"[{self.tag}] {utc_time()} {msg}")

    def wait(self, secs: float) -> bool:
        until = time.monotonic() + secs
        while time.monotonic() < until:
            if self.stopping():
                return False
            time.sleep(min(0.5, max(0.0, until - time.monotonic())))
        return not self.stopping()

    def run_child(self, args: list[str], hang: float, progress_file: Path | None, fatal: list) -> Ending:
        py = python_exe()
        self.note(f"start: {py} -m uranium {' '.join(args)}")
        return self.watch_child([py, "-m", "uranium", *args], hang, progress_file, fatal, 2.0)

    def watch_child(self, cmd: list[str], hang: float, progress_file: Path | None, fatal: list, poll: float) -> Ending:
        env = dict(os.environ)
        env[PARENT_KEY] = str(os.getpid())
        if sys.platform == "win32":
            from uranium import winjob

            child, job = winjob.spawn(cmd, stderr=subprocess.PIPE, env=env)
        else:
            child, job = subprocess.Popen(cmd, stderr=subprocess.PIPE, env=env, process_group=0), None
        self.child = child

        live = Liveness(time.monotonic(), progress_file is not None, _mtime(progress_file))
        lock = threading.Lock()
        fatal_line: list[str] = []

        def read():
            with child.stderr:
                for raw in iter(child.stderr.readline, b""):
                    line = raw.decode("utf-8", "replace").rstrip("\r\n")
                    with lock:
                        live.line(time.monotonic())
                    self._write(line)
                    p = fatal_match(fatal, line)
                    if p is not None and not fatal_line:
                        fatal_line.append(f"{line} (pattern {p.pattern})")

        reader = threading.Thread(target=read, daemon=True)

        def kill() -> None:
            if job is None:
                child.kill()
            else:
                job.close()
            child.wait()
            if job is not None:
                reader.join()

        try:
            reader.start()
            while True:
                code = child.poll()
                if code is not None:
                    if job is not None:
                        job.close()
                    reader.join()
                    return Exited(code)
                if fatal_line and not self.stopping():
                    self.note(f"fatal stderr line: killing pid {child.pid} (060-R6): {fatal_line[0]}")
                    kill()
                    return Fatal()
                with lock:
                    if progress_file is not None:
                        live.file(_mtime(progress_file), time.monotonic())
                    hung = live.hung(time.monotonic(), hang)
                if not self.stopping() and hung:
                    what = "no progress-file change" if progress_file is not None else "no stderr line"
                    self.note(f"{what} for {int(hang // 60)} min: killing pid {child.pid} (060-R6)")
                    kill()
                    return Hung()
                time.sleep(poll)
        finally:
            self.child = None
            if job is not None:
                job.close()


def run(a: SuperviseArgs) -> int:
    w = Watch("supervise", a.log)
    restarts: list[float] = []
    while True:
        ending = w.run_child(a.args, a.hang, a.progress_file, a.fatal_patterns)
        restarts = [t for t in restarts if time.monotonic() - t < a.window]
        d = decide(ending, w.stopping(), len(restarts), a)
        if isinstance(d, Stop):
            w.note(f"{ending}: not restarted")
            return ending.code if isinstance(ending, Exited) and ending.code is not None else 0
        if isinstance(d, GiveUp):
            w.note(f"{ending}: {len(restarts)} restarts within {int(a.window // 60)} min, giving up")
            return 1
        w.note(f"{ending}: restarting the same run in {int(d.delay)} s ({len(restarts) + 1} of {a.max_restarts} in the window)")
        if not w.wait(d.delay):
            w.note("Ctrl+C while waiting: not restarted")
            return 0
        restarts.append(time.monotonic())


def compile_patterns(ps: list[str]) -> list:
    return [re.compile(p) for p in ps]
