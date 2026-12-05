import threading
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from uranium.storage.config import StorageConfig, check_name, probe_share
from uranium.storage.lock import NO_TAKE_OVER, TakeOver, peek_lock
from uranium.storage.status import is_done, read_worker, write_worker
from uranium.storage.watch import Absent, ContentObserver, Expired, Fresh, Unknown, attempt
from uranium.storage.yields import YIELD_EXPIRY, clear_yield, read_yield, remove_yield_if, request_yield
from uranium.worker.supervise import Exited, GiveUp, Stop, SuperviseArgs, Watch, decide

GIVE_UP_SKIP = 3600.0


def _opt_str(v, k):
    if v is not None and not isinstance(v, str):
        raise ValueError(f"{k} must be a string")
    return v


def _str_list(v, k):
    if v is None:
        return None
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ValueError(f"{k} must be a list of strings")
    return list(v)


@dataclass(frozen=True)
class QueueRun:
    id: str
    config: str | None = None
    core: str = "gtrxl"
    stage: str = "s1"
    init_run: str | None = None
    datasets: tuple | None = None
    steps: int | None = None

    @classmethod
    def from_toml(cls, v: dict) -> "QueueRun":
        if not isinstance(v, dict) or not isinstance(v.get("id"), str):
            raise ValueError(f"run without id: {v!r}")
        steps = v.get("steps")
        if steps is not None and (not isinstance(steps, int) or isinstance(steps, bool) or steps < 0):
            raise ValueError("steps must be a non-negative integer")
        ds = _str_list(v.get("datasets"), "datasets")
        return cls(v["id"], _opt_str(v.get("config"), "config"), _opt_str(v.get("core"), "core") or "gtrxl", _opt_str(v.get("stage"), "stage") or "s1",
                   _opt_str(v.get("init_run"), "init_run"), tuple(ds) if ds is not None else None, steps)


@dataclass(frozen=True)
class Defaults:
    datasets: tuple = ()
    config: str | None = None


@dataclass
class Queue:
    defaults: Defaults = field(default_factory=Defaults)
    run: list = field(default_factory=list)

    @classmethod
    def parse(cls, text: str) -> "Queue":
        v = tomllib.loads(text)
        d = v.get("defaults", {})
        if not isinstance(d, dict):
            raise ValueError("defaults must be a table")
        defaults = Defaults(tuple(_str_list(d.get("datasets"), "datasets") or ()), _opt_str(d.get("config"), "config"))
        runs = v.get("run", [])
        if not isinstance(runs, list):
            raise ValueError("run must be an array of tables")
        q = cls(defaults, [QueueRun.from_toml(r) for r in runs])
        for r in q.run:
            check_name(r.id)
        return q

    @classmethod
    def load(cls, path: Path) -> "Queue":
        return cls.parse(Path(path).read_text(encoding="utf-8"))


def bc_args(r: QueueRun, d: Defaults, backend: str, shared: Path, take: TakeOver) -> list[str]:
    a = ["bc", "--run", r.id, "--backend", backend, "--core", r.core]
    c = r.config if r.config is not None else d.config
    if c is not None:
        a += ["--config", c]
    if r.stage == "s2":
        a.append("--s2")
    elif r.stage == "ablation-a":
        a += ["--stage", "s2"]
    if r.init_run is not None:
        a += ["--init", str(Path(shared) / "checkpoints" / r.init_run)]
    for ds in r.datasets if r.datasets is not None else d.datasets:
        a += ["--dataset", ds]
    if r.steps is not None:
        a += ["--steps", str(r.steps)]
    if take.kind == "force":
        a.append("--take-over")
    elif take.kind == "if_unchanged":
        a += ["--take-over-if", take.seen.compact()]
    return a


class Launcher(Protocol):
    def launch(self, run: QueueRun, defaults: Defaults, take: TakeOver): ...


@dataclass(frozen=True)
class Pick:
    run: QueueRun
    take: TakeOver


@dataclass
class Picked:
    pick: Pick | None = None
    unknown: list = field(default_factory=list)
    expired: list = field(default_factory=list)


class Observers:
    def __init__(self):
        self.locks = ContentObserver()
        self.yields = ContentObserver()

    def reset(self) -> None:
        self.locks.reset()
        self.yields.reset()


def _skipped(skip: dict, rid: str) -> bool:
    t = skip.get(rid)
    return t is not None and time.monotonic() - t < GIVE_UP_SKIP


def _look(cfg: StorageConfig, r: QueueRun, skip: dict, obs: Observers, now: float, expired: list) -> Pick | None:
    if is_done(cfg, r.id) or _skipped(skip, r.id):
        return None
    if r.init_run is not None and not is_done(cfg, r.init_run):
        return None
    w = obs.yields.watch(r.id, attempt(read_yield, cfg, r.id), now, YIELD_EXPIRY)
    if isinstance(w, Unknown):
        raise OSError(f"yield request: {w.error}")
    if isinstance(w, Fresh) and w.value.host != cfg.host:
        return None
    if isinstance(w, Expired):
        if remove_yield_if(cfg, r.id, w.value):
            expired.append((r.id, w.value.host))
        if w.value.host != cfg.host:
            return None
    v = obs.locks.watch(r.id, attempt(peek_lock, cfg, r.id), now, cfg.stale_after)
    if isinstance(v, Absent):
        return Pick(r, NO_TAKE_OVER)
    if isinstance(v, Unknown):
        raise OSError(f"lock: {v.error}")
    if v.value.host == cfg.host:
        return Pick(r, NO_TAKE_OVER)
    if isinstance(v, Expired):
        return Pick(r, TakeOver.if_unchanged(v.value))
    return None


def pick(cfg: StorageConfig, q: Queue, skip: dict, obs: Observers, now: float) -> Picked:
    probe_share(cfg)
    out = Picked()
    for r in q.run:
        try:
            p = _look(cfg, r, skip, obs, now, out.expired)
        except (OSError, ValueError) as e:
            out.unknown.append((r.id, str(e)))
            continue
        if p is not None:
            out.pick = p
            break
    return out


def preempt_target(cfg: StorageConfig, q: Queue, priority: int, skip: dict) -> QueueRun | None:
    probe_share(cfg)
    for r in q.run:
        if _skipped(skip, r.id):
            continue
        try:
            if is_done(cfg, r.id):
                continue
            y = read_yield(cfg, r.id)
            if y is not None:
                if y.host == cfg.host:
                    return None
                continue
            l = peek_lock(cfg, r.id)
            if l is None or l.host == cfg.host:
                continue
            w = read_worker(cfg, l.host)
            if w is not None and w.run == r.id and priority > w.priority:
                return r
        except (OSError, ValueError):
            continue
    return None


@dataclass
class WorkerArgs:
    queue: Path
    backend: str
    priority: int = 0
    preempt: bool = True
    poll: float = 60.0
    status_every: float = 60.0
    supervise: SuperviseArgs = field(default_factory=SuperviseArgs)


class _Once:
    def __init__(self):
        self.key = None

    def note(self, note, key: str, msg: str) -> None:
        if self.key != key:
            note(msg)
            self.key = key

    def reset(self) -> None:
        self.key = None


def work(cfg: StorageConfig, a: WorkerArgs, launcher: Launcher, stopped, note, wait) -> None:
    if a.poll >= cfg.stale_after / 2:
        raise ValueError(f"--poll-seconds ({a.poll} s) must be shorter than half the lock expiry ({int(cfg.stale_after / 2)} s) (061-R5)")
    try:
        (cfg.shared / "checkpoints").mkdir()
    except OSError:
        pass
    lock = threading.Lock()
    current: list = [None]
    finished = threading.Event()

    def write_status(run=None):
        with lock:
            current[0] = run
            try:
                write_worker(cfg, a.priority, a.backend, run)
            except OSError:
                pass

    def status_loop():
        last = None
        while not finished.is_set():
            if last is None or time.monotonic() - last >= a.status_every:
                with lock:
                    try:
                        write_worker(cfg, a.priority, a.backend, current[0])
                    except OSError:
                        pass
                last = time.monotonic()
            finished.wait(min(0.05, a.status_every))

    t = threading.Thread(target=status_loop, daemon=True)
    t.start()
    try:
        _work_loop(cfg, a, launcher, stopped, note, wait, write_status)
    finally:
        finished.set()
        t.join()
        write_status(None)


def _work_loop(cfg, a: WorkerArgs, launcher, stopped, note, wait, set_current) -> None:
    skip: dict = {}
    obs = Observers()
    my_request: list = [None]
    said, said_unknown = _Once(), _Once()

    def drop_request(keep=None):
        rid = my_request[0]
        my_request[0] = None
        if rid is None or rid == keep:
            return
        try:
            clear_yield(cfg, rid)
            note(f"withdrew the yield request on {rid} (061-R14)")
        except OSError as e:
            note(f"could not withdraw the yield request on {rid} ({e}); it expires after 30 min (061-R14)")

    while not stopped():
        try:
            q = Queue.load(a.queue)
        except (OSError, ValueError) as e:
            said.note(note, "queue", f"queue unreadable ({e}); retrying every {a.poll:g} s (061-R13)")
            if not wait(a.poll):
                break
            continue
        set_current(None)
        try:
            p = pick(cfg, q, skip, obs, time.monotonic())
        except (OSError, ValueError) as e:
            said.note(note, "unknown", f"shared drive state unknown ({e}); taking nothing, retrying every {a.poll:g} s (061-R13)")
            if not wait(a.poll):
                break
            continue
        for rid, host in p.expired:
            note(f"removed the yield request of {host} on {rid}: unchanged for 30 min (061-R14)")
        if p.unknown:
            ids = [rid for rid, _ in p.unknown]
            said_unknown.note(note, f"unknown {ids}", "state unknown, skipped this time (061-R13): " + "; ".join(f"{rid}: {e}" for rid, e in p.unknown))
        else:
            said_unknown.reset()
        if p.pick is None:
            try:
                target = preempt_target(cfg, q, a.priority, skip) if a.preempt else None
            except (OSError, ValueError) as e:
                said.note(note, "unknown", f"shared drive state unknown ({e}); retrying every {a.poll:g} s (061-R13)")
                target = False
            if target:
                drop_request(target.id)
                try:
                    request_yield(cfg, target.id, a.priority)
                    my_request[0] = target.id
                    said.reset()
                    note(f"asked the holder of {target.id} to yield (priority {a.priority}, 061-R14)")
                except OSError as e:
                    said.note(note, "yield", f"could not write a yield request on {target.id} ({e}); retrying (061-R13)")
            elif target is None:
                said.note(note, "idle", "no run to take; waiting")
            if not wait(a.poll):
                break
            continue
        said.reset()
        r, take = p.pick.run, p.pick.take
        asked_for_it = my_request[0] == r.id
        drop_request(r.id)
        set_current(r.id)
        obs.reset()
        restarts: list[float] = []
        while True:
            try:
                ending = launcher.launch(r, q.defaults, take)
            except Exception as e:
                note(f"{r.id}: could not run the training ({e})")
                ending = Exited(1)
            take = NO_TAKE_OVER
            restarts = [t for t in restarts if time.monotonic() - t < a.supervise.window]
            if isinstance(ending, Exited) and ending.code == 0:
                break
            if isinstance(ending, Exited) and ending.code == 75:
                note(f"{r.id} is held by another PC; looking again")
                break
            if isinstance(ending, Exited) and ending.code == 76:
                note(f"{r.id} yielded to another PC")
                break
            if not stopped():
                try:
                    probe_share(cfg)
                except OSError as e:
                    note(f"{r.id}: {ending} with the shared drive unreachable ({e}); not counted as a restart, retrying when it is back (061-R13)")
                    wait(a.poll)
                    break
            d = decide(ending, stopped(), len(restarts), a.supervise)
            if isinstance(d, Stop):
                break
            if isinstance(d, GiveUp):
                note(f"{r.id}: {ending}, {len(restarts)} restarts within {int(a.supervise.window // 60)} min; skipping it for an hour")
                skip[r.id] = time.monotonic()
                break
            note(f"{r.id}: {ending}; restarting in {int(d.delay)} s (060-R6)")
            if not wait(d.delay):
                break
            restarts.append(time.monotonic())
        if asked_for_it:
            try:
                clear_yield(cfg, r.id)
            except OSError as e:
                note(f"could not remove this host's yield request on {r.id} ({e}); workers drop it after 30 min (061-R14)")
    drop_request(None)
    note("stopped")


class BcLauncher:
    def __init__(self, watch: Watch, backend: str, shared: Path, hang: float):
        self.watch = watch
        self.backend = backend
        self.shared = shared
        self.hang = hang

    def launch(self, r: QueueRun, d: Defaults, take: TakeOver):
        return self.watch.run_child(bc_args(r, d, self.backend, self.shared, take), self.hang, None, [])


def run(a: WorkerArgs) -> int:
    cfg = StorageConfig.from_env()
    w = Watch("worker", a.supervise.log)
    w.note(f"host {cfg.host} backend {a.backend} priority {a.priority} queue {a.queue}")
    work(cfg, a, BcLauncher(w, a.backend, cfg.shared, a.supervise.hang), w.stopping, w.note, w.wait)
    return 0
