import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from uranium.fsutil import fsync_dir
from uranium.storage import share_io
from uranium.storage.config import StorageConfig, check_name, elog, now_secs
from uranium.storage.manifest import write_atomic


TAKE_SETTLE_S = 2.0
TAKE_TRIES = 3


class LockBusy(Exception):
    pass


def _uint(v, name):
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise ValueError(f"bad {name} {v!r}")
    return v


@dataclass(frozen=True)
class LockInfo:
    host: str
    pid: int
    started: int
    heartbeat: int

    def to_json(self) -> dict:
        return {"host": self.host, "pid": self.pid, "started": self.started, "heartbeat": self.heartbeat}

    def pretty(self) -> bytes:
        return json.dumps(self.to_json(), indent=2, ensure_ascii=False).encode("utf-8")

    def compact(self) -> str:
        return json.dumps(self.to_json(), separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_json(cls, v) -> "LockInfo":
        if not isinstance(v, dict) or not isinstance(v.get("host"), str):
            raise ValueError(f"bad lock {v!r}")
        return cls(v["host"], _uint(v.get("pid"), "pid"), _uint(v.get("started"), "started"), _uint(v.get("heartbeat"), "heartbeat"))

    @classmethod
    def parse(cls, data: bytes) -> "LockInfo":
        return cls.from_json(json.loads(data))


@dataclass(frozen=True)
class TakeOver:
    kind: str = "no"
    seen: LockInfo | None = None

    @classmethod
    def force(cls) -> "TakeOver":
        return cls("force")

    @classmethod
    def if_unchanged(cls, seen: LockInfo) -> "TakeOver":
        return cls("if_unchanged", seen)


NO_TAKE_OVER = TakeOver()


@dataclass(frozen=True)
class Held:
    pass


@dataclass(frozen=True)
class Lost:
    holder: LockInfo


@dataclass(frozen=True)
class Unreachable:
    error: str


LockStatus = Held | Lost | Unreachable


def _swap(tmp: Path, path: Path) -> None:
    os.replace(tmp, path)


def lock_path(cfg: StorageConfig, name: str) -> Path:
    return cfg.shared / "locks" / f"{name}.json"


def _same(a: LockInfo, b: LockInfo) -> bool:
    return a.host == b.host and a.pid == b.pid


def _read_back(path: Path) -> LockInfo:
    try:
        return LockInfo.parse(share_io.retry_denied(path.read_bytes))
    except FileNotFoundError:
        raise LockBusy(f"lock {path}: its old owner released it during the take-over; start again (061-R5)") from None
    except (OSError, ValueError) as e:
        raise OSError(f"reading back lock {path}: {e}") from e


def take_lock(cfg: StorageConfig, name: str, take: TakeOver) -> tuple[LockInfo, LockInfo | None]:
    locks = cfg.shared / "locks"
    locks.mkdir(exist_ok=True)
    now = now_secs()
    me = LockInfo(cfg.host, os.getpid(), now, now)
    path = locks / f"{name}.json"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o644)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "wb") as f:
            f.write(me.pretty())
            f.flush()
            os.fsync(f.fileno())
        return me, None
    data = path.read_bytes()
    try:
        held = LockInfo.parse(data)
    except ValueError:
        raise LockBusy(f"run {name}: lock {path} is being written by another process (061-R5)") from None
    if held.host != me.host:
        if take.kind == "no":
            raise LockBusy(f"run {name} is locked by {held.host} (pid {held.pid}); a lock of another PC is taken only with --take-over (061-R5)")
        if take.kind == "force":
            elog(
                f"WARNING: --take-over: taking run {name} from {held.host} (pid {held.pid}) now (061-R5). If that training is still alive it stops without a push at its next heartbeat, and checkpoints only it had (not pushed) may be lost (061-R11-4)."
            )
        elif take.seen == held:
            elog(f"taking over run {name}: the lock of {held.host} (pid {held.pid}) did not change for {int(cfg.stale_after // 60)} min (061-R5, R13)")
        else:
            raise LockBusy(f"run {name}: the lock of {held.host} changed since it was seen expired; not taken (061-R5)")
    other = held.host != me.host
    for left in reversed(range(TAKE_TRIES if other else 1)):
        write_atomic(path, me.pretty())
        now_held = _read_back(path)
        if other and _same(now_held, me):
            time.sleep(TAKE_SETTLE_S)
            now_held = _read_back(path)
        if _same(now_held, me):
            return me, held
        if not (left and take.kind == "force" and _same(now_held, held)):
            raise LockBusy(f"run {name}: {now_held.host} (pid {now_held.pid}) took the lock at the same moment (061-R5)")
        elog(f"run {name}: a heartbeat of {held.host} (pid {held.pid}) wrote over the take-over; taking it again (061-R5)")


class Lease:
    def __init__(self, cfg: StorageConfig, name: str, take: TakeOver = NO_TAKE_OVER):
        check_name(name)
        check_name(cfg.host)
        self.cfg = cfg
        self.id = name
        self.me, self.previous = take_lock(cfg, name, take)
        self._beat_lock = threading.Lock()

    def path(self) -> Path:
        return lock_path(self.cfg, self.id)

    def read(self) -> LockInfo:
        return LockInfo.parse(self.path().read_bytes())

    def owns(self, l: LockInfo) -> bool:
        return l.host == self.me.host and l.pid == self.me.pid

    def heartbeat(self) -> LockStatus:
        try:
            with self._beat_lock:
                return share_io.retry_denied(self._beat)
        except PermissionError as e:
            return Unreachable(str(e))

    def _beat(self) -> LockStatus:
        try:
            held = self.read()
        except PermissionError:
            raise
        except (OSError, ValueError) as e:
            return Unreachable(str(e))
        if not self.owns(held):
            return Lost(held)
        me = LockInfo(self.me.host, self.me.pid, self.me.started, now_secs())
        path = self.path()
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.part")
        try:
            with open(tmp, "wb") as f:
                f.write(me.pretty())
                f.flush()
                os.fsync(f.fileno())
            again = self.read()
            if not self.owns(again):
                return Lost(again)
            _swap(tmp, path)
            fsync_dir(path.parent)
            after = self.read()
        except PermissionError:
            raise
        except (OSError, ValueError) as e:
            return Unreachable(str(e))
        finally:
            tmp.unlink(missing_ok=True)
        if not self.owns(after):
            return Lost(after)
        self.me = me
        return Held()

    def release(self) -> None:
        share_io.retry_denied(self._release)

    def _release(self) -> None:
        try:
            held = self.read()
        except PermissionError:
            raise
        except (OSError, ValueError):
            return
        if self.owns(held):
            self.path().unlink()


def peek_lock(cfg: StorageConfig, name: str) -> LockInfo | None:
    path = lock_path(cfg, name)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        return LockInfo.parse(data)
    except ValueError as e:
        raise ValueError(f"parsing lock {path}: {e}") from e
