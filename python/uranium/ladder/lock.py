import datetime
import json
import os
import threading
import time
import uuid
from pathlib import Path

from uranium.ladder.api import LadderError

LOCK_NAME = "collect.lock"
HEARTBEAT_SECONDS = 30.0
STALE_SECONDS = 300.0


def _now() -> float:
    return time.time()


def _iso(t: float) -> str:
    return datetime.datetime.fromtimestamp(t).astimezone().isoformat()


class CollectorLock:
    def __init__(self, path: Path, heartbeat: float | None = None, stale: float | None = None, clock=_now):
        self.path = Path(path)
        self.heartbeat = HEARTBEAT_SECONDS if heartbeat is None else heartbeat
        self.stale = STALE_SECONDS if stale is None else stale
        self.clock = clock
        self.token = uuid.uuid4().hex
        self.started = 0.0
        self.lost = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _body(self) -> bytes:
        now = self.clock()
        return json.dumps({"pid": os.getpid(), "token": self.token, "started": _iso(self.started), "heartbeat": now}, separators=(",", ":")).encode("utf-8")

    def _read(self) -> dict | None:
        try:
            v = json.loads(self.path.read_bytes())
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return {}
        return v if isinstance(v, dict) else {}

    def _create(self) -> bool:
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "wb") as f:
            f.write(self._body())
        return True

    def _age(self, held: dict) -> float:
        hb = held.get("heartbeat")
        if isinstance(hb, (int, float)) and not isinstance(hb, bool):
            return self.clock() - hb
        try:
            return self.clock() - self.path.stat().st_mtime
        except OSError:
            return 0.0

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.started = self.clock()
        for _ in range(3):
            if self._create():
                self._start_heartbeat()
                return
            held = self._read()
            if held is None:
                continue
            age = self._age(held)
            if age < self.stale:
                raise LadderError(f"another collector holds {self.path.name} (pid {held.get('pid', '?')}, heartbeat {age:.0f} s ago)")
            aside = self.path.with_name(f"{self.path.name}.stale.{self.token}")
            try:
                os.replace(self.path, aside)
            except FileNotFoundError:
                continue
            try:
                moved = json.loads(aside.read_bytes())
            except (OSError, ValueError):
                moved = {}
            if not isinstance(moved, dict):
                moved = {}
            if moved != held:
                if not self.path.exists():
                    try:
                        os.replace(aside, self.path)
                    except OSError:
                        pass
                aside.unlink(missing_ok=True)
                raise LadderError(f"{self.path.name} changed while taking over a stale lock")
            aside.unlink(missing_ok=True)
            print(f"lock: stale {self.path.name} (heartbeat {age:.0f} s ago) removed", flush=True)
        raise LadderError(f"could not take {self.path.name}")

    def _beat(self) -> None:
        while not self._stop.wait(self.heartbeat):
            self.refresh()

    def check(self) -> None:
        if self.lost:
            raise LadderError(f"lost {self.path.name} (another collector took it); stopping")

    def refresh(self) -> None:
        held = self._read()
        if held is None or held.get("token") != self.token:
            if held != {}:
                self.lost = True
                self._stop.set()
            return
        tmp = self.path.with_name(f"{self.path.name}.{self.token}.tmp")
        try:
            tmp.write_bytes(self._body())
            os.replace(tmp, self.path)
        except OSError:
            tmp.unlink(missing_ok=True)

    def _start_heartbeat(self) -> None:
        if self.heartbeat > 0:
            self._thread = threading.Thread(target=self._beat, daemon=True)
            self._thread.start()

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        held = self._read()
        if held and held.get("token") == self.token:
            self.path.unlink(missing_ok=True)

    def __enter__(self) -> "CollectorLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()
