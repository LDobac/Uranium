import enum
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from uranium.storage import share_io
from uranium.storage.config import StorageConfig, check_name, elog, probe_share
from uranium.storage.keep import keep_gate
from uranium.storage.lock import NO_TAKE_OVER, Held, Lease, LockInfo, Lost, TakeOver, Unreachable
from uranium.storage.manifest import Manifest, copy_tree, pull_tree, verify_dir, write_atomic
from uranium.storage.status import CKPT_PREFIX, ckpt_name

LATEST_FILE = "LATEST"
LINEAGE_FILE = "lineage.json"
LINEAGE_KEEP = 256
HALF_DIR = "half"


@dataclass(frozen=True)
class Pushed:
    pass


@dataclass(frozen=True)
class Deferred:
    error: str


@dataclass(frozen=True)
class LockLost:
    holder: LockInfo


class LockTaken(Exception):
    def __init__(self, holder: LockInfo):
        super().__init__(f"lock taken by {holder.host} (pid {holder.pid})")
        self.holder = holder


PushOutcome = Pushed | Deferred | LockLost


@dataclass(frozen=True)
class Resume:
    step: int
    dir: Path
    recovered: bool


class PushStage(enum.IntEnum):
    COPIED = 0
    MANIFESTED = 1
    RENAMED = 2
    DONE = 3


def parse_ckpt(name: str) -> int | None:
    if not name.startswith(CKPT_PREFIX):
        return None
    s = name[len(CKPT_PREFIX):]
    return int(s) if s.isdigit() and s.isascii() else None


def ckpt_steps(d: Path) -> list[int]:
    out = []
    try:
        with os.scandir(d) as it:
            for e in it:
                if e.is_dir():
                    s = parse_ckpt(e.name)
                    if s is not None:
                        out.append(s)
    except OSError:
        pass
    return sorted(out)


def ckpt_id(d: Path) -> str:
    return hashlib.sha256(Manifest.read(d).compact_bytes()).hexdigest()


def read_lineage(d: Path) -> list[str]:
    try:
        v = json.loads((d / LINEAGE_FILE).read_bytes())
    except (OSError, ValueError):
        return []
    return v if isinstance(v, list) and all(isinstance(x, str) for x in v) else []


def _rmtree(p: Path) -> None:
    share_io.rmtree(p)


class Run(Lease):
    def __init__(self, cfg: StorageConfig, run_id: str, take: TakeOver = NO_TAKE_OVER):
        check_name(run_id)
        check_name(cfg.host)
        probe_share(cfg)
        (cfg.shared / "checkpoints" / run_id).mkdir(exist_ok=True)
        super().__init__(cfg, run_id, take)
        self.run_id = run_id
        self.lineage: list[str] = []
        self.remove_dir = _rmtree

    @classmethod
    def acquire(cls, cfg: StorageConfig, run_id: str, take_over: bool = False) -> "Run":
        return cls(cfg, run_id, TakeOver.force() if take_over else NO_TAKE_OVER)

    def lock_path(self) -> Path:
        return self.path()

    def shared_dir(self) -> Path:
        return self.cfg.shared / "checkpoints" / self.run_id

    def cache_dir(self) -> Path:
        return self.cfg.cache / "checkpoints" / self.run_id

    def work_dir(self) -> Path:
        return self.shared_dir() if self.cfg.shared_local else self.cache_dir()

    def latest(self) -> int | None:
        try:
            s = (self.shared_dir() / LATEST_FILE).read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        step = parse_ckpt(s)
        if step is None:
            raise ValueError(f"bad LATEST {s!r}")
        return step

    def begin(self) -> Resume | None:
        latest = self.latest()
        if not self.cfg.shared_local:
            step = self._recoverable(latest)
            if step is not None:
                d = self.cache_dir() / ckpt_name(step)
                self._continue_from(d)
                out = self.push(step)
                if out == Pushed():
                    return Resume(step, d, True)
                raise RuntimeError(f"could not push the unpushed checkpoint {ckpt_name(step)} at start (061-R11-5): {out}")
        if latest is None:
            return None
        src = self.shared_dir() / ckpt_name(latest)
        if self.cfg.shared_local:
            verify_dir(src)
            self._continue_from(src)
            return Resume(latest, src, False)
        dst = self.cache_dir() / ckpt_name(latest)
        pull_tree(src, dst)
        self._continue_from(dst)
        return Resume(latest, dst, False)

    def _continue_from(self, d: Path) -> None:
        self.lineage = read_lineage(d) + [ckpt_id(d)]

    def _recoverable(self, latest: int | None) -> int | None:
        if self.previous is None or self.previous.host != self.me.host:
            return None
        latest_id = ckpt_id(self.shared_dir() / ckpt_name(latest)) if latest is not None else None
        for step in reversed(ckpt_steps(self.cache_dir())):
            if latest is not None and step <= latest:
                break
            d = self.cache_dir() / ckpt_name(step)
            if latest_id is not None and latest_id not in read_lineage(d):
                elog(f"{d} in the cache does not descend from LATEST: not recovered (061-R11-5)")
                continue
            try:
                verify_dir(d)
            except (OSError, ValueError):
                continue
            return step
        return None

    def stage_name(self, step: int) -> str:
        return f"{ckpt_name(step)}.tmp-{self.cfg.host}"

    def stage_dir(self, step: int) -> Path:
        d = self.work_dir() / self.stage_name(step)
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        return d

    def seal(self, step: int) -> Path:
        stage = self.work_dir() / self.stage_name(step)
        (stage / LINEAGE_FILE).write_bytes(json.dumps(self.lineage[-LINEAGE_KEEP:], separators=(",", ":")).encode())
        Manifest.build(stage).write(stage)
        done = self.work_dir() / ckpt_name(step)
        if done.exists():
            shutil.rmtree(done)
        os.replace(stage, done)
        self.lineage.append(ckpt_id(done))
        if self.cfg.shared_local:
            self._write_latest(step)
        return done

    def _write_latest(self, step: int) -> None:
        write_atomic(self.shared_dir() / LATEST_FILE, f"{ckpt_name(step)}\n".encode())

    def push(self, step: int, stage: PushStage = PushStage.DONE) -> PushOutcome:
        hb = self.heartbeat()
        if isinstance(hb, Lost):
            return LockLost(hb.holder)
        if isinstance(hb, Unreachable):
            return Deferred(hb.error)
        if self.cfg.shared_local:
            if stage >= PushStage.DONE:
                latest = self.latest()
                if latest is None or latest < step:
                    self._write_latest(step)
            return Pushed()
        local = self.cache_dir() / ckpt_name(step)
        try:
            m = Manifest.read(local)
        except (OSError, ValueError) as e:
            raise RuntimeError(f"{local} is not sealed: {e}") from e
        try:
            self._copy_to_share(step, local, m, stage)
        except LockTaken as e:
            return LockLost(e.holder)
        except (OSError, ValueError, RuntimeError) as e:
            return Deferred(str(e))
        return Pushed()

    def _check_mine(self) -> None:
        held = share_io.retry_denied(self.read)
        if not self.owns(held):
            raise LockTaken(held)

    def _drop_copy(self, step: int, moved: bool) -> None:
        done, tmp = self.shared_dir() / ckpt_name(step), self.shared_dir() / self.stage_name(step)
        try:
            if moved and self.latest() != step:
                share_io.replace(done, tmp)
            if tmp.exists():
                share_io.rmtree(tmp)
        except (OSError, ValueError) as e:
            elog(f"WARNING: could not remove the stopped push of {ckpt_name(step)} ({e}) (061-R11-4)")

    def _copy_to_share(self, step: int, local: Path, m: Manifest, stage: PushStage) -> None:
        done = self.shared_dir() / ckpt_name(step)
        tmp = self.shared_dir() / self.stage_name(step)
        moved = False
        try:
            if not done.exists():
                if tmp.exists():
                    share_io.rmtree(tmp)
                for rel in m.files:
                    to = tmp / rel
                    to.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(local / rel, to)
                if stage == PushStage.COPIED:
                    return
                m.write(tmp)
                m.verify_on_server(tmp)
                if stage == PushStage.MANIFESTED:
                    return
                self._check_mine()
                share_io.replace(tmp, done)
                moved = True
                if stage == PushStage.RENAMED:
                    return
            elif Manifest.read(done) != m:
                raise RuntimeError(f"{done} already exists with other contents")
            latest = self.latest()
            if latest is None or latest < step:
                self._check_mine()
                self._write_latest(step)
        except LockTaken as e:
            if e.holder.host != self.me.host:
                self._drop_copy(step, moved)
            raise

    def unpushed(self) -> list[int]:
        if self.cfg.shared_local:
            return []
        try:
            latest = self.latest()
        except (OSError, ValueError):
            latest = None
        shared = set(ckpt_steps(self.shared_dir()))
        out = []
        for s in ckpt_steps(self.cache_dir()):
            if (latest is not None and s <= latest) or s in shared:
                continue
            try:
                if ckpt_id(self.cache_dir() / ckpt_name(s)) in self.lineage:
                    out.append(s)
            except (OSError, ValueError):
                pass
        return out

    def push_pending(self) -> PushOutcome:
        for step in self.unpushed():
            out = self.push(step)
            if out != Pushed():
                return out
        return Pushed()

    def prune(self, protect=()) -> int:
        if self.heartbeat() != Held():
            return 0
        failed = 0

        def remove(d: Path):
            nonlocal failed
            try:
                self.remove_dir(d)
            except OSError as e:
                failed += 1
                elog(f"[prune] WARNING: could not delete {d} ({e}); training goes on, the next prune tries again (061-R6)")

        latest = self.latest()
        if self.cfg.keep_latest > 0:
            shared = ckpt_steps(self.shared_dir())
            keep_from = max(0, len(shared) - self.cfg.keep_latest)
            for i, step in enumerate(shared):
                if i < keep_from and step != latest and step not in protect:
                    remove(self.shared_dir() / ckpt_name(step))
        if not self.cfg.shared_local:
            unpushed = self.unpushed()
            local = ckpt_steps(self.cache_dir())
            newest = local[-1] if local else None
            for step in local:
                if step not in unpushed and step != newest and step not in protect:
                    remove(self.cache_dir() / ckpt_name(step))
        return failed

    def _publish_copy(self, step: int, kind: str, name: str) -> Path:
        check_name(name)
        src = self.shared_dir() / ckpt_name(step)
        verify_dir(src)
        parent = self.shared_dir() / kind
        dst = parent / name
        if dst.exists():
            raise FileExistsError(f"{dst} already exists")
        tmp = parent / f"{name}.tmp-{self.cfg.host}"
        if tmp.exists():
            share_io.rmtree(tmp)
        try:
            copy_tree(src, tmp)
            verify_dir(tmp)
            share_io.replace(tmp, dst)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return dst

    def promote(self, step: int, name: str) -> Path:
        return self._publish_copy(step, "promoted", name)

    def keep_gate(self, step: int, gate: str) -> Path:
        return keep_gate(self.shared_dir(), step, gate, self.cfg.host)

    def keep_half(self, step: int, name: str) -> Path:
        return self._publish_copy(step, HALF_DIR, name)

    def half_kept(self, name: str) -> bool:
        return (self.shared_dir() / HALF_DIR / name).exists()
