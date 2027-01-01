import concurrent.futures as futures
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from uranium.env import env_choice
from uranium.storage import disk, status, stop
from uranium.storage.config import StorageConfig, elog
from uranium.storage.lock import NO_TAKE_OVER, LockBusy, Lost, TakeOver, Unreachable
from uranium.storage.run import LockLost, Pushed, Run, ckpt_id, ckpt_name, ckpt_steps
from uranium.storage.yields import clear_yield, read_yield, yield_by_other

EXIT_REFUSED = 2
EXIT_LOCK_BUSY = 75
EXIT_YIELDED = 76
STOP_NAME = "STOP"
KEEP_RULE = "041-R14, plan common rule: keep half-epoch checkpoints"
ASYNC_PUSH = "URANIUM_TRAIN_ASYNC_PUSH"


class Trainer(Protocol):
    step: int

    def load(self, d: Path) -> None: ...

    def train(self) -> bool: ...

    def save(self, d: Path) -> None: ...


def async_push_on() -> bool:
    return env_choice(ASYNC_PUSH, ("off", "on"), "on") == "on"


def stop_path(cfg: StorageConfig, run_id: str) -> Path:
    return cfg.cache / "checkpoints" / run_id / STOP_NAME


class TrainSession:
    def __init__(self, cfg: StorageConfig, run_id: str, total_steps: int, checkpoint_every: int, checkpoint_minutes: float,
                 start_line: dict, take: TakeOver = NO_TAKE_OVER, tag: str = "train", clock=time.monotonic, stop_file: Path | None = None,
                 start_check: Callable[[bool], str | None] | None = None):
        self.cfg = cfg
        self.run_id = run_id
        self.total = total_steps
        self.every = max(1, checkpoint_every)
        self.every_secs = checkpoint_minutes * 60.0
        self.start_line = start_line
        self.take = take
        self.tag = tag
        self.clock = clock
        self.stop_file = Path(stop_file) if stop_file is not None else stop_path(cfg, run_id)
        self.start_check = start_check
        self.run: Run | None = None
        self.sealed_at: int | None = None
        self.keeps: dict[int, str] = {}
        self.async_push = async_push_on()
        self._pool: futures.ThreadPoolExecutor | None = None
        self._pending: tuple[int, futures.Future] | None = None

    def stop_file_seen(self) -> bool:
        return self.stop_file.exists()

    def log(self, msg: str) -> None:
        elog(f"[{self.tag}] {msg}")

    def device(self, line: dict) -> None:
        status.log_device(self.cfg, self.run_id, line)

    def acquire(self) -> Run:
        r = Run(self.cfg, self.run_id, self.take)
        try:
            req = read_yield(self.cfg, self.run_id)
        except (OSError, ValueError) as e:
            r.release()
            raise OSError(f"reading the yield request (061-R13: unknown, not started): {e}") from e
        if req is not None and req.host != self.cfg.host:
            r.release()
            raise LockBusy(
                f"run {self.run_id} is reserved for {req.host} (yield request, 061-R14). A worker removes it once it has seen it unchanged for 30 min; if that host is gone, delete locks/{self.run_id}.yield"
            )
        if req is not None:
            try:
                clear_yield(self.cfg, self.run_id)
            except OSError as e:
                self.log(f"could not remove this host's yield request on {self.run_id} ({e}); it expires after 30 min (061-R14)")
        return r

    def keep_due(self, trainer: Trainer, step: int | None = None) -> str | None:
        f = getattr(trainer, "keep_due_at", None)
        return f(trainer.step if step is None else step) if f is not None else None

    def rescan_keeps(self, trainer: Trainer) -> None:
        r = self.run
        steps = set(ckpt_steps(r.shared_dir()))
        if not self.cfg.shared_local:
            for s in ckpt_steps(r.cache_dir()):
                try:
                    if ckpt_id(r.cache_dir() / ckpt_name(s)) in r.lineage:
                        steps.add(s)
                except (OSError, ValueError):
                    pass
        for step in sorted(s for s in steps if s <= trainer.step):
            name = self.keep_due(trainer, step)
            if name is not None and not r.half_kept(name):
                self.keeps[step] = name

    def flush_keeps(self) -> None:
        r = self.run
        for step in sorted(self.keeps):
            name = self.keeps[step]
            if r.half_kept(name):
                self.log(f"{name} is already kept ({KEEP_RULE})")
                del self.keeps[step]
                continue
            if not (r.shared_dir() / ckpt_name(step)).exists():
                try:
                    out = r.push(step)
                except RuntimeError as e:
                    self.log(f"WARNING: {ckpt_name(step)} is gone ({e}): half-epoch checkpoint {name} not kept ({KEEP_RULE})")
                    del self.keeps[step]
                    continue
                if out != Pushed():
                    self.log(f"half-epoch checkpoint {name} waits for its push ({out}): tried again at the next checkpoint ({KEEP_RULE})")
                    continue
            try:
                dst = r.keep_half(step, name)
            except FileExistsError:
                self.log(f"{name} is already kept ({KEEP_RULE})")
            except (OSError, ValueError) as e:
                self.log(f"WARNING: keeping {name} failed ({e}): tried again at the next checkpoint ({KEEP_RULE})")
                continue
            else:
                self.log(f"half-epoch checkpoint {ckpt_name(step)} kept as {dst} ({KEEP_RULE})")
            del self.keeps[step]

    def checkpoint(self, trainer: Trainer, wait: bool = True):
        if self._pending is not None:
            raise RuntimeError("checkpoint before the previous push was settled (061-R4 ④)")
        r = self.run
        step = trainer.step
        name = self.keep_due(trainer)
        if name is not None:
            self.keeps[step] = name
        if self.sealed_at == step:
            self.log(f"{ckpt_name(step)} is already written: pushing it again instead of writing it twice")
        else:
            d = r.stage_dir(step)
            trainer.save(d)
            r.seal(step)
            self.sealed_at = step
        if wait or not self.async_push:
            return self.publish(step)
        if self._pool is None:
            self._pool = futures.ThreadPoolExecutor(1, thread_name_prefix="ckpt-push")
        self._pending = (step, self._pool.submit(self.publish, step))
        return None

    def settle(self, block: bool = True) -> tuple | None:
        p = self._pending
        if p is None or (not block and not p[1].done()):
            return None
        self._pending = None
        return p[0], p[1].result()

    def shutdown(self) -> None:
        try:
            if self._pending is not None:
                self._pending[1].exception()
                self._pending = None
        finally:
            if self._pool is not None:
                self._pool.shutdown()
                self._pool = None

    def publish(self, step: int):
        r = self.run
        out = r.push(step)
        self.log(f"checkpoint {ckpt_name(step)} {out}")
        if out == Pushed():
            self.flush_keeps()
            try:
                n = r.prune(protect=set(self.keeps))
                if n:
                    self.log(f"prune: {n} checkpoint folder(s) not deleted, left for the next prune (061-R6)")
            except (OSError, ValueError) as e:
                self.log(f"WARNING: prune failed ({e}); training goes on (061-R6)")
        disk.warn_storage(self.tag, self.cfg)
        return out

    def train(self, trainer: Trainer) -> int:
        try:
            return self._train(trainer)
        finally:
            self.shutdown()

    def _train(self, trainer: Trainer) -> int:
        if stop.stop_requested():
            self.log("Ctrl+C before start: not started")
            return 0
        if self.stop_file_seen():
            self.log(f"{self.stop_file} exists before start: not started")
            return 0
        try:
            self.run = self.acquire()
        except LockBusy as e:
            elog(str(e))
            return EXIT_LOCK_BUSY
        try:
            res = self.run.begin()
        except stop.Interrupted as e:
            self.log(f"{e}; releasing the lock (042-R10)")
            self.run.release()
            return 0
        if stop.stop_requested():
            self.log("Ctrl+C during start: releasing the lock, nothing to save (042-R10)")
            self.run.release()
            return 0
        why = self.start_check(res is None) if self.start_check is not None else None
        if why is not None:
            self.log(f"not started: {why}")
            self.run.release()
            return EXIT_REFUSED
        if res is not None:
            trainer.load(res.dir)
            if trainer.step != res.step:
                self.run.release()
                raise RuntimeError(f"{res.dir} restored step {trainer.step}, the checkpoint is {ckpt_name(res.step)}")
            self.log(f"resumed from {res.dir} at step {res.step}{' (recovered unpushed, 061-R11-5)' if res.recovered else ''}")
            self.rescan_keeps(trainer)
            if self.keeps:
                self.flush_keeps()
        disk.warn_storage(self.tag, self.cfg)
        if self.async_push:
            self.log(f"checkpoint push on a side thread ({ASYNC_PUSH}=on, 061-R4 ④)")
        self.device({"event": "start", "step": trainer.step, **self.start_line})
        start_step = trainer.step
        last_ckpt = last_beat = self.clock()
        lock_lost = exhausted = yielded = yield_waiting = by_file = False
        saved_at: int | None = None

        def landed(got) -> bool:
            nonlocal saved_at
            if got is None:
                return False
            step, out = got
            if out == Pushed():
                self.device({"event": "checkpoint", "step": step})
                saved_at = step
            elif isinstance(out, LockLost):
                self.log(f"lock lost to {out.holder}: stopping without a push (061-R11-4)")
                return True
            return False

        while trainer.step < self.total and not stop.stop_requested() and not (by_file := self.stop_file_seen()):
            if not trainer.train():
                exhausted = True
                self.log(f"data exhausted after {trainer.step} updates")
                break
            if landed(self.settle(block=False)):
                lock_lost = True
                break
            if self.clock() - last_beat >= self.cfg.heartbeat_every:
                last_beat = self.clock()
                hb = self.run.heartbeat()
                if isinstance(hb, Lost):
                    self.log(f"lock lost to {hb.holder}: stopping without a push (061-R5)")
                    lock_lost = True
                    break
                if isinstance(hb, Unreachable):
                    self.log(f"heartbeat: share unreachable ({hb.error}), continuing (061-R11-3)")
            due = self.keep_due(trainer) is not None
            if due or trainer.step % self.every == 0 or (self.every_secs > 0 and self.clock() - last_ckpt >= self.every_secs):
                if landed(self.settle()):
                    lock_lost = True
                    break
                out = self.checkpoint(trainer, wait=False)
                last_ckpt = self.clock()
                if out is not None and landed((trainer.step, out)):
                    lock_lost = True
                    break
            req = yield_by_other(self.cfg, self.run_id)
            if req is None:
                yield_waiting = False
                continue
            if landed(self.settle()):
                lock_lost = True
                break
            if saved_at == trainer.step:
                self.log(f"yield requested by {req.host} (priority {req.priority}): checkpoint pushed, releasing (061-R14)")
                yielded = True
                break
            if not yield_waiting:
                yield_waiting = True
                self.log(f"yield requested by {req.host} (priority {req.priority}): checkpoint and release (061-R14)")
                out = self.checkpoint(trainer)
                last_ckpt = self.clock()
                if out == Pushed():
                    self.device({"event": "checkpoint", "step": trainer.step})
                    saved_at = trainer.step
                    yielded = True
                    break
                if isinstance(out, LockLost):
                    self.log(f"lock lost to {out.holder}: stopping without a push (061-R11-4)")
                    lock_lost = True
                    break
                self.log(f"yield: push {out}; keeping the lock and training on, yielding after the next pushed checkpoint (061-R14)")
        if landed(self.settle()):
            lock_lost = True
        if lock_lost:
            self.device({"event": "stop", "step": trainer.step, "reason": "lock lost"})
            return 0
        finished = exhausted or trainer.step >= self.total
        no_update = trainer.step == start_step and (res is not None or not finished)
        if no_update or saved_at == trainer.step:
            self.log(f"step {trainer.step} is already saved: nothing more to save")
            pushed = Pushed()
        else:
            pushed = self.checkpoint(trainer)
        reason = "yield" if yielded else "done" if finished else "stop-file" if by_file else "ctrl-c"
        self.device({"event": "stop", "step": trainer.step, "reason": reason})
        if pushed == Pushed():
            if finished and not yielded:
                status.mark_done(self.cfg, self.run_id, trainer.step)
            self.run.release()
        else:
            self.log(f"final push {pushed}: keeping the lock so the next start recovers it (061-R11-5, R11-6)")
        return EXIT_YIELDED if yielded else 0
