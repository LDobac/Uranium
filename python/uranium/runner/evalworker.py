"""Evaluation job worker (020-R15): `python -m uranium eval-worker --job <dir> --priority <n>`, `python -m uranium eval-status --job <dir>`."""

import argparse
import os
import random
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

from uranium.hostd import control
from uranium.hostd.control import Message
from uranium.runner import run as rn
from uranium.runner.evaljob import (STAGE_BASE, EvalJob, Flights, JobError, LedgerState, bot_problems, clear_leaving, flights, hostd_id, is_failure,
                                    key_of, ledger_state, mark_leaving, model_players, pending, read_earlier, read_leaving, read_records,
                                    recorded_bots, retryable, split_id, status, write_inflight, inflight_path)
from uranium.runner.plan import PlanError, expand, job_bots, load_hosts
from uranium.storage.config import StorageConfig, check_name, elog
from uranium.storage.lock import Held, Lease, LockBusy, Lost, TakeOver, NO_TAKE_OVER, peek_lock
from uranium.storage.manifest import write_atomic
from uranium.storage.status import read_worker, write_worker
from uranium.storage.watch import Absent, ContentObserver, Expired, Fresh, Unknown, attempt
from uranium.storage.yields import YIELD_EXPIRY, clear_yield, read_yield, remove_yield_if, request_yield, yield_by_other

WAIT_S = 2.0
RECORD_TRIES = 5
RECORD_NOT_WRITTEN = "record not written"
STATUS_SUFFIX = ".eval"
INFER_PORT = 7793
INFER_CAPACITY = 16
INFER_BATCH = 16
PRECISION = {"cuda": "bf16", "rocm": "f32", "cpu": "f32"}
MODELS_FAILED = "model load failed"
AGENT_LOST = "inference server lost"
NEXT_CHECKPOINT = "checkpoint done"


@dataclass
class Infer:
    checkpoint: str
    server: object
    agent: object
    seed: int
    warmup: dict | None = None

    @property
    def addr(self) -> str:
        return self.agent.addr

    def close(self) -> None:
        try:
            self.agent.close()
        finally:
            self.server.close()


def start_infer(checkpoint: str, listen: str, public: str, backend: str, seed: int, log_path: Path, warmup_batch: int = 0, abort=None) -> Infer:
    from uranium.runner import agent as ag
    from uranium.runner.dagger import InferServer

    cmd = [sys.executable, "-m", "uranium", "agent", "--listen", listen, "--control", "127.0.0.1:0", "--checkpoint", checkpoint, "--backend", backend,
           "--sample", "stochastic", "--require-route", "--capacity", str(INFER_CAPACITY), "--batch", str(INFER_BATCH), "--seed", str(seed),
           "--warmup", "--warmup-batch", str(warmup_batch)]
    server = InferServer(cmd, log_path, abort=abort)
    try:
        return Infer(checkpoint, server, ag.RemoteAgent(public, server.control), seed, server.warmup)
    except BaseException:
        server.close()
        raise


def local_agent_needed(m) -> bool:
    kinds = (m.p0.kind, m.p1.kind)
    return any(k != "oss" for k in kinds) and "model" not in kinds


def split_addr(addr: str) -> tuple[str, int]:
    host, _, port = addr.rpartition(":")
    if not host or not port.isdigit():
        raise ValueError(f"address {addr!r}: expected host:port")
    return host, int(port)


class LedgerSource:
    def __init__(self, job: EvalJob, host: str, agent_addr: str):
        self.job = job
        self.host = host
        self.jobs = [expand(s.plan, agent_addr) for s in job.stages]
        self.lock = threading.Lock()
        self.wlock = threading.Lock()
        self.stopping = threading.Event()
        self.paused = False
        self.queue: deque = deque()
        self.mine: dict = {}
        self.where: dict = {}
        self.finished: set = set()
        self.attempts: dict = {}
        self.earlier: dict = {}
        self.loaded = False
        self.failures: dict = {}
        self.busy_elsewhere: set = set()
        self.known = False
        self.caps: dict = {}
        self.leaving: set = set()
        self.warned: set = set()
        self.ready: set | None = None

    def refresh(self, st: LedgerState, fl: Flights) -> None:
        with self.lock:
            busy = set(fl.busy) | set(self.mine) | self.finished
            self.queue = deque(k for k in pending(self.job.keys(), st, busy) if self.ready is None or k[0] in self.ready)
            for k, a in list(st.attempts.items()) + list(fl.attempts.items()):
                self.attempts[k] = max(self.attempts.get(k, 0), a)
            self.earlier = {k: i for k, i in self.earlier.items() if split_id(i)[0] >= st.attempts.get(k, 0)}
            for k, n in st.failures.items():
                self.failures[k] = max(self.failures.get(k, 0), n)
            self.busy_elsewhere = set(fl.busy)
            self.known = True

    def close(self) -> None:
        with self.lock:
            self.stopping.set()

    def is_open(self) -> bool:
        return not self.stopping.is_set()

    def pause(self, paused: bool) -> None:
        with self.lock:
            self.paused = paused

    def in_flight(self) -> list[int]:
        with self.lock:
            return sorted(self.mine.values())

    def complete(self) -> bool:
        with self.lock:
            return self._complete()

    def _complete(self) -> bool:
        return self.known and not self.paused and not self.queue and not self.mine and not self.busy_elsewhere

    def _load_earlier(self) -> None:
        if self.loaded:
            return
        found = read_earlier(self.job, self.host)
        with self.lock:
            self.loaded = True
            for k, i in found.items():
                self.earlier[k] = max(self.earlier.get(k, 0), i)
                if k not in self.mine:
                    self.attempts[k] = max(self.attempts.get(k, 0), split_id(i)[0] + 1)

    def write_inflight(self) -> None:
        with self.wlock:
            try:
                self._load_earlier()
                with self.lock:
                    mine = sorted(self.mine.values())
                    earlier = sorted(set(self.earlier.values()) - set(mine))
                write_inflight(self.job, self.host, mine, earlier)
            except OSError as e:
                elog(f"[eval] could not write the in-flight file ({e}); retrying")

    def _fits(self, k, addr: str) -> bool:
        si = k[0]
        limit = self.job.stages[si].plan.host_games
        others = {m[0] for m in self.mine} | {b[0] for b in self.busy_elsewhere}
        if any(o != si and (limit is not None or self.job.stages[o].plan.host_games is not None) for o in others):
            return False
        if limit is None:
            return True
        if self.caps.get(addr, 0) < limit:
            if (addr, si) not in self.warned:
                self.warned.add((addr, si))
                elog(f"[eval] host {addr} runs fewer than host_games = {limit} games at once: no game of stage `{self.job.stages[si].name}` there (050-R9)")
            return False
        return sum(1 for a in self.where.values() if a == addr) < limit

    def _bots_fit(self, k, addr: str | None) -> bool:
        limits = self.job.stages[k[0]].plan.bot_host_games
        if not limits:
            return True
        there = [m for m in self.mine if self.where.get(m) == addr] + [b for b in self.busy_elsewhere if b not in self.mine]
        return all(sum(1 for o in there if b in job_bots(self._game(o))) < limits[b] for b in job_bots(self._game(k)) if b in limits)

    def _game(self, k):
        return self.jobs[k[0]][k[1] - 1]

    def _pick(self, addr: str | None):
        if self.paused or not self.queue or not self._fits(self.queue[0], addr):
            return None
        stage = self.queue[0][0]
        for k in self.queue:
            if k[0] != stage:
                return None
            if self._bots_fit(k, addr):
                return k
        return None

    def next(self, addr: str | None = None):
        while True:
            with self.lock:
                if self.stopping.is_set() or addr in self.leaving:
                    return None
                k = self._pick(addr)
                if k is not None:
                    self.queue.remove(k)
                    a = self.attempts.get(k, 0)
                    base = self._game(k)
                    job = replace(base, spec=replace(base.spec, game_id=(k[0] + 1) * STAGE_BASE + k[1]), attempt=a)
                    self.attempts[k] = a + 1
                    self.mine[k] = hostd_id(k[0], k[1], a)
                    self.where[k] = addr
                    break
                if self._complete():
                    return None
            time.sleep(WAIT_S)
        self.write_inflight()
        return job

    def requeue(self, job) -> None:
        k = key_of(job.spec.game_id)
        with self.lock:
            self.mine.pop(k, None)
            self.where.pop(k, None)
            self.attempts[k] = job.attempt
            self.queue.appendleft(k)
        self.write_inflight()

    def done(self, job, outcome: str, detail: str | None) -> None:
        k = key_of(job.spec.game_id)
        with self.lock:
            if k in self.mine:
                self.earlier[k] = max(self.earlier.get(k, 0), self.mine.pop(k))
            self.where.pop(k, None)
            if not retryable(outcome, detail):
                self.finished.add(k)
            else:
                if is_failure(outcome, detail):
                    self.failures[k] = self.failures.get(k, 0) + 1
                n = self.failures.get(k, 0)
                if n >= self.job.max_attempts:
                    elog(f"[eval] WARNING: game {k[1]} of stage `{self.job.stages[k[0]].name}` given up after {n} failed attempts (max_attempts, no result)")
                    self.finished.add(k)
                else:
                    self.queue.appendleft(k)
        self.write_inflight()


class EvalWorker:
    def __init__(self, job_dir: Path, cfg: StorageConfig, priority: int, backend: str, local_hostd: str | None, stop, agent: dict | None = None,
                 tick: float = 5.0, every: float = 60.0, infer: dict | None = None, start_server=None):
        self.job = EvalJob.load(job_dir)
        self.bots = recorded_bots(self.job.dir)
        check_name(cfg.host)
        self.branches: dict = {}
        self.checkpoints: list[str] = []
        for si, s in enumerate(self.job.stages):
            mine = {c for c, _ in model_players(s.plan)}
            if len(mine) > 1:
                raise JobError(f"stage `{s.name}` has players of {len(mine)} checkpoints {sorted(mine)}: an inference server serves one checkpoint, "
                               "so a stage plays one checkpoint (060-R5)")
            for c, _ in model_players(s.plan):
                if c not in self.checkpoints:
                    self.checkpoints.append(c)
            if s.plan.uses_branch_keys():
                from uranium.runner.branch import BranchConfig, BranchError

                try:
                    self.branches[si] = BranchConfig.load(s.plan, s.path, self.job.sub(s.name), expand(s.plan, ""))
                except BranchError as e:
                    raise JobError(f"stage `{s.name}`: {e}") from None
        a = agent or {}
        i = infer or {}
        env_listen = os.environ.get("URANIUM_AGENT_LISTEN", "").strip()
        base = a.get("listen") or env_listen or "127.0.0.1:7600"
        pub = a.get("public") or ("" if a.get("listen") or not env_listen else os.environ.get("URANIUM_AGENT_PUBLIC_ADDR", "").strip())
        self.infer_host, self.infer_port = split_addr(i.get("listen") or f"{split_addr(base)[0]}:{INFER_PORT}")
        self.infer_public = i.get("public") or (split_addr(pub)[0] if pub else self.infer_host)
        self.start_server = start_server or start_infer
        self.server: Infer | None = None
        self.cfg = cfg
        self.priority = priority
        self.backend = backend
        self.local_hostd = local_hostd
        self.stop = stop
        self.tick = tick
        self.every = every
        self.record_pause = 2.0
        self.lease: Lease | None = None
        self.lease_lock = threading.Lock()
        self.lost = threading.Event()
        self.lease_unknown = threading.Event()
        self.closed = threading.Event()
        self.marked = False
        self.recorded: set = set()
        self.agent = None
        if any(local_agent_needed(m) for s in self.job.stages for m in s.plan.matchups):
            from uranium.runner import agent as ag

            results = self.job.sub("results") / f"{cfg.host}.jsonl"
            results.parent.mkdir(parents=True, exist_ok=True)
            if a.get("listen"):
                self.agent = ag.LocalAgent(a["listen"], results, a.get("public"))
            else:
                listen = ag.listen_addr()
                self.agent = ag.LocalAgent(listen, results, a.get("public") or ag.public_addr(listen))
        games = sum(s.games() for s in self.job.stages)
        elog(f"[eval] job {self.job.dir} ({len(self.job.stages)} stages, {games} games), host {cfg.host} priority {priority} backend {backend}"
             + (f", agent at {self.agent.addr}" if self.agent else "")
             + (f", models {self.checkpoints} served one at a time from {self.infer_public}:{self.infer_port}" if self.checkpoints else ""))
        if local_hostd:
            clear_leaving(self.job, local_hostd)
        try:
            hosts = load_hosts(self.job.hosts_file)
        except (OSError, PlanError, ValueError):
            hosts = []
        for h in hosts:
            if loopback(h.addr):
                elog(f"[eval] WARNING: hosts file entry {h.addr} is a loopback address; with workers on several PCs give every host its LAN address (020-R15 ①)")
        if self.agent is not None and loopback(self.agent.addr) and any(not loopback(h.addr) for h in hosts):
            elog(f"[eval] WARNING: the bridges connect to {self.agent.addr}, a loopback address, but the hosts file has LAN hosts: "
                 "their games never reach this agent (give --agent-listen / --agent-public a LAN address)")
        if self.checkpoints and loopback(self.infer_public) and any(not loopback(h.addr) for h in hosts):
            elog(f"[eval] WARNING: model games connect to {self.infer_public}, a loopback address, but the hosts file has LAN hosts: "
                 "their games never reach the inference servers (give --infer-listen / --infer-public a LAN address)")
        self.beat = threading.Thread(target=self._heartbeat, daemon=True)
        self.beat.start()

    def stop_level(self) -> int:
        return self.stop.count

    def _status(self, holding: bool) -> None:
        try:
            write_worker(self.cfg, self.priority, self.backend, self.job.lease_id if holding else None, STATUS_SUFFIX)
        except OSError as e:
            elog(f"[eval] could not write the worker status ({e})")

    def _heartbeat(self) -> None:
        last = time.monotonic()
        while not self.closed.wait(0.5):
            if time.monotonic() - last < self.cfg.heartbeat_every:
                continue
            last = time.monotonic()
            with self.lease_lock:
                if self.lease is None:
                    continue
                s = self.lease.heartbeat()
                if isinstance(s, Lost):
                    self.lease = None
                    self.lost.set()
                    self.lease_unknown.clear()
                    elog(f"[eval] the lease went to {s.holder.host} (pid {s.holder.pid}): no new game here")
                    continue
                if not isinstance(s, Held):
                    self.lease_unknown.set()
                    elog(f"[eval] lease heartbeat failed ({s.error}); no new game until it works again")
                    continue
                self.lease_unknown.clear()
                self._status(True)

    def _mark_leaving(self) -> None:
        if self.local_hostd and not self.marked:
            try:
                mark_leaving(self.job, self.local_hostd)
                self.marked = True
                elog(f"[eval] {self.local_hostd} marked as leaving: no new game goes there")
            except OSError as e:
                elog(f"[eval] could not mark {self.local_hostd} as leaving ({e}); retrying")

    def snapshot(self, obs: ContentObserver) -> tuple[LedgerState, Flights]:
        fl = flights(self.job, self.cfg.host, obs, self.cfg.stale_after)
        return ledger_state(read_records(self.job), self.job.max_attempts), fl

    def _sleep(self, s: float) -> None:
        end = time.monotonic() + s
        level = self.stop_level()
        while time.monotonic() < end and self.stop_level() == level:
            time.sleep(0.1)

    def wait_lease(self) -> str:
        locks, yields, obs = ContentObserver(), ContentObserver(), ContentObserver()
        asked = False
        said = [""]

        def note(s: str) -> None:
            if s != said[0]:
                elog(f"[eval] {s}")
                said[0] = s

        lid = self.job.lease_id
        while True:
            if self.stop_level() > 0:
                self._mark_leaving()
                if asked:
                    attempt(clear_yield, self.cfg, lid)
                return "stopped"
            self._status(False)
            try:
                st, fl = self.snapshot(obs)
                if not pending(self.job.keys(), st, fl.busy) and not fl.busy:
                    if asked:
                        attempt(clear_yield, self.cfg, lid)
                    return "done"
            except (OSError, ValueError) as e:
                note(f"ledger unreadable ({e}); waiting")
            now = time.monotonic()
            v = locks.watch(lid, attempt(peek_lock, self.cfg, lid), now, self.cfg.stale_after)
            take = None
            if isinstance(v, Absent):
                y = yields.watch(lid, attempt(read_yield, self.cfg, lid), now, YIELD_EXPIRY)
                if isinstance(y, Fresh) and y.value.host != self.cfg.host:
                    note(f"lease free but reserved for {y.value.host} (yield request); waiting")
                elif isinstance(y, Unknown):
                    note(f"yield request unreadable ({y.error}); waiting")
                else:
                    if isinstance(y, Expired):
                        attempt(remove_yield_if, self.cfg, lid, y.value)
                    take = NO_TAKE_OVER
            elif isinstance(v, Unknown):
                note(f"lease unreadable ({v.error}); waiting")
            elif v.value.host == self.cfg.host:
                take = NO_TAKE_OVER
            elif isinstance(v, Expired):
                take = TakeOver.if_unchanged(v.value)
            else:
                w = read_worker(self.cfg, v.value.host, STATUS_SUFFIX)
                theirs = w.priority if w is not None and w.run == lid else None
                if theirs is not None and self.priority > theirs:
                    mine = attempt(read_yield, self.cfg, lid)
                    if not asked or not (mine is not None and not isinstance(mine, BaseException) and mine.host == self.cfg.host):
                        try:
                            request_yield(self.cfg, lid, self.priority)
                            asked = True
                            note(f"asked {v.value.host} (priority {theirs}) to yield the lease (061-R14)")
                        except OSError as e:
                            note(f"could not write a yield request ({e}); retrying")
                else:
                    note(f"lease held by {v.value.host}; waiting")
            if take is not None:
                try:
                    lease = Lease(self.cfg, lid, take)
                except (LockBusy, OSError, ValueError) as e:
                    note(f"lease not taken: {e}")
                else:
                    attempt(clear_yield, self.cfg, lid)
                    with self.lease_lock:
                        self.lease = lease
                    self.lost.clear()
                    self.lease_unknown.clear()
                    self._status(True)
                    elog(f"[eval] holding the lease of {lid}")
                    return "lease"
            self._sleep(self.tick * 2)

    def release(self, why: str) -> None:
        with self.lease_lock:
            lease, self.lease = self.lease, None
            if lease is not None:
                try:
                    lease.release()
                    elog(f"[eval] lease released ({why})")
                except OSError as e:
                    elog(f"[eval] could not remove the lease file ({e}); it expires (061-R5)")
            self._status(False)

    def stage_models(self, si: int) -> list[str]:
        return [c for c, _ in model_players(self.job.stages[si].plan)]

    def warmup_batch(self, checkpoint: str) -> int:
        per_game = max((sum(1 for p in (m.p0, m.p1) if p.model() is not None and p.model()[0] == checkpoint)
                        for s in self.job.stages for m in s.plan.matchups), default=1)
        try:
            hosts = load_hosts(self.job.hosts_file)
        except (OSError, PlanError, ValueError):
            hosts = []
        slots = 0
        for h in hosts:
            try:
                slots += rn.host_slots(h, rn.capabilities(h.addr), None) or 0
            except (OSError, rn.RunError, EOFError, control.ControlError):
                continue
        return min(per_game * slots, INFER_BATCH) or INFER_BATCH

    def pick_checkpoint(self, left: set) -> str | None:
        return next((c for c in self.checkpoints if any(c in self.stage_models(si) for si in left)), None)

    def playable(self, checkpoint: str | None) -> set:
        return {si for si in range(len(self.job.stages)) if set(self.stage_models(si)) <= ({checkpoint} if checkpoint and self.server else set())}

    def start_model(self, c: str, abort=None) -> bool:
        seed = random.SystemRandom().randrange(1, 1 << 31)
        log_path = self.job.sub("logs") / f"{self.cfg.host}-infer-{time.strftime('%Y%m%d_%H%M%S')}.log"
        addr = f"{self.infer_host}:{self.infer_port}"
        elog(f"[eval] loading model {c} on {addr} ({self.backend}, seed {seed}, log {log_path})")
        try:
            self.server = self.start_server(c, addr, f"{self.infer_public}:{self.infer_port}", self.backend, seed, log_path, self.warmup_batch(c),
                                            abort=abort)
        except (RuntimeError, OSError, ValueError) as e:
            if abort is not None and abort():
                elog(f"[eval] model {c} load cancelled")
                return False
            elog(f"[eval] ERROR: model {c} not loaded: {e}; its stages get no game (020-R15 ②). If another program holds {addr}, "
                 "give another address with --infer-listen")
            return False
        wu = self.server.warmup or {}
        elog(f"[eval] model {c} loaded, warm-up {wu.get('shapes')} shapes in {wu.get('seconds')} s"
             + (f", WARNING: out of memory at {wu['out_of_memory']} (those shapes run without a graph)" if wu.get("out_of_memory") else ""))
        return True

    def stop_models(self) -> None:
        s, self.server = self.server, None
        if s is None:
            return
        try:
            s.close()
        except (OSError, RuntimeError) as e:
            elog(f"[eval] closing the inference server of {s.checkpoint}: {e}")
        elog(f"[eval] model {s.checkpoint} unloaded")

    def _infer_of(self, job, index: int) -> Infer | None:
        m = job.models[index] or next((x for x in job.models if x is not None), None)
        if m is None:
            return None
        if self.server is None or self.server.checkpoint != m[0]:
            raise RuntimeError(f"model {m[0]} is not loaded")
        return self.server

    def _agents(self, job, want: list[int]) -> list[tuple[object, list[int]]]:
        groups: dict = {}
        for i in want:
            s = self._infer_of(job, i)
            a = s.agent if s is not None else self.agent
            groups.setdefault(id(a), (a, []))[1].append(i)
        return list(groups.values())

    def _with_addrs(self, job):
        if not any(m is not None for m in job.models):
            return job
        players = [replace(p, agent_addr=self._infer_of(job, i).addr) if p.kind == "bridge" else p for i, p in enumerate(job.spec.players)]
        return replace(job, spec=replace(job.spec, players=players))

    def _spec(self, job, index: int):
        si, g = key_of(job.spec.game_id)
        local = replace(job, spec=replace(job.spec, game_id=g))
        return rn.policy_spec(self.job.stages[si].plan.concede, local, index, self.branches.get(si))

    def _left(self, st: LedgerState) -> set:
        return {k[0] for k in pending(self.job.keys(), st, set())}

    def _readable(self, obs: ContentObserver):
        said = False
        while self.stop_level() == 0 and not self.lost.is_set():
            try:
                return self.snapshot(obs)
            except (OSError, ValueError) as e:
                if not said:
                    elog(f"[eval] ledger unreadable ({e}); no game until it can be read")
                    said = True
                self._sleep(self.tick * 2)
        return None

    def _outcome(self, obs: ContentObserver, failed: bool) -> str:
        if failed:
            return MODELS_FAILED
        try:
            st, _ = self.snapshot(obs)
        except (OSError, ValueError):
            return NEXT_CHECKPOINT
        return NEXT_CHECKPOINT if self._left(st) else "done"

    def dispatch(self) -> str:
        source = LedgerSource(self.job, self.cfg.host, self.agent.addr if self.agent else "")
        source.finished |= self.recorded
        source.ready = set()
        obs = ContentObserver()
        recorder = rn.Recorder(self.job.sub("games") / f"{self.cfg.host}.jsonl")
        sh = rn.Shared(source, recorder, self.job.dir, {}, threading.Lock(), threading.Event(), [0], self.agent, False)
        sh.tag = lambda job, addr: self._tag(source, job, addr)
        sh.finish = lambda job, rec, blob: self._finish(source, recorder, job, rec, blob)
        sh.records_at = self._records_at
        sh.spec_of = self._spec
        sh.agents_of = self._agents
        end: list = [None]
        quit_ = threading.Event()
        t = threading.Thread(target=self._watch, args=(source, sh, end, quit_, obs), daemon=True)
        t.start()
        failed = False
        try:
            snap = self._readable(obs)
            if snap is not None and source.is_open():
                st, fl = snap
                ckpt = self.pick_checkpoint(self._left(st))
                if ckpt is not None:
                    failed = not self.start_model(ckpt, abort=lambda: not source.is_open())
                ready = self.playable(ckpt)
                source.jobs = [[self._with_addrs(j) if si in ready and self.stage_models(si) else j for j in js] for si, js in enumerate(source.jobs)]
                if self.server is not None:
                    sh.results = rn.Recorder(self.job.sub("results") / f"{self.cfg.host}.infer.jsonl")
                with source.lock:
                    source.ready = ready
                source.refresh(st, fl)
                source.write_inflight()
                while not source.loaded and source.is_open():
                    self._sleep(self.tick * 2)
                    source.write_inflight()
                self._run_hosts(source, sh)
        finally:
            quit_.set()
            t.join()
            recorder.close()
            if sh.results is not None:
                sh.results.close()
            source.write_inflight()
            self.recorded |= source.finished
            self.stop_models()
        if end[0] is None and sh.agent_lost:
            elog(f"[eval] ERROR: the inference server stopped answering ({sh.agent_lost[0]}); its games are played again by the next run")
        e = end[0] or ("stopped" if self.stop_level() > 0 else AGENT_LOST if sh.agent_lost else self._outcome(obs, failed))
        if e in ("done", MODELS_FAILED, AGENT_LOST, NEXT_CHECKPOINT):
            self.release("job complete" if e == "done" else e)
        return e

    def _tag(self, source: LedgerSource, job, addr: str) -> dict:
        si = key_of(job.spec.game_id)[0]
        hg = self.job.stages[si].plan.host_games
        out = {"stage": self.job.stages[si].name, "infer_host": self.cfg.host, "backend": self.backend,
               "host_games": hg if hg is not None else source.caps.get(addr)}
        m = next((x for x in job.models if x is not None), None)
        s = self.server
        if m is not None and s is not None and s.checkpoint == m[0]:
            wu = s.warmup or {}
            out.update(precision=PRECISION.get(self.backend), infer_seed=s.seed, infer_warmup_s=wu.get("seconds"))
            if wu.get("out_of_memory"):
                out["infer_warmup_oom"] = wu["out_of_memory"]
        return out

    def _records_at(self, game_id: int) -> tuple[Path, int]:
        si, g = key_of(game_id)
        return self.job.sub(self.job.stages[si].name) / "records", g

    def _finish(self, source: LedgerSource, recorder, job, rec: dict, blob: bytes | None) -> None:
        si, g = key_of(job.spec.game_id)
        rec["game_id"] = rec["hostd_id"]
        if retryable(rec["outcome"], rec.get("detail")):
            rec["retry"] = True
        for i in range(RECORD_TRIES):
            try:
                recorder.write(rec)
                break
            except OSError as e:
                elog(f"[eval] could not write the record of game {g} ({e}); retrying")
                time.sleep(self.record_pause * (i + 1))
        else:
            elog(f"[eval] WARNING: the record of game {g} of stage `{self.job.stages[si].name}` was not written: played again")
            source.done(job, "Stopped", RECORD_NOT_WRITTEN)
            return
        if blob and rec["outcome"] == "Finished":
            try:
                save_replay(self.job.sub(self.job.stages[si].name) / "replays", g, blob)
            except OSError as e:
                elog(f"[eval] could not write the replay of game {g}: {e}")
        source.done(job, rec["outcome"], rec.get("detail"))

    def _watch(self, source: LedgerSource, sh, end: list, quit_: threading.Event, obs: ContentObserver) -> None:
        forced = False
        last = time.monotonic()
        unknown = False
        gave_up = 0

        def set_end(e: str) -> None:
            if end[0] is None:
                end[0] = e

        while not quit_.is_set():
            level = self.stop_level()
            if level >= 1:
                self._mark_leaving()
            if level >= 1 and source.is_open():
                source.close()
                source.write_inflight()
                set_end("stopped")
                self.release("Ctrl+C")
                elog(f"[eval] finishing {len(source.in_flight())} games in flight, then stopping (020-R15 ⑤)")
            if level >= 2 and not forced:
                forced = True
                sh.hard_stop.set()
                with sh.lock:
                    for c, hid in list(sh.inflight.values()):
                        try:
                            c.send(Message("stop_game", {"game_id": hid}))
                        except OSError:
                            pass
            if source.is_open():
                y = yield_by_other(self.cfg, self.job.lease_id)
                if y is not None:
                    source.close()
                    source.write_inflight()
                    set_end("yielded")
                    self.release(f"yield to {y.host} (priority {y.priority})")
                    elog(f"[eval] finishing {len(source.in_flight())} games in flight here; {y.host} plays the next games (061-R14)")
                elif self.lost.is_set():
                    source.close()
                    set_end("lost")
            if time.monotonic() - last >= self.tick * 6:
                last = time.monotonic()
                try:
                    st, fl = self.snapshot(obs)
                except (OSError, ValueError) as e:
                    if not unknown:
                        elog(f"[eval] ledger unreadable ({e}); keeping the last queue, no new game until it can be read")
                    unknown = True
                else:
                    if unknown:
                        elog("[eval] ledger readable again")
                    unknown = False
                    if len(st.gave_up) > gave_up:
                        elog(f"[eval] WARNING: {len(st.gave_up)} games given up after max_attempts")
                    gave_up = len(st.gave_up)
                    source.refresh(st, fl)
            source.pause(unknown or self.lease_unknown.is_set())
            source.write_inflight()
            stop_at = time.monotonic() + self.tick
            while time.monotonic() < stop_at and not quit_.is_set() and self.stop_level() == level:
                time.sleep(0.1)

    def _leaving_now(self, source: LedgerSource, sh) -> None:
        got = read_leaving(self.job)
        if got is not None:
            source.leaving = got
            sh.leaving = got

    def _run_hosts(self, source: LedgerSource, sh) -> None:
        live: dict[str, list[threading.Thread]] = {}
        said_down: set = set()
        said_bots: dict[str, list[str]] = {}
        while True:
            live = {a: [t for t in ts if t.is_alive()] for a, ts in live.items()}
            live = {a: ts for a, ts in live.items() if ts}
            self._leaving_now(source, sh)
            active = source.is_open() and not source.complete()
            if not active and not live:
                return
            if active:
                try:
                    hosts = load_hosts(self.job.hosts_file)
                except (OSError, PlanError, ValueError) as e:
                    elog(f"[eval] could not read the hosts file ({e}); keeping the hosts in use")
                    hosts = []
                for h in hosts:
                    if h.addr in live or h.addr in source.leaving:
                        continue
                    try:
                        caps = rn.capabilities(h.addr)
                    except (OSError, rn.RunError, EOFError, control.ControlError) as e:
                        if h.addr not in said_down:
                            said_down.add(h.addr)
                            elog(f"[eval] hostd {h.addr} unreachable, trying again every {int(self.every)}s: {e}")
                        continue
                    said_down.discard(h.addr)
                    wrong = bot_problems(self.bots, h.addr, caps.get("oss_bot_sha256"))
                    if wrong:
                        if said_bots.get(h.addr) != wrong:
                            said_bots[h.addr] = wrong
                            elog(f"[eval] WARNING: host {h.addr} not used, its bot files differ from protocol.json, checking again every "
                                 f"{int(self.every)}s (050-R9): " + "; ".join(wrong))
                        continue
                    said_bots.pop(h.addr, None)
                    cap = rn.host_slots(h, caps, None)
                    want = [s.plan.host_games or cap for s in self.job.stages]
                    slots = max([w for w in want if w <= cap], default=0)
                    if slots == 0:
                        elog(f"[eval] WARNING: host {h.addr} runs at most {cap} games at once, below host_games of every stage; not used (050-R9)")
                        continue
                    source.caps[h.addr] = cap
                    sh.slots[h.addr] = slots
                    ids = {i.split("@")[0]: i for i in caps.get("oss_bots", [])}
                    elog(f"[eval] host {h.addr}: {slots} slots")
                    ts = [threading.Thread(target=rn.worker, args=(h.addr, ids, sh), daemon=True) for _ in range(slots)]
                    for t in ts:
                        t.start()
                    live[h.addr] = ts
            until = time.monotonic() + self.every
            marks = time.monotonic()
            while time.monotonic() < until:
                if not (source.is_open() and not source.complete()) and not any(t.is_alive() for ts in live.values() for t in ts):
                    break
                time.sleep(0.2)
                if time.monotonic() - marks >= 5.0:
                    marks = time.monotonic()
                    self._leaving_now(source, sh)

    def wait_local_hostd_idle(self) -> None:
        addr = self.local_hostd
        if not addr:
            return
        self._mark_leaving()
        said = None
        while True:
            try:
                c = rn.HostConn(addr)
                try:
                    c.send(Message("status"))
                    m = c.recv()
                finally:
                    c.close()
                running = len(m.body.get("running", []))
            except (OSError, rn.RunError, EOFError, control.ControlError) as e:
                elog(f"[eval] hostd {addr} not reachable ({e}); not waiting for it")
                return
            if running == 0:
                return
            if self.stop_level() >= 2:
                elog(f"[eval] Ctrl+C again: {running} games on {addr} end with its hostd (played again later)")
                return
            if running != said:
                elog(f"[eval] waiting for {running} games on {addr} before stopping its hostd (Ctrl+C again: stop now)")
                said = running
            time.sleep(5)

    def _close_inflight(self) -> None:
        left = read_earlier(self.job, self.cfg.host)
        if left:
            try:
                used = ledger_state(read_records(self.job), None).attempts
            except (OSError, ValueError, JobError) as e:
                elog(f"[eval] ledger unreadable ({e}); all game numbers of this worker stay in the in-flight file")
                used = {}
            left = {k: i for k, i in left.items() if split_id(i)[0] >= used.get(k, 0)}
        if left:
            write_inflight(self.job, self.cfg.host, [], list(left.values()))
            return
        try:
            inflight_path(self.job, self.cfg.host).unlink()
        except FileNotFoundError:
            pass

    def close(self) -> None:
        self.closed.set()
        self.stop_models()
        if self.stop_level() > 0:
            self._mark_leaving()
        self.release("worker stops")
        attempt(clear_yield, self.cfg, self.job.lease_id)
        self._close_inflight()
        if self.agent is not None:
            self.agent.close()


def job_dir(job: str) -> Path:
    p = Path(job)
    if p.is_absolute() or p.exists():
        return p
    shared = os.environ.get("URANIUM_SHARED_DIR", "")
    return Path(shared) / p if shared else p


def loopback(addr: str) -> bool:
    return addr.startswith("127.") or addr.startswith("localhost") or addr.startswith("[::1]")


def save_replay(d: Path, g: int, data: bytes) -> None:
    d.mkdir(parents=True, exist_ok=True)
    write_atomic(d / f"g{g}.rep", data)


def start_hostd(listen: str, log: str | None):
    env = dict(os.environ, URANIUM_HOSTD_LISTEN=listen)
    cmd = [sys.executable, "-m", "uranium", "hostd", "serve"]
    if sys.platform == "win32":
        p = subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP, env=env)
    else:
        with open(f"{log}.hostd" if log else os.devnull, "ab") as out:
            p = subprocess.Popen(cmd, start_new_session=True, env=env, stdout=out, stderr=out)
    elog(f"[eval] hostd pid {p.pid}")
    return p


def tee_stderr(path: str) -> None:
    import atexit

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    log = open(path, "ab", buffering=0)
    console = os.dup(2)
    r, w = os.pipe()
    os.dup2(w, 2)
    os.close(w)
    sys.stderr = open(2, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)

    def pump() -> None:
        while chunk := os.read(r, 65536):
            for out in (lambda c: os.write(console, c), log.write):
                try:
                    out(chunk)
                except OSError:
                    pass

    t = threading.Thread(target=pump, name="stderr-tee", daemon=True)
    t.start()

    def drain() -> None:
        sys.stderr.flush()
        os.close(2)
        t.join(timeout=5)

    atexit.register(drain)


def worker_main(argv: list[str]) -> int:
    from uranium.storage.stop import install_drain_handler

    p = argparse.ArgumentParser(prog="python -m uranium eval-worker", description=__doc__)
    p.add_argument("--job", required=True, help="job folder with job.toml; relative paths are under URANIUM_SHARED_DIR")
    p.add_argument("--priority", type=int, required=True, help="the faster inference host gets the larger number (061-R14)")
    p.add_argument("--backend", choices=["cuda", "rocm", "cpu"], required=True, help="inference backend recorded per game (020-R15 ⑧)")
    p.add_argument("--local-hostd", help="this PC's hostd address in the hosts file: no new game goes there once this worker stops")
    p.add_argument("--hostd", action="store_true", help="start this PC's hostd (`python -m uranium hostd serve` on --local-hostd) in its own console, stopped after its games")
    p.add_argument("--agent-listen", help="built-in agent server listen address (default URANIUM_AGENT_LISTEN, then 127.0.0.1:7600)")
    p.add_argument("--agent-public", help="address the bridges connect to (default: URANIUM_AGENT_PUBLIC_ADDR when the listen address comes from URANIUM_AGENT_LISTEN, else the bound address)")
    p.add_argument("--infer-listen", help=f"the model inference server (one checkpoint at a time, 060-R5) listens on host:port (default: the agent listen host, port {INFER_PORT})")
    p.add_argument("--infer-public", help="host the bridges connect to for model games (default: the --agent-public host, else the --infer-listen host)")
    p.add_argument("--log", help="also append everything written to stderr to this file")
    a = p.parse_args(argv)
    if a.hostd and not a.local_hostd:
        print("Error: --hostd needs --local-hostd", file=sys.stderr)
        return 2
    if a.log:
        tee_stderr(a.log)
    try:
        cfg = StorageConfig.from_env()
        stop = install_drain_handler("eval")
        w = EvalWorker(job_dir(a.job), cfg, a.priority, a.backend, a.local_hostd, stop, {"listen": a.agent_listen, "public": a.agent_public},
                       infer={"listen": a.infer_listen, "public": a.infer_public})
    except (JobError, RuntimeError, OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    hostd = start_hostd(a.local_hostd, a.log) if a.hostd else None
    try:
        while True:
            end = w.wait_lease()
            if end != "lease":
                elog(f"[eval] {end}")
                break
            end = w.dispatch()
            elog(f"[eval] lease period ended: {end}")
            if end in ("done", "stopped", MODELS_FAILED, AGENT_LOST):
                break
    finally:
        w.close()
        if hostd is not None:
            w.wait_local_hostd_idle()
            hostd.terminate()
            try:
                hostd.wait(timeout=15)
            except subprocess.TimeoutExpired:
                hostd.kill()
            elog("[eval] hostd stopped")
    return 1 if end in (MODELS_FAILED, AGENT_LOST) else 0


def status_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium eval-status", description=__doc__)
    p.add_argument("--job", required=True)
    p.add_argument("--no-write", action="store_true", help="only print the progress")
    a = p.parse_args(argv)
    try:
        cfg = StorageConfig.from_env()
    except RuntimeError:
        cfg = None
    try:
        print(status(job_dir(a.job), not a.no_write, cfg))
    except (JobError, OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    return 0
