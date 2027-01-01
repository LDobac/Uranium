"""Run a matchup plan on hostd hosts (020): `python -m uranium run --plan <plan.toml>`, resumable per game (020-R23)."""

import argparse
import hashlib
import json
import os
import signal
import socket
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from uranium import proto
from uranium.fsutil import write_durable
from uranium.hostd import control
from uranium.hostd.control import Message
from uranium.runner import report
from uranium.runner.plan import HostEntry, Job, Plan, PlanError, expand, hosts_file, job_bots, load_hosts, load_plan, start_order

RETRY_OUTCOMES = ("Stopped",)
QUARANTINED = "configuration quarantined"
HOSTD_LOST = "hostd lost"
BRIDGE_NEVER_CONNECTED = "bridge never connected"
SESSION_LOST = "session lost"
REPLAY_MISSING = "replay missing"
RECORD_MISSING = "decision record missing"
ONLY_LOST_LEFT = 4
LOST_REDOS = 3
AGENT_GONE = "agent_gone"
OPPONENT_CRASH = "opponent crash"
OPPONENT_LOST = "opponent lost"
WALL_LIMIT = "wall-clock limit"
CAPACITY_PAUSE_S = 2.0
FREED_WAIT_S = 0.2
CONNECT_TIMEOUT_S = 10.0
HOSTD_PING_S = 60.0
HOSTD_SILENT_S = 600.0
ATTEMPT_STRIDE = 10_000_000
KEEP_TRIES = 4
KEEP_PAUSE_S = 0.5


class RunError(RuntimeError):
    pass


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def is_final(rec: dict) -> bool:
    if rec.get("outcome") in RETRY_OUTCOMES:
        return False
    detail = rec.get("detail") or ""
    if rec.get("outcome") == "Rejected" and detail.startswith(QUARANTINED):
        return False
    if rec.get(AGENT_GONE) and rec.get("outcome") in ("Aborted", "Timeout"):
        return False
    return not (rec.get("outcome") == "Aborted" and (detail.startswith(HOSTD_LOST) or detail.startswith(BRIDGE_NEVER_CONNECTED)))


def read_records(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return []
    out = []
    for line in text.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and isinstance(r.get("game_id"), int):
            out.append(r)
    return out


def latest(records: list[dict]) -> dict[int, dict]:
    last: dict[int, dict] = {}
    for r in records:
        last[r["game_id"]] = r
    return last


def done_games(records: list[dict]) -> set[int]:
    return {g for g, r in latest(records).items() if is_final(r)}


def bridge_sessions(plan: Plan, record: dict) -> int:
    mi = record.get("matchup")
    if not isinstance(mi, int) or not 0 <= mi < len(plan.matchups):
        return 2
    m = plan.matchups[mi]
    return (m.p0.kind != "oss") + (m.p1.kind != "oss")


def session_lost(record: dict, ended_sessions: int, bridges: int) -> bool:
    return record.get("outcome") == "Finished" and ended_sessions < bridges


def ended_sessions(sessions: list[dict]) -> dict[int, int]:
    out: dict[int, int] = {}
    for s in sessions:
        if s.get("end_frame") is not None and not s.get("error"):
            out[s.get("game_id")] = out.get(s.get("game_id"), 0) + 1
    return out


def mark_lost(plan: Plan, record: dict, ended: dict[int, int]) -> bool:
    if not session_lost(record, ended.get(record.get("hostd_id", record["game_id"]), 0), bridge_sessions(plan, record)):
        return False
    record["hostd_outcome"] = record["outcome"]
    record["outcome"] = "Aborted"
    record["no_result"] = SESSION_LOST
    return True


def sessions_all_ended(plan: Plan, record: dict, ended: dict[int, int]) -> bool:
    return ended.get(record.get("hostd_id", record["game_id"]), 0) >= bridge_sessions(plan, record)


def stuck(plan: Plan, record: dict, ended: dict[int, int]) -> bool:
    return record.get("outcome") == "Timeout" and is_final(record) and not sessions_all_ended(plan, record, ended)


def excused(plan: Plan, record: dict, ended: dict[int, int]) -> str | None:
    from uranium.measure import eval_common as ec

    if not is_final(record):
        return None
    if record.get("outcome") == "Timeout":
        return OPPONENT_LOST if bridge_sessions(plan, record) == 1 and sessions_all_ended(plan, record, ended) else WALL_LIMIT
    if record.get("outcome") != "Aborted" or bridge_sessions(plan, record) > 1:
        return None
    stopped_by_host = (record.get("detail") or "").startswith("launcher exit codes [None,")
    if not stopped_by_host and ended.get(record.get("hostd_id", record["game_id"]), 0) < 1:
        return None
    return OPPONENT_CRASH if ec.opponent_crashes([record]) else OPPONENT_LOST if ec.opponent_lost(record) else None


def mark_aborted(plan: Plan, record: dict, ended: dict[int, int]) -> bool:
    if record.get("outcome") != "Aborted" or record.get("no_result") or not is_final(record) or excused(plan, record, ended):
        return False
    record["hostd_outcome"] = record["outcome"]
    record["no_result"] = SESSION_LOST
    return True


def replay_file(replays: Path, record: dict) -> Path | None:
    name = record.get("replay", f"g{record['game_id']}.rep")
    return replays / name if name else None


def mark_no_replay(plan: Plan, record: dict, replays: Path) -> bool:
    if not plan.save_replay or record.get("outcome") != "Finished":
        return False
    f = replay_file(replays, record)
    try:
        if f is not None and f.stat().st_size > 0:
            return False
    except FileNotFoundError:
        pass
    record["hostd_outcome"] = record["outcome"]
    record["outcome"] = "Aborted"
    record["no_result"] = REPLAY_MISSING
    return True


def unrecorded(sessions: list[dict], folder: Path) -> dict[int, bool]:
    from uranium.decisions import KEY, file_name

    def kept(s: dict) -> bool:
        attempt, game = divmod(s["game_id"], ATTEMPT_STRIDE)
        try:
            return KEY in s and (folder / file_name(game, attempt, int(s["player_index"]))).stat().st_size > 0
        except FileNotFoundError:
            return False

    out: dict[int, bool] = {}
    for s in sessions:
        if s.get("policy") == "model" and not kept(s):
            out[s["game_id"]] = out.get(s["game_id"], True) and KEY in s
    return out


def mark_no_record(record: dict, missing: dict[int, bool]) -> bool:
    if record.get("outcome") != "Finished" or record.get("hostd_id", record["game_id"]) not in missing:
        return False
    record["hostd_outcome"] = record["outcome"]
    record["outcome"] = "Aborted"
    record["no_result"] = RECORD_MISSING
    return True


def last_attempt_sessions(sessions: list[dict]) -> list[dict]:
    return [s for ss in report.latest_sessions(sessions).values() for s in ss]


def broken_try(plan: Plan, record: dict, ended: dict[int, int], replays: Path, missing: dict[int, bool]) -> str | None:
    r = dict(record)
    marked = mark_lost(plan, r, ended) or mark_aborted(plan, r, ended) or mark_no_replay(plan, r, replays) or mark_no_record(r, missing)
    return r["no_result"] if marked else None


def counted_try(plan: Plan, record: dict, ended: dict[int, int], replays: Path, missing: dict[int, bool]) -> str | None:
    if record.get(AGENT_GONE):
        return None
    if stuck(plan, record, ended):
        return WALL_LIMIT
    why = broken_try(plan, record, ended, replays, missing)
    hid = record.get("hostd_id", record["game_id"])
    if why == REPLAY_MISSING and record.get("replay"):
        why = RECORD_MISSING if hid in missing else None
    return None if why == RECORD_MISSING and missing[hid] else why


def given_up(plan: Plan, records: list[dict], ended: dict[int, int], replays: Path, missing: dict[int, bool]) -> dict[int, list[str]]:
    tries: dict[int, list[dict]] = {}
    for r in records:
        tries.setdefault(r["game_id"], []).append(r)
    out = {}
    for g, rs in tries.items():
        if is_final(rs[-1]) and counted_try(plan, rs[-1], ended, replays, missing) is None:
            continue
        why = [w for r in rs if (w := counted_try(plan, r, ended, replays, missing)) is not None]
        if len(why) > LOST_REDOS or WALL_LIMIT in why:
            out[g] = why
    return out


def lost_games(plan: Plan, out: Path, recorded: bool = False) -> tuple[set[int], dict[int, str], dict[int, list[str]]]:
    records, replays = read_records(out / "games.jsonl"), out / "replays"
    sessions = last_attempt_sessions(report.lines(out / "results.jsonl"))
    ended, missing = ended_sessions(sessions), unrecorded(sessions, out / "records") if recorded else {}
    left = {g: why for g, r in latest(records).items() if (why := broken_try(plan, r, ended, replays, missing)) is not None}
    return done_games(records), left, given_up(plan, records, ended, replays, missing)


def owed_games(gave: dict[int, list[str]], redo: dict[int, int]) -> set[int]:
    return {g for g, why in gave.items() if len(why) <= redo.get(g, 0)}


def settled_games(plan: Plan, out: Path, redo_lost: bool, recorded: bool = False, redo: dict[int, int] | None = None) -> set[int]:
    if not redo_lost:
        return done_games(read_records(out / "games.jsonl"))
    done, left, gave = lost_games(plan, out, recorded)
    last = latest(read_records(out / "games.jsonl"))
    odd = {g for g in done if last[g].get("outcome") not in ("Finished", "Aborted", "Timeout")}
    return ((done - left.keys() - odd) | gave.keys()) - owed_games(gave, redo or {})


class Recorder:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        tail = b""
        if path.exists() and path.stat().st_size:
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                tail = f.read(1)
        self.f = open(path, "ab")
        if tail not in (b"", b"\n"):
            self.f.write(b"\n")
        self.lock = threading.Lock()

    def write(self, rec: dict) -> None:
        line = (json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self.lock:
            self.f.write(line)
            self.f.flush()
            os.fsync(self.f.fileno())

    def close(self) -> None:
        self.f.close()


class Queue:
    def __init__(self, jobs: list[Job], bot_limits: dict[str, int] | None = None):
        self.jobs = list(jobs)
        self.bot_limits = dict(bot_limits or {})
        self.running: dict = {}
        self.lock = threading.Lock()
        self.freed = threading.Condition(self.lock)
        self.stopping = threading.Event()

    def _fits(self, job: Job, addr: str | None) -> bool:
        return all(sum(1 for a, bots in self.running.values() if a == addr and b in bots) < self.bot_limits[b]
                   for b in job_bots(job) if b in self.bot_limits)

    def next(self, addr: str | None = None) -> Job | None:
        with self.freed:
            while True:
                if self.stopping.is_set() or not self.jobs:
                    return None
                i = next((i for i, j in enumerate(self.jobs) if self._fits(j, addr)), None)
                if i is not None:
                    job = self.jobs.pop(i)
                    self.running[job.spec.game_id] = (addr, job_bots(job))
                    return job
                self.freed.wait(FREED_WAIT_S)

    def requeue(self, job: Job) -> None:
        with self.freed:
            self.jobs.insert(0, job)
            self.running.pop(job.spec.game_id, None)
            self.freed.notify_all()

    def release(self, job: Job) -> None:
        with self.freed:
            self.running.pop(job.spec.game_id, None)
            self.freed.notify_all()

    def left(self) -> int:
        with self.lock:
            return len(self.jobs)


class HostConn:
    def __init__(self, addr: str):
        host, _, port = addr.rpartition(":")
        self.sock = socket.create_connection((host.strip("[]"), int(port)), timeout=CONNECT_TIMEOUT_S)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rfile = self.sock.makefile("rb", buffering=0)
        self.wlock = threading.Lock()
        try:
            self.send(Message("hello", {"control_version": control.CONTROL_VERSION}))
            m = self.recv()
            if m.kind != "hello":
                raise RunError(f"hostd {addr}: {m.kind} {m.body}")
            self.sock.settimeout(HOSTD_SILENT_S)
        except BaseException:
            self.close()
            raise

    def send(self, m: Message) -> None:
        data = control.encode(m)
        with self.wlock:
            self.sock.sendall(data)

    def recv(self) -> Message:
        return control.read_message(self.rfile.read)

    def wait_finished(self, game_id: int, wall_timeout_s: float) -> Message:
        end = time.monotonic() + wall_timeout_s + HOSTD_SILENT_S
        silent = 0.0
        while True:
            self.sock.settimeout(HOSTD_PING_S)
            try:
                self.sock.recv(1, socket.MSG_PEEK)
            except TimeoutError:
                silent += HOSTD_PING_S
                if silent >= HOSTD_SILENT_S:
                    raise TimeoutError(f"no answer for {HOSTD_SILENT_S:g} s") from None
                if time.monotonic() >= end:
                    raise TimeoutError(f"no game result {HOSTD_SILENT_S:g} s after its wall clock limit of {wall_timeout_s} s") from None
                self.send(Message("status"))
                continue
            self.sock.settimeout(HOSTD_SILENT_S)
            m = self.recv()
            silent = 0.0
            if m.kind == "finished" and m.body.get("game_id") == game_id:
                return m

    def close(self) -> None:
        try:
            self.rfile.close()
            self.sock.close()
        except OSError:
            pass


def capabilities(addr: str) -> dict:
    c = HostConn(addr)
    try:
        c.send(Message("list_capabilities"))
        m = c.recv()
        if m.kind != "capabilities":
            raise RunError(f"hostd {addr}: {m.kind}")
        return m.body
    finally:
        c.close()


def opponent_id(job: Job, oss_ids: dict[str, str]) -> str:
    p = job.spec.players[1]
    if p.kind == "oss":
        return oss_ids.get(p.bot, f"{p.bot}@unknown")
    if job.models[1] is not None:
        return f"model:{job.models[1][0]}"
    race = p.race.lower()
    return f"t0-{race}" if job.t0_builds[1] == "standard" else f"t0-{race}-{job.t0_builds[1]}"


def hostd_id(game_id: int, attempt: int) -> int:
    return attempt * ATTEMPT_STRIDE + game_id


def attempts(records: list[dict]) -> dict[int, int]:
    n: dict[int, int] = {}
    for r in records:
        n[r["game_id"]] = n.get(r["game_id"], 0) + 1
    return n


def policy_spec(plan_concede: bool, job: Job, index: int, branch=None):
    from uranium.agent.policies import PolicySpec

    p = job.spec.players[index]
    extra = branch.spec(job, index) if branch is not None else ""
    if job.models[index] is not None:
        ckpt, sample = job.models[index]
        return PolicySpec(kind="model", seed=job.spec.seed or 0, name=ckpt, surrender=plan_concede, sampling=sample, branch=extra)
    return PolicySpec(kind="t0", build=job.t0_builds[index], seed=job.spec.seed or 0, name=p.name or "", branch=extra)


def bridge_players(job: Job) -> list[int]:
    return [i for i, p in enumerate(job.spec.players) if p.kind == "bridge"]


def never_connected(got: int, want: int) -> str | None:
    return None if got >= want else f"{BRIDGE_NEVER_CONNECTED} ({got} of {want} sessions)"


def game_record(job: Job, host: str, outcome: str, detail: str | None, wall_s: int, oss_ids: dict[str, str], host_games: int | None = None) -> dict:
    p1 = job.spec.players[1]
    p1_kind = f"oss:{p1.bot}" if p1.kind == "oss" else ("model" if job.models[1] is not None else "t0")
    rec = {"game_id": job.spec.game_id, "hostd_id": hostd_id(job.spec.game_id, job.attempt), "matchup": job.matchup, "seed": job.spec.seed,
           "host": host, "map": job.spec.map, "races": [p.race for p in job.spec.players], "p1_kind": p1_kind, "opponent": opponent_id(job, oss_ids),
           "protocol_version": proto.PROTOCOL_VERSION}
    if job.t0_builds[1] != "standard":
        rec["t0_build"] = job.t0_builds[1]
    rec.update({"outcome": outcome, "detail": detail, "wall_s": wall_s})
    if host_games is not None:
        rec["host_games"] = host_games
    return rec


@dataclass
class Shared:
    queue: Queue
    recorder: Recorder
    replays: Path
    inflight: dict
    lock: threading.Lock
    hard_stop: threading.Event
    done: list
    agent: object = None
    concede: bool = False
    slots: dict = field(default_factory=dict)
    leaving: set = field(default_factory=set)
    tag: object = None
    finish: object = None
    results: object = None
    guard: object = None
    branch: object = None
    spec_of: object = None
    agents_of: object = None
    agent_lost: list = field(default_factory=list)
    replay_per_try: bool = False
    agent_gone: set = field(default_factory=set)
    records_at: object = None

    def policy(self, job: Job, index: int):
        if self.spec_of is not None:
            return self.spec_of(job, index)
        return policy_spec(self.concede, job, index, self.branch)

    def agents(self, job: Job, want: list[int]) -> list[tuple[object, list[int]]]:
        if self.agents_of is not None:
            return self.agents_of(job, want)
        return [(self.agent, want)] if want else []

    def owned(self) -> bool:
        if self.guard is None or self.guard():
            return True
        self.queue.stopping.set()
        return False

    def record(self, job: Job, addr: str, outcome: str, detail: str | None, wall_s: int, oss_ids: dict[str, str]) -> dict:
        rec = game_record(job, addr, outcome, detail, wall_s, oss_ids, self.slots.get(addr))
        if self.tag is not None:
            rec.update(self.tag(job, addr))
        return rec

    def end_game(self, job: Job, rec: dict, blob: bytes | None) -> None:
        try:
            self._end_game(job, rec, blob)
        finally:
            if self.finish is None:
                self.queue.release(job)

    def _end_game(self, job: Job, rec: dict, blob: bytes | None) -> None:
        if not self.owned():
            log(f"[run] game {job.spec.game_id} {rec.get('outcome')}: record dropped, the output is no longer ours")
            return
        if self.finish is not None:
            self.finish(job, rec, blob)
            return
        if rec["outcome"] == "Finished":
            attempt = job.attempt if self.replay_per_try else 0
            if blob:
                save_replay(self.replays, job.spec.game_id, blob, attempt)
            if self.replay_per_try and job.spec.save_replay:
                rec["replay"] = replay_name(job.spec.game_id, attempt) if blob else None
        self.recorder.write(rec)


def replay_name(game_id: int, attempt: int) -> str:
    return f"g{game_id}-a{attempt}.rep" if attempt else f"g{game_id}.rep"


def save_replay(dir_: Path, game_id: int, data: bytes, attempt: int = 0) -> None:
    dir_.mkdir(parents=True, exist_ok=True)
    write_durable(dir_ / replay_name(game_id, attempt), data)


class _Game:
    def __init__(self, sh: Shared, job: Job):
        self.sh, self.job, self.settled = sh, job, False

    def requeue(self) -> None:
        self.settled = True
        self.sh.queue.requeue(self.job)

    def end(self, rec: dict, blob: bytes | None) -> None:
        self.settled = True
        self.sh.end_game(self.job, rec, blob)


def worker(addr: str, oss_ids: dict[str, str], sh: Shared) -> None:
    try:
        conn = HostConn(addr)
    except (OSError, RunError, EOFError, control.ControlError) as e:
        log(f"[run] hostd {addr} unreachable: {e}")
        return
    try:
        while True:
            if addr in sh.leaving or not sh.owned():
                return
            job = sh.queue.next(addr)
            if job is None:
                return
            g = _Game(sh, job)
            try:
                if not play(conn, addr, oss_ids, sh, g):
                    return
            except BaseException:
                with sh.lock:
                    sh.inflight.pop(job.spec.game_id, None)
                if not g.settled:
                    g.requeue()
                raise
    finally:
        conn.close()


def play(conn: HostConn, addr: str, oss_ids: dict[str, str], sh: Shared, g: _Game) -> bool:
    job = g.job
    if addr in sh.leaving:
        g.requeue()
        return False
    hid = hostd_id(job.spec.game_id, job.attempt)
    want = bridge_players(job)
    try:
        agents = sh.agents(job, want)
        for agent, idx in agents:
            for i in idx:
                agent.route(hid, i, sh.policy(job, i))
    except (OSError, RuntimeError, ValueError) as e:
        g.requeue()
        log(f"[run] agent route for game {job.spec.game_id} failed: {e}")
        sh.agent_lost.append(str(e))
        sh.queue.stopping.set()
        return False
    gid = job.spec.game_id

    def lost(e: Exception) -> bool:
        with sh.lock:
            sh.inflight.pop(gid, None)
        for agent, _ in agents:
            drop_sessions(sh, agent, hid, gid)
        g.end(sh.record(job, addr, "Aborted", f"{HOSTD_LOST}: {e}", 0, oss_ids), None)
        log(f"[run] game {gid} Aborted: hostd {addr} lost")
        return False

    try:
        conn.send(Message("start_game", {"spec": replace(job.spec, game_id=hid).to_json()}))
        m = conn.recv()
        while m.kind == "status":
            m = conn.recv()
    except TimeoutError as e:
        return lost(e)
    except (OSError, EOFError, control.ControlError) as e:
        g.requeue()
        log(f"[run] hostd {addr} lost: {e}")
        return False
    if m.kind == "rejected":
        reason = m.body.get("reason", "")
        if "capacity" in reason or "already running" in reason:
            g.requeue()
            time.sleep(CAPACITY_PAUSE_S)
            return True
        log(f"[run] game {gid} Rejected by hostd {addr}: {reason}")
        g.end(sh.record(job, addr, "Rejected", reason, 0, oss_ids), None)
        return True
    if m.kind != "started":
        g.requeue()
        log(f"[run] hostd {addr}: unexpected {m.kind}")
        return False
    with sh.lock:
        sh.inflight[gid] = (conn, hid)
    try:
        if sh.hard_stop.is_set():
            conn.send(Message("stop_game", {"game_id": hid}))
        m = conn.wait_finished(hid, job.spec.wall_timeout_s)
    except (OSError, EOFError, control.ControlError) as e:
        return lost(e)
    with sh.lock:
        sh.inflight.pop(gid, None)
    outcome = m.body.get("outcome", "Aborted")
    detail = m.body.get("reason") or None
    missing = 0
    if want:
        counts = []
        for agent, idx in agents:
            try:
                counts.append(agent.connected(hid, len(idx)))
            except (OSError, RuntimeError, ValueError) as e:
                log(f"[run] agent session count for game {gid} failed: {e}")
                if isinstance(e, OSError):
                    sh.agent_gone.add(hid)
                counts.append(None)
        got = None if None in counts else sum(counts)
        lost = never_connected(got, len(want)) if got is not None and outcome == "Finished" else None
        if lost is not None:
            outcome, detail = "Aborted", lost
        missing = sum(session_results(sh, agent, hid, gid, n or 0) for (agent, _), n in zip(agents, counts))
    rec = sh.record(job, addr, outcome, detail, int(m.body.get("wall_s", 0)), oss_ids)
    if missing:
        rec["session_results_missing"] = missing
    if sh.replay_per_try and hid in sh.agent_gone:
        rec[AGENT_GONE] = True
    g.end(rec, m.blob)
    with sh.lock:
        sh.done[0] += 1
        n = sh.done[0]
    log(f"[run] {n} game {gid} {outcome} ({m.body.get('wall_s', 0)}s)")
    return True


def keep_record(sh: Shared, row: dict, hid: int, gid: int) -> None:
    from uranium import decisions

    blob = row.pop(decisions.BLOB_KEY, None)
    if blob is None:
        if row.pop(decisions.KEY, None) is not None:
            log(f"[run] WARNING: game {gid}: the agent no longer had the decision record (048-R6)")
        return
    folder, game = sh.records_at(gid) if sh.records_at is not None else (sh.replays.parent / "records", gid)
    name = decisions.file_name(game, hid // ATTEMPT_STRIDE, int(row["player_index"]))
    for i in range(KEEP_TRIES):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            write_durable(folder / name, blob)
            return
        except OSError as e:
            log(f"[run] could not write the decision record {name} ({e}), try {i + 1} of {KEEP_TRIES}")
            if i + 1 < KEEP_TRIES:
                time.sleep(KEEP_PAUSE_S * (i + 1))
                if not sh.owned():
                    return
    row.pop(decisions.KEY, None)
    log(f"[run] WARNING: game {gid} has no decision record: it was not written (048-R6)")


def session_results(sh: Shared, agent, hid: int, gid: int, got: int) -> int:
    try:
        recs = agent.results(hid, got)
    except (OSError, RuntimeError, ValueError) as e:
        log(f"[run] agent session results for game {gid} failed: {e}")
        if isinstance(e, OSError):
            sh.agent_gone.add(hid)
        recs = None
    remote = sh.results is not None and getattr(agent, "remote", True)
    if not (remote or recs) or not sh.owned():
        return 0
    from uranium.agent import sessionlog
    from uranium.runner.agent import began

    for r in recs or []:
        keep_record(sh, r, hid, gid)
        if not sh.owned():
            return 0
        if not remote:
            continue
        lines = r.pop(sessionlog.DETAIL_KEY, None)
        sh.results.write(r)
        if lines:
            sessionlog.append_details(sh.results.path, lines)
    if not remote:
        return 0
    missing = max(0, got - sum(map(began, recs or [])))
    if missing:
        log(f"[run] game {gid}: {missing} of {got} session results missing (020-R13)")
    return missing


def drop_sessions(sh: Shared, agent, hid: int, gid: int) -> None:
    try:
        agent.connected(hid, 0)
    except (OSError, RuntimeError, ValueError) as e:
        log(f"[run] agent session count for game {gid} failed: {e}")
    session_results(sh, agent, hid, gid, 0)


def host_slots(h: HostEntry, caps: dict, host_games: int | None, tag: str = "run") -> int | None:
    cap = caps["max_concurrent_games"] if h.max_games is None else min(h.max_games, caps["max_concurrent_games"])
    if host_games is None:
        return cap
    if cap < host_games:
        log(f"[{tag}] WARNING: host {h.addr} runs at most {cap} games at once, the plan fixes host_games = {host_games}; not used (050-R9)")
        return None
    return host_games


def plan_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_out(plan_path: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    kept = out / "plan.toml"
    if kept.exists():
        if plan_digest(kept) != plan_digest(plan_path):
            raise RunError(f"{out} holds another plan; use a new --out (020-R23)")
    else:
        write_durable(kept, Path(plan_path).read_bytes())


def open_agent(plan: Plan, out: Path, agent: dict | None):
    from uranium.runner import agent as ag

    if any(m.p0.kind == "model" or m.p1.kind == "model" for m in plan.matchups) and not (agent or {}).get("control"):
        raise RunError("plan has model players: play it as an evaluation job (`eval-worker`, 020-R15) or give a remote inference server with --agent-control")
    a = agent or {}
    if a.get("addr") and not a.get("control"):
        raise RunError("--agent needs --agent-control (route registration on the remote inference server, 020-R11)")
    if a.get("control"):
        if not a.get("addr"):
            raise RunError("--agent-control needs --agent (the inference server address the bridges connect to)")
        try:
            return ag.RemoteAgent(a["addr"], a["control"])
        except ag.OldServer as e:
            raise RunError(str(e)) from None
    if a.get("listen"):
        return ag.LocalAgent(a["listen"], out / "results.jsonl", a.get("public"))
    listen = ag.listen_addr()
    return ag.LocalAgent(listen, out / "results.jsonl", a.get("public") or ag.public_addr(listen))


def halt(sh: Shared) -> None:
    sh.queue.stopping.set()
    sh.hard_stop.set()
    with sh.lock:
        for c, hid in list(sh.inflight.values()):
            try:
                c.send(Message("stop_game", {"game_id": hid}))
            except OSError:
                pass


def run_plan(plan_path: Path, out: Path, hosts: list[HostEntry], agent: dict | None = None, install_signals: bool = True, guard=None,
             stop: threading.Event | None = None, tag: dict | None = None, redo_lost: bool = False,
             recorded: bool = False, redo: dict[int, int] | None = None) -> int:
    plan = load_plan(plan_path)
    prepare_out(plan_path, out)
    needs_agent = any(m.p0.kind != "oss" or m.p1.kind != "oss" for m in plan.matchups)
    games_path = out / "games.jsonl"
    records = read_records(games_path)
    finished = settled_games(plan, out, redo_lost, recorded, redo)
    tries = attempts(records)
    jobs = expand(plan, "")
    branch = None
    if plan.uses_branch_keys():
        from uranium.runner.branch import BranchConfig, BranchError

        try:
            branch = BranchConfig.load(plan, Path(plan_path), out, jobs)
        except BranchError as e:
            raise PlanError(f"{plan_path}: {e}") from None
    agent_conn = open_agent(plan, out, agent) if needs_agent and len(finished) < plan.games() else None
    jobs = expand(plan, agent_conn.addr if agent_conn is not None else "")
    for j in jobs:
        j.attempt = tries.get(j.spec.game_id, 0)
    todo = [jobs[n - 1] for n in start_order(plan) if n not in finished]
    log(f"[run] plan `{plan.name}`: {len(jobs)} games, {len(finished)} already recorded, {len(todo)} to run")
    lost = len(done_games(records) - finished)
    if lost:
        log(f"[run] {lost} finished games lost a session mid-game, hit the wall-clock limit or have no replay or decision record, playing them again")
    if agent_conn is not None:
        log(f"[run] agent {agent_conn.addr}")
    sh = Shared(Queue(todo, plan.bot_host_games), Recorder(games_path), out / "replays", {}, threading.Lock(), threading.Event(), [0], agent_conn, plan.concede)
    if agent_conn is not None and (agent or {}).get("control"):
        sh.results = Recorder(out / "results.jsonl")
    sh.guard = guard
    sh.branch = branch
    sh.replay_per_try = redo_lost
    if tag:
        sh.tag = lambda job, addr: dict(tag)
    presses = [0]

    def on_sigint(*_):
        presses[0] += 1
        if presses[0] == 1:
            log("[run] Ctrl+C: no new games, finishing running ones (again: stop them)")
            sh.queue.stopping.set()
        elif presses[0] == 2:
            log("[run] Ctrl+C again: stopping running games")
            halt(sh)
        else:
            os._exit(130)

    old = signal.signal(signal.SIGINT, on_sigint) if install_signals else None
    threads = []
    ended = threading.Event()

    def on_stop():
        while not ended.is_set():
            if stop.wait(0.2):
                log("[run] stop requested: stopping running games")
                halt(sh)
                return

    if stop is not None:
        threading.Thread(target=on_stop, daemon=True).start()
    try:
        for h in hosts:
            try:
                caps = capabilities(h.addr)
            except (OSError, RunError, EOFError, control.ControlError) as e:
                log(f"[run] WARNING: hostd {h.addr} unreachable, skipping it: {e}")
                continue
            slots = host_slots(h, caps, plan.host_games)
            if slots is None:
                continue
            sh.slots[h.addr] = slots
            ids = {i.split("@")[0]: i for i in caps.get("oss_bots", [])}
            log(f"[run] host {h.addr}: {caps.get('os')}, {slots} slots, oss bots {caps.get('oss_bots')}")
            for _ in range(slots):
                t = threading.Thread(target=worker, args=(h.addr, ids, sh), daemon=True)
                t.start()
                threads.append(t)
        if not threads and todo:
            raise RunError(f"no reachable hostd among {len(hosts)} configured host(s)")
        for t in threads:
            while t.is_alive():
                t.join(0.5)
    finally:
        ended.set()
        if install_signals:
            signal.signal(signal.SIGINT, old)
        sh.recorder.close()
        if sh.results is not None:
            sh.results.close()
        if agent_conn is not None:
            agent_conn.close()
    if not sh.owned():
        log(f"[run] {out} is no longer ours: no summary, stopping")
        return 1
    report.write(out, plan)
    last = {r.get("game_id"): r for r in read_records(games_path)}
    missing = sum(int(r.get("session_results_missing") or 0) for r in last.values())
    if missing:
        log(f"[run] {missing} session results missing (020-R13)")
    settled = settled_games(plan, out, redo_lost, recorded, redo)
    left = len(jobs) - len(settled)
    log(f"[run] {left} games without a final record" if left else "[run] all games recorded")
    if redo_lost and left and len(done_games(read_records(games_path)) | settled) == len(jobs) and not sh.queue.stopping.is_set():
        return ONLY_LOST_LEFT
    return 1 if left else 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium run", description=__doc__)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--out", type=Path, help="output folder (default runs/<plan name>); rerun with the same folder resumes")
    p.add_argument("--hosts", type=Path, help="hosts file (default URANIUM_HOSTS_FILE)")
    p.add_argument("--host", action="append", default=[], help="hostd address, instead of a hosts file")
    p.add_argument("--agent-listen", help="built-in agent server listen address (default URANIUM_AGENT_LISTEN, then 127.0.0.1:7600)")
    p.add_argument("--agent-public", help="address the bridges connect to (default: URANIUM_AGENT_PUBLIC_ADDR when the listen address comes from URANIUM_AGENT_LISTEN, else the bound address)")
    p.add_argument("--agent", help="remote inference server address the bridges connect to (with --agent-control)")
    p.add_argument("--agent-control", help="remote inference server control address for route registration (020-R11)")
    a = p.parse_args(argv)
    try:
        hosts = [HostEntry(h) for h in a.host]
        if not hosts:
            f = a.hosts or hosts_file()
            if f is None:
                raise RunError("no hosts: --host, --hosts or URANIUM_HOSTS_FILE (020-R6)")
            hosts = load_hosts(f)
        out = a.out or Path("runs") / load_plan(a.plan).name
        agent = {"listen": a.agent_listen, "public": a.agent_public, "addr": a.agent, "control": a.agent_control}
        if bool(a.agent) != bool(a.agent_control):
            raise RunError("--agent and --agent-control go together (020-R11)")
        return run_plan(a.plan, out, hosts, agent)
    except (RunError, PlanError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
