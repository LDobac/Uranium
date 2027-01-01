import functools
import json
import os
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from uranium.runner import report
from uranium.runner.plan import Plan, PlanError, load_plan, start_order
from uranium.runner.run import BRIDGE_NEVER_CONNECTED, HOSTD_LOST, ended_sessions, mark_lost
from uranium.storage.config import check_name
from uranium.storage.manifest import write_atomic
from uranium.storage.watch import ContentObserver, Expired

STAGE_BASE = 100_000
ATTEMPT_BASE = 10_000_000
JOB_RECORD = "protocol.json"
JOB_KEYS = {"stages", "hosts", "max_attempts"}
DEFAULT_MAX_ATTEMPTS = 3
OLD_HOSTD_LOST = "hostd connection lost"


class JobError(ValueError):
    pass


def hostd_id(stage: int, plan_game: int, attempt: int) -> int:
    return attempt * ATTEMPT_BASE + (stage + 1) * STAGE_BASE + plan_game


def split_id(i: int) -> tuple[int, int, int]:
    return i // ATTEMPT_BASE, (i % ATTEMPT_BASE) // STAGE_BASE - 1, i % STAGE_BASE


def key_of(i: int) -> tuple[int, int]:
    _, s, g = split_id(i)
    return s, g


def retryable(outcome: str, detail: str | None) -> bool:
    d = detail or ""
    return outcome == "Stopped" or d.startswith((BRIDGE_NEVER_CONNECTED, HOSTD_LOST, OLD_HOSTD_LOST))


def is_failure(outcome: str, detail: str | None) -> bool:
    return retryable(outcome, detail) and outcome != "Stopped"


def model_players(plan: Plan) -> list[tuple[str, str]]:
    out = []
    for m in plan.matchups:
        for s in (m.p0, m.p1):
            k = s.model()
            if k is not None and k not in out:
                out.append(k)
    return out


@dataclass
class Stage:
    name: str
    plan: Plan
    path: Path | None = None

    def games(self) -> int:
        return self.plan.games()

    @functools.cached_property
    def order(self) -> list[int]:
        return start_order(self.plan)


@dataclass
class EvalJob:
    dir: Path
    lease_id: str
    stages: list[Stage]
    max_attempts: int
    hosts_file: Path

    @classmethod
    def load(cls, d: Path) -> "EvalJob":
        d = Path(d)
        path = d / "job.toml"
        try:
            jf = tomllib.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise JobError(f"{path}: {e}") from None
        extra = set(jf) - JOB_KEYS
        if extra:
            raise JobError(f"{path}: unknown keys {sorted(extra)}")
        st, hosts = jf.get("stages"), jf.get("hosts")
        if not isinstance(st, list) or not st or not all(isinstance(p, str) for p in st):
            raise JobError(f"{path}: no stages")
        if not isinstance(hosts, str):
            raise JobError(f"{path}: hosts must be a file name (020-R15 ①)")
        ma = jf.get("max_attempts", DEFAULT_MAX_ATTEMPTS)
        if isinstance(ma, bool) or not isinstance(ma, int) or ma < 1:
            raise JobError(f"{path}: max_attempts must be at least 1")
        stages: list[Stage] = []
        for p in st:
            try:
                plan = load_plan(d / p)
            except PlanError as e:
                raise JobError(str(e)) from None
            if any(s.name == plan.name for s in stages):
                raise JobError(f"{path}: two stages named `{plan.name}`")
            try:
                check_name(plan.name)
            except ValueError as e:
                raise JobError(str(e)) from None
            if plan.games() >= STAGE_BASE:
                raise JobError(f"stage `{plan.name}` has {plan.games()} games, at most {STAGE_BASE - 1} (020-R15 ⑦)")
            mine = model_players(plan)
            for s in stages:
                if any(k in mine for k in model_players(s.plan)) and s.plan.concede != plan.concede:
                    raise JobError(f"stages `{s.name}` and `{plan.name}` share a model but differ in concede")
            stages.append(Stage(plan.name, plan, d / p))
        if len(stages) >= ATTEMPT_BASE // STAGE_BASE:
            raise JobError(f"too many stages ({len(stages)})")
        lease_id = f"eval-{d.name}"
        try:
            check_name(lease_id)
        except ValueError as e:
            raise JobError(str(e)) from None
        return cls(d, lease_id, stages, ma, d / hosts)

    def keys(self) -> list[tuple[int, int]]:
        return [(si, g) for si, s in enumerate(self.stages) for g in s.order]

    def sub(self, name: str) -> Path:
        return self.dir / name


@dataclass(frozen=True)
class Rec:
    id: int
    outcome: str
    detail: str | None
    line: dict


def _jsonl(path: Path) -> list[dict]:
    out = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            v = json.loads(ln)
        except ValueError:
            continue
        if isinstance(v, dict):
            out.append(v)
    return out


def read_dir_lines(d: Path) -> list[dict]:
    if d.name not in os.listdir(d.parent):
        return []
    files = sorted(p for p in d.iterdir() if p.suffix == ".jsonl")
    out = []
    for f in files:
        out.extend(_jsonl(f))
    return out


def record_id(v: dict) -> int | None:
    i = v.get("hostd_id", v.get("game_id"))
    return i if isinstance(i, int) and not isinstance(i, bool) else None


def read_records(job: EvalJob) -> list[Rec]:
    out = []
    for v in read_dir_lines(job.sub("games")):
        i, outcome = record_id(v), v.get("outcome")
        if i is None or not isinstance(outcome, str):
            continue
        stage = v.get("stage")
        si = split_id(i)[1]
        if not 0 <= si < len(job.stages):
            raise JobError(f"the record of game {i} is not a game number of this job (020-R15 ⑦)")
        if isinstance(stage, str) and (si >= len(job.stages) or job.stages[si].name != stage):
            raise JobError(f"the record of game {i} names stage `{stage}` but job.toml has another stage there: the stage list changed under the job")
        d = v.get("detail")
        out.append(Rec(i, outcome, d if isinstance(d, str) else None, v))
    return out


@dataclass
class LedgerState:
    done: dict = field(default_factory=dict)
    attempts: dict = field(default_factory=dict)
    retried: int = 0
    failures: dict = field(default_factory=dict)
    gave_up: list = field(default_factory=list)


def _keep_latest(m: dict, k, i: int) -> None:
    if k not in m or split_id(i)[0] >= split_id(m[k])[0]:
        m[k] = i


def ledger_state(recs: list[Rec], max_attempts: int | None) -> LedgerState:
    st = LedgerState()
    last_retry: dict = {}
    for r in recs:
        k = key_of(r.id)
        st.attempts[k] = max(st.attempts.get(k, 0), split_id(r.id)[0] + 1)
        if retryable(r.outcome, r.detail):
            st.retried += 1
            _keep_latest(last_retry, k, r.id)
            if is_failure(r.outcome, r.detail):
                st.failures[k] = st.failures.get(k, 0) + 1
        else:
            _keep_latest(st.done, k, r.id)
    if max_attempts is not None:
        for k, i in last_retry.items():
            if k not in st.done and st.failures.get(k, 0) >= max_attempts:
                st.done[k] = i
                st.gave_up.append(k)
        st.gave_up.sort()
    return st


def pending(keys: list, st: LedgerState, busy: set) -> list:
    return [k for k in keys if k not in st.done and k not in busy]


@dataclass(frozen=True)
class Inflight:
    host: str
    pid: int
    time: int
    games: tuple
    earlier: tuple = ()

    def to_json(self) -> dict:
        return {"host": self.host, "pid": self.pid, "time": self.time, "games": list(self.games), "earlier": list(self.earlier)}

    @classmethod
    def parse(cls, data: bytes) -> "Inflight":
        v = json.loads(data)
        if not isinstance(v, dict) or not isinstance(v.get("host"), str) or not isinstance(v.get("pid"), int) or not isinstance(v.get("time"), int):
            raise ValueError(f"bad in-flight file {v!r}")
        g, e = v.get("games"), v.get("earlier", [])
        for ids in (g, e):
            if not isinstance(ids, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in ids):
                raise ValueError(f"bad in-flight games {ids!r}")
        return cls(v["host"], v["pid"], v["time"], tuple(g), tuple(e))


def inflight_path(job: EvalJob, host: str) -> Path:
    return job.sub("inflight") / f"{host}.json"


def write_inflight(job: EvalJob, host: str, games: list[int], earlier: list[int] = ()) -> None:
    job.sub("inflight").mkdir(parents=True, exist_ok=True)
    f = Inflight(host, os.getpid(), int(time.time()), tuple(sorted(games)), tuple(sorted(earlier)))
    write_atomic(inflight_path(job, host), json.dumps(f.to_json(), indent=2).encode("utf-8"))


def read_earlier(job: EvalJob, host: str) -> dict:
    try:
        f = Inflight.parse(inflight_path(job, host).read_bytes())
    except (FileNotFoundError, ValueError):
        return {}
    return {key_of(i): i for i in sorted((*f.earlier, *f.games))}


def read_inflight(job: EvalJob) -> list[Inflight]:
    d = job.sub("inflight")
    if d.name not in os.listdir(d.parent):
        return []
    files = sorted(p for p in d.iterdir() if p.suffix == ".json")
    out = []
    for p in files:
        try:
            data = p.read_bytes()
        except FileNotFoundError:
            continue
        try:
            out.append(Inflight.parse(data))
        except ValueError as e:
            raise JobError(f"parsing {p}: {e}") from None
    return out


@dataclass
class Flights:
    busy: set = field(default_factory=set)
    attempts: dict = field(default_factory=dict)


def flights(job: EvalJob, me: str, obs: ContentObserver, stale_after: float, now: float | None = None) -> Flights:
    f = Flights()
    now = time.monotonic() if now is None else now
    for file in read_inflight(job):
        if file.host == me and file.pid == os.getpid():
            continue
        for i in (*file.games, *file.earlier):
            k = key_of(i)
            f.attempts[k] = max(f.attempts.get(k, 0), split_id(i)[0] + 1)
        if file.host != me and not isinstance(obs.watch(file.host, file, now, stale_after), Expired):
            f.busy.update(key_of(i) for i in file.games)
    return f


def leaving_file(addr: str) -> str:
    return "".join("_" if c in ':/\\' else c for c in addr)


def read_leaving(job: EvalJob) -> set[str] | None:
    try:
        files = list(job.sub("leaving").iterdir())
    except FileNotFoundError:
        return set()
    except OSError:
        return None
    out = set()
    for p in files:
        try:
            out.add(p.read_text(encoding="utf-8").strip())
        except OSError:
            return None
    return out


def mark_leaving(job: EvalJob, addr: str) -> None:
    job.sub("leaving").mkdir(parents=True, exist_ok=True)
    write_atomic(job.sub("leaving") / leaving_file(addr), addr.encode("utf-8"))


def clear_leaving(job: EvalJob, addr: str) -> None:
    try:
        (job.sub("leaving") / leaving_file(addr)).unlink()
    except FileNotFoundError:
        pass


def recorded_bots(d: Path) -> dict[str, dict[str, str]]:
    f = Path(d) / JOB_RECORD
    try:
        if JOB_RECORD not in os.listdir(d):
            return {}
        hashes = json.loads(f.read_text(encoding="utf-8")).get("bot_hashes") or {}
        return {addr: dict(bots) for addr, bots in hashes.items()}
    except (OSError, ValueError, TypeError, AttributeError) as e:
        raise JobError(f"{f}: {e}") from None


def bot_problems(recorded: dict[str, dict[str, str]], addr: str, seen: dict[str, str] | None) -> list[str]:
    if not any(recorded.values()):
        return []
    if seen is None:
        return ["hostd does not report bot file hashes (older code)"]
    if addr in recorded:
        want = {b: {v} for b, v in recorded[addr].items()}
    else:
        want = {}
        for bots in recorded.values():
            for b, v in bots.items():
                want.setdefault(b, set()).add(v)
    return [f"{b} {str(seen.get(b))[:12]}, recorded {'/'.join(sorted(v[:12] for v in vs))}" for b, vs in sorted(want.items()) if seen.get(b) not in vs]


def merge_stage(job: EvalJob, si: int, recs: list[Rec], st: LedgerState) -> None:
    s = job.stages[si]
    d = job.sub(s.name)
    d.mkdir(parents=True, exist_ok=True)
    finals = {i: k[1] for k, i in st.done.items() if k[0] == si}
    gave_up = {st.done[k] for k in st.gave_up if k[0] == si}
    sessions = [v for v in read_dir_lines(job.sub("results")) if v.get("game_id") in finals]
    ended = ended_sessions(sessions)
    lost: set[int] = set()
    games: dict[int, dict] = {}
    for r in recs:
        if r.id not in finals or finals[r.id] in games:
            continue
        v = dict(r.line)
        v["hostd_id"] = r.id
        v["game_id"] = finals[r.id]
        if r.id in gave_up:
            v["gave_up"] = True
        if mark_lost(s.plan, v, ended):
            lost.add(r.id)
        games[finals[r.id]] = v
    rows = [games[g] for g in sorted(games)]
    text = "".join(json.dumps(v, ensure_ascii=False, separators=(",", ":")) + "\n" for v in rows)
    write_atomic(d / "games.jsonl", text.encode("utf-8"))
    kept = [v for v in sessions if v["game_id"] not in gave_up and v["game_id"] not in lost]
    out = [json.dumps(dict(v, hostd_id=v["game_id"], game_id=finals[v["game_id"]]), ensure_ascii=False, separators=(",", ":")) + "\n" for v in kept]
    write_atomic(d / "results.jsonl", "".join(out).encode("utf-8"))
    md = report.render(s.plan, rows, kept)
    tail = []
    if gave_up:
        tail.append(f"\nGiven up after max_attempts failed attempts (no result, 020-R15 ④): {len(gave_up)} games\n")
    if lost:
        tail.append(f"\nA session lost mid-game (no result, 020-R15 ⑨): {len(lost)} games\n")
    tail.append("\n## Inference backend (020-R15 ⑧)\n\n| backend (host) | games |\n|---|---|\n")
    backends: dict[str, int] = {}
    for v in rows:
        b = f"{v.get('backend', '?')} ({v.get('infer_host', '?')})"
        backends[b] = backends.get(b, 0) + 1
    tail.extend(f"| {b} | {n} |\n" for b, n in sorted(backends.items()))
    tail.append("\n## Game hosts (050-R9)\n\n| host | host_games | games |\n|---|---|---|\n")
    hosts: dict[tuple[str, str], int] = {}
    for v in rows:
        h = (str(v.get("host", "?")), str(v.get("host_games", "?")))
        hosts[h] = hosts.get(h, 0) + 1
    tail.extend(f"| {h} | {n_} | {n} |\n" for (h, n_), n in sorted(hosts.items()))
    write_atomic(d / "summary.md", (md + "".join(tail)).encode("utf-8"))


def status(job_dir: Path, write: bool, cfg=None) -> str:
    from uranium.storage.lock import peek_lock

    job = EvalJob.load(job_dir)
    recs = read_records(job)
    st = ledger_state(recs, job.max_attempts)
    files = read_inflight(job)
    busy = {key_of(i) for f in files for i in f.games}
    out = [f"# Evaluation job `{job.dir}`\n"]
    if cfg is not None:
        try:
            lk = peek_lock(cfg, job.lease_id)
            out.append(f"lease `{job.lease_id}`: " + (f"{lk.host} (pid {lk.pid})" if lk else "free"))
        except (OSError, ValueError) as e:
            out.append(f"lease `{job.lease_id}`: unreadable ({e})")
    for f in files:
        out.append(f"in flight on {f.host}'s worker: {len(f.games)} games")
    leaving = sorted(read_leaving(job) or ())
    if leaving:
        out.append("leaving hosts: " + ", ".join(leaving))
    if st.gave_up:
        out.append(f"given up after max_attempts: {len(st.gave_up)} games")
    out.append("\n| stage | games | done | in flight | left | retried records |\n|---|---|---|---|---|---|")
    for si, s in enumerate(job.stages):
        n = s.games()
        done = sum((si, g) in st.done for g in range(1, n + 1))
        flying = sum((si, g) not in st.done and (si, g) in busy for g in range(1, n + 1))
        retried = sum(key_of(r.id)[0] == si and retryable(r.outcome, r.detail) for r in recs)
        out.append(f"| {s.name} | {n} | {done} | {flying} | {n - done - flying} | {retried} |")
        if write and done:
            merge_stage(job, si, recs, st)
    return "\n".join(out) + "\n"
