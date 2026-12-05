import json
from dataclasses import asdict, dataclass
from pathlib import Path

from uranium.storage.config import StorageConfig, elog, now_secs, share_subdir
from uranium.storage.manifest import write_atomic

CKPT_PREFIX = "ckpt-"


def ckpt_name(step: int) -> str:
    return f"{CKPT_PREFIX}{step}"


def done_path(cfg: StorageConfig, run_id: str) -> Path:
    return cfg.shared / "checkpoints" / run_id / "DONE"


def is_done(cfg: StorageConfig, run_id: str) -> bool:
    try:
        return done_path(cfg, run_id).stat().st_mode & 0o170000 == 0o100000
    except FileNotFoundError:
        return False


def mark_done(cfg: StorageConfig, run_id: str, step: int) -> None:
    p = done_path(cfg, run_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(p, f"{ckpt_name(step)}\n".encode())


def log_device(cfg: StorageConfig, run_id: str, line: dict) -> None:
    v = dict(line)
    v["host"] = cfg.host
    v["time"] = now_secs()
    d = cfg.shared / "runs" / run_id
    try:
        d.parent.mkdir(exist_ok=True)
        d.mkdir(exist_ok=True)
        with open(d / "devices.jsonl", "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
    except OSError as e:
        elog(f"devices.jsonl not written ({e}); training continues (061-R11-3)")


@dataclass
class DeviceSpan:
    host: str
    backend: str | None
    precision: str | None
    start: int
    to: int
    end: str

    def to_json(self) -> dict:
        return {"host": self.host, "backend": self.backend, "precision": self.precision, "from": self.start, "to": self.to, "end": self.end}


def device_spans(lines: list[dict]) -> list[DeviceSpan]:
    def s(v, k):
        x = v.get(k)
        return x if isinstance(x, str) else None

    sessions: list[list] = []
    for v in lines:
        if not isinstance(v, dict):
            continue
        event, host = s(v, "event"), s(v, "host")
        if event is None or host is None:
            continue
        step = v.get("step")
        step = step if isinstance(step, int) and not isinstance(step, bool) and step >= 0 else 0
        if event == "start":
            sessions.append([DeviceSpan(host, s(v, "backend"), s(v, "precision"), step, step, "crash"), step, None])
            continue
        cur = next((x for x in reversed(sessions) if x[0].host == host), None)
        if cur is None or cur[2] is not None:
            continue
        if event == "checkpoint":
            cur[1] = max(cur[1], step)
        elif event == "stop":
            cur[2] = (step, s(v, "reason") or "stop")
    starts = [x[0].start for x in sessions]
    out = []
    for i, (span, last_ckpt, stop) in enumerate(sessions):
        if stop is None:
            end, why = last_ckpt, "crash"
        elif stop[1] == "lock lost":
            end, why = last_ckpt, stop[1]
        else:
            end, why = stop
        to = max(end, span.start)
        if i + 1 < len(starts) and starts[i + 1] < to:
            to = max(starts[i + 1], span.start)
        span.to = to
        span.end = why
        out.append(span)
    return out


def read_devices(cfg: StorageConfig, run_id: str) -> list[dict]:
    p = cfg.shared / "runs" / run_id / "devices.jsonl"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


@dataclass(frozen=True)
class WorkerStatus:
    host: str
    priority: int
    backend: str
    run: str | None
    time: int


def worker_path(cfg: StorageConfig, host: str, suffix: str = "") -> Path:
    return cfg.shared / "workers" / f"{host}{suffix}.json"


def write_worker(cfg: StorageConfig, priority: int, backend: str, run: str | None, suffix: str = "") -> None:
    share_subdir(cfg, "workers")
    s = WorkerStatus(cfg.host, priority, backend, run, now_secs())
    write_atomic(worker_path(cfg, cfg.host, suffix), json.dumps(asdict(s), indent=2, ensure_ascii=False).encode("utf-8"))


def read_worker(cfg: StorageConfig, host: str, suffix: str = "") -> WorkerStatus | None:
    try:
        v = json.loads(worker_path(cfg, host, suffix).read_bytes())
        w = WorkerStatus(v["host"], v["priority"], v["backend"], v.get("run"), v["time"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(w.host, str) or not isinstance(w.priority, int) or not isinstance(w.backend, str) or not (w.run is None or isinstance(w.run, str)) or not isinstance(w.time, int):
        return None
    return w
