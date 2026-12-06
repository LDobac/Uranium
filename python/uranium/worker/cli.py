import argparse
import json
import os
import re
import sys
from pathlib import Path

from uranium.worker import queue as wq
from uranium.worker import supervise as sv


def _regex(s: str):
    try:
        return re.compile(s)
    except re.error as e:
        raise argparse.ArgumentTypeError(f"bad regex {s!r}: {e}") from None


def _positive(s: str) -> int:
    v = int(s)
    if v < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return v


def _jobs(s: str) -> int:
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def _restart_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-restarts", type=_positive, default=5, help="restarts allowed within --window-minutes before giving up")
    p.add_argument("--window-minutes", type=_positive, default=60)
    p.add_argument("--delay-seconds", type=_positive, default=60, help="delay before a restart; doubles per restart in the window, at most 10 min")
    p.add_argument("--hang-minutes", type=_positive, default=30, help="minutes without progress before the child is killed and restarted")
    p.add_argument("--log", type=Path, help="also append the child's stderr and the notes to this file")


def cmd_supervise(a) -> int:
    args = list(a.args)
    if args[:1] == ["--"]:
        args = args[1:]
    if args[:1] not in (["bc"], ["rl"]):
        print("supervise runs `bc ...` or `rl ...`", file=sys.stderr)
        return 2
    return sv.run(sv.SuperviseArgs(a.max_restarts, a.window_minutes * 60.0, float(a.delay_seconds), a.hang_minutes * 60.0,
                                   a.progress_file, a.fatal_pattern, a.log, args))


def cmd_worker(a) -> int:
    s = sv.SuperviseArgs(a.max_restarts, a.window_minutes * 60.0, float(a.delay_seconds), a.hang_minutes * 60.0, None, [], a.log, [])
    return wq.run(wq.WorkerArgs(a.queue, a.backend, a.priority, not a.no_preempt, float(a.poll_seconds), 60.0, s))


def cmd_manifest(a) -> int:
    from uranium.storage.manifest import Manifest, verify_dir

    if a.verify:
        m = verify_dir(a.dir, a.jobs)
    else:
        m = Manifest.build_dataset(a.dir, a.jobs, a.work)
        m.write(a.dir)
    print(json.dumps({"dir": str(a.dir), "files": len(m.files), "bytes": sum(f.bytes for f in m.files.values()), "verified": a.verify}))
    return 0


def cmd_devices(a) -> int:
    from uranium.storage.config import StorageConfig
    from uranium.storage.status import device_spans, read_devices

    spans = device_spans(read_devices(StorageConfig.from_env(), a.run))
    total = sum(s.to - s.start for s in spans)
    by_host: dict[str, int] = {}
    for s in spans:
        by_host[s.host] = by_host.get(s.host, 0) + s.to - s.start
    hosts = {h: {"updates": n, "share": n / total if total else 0.0} for h, n in sorted(by_host.items())}
    print(json.dumps({"run": a.run, "updates": total, "hosts": hosts, "spans": [s.to_json() for s in spans]}, indent=2))
    return 0


def _guard(fn):
    def run(a) -> int:
        try:
            return fn(a)
        except (OSError, ValueError, RuntimeError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    return run


def add_parsers(sub) -> None:
    p = sub.add_parser("supervise", help="run a `bc` or `rl` command as a child and restart it after a crash, hang or fatal line (060-R6)")
    _restart_args(p)
    p.add_argument("--progress-file", type=Path, help="file whose changes alone count as progress (rl: <logs>/train.csv)")
    p.add_argument("--fatal-pattern", type=_regex, action="append", default=[], help="regex (repeatable); a matching child stderr line restarts the run like a crash")
    p.add_argument("args", nargs=argparse.REMAINDER, help="the training command: `bc ...` or `rl ...`")
    p.set_defaults(fn=_guard(cmd_supervise))
    p = sub.add_parser("worker", help="train the unfinished runs of a queue one by one; asks slower PCs to yield when none is free (061-R13)")
    p.add_argument("--queue", type=Path, required=True, help="queue file (TOML: [defaults] datasets/config, [[run]] id/config/core/stage/init_run/datasets/steps)")
    p.add_argument("--backend", choices=["cuda", "rocm", "cpu"], required=True, help="device of the training children")
    p.add_argument("--priority", type=int, default=0, help="faster PCs get higher numbers; only a higher priority may ask a run to yield")
    p.add_argument("--no-preempt", action="store_true", help="never ask other PCs to yield")
    p.add_argument("--poll-seconds", type=_positive, default=60, help="seconds between looks at the queue when no run is free")
    _restart_args(p)
    p.set_defaults(fn=_guard(cmd_worker))
    p = sub.add_parser("manifest", help="write <dir>/manifest.json (sha256 and size per file), or check it with --verify (061)")
    p.add_argument("dir", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--jobs", type=_jobs, default=min(os.cpu_count() or 1, 4), help="concurrent verification files (040-R17)")
    p.add_argument("--work", type=Path, default=Path("local/work/manifest"), help="local verification cache outside the dataset")
    p.set_defaults(fn=_guard(cmd_manifest))
    p = sub.add_parser("devices", help="updates per host of a run from runs/<id>/devices.jsonl (061-R15)")
    p.add_argument("--run", required=True)
    p.set_defaults(fn=_guard(cmd_devices))
