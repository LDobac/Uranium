"""DAgger self-game shard (041-R22 ②, 048 Interfaces, 061 dagger/r<R>/): `python -m uranium.shard.dagger list|relabel|build --round R`.

list: the model perspective (players[0]) of every Finished round game with a replay -> shard_list.tsv, teacher = enemy race (relabel.TEACHERS),
      reasons per game shard_list.jsonl. The same round gives the same list.
relabel: C++ T0 teacher relabel of the list -> relabel/ (resume per game). Only a replay's own fault (unreadable replay, player slots)
         ends a game filtered with its reason; a timeout or file error is tried three times, any other error (host setup) stops the step,
         and so do 3 games in a row filtered for the same reason (in finish order with --jobs > 1), none of them recorded;
         fix the cause and run again to resume.
build: replay build with the relabel teacher columns (index format 2, 3 when the round has decision records,
       048-R6; build --stop-on-error: the same rules, and a desync stops it at
       once, that row unrecorded) into <work>/r<R>_p<i>of<n>,
       published to shard/part_<i>; shard/parts.json holds n and the list sha256, every part of a round uses the same.
Each step holds a shared drive lock (061-R5) on one host; when it is lost, relabel stops between games and build before publishing (exit 3).
"""

import argparse
import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path

from uranium.fsutil import write_durable
from uranium.replay import header as rheader

from . import INDEX, RESUME_HINT, ShardError

SRC = "dagger"
LIST = "shard_list.tsv"
DECISIONS = "shard_list.jsonl"
RELABEL = "relabel"
SHARD = "shard"
PARTS = "parts.json"
STAMP = "dagger_round.json"
RACE_NAMES = {rheader.RACE_ZERG: "Zerg", rheader.RACE_TERRAN: "Terran", rheader.RACE_PROTOSS: "Protoss", rheader.RACE_RANDOM: "Random"}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def rel_to(root: Path, p: Path) -> str:
    try:
        return p.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        raise ShardError(f"{p} is not under the root {root}: build list paths are shared drive relative (048 Interfaces)") from None


def judge(rec: dict | None, data: bytes | None) -> tuple[dict | None, str]:
    from .relabel import TEACHERS
    from .teacher import p0_player, scan_bytes

    if rec is None:
        return None, "no game record"
    if rec.get("outcome") != "Finished":
        return None, f"outcome {rec.get('outcome')} keeps no replay (020-R15)"
    if data is None:
        return None, "no replay file"
    scan = scan_bytes(data)
    if "error" in scan:
        return None, f"unreadable replay header (040-R30): {scan['error']}"
    p0 = p0_player(scan)
    if p0 is None:
        return None, "not exactly one players[0] (p0-) name in the header (041-R22 ①: the model is players[0])"
    if p0["race"] != rheader.RACE_TERRAN:
        return None, "players[0] is not Terran (040-R30)"
    others = [p for p in scan["players"] if p is not p0]
    if len(others) != 1:
        return None, f"{len(scan['players'])} players, not 1v1 (040-R30)"
    race = others[0]["race"]
    if race not in TEACHERS:
        return None, f"enemy race {RACE_NAMES.get(race, race)} has no relabel teacher (022-R2)"
    return {"sha256": scan["sha256"], "player_id": p0["id"], "teacher": TEACHERS[race], "enemy_race": RACE_NAMES[race]}, ""


def decide(rd: Path, root: Path) -> list[dict]:
    from uranium.runner import dagger as rounds
    from uranium.runner import run

    rnd = rounds.load(rd)
    if not (rd / "DONE").exists():
        raise ShardError(f"{rd}: round games not merged complete (no DONE): finish `dagger-round play`/`merge` first (041-R40)")
    plan_rel = rel_to(root, rd / "plan.toml")
    games = run.latest(run.read_records(rd / "games.jsonl"))
    out = []
    for n in range(1, rnd.plan.games() + 1):
        rep = rd / "replays" / f"g{n}.rep"
        rec = games.get(n)
        data = rep.read_bytes() if rec is not None and rec.get("outcome") == "Finished" and rep.is_file() else None
        got, why = judge(rec, data)
        x = {"game_id": n, "src": SRC, "keep": got is not None, "why": why}
        if got is not None:
            x.update({"rel": rel_to(root, rep), "time_limit": rnd.plan.max_frames, "plan": plan_rel, **got})
        out.append(x)
    return out


def list_text(items: list[dict]) -> str:
    from .teacher import manifest_line

    return "".join(manifest_line(x) for x in items if x["keep"])


def write_list(rd: Path, root: Path) -> dict:
    items = decide(rd, root)
    text = list_text(items).encode("utf-8")
    held = rd / LIST
    if held.exists() and held.read_bytes() != text:
        raise ShardError(f"{held} holds another list than the round games give now: the round changed after its list was made (041-R40)")
    write_durable(rd / DECISIONS, "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in items).encode("utf-8"))
    write_durable(held, text)
    kept = [x for x in items if x["keep"]]
    why: dict[str, int] = {}
    for x in items:
        if not x["keep"]:
            why[x["why"]] = why.get(x["why"], 0) + 1
    teachers: dict[str, int] = {}
    for x in kept:
        teachers[x["teacher"]] = teachers.get(x["teacher"], 0) + 1
    return {"games": len(items), "kept": len(kept), "teachers": teachers, "left_out": why}


def list_keys(rd: Path) -> list[str]:
    from .build import Row

    p = rd / LIST
    if not p.is_file():
        raise ShardError(f"{p} not found: run `list` first")
    return [f"{r.sha256.lower()}_{r.player_id}" for r in (Row.parse(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip())]


def list_sha(rd: Path) -> str:
    p = rd / LIST
    if not p.is_file():
        raise ShardError(f"{p} not found: run `list` first")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def local_dir(work: Path, stamp: dict, name: str) -> Path:
    d = work / name
    s = d / STAMP
    have = json.loads(s.read_text(encoding="utf-8")) if s.is_file() else None
    if have is not None and have != stamp:
        raise ShardError(f"{d} holds another round's or list's leftovers ({have}): give another --work or remove it")
    if have is None and d.is_dir() and any(d.iterdir()):
        raise ShardError(f"{d} holds leftovers without a round stamp: give another --work or remove it")
    d.mkdir(parents=True, exist_ok=True)
    if have is None:
        write_durable(s, (json.dumps(stamp, sort_keys=True) + "\n").encode("utf-8"))
    return d


def host_ready() -> None:
    from uranium import cpp

    try:
        cpp.load()
    except (cpp.NativeError, OSError) as e:
        raise ShardError(f"C++ library not usable on this host ({e}): no game started, nothing recorded; build it "
                         "(tools/cpp/build.sh or build.ps1) and run the same command again (041-R22 ②)") from None


@contextlib.contextmanager
def games_stop():
    try:
        yield
    except (ShardError, OSError, RuntimeError, ValueError, KeyError) as e:
        if RESUME_HINT in str(e):
            raise
        raise ShardError(f"{type(e).__name__}: {e}; stopped. {RESUME_HINT}") from e


def relabel_round(rd: Path, root: Path, work: Path, jobs: int, limit: int | None = None, guard=None) -> dict:
    from . import relabel
    from .build import PlayConfig

    host_ready()
    stamp = {"round": str(rd.resolve()), "list_sha256": list_sha(rd), "step": "relabel"}
    w = local_dir(work, stamp, f"{rd.name}_relabel")
    rows = [relabel.Row.parse(x) for x in (rd / LIST).read_text(encoding="utf-8").splitlines() if x.strip()]
    with games_stop():
        return relabel.run(rows, root, rd / RELABEL, w, PlayConfig.from_env(), jobs, limit, guard=guard)


def relabel_left(rd: Path) -> list[str]:
    from .build import TeacherLabels

    keys = list_keys(rd)
    if not (rd / RELABEL / "done.jsonl").is_file():
        return keys
    done = TeacherLabels(rd / RELABEL).done
    return [k for k in keys if k not in done]


def part_dir(rd: Path, part: int) -> Path:
    return rd / SHARD / f"part_{part}"


def parts_record(rd: Path, parts: int) -> dict:
    want = {"parts": parts, "list_sha256": list_sha(rd)}
    p = rd / SHARD / PARTS
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o644)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "wb") as f:
            f.write((json.dumps(want, sort_keys=True) + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
    try:
        have = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        raise ShardError(f"{p} is being written by another build or was cut: check it, remove it if cut, and run again (041-R22 ④)") from None
    if have != want:
        raise ShardError(f"{p} says {have}, this build {want}: every part of a round uses the same n and list (041-R22 ④)")
    return want


def has_records(rd: Path) -> bool:
    from uranium.runner import dagger as rounds

    recorded = rounds.load(rd).recorded
    if not recorded and (rd / "records").is_dir():
        log(f"[dagger-shard] WARNING: {rd} was planned without decision records: built from the replay commands, its records/ is not used (048-R6)")
    return recorded


def build_part(rd: Path, root: Path, work: Path, part: int, parts: int, check_rate: float | None = None, guard=None) -> int:
    from . import build

    if not 0 <= part < parts:
        raise ShardError("--part must be i/n with 0 <= i < n")
    left = relabel_left(rd)
    if left:
        raise ShardError(f"{len(left)} list perspectives are not relabeled yet (first {left[0]}): run `relabel` first (041-R22 ②)")
    host_ready()
    want = parts_record(rd, parts)
    pub = part_dir(rd, part)
    if (pub / INDEX).is_file():
        log(f"[dagger-shard] {pub} already published")
        return 0
    stamp = {"round": str(rd.resolve()), "list_sha256": want["list_sha256"], "step": "build", "part": f"{part}/{parts}"}
    w = local_dir(work, stamp, f"{rd.name}_p{part}of{parts}")
    argv = ["--manifest", str(rd / LIST), "--root", str(root), "--out", str(w / "out"), "--work", str(w / "build"),
            "--part", f"{part}/{parts}", "--teacher", str(rd / RELABEL), "--publish", str(pub), "--stop-on-error"]
    if has_records(rd):
        argv += ["--records", str(rd)]
    if check_rate is not None:
        argv += ["--check-rate", repr(check_rate)]
    try:
        with games_stop():
            return build.main(argv, guard=guard)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2


def round_dir(a, cfg) -> Path:
    if a.dir is not None:
        return a.dir
    if cfg is None:
        raise ShardError("--dir or URANIUM_SHARED_DIR")
    return cfg.shared / "dagger" / f"r{a.round}"


class Held:
    def __init__(self, cfg, name: str, take_over: bool):
        from uranium.runner import dagger as rounds

        self.lease = rounds.acquire(cfg, name, take_over, wait=False) if cfg is not None else None
        self.fence = rounds.Fence(self.lease, cfg.stale_after) if self.lease is not None else None
        self.beat = rounds.Heartbeat(self.lease, cfg.heartbeat_every, self.fence.mark_lost) if self.lease is not None else None

    @property
    def lost(self) -> bool:
        return self.fence is not None and self.fence.lost.is_set()

    def guard(self) -> bool:
        return self.fence is None or self.fence()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.beat is not None:
            self.beat.close()
        if self.lease is not None and not self.lost:
            self.lease.release()


def main(argv: list[str] | None = None) -> int:
    from uranium import env

    env.load()
    p = argparse.ArgumentParser(prog="python -m uranium.shard.dagger", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--round", type=int, required=True)
        sp.add_argument("--dir", type=Path, help="round folder (default <URANIUM_SHARED_DIR>/dagger/r<R>)")
        sp.add_argument("--root", type=Path, default=None, help="root of list paths (default URANIUM_SHARED_DIR)")
        sp.add_argument("--no-lock", action="store_true", help="no shared drive lock (a folder outside the shared drive)")
        sp.add_argument("--take-over", action="store_true", help="take the step's lock another host holds now (061-R5)")

    common(sub.add_parser("list", help="write shard_list.tsv from the round games"))
    sp = sub.add_parser("relabel", help="relabel the list into relabel/")
    common(sp)
    sp.add_argument("--work", type=Path, required=True, help="local scratch folder")
    sp.add_argument("--jobs", type=int, default=1)
    sp.add_argument("--limit", type=int, default=None)
    sp = sub.add_parser("build", help="build the list with teacher columns and publish shard/part_<i>")
    common(sp)
    sp.add_argument("--work", type=Path, required=True, help="local build folder (not on the shared drive, 040-R17)")
    sp.add_argument("--part", default="0/1", help="i/n: list rows whose index mod n == i, published to shard/part_<i>")
    sp.add_argument("--check-rate", type=float, default=None, help="share of perspectives replayed twice (default the build default)")
    a = p.parse_args(argv)
    from uranium.storage.config import StorageConfig
    from uranium.storage.lock import LockBusy

    try:
        try:
            cfg = StorageConfig.from_env()
        except RuntimeError:
            if not a.no_lock:
                raise
            cfg = None
        rd = round_dir(a, cfg)
        root = a.root or (cfg.shared if cfg is not None else None)
        if root is None:
            raise ShardError("--root or URANIUM_SHARED_DIR")
        lock_cfg = None if a.no_lock else cfg
        if a.cmd == "list":
            with Held(lock_cfg, f"dagger-r{a.round}-list", a.take_over):
                print(json.dumps(write_list(rd, root), ensure_ascii=False))
            return 0
        if a.cmd == "relabel":
            with Held(lock_cfg, f"dagger-r{a.round}-relabel", a.take_over) as h:
                r = relabel_round(rd, root, a.work.resolve(), a.jobs, a.limit, guard=h.guard)
                print(json.dumps(r, ensure_ascii=False))
                return 3 if h.lost or r.get("lost") else (0 if r["left"] == 0 else 1)
        part, parts = (int(x) for x in a.part.split("/"))
        with Held(lock_cfg, f"dagger-r{a.round}-shard-p{part}", a.take_over) as h:
            rc = build_part(rd, root, a.work.resolve(), part, parts, a.check_rate, guard=h.guard)
            return 3 if h.lost else rc
    except LockBusy as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    except (ShardError, OSError, RuntimeError, ValueError, KeyError) as e:
        print(f"Error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
