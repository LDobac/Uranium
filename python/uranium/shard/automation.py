"""Automation (macro) suspect account list from replay commands only, without replay play (040-R28)."""

import argparse
import hashlib
import json
import os
import struct
import sys
from collections.abc import Iterable
from pathlib import Path

from uranium import cpp
from uranium import replay as rp
from uranium.replay import cmd as rcmd

from .hashlist import HASHES, write_hash_list

SELECT_STRIDE = {rcmd.SELECT: 2, rcmd.SELECT_121: 4}
RESET_OPS = (rcmd.SELECT_ADD, rcmd.SELECT_REMOVE, rcmd.SELECT_ADD_121, rcmd.SELECT_REMOVE_121, rcmd.HOTKEY)
ORDER_OPS = (rcmd.RIGHT_CLICK, rcmd.TARGETED_ORDER, rcmd.RIGHT_CLICK_121, rcmd.TARGETED_ORDER_121)
MAX_UNITS = 12
MIN_ORDERS = 2
MIN_FRAMES = 3
PARSE_ERRORS = (rp.ReplayError, ValueError, IndexError, KeyError, struct.error)
DEFINITION = f"040-R28 A: orders>={MIN_ORDERS}, units>{MAX_UNITS}, frames>={MIN_FRAMES}"
RAW = Path("datasets/replays/raw")
ACCOUNT_LIST = HASHES / "automation_accounts.txt"
WORK = Path("datasets/replays/build/automation")
SCAN = "scan.jsonl"
FLAGGED = "flagged.jsonl"
SUMMARY = "summary.json"
SCAN_META = "scan_meta.json"


def account_key(name: bytes) -> str:
    return hashlib.sha256(name).hexdigest()


def selected_tags(op: int, data: bytes) -> set[int]:
    st = SELECT_STRIDE[op]
    return {int.from_bytes(data[1 + st * i:3 + st * i], "little") for i in range(data[0])} if data else set()


def hit_frames(cmds: Iterable[rcmd.Cmd]) -> list[int]:
    by_frame: dict[int, list] = {}
    for c in cmds:
        by_frame.setdefault(c.frame, []).append(c)
    out = []
    for frame in sorted(by_frame):
        groups: dict[tuple[int, bytes], list] = {}
        cur: set[int] = set()
        for c in by_frame[frame]:
            if c.op in SELECT_STRIDE:
                cur = selected_tags(c.op, c.data)
            elif c.op in RESET_OPS:
                cur = set()
            elif c.op in ORDER_OPS:
                if cur:
                    g = groups.setdefault((c.op, c.data), [0, set()])
                    g[0] += 1
                    g[1] |= cur
                cur = set()
        if any(n >= MIN_ORDERS and len(u) > MAX_UNITS for n, u in groups.values()):
            out.append(frame)
    return out


def player_hits(rep: rp.Replay) -> dict[int, list[int]]:
    by_player: dict[int, list] = {}
    for c in rep.cmds():
        by_player.setdefault(c.player, []).append(c)
    return {pid: hit_frames(cs) for pid, cs in by_player.items()}


def suspect(frames: list[int]) -> bool:
    return len(frames) >= MIN_FRAMES


def scan_bytes(data: bytes) -> dict:
    out = {"sha256": hashlib.sha256(data).hexdigest()}
    try:
        rep = rp.parse(data)
    except PARSE_ERRORS as e:
        return {**out, "error": f"{type(e).__name__}: {e}"}
    hits = player_hits(rep)
    out["players"] = [{"id": p.id, "account": account_key(p.name), "hit_frames": hits.get(p.id, [])} for p in rep.header.humans()]
    return out


def _scan_file(job: tuple[str, str]) -> dict:
    raw, rel = job
    return {"rel": rel, **scan_bytes((Path(raw) / rel).read_bytes())}


def replay_files(raw: Path, sources: Iterable[str]) -> list[str]:
    out = []
    for src in sources:
        for dp, _, fs in os.walk(raw / src):
            out.extend((Path(dp) / f).relative_to(raw).as_posix() for f in fs if f.lower().endswith(".rep"))
    return sorted(out)


def read_scan(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    b = path.read_bytes()
    if b and not b.endswith(b"\n"):
        b = b[:b.rfind(b"\n") + 1]
        with open(path, "r+b") as f:
            f.truncate(len(b))
    done = {}
    for ln in b.decode("utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            done.setdefault(d["rel"], d)
    return done


def check_scan_meta(work: Path) -> None:
    p = work / SCAN_META
    want = {"definition": DEFINITION}
    if p.is_file():
        have = json.loads(p.read_text(encoding="utf-8"))
        if have != want:
            raise SystemExit(f"{p}: scan made with {have}, now {want}; use a new --work folder")
        return
    p.write_text(json.dumps(want) + "\n", encoding="utf-8", newline="\n")


def finish(files: list[str], done: dict[str, dict], work: Path, out_list: Path) -> dict:
    flagged, accounts = [], set()
    summary: dict[str, dict] = {}
    for rel in files:
        d = done[rel]
        s = summary.setdefault(rel.split("/", 1)[0], {"files": 0, "errors": 0, "players": 0, "flagged_players": 0, "accounts": set()})
        s["files"] += 1
        if "error" in d:
            s["errors"] += 1
            continue
        for p in d["players"]:
            s["players"] += 1
            if suspect(p["hit_frames"]):
                s["flagged_players"] += 1
                s["accounts"].add(p["account"])
                accounts.add(p["account"])
                flagged.append({"rel": rel, "sha256": d["sha256"], "player_id": p["id"], "account": p["account"],
                                "frames": len(p["hit_frames"]), "hit_frames": p["hit_frames"]})
    for s in summary.values():
        s["accounts"] = len(s["accounts"])
    tmp = work / (FLAGGED + ".tmp")
    tmp.write_text("".join(json.dumps(f) + "\n" for f in flagged), encoding="utf-8", newline="\n")
    tmp.replace(work / FLAGGED)
    out = {"definition": DEFINITION, "files": len(files), "accounts": len(accounts), "by_source": summary}
    (work / SUMMARY).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    out_list.parent.mkdir(parents=True, exist_ok=True)
    write_hash_list(out_list, accounts)
    return out


def scan(raw: Path, sources: list[str], work: Path, out_list: Path, jobs: int, limit: int | None = None) -> dict | None:
    cpp.load()
    work.mkdir(parents=True, exist_ok=True)
    check_scan_meta(work)
    files = replay_files(raw, sources)
    log = work / SCAN
    done = read_scan(log)
    todo = [rel for rel in files if rel not in done][:limit]
    jobs_in = [(str(raw), rel) for rel in todo]
    with open(log, "a", encoding="utf-8", newline="\n") as f:
        if jobs <= 1:
            results = map(_scan_file, jobs_in)
            pool = None
        else:
            import multiprocessing

            pool = multiprocessing.get_context("spawn").Pool(jobs)
            results = pool.imap_unordered(_scan_file, jobs_in, chunksize=8)
        try:
            for r in results:
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[r["rel"]] = r
        finally:
            if pool is not None:
                pool.terminate()
    if any(rel not in done for rel in files):
        return None
    return finish(files, done, work, out_list)


def main(argv: list[str] | None = None) -> int:
    from uranium import env

    from .build import HUMAN_SOURCES, is_source

    env.load()
    p = argparse.ArgumentParser(prog="python -m uranium.shard.automation", description=__doc__)
    p.add_argument("--root", type=Path, default=None, help="shared drive root (default URANIUM_SHARED_DIR)")
    p.add_argument("--sources", nargs="*", default=None, help=f"folders under {RAW.as_posix()} (default: every human source folder, 040-R14)")
    p.add_argument("--work", type=Path, default=None, help=f"scan record folder (default <root>/{WORK.as_posix()}), resumable")
    p.add_argument("--out", type=Path, default=None, help=f"account list (default <root>/{ACCOUNT_LIST.as_posix()})")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="worker processes")
    p.add_argument("--limit", type=int, default=None, help="scan at most this many new files, then stop (list not written)")
    a = p.parse_args(argv)
    root = a.root or Path(os.environ.get("URANIUM_SHARED_DIR", ""))
    if not str(root):
        p.error("--root or URANIUM_SHARED_DIR needed")
    raw = root / RAW
    sources = a.sources if a.sources is not None else sorted(d.name for d in raw.iterdir() if d.is_dir() and is_source(d.name, HUMAN_SOURCES))
    bad = [s for s in sources if not is_source(s, HUMAN_SOURCES)]
    if bad:
        p.error(f"not human sources (040-R14): {bad}")
    out = scan(raw, sources, a.work or root / WORK, a.out or root / ACCOUNT_LIST, a.jobs, a.limit)
    if out is None:
        print(json.dumps({"scan": "partial"}), flush=True)
        return 0
    print(json.dumps({"accounts": out["accounts"], "files": out["files"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
