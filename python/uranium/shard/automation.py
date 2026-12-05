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
from uranium.replay import header as rheader

from . import ShardError
from .hashlist import HASHES, parse_hash_list, write_hash_list

SELECT_STRIDE = {rcmd.SELECT: 2, rcmd.SELECT_121: 4}
RESET_OPS = (rcmd.SELECT_ADD, rcmd.SELECT_REMOVE, rcmd.SELECT_ADD_121, rcmd.SELECT_REMOVE_121, rcmd.HOTKEY)
ORDER_OPS = (rcmd.RIGHT_CLICK, rcmd.TARGETED_ORDER, rcmd.RIGHT_CLICK_121, rcmd.TARGETED_ORDER_121)
MAX_UNITS = 12
MIN_ORDERS = 2
MIN_FRAMES = 3
NON_UI_OPS = frozenset((0x05, 0x08, 0x10, 0x11, 0x37, 0x48, 0x57, 0x5A, 0x5C))
PAIR_OPS = frozenset(ORDER_OPS + (rcmd.TRAIN, rcmd.BUILD, rcmd.UNIT_MORPH, 0x18, 0x1A, 0x1E, 0x21, 0x22, 0x25, 0x26, 0x27, 0x28,
                                  rcmd.UNLOAD, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x30, 0x31, 0x32, 0x34, 0x35, 0x36, rcmd.UNLOAD_121))
C1_MIN_MS = 3 * 60000
C1_APM = 100
C1_HOTKEY_PER = 50
C1_SINGLE_NUM, C1_SINGLE_DEN = 19, 20
C2_MIN_FRAMES = 30
LADDER_SOURCES = ("scr_ladder",)
PARSE_ERRORS = (rp.ReplayError, ValueError, IndexError, KeyError, struct.error)
DEFINITION = (f"040-R28 A: orders>={MIN_ORDERS}, units>{MAX_UNITS}, frames>={MIN_FRAMES}; C1: minutes>=3, apm>={C1_APM}, "
              f"hotkey<1/{C1_HOTKEY_PER}, single select>={C1_SINGLE_NUM}/{C1_SINGLE_DEN}; C2: pair frames>={C2_MIN_FRAMES}; "
              f"C1 and C2 only in {','.join(LADDER_SOURCES)}")
ACCOUNT_RULE = "sha256 of the header name as UTF-8 text (UTF-8, else CP949)"
RECORD_VERSION = 3
RAW = Path("datasets/replays/raw")
ACCOUNT_LIST = HASHES / "automation_accounts.txt"
SCANNED_LIST = HASHES / "automation_scanned.txt"
STAMP_NAME = "automation_lists.json"
LISTS_STAMP = HASHES / STAMP_NAME
WORK = Path("datasets/replays/build/automation")
SCAN = "scan.jsonl"
FLAGGED = "flagged.jsonl"
SUMMARY = "summary.json"
SCAN_META = "scan_meta.json"


def account_key(name: bytes) -> str:
    return hashlib.sha256(rheader.decode_title(name).encode("utf-8")).hexdigest()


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


def c1_counts(cmds: Iterable[rcmd.Cmd]) -> dict[str, int]:
    ui = hot = sel = single = last = 0
    for c in cmds:
        if c.op in NON_UI_OPS:
            continue
        ui += 1
        last = max(last, c.frame)
        if c.op == rcmd.HOTKEY:
            hot += 1
        elif c.op in SELECT_STRIDE:
            sel += 1
            single += bool(c.data) and c.data[0] == 1
    return {"ui": ui, "last": last, "hotkey": hot, "select": sel, "single": single}


def c1_hit(n: dict[str, int]) -> bool:
    return (n["last"] * rp.MS_PER_FRAME >= C1_MIN_MS and n["ui"] * 60000 >= C1_APM * n["last"] * rp.MS_PER_FRAME
            and n["hotkey"] * C1_HOTKEY_PER < n["ui"] and n["select"] > 0 and n["single"] * C1_SINGLE_DEN >= n["select"] * C1_SINGLE_NUM)


def pair_frames(cmds: Iterable[rcmd.Cmd]) -> int:
    pairs: dict[int, int] = {}
    cur, frame = False, None
    for c in cmds:
        if c.frame != frame:
            cur, frame = False, c.frame
        if c.op in SELECT_STRIDE:
            cur = True
        elif c.op in RESET_OPS:
            cur = False
        elif c.op in PAIR_OPS and cur:
            pairs[c.frame] = pairs.get(c.frame, 0) + 1
            cur = False
    return sum(1 for n in pairs.values() if n >= 2)


def judge_player(cmds: list[rcmd.Cmd], ladder: bool = True) -> dict:
    if not ladder:
        return {"hit_frames": hit_frames(cmds)}
    return {"hit_frames": hit_frames(cmds), "c1": c1_counts(cmds), "pair_frames": pair_frames(cmds)}


def rules(j: dict, ladder: bool) -> list[str]:
    out = []
    if suspect(j["hit_frames"]):
        out.append("A")
    if not ladder:
        return out
    if c1_hit(j["c1"]):
        out.append("C1")
    if j["pair_frames"] >= C2_MIN_FRAMES:
        out.append("C2")
    return out


def _by_player(rep: rp.Replay) -> dict[int, list]:
    by_player: dict[int, list] = {}
    for c in rep.cmds():
        by_player.setdefault(c.player, []).append(c)
    return by_player


def player_hits(rep: rp.Replay) -> dict[int, list[int]]:
    return {pid: hit_frames(cs) for pid, cs in _by_player(rep).items()}


def is_ladder(src: str) -> bool:
    from .build import is_source

    return is_source(src, LADDER_SOURCES)


def player_judgements(rep: rp.Replay, ladder: bool) -> dict[int, dict]:
    out = {}
    for pid, cs in _by_player(rep).items():
        j = judge_player(cs, ladder)
        out[pid] = {**j, "rules": rules(j, ladder)}
    return out


def player_rules(rep: rp.Replay, ladder: bool) -> dict[int, list[str]]:
    return {pid: j["rules"] for pid, j in player_judgements(rep, ladder).items()}


def suspect(frames: list[int]) -> bool:
    return len(frames) >= MIN_FRAMES


def scan_bytes(data: bytes) -> dict:
    out = {"sha256": hashlib.sha256(data).hexdigest()}
    try:
        rep = rp.parse(data)
    except PARSE_ERRORS as e:
        return {**out, "error": f"{type(e).__name__}: {e}"}
    by_player = _by_player(rep)
    out["players"] = [{"id": p.id, "account": account_key(p.name), **judge_player(by_player.get(p.id, []))} for p in rep.header.humans()]
    return out


def _scan_file(job: tuple[str, str, int, int]) -> dict:
    raw, rel, size, mtime = job
    return {"rel": rel, "size": size, "mtime_ns": mtime, **scan_bytes((Path(raw) / rel).read_bytes())}


def _walk(d: Path, raw: Path, out: list) -> None:
    with os.scandir(d) as it:
        for e in it:
            if e.is_dir():
                _walk(Path(e.path), raw, out)
            elif e.name.lower().endswith(".rep"):
                st = e.stat()
                out.append((Path(e.path).relative_to(raw).as_posix(), st.st_size, st.st_mtime_ns))


def replay_files(raw: Path, sources: Iterable[str]) -> list[tuple[str, int, int]]:
    out: list = []
    for src in sources:
        if (raw / src).is_dir():
            _walk(raw / src, raw, out)
    return sorted(out)


def human_sources(raw: Path) -> list[str]:
    from .build import HUMAN_SOURCES, is_source

    return sorted(d.name for d in raw.iterdir() if d.is_dir() and is_source(d.name, HUMAN_SOURCES))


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
            done[d["rel"]] = d
    return done


def check_scan_meta(work: Path) -> None:
    p = work / SCAN_META
    want = {"definition": DEFINITION, "account": ACCOUNT_RULE, "record": RECORD_VERSION}
    if p.is_file():
        have = json.loads(p.read_text(encoding="utf-8"))
        if have != want:
            raise SystemExit(f"{p}: scan made with {have}, now {want}; use a new --work folder")
        return
    p.write_text(json.dumps(want) + "\n", encoding="utf-8", newline="\n")


def current(d: dict | None, f: tuple[str, int, int]) -> bool:
    return d is not None and d.get("size") == f[1] and d.get("mtime_ns") == f[2]


def finish(files: list[str], done: dict[str, dict], work: Path, out_list: Path, scanned_list: Path) -> dict:
    flagged, accounts = [], set()
    summary: dict[str, dict] = {}
    for rel in files:
        d = done[rel]
        s = summary.setdefault(rel.split("/", 1)[0], {"files": 0, "errors": 0, "players": 0, "flagged_players": 0, "accounts": set(),
                                                     "by_rule": {r: 0 for r in ("A", "C1", "C2")}})
        s["files"] += 1
        if "error" in d:
            s["errors"] += 1
            continue
        for p in d["players"]:
            s["players"] += 1
            why = rules(p, is_ladder(rel.split("/", 1)[0]))
            if why:
                s["flagged_players"] += 1
                for r in why:
                    s["by_rule"][r] += 1
                s["accounts"].add(p["account"])
                accounts.add(p["account"])
                flagged.append({"rel": rel, "sha256": d["sha256"], "player_id": p["id"], "account": p["account"], "rules": why,
                                "frames": len(p["hit_frames"]), "hit_frames": p["hit_frames"], "c1": p["c1"], "pair_frames": p["pair_frames"]})
    for s in summary.values():
        s["accounts"] = len(s["accounts"])
    tmp = work / (FLAGGED + ".tmp")
    tmp.write_text("".join(json.dumps(f) + "\n" for f in flagged), encoding="utf-8", newline="\n")
    tmp.replace(work / FLAGGED)
    out = {"definition": DEFINITION, "account": ACCOUNT_RULE, "files": len(files), "accounts": len(accounts), "by_source": summary}
    (work / SUMMARY).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    stamp = out_list.parent / STAMP_NAME
    stamp.unlink(missing_ok=True)
    for path, hashes in ((scanned_list, {done[rel]["sha256"] for rel in files}), (out_list, accounts)):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_hash_list(path, hashes)
    tmp = stamp.with_name(STAMP_NAME + ".tmp")
    tmp.write_text(json.dumps(lists_stamp(out_list, scanned_list), sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(stamp)
    return out


def stamp_of(account_bytes: bytes, scanned_bytes: bytes) -> dict:
    return {"definition": DEFINITION, "account": ACCOUNT_RULE, "record": RECORD_VERSION,
            "accounts_sha256": hashlib.sha256(account_bytes).hexdigest(), "scanned_sha256": hashlib.sha256(scanned_bytes).hexdigest()}


def lists_stamp(account_list: Path, scanned_list: Path) -> dict:
    return stamp_of(Path(account_list).read_bytes(), Path(scanned_list).read_bytes())


def load_lists(account_list: Path, scanned_list: Path, stamp: Path) -> tuple[frozenset[str], frozenset[str], dict]:
    for p in (account_list, scanned_list, stamp):
        if not Path(p).is_file():
            raise ShardError(f"{p} not found: run python -m uranium.shard.automation (040-R28)")
    have = json.loads(Path(stamp).read_bytes().decode("utf-8"))
    acc_b, scan_b = Path(account_list).read_bytes(), Path(scanned_list).read_bytes()
    want = stamp_of(acc_b, scan_b)
    if have != want:
        bad = sorted(k for k in want if have.get(k) != want[k])
        raise ShardError(f"automation lists do not match {stamp} ({', '.join(bad)}): run python -m uranium.shard.automation (040-R28)")
    return parse_hash_list(acc_b, account_list), parse_hash_list(scan_b, scanned_list), want


def check_lists(account_list: Path, scanned_list: Path, stamp: Path) -> dict:
    return load_lists(account_list, scanned_list, stamp)[2]


def scan(raw: Path, work: Path, out_list: Path, scanned_list: Path, jobs: int, only: list[str] | None = None,
         limit: int | None = None) -> dict | None:
    cpp.load()
    work.mkdir(parents=True, exist_ok=True)
    check_scan_meta(work)
    sources = human_sources(raw)
    files = replay_files(raw, sources)
    log = work / SCAN
    done = read_scan(log)
    todo = [f for f in files if (only is None or f[0].split("/", 1)[0] in only) and not current(done.get(f[0]), f)][:limit]
    jobs_in = [(str(raw), *f) for f in todo]
    with open(log, "a", encoding="utf-8", newline="\n") as fh:
        if jobs <= 1:
            results = map(_scan_file, jobs_in)
            pool = None
        else:
            import multiprocessing

            pool = multiprocessing.get_context("spawn").Pool(jobs)
            results = pool.imap_unordered(_scan_file, jobs_in, chunksize=8)
        try:
            for r in results:
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                done[r["rel"]] = r
        finally:
            if pool is not None:
                pool.terminate()
    if not all(current(done.get(f[0]), f) for f in files):
        return None
    return finish([f[0] for f in files], done, work, out_list, scanned_list)


def main(argv: list[str] | None = None) -> int:
    from uranium import env

    from .build import HUMAN_SOURCES, is_source

    env.load()
    p = argparse.ArgumentParser(prog="python -m uranium.shard.automation", description=__doc__)
    p.add_argument("--root", type=Path, default=None, help="shared drive root (default URANIUM_SHARED_DIR)")
    p.add_argument("--sources", nargs="+", default=None,
                   help=f"scan only these folders under {RAW.as_posix()} now; the lists always cover every human source folder (040-R14)")
    p.add_argument("--work", type=Path, default=None, help=f"scan record folder (default <root>/{WORK.as_posix()}), resumable")
    p.add_argument("--out", type=Path, default=None, help=f"account list (default <root>/{ACCOUNT_LIST.as_posix()})")
    p.add_argument("--scanned", type=Path, default=None, help=f"scanned replay sha256 list (default <root>/{SCANNED_LIST.as_posix()})")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="worker processes")
    p.add_argument("--limit", type=int, default=None, help="scan at most this many new or changed files; lists are written only when every file is scanned")
    a = p.parse_args(argv)
    root = a.root or Path(os.environ.get("URANIUM_SHARED_DIR", ""))
    if not str(root):
        p.error("--root or URANIUM_SHARED_DIR needed")
    bad = [s for s in a.sources or [] if not is_source(s, HUMAN_SOURCES)]
    if bad:
        p.error(f"not human sources (040-R14): {bad}")
    out = scan(root / RAW, a.work or root / WORK, a.out or root / ACCOUNT_LIST, a.scanned or root / SCANNED_LIST, a.jobs, a.sources, a.limit)
    if out is None:
        print(json.dumps({"scan": "partial", "lists": "not written"}), flush=True)
        return 0
    print(json.dumps({"accounts": out["accounts"], "files": out["files"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
