"""Teacher game build list: picks the games and views of the teacher sources (botgen teacher runs, iron) before build (040, 047-R1, 047-R6, 048 build list)."""

import argparse
import hashlib
import json
import os
import struct
import sys
import tomllib
from pathlib import Path

from uranium import cpp
from uranium import replay as rp
from uranium.replay import container
from uranium.replay import header as rheader

from .automation import current, read_scan

RAW = Path("datasets/replays/raw")
SOURCES = ("botgen", "iron")
TP_NAME = b"p0-T0-terran-terran_tp"
IRON_NAME = b"p0-iron"
P0 = b"p0-"
RACES = {"Zerg": rheader.RACE_ZERG, "Terran": rheader.RACE_TERRAN, "Protoss": rheader.RACE_PROTOSS, "Random": rheader.RACE_RANDOM}
IRON_P0 = {"kind": "oss", "name": "iron", "race": "terran"}
TEACHER_BUILDS = ("terran_react", "terran_tp")
SCAN = "scan.jsonl"
DECISIONS = "decisions.jsonl"
SUMMARY = "summary.json"
GROUPS = (("unreadable", "unreadable replay header (040-R30)"), ("same replay", "same replay sha256 (040-R20, K411)"),
          ("replay frames", "replay frames > max_frames (047-R6 ③)"))
PARSE_ERRORS = (rp.ReplayError, ValueError, IndexError, KeyError, struct.error)


class TeacherListError(Exception):
    pass


def scan_bytes(data: bytes) -> dict:
    out = {"sha256": hashlib.sha256(data).hexdigest()}
    try:
        h = rheader.parse(container.read(data).header)
    except PARSE_ERRORS as e:
        try:
            cpp.load()
        except cpp.NativeError as n:
            raise TeacherListError(f"environment: {n}") from None
        return {**out, "error": f"{type(e).__name__}: {e}"}
    out["frames"] = h.frames
    out["players"] = [{"id": p.id, "race": p.race, "name": p.name.hex()} for p in h.humans()]
    return out


def _scan_file(job: tuple[str, str, int, int]) -> dict:
    root, rel, size, mtime = job
    return {"rel": rel, "size": size, "mtime_ns": mtime, **scan_bytes((Path(root) / rel).read_bytes())}


def last_lines(path: Path, skip_cut_last: bool) -> dict[int, dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    out: dict[int, dict] = {}
    for n, ln in enumerate(lines, 1):
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
        except ValueError:
            if skip_cut_last and n == len(lines):
                continue
            raise TeacherListError(f"{path}:{n}: not JSON") from None
        if not isinstance(d, dict) or not isinstance(d.get("game_id"), int):
            raise TeacherListError(f"{path}:{n}: no integer game_id")
        g = d["game_id"]
        if g in out and out[g].get("races") != d.get("races"):
            raise TeacherListError(f"{path}:{n}: game {g} races {d.get('races')} differ from an earlier line {out[g].get('races')}")
        out[g] = d
    return out


def _p0_kind(p: dict | None, src: str) -> str | None:
    p = p or {}
    if src == "iron":
        return "iron" if p == IRON_P0 else None
    if src == "botgen" and p.get("kind") == "t0" and p.get("race") == "terran" and p.get("build") in TEACHER_BUILDS:
        return p["build"]
    return None


def matchup_kinds(plan: dict, src: str) -> list[str] | None:
    kinds = [_p0_kind(m.get("p0"), src) for m in plan.get("matchup", [])]
    return kinds if kinds and None not in kinds and (src == "botgen" or len(set(kinds)) == 1) else None


def run_kind(plan: dict, src: str) -> str | None:
    kinds = matchup_kinds(plan, src)
    return kinds[0] if kinds and len(set(kinds)) == 1 else None


def game_kind(kinds: list[str], line: dict | None) -> str:
    if len(set(kinds)) == 1:
        return kinds[0]
    m = line.get("matchup") if line else None
    if type(m) is not int or not 0 <= m < len(kinds):
        raise TeacherListError(f"game {line.get('game_id') if line else None}: plan mixes teacher builds and the games.jsonl line has no matchup index")
    return kinds[m]


def game_id(rel: str) -> int | None:
    stem = Path(rel).stem
    return int(stem[1:]) if stem[:1] == "g" and stem[1:].isdigit() else None


def p0_player(scan: dict) -> dict | None:
    p0 = [p for p in scan["players"] if bytes.fromhex(p["name"]).startswith(P0)]
    return p0[0] if len(p0) == 1 else None


def judge(kind: str, line: dict | None, scan: dict | None, max_frames: int | None) -> tuple[dict | None, str]:
    if kind == "iron":
        if line is None:
            return None, "no games.jsonl line (047-R6 ④)"
        if line.get("outcome") != "Finished":
            return None, f"outcome {line.get('outcome')} is not Finished (047-R6 ④)"
    elif line is None:
        if kind == "terran_tp":
            return None, "no games.jsonl line (040 botgen row, 022-R12)"
        raise TeacherListError("terran_react game without a games.jsonl line: no written rule")
    elif line.get("outcome") != "Finished":
        return None, f"outcome {line.get('outcome')} is not Finished (047-R6 ④ rule for teacher games, coordinator 12-06)"
    if scan is None:
        return None, "no replay file"
    if "error" in scan:
        return None, f"unreadable replay header (040-R30): {scan['error']}"
    if kind == "iron" and scan["frames"] > max_frames:
        return None, f"replay frames {scan['frames']} > max_frames {max_frames} (047-R6 ③)"
    p0 = p0_player(scan)
    if p0 is None:
        return None, "not exactly one players[0] (p0-) name in the header (040 botgen row, 047-R1 ③)"
    if kind == "iron" and bytes.fromhex(p0["name"]) != IRON_NAME:
        return None, f"players[0] is not {IRON_NAME.decode()} (047-R1 ③)"
    if kind == "terran_tp":
        if bytes.fromhex(p0["name"]) != TP_NAME:
            return None, f"players[0] is not the 022 teacher {TP_NAME.decode()} (040 botgen row)"
        races = line.get("races") or []
        if len(races) != 2 or races[0] != "Terran":
            return None, f"players[0] lobby race {races[:1]} is not Terran (040 botgen row)"
        if races[1] in ("Random", "Zerg"):
            return None, f"opponent lobby race {races[1]} (040 botgen row, 022-R2)"
        others = [p for p in scan["players"] if p is not p0]
        if len(others) != 1 or RACES.get(races[0]) != p0["race"] or RACES.get(races[1]) != others[0]["race"]:
            return None, "lobby races differ from the header races (040 botgen row)"
    return p0, ""


def find_runs(root: Path, sources=SOURCES, *, on_error=None) -> tuple[list[Path], list[str]]:
    runs, loose = [], []
    for src in sources:
        base = root / RAW / src
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base, onerror=on_error):
            dirnames.sort()
            d = Path(dirpath)
            if "games.jsonl" in filenames:
                runs.append(d)
                dirnames[:] = []
                continue
            loose += [(d / f).relative_to(root).as_posix() for f in filenames if f.lower().endswith(".rep")]
    return sorted(runs, key=lambda p: p.relative_to(root).as_posix()), sorted(loose)


def run_files(root: Path, run: Path, *, on_error=None) -> list[tuple[str, int, int]]:
    out = []
    for dirpath, dirnames, filenames in os.walk(run, onerror=on_error):
        for f in filenames:
            if f.lower().endswith(".rep"):
                p = Path(dirpath) / f
                st = p.stat()
                out.append((p.relative_to(root).as_posix(), st.st_size, st.st_mtime_ns))
    return sorted(out)


def scan_files(root: Path, files: list[tuple[str, int, int]], work: Path, jobs: int, limit: int | None,
               *, scan_file=_scan_file) -> dict[str, dict]:
    log = work / SCAN
    done = read_scan(log)
    todo = [(str(root), *f) for f in files if not current(done.get(f[0]), f)][:limit]
    with open(log, "a", encoding="utf-8", newline="\n") as fh:
        pool = None
        if jobs <= 1 or len(todo) <= 1:
            results = map(scan_file, todo)
        else:
            import multiprocessing

            pool = multiprocessing.get_context("spawn").Pool(jobs)
            results = pool.imap_unordered(scan_file, todo, chunksize=8)
        try:
            for r in results:
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                done[r["rel"]] = r
        finally:
            if pool is not None:
                pool.terminate()
    return done


def src_of(root: Path, run: Path) -> str:
    return run.relative_to(root / RAW).parts[0]


def decide(root: Path, runs: list[Path], loose: list[str], skip: dict[str, str], scans: dict[str, dict],
           srcs: dict[str, str] | None = None) -> list[dict]:
    srcs = srcs or {}
    out = []
    for rel in loose:
        out.append({"src": src_of(root, root / rel), "rel": rel, "run": None, "game_id": game_id(rel), "keep": False,
                    "why": "replay outside a run folder: no games.jsonl line or plan, the teacher is not identified (040 botgen row: no guessing)"})
    for run in runs:
        run_rel = run.relative_to(root).as_posix()
        src = srcs.get(run_rel) or src_of(root, run)
        plan_path = run / "plan.toml"
        plan = tomllib.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else {}
        kinds = matchup_kinds(plan, src)
        kind = kinds[0] if kinds else None
        lines = last_lines(run / "games.jsonl", src == "iron")
        if kind is not None and run_rel not in skip and not isinstance(plan.get("max_frames"), int):
            raise TeacherListError(f"{plan_path}: no integer max_frames (040-R21 ②, 047-R6 ③)")
        reps: dict[int, str] = {}
        base = {"src": src, "run": run_rel}
        for rel, _, _ in run_files(root, run):
            g = game_id(rel)
            if g is None or g in reps:
                out.append({**base, "rel": rel, "game_id": g, "keep": False, "why": "replay name is not g<game id>.rep or repeats a game id"})
                continue
            reps[g] = rel
        for g in sorted(set(lines) | set(reps)):
            rel = reps.get(g)
            item = {**base, "rel": rel, "game_id": g, "keep": False}
            if run_rel in skip:
                item["why"] = f"run left out: {skip[run_rel]}"
            elif kinds is None:
                item["why"] = "plan players[0] is not a teacher (botgen terran_react / terran_tp, iron)"
            else:
                kind = game_kind(kinds, lines.get(g))
                p0, why = judge(kind, lines.get(g), scans.get(rel) if rel else None, plan.get("max_frames"))
                item["why"] = why
                if p0 is not None:
                    item.update({"keep": True, "sha256": scans[rel]["sha256"], "player_id": p0["id"], "time_limit": plan.get("max_frames"),
                                 "teacher": "" if kind == "iron" else kind, "plan": plan_path.relative_to(root).as_posix()})
            out.append(item)
    kept = sorted((x for x in out if x["keep"]), key=lambda x: (x["src"], x["rel"]))
    first: dict[str, dict] = {}
    for x in kept:
        if x["sha256"] in first:
            f = first[x["sha256"]]
            x.update({"keep": False, "why": f"same replay sha256 as {f['src']} {f['rel']} (040-R20, K411)"})
        else:
            first[x["sha256"]] = x
    return sorted(out, key=lambda x: (x["src"], x["run"] or "", x["rel"] or "", x["game_id"] if x["game_id"] is not None else -1))


def manifest_line(x: dict) -> str:
    tl = "" if x["time_limit"] is None else str(x["time_limit"])
    return "\t".join([x["src"], x["rel"], x["sha256"], str(x["player_id"]), tl, "", x["teacher"], x["plan"], "", x.get("bc_excluded", "")]) + "\n"


def summarize(items: list[dict]) -> dict:
    out: dict = {}
    for x in items:
        for key in (x["src"], f"{x['src']}:{x['run'] or '(no run)'}"):
            s = out.setdefault(key, {"kept": 0, "left_out": 0, "why": {}})
            if x["keep"]:
                s["kept"] += 1
                if x.get("bc_excluded"):
                    s["bc_excluded"] = s.get("bc_excluded", 0) + 1
            else:
                s["left_out"] += 1
                w = next((g for p, g in GROUPS if x["why"].startswith(p)), x["why"])
                s["why"][w] = s["why"].get(w, 0) + 1
    return out


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def included_runs(root: Path, include) -> dict[str, str]:
    out: dict[str, str] = {}
    base = root.resolve()
    for src, rel in include:
        path = (root / rel).resolve()
        if src not in SOURCES:
            raise TeacherListError(f"--include-run source must be one of {SOURCES}: {src}")
        if Path(rel).is_absolute() or not path.is_relative_to(base) or not (path / "games.jsonl").is_file():
            raise TeacherListError(f"--include-run needs a run folder with games.jsonl under --root: {rel}")
        name = path.relative_to(base).as_posix()
        if path.is_relative_to((root / RAW).resolve()) or name in out:
            raise TeacherListError(f"--include-run repeats a run or names one under {RAW.as_posix()}: {rel}")
        out[name] = src
    return out


def build_list(root: Path, out: Path, work: Path, skip: dict[str, str], jobs: int = 1, limit: int | None = None,
               sources=SOURCES, bc_exclude: dict[str, str] | None = None, include=()) -> dict | None:
    bc_exclude = bc_exclude or {}
    work.mkdir(parents=True, exist_ok=True)
    srcs = included_runs(root, include)
    runs, loose = find_runs(root, sources)
    runs = sorted(runs + [root / r for r in srcs], key=lambda p: p.relative_to(root).as_posix())
    names = {r.relative_to(root).as_posix() for r in runs}
    for opt, runs_named in (("--skip", skip), ("--bc-exclude", bc_exclude)):
        unknown = sorted(set(runs_named) - names)
        if unknown:
            raise TeacherListError(f"{opt} names no run folder: {unknown}")
    bad = [w for w in bc_exclude.values() if not w or any(c.isspace() for c in w)]
    if bad:
        raise TeacherListError(f"--bc-exclude reasons must be one non-empty token: {bad}")
    files = sorted(f for r in runs if r.relative_to(root).as_posix() not in skip for f in run_files(root, r))
    scans = scan_files(root, files, work, jobs, limit)
    if not all(current(scans.get(f[0]), f) for f in files):
        return None
    items = decide(root, runs, loose, skip, scans, srcs)
    for x in items:
        if x["keep"]:
            x["bc_excluded"] = bc_exclude.get(x["run"], "")
    write_atomic(work / DECISIONS, "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in items))
    summary = summarize(items)
    write_atomic(work / SUMMARY, json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    write_atomic(out, "".join(manifest_line(x) for x in items if x["keep"]))
    return summary


def main(argv: list[str] | None = None) -> int:
    from uranium import env

    env.load()
    p = argparse.ArgumentParser(prog="python -m uranium.shard.teacher", description=__doc__)
    p.add_argument("--root", type=Path, default=None, help="shared drive root (default URANIUM_SHARED_DIR)")
    p.add_argument("--out", required=True, type=Path, help="build list TSV (048 Interfaces, python -m uranium.shard.build --manifest)")
    p.add_argument("--work", required=True, type=Path, help="scan record, per game decisions and summary (resumable)")
    p.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES, help=f"folders under {RAW.as_posix()}")
    p.add_argument("--skip", nargs=2, action="append", default=[], metavar=("RUN", "WHY"),
                   help="run folder under --root left out with its recorded reason (a user decision)")
    p.add_argument("--bc-exclude", nargs=2, action="append", default=[], metavar=("RUN", "REASON"),
                   help="run folder under --root whose kept views get this BC exclusion reason (040-R30, world model only; a user decision)")
    p.add_argument("--include-run", nargs=2, action="append", default=[], metavar=("SOURCE", "RUN"),
                   help="teacher run folder under --root outside the raw folders, with plan.toml and games.jsonl (a user decision)")
    p.add_argument("--jobs", type=int, default=1, help="header reading processes")
    p.add_argument("--limit", type=int, default=None, help="read at most this many new or changed replays; outputs only when all are read")
    a = p.parse_args(argv)
    root = a.root or Path(os.environ.get("URANIUM_SHARED_DIR", ""))
    if not str(root):
        p.error("--root or URANIUM_SHARED_DIR needed")
    if a.jobs < 1:
        p.error("--jobs must be >= 1")
    try:
        summary = build_list(root, a.out, a.work, dict(a.skip), a.jobs, a.limit, tuple(a.sources), dict(a.bc_exclude), a.include_run)
    except TeacherListError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if summary is None:
        print(json.dumps({"scan": "partial", "outputs": "not written"}), flush=True)
        return 0
    print(json.dumps({k: {"kept": v["kept"], "left_out": v["left_out"]} for k, v in summary.items() if ":" not in k}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
