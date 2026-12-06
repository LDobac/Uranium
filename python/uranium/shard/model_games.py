"""Build list for archived model games: raw model sources, and with --eval the evaluation and restored DAgger games under eval/ (040-R20, R21, R27, R30 and 048)."""

import argparse
import hashlib
import json
import os
import re
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from uranium import cpp, env, replay
from uranium.replay.header import RACE_TERRAN

from . import ShardError
from .automation import current
from .build import (
    BRANCH_SOURCES, TEST_ONLY_SOURCES, GameKey, Row, content_keys_tag, game_key_from_replay, is_source, map_excluded,
    other_copies,
)
from .teacher import (
    DECISIONS, PARSE_ERRORS, RAW, SCAN, SUMMARY, TeacherListError, find_runs, last_lines,
    manifest_line, run_files, scan_files, summarize, write_atomic,
)

RAW_SOURCES = ("dagger_m2", "dagger_m2b", "distill", "distill_m2b")
DAGGER = ("dagger", "dagger_m2", "dagger_m2b")
SOURCES = (*RAW_SOURCES, "dagger", "self")
HISTORICAL_TEACHERS = {
    "r1": ("terran_react", 11520), "r2": ("terran_react", 11520), "r3": ("terran_react", 11520),
    "t1": ("terran_tp", 14400), "t2": ("terran_tp", 14400), "t2z": ("terran_react", 14400),
}
ARCHIVE = Path("archive/cp1-bc-followup.manifest.json")
ARCHIVE_RUNS = ("dagger-r1-20261107", "dagger-r2-20261108")
EVAL = Path("eval")
STAGE_BASE = 100_000
ATTEMPT_BASE = 10_000_000
EXECUTOR_MAX_FRAMES = 86400
DEFAULT_LIMIT = "plan has no max_frames: executor default 86400 (plan.rs d_max_frames, coordinator 12-06)"
ABORTED = "outcome Aborted: game stopped by a crash, replay incomplete (040-R30, coordinator 12-06)"
TIMEOUT = "outcome Timeout (wall clock): replay kept (coordinator 12-06)"
BC_EXCLUDED = "old_model_world_only"
SCAN_VERSION = 2
GAME_ID_CONFLICT = "game ID maps to distinct or unverifiable replays (040-R20, R27)"


@dataclass(frozen=True)
class Run:
    src: str
    folder: Path
    plan: Path
    games: Path | None
    job_games: Path | None = None
    eval: bool = False


def _scan_file(job: tuple[str, str, int, int]) -> dict:
    root, rel, size, mtime = job
    path = Path(root) / rel
    data = path.read_bytes()
    st = path.stat()
    if len(data) != size or st.st_size != size or st.st_mtime_ns != mtime:
        raise TeacherListError(f"{rel}: replay changed during scan; retry")
    item = {"rel": rel, "size": size, "mtime_ns": mtime, "sha256": hashlib.sha256(data).hexdigest()}
    try:
        rep = replay.parse(data)
    except PARSE_ERRORS:
        return {**item, "why": "unreadable replay (040-R30)"}
    key = game_key_from_replay(rep)
    item["key"] = [key.ident, key.cmd_len, key.cmd_sha]
    active = [p for p, _ in rep.active_players()]
    if len(active) != 2:
        return {**item, "why": "not 1v1 with two active players (040-R30)"}
    if max(rep.header.map_width, rep.header.map_height) > 128:
        return {**item, "why": "map axis > 128 tiles (040-R30, 030-R6)"}
    return {**item, "map_name": rep.header.map_name,
            "map_sha": hashlib.sha256(rep.map).hexdigest(),
            "players": [{"id": p.id, "race": p.race, "name": p.name.hex()} for p in active]}


def _scan_meta(root: Path, work: Path) -> None:
    path = work / "scan_meta.json"
    want = {"root": str(root.resolve()), "version": SCAN_VERSION, "content_keys_tag": content_keys_tag()}
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != want:
            raise TeacherListError("scan root, format, or game identity definition/parser changed: use a new --work folder (040-R20)")
    elif (work / SCAN).exists():
        raise TeacherListError("scan metadata missing: use a new --work folder")
    else:
        write_atomic(path, json.dumps(want, sort_keys=True) + "\n")


def _relative_path(root: Path, value: str) -> Path:
    base = root.resolve()
    path = (root / value).resolve()
    if Path(value).is_absolute() or not path.is_relative_to(base):
        raise TeacherListError(f"expected path under --root: {value}")
    return root / path.relative_to(base)


def _runs(root: Path, extra) -> tuple[list[Run], list[str]]:
    folders, loose = find_runs(root, RAW_SOURCES, on_error=_raise_walk_error)
    runs = [Run(p.relative_to(root / RAW).parts[0], p, p / "plan.toml", p / "games.jsonl") for p in folders]
    for src, folder, plan, games in extra:
        if src not in SOURCES:
            raise TeacherListError(f"unknown model source: {src}")
        run = Run(src, *(_relative_path(root, x) for x in (folder, plan, games)))
        if not run.folder.is_dir() or not run.plan.is_file() or not run.games.is_file():
            raise TeacherListError(f"explicit run, plan or games log missing: {folder}, {plan}, {games}")
        resolved = run.folder.resolve()
        for known in runs:
            other = known.folder.resolve()
            if resolved.is_relative_to(other) or other.is_relative_to(resolved):
                raise TeacherListError(f"overlapping run folders: {folder}")
        runs.append(run)
    return sorted(runs, key=lambda r: (r.src, r.folder.relative_to(root).as_posix())), loose


def _eval_plan(root: Path, run: Path) -> Path:
    if (run / "plan.toml").is_file():
        return run / "plan.toml"
    top = root / EVAL
    for folder in run.parents:
        if not folder.is_relative_to(top):
            break
        found = [p for p in sorted((folder / "plans").glob("*.toml"))
                 if tomllib.loads(p.read_text(encoding="utf-8")).get("name") == run.name]
        if len(found) > 1:
            raise TeacherListError(f"{run.relative_to(root).as_posix()}: several plans named {run.name!r}")
        if found:
            return found[0]
    raise TeacherListError(f"{run.relative_to(root).as_posix()}: no plan named {run.name!r}; source rule needed")


def _eval_games(root: Path, run: Path) -> tuple[Path | None, Path | None]:
    if (run / "games.jsonl").is_file():
        return run / "games.jsonl", None
    for folder in run.parents:
        if not folder.is_relative_to(root / EVAL):
            break
        if (folder / "games").is_dir():
            return None, folder / "games"
    raise TeacherListError(f"{run.relative_to(root).as_posix()}: no games log; source rule needed")


def _eval_runs(root: Path, skip: dict[str, str]) -> tuple[list[Run], list[dict]]:
    runs, skipped, used = [], [], set()
    top = root / EVAL
    for dirpath, dirnames, filenames in top.walk(on_error=_raise_walk_error):
        dirnames.sort()
        reps = sorted(f for f in filenames if f.lower().endswith(".rep"))
        if not reps:
            continue
        rel = dirpath.relative_to(root).as_posix()
        if dirpath.name != "replays":
            raise TeacherListError(f"{rel}: replays outside a <run>/replays folder; source rule needed")
        run = dirpath.parent
        run_rel = run.relative_to(root).as_posix()
        hit = [k for k in skip if run_rel == k or run_rel.startswith(k + "/")]
        if hit:
            used.update(hit)
            src = "self"
            skipped += [{"src": src, "run": run_rel, "rel": f"{rel}/{f}", "game_id": _game_id(f), "keep": False,
                         "why": f"run left out: {skip[min(hit)]}"} for f in reps]
            continue
        src = "dagger" if any(run_rel.startswith(f"{EVAL.as_posix()}/{a}/") for a in ARCHIVE_RUNS) else "self"
        runs.append(Run(src, run, _eval_plan(root, run), *_eval_games(root, run), eval=True))
    unknown = sorted(set(skip) - used)
    if unknown:
        raise TeacherListError(f"--eval-skip names no run folder: {unknown}")
    return runs, skipped


def _job_lines(games: Path, stage: str) -> dict[int, dict]:
    best: dict[int, tuple[int, dict]] = {}
    for path in sorted(games.glob("*.jsonl")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except ValueError:
                raise TeacherListError(f"{path}:{n}: not JSON") from None
            if not isinstance(d, dict) or type(d.get("game_id")) is not int or not isinstance(d.get("stage"), str):
                raise TeacherListError(f"{path}:{n}: no integer game_id or stage")
            if d["stage"] != stage:
                continue
            attempt, plan_id = d["game_id"] // ATTEMPT_BASE, d["game_id"] % STAGE_BASE
            old = best.get(plan_id)
            if old is not None and old[0] == attempt and old[1] != d:
                raise TeacherListError(f"{path}:{n}: game {plan_id} attempt {attempt} has two different records")
            if old is None or attempt >= old[0]:
                best[plan_id] = (attempt, {**d, "hostd_id": d["game_id"], "game_id": plan_id})
    return {g: d for g, (_, d) in best.items()}


def _model_slot(plan: dict, path: Path) -> int:
    matchups = plan.get("matchup", [])
    slots = [{slot for slot in (0, 1) if m.get(f"p{slot}", {}).get("kind") == "model"} for m in matchups]
    if slots and len(slots[0]) == 1 and all(s == slots[0] for s in slots):
        return next(iter(slots[0]))
    raise TeacherListError(f"{path}: recorded rule needed for matchups without one consistent model slot")


def _labels(run: Run, plan: dict) -> tuple[str, int | None, str]:
    name = plan.get("name", "")
    if run.src in DAGGER:
        prefix = {"dagger": "dagger", "dagger_m2": "dagger(?:-m2)?", "dagger_m2b": "dagger-m2b"}[run.src]
        match = re.fullmatch(prefix + r"-(r[123]|t1|t2(?:-z)?)", name)
        round_name = match[1].replace("-", "") if match else ""
        if round_name not in HISTORICAL_TEACHERS:
            raise TeacherListError(f"{run.plan}: no recorded teacher rule for {name!r}")
        teacher, cutoff = HISTORICAL_TEACHERS[round_name]
        return teacher, cutoff, ""
    if run.src == "self":
        return "", None, ""
    if run.src == "distill" and re.fullmatch(r"distill-m2-(d1(?:-x1)?|d2)", name):
        return "", None, "m2-s2e2"
    if run.src == "distill_m2b" and re.fullmatch(r"distill-m2b-d1(?:-x1)?", name):
        return "", None, "m2b-s2e2"
    raise TeacherListError(f"{run.plan}: no recorded historical policy for {name!r}")


def _game_id(rel: str) -> int | None:
    match = re.fullmatch(r"g([0-9]+)(?:-s[0-9]+-p[01])?", Path(rel).stem)
    return int(match[1]) if match else None


def _game_id_conflicts(file_ids: dict[str, int | None], scans: dict) -> dict[int, list[str]]:
    by_id: dict[int, list[str]] = defaultdict(list)
    for rel, gid in file_ids.items():
        if gid is not None:
            by_id[gid].append(rel)
    conflicts = {}
    for gid, paths in by_id.items():
        if len(paths) < 2:
            continue
        entries = [scans[rel] for rel in paths]
        if len({e["sha256"] for e in entries}) == 1:
            continue
        key = entries[0].get("key")
        if key is None or any(e.get("key") != key for e in entries[1:]):
            conflicts[gid] = sorted(paths)
    return conflicts


def _decide_run(root: Path, run: Run, files: list[tuple[str, int, int]], scans: dict) -> list[dict]:
    plan = tomllib.loads(run.plan.read_text(encoding="utf-8"))
    model_slot = _model_slot(plan, run.plan)
    time_limit = plan.get("max_frames")
    notes = {}
    if run.eval and "max_frames" not in plan:
        time_limit, notes["time_limit_source"] = EXECUTOR_MAX_FRAMES, DEFAULT_LIMIT
    if type(time_limit) is not int or time_limit <= 0:
        raise TeacherListError(f"{run.plan}: no positive integer max_frames (040-R21)")
    teacher, cutoff, policy = _labels(run, plan)
    lines = last_lines(run.games, False) if run.games is not None else _job_lines(run.job_games, run.folder.name)
    crash_path = run.folder / "excluded_opponent_crash.json"
    crashes = set(json.loads(crash_path.read_text(encoding="utf-8"))["crash_games"]) if crash_path.is_file() else set()
    base = {"src": run.src, "run": run.folder.relative_to(root).as_posix(), "keep": False}
    crash_reason = "recorded opponent crash; replay incomplete (040-R30)"
    prefix = f"p{model_slot}-".encode()
    file_ids = {rel: _game_id(rel) for rel, _, _ in files}
    conflicts = _game_id_conflicts(file_ids, scans)
    items = []
    for rel, gid in file_ids.items():
        line = lines.get(gid)
        item = {**base, "game_id": gid, "rel": rel}
        scan = scans[rel]
        if gid in conflicts:
            item.update(why=GAME_ID_CONFLICT, conflicting_replays=conflicts[gid])
        elif gid in crashes:
            item["why"] = crash_reason
        elif "why" in scan:
            item["why"] = scan["why"]
        elif map_excluded(scan["map_sha"], scan["map_name"]):
            item["why"] = "map excluded for desync (040-R16, R30)"
        elif line is None:
            raise TeacherListError(f"{rel}: no matching game record; source rule needed")
        elif run.eval and line.get("outcome") == "Aborted":
            item["why"] = ABORTED
        elif line.get("outcome") != "Finished" and not (run.eval and line.get("outcome") == "Timeout"):
            raise TeacherListError(f"{rel}: replay exists for outcome {line.get('outcome')!r}; source rule needed")
        else:
            models = [p for p in scan["players"] if bytes.fromhex(p["name"]).startswith(prefix)]
            if len(models) != 1 or models[0]["race"] != RACE_TERRAN:
                item["why"] = "no unique active Terran model view (040-R27, R30)"
            else:
                if line.get("outcome") == "Timeout":
                    item["outcome_note"] = TIMEOUT
                item.update(notes)
                item.update(keep=True, why="Terran model view; world model only (040-R27)",
                            sha256=scan["sha256"], player_id=models[0]["id"], time_limit=time_limit,
                            teacher=teacher, historical_bc_cutoff=cutoff, historical_label_policy=policy,
                            plan=run.plan.relative_to(root).as_posix(), bc_excluded=BC_EXCLUDED)
        items.append(item)
    for gid in sorted((set(lines) | crashes) - set(file_ids.values())):
        why = "recorded opponent crash; no replay file (040-R30)" if gid in crashes else "no replay file (040-R27)"
        items.append({**base, "game_id": gid, "rel": None, "why": why})
    return items


def _deduplicate(items: list[dict], scans: dict) -> None:
    rows = [x for x in items if x["keep"]]
    keys = {x["sha256"]: GameKey(*scans[x["rel"]]["key"]) for x in rows}
    for i, why in other_copies([Row.parse(manifest_line(x)) for x in rows], keys).items():
        rows[i].update(keep=False, why=why)
    first = {}
    for x in rows:
        if not x["keep"]:
            continue
        kept = first.setdefault(x["sha256"], x["rel"])
        if kept != x["rel"]:
            x.update(keep=False, why=f"same replay sha256 (040-R20): kept {kept}")


def _known_rows(root: Path, known) -> tuple[list[tuple[str, Row]], list[tuple[str, int, int]]]:
    rows, files = [], set()
    for path in known:
        name = Path(path).name
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = Row.parse(line)
                rows.append((name, row))
                st = (root / row.rel).stat()
                files.add((row.rel, st.st_size, st.st_mtime_ns))
    return rows, sorted(files)


def _drop_known(items: list[dict], scans: dict, known: list[tuple[str, Row]]) -> None:
    by_sha, by_key = {}, {}
    for name, row in known:
        key = scans[row.rel].get("key")
        entry = (-(key[1] if key else 0), row.src, row.sha256.lower(), name)
        by_sha.setdefault(row.sha256.lower(), []).append(entry)
        if key is not None:
            by_key.setdefault((key[0], key[2]), []).append(entry)
    for x in items:
        if not x["keep"]:
            continue
        key = scans[x["rel"]].get("key")
        others = by_sha.get(x["sha256"], []) + (by_key.get((key[0], key[2]), []) if key is not None else [])
        if not others:
            continue
        mine = (-(key[1] if key else 0), x["src"], x["sha256"], "")
        first = min(others)
        tag = f"{first[1]} in {first[3]}"
        if first < mine:
            if first[2] == x["sha256"]:
                x.update(keep=False, why=f"same replay already listed (040-R20): {tag}")
            else:
                x.update(keep=False, why=f"duplicate game content already listed (040-R20): same game as {first[2]}, {tag}")
        elif any(is_source(o[1], TEST_ONLY_SOURCES + BRANCH_SOURCES) for o in others):
            raise TeacherListError(f"{x['rel']}: same game as test-only or branch list {tag}; settle which copy to keep first (040-R20)")
        else:
            x["same_game_in_list"] = f"{tag}: this copy is kept by the 040-R20 order, the build leaves out the other"


def build_list(root: Path, out: Path, work: Path, *, extra=(), jobs=1, limit=None, eval_games=False, eval_skip=None,
               known=()) -> dict | None:
    out.unlink(missing_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    _scan_meta(root, work)
    runs, loose = _runs(root, extra)
    skipped = []
    if eval_games:
        more, skipped = _eval_runs(root, eval_skip or {})
        taken = [r.folder.resolve() for r in runs]
        for r in more:
            if any(r.folder.resolve().is_relative_to(t) or t.is_relative_to(r.folder.resolve()) for t in taken):
                raise TeacherListError(f"overlapping run folders: {r.folder.relative_to(root).as_posix()}")
        runs = sorted(runs + more, key=lambda r: (r.src, r.folder.relative_to(root).as_posix()))
    elif eval_skip:
        raise TeacherListError("--eval-skip needs --eval")
    replays = [(r, run_files(root, r.folder, on_error=_raise_walk_error)) for r in runs]
    known_rows, known_files = _known_rows(root, known)
    files = sorted({f for _, rs in replays for f in rs} | set(known_files))
    cpp.load()
    scans = scan_files(root, files, work, jobs, limit, scan_file=_scan_file)
    if not all(current(scans.get(f[0]), f) for f in files):
        for name in (DECISIONS, SUMMARY):
            (work / name).unlink(missing_ok=True)
        return None
    included = {f[0] for f in files}
    items = [{"src": (root / rel).relative_to(root / RAW).parts[0], "rel": rel, "run": None, "game_id": _game_id(rel),
              "keep": False, "why": "replay outside a run folder; model view and source unverified (040-R27)"}
             for rel in loose if rel not in included]
    items.extend(skipped)
    for run, files_in_run in replays:
        items.extend(_decide_run(root, run, files_in_run, scans))
    items.sort(key=lambda x: (x["src"], x["rel"] or "", x["run"] or "", x["game_id"] or -1))
    _deduplicate(items, scans)
    _drop_known(items, scans, known_rows)
    summary = summarize(items)
    write_atomic(work / DECISIONS, "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in items))
    write_atomic(work / SUMMARY, json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    conflict = next((x for x in items if "conflicting_replays" in x), None)
    if conflict is not None:
        raise TeacherListError(f"{conflict['run']} game {conflict['game_id']}: {GAME_ID_CONFLICT}; see {work / DECISIONS}")
    write_atomic(out, "".join(manifest_line(x) for x in items if x["keep"]))
    return summary


def pending_counts(root: Path) -> dict:
    archive = {name: 0 for name in ARCHIVE_RUNS}
    files = json.loads((root / ARCHIVE).read_text(encoding="utf-8"))["files"]
    for item in files:
        path = PurePosixPath(item["path"])
        if len(path.parts) > 2 and path.parts[0] == "eval" and path.parts[1] in archive and path.suffix.lower() == ".rep":
            archive[path.parts[1]] += 1
    counts: dict[str, int] = {}
    eval_root = root / "eval"
    for folder, _, names in eval_root.walk(on_error=_raise_walk_error):
        count = sum(name.lower().endswith(".rep") for name in names)
        if count:
            parts = folder.relative_to(eval_root).parts
            group = parts[0] if parts else "(root)"
            counts[group] = counts.get(group, 0) + count
    return {"archive": archive, "eval": counts, "eval_total": sum(counts.values())}


def _raise_walk_error(error: OSError) -> None:
    raise error


def main(argv: list[str] | None = None) -> int:
    env.load()
    p = argparse.ArgumentParser(prog="python -m uranium.shard.model_games", description=__doc__)
    p.add_argument("--root", type=Path, default=os.environ.get("URANIUM_SHARED_DIR"), help="shared drive root")
    p.add_argument("--out", type=Path, help="build list TSV (048 Interfaces)")
    p.add_argument("--work", type=Path, required=True, help="directory for resumable scan and decisions")
    p.add_argument("--jobs", type=int, default=1, help="replay scanning processes")
    p.add_argument("--limit", type=int, help="scan at most this many new or changed replays")
    p.add_argument("--inventory", action="store_true", help="count pending archive and eval files without selecting them")
    p.add_argument("--eval", action="store_true", help="also select the model games of every run under eval/ (user decision 12-06)")
    p.add_argument("--eval-skip", nargs=2, action="append", default=[], metavar=("FOLDER", "WHY"),
                   help="eval folder under --root whose runs are left out with this reason")
    p.add_argument("--known", type=Path, action="append", default=[],
                   help="build list of another source; games already in it are left out (040-R20)")
    p.add_argument("--include-run", nargs=4, action="append", default=[], metavar=("SOURCE", "RUN", "PLAN", "GAMES"),
                   help="approved extra run with paths under --root")
    a = p.parse_args(argv)
    if a.root is None or not a.root.is_dir():
        p.error("existing --root or URANIUM_SHARED_DIR required")
    if a.jobs < 1 or (a.limit is not None and a.limit < 0):
        p.error("--jobs must be positive and --limit nonnegative")
    if a.inventory and (a.out is not None or a.include_run or a.eval or a.known):
        p.error("--inventory only counts files")
    if not a.inventory and a.out is None:
        p.error("--out required when selecting games")
    try:
        if a.inventory:
            summary = pending_counts(a.root)
            write_atomic(a.work / "pending_counts.json", json.dumps(summary, indent=1, sort_keys=True) + "\n")
            print(json.dumps({"archive": summary["archive"], "eval_total": summary["eval_total"]}))
            return 0
        summary = build_list(a.root, a.out, a.work, extra=a.include_run, jobs=a.jobs, limit=a.limit, eval_games=a.eval,
                             eval_skip=dict(a.eval_skip), known=a.known)
    except (OSError, ValueError, KeyError, cpp.NativeError, ShardError, TeacherListError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if summary is None:
        print(json.dumps({"scan": "partial", "outputs": "not written"}))
    else:
        print(json.dumps({k: {n: v[n] for n in ("kept", "left_out")} for k, v in summary.items() if ":" not in k}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
