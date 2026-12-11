"""Build list for branch jobs (trunk and branch games) and probe games, with the trunk column and the test-only trunk lists (040-R5, R14, R20, R27, R30, 048-R13, 051-R10)."""

import argparse
import json
import os
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

from uranium import cpp, env
from uranium.replay.header import RACE_TERRAN

from . import ShardError
from .automation import current
from .hashlist import HASHES, is_sha_hex, read_hash_list, write_hash_list
from .model_games import _deduplicate, _model_slot, _raise_walk_error, _scan_file, _scan_meta, _game_id
from .build import map_excluded
from .loader import record_delay_of
from .teacher import DECISIONS, SUMMARY, TeacherListError, last_lines, run_files, scan_files, summarize, write_atomic

BRANCH_JOBS = ("eval/branch-b1-20261118", "eval/branch-b2-20261118", "eval/branch-b3-20261119", "eval/branch-b3h-20261119")
B1_JOB = "eval/branch-b1-20261118"
PROBE_JOB = "eval/understand-probe-games-20261203"
SRC = "branch"
BC_EXCLUDED = "old_model_world_only"
TEST_ONLY_GAMES = HASHES / "test_only_probe.txt"
PROBE_TRUNKS = HASHES / "test_only_probe_trunks.txt"
B1_TRUNKS = HASHES / "test_only_b1_trunks.txt"
BRANCH, TRUNK, PROBE = "branch", "trunk", "probe"
RUNNER_DEFAULT_MAX_FRAMES = 86400
PROBE_OUTCOMES = ("Finished", "Timeout")


@dataclass(frozen=True)
class Stage:
    job: str
    kind: str
    folder: Path
    plan: Path


def _stages(root: Path, job: str, probe: bool) -> list[Stage]:
    base = root / job
    if not base.is_dir():
        raise TeacherListError(f"{job}: job folder missing")
    out = []
    for plans, parent in ((base / "plans", base), (base / "trunks" / "plans", base / "trunks")):
        for plan in sorted(plans.glob("*.toml")) if plans.is_dir() else ():
            d = tomllib.loads(plan.read_text(encoding="utf-8"))
            name = d.get("name")
            if not isinstance(name, str) or not name:
                raise TeacherListError(f"{plan}: no plan name")
            kind = PROBE if probe else BRANCH if "branches" in d else TRUNK if parent != base else None
            if kind is None or (kind == BRANCH and parent != base):
                raise TeacherListError(f"{plan}: not a branch, trunk or probe plan; source rule needed")
            folder = parent / name
            if not (folder / "games.jsonl").is_file():
                raise TeacherListError(f"{folder}: stage games.jsonl missing")
            out.append(Stage(job, kind, folder, plan))
    staged = {s.folder.resolve() for s in out}
    for dirpath, dirnames, filenames in os.walk(base, onerror=_raise_walk_error):
        dirnames.sort()
        d = Path(dirpath)
        if d.name == "replays" and d.parent.resolve() not in staged and any(f.lower().endswith(".rep") for f in filenames):
            raise TeacherListError(f"{d}: replays without a plan named after the stage folder; source rule needed")
    return out


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _branch_lines(root: Path, job: str) -> dict[str, dict]:
    base = root / job
    points = {}
    for p in _jsonl(base / "points.jsonl"):
        trunk = p.get("trunk", {}).get("replay")
        if not isinstance(trunk, str) or not trunk:
            raise TeacherListError(f"{job}/points.jsonl {p.get('point')}: no trunk replay path (051-R10)")
        if type(p.get("f_t")) is not int or p["f_t"] < 2:
            raise TeacherListError(f"{job}/points.jsonl {p.get('point')}: no decision frame f_t (051-R10, 040-R5)")
        points[p["point"]] = (trunk, p["f_t"])
    out = {}
    for b in _jsonl(base / "branches.jsonl"):
        rel = b.get("game", {}).get("replay")
        if rel in out:
            raise TeacherListError(f"{job}/branches.jsonl: replay {rel} repeats")
        if b.get("point") not in points:
            raise TeacherListError(f"{job}/branches.jsonl: point {b.get('point')} not in points.jsonl (051-R10)")
        trunk, f_t = points[b["point"]]
        out[rel] = {"valid": b.get("valid") is True, "trunk_rel": trunk, "branch_frame": f_t}
    return out


def _decide(root: Path, st: Stage, files: list[tuple[str, int, int]], scans: dict, branches: dict[str, dict]) -> list[dict]:
    plan = tomllib.loads(st.plan.read_text(encoding="utf-8"))
    slot = _model_slot(plan, st.plan)
    limit = plan.get("max_frames")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise TeacherListError(f"{st.plan}: max_frames is not a positive integer (040-R21)")
    limit_why = ""
    if limit is None and st.kind != PROBE:
        raise TeacherListError(f"{st.plan}: no max_frames (040-R21)")
    if limit is None:
        limit, limit_why = RUNNER_DEFAULT_MAX_FRAMES, "; time limit = runner default max_frames of the probe run (plan has none)"
    lines = last_lines(st.folder / "games.jsonl", False)
    base = {"src": SRC, "job": st.job, "kind": st.kind, "run": st.folder.relative_to(root).as_posix(), "keep": False}
    prefix = f"p{slot}-".encode()
    items, seen = [], set()
    for rel, _, _ in files:
        gid = _game_id(rel)
        item = {**base, "game_id": gid, "rel": rel}
        items.append(item)
        scan = scans[rel]
        line = lines.get(gid)
        br = branches.get(rel) if st.kind == BRANCH else None
        if gid is None or gid in seen:
            item["why"] = "replay name is not g<game id>.rep or repeats a game id"
            continue
        seen.add(gid)
        if "why" in scan:
            item["why"] = scan["why"]
        elif map_excluded(scan["map_sha"], scan["map_name"]):
            item["why"] = "map excluded for desync (040-R16, R30)"
        elif line is None:
            raise TeacherListError(f"{rel}: no matching game record; source rule needed")
        elif line.get("outcome") not in (PROBE_OUTCOMES if st.kind == PROBE else ("Finished",)):
            raise TeacherListError(f"{rel}: replay exists for outcome {line.get('outcome')!r}; source rule needed")
        elif st.kind == BRANCH and br is None:
            raise TeacherListError(f"{rel}: branch replay without a branches.jsonl line (051-R10); source rule needed")
        elif st.kind == BRANCH and not br["valid"]:
            raise TeacherListError(f"{rel}: invalid branch with a replay (051-R10); source rule needed")
        else:
            models = [p for p in scan["players"] if bytes.fromhex(p["name"]).startswith(prefix)]
            if len(models) != 1 or models[0]["race"] != RACE_TERRAN:
                item["why"] = "no unique active Terran model view (040-R27, R30)"
                continue
            item.update(keep=True, why=f"{st.kind} game, Terran model view; world model only (040-R27, K75){limit_why}",
                        sha256=scan["sha256"], player_id=models[0]["id"], time_limit=limit, teacher="",
                        plan=st.plan.relative_to(root).as_posix(), bc_excluded=BC_EXCLUDED)
            if st.kind == BRANCH:
                item.update(trunk_rel=br["trunk_rel"], branch_frame=br["branch_frame"], record_delay=record_delay_of(line.get("protocol_version")))
            else:
                item["trunk_rel"] = rel
    for gid in sorted(set(lines) - seen):
        out = lines[gid].get("outcome")
        why = "no replay file (040-R27)"
        if out == "Finished":
            raise TeacherListError(f"{st.folder}: finished game {gid} without a replay; source rule needed")
        items.append({**base, "game_id": gid, "rel": None, "why": f"{why}, outcome {out}"})
    return items


def _trunks(items: list[dict], scans: dict) -> None:
    for x in items:
        if not x["keep"] or "trunk_rel" not in x:
            continue
        t = scans.get(x["trunk_rel"])
        if t is None or not is_sha_hex(t.get("sha256", "")):
            raise TeacherListError(f"{x['rel']}: trunk replay {x['trunk_rel']} not scanned; it must be a trunk stage replay of a listed job (048-R13)")
        x["trunk"] = t["sha256"]


def manifest_line(x: dict) -> str:
    tl = "" if x["time_limit"] is None else str(x["time_limit"])
    cols = [x["src"], x["rel"], x["sha256"], str(x["player_id"]), tl, "", x["teacher"], x["plan"],
            x.get("trunk", ""), x["bc_excluded"], str(x.get("branch_frame", ""))]
    if "record_delay" in x:
        cols.append(str(x["record_delay"]))
    return "\t".join(cols) + "\n"


def trunk_lists(items: list[dict], listed: frozenset[str]) -> tuple[list[str], list[str], list[str]]:
    kept = [x for x in items if x["keep"]]
    b1 = sorted({x["trunk"] for x in kept if x["job"] == B1_JOB})
    probe = sorted({x["trunk"] for x in kept if x["sha256"] in listed and x.get("trunk")})
    missing = sorted(listed - {x["sha256"] for x in kept})
    return b1, probe, missing


def build_list(root: Path, out: Path, work: Path, *, jobs=1, limit=None) -> dict | None:
    out.unlink(missing_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    _scan_meta(root, work)
    stages = [s for j in BRANCH_JOBS for s in _stages(root, j, False)] + _stages(root, PROBE_JOB, True)
    per_stage = [(s, run_files(root, s.folder, on_error=_raise_walk_error)) for s in stages]
    files = sorted({f for _, fs in per_stage for f in fs})
    if len(files) != sum(len(fs) for _, fs in per_stage):
        raise TeacherListError("a replay belongs to two stages")
    cpp.load()
    scans = scan_files(root, files, work, jobs, limit, scan_file=_scan_file)
    if not all(current(scans.get(f[0]), f) for f in files):
        for name in (DECISIONS, SUMMARY):
            (work / name).unlink(missing_ok=True)
        return None
    branches = {j: _branch_lines(root, j) for j in BRANCH_JOBS}
    items = []
    for st, fs in per_stage:
        items.extend(_decide(root, st, fs, scans, branches.get(st.job, {})))
    _trunks(items, scans)
    items.sort(key=lambda x: (x["job"], x["run"], x["rel"] or "", x["game_id"] if x["game_id"] is not None else -1))
    _deduplicate(items, scans)
    summary = summarize([{**x, "src": x["kind"]} for x in items])
    write_atomic(work / DECISIONS, "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in items))
    write_atomic(work / SUMMARY, json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    write_atomic(out, "".join(manifest_line(x) for x in items if x["keep"]))
    return {"items": items, "summary": summary}


def settle_lists(root: Path, items: list[dict], write: bool) -> dict:
    listed = read_hash_list(root / TEST_ONLY_GAMES)
    b1, probe, missing = trunk_lists(items, listed)
    if missing:
        raise TeacherListError(f"{len(missing)} games of {TEST_ONLY_GAMES.as_posix()} not kept, first {missing[0]} (040-R5)")
    report = {"test_only_games": len(listed)}
    for name, path, want in (("b1_trunks", B1_TRUNKS, b1), ("probe_trunks", PROBE_TRUNKS, probe)):
        p = root / path
        if p.exists():
            have = sorted(read_hash_list(p))
            report[name] = {"count": len(want), "file": "same" if have == want else f"differs ({len(have)} lines)"}
        elif write and path == B1_TRUNKS:
            write_hash_list(p, want)
            report[name] = {"count": len(want), "file": "written"}
        else:
            report[name] = {"count": len(want), "file": "missing"}
    return report


def main(argv: list[str] | None = None) -> int:
    env.load()
    p = argparse.ArgumentParser(prog="python -m uranium.shard.branch_games", description=__doc__)
    p.add_argument("--root", type=Path, default=os.environ.get("URANIUM_SHARED_DIR"), help="shared drive root")
    p.add_argument("--out", type=Path, required=True, help="build list TSV (048 Interfaces)")
    p.add_argument("--work", type=Path, required=True, help="directory for resumable scan and decisions")
    p.add_argument("--jobs", type=int, default=1, help="replay scanning processes")
    p.add_argument("--limit", type=int, help="scan at most this many new or changed replays")
    p.add_argument("--write-trunk-lists", action="store_true",
                   help=f"write {B1_TRUNKS.name} under --root if missing; {PROBE_TRUNKS.name} comes from split test-trunks after the build, both are compared when present")
    a = p.parse_args(argv)
    if a.root is None or not Path(a.root).is_dir():
        p.error("existing --root or URANIUM_SHARED_DIR required")
    if a.jobs < 1 or (a.limit is not None and a.limit < 0):
        p.error("--jobs must be positive and --limit nonnegative")
    root = Path(a.root)
    try:
        res = build_list(root, a.out, a.work, jobs=a.jobs, limit=a.limit)
        if res is None:
            print(json.dumps({"scan": "partial", "outputs": "not written"}))
            return 0
        lists = settle_lists(root, res["items"], a.write_trunk_lists)
    except (OSError, ValueError, KeyError, cpp.NativeError, ShardError, TeacherListError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    kinds = {k: {n: v[n] for n in ("kept", "left_out")} for k, v in res["summary"].items() if ":" not in k}
    print(json.dumps({"kinds": kinds, "lists": lists}))
    return 0 if all(not isinstance(v, dict) or not v["file"].startswith("differs") for v in lists.values()) else 3


if __name__ == "__main__":
    sys.exit(main())
