"""Lineage measurement protocol (docs/guide/measurement_protocol.md)"""

from __future__ import annotations

import argparse
import datetime
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from uranium.measure import eval_common as ec
from uranium.measure import tables
from uranium.measure.lineage import BOT_HOST_GAMES, HOST_GAMES, RECORD, Refused, identify, load_lineage, model_sides, read_record, render
from uranium.runner.plan import PlanError, parse_plan
from uranium.storage.keep import run_name

ROOT = ec.ROOT
BOTS = ROOT / "config" / "protocol" / "t1_bots.toml"
HOSTS = ROOT / "tools" / "eval" / "hosts.toml"
WEIGHTS = "model.safetensors"
PROTOCOL_PATHS = ("python/uranium/measure", "tools/eval", "config/plans/protocol", "config/protocol")
PLATFORMS = ("windows", "linux")


def point(lin: dict, pid: str) -> dict:
    for p in lin["point"]:
        if p["id"] == pid:
            return p
    raise Refused(f"no lineage point {pid!r} (config/protocol/lineage.toml: {', '.join(p['id'] for p in lin['point'])})")


def metric_plans(lin: dict, pt: dict, metric: str) -> list[str]:
    m = lin["metric"][metric]
    plans = m.get("plans", {})
    if isinstance(plans, dict):
        plans = plans.get(pt["family"])
        if plans is None:
            raise Refused(f"metric {metric} has no plan for family {pt['family']} (lineage.toml)")
    for p in plans:
        if pt["family"] not in lin["plan"][p]["families"]:
            raise Refused(f"plan {p} is not pinned for family {pt['family']}")
    return list(plans)


def check_metric(lin: dict, pt: dict, metric: str) -> dict:
    if metric not in lin["metric"]:
        raise Refused(f"no metric {metric!r} (lineage.toml)")
    if metric not in pt["metrics"] + pt.get("optional", []):
        raise Refused(f"metric {metric} is not in the menu of point {pt['id']}")
    m = lin["metric"][metric]
    if m["kind"] == "placeholder":
        raise Refused(f"metric {metric} is a placeholder ({m['note']})")
    return m


def check_lineage_point(lin: dict, lineage: str, pt: dict) -> None:
    only = pt.get("lineages")
    if only and lineage not in only:
        raise Refused(f"point {pt['id']} is a point of lineage {', '.join(only)} only (lineage.toml lineages)")
    pts = lin["lineage"][lineage].get("points")
    if pts is not None and pt["id"] not in pts:
        raise Refused(f"lineage {lineage} has the points {', '.join(pts)} only (lineage.toml points)")


def check_new_measurement(lin: dict, lineage: str, metric: str, pt: dict) -> None:
    if lineage not in lin["lineage"]:
        raise Refused(f"no lineage {lineage!r}")
    check_lineage_point(lin, lineage, pt)
    no_counterpart(lineage, pt)
    why = lin["metric"].get(metric, {}).get("not_measured", {}).get(lineage)
    if why:
        raise Refused(f"{metric} of lineage {lineage}: {why}")
    allowed = lin["lineage"][lineage].get("new_metrics")
    if allowed is None:
        return
    allowed = list(allowed) + pt.get(f"{lineage}_supplement", [])
    if metric not in allowed:
        have = f" (it has {metric}: `protocol.py tables`)" if metric in pt.get(f"{lineage}_outputs", {}) else ""
        raise Refused(f"lineage {lineage} is measured already: no new {metric} measurement at point {pt['id']}{have}; "
                      f"allowed there: {', '.join(allowed)}")


def run_of(checkpoint: str) -> str:
    parts = [s for s in checkpoint.replace("\\", "/").split("/") if s]
    i = next((k for k, s in enumerate(parts) if s.startswith("ckpt-")), len(parts) - 1)
    return run_name(tuple(parts[:i + 1]))


def no_counterpart(lineage: str, pt: dict) -> None:
    if lineage == "ck1" and not pt.get("ck1_checkpoint"):
        raise Refused(f"point {pt['id']} has no Checkpoint 1 counterpart (050-R9 point table): not a point of lineage ck1")


def check_checkpoint(lin: dict, lineage: str, pt: dict, checkpoint: str) -> None:
    if lineage not in lin["lineage"]:
        raise Refused(f"no lineage {lineage!r}")
    check_lineage_point(lin, lineage, pt)
    if lineage == "ck1":
        no_counterpart(lineage, pt)
        if checkpoint.replace("\\", "/").rstrip("/") != pt["ck1_checkpoint"] and checkpoint_sha256(checkpoint) != checkpoint_sha256(pt["ck1_checkpoint"]):
            raise Refused(f"point {pt['id']} of the Checkpoint 1 lineage is {pt['ck1_checkpoint']}, not {checkpoint}")
        return
    prefix = lin["lineage"][lineage]["run_prefix"]
    run = run_of(checkpoint)
    if not run.startswith(prefix):
        raise Refused(f"lineage {lineage} runs start with {prefix!r}; {checkpoint} is run {run!r}")
    pat = pt.get("run_pattern")
    if pat and not re.fullmatch(pat, run[len(prefix):]):
        raise Refused(f"point {pt['id']} takes runs {prefix}<{pat}> (lineage.toml run_pattern); {checkpoint} is run {run!r}")


def checkpoint_dir(checkpoint: str) -> Path:
    p = Path(checkpoint)
    if p.is_absolute():
        return p
    ec.load_env()
    shared = os.environ.get("URANIUM_SHARED_DIR")
    if not shared:
        raise Refused("URANIUM_SHARED_DIR is not set (.env, 001-R9)")
    return Path(shared) / p


@functools.lru_cache(maxsize=None)
def checkpoint_sha256(checkpoint: str) -> str:
    f = checkpoint_dir(checkpoint) / WEIGHTS
    if not f.is_file():
        raise Refused(f"no {f}")
    h = hashlib.sha256()
    with f.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True)


def git_state() -> dict:
    try:
        head = _git("rev-parse", "HEAD")
    except OSError as e:
        raise Refused(f"git is not available: {e}")
    if head.returncode != 0:
        raise Refused(f"{ROOT} is not a git checkout (git rev-parse HEAD: {head.stderr.decode(errors='replace').strip()})")
    st = _git("status", "--porcelain", "--untracked-files=all", "--", *PROTOCOL_PATHS)
    diff = _git("diff", "HEAD", "--", *PROTOCOL_PATHS)
    if st.returncode != 0 or diff.returncode != 0:
        raise Refused("git status / diff of the protocol files failed")
    lines = [l for l in st.stdout.decode().splitlines() if l.strip()]
    paths = sorted(l[3:] for l in lines)
    h = hashlib.sha256(diff.stdout)
    for l in sorted(lines):
        if l.startswith("??"):
            f = ROOT / l[3:]
            h.update(l[3:].encode() + b"\0" + (f.read_bytes() if f.is_file() else b""))
    return {"commit": head.stdout.decode().strip(), "protocol_files_dirty": bool(paths), "dirty_paths": paths,
            "dirty_diff_sha256": h.hexdigest() if paths else None}


def load_hosts(path: Path) -> list[dict]:
    if not path.is_file():
        raise Refused(f"no host list {path} (copy tools/eval/hosts.example.toml, git-ignored, 001-R10)")
    hosts = tomllib.loads(path.read_text(encoding="utf-8-sig")).get("host", [])
    if not hosts:
        raise Refused(f"{path}: no [[host]]")
    return hosts


def job_hosts_toml(hosts: list[dict]) -> str:
    out = []
    for h in hosts:
        out.append(f'[[host]]\naddr = "{h["addr"]}"\n' + (f"max_games = {h['max_games']}\n" if "max_games" in h else ""))
    return "\n".join(out)


def check_t1_platform(pt: dict, hosts: list[dict]) -> list[str]:
    allowed = pt.get("t1_platforms")
    if not allowed:
        raise Refused(f"point {pt['id']} has no Checkpoint 1 T1 counterpart platform (lineage.toml t1_platforms)")
    bad = [f"{h['addr']} ({h.get('platform', 'no platform')})" for h in hosts if h.get("platform") not in allowed]
    if bad:
        raise Refused(f"T1 of point {pt['id']} runs on {', '.join(allowed)} hosts only; host list has " + ", ".join(bad))
    return sorted({h["platform"] for h in hosts})


def local_bot_hashes(bots: list[str]) -> dict[str, str]:
    ec.load_env()
    d = Path(os.environ.get("URANIUM_OSS_BOTS_DIR") or ROOT / "build" / "oss_bots")
    out = {}
    for b in bots:
        for name in ("module.dll", "module.so"):
            f = d / b / name
            if f.is_file():
                out[b] = ec.file_sha256(f)
                break
    return out


def remote_bot_hashes(ssh: str, bots_dir: str, bots: list[str]) -> dict[str, str]:
    cmd = "; ".join(f'f="{bots_dir}/{b}/module.so"; [ -f "$f" ] && echo "{b} $(sha256sum < "$f" | cut -c1-64)"' for b in bots)
    p = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh, cmd], capture_output=True, text=True, timeout=120)
    out = {}
    for line in p.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[parts[0]] = parts[1]
    return out


def check_bots(hosts: list[dict], bots: list[str], given: Path | None = None) -> dict:
    accepted = tomllib.loads(BOTS.read_text(encoding="utf-8"))["bot"]
    seen: dict[str, dict[str, str]] = {}
    problems = []
    if given is not None:
        for line in given.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if len(parts) == 3 and not line.startswith("#"):
                seen.setdefault(parts[0], {})[parts[1]] = parts[2]
    for h in hosts:
        if h["addr"] in seen:
            continue
        if h.get("local"):
            seen[h["addr"]] = local_bot_hashes(bots)
        elif h.get("ssh"):
            if not h.get("oss_bots_dir"):
                problems.append(f"{h['addr']}: ssh host without oss_bots_dir (its URANIUM_OSS_BOTS_DIR) in the host list")
                continue
            seen[h["addr"]] = remote_bot_hashes(h["ssh"], h["oss_bots_dir"], bots)
    for h in hosts:
        got = seen.get(h["addr"])
        if got is None:
            if not any(p.startswith(h["addr"] + ":") for p in problems):
                problems.append(f"{h['addr']}: no way to read its bot hashes (local / ssh + oss_bots_dir in the host list, or --bot-hashes)")
            continue
        for b in bots:
            if b not in got:
                problems.append(f"{h['addr']}: {b} missing")
            elif got[b] not in accepted.get(b, {}).get("sha256", []):
                problems.append(f"{h['addr']}: {b} {got[b][:12]} is not an accepted NDEBUG build (config/protocol/t1_bots.toml)")
    if problems:
        raise Refused("bot builds:\n  " + "\n  ".join(problems))
    return {h["addr"]: seen[h["addr"]] for h in hosts}


def oss_bots(plans: list[dict]) -> list[str]:
    return sorted({m["p1"]["name"] for p in plans for m in p["matchup"] if m["p1"]["kind"] == "oss"})


def job_names(job: str, groups: dict[bool, list]) -> dict[bool, str]:
    if len(groups) == 1:
        return {zlf: job for zlf in groups}
    base = {zlf: job + "-" + "-".join(dict.fromkeys(m for m, _, _ in items)) for zlf, items in groups.items()}
    out = {zlf: n + ("-lf0" if zlf else "-real") if list(base.values()).count(n) > 1 else n for zlf, n in base.items()}
    assert len(set(out.values())) == len(out), out
    return out


def cmd_job(a) -> None:
    lin = load_lineage()
    pt = point(lin, a.point)
    metrics = [m.strip() for m in a.metrics.split(",") if m.strip()]
    stages: list[tuple[str, str]] = []
    for m in metrics:
        check_new_measurement(lin, a.lineage, m, pt)
        spec = check_metric(lin, pt, m)
        if spec["kind"] == "games_table":
            raise Refused(f"metric {m} is a table of the point's game jobs (052-R8: tools/eval/tables.py / `protocol.py tables`), not a job")
        if spec["kind"] != "games":
            raise Refused(f"metric {m} is not a game metric")
        stages += [(m, p) for p in metric_plans(lin, pt, m)]
    check_checkpoint(lin, a.lineage, pt, a.checkpoint)
    git = git_state()
    if git["protocol_files_dirty"] and not a.allow_dirty:
        raise Refused("uncommitted protocol files (" + ", ".join(git["dirty_paths"]) + "); --allow-dirty records them in protocol.json")
    sha = checkpoint_sha256(a.checkpoint)
    label = a.label or run_of(a.checkpoint)
    groups: dict[bool, list[tuple[str, str, str]]] = {}
    for m, p in stages:
        text = render(lin, p, a.checkpoint.replace("\\", "/"), f"{label}-{p.replace('_', '-')}")
        groups.setdefault(False, []).append((m, p, text))
    hosts = load_hosts(Path(a.hosts))
    has_t1 = any(lin["plan"][p]["kind"] == "t1" for _, p in stages)
    platforms = check_t1_platform(pt, hosts) if has_t1 else None
    plans = [tomllib.loads(t) for g in groups.values() for _, _, t in g]
    bots = oss_bots(plans)
    bot_hashes = check_bots(hosts, bots, Path(a.bot_hashes) if a.bot_hashes else None) if bots else {}
    out_root = Path(a.out_root) if a.out_root else ec.shared_dir() / "eval"
    names = job_names(a.job, groups)
    for zlf, items in groups.items():
        d = out_root / names[zlf]
        if a.dry_run:
            print(f"[dry run] {d}: " + ", ".join(p for _, p, _ in items))
            continue
        (d / "plans").mkdir(parents=True, exist_ok=False)
        gbots = oss_bots([tomllib.loads(t) for _, _, t in items])
        g_t1 = any(lin["plan"][p]["kind"] == "t1" for _, p, _ in items)
        rec_plans = []
        stage_files = []
        for i, (m, p, text) in enumerate(items, start=1):
            f = d / "plans" / f"{i:02d}-{p}.toml"
            f.write_bytes(text.encode("utf-8"))
            stage_files.append(f"plans/{f.name}")
            rec_plans.append({"metric": m, "plan": p, "file": f"plans/{f.name}", "content_sha256": ec.file_sha256(f),
                              "conditions_sha256": lin["plan"][p]["conditions_sha256"], "template": lin["plan"][p]["template"]})
        (d / "job.toml").write_text("stages = [" + ", ".join(f'"{s}"' for s in stage_files) + ']\nhosts = "hosts.toml"\n', encoding="utf-8")
        (d / "hosts.toml").write_text(job_hosts_toml(hosts), encoding="utf-8")
        rec = {
            "protocol": "config/protocol/lineage.toml (050-R9)", "lineage": a.lineage, "point": pt["id"], "family": pt["family"],
            "checkpoint": a.checkpoint, "checkpoint_sha256": sha, "checkpoint_id": f"{Path(a.checkpoint).name}@{sha[:12]}",
            "git": git, "plans": rec_plans,
            "hosts": [{"addr": h["addr"], "platform": h.get("platform")} for h in hosts],
            "t1_platforms": platforms if g_t1 else None,
            "bot_hashes": {h: {b: v for b, v in hs.items() if b in gbots} for h, hs in bot_hashes.items()} if gbots else {},
            "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        (d / RECORD).write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print("wrote", d)


def gate_spec(lin: dict, plan_id: str) -> dict:
    spec = lin["plan"].get(plan_id)
    if spec is None or not spec.get("gate"):
        raise Refused(f"{plan_id} is not a gate plan (lineage.toml gate = true)")
    return spec


def same_binaries(bot_hashes: dict[str, dict[str, str]], bots: list[str]) -> list[str]:
    out = []
    for b in bots:
        got = {hs.get(b) for hs in bot_hashes.values()}
        if len(got) != 1:
            out.append(f"{b}: hosts run different builds {sorted(str(x)[:12] for x in got)} (050-R9: one binary copied to every host)")
    return out


def cmd_gate_job(a) -> None:
    lin = load_lineage()
    spec = gate_spec(lin, a.plan)
    host_games = spec.get(HOST_GAMES)
    limits = spec.get(BOT_HOST_GAMES, {})
    if not isinstance(limits, dict) or any(type(n) is not int or n < 1 for n in limits.values()):
        raise Refused(f"plan {a.plan}: {BOT_HOST_GAMES} {limits!r} must be a table of integers >= 1")
    if host_games is None:
        raise Refused(f"plan {a.plan}: {HOST_GAMES} is not pinned in lineage.toml (050-R9, 020-R11: measure it per gate plan, then pin)")
    git = git_state()
    if git["protocol_files_dirty"] and not a.allow_dirty:
        raise Refused("uncommitted protocol files (" + ", ".join(git["dirty_paths"]) + "); --allow-dirty records them in protocol.json")
    checkpoint = a.checkpoint.replace("\\", "/")
    sha = checkpoint_sha256(a.checkpoint)
    text = render(lin, a.plan, checkpoint, a.name, host_games, limits)
    try:
        parse_plan(tomllib.loads(text))
    except PlanError as e:
        raise Refused(f"plan {a.plan}: {e}") from None
    hosts = load_hosts(Path(a.hosts))
    small = [f"{h['addr']} (max_games {h['max_games']})" for h in hosts if "max_games" in h and int(h["max_games"]) < host_games]
    if small:
        raise Refused(f"{HOST_GAMES} = {host_games} of plan {a.plan}: hosts below it would never run a game: " + ", ".join(small))
    bad = [f"{h['addr']} ({h.get('platform', 'no platform')})" for h in hosts if h.get("platform") not in PLATFORMS]
    if bad:
        raise Refused("host list without a platform (windows / linux): " + ", ".join(bad))
    bots = oss_bots([tomllib.loads(text)])
    bot_hashes = check_bots(hosts, bots, Path(a.bot_hashes) if a.bot_hashes else None)
    bot_hashes = {h: {b: v for b, v in hs.items() if b in bots} for h, hs in bot_hashes.items()}
    diff = same_binaries(bot_hashes, bots)
    if diff:
        raise Refused("bot builds:\n  " + "\n  ".join(diff))
    d = (Path(a.out_root) if a.out_root else ec.shared_dir() / "eval") / a.job
    if a.dry_run:
        print(f"[dry run] {d}: {a.plan} as stage {a.name}, {HOST_GAMES} {host_games}, {BOT_HOST_GAMES} {limits}")
        return
    (d / "plans").mkdir(parents=True, exist_ok=False)
    f = d / "plans" / f"01-{a.plan}.toml"
    f.write_bytes(text.encode("utf-8"))
    (d / "job.toml").write_text(f'stages = ["plans/{f.name}"]\nhosts = "hosts.toml"\n', encoding="utf-8")
    (d / "hosts.toml").write_text(job_hosts_toml(hosts), encoding="utf-8")
    rec = {
        "protocol": "config/protocol/lineage.toml (050-R9)", "gate": a.plan, "stage": a.name,
        "checkpoint": checkpoint, "checkpoint_sha256": sha, "checkpoint_id": f"{Path(checkpoint).name}@{sha[:12]}",
        "git": git, "plans": [{"plan": a.plan, "file": f"plans/{f.name}", "content_sha256": ec.file_sha256(f),
                               "conditions_sha256": spec["conditions_sha256"], "template": spec["template"]}],
        HOST_GAMES: host_games, BOT_HOST_GAMES: limits, "hosts": [{"addr": h["addr"], "platform": h["platform"]} for h in hosts],
        "platforms": sorted({h["platform"] for h in hosts}), "bot_hashes": bot_hashes,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (d / RECORD).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print("wrote", d)


def gate_job_record(job: Path, plan_id: str, stage: str) -> tuple[dict, Path, dict]:
    lin = load_lineage()
    gate_spec(lin, plan_id)
    rec = read_record(job)
    if rec is None or rec.get("gate") != plan_id:
        raise Refused(f"{job}: no {RECORD} of a {plan_id} gate job (protocol.py gate-job, 050-R9)")
    if rec.get("git", {}).get("protocol_files_dirty"):
        raise Refused(f"{job}: made with uncommitted protocol files {rec['git'].get('dirty_paths')}")
    if rec.get("stage") != stage:
        raise Refused(f"{job}: {RECORD} is for stage {rec.get('stage')!r}, not {stage!r}")
    entries = [p for p in rec.get("plans", []) if p.get("plan") == plan_id]
    if len(entries) != 1:
        raise Refused(f"{job}: {RECORD} does not record one {plan_id} plan")
    entry = entries[0]
    f = job / entry["file"]
    if not f.is_file() or ec.file_sha256(f) != entry["content_sha256"]:
        raise Refused(f"{job}: {entry['file']} differs from its recorded content_sha256")
    plan = tomllib.loads(f.read_text(encoding="utf-8"))
    if identify(lin, plan, prefer=(plan_id,)) != plan_id:
        raise Refused(f"{job}: {entry['file']} conditions are not plan {plan_id}")
    if plan.get("name") != stage or {s["checkpoint"] for s in model_sides(plan)} != {rec["checkpoint"]}:
        raise Refused(f"{job}: {entry['file']} is not stage {stage} of checkpoint {rec['checkpoint']}")
    hg = rec.get(HOST_GAMES)
    if not isinstance(hg, int) or plan.get(HOST_GAMES) != hg:
        raise Refused(f"{job}: plan {HOST_GAMES} {plan.get(HOST_GAMES)} differs from the recorded {hg} (050-R9)")
    if plan.get(BOT_HOST_GAMES, {}) != rec.get(BOT_HOST_GAMES, {}):
        raise Refused(f"{job}: plan {BOT_HOST_GAMES} {plan.get(BOT_HOST_GAMES, {})} differs from the recorded {rec.get(BOT_HOST_GAMES, {})} (050-R9)")
    accepted = tomllib.loads(BOTS.read_text(encoding="utf-8"))["bot"]
    bots = oss_bots([plan])
    hashes = rec.get("bot_hashes") or {}
    problems = []
    for h in rec.get("hosts", []):
        got = hashes.get(h["addr"], {})
        for b in bots:
            if got.get(b) not in accepted.get(b, {}).get("sha256", []):
                problems.append(f"{h['addr']}: {b} {str(got.get(b))[:12]} is not an accepted NDEBUG build")
    problems += same_binaries({h["addr"]: hashes.get(h["addr"], {}) for h in rec.get("hosts", [])}, bots)
    if problems or not rec.get("hosts"):
        raise Refused(f"{job}: bot builds of the record:\n  " + "\n  ".join(problems or ["no hosts"]))
    return rec, f, plan


def cmd_render(a) -> None:
    lin = load_lineage()
    if lin["plan"].get(a.plan, {}).get("gate"):
        raise Refused(f"{a.plan} is a gate plan: make its job with `protocol.py gate-job` (050-R9 bot hashes and {HOST_GAMES})")
    text = render(lin, a.plan, a.checkpoint.replace("\\", "/"), a.name)
    if a.out:
        Path(a.out).write_bytes(text.encode("utf-8"))
        print("wrote", a.out)
    else:
        sys.stdout.write(text)


def verify_job(lin: dict, job: Path, lineage: str, pt: dict) -> list[str]:
    problems = []
    rec = read_record(job)
    if rec is None:
        if lineage != "ck1":
            problems.append(f"no {RECORD} (jobs of lineage {lineage} are made by protocol.py job)")
    else:
        if (rec.get("lineage"), rec.get("point")) != (lineage, pt["id"]):
            problems.append(f"{RECORD} is for {rec.get('lineage')} / {rec.get('point')}")
        for p in rec.get("plans", []):
            f = job / p["file"]
            if not f.is_file() or ec.file_sha256(f) != p["content_sha256"]:
                problems.append(f"{p['file']} differs from its recorded content_sha256")
        git = rec.get("git", {})
        if git.get("protocol_files_dirty"):
            problems.append(f"made with uncommitted protocol files {git.get('dirty_paths')} (diff {str(git.get('dirty_diff_sha256'))[:12]})")
    allowed = {}
    for m in pt["metrics"] + pt.get("optional", []):
        if lin["metric"][m]["kind"] == "games":
            for p in metric_plans(lin, pt, m):
                allowed[p] = m
    rows = ec.read_results(job)
    for k, f, plan in ec.job_stages(job):
        pid = identify(lin, plan, prefer=allowed)
        if pid is None:
            why = "a branch-game plan (051) is never a lineage measurement" if ec.is_branch_plan(plan) else "conditions match no protocol plan"
            problems.append(f"stage {k} {f.name}: {why}")
            continue
        if pid not in allowed:
            problems.append(f"stage {k} {f.name}: plan {pid} is not in the menu of point {pt['id']} ({pt['family']})")
        if lin["plan"][pid]["kind"] == "t1" and rec is not None:
            got = rec.get("t1_platforms") or []
            if not got or set(got) - set(pt.get("t1_platforms") or []):
                problems.append(f"stage {k}: T1 ran on {got}, point {pt['id']} pins {pt.get('t1_platforms')}")
        cks = {s["checkpoint"] for s in model_sides(plan)}
        for ck in cks:
            try:
                check_checkpoint(lin, lineage, pt, ck)
            except Refused as e:
                problems.append(f"stage {k}: {e}")
        mr = ec.model_rows(rows, k)
        zlf = {r["model"].get("zero_last_failed") for r in mr.values()} - {None}
        rec_zlf = lin["plan"][pid].get("recorded_zero_last_failed")
        if zlf - {rec_zlf}:
            problems.append(f"stage {k}: rows ran with zero_last_failed {sorted(zlf)}, recorded {rec_zlf}")
        ids = {r["model"].get("checkpoint") for r in mr.values()}
        for ck in cks:
            try:
                want = f"{Path(ck).name}@{checkpoint_sha256(ck)[:12]}"
            except Refused:
                want = None
            if want and ids - {want}:
                problems.append(f"stage {k}: rows ran {sorted(ids)}, checkpoint is {want}")
    return problems


def cmd_verify(a) -> None:
    lin = load_lineage()
    pt = point(lin, a.point)
    problems = verify_job(lin, Path(a.job), a.lineage, pt)
    for p in problems:
        print("MISMATCH", p)
    if problems:
        raise SystemExit(1)
    print(f"{a.job}: conforms to point {pt['id']} ({a.lineage})")


def cmd_tables(a) -> None:
    lin = load_lineage()
    pt = point(lin, a.point)
    if a.lineage != "ck1":
        raise Refused("tables of other lineages: run tools/eval/tables.py on their jobs")
    no_counterpart(a.lineage, pt)
    ec.load_env()
    cache = Path(a.cache) if a.cache else ec.cache_dir() / "eval_cmddump"
    res = ck1_game_tables(lin, pt, ec.shared_dir(), cache, a.ops)
    tables.print_tables(res)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("wrote", a.json)


def output_entries(out) -> list[dict]:
    items = out if isinstance(out, list) else [out]
    return [{"job": o} if isinstance(o, str) else dict(o) for o in items]


def ck1_game_tables(lin: dict, pt: dict, shared: Path, cache: Path, ops: str = "live") -> dict:
    res: dict = {}
    seen = set()
    for m, out in pt.get("ck1_outputs", {}).items():
        if lin["metric"][m]["kind"] != "games":
            continue
        for e in output_entries(out):
            key = (e["job"], e.get("stage"), e.get("as_plan"))
            if key in seen:
                continue
            seen.add(key)
            job = shared / e["job"]
            if e.get("as_plan"):
                res.update(tables.subset_tables(job, e["as_plan"], lin, cache, ops))
            else:
                res.update(tables.job_tables(job, cache, lin=lin, stages={e["stage"]} if e.get("stage") else None, ops=ops))
    if not res:
        raise Refused(f"point {pt['id']} has no Checkpoint 1 game outputs")
    return res


def cmd_bots(a) -> None:
    hosts = load_hosts(Path(a.hosts))
    bots = sorted(tomllib.loads(BOTS.read_text(encoding="utf-8"))["bot"])
    seen = check_bots(hosts, a.bots.split(",") if a.bots else bots, Path(a.bot_hashes) if a.bot_hashes else None)
    for h, hs in seen.items():
        print(h, "ok", len(hs), "bots")


def cmd_list(a) -> None:
    lin = load_lineage()
    for p in lin["point"]:
        t1 = f"  T1 on {'/'.join(p['t1_platforms'])}" if p.get("t1_platforms") else ""
        t1 += f"  ck1 supplement {','.join(p['ck1_supplement'])}" if p.get("ck1_supplement") else ""
        t1 += f"  lineage {','.join(p['lineages'])} only, compared with {','.join(p.get('compare', []))}" if p.get("lineages") else ""
        print(f"{p['id']:8} {p['family']:3} {p.get('ck1_checkpoint', '- (no Checkpoint 1 counterpart)'):48} metrics {','.join(p['metrics'])}  optional {','.join(p.get('optional', []))}{t1}")


def stage_backends(s: dict) -> list[str]:
    return sorted({f"{b.split('@')[0]} ({x.get('precision', '?')})" for b, x in (s.get("inference") or {}).items()})


def backend_notes(a: dict, b: dict) -> list[str]:
    out = []
    ba, bb = stage_backends(a), stage_backends(b)
    if not ba or not bb:
        if ba or bb:
            out.append(f"inference backend not recorded on one side: {', '.join(ba) or 'not recorded'} vs {', '.join(bb) or 'not recorded'}")
    elif ba != bb:
        out.append(f"inference backend differs: {', '.join(ba)} vs {', '.join(bb)}")
    pa, pb = ((s.get("protocol") or {}).get("t1_platforms") for s in (a, b))
    if (a.get("kind") == "t1" or b.get("kind") == "t1") and sorted(pa or []) != sorted(pb or []):
        out.append(f"T1 platform differs: {pa or '?'} vs {pb or '?'}")
    return out


def cmd_compare(a) -> None:
    A = json.loads(Path(a.a).read_text(encoding="utf-8"))
    B = json.loads(Path(a.b).read_text(encoding="utf-8"))
    for key in sorted(set(A) & set(B)):
        for note in backend_notes(A[key], B[key]):
            print(f"NOTE {key}: {note}")
        ca, cb = A[key].get("counts", {}), B[key].get("counts", {})
        for row in sorted(set(ca) & set(cb)):
            for metric, (x, n) in ca[row].items():
                if metric in cb[row]:
                    y, m = cb[row][metric]
                    print(f"{key} {row} {metric}: {x}/{n} vs {y}/{m}  Fisher p {ec.fisher_p(x, n, y, m):.3f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list")
    s.set_defaults(f=cmd_list)
    s = sub.add_parser("job", help="eval jobs of a lineage point")
    s.add_argument("--lineage", required=True)
    s.add_argument("--point", required=True)
    s.add_argument("--checkpoint", required=True, help="relative to URANIUM_SHARED_DIR")
    s.add_argument("--metrics", required=True, help="comma separated game metrics of the point's menu")
    s.add_argument("--job", required=True, help="job folder name under <shared>/eval")
    s.add_argument("--label", default=None, help="stage name prefix (default the run name)")
    s.add_argument("--hosts", default=str(HOSTS))
    s.add_argument("--bot-hashes", default=None, help="file of `<addr> <bot> <sha256>` lines for hosts without local / ssh")
    s.add_argument("--out-root", default=None, help="default <shared>/eval")
    s.add_argument("--allow-dirty", action="store_true", help="record uncommitted protocol files (paths, diff hash) instead of refusing")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(f=cmd_job)
    s = sub.add_parser("tables", help="re-tabulate a Checkpoint 1 point's existing eval jobs")
    s.add_argument("--lineage", required=True)
    s.add_argument("--point", required=True)
    s.add_argument("--json", default=None)
    s.add_argument("--cache", default=None)
    s.add_argument("--ops", default="live", help="ops tables: live row values (default) or off")
    s.set_defaults(f=cmd_tables)
    s = sub.add_parser("gate-job", help="eval job of one gate plan: host_games, bot hashes, record (050-R9)")
    s.add_argument("--plan", required=True, help="gate plan of lineage.toml (gate = true)")
    s.add_argument("--checkpoint", required=True, help="relative to URANIUM_SHARED_DIR")
    s.add_argument("--name", required=True, help="stage name")
    s.add_argument("--job", required=True, help="job folder name under <shared>/eval")
    s.add_argument("--hosts", default=str(HOSTS))
    s.add_argument("--bot-hashes", default=None, help="file of `<addr> <bot> <sha256>` lines for hosts without local / ssh")
    s.add_argument("--out-root", default=None, help="default <shared>/eval")
    s.add_argument("--allow-dirty", action="store_true", help="record uncommitted protocol files (paths, diff hash) instead of refusing")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(f=cmd_gate_job)
    s = sub.add_parser("render", help="one measurement plan from its template")
    s.add_argument("--plan", required=True)
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--out", default=None)
    s.set_defaults(f=cmd_render)
    s = sub.add_parser("verify", help="check an eval job against the protocol")
    s.add_argument("job")
    s.add_argument("--lineage", required=True)
    s.add_argument("--point", required=True)
    s.set_defaults(f=cmd_verify)
    s = sub.add_parser("bots", help="check the game hosts' OSS bot builds")
    s.add_argument("--hosts", default=str(HOSTS))
    s.add_argument("--bots", default=None)
    s.add_argument("--bot-hashes", default=None)
    s.set_defaults(f=cmd_bots)
    s = sub.add_parser("compare")
    s.add_argument("a")
    s.add_argument("b")
    s.set_defaults(f=cmd_compare)
    a = ap.parse_args(argv)
    try:
        a.f(a)
    except Refused as e:
        raise SystemExit(f"REFUSED: {e}")
