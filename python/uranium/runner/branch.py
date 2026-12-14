"""Losing-situation branch games (051-R17, 050-R17 ②-4): `python -m uranium branch init|trunk-plan|play|points|branch-plan|collect|status`.

init: job folder with the checkpoint and opponent (ZZZKBot), trunk 40 = 2 maps x (adjacent 10 + diagonal 10), repeats 4.
trunk-plan: next trunk stage: the games each (map, start) cell still lacks, seeds splitmix64(9,500,000 + n) >> 32 outside reserved ranges.
play: one stage on this inference host (own inference server, hostd hosts), per-game resume (051-R18), stage lock (061-R5).
points: points.jsonl from the trunk stages (051-R10 checks), cells filled in seed order, shortage per cell.
branch-plan: branch stage from the selected points (B1 alternatives, repeat outermost, 051-R10).
collect: branches.jsonl from the branch stages (051-R9, opponent prefix, policy check) and summary.md.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from uranium.agent.branch import BranchError, act_log_name, action_id, parse_alt, parse_rules, read_act_log
from uranium.fsutil import write_durable
from uranium.replay import header as replay_header
from uranium.runner import run, seeds
from uranium.runner.plan import MAPS, HostEntry, Plan, PlanError, hosts_file, load_hosts, load_plan, parse_plan
from uranium.runner.start_slots import start_condition

SEED_KEY = 9_500_000
SEED_SLOTS = 1_000
SAMPLE_FIRST = 991
HORIZON = 11_520
TAIL = 48
WALL_S = 3_600
MAP_KEYS = ("fighting_spirit", "circuit_breaker")
STARTS = ("adjacent", "diagonal")
DIAGONAL_SLOTS = {(0, 2), (1, 3)}
OPPONENT = "zzzkbot"
B1_RULES = [{"name": "b1-p1", "from_frame": 3240, "to_frame": 5760, "any_open": ["Build_Bunker"]},
            {"name": "b1-p2", "from_frame": 3960, "to_frame": 5760, "any_open": ["Build_Bunker"], "after_rule": "b1-p1", "after_s": 30}]
B1_ALTS = [("none", []), ("force-Build_Bunker", [{"op": "force", "action": "Build_Bunker", "from_s": 0, "to_s": 0}]),
           ("ban-Build_Bunker-90s", [{"op": "ban", "action": "Build_Bunker", "from_s": 0, "to_s": 90}]),
           ("force-Train_Marine", [{"op": "force", "action": "Train_Marine", "from_s": 0, "to_s": 0}])]
JOB_FILE = "job.json"
INFO = "info.json"
LINES = "branches_plan.jsonl"
POINTS = "points.jsonl"
BRANCHES = "branches.jsonl"
PLAY_LOG = "play.jsonl"
PRECISION = {"cuda": "bf16", "rocm": "f32", "cpu": "f32"}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def shared_root() -> Path | None:
    v = os.environ.get("URANIUM_SHARED_DIR", "").strip()
    return Path(v) if v else None


def rel(p: Path) -> str:
    root = shared_root()
    p = Path(p).resolve()
    if root is not None:
        try:
            return p.relative_to(root.resolve()).as_posix()
        except ValueError:
            pass
    return p.as_posix()


def resolve(s: str) -> Path:
    p = Path(s)
    if p.is_absolute():
        return p
    root = shared_root()
    if root is None:
        raise BranchError(f"{s}: a shared drive path needs URANIUM_SHARED_DIR (061)")
    return root / p


def jsonl(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def dump_lines(rows) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n" for r in rows).encode("utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def side_id(job, index: int) -> str:
    p = job.spec.players[index]
    if p.kind == "oss":
        return f"oss:{p.bot}"
    if job.models[index] is not None:
        return "model"
    return f"t0:{p.race.lower()}:{job.t0_builds[index]}"


@dataclass
class BranchConfig:
    plan: Plan
    out: Path
    lines: list | None

    @classmethod
    def load(cls, plan: Plan, plan_path: Path, out: Path, jobs: list) -> "BranchConfig":
        parse_rules(plan.snapshots)
        lines = None
        if plan.branches is not None:
            path = Path(plan_path).parent / plan.branches
            try:
                lines = jsonl(path) if path.is_file() else None
            except ValueError as e:
                raise BranchError(f"{path}: {e}") from None
            if lines is None:
                raise BranchError(f"branch list {path} not found (020-R22 ③)")
            if len(lines) != plan.games():
                raise BranchError(f"branch list has {len(lines)} lines for {plan.games()} games (020-R22 ③)")
            for job, ln in zip(jobs, lines):
                n = job.spec.game_id
                t = ln.get("trunk") or {}
                if job.models[0] is None:
                    raise BranchError(f"game {n}: players[0] must be the model (051-R1)")
                got = (t.get("seed"), t.get("map"), t.get("opponent"))
                want = (job.spec.seed, job.spec.map, side_id(job, 1))
                if got != want:
                    raise BranchError(f"game {n}: branch line trunk (seed, map, opponent) {got} differs from the plan game {want} (020-R22 ③)")
                if not all(isinstance(x, str) and x for x in (ln.get("state"), ln.get("state_sha256"), (t.get("acts") or {}).get("p0"))):
                    raise BranchError(f"game {n}: branch line needs the trunk state, its sha256 and the trunk act log (051-R10)")
                parse_alt(ln.get("rules", []))
        return cls(plan, Path(out), lines)

    def spec(self, job, index: int) -> str:
        n = job.spec.game_id
        d: dict = {}
        if self.plan.act_log:
            d.update(game=n, attempt=job.attempt, acts=str((self.out / "acts").resolve()))
        if job.models[index] is not None:
            if self.plan.snapshots:
                d.update(game=n, attempt=job.attempt, states=str((self.out / "states").resolve()), snapshots=self.plan.snapshots)
            if self.lines is not None:
                ln = self.lines[n - 1]
                d.update(game=n, attempt=job.attempt, line=ln, trunk_acts=str(resolve(ln["trunk"]["acts"]["p0"])), state=str(resolve(ln["state"])),
                         horizon=int(ln["horizon"]), verify_state=bool(self.plan.verify_state or ln.get("verify_state", False)))
        return json.dumps(d, separators=(",", ":")) if d else ""


def start_of(seed: int) -> tuple[str, bool]:
    a, b, hit = start_condition(seed)
    return ("diagonal" if tuple(sorted((a, b))) in DIAGONAL_SLOTS else "adjacent"), hit


def seed_of(n: int, ranges: list) -> int:
    return seeds.generator_seed(SEED_KEY + n, ranges)


def pick(need: dict, used: set, ranges: list, first: int = 1, last: int = SAMPLE_FIRST - 1) -> list[dict]:
    left = dict(need)
    out = []
    for n in range(first, last + 1):
        if not any(left.values()):
            break
        if n in used:
            continue
        s = seed_of(n, ranges)
        st, hit = start_of(s)
        for m in MAP_KEYS:
            if left.get((m, st), 0) > 0:
                left[(m, st)] -= 1
                out.append({"n": n, "seed": s, "map": m, "start": st, "hit": hit})
                break
    if any(left.values()):
        raise BranchError(f"seed block {first}..{last} ran out for cells {[k for k, v in left.items() if v]}")
    return out


def plan_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(plan_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {plan_value(x)}" for k, x in v.items()) + " }"
    raise BranchError(f"no TOML form for {type(v).__name__}")


def plan_text(d: dict) -> str:
    lines = [f"{k} = {plan_value(v)}" for k, v in d.items() if k != "matchup"]
    for m in d["matchup"]:
        lines += ["", "[[matchup]]"] + [f"{k} = {plan_value(v)}" for k, v in m.items()]
    return "\n".join(lines) + "\n"


def matchups(maps: list[str], checkpoint: str, opponent: str) -> list[dict]:
    out = []
    for m in maps:
        if out and out[-1]["map"] == m:
            out[-1]["games"] += 1
            continue
        out.append({"map": m, "games": 1, "p0": {"kind": "model", "checkpoint": checkpoint, "sample": "stochastic"},
                    "p1": {"kind": "oss", "name": opponent, "race": "zerg"}})
    return out


def check_plan(text: str, purpose: str = "data", unique: bool = True) -> Plan:
    plan = parse_plan(tomllib.loads(text))
    used = plan.all_seeds() if unique else sorted(set(plan.all_seeds()))
    errs = seeds.check_seeds(used, purpose, seeds.load_ranges(seeds.DEFAULT_TABLE)) if purpose == "data" else []
    if errs:
        raise BranchError("plan seeds refused: " + "; ".join(errs) + " (050-R19)")
    return plan


@dataclass
class Job:
    dir: Path
    cfg: dict

    @classmethod
    def load(cls, d: Path) -> "Job":
        p = Path(d) / JOB_FILE
        if not p.is_file():
            raise BranchError(f"{d}: no {JOB_FILE}; run `branch init` first")
        return cls(Path(d), json.loads(p.read_text(encoding="utf-8")))

    def stages(self, kind: str) -> list[str]:
        base = self.dir / kind
        if not base.is_dir():
            return []
        return [f"{kind}/{p.name}" for p in sorted(base.iterdir(), key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else 0)
                if (p / INFO).is_file()]

    def info(self, stage: str) -> dict:
        return json.loads((self.dir / stage / INFO).read_text(encoding="utf-8"))

    def new_stage(self, kind: str) -> str:
        return f"{kind}/s{len(self.stages(kind)) + 1}"


def init(d: Path, checkpoint: str, opponent: str, per_cell: int, repeats: int, sample: bool) -> Job:
    cfg = {"checkpoint": checkpoint, "opponent": opponent, "horizon": HORIZON, "per_cell": 1 if sample else per_cell, "repeats": 1 if sample else repeats,
           "sample": sample, "rules": B1_RULES, "alts": [{"name": a, "rules": r} for a, r in B1_ALTS]}
    p = Path(d) / JOB_FILE
    if p.exists():
        held = json.loads(p.read_text(encoding="utf-8"))
        if held != cfg:
            raise BranchError(f"{d} holds another branch job ({held.get('checkpoint')}, per_cell {held.get('per_cell')}); use another --job")
        return Job(Path(d), held)
    Path(d).mkdir(parents=True, exist_ok=True)
    write_durable(p, (json.dumps(cfg, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return Job(Path(d), cfg)


def write_stage(job: Job, stage: str, plan_d: dict, info: dict, extra: dict | None = None, unique: bool = True) -> Path:
    sd = job.dir / stage
    text = plan_text(plan_d)
    check_plan(text, unique=unique)
    sd.mkdir(parents=True, exist_ok=True)
    for name, data in (extra or {}).items():
        write_durable(sd / name, data)
    write_durable(sd / "plan.toml", text.encode("utf-8"))
    write_durable(sd / INFO, (json.dumps(info, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return sd


def trunk_plan(job: Job) -> str | None:
    ranges = seeds.load_ranges(seeds.DEFAULT_TABLE)
    cfg = job.cfg
    used = {g["n"] for s in job.stages("trunk") for g in job.info(s)["games"]}
    if cfg["sample"]:
        if used:
            log("[branch] sample job: trunk stage already planned")
            return None
        games = []
        for k, m in enumerate(MAP_KEYS):
            n = SAMPLE_FIRST + k
            s = seed_of(n, ranges)
            st, hit = start_of(s)
            games.append({"n": n, "seed": s, "map": m, "start": st, "hit": hit})
    else:
        if job.stages("trunk"):
            need = points(job)["shortage"]
        else:
            need = {(m, s): cfg["per_cell"] for m in MAP_KEYS for s in STARTS}
        need = {tuple(k.split("/")) if isinstance(k, str) else k: v for k, v in need.items()}
        if not any(need.values()):
            log("[branch] every cell has its trunks; no new trunk stage")
            return None
        games = pick(need, used, ranges)
    games.sort(key=lambda g: (MAP_KEYS.index(g["map"]), g["n"]))
    stage = job.new_stage("trunk")
    d = {"name": f"branch-trunk-{job.dir.name}-{stage.split('/')[1]}", "save_replay": True, "concede": True, "act_log": True,
         "max_frames": cfg["horizon"] + TAIL, "wall_timeout_s": WALL_S, "seeds": [g["seed"] for g in games], "snapshots": cfg["rules"],
         "matchup": matchups([g["map"] for g in games], cfg["checkpoint"], cfg["opponent"])}
    write_stage(job, stage, d, {"kind": "trunk", "games": games})
    log(f"[branch] {stage}: {len(games)} trunk games, n {[g['n'] for g in games]}")
    return stage


def acts_of(sd: Path, k: int, rec: dict, index: int) -> Path:
    return sd / "acts" / act_log_name(k, int(rec["hostd_id"]) // run.ATTEMPT_STRIDE, index)


def latest_games(sd: Path) -> dict[int, dict]:
    return {n: r for n, r in run.latest(run.read_records(sd / "games.jsonl")).items() if run.is_final(r)}


def session_rows(sd: Path) -> dict[tuple[int, int], dict]:
    out = {}
    for r in jsonl(sd / "results.jsonl"):
        if isinstance(r.get("game_id"), int) and r.get("player_index") is not None:
            out[(r["game_id"], int(r["player_index"]))] = r
    return out


def model_sha(checkpoint: str) -> str | None:
    try:
        p = resolve(checkpoint) / "model.safetensors"
    except BranchError:
        return None
    return sha256_file(p) if p.is_file() else None


def end_result(row: dict | None, horizon: int) -> dict | None:
    if row is None:
        return None
    won = row.get("won")
    res = "draw" if won is None else ("win" if won else "loss")
    end = row.get("end_frame")
    return {"result": res, "end_frame": end, "reason": row.get("reason"), "before_horizon": end is not None and end < horizon}


def metrics_of(row: dict | None) -> dict | None:
    from uranium.measure.scout import held

    if row is None or not isinstance(row.get("model"), dict):
        return None
    m = dict(row["model"])
    hs, h8 = held(m, row.get("won"), row.get("end_frame"))
    m["held_s"], m["held_8m"] = hs, h8
    return m


def trunk_points(job: Job, stage: str, ref: dict) -> list[dict]:
    from uranium import feat

    sd = job.dir / stage
    info = job.info(stage)
    games = latest_games(sd)
    rows = session_rows(sd)
    cfg = job.cfg
    out = []
    for g in info["games"]:
        n = g["n"]
        k = info["games"].index(g) + 1
        rec = games.get(k)
        base = {"trunk": {"job": rel(job.dir), "stage": stage, "game": k, "n": n, "hostd_id": rec.get("hostd_id") if rec else None,
                          "replay": rel(sd / "replays" / f"g{k}.rep"), "acts": {"p0": rel(acts_of(sd, k, rec, 0)) if rec else None, "p1": None}},
                "seed": g["seed"], "map": g["map"], "opponent": rec.get("opponent") if rec else None,
                "condition": {"start": g["start"], "hit": g["hit"]}, "trunk_order": [int(stage.split("/s")[1]), k]}

        def bad(reason: str, rule: str | None = None) -> None:
            for r in cfg["rules"]:
                if rule is None or r["name"] == rule:
                    out.append({**base, "point": f"{rel(job.dir)}/{stage}/g{k}#{r['name']}", "rule": r["name"], "valid": False,
                                "skip_reason": reason})

        if rec is None or rec.get("outcome") != "Finished":
            bad(f"trunk game not finished ({rec.get('outcome') if rec else 'no record'})")
            continue
        rep = sd / "replays" / f"g{k}.rep"
        if not rep.is_file():
            bad("trunk replay missing")
            continue
        base["trunk"]["id"] = sha256_file(rep)
        row = rows.get((rec["hostd_id"], 0))
        if row is not None and row.get("act_error"):
            bad(f"model act error in the trunk: {row['act_error']}")
            continue
        try:
            lines, end = read_act_log(acts_of(sd, k, rec, 0))
        except (OSError, BranchError, ValueError) as e:
            bad(f"act log: {e}")
            continue
        base.update({"checkpoint_sha256": end.get("checkpoint_sha256"), "policy": end.get("policy"), "t0_policy": None, "git": end.get("git"),
                     "schemas": {"feature": end.get("feature_schema"), "action": end.get("action_schema")},
                     "trunk_outcome": {"metrics": metrics_of(row), "end": end_result(row, cfg["horizon"])}})
        why = None
        if (end.get("feature_schema"), end.get("action_schema")) != (feat.SCHEMA_VERSION, feat.ACTION_SCHEMA_VERSION):
            why = "feature/action schema differs from this code (051-R1 ④)"
        for key, val in (("checkpoint_sha256", end.get("checkpoint_sha256")), ("opponent", rec.get("opponent"))):
            if ref.setdefault(key, val) != val:
                why = f"{key} {val} differs from {ref[key]} (051-R1 ④)"
        if why:
            bad(why)
            continue
        by_rule = {}
        for ln in lines:
            for name in ln.get("snapshots") or []:
                by_rule[name] = ln
        for r in cfg["rules"]:
            ln = by_rule.get(r["name"])
            if ln is None:
                bad("no decision matched the rule before its window end", r["name"])
                continue
            st = sd / "states" / f"{ln['state']}.state"
            p = {**base, "point": f"{rel(job.dir)}/{stage}/g{k}#{r['name']}", "rule": r["name"], "i_t": ln["i"], "f_t": ln["frame"],
                 "digest_t": ln["digest"], "type_mask": ln.get("type_mask"), "scalar_t": ln.get("scalar"), "trunk_action": ln.get("decision"),
                 "policy_top": ln.get("policy_top"), "state": rel(st), "state_sha256": ln.get("state_sha256"), "valid": True, "skip_reason": None}
            if not st.is_file() or sha256_file(st) != ln.get("state_sha256"):
                p.update(valid=False, skip_reason="state file missing or sha256 differs (051-R10)")
            out.append(p)
    return out


def points(job: Job, write: bool = False) -> dict:
    ref: dict = {}
    sha = model_sha(job.cfg["checkpoint"])
    if sha is not None:
        ref["checkpoint_sha256"] = sha
    allp = []
    for st in job.stages("trunk"):
        allp += trunk_points(job, st, ref)
    trunks: dict = {}
    for p in allp:
        trunks.setdefault(p["trunk"]["job"] + "/" + p["trunk"]["stage"] + "/" + str(p["trunk"]["game"]), []).append(p)
    starts = ("any",) if job.cfg["sample"] else STARTS
    filled = {(m, s): 0 for m in MAP_KEYS for s in starts}
    for key in sorted(trunks, key=lambda k: trunks[k][0]["trunk_order"]):
        ps = trunks[key]
        cell = (ps[0]["map"], "any" if job.cfg["sample"] else ps[0]["condition"]["start"])
        ok = len(ps) == len(job.cfg["rules"]) and all(p["valid"] for p in ps)
        sel = ok and filled[cell] < job.cfg["per_cell"]
        if sel:
            filled[cell] += 1
        for p in ps:
            p["selected"] = sel
            if ok and not sel:
                p["skip_reason"] = "cell already full"
    allp.sort(key=lambda p: (p["trunk_order"], p["rule"]))
    if write:
        write_durable(job.dir / POINTS, dump_lines(allp))
    short = {f"{m}/{s}": job.cfg["per_cell"] - filled[(m, s)] for m, s in filled}
    replaced = sum(1 for ps in trunks.values() if not all(p["valid"] for p in ps))
    return {"points": allp, "filled": {f"{m}/{s}": v for (m, s), v in filled.items()}, "shortage": short, "replaced": replaced}


def alt_open(p: dict, rules: list) -> bool:
    opened = set(p.get("type_mask") or [])
    return all(action_id(r["action"]) in opened for r in rules if r["op"] == "force" and r["from_s"] == 0 and r["to_s"] == 0)


def branch_plan(job: Job, verify_first: int = 0) -> str:
    if job.stages("branch"):
        raise BranchError(f"{job.dir}: branch stage already planned ({job.stages('branch')})")
    res = points(job, write=True)
    if any(res["shortage"].values()):
        raise BranchError(f"cells short of trunks {res['shortage']}: run `branch trunk-plan` and play it first (051-R11 ①)")
    sel = [p for p in res["points"] if p.get("selected")]
    lines, dropped = [], []
    for rep in range(1, job.cfg["repeats"] + 1):
        for m in MAP_KEYS:
            for p in sel:
                if p["map"] != m:
                    continue
                for alt in job.cfg["alts"]:
                    if not alt_open(p, alt["rules"]):
                        if rep == 1:
                            dropped.append({"point": p["point"], "alt": alt["name"], "reason": "force action closed at t (051-R10)"})
                        continue
                    t = p["trunk"]
                    lines.append({"point": p["point"], "alt": alt["name"], "rules": alt["rules"], "repeat": rep, "horizon": job.cfg["horizon"],
                                  "i_t": p["i_t"], "f_t": p["f_t"], "digest_t": p["digest_t"], "state": p["state"], "state_sha256": p["state_sha256"],
                                  "trunk": {"id": t["id"], "seed": p["seed"], "map": MAPS[p["map"]], "opponent": f"oss:{job.cfg['opponent']}",
                                            "acts": t["acts"], "replay": t["replay"], "job": t["job"], "stage": t["stage"], "game": t["game"]},
                                  "checkpoint_sha256": p["checkpoint_sha256"], "policy": p["policy"], "opponent_id": p["opponent"],
                                  "verify_state": len(lines) < verify_first})
    stage = job.new_stage("branch")
    d = {"name": f"branch-{job.dir.name}-{stage.split('/')[1]}", "save_replay": True, "concede": True, "act_log": True,
         "max_frames": job.cfg["horizon"] + TAIL, "wall_timeout_s": WALL_S, "seeds": [ln["trunk"]["seed"] for ln in lines], "branches": LINES,
         "matchup": matchups([next(k for k, v in MAPS.items() if v == ln["trunk"]["map"]) for ln in lines], job.cfg["checkpoint"], job.cfg["opponent"])}
    sd = write_stage(job, stage, d, {"kind": "branch", "games": len(lines), "dropped": dropped}, {LINES: dump_lines(lines)}, unique=False)
    plan = load_plan(sd / "plan.toml")
    BranchConfig.load(plan, sd / "plan.toml", sd, run.expand(plan, ""))
    log(f"[branch] {stage}: {len(lines)} branch games from {len(sel)} points, {len(dropped)} alternatives dropped")
    return stage


def replay_cmds(path: Path) -> dict:
    from uranium import replay

    r = replay.parse(Path(path).read_bytes())
    out = {}
    for p in r.header.players:
        out[p.id] = {"race": p.race, "name": bytes(p.name).split(b"\0", 1)[0].decode("utf-8", "replace"), "cmds": []}
    for c in r.cmds():
        if c.player in out:
            out[c.player]["cmds"].append((c.frame, c.op, select_set(c.op, bytes(c.data))))
    return out


def select_set(op: int, data: bytes) -> bytes:
    from uranium.replay import cmd

    if cmd.SELECT <= op <= cmd.SELECT_REMOVE or cmd.SELECT_121 <= op <= cmd.SELECT_REMOVE_121:
        stride = 4 if op >= cmd.SELECT_121 else 2
        n = data[0] if data else 0
        tags = sorted(data[1 + stride * i:1 + stride * (i + 1)] for i in range(n))
        return data[:1] + b"".join(tags) + data[1 + stride * n:]
    return data


def first_diff(a: list, b: list) -> int | None:
    for x, y in zip(a, b):
        if x != y:
            return min(x[0], y[0])
    if len(a) != len(b):
        return (a[len(b)] if len(a) > len(b) else b[len(a)])[0]
    return None


def opponent_prefix_replay(trunk_rep: Path, branch_rep: Path, f_t: int) -> dict:
    a, b = replay_cmds(trunk_rep), replay_cmds(branch_rep)
    opp = [pid for pid, p in a.items() if p["race"] != replay_header.RACE_TERRAN and p["cmds"]]
    if not opp:
        return {"source": "replay", "match": None, "first_diff_frame": None, "detail": "no opponent commands in the trunk replay"}
    diffs = [first_diff(a[pid]["cmds"], b.get(pid, {"cmds": []})["cmds"]) for pid in opp]
    first = min((d for d in diffs if d is not None), default=None)
    return {"source": "replay", "match": first is None or first > f_t + 3, "first_diff_frame": first}


def opponent_prefix_acts(trunk_acts: Path, branch_acts: Path, f_t: int) -> dict:
    a, _ = read_act_log(trunk_acts)
    b, _ = read_act_log(branch_acts)
    first = None
    for x, y in zip(a, b):
        if (x["frame"], x["digest"]) != (y["frame"], y["digest"]):
            first = min(x["frame"], y["frame"])
            break
    return {"source": "acts", "match": first is None or first > f_t, "first_diff_frame": first}


def branch_rows(job: Job, stage: str, play: dict) -> list[dict]:
    sd = job.dir / stage
    lines = jsonl(sd / LINES)
    games = latest_games(sd)
    rows = session_rows(sd)
    out = []
    for k, ln in enumerate(lines, 1):
        rec = games.get(k)
        row = rows.get((rec["hostd_id"], 0)) if rec else None
        br = (row or {}).get("branch")
        pinfo = play.get((rec or {}).get("infer_seed"), {})
        r = {"point": ln["point"], "alt": ln["alt"], "rules": ln["rules"], "repeat": ln["repeat"],
             "game": {"job": rel(job.dir), "stage": stage, "game": k, "hostd_id": rec.get("hostd_id") if rec else None,
                      "attempt": (rec["hostd_id"] // run.ATTEMPT_STRIDE) if rec else None, "replay": rel(sd / "replays" / f"g{k}.rep"),
                      "host": rec.get("host") if rec else None, "infer_host": pinfo.get("host"), "backend": pinfo.get("backend"),
                      "precision": pinfo.get("precision"), "infer_seed": (rec or {}).get("infer_seed")},
             "valid": False, "invalid": None, "prefix": None, "restore_check": None, "state_check": None, "intervention": None, "samples": None,
             "metrics": None, "dilution": None, "end": None, "labels": None, "ops": None, "own_horizon": None, "score": None,
             "checkpoint_sha256": (row or {}).get("checkpoint_sha256"), "git": None}
        if rec is None or rec.get("outcome") != "Finished" or br is None:
            r["invalid"] = {"reason": "missing_input", "detail": f"game {rec.get('outcome') if rec else 'not played'}"
                            + ("" if br is not None or rec is None else ", no branch session result")}
            out.append(r)
            continue
        r.update(restore_check=br.get("restore_check"), state_check=br.get("state_check"), intervention=br.get("intervention"),
                 samples=br.get("samples"), dilution=br.get("dilution"), metrics=metrics_of(row), end=end_result(row, ln["horizon"]))
        e = r["end"]
        r["score"] = None if e is None else (1.0 if e["result"] == "win" else 0.0 if e["result"] == "loss" and e["before_horizon"] else 0.5)
        inv = br.get("invalid")
        if inv is None and row.get("act_error"):
            inv = {"reason": "missing_input", "detail": f"model act error: {row['act_error']}"}
        if inv is None and br.get("restore_check") is False:
            inv = {"reason": "state", "detail": "slot state read after restore differs from the state file (051-R4)"}
        prefix = {"obs": br["prefix"]["obs"], "match": br["prefix"]["match"], "opponent_match": None, "opponent_first_diff_frame": None}
        if inv is None:
            try:
                rep_t, rep_b = resolve(ln["trunk"]["replay"]), sd / "replays" / f"g{k}.rep"
                if ln["trunk"]["acts"].get("p1"):
                    op = opponent_prefix_acts(resolve(ln["trunk"]["acts"]["p1"]), acts_of(sd, k, rec, 1), ln["f_t"])
                else:
                    op = opponent_prefix_replay(rep_t, rep_b, ln["f_t"])
                prefix.update(opponent_match=op["match"], opponent_first_diff_frame=op["first_diff_frame"], opponent_source=op["source"])
                if op["match"] is False:
                    inv = {"reason": "digest", "side": "opponent", "frame": op["first_diff_frame"]}
            except (OSError, BranchError, ValueError) as ex:
                inv = {"reason": "missing_input", "detail": f"opponent prefix: {ex}"}
        try:
            _, end = read_act_log(acts_of(sd, k, rec, 0))
            r["git"] = end.get("git")
        except (OSError, BranchError, ValueError) as ex:
            end = None
            inv = inv or {"reason": "missing_input", "detail": f"branch act log: {ex}"}
        if inv is None:
            mism = {}
            for key, want in (("policy", ln.get("policy")), ("checkpoint_sha256", ln.get("checkpoint_sha256"))):
                if end.get(key) != want:
                    mism[key] = {"branch": end.get(key), "trunk": want}
            if rec.get("opponent") != ln.get("opponent_id"):
                mism["opponent"] = {"branch": rec.get("opponent"), "trunk": ln.get("opponent_id")}
            if inv is None and mism:
                inv = {"reason": "missing_input", "policy_mismatch": mism}
        r["prefix"] = prefix
        r["invalid"] = inv
        r["valid"] = inv is None and bool(br.get("valid"))
        out.append(r)
    return out


def play_info(sd: Path) -> dict:
    return {r.get("seed"): r for r in jsonl(sd / PLAY_LOG)}


def collect(job: Job) -> dict:
    allr = []
    for st in job.stages("branch"):
        allr += branch_rows(job, st, play_info(job.dir / st))
    write_durable(job.dir / BRANCHES, dump_lines(allr))
    n = len(allr)
    valid = sum(r["valid"] for r in allr)
    reasons: dict = {}
    for r in allr:
        if not r["valid"]:
            why = (r["invalid"] or {}).get("reason", "not valid")
            reasons[why] = reasons.get(why, 0) + 1
    by_alt: dict = {}
    for r in allr:
        a = by_alt.setdefault(r["alt"], {"n": 0, "valid": 0, "rejected": 0, "missed": 0, "held_s": 0, "held_8m": 0})
        a["n"] += 1
        if not r["valid"]:
            continue
        a["valid"] += 1
        for iv in r["intervention"] or []:
            a["rejected"] += iv.get("rejected") is True
            a["missed"] += iv.get("frame") == "missed"
        a["held_s"] += bool(r["metrics"]["held_s"])
        a["held_8m"] += bool(r["metrics"]["held_8m"])
    md = ["# branch games (051-R17)", "", f"- job `{rel(job.dir)}`, checkpoint `{job.cfg['checkpoint']}`, opponent {job.cfg['opponent']}",
          f"- branch games {n}, valid {valid}, invalid {n - valid} {reasons}", "",
          "| alternative | games | valid | rejected | missed | held_s | held_8m |", "|---|---|---|---|---|---|---|"]
    for k in sorted(by_alt):
        a = by_alt[k]
        md.append(f"| {k} | {a['n']} | {a['valid']} | {a['rejected']} | {a['missed']} | {a['held_s']} | {a['held_8m']} |")
    write_durable(job.dir / "summary.md", ("\n".join(md) + "\n").encode("utf-8"))
    return {"games": n, "valid": valid, "invalid": reasons, "alts": by_alt}


class Server:
    def __init__(self, checkpoint: str, listen: str, control: str, backend: str, capacity: int, seed: int, log_path: Path):
        from uranium.runner.dagger import InferServer

        cmd = [sys.executable, "-m", "uranium", "agent", "--listen", listen, "--control", control, "--checkpoint", checkpoint, "--backend", backend,
               "--sample", "stochastic", "--require-route", "--capacity", str(capacity), "--seed", str(seed)]
        self.inner = InferServer(cmd, log_path)
        self.addr, self.control = self.inner.addr, self.inner.control
        self.pid = self.inner.proc.pid

    def close(self) -> None:
        self.inner.close()


def play(job: Job, stage: str, hosts: list[HostEntry], cfg, backend: str, infer: dict, take_over: bool, wait: bool) -> int:
    from uranium.runner.dagger import Fence, Heartbeat, acquire
    from uranium.storage.lock import LockBusy

    sd = job.dir / stage
    if not (sd / INFO).is_file():
        raise BranchError(f"{sd}: no such stage")
    plan = load_plan(sd / "plan.toml")
    if len(latest_games(sd)) >= plan.games():
        log(f"[branch] {stage}: every game recorded")
        return 0
    name = f"branch-{job.dir.name}-{stage.replace('/', '-')}"
    try:
        lease = acquire(cfg, name, take_over, wait)
    except (LockBusy, ValueError) as e:
        log(f"[branch] {stage} skipped: {e}")
        return 1
    fence = Fence(lease, cfg.stale_after)
    seed = random.SystemRandom().randrange(1, 1 << 31)
    server = None
    beat = Heartbeat(lease, cfg.heartbeat_every, fence.mark_lost)
    try:
        server = Server(job.cfg["checkpoint"], infer["listen"], infer["control"], backend, plan.host_games or 16, seed,
                        sd / "logs" / f"{cfg.host}-infer-{time.strftime('%Y%m%d_%H%M%S')}.log")
        line = {"seed": seed, "host": cfg.host, "backend": backend, "precision": PRECISION.get(backend), "pid": server.pid,
                "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with open(sd / PLAY_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        tag = {"infer_host": cfg.host, "backend": backend, "infer_seed": seed}
        rc = run.run_plan(sd / "plan.toml", sd, hosts, {"addr": server.addr, "control": server.control}, guard=fence, stop=fence.stop, tag=tag)
    finally:
        beat.close()
        if server is not None:
            server.close()
        if not fence.lost.is_set():
            lease.release()
    return rc


def status(job: Job) -> str:
    out = [f"job {job.dir}: checkpoint {job.cfg['checkpoint']}, opponent {job.cfg['opponent']}, per cell {job.cfg['per_cell']}, repeats {job.cfg['repeats']}"]
    for kind in ("trunk", "branch"):
        for st in job.stages(kind):
            plan = load_plan(job.dir / st / "plan.toml")
            out.append(f"{st}: {len(latest_games(job.dir / st))} of {plan.games()} games recorded")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium branch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def jobarg(sp):
        sp.add_argument("--job", type=Path, required=True, help="job folder; relative paths are under URANIUM_SHARED_DIR (051-R12)")

    sp = sub.add_parser("init")
    jobarg(sp)
    sp.add_argument("--checkpoint", required=True, help="stage ② gate checkpoint, shared drive relative (051-R1 ②)")
    sp.add_argument("--opponent", default=OPPONENT)
    sp.add_argument("--per-cell", type=int, default=10, help="trunks per (map, start) cell")
    sp.add_argument("--repeats", type=int, default=4)
    sp.add_argument("--sample", action="store_true", help="pre-run sample (051-AC9): 2 trunks (n 991, 992), 1 repeat")
    for name in ("trunk-plan", "points", "status", "collect"):
        jobarg(sub.add_parser(name))
    sp = sub.add_parser("branch-plan")
    jobarg(sp)
    sp.add_argument("--verify-first", type=int, default=0, help="first branch games with verify_state = true (051-R6, test only)")
    sp = sub.add_parser("play")
    jobarg(sp)
    sp.add_argument("--stage", required=True, help="trunk/s<k> or branch/s<k>")
    sp.add_argument("--host", action="append", default=[], help="hostd address (default --hosts or URANIUM_HOSTS_FILE)")
    sp.add_argument("--hosts", type=Path)
    sp.add_argument("--backend", choices=("cuda", "rocm", "cpu"), required=True)
    sp.add_argument("--infer-listen", default="127.0.0.1:7793")
    sp.add_argument("--infer-control", default="127.0.0.1:7794")
    sp.add_argument("--take-over", action="store_true")
    sp.add_argument("--no-wait", action="store_true")
    a = p.parse_args(argv)
    try:
        d = a.job if a.job.is_absolute() or shared_root() is None else shared_root() / a.job
        if a.cmd == "init":
            job = init(d, a.checkpoint, a.opponent, a.per_cell, a.repeats, a.sample)
            print(status(job))
            return 0
        job = Job.load(d)
        if a.cmd == "trunk-plan":
            print(trunk_plan(job) or "no new trunk stage")
            return 0
        if a.cmd == "points":
            r = points(job, write=True)
            print(json.dumps({"points": len(r["points"]), "valid": sum(x["valid"] for x in r["points"]), "filled": r["filled"],
                              "shortage": r["shortage"], "replaced": r["replaced"]}))
            return 0
        if a.cmd == "branch-plan":
            print(branch_plan(job, a.verify_first))
            return 0
        if a.cmd == "collect":
            print(json.dumps(collect(job)))
            return 0
        if a.cmd == "status":
            print(status(job))
            return 0
        from uranium.storage.config import StorageConfig

        hosts = [HostEntry(h) for h in a.host]
        if not hosts:
            f = a.hosts or hosts_file()
            if f is None:
                raise BranchError("no hosts: --host, --hosts or URANIUM_HOSTS_FILE (020-R6)")
            hosts = load_hosts(f)
        return play(job, a.stage, hosts, StorageConfig.from_env(), a.backend, {"listen": a.infer_listen, "control": a.infer_control},
                    a.take_over, not a.no_wait)
    except (BranchError, PlanError, seeds.SeedRangeError, run.RunError, OSError, RuntimeError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
