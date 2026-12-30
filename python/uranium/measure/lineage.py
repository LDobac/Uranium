from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

from uranium.measure import eval_common as ec

ROOT = ec.ROOT
LINEAGE = ROOT / "config" / "protocol" / "lineage.toml"
RECORD = "protocol.json"
PLAN_DEFAULTS = {"seed_base": 1000, "same_seed": False, "max_frames": 86_400, "wall_timeout_s": 1800, "privileged": False,
                 "save_replay": False, "surrender": "shadow", "surrender_chat": "gg"}
LEGACY_KEY = "zero_last_failed"
HOST_GAMES = "host_games"
BOT_HOST_GAMES = "bot_host_games"
CKPT, NAME = "@CHECKPOINT@", "@NAME@"


Refused = ec.Refused


def load_lineage(path: Path = LINEAGE) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def model_sides(plan: dict):
    for m in plan["matchup"]:
        for s in ("p0", "p1"):
            if m[s]["kind"] == "model":
                yield m[s]


def normalize(plan: dict, gate: bool = False) -> dict:
    drop = ("name", "matchup", HOST_GAMES, BOT_HOST_GAMES) if gate else ("name", "matchup")
    p = {**PLAN_DEFAULTS, **{k: v for k, v in plan.items() if k not in drop}}
    if "seeds" in p:
        p.pop("seed_base")
        p.pop("same_seed")
    ms = []
    for m in plan["matchup"]:
        m = {"p1_random_ratio": 0.0, **m}
        sides = {}
        for s in ("p0", "p1"):
            side = dict(m[s])
            if side["kind"] == "model":
                side = {"sample": "argmax", **side, "checkpoint": CKPT}
            elif side["kind"] == "t0":
                side = {"build": "standard", **side}
            sides[s] = side
        ms.append({**m, **sides})
    p["matchup"] = ms
    return p


def conditions_sha256(plan: dict, gate: bool = False) -> str:
    return hashlib.sha256(json.dumps(normalize(plan, gate), sort_keys=True).encode("utf-8")).hexdigest()


def is_gate(lin: dict, plan_id: str) -> bool:
    return bool(lin["plan"][plan_id].get("gate"))


def template(lin: dict, plan_id: str) -> tuple[str, dict]:
    spec = lin["plan"][plan_id]
    text = (ROOT / spec["template"]).read_text(encoding="utf-8")
    return text, tomllib.loads(text)


def check_template(lin: dict, plan_id: str) -> dict:
    spec = lin["plan"][plan_id]
    text, plan = template(lin, plan_id)
    sides = list(model_sides(plan))
    if plan.get("name") != NAME or not sides or any(s.get("checkpoint") != CKPT for s in sides):
        raise Refused(f"template {spec['template']}: name / every model checkpoint (p0 and p1) must be the placeholders")
    if LEGACY_KEY in plan:
        raise Refused(f"template {spec['template']}: `{LEGACY_KEY}` is a removed key (the old value stays in lineage.toml recorded_{LEGACY_KEY})")
    for key in (k for k in (HOST_GAMES, BOT_HOST_GAMES) if k in plan):
        raise Refused(f"template {spec['template']}: `{key}` comes from lineage.toml (050-R9), not the template")
    h = conditions_sha256(plan)
    if h != spec["conditions_sha256"]:
        raise Refused(f"template {spec['template']} conditions {h[:12]} differ from lineage.toml {spec['conditions_sha256'][:12]}")
    n = normalize(plan)
    pinned = {"max_frames": n["max_frames"], "games": sum(m["games"] for m in n["matchup"]), "sample": sorted({s["sample"] for s in model_sides(n)})}
    want = {"max_frames": spec["max_frames"], "games": spec["games"], "sample": sorted(spec["sample"])}
    if pinned != want:
        raise Refused(f"template {spec['template']}: {pinned} differs from lineage.toml {want}")
    return plan


def render(lin: dict, plan_id: str, checkpoint: str, name: str, host_games: int | None = None, bot_host_games: dict | None = None) -> str:
    check_template(lin, plan_id)
    text, _ = template(lin, plan_id)
    head = f'name = "{name}"' + (f"\n{HOST_GAMES} = {int(host_games)}" if host_games is not None else "")
    if bot_host_games:
        head += f"\n{BOT_HOST_GAMES} = {{ " + ", ".join(f"{json.dumps(b)} = {n}" for b, n in bot_host_games.items()) + " }"
    out = text.replace(f'name = "{NAME}"', head, 1).replace(f'"{CKPT}"', f'"{checkpoint}"')
    plan = tomllib.loads(out)
    body = "\n".join(l for l in out.splitlines() if not l.lstrip().startswith("#"))
    if plan["name"] != name or any(s["checkpoint"] != checkpoint for s in model_sides(plan)) or CKPT in body or NAME in body:
        raise Refused(f"template {plan_id}: substitution of the name / checkpoint failed")
    if plan.get(HOST_GAMES) != host_games:
        raise Refused(f"template {plan_id}: {HOST_GAMES} {plan.get(HOST_GAMES)} differs from {host_games}")
    if plan.get(BOT_HOST_GAMES, {}) != (bot_host_games or {}):
        raise Refused(f"template {plan_id}: {BOT_HOST_GAMES} {plan.get(BOT_HOST_GAMES)} differs from {bot_host_games}")
    if conditions_sha256(plan, is_gate(lin, plan_id)) != lin["plan"][plan_id]["conditions_sha256"]:
        raise Refused(f"template {plan_id}: rendered plan changed its conditions")
    return out


def identify_all(lin: dict, plan: dict) -> list[str]:
    if ec.is_branch_plan(plan):
        return []
    h = {False: conditions_sha256(plan), True: conditions_sha256(plan, True)}
    key = "legacy_conditions_sha256" if LEGACY_KEY in plan else "conditions_sha256"
    return [pid for pid, spec in lin["plan"].items() if spec.get(key) == h[bool(spec.get("gate"))]]


def identify(lin: dict, plan: dict, prefer=()) -> str | None:
    found = identify_all(lin, plan)
    for pid in found:
        if pid in prefer:
            return pid
    return found[0] if found else None


def read_record(job: Path) -> dict | None:
    f = job / RECORD
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
