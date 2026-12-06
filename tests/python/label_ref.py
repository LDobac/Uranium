import math

from uranium import tables
from uranium.step import STEP_FRAMES

UNIT_ORDER = {"UnitMove", "UnitAttack", "UnitPatrol", "UnitHold", "UnitStop", "UnitRightClick", "UnitGather", "UnitReturnCargo", "UnitRepair"}
CLICK = {"Smart_Pos": 1, "SetRally_Pos": 1, "Smart_Unit": 2, "SetRally_Unit": 2}
OP_BUILD = tables.replay_orders()["build"]["opcode"]


def table() -> dict:
    return {int(a["id"]): a for a in tables.rows("actions")}


def family(t: dict, a: int):
    c = t[a]["command"] if a in t else None
    if c in UNIT_ORDER:
        return "u"
    if c == "Build":
        return "b"
    if c == "SetRally":
        return "r"
    return None


def normalize(t: dict, rows: list) -> list:
    out = []
    for r in rows:
        a = t.get(r["action"])
        sel = list(dict.fromkeys(r.get("sel", ()))) if a is None or a["uses_select"] else []
        q = bool(r.get("queued", 0))
        tu, tt = -1, -1
        if a is not None:
            if a["target"] == "unit" and r.get("target", -1) >= 0:
                tu = r["target"]
            if a["target"] == "loc":
                bx = r.get("op", 0) == OP_BUILD
                x, y = r.get("x", 0xFFFF), r.get("y", 0xFFFF)
                tt = ((y if bx else y // 32) << 16) | (x if bx else x // 32)
        else:
            tu = r.get("target", -1)
        out.append({"frame": r["frame"], "action": r["action"], "q": q and (a is None or a["uses_queued"]), "rq": q, "sel": sel, "tu": tu,
                    "tt": tt})
    return out


def group(t: dict, known: list) -> list:
    groups = []
    for k in known:
        g = groups[-1] if groups else None
        if g and g["frame"] == k["frame"] and g["sel"] and k["sel"] and g["tu"] == k["tu"] and g["tt"] == k["tt"]:
            if g["rq"] != k["rq"]:
                ok = False
            elif g["action"] == k["action"]:
                ok = True
            else:
                ca = CLICK.get(t[g["action"]]["name"]) if g["action"] in t else None
                cb = CLICK.get(t[k["action"]]["name"]) if k["action"] in t else None
                ok = ca is not None and ca == cb
            if ok:
                u = g["sel"] + [x for x in k["sel"] if x not in g["sel"]]
                if len(u) <= 12:
                    g["sel"] = u
                    g["n"] += 1
                    continue
        groups.append(dict(k, n=1))
    return groups


def step_of(f: int, s: int = STEP_FRAMES) -> int:
    return 0 if f == 0 else (f - 1) // s


def label(rows: list, n_steps: int, s: int = STEP_FRAMES) -> dict:
    t = table()
    unknown = [r for r in rows if r["action"] == 65535]
    known = normalize(t, [r for r in rows if r["action"] != 65535])
    groups = group(t, known)
    arrive = {}
    for i, g in enumerate(groups):
        arrive.setdefault(step_of(g["frame"], s), []).append(i)
    unk_steps = {step_of(r["frame"], s) for r in unknown}
    known_steps = {step_of(k["frame"], s) for k in known}
    fate, out, q = {}, [], []
    for s in range(n_steps):
        for i in arrive.get(s, []):
            g = groups[i]
            fm = family(t, g["action"])
            if fm and not g["rq"] and g["sel"]:
                keep = []
                for j, sj in q:
                    h = groups[j]
                    if family(t, h["action"]) == fm and sorted(h["sel"]) == sorted(g["sel"]):
                        fate[j] = "ow"
                    else:
                        keep.append((j, sj))
                q = keep
            q.append((i, s))
        while q and s - q[0][1] > 4:
            fate[q.pop(0)[0]] = "cap"
        if q:
            i, a = q.pop(0)
            fate[i] = "emit"
            out.append((s, i, a))
        else:
            out.append((s, None, None))
    for j, _ in q:
        fate[j] = "end"
    for i in range(len(groups)):
        fate.setdefault(i, "end")
    steps = []
    for s, i, a in out:
        if i is None:
            kind = 2 if s in unk_steps and s not in known_steps else 0
            steps.append({"kind": kind, "action": 0, "obs_step": s, "delay": 0, "sel": [], "n_raw": 0})
        else:
            g = groups[i]
            steps.append({"kind": 1, "action": g["action"], "obs_step": a, "delay": s - a, "sel": g["sel"], "n_raw": g["n"], "tu": g["tu"],
                          "tt": g["tt"], "q": g["q"], "frame": g["frame"]})
    cnt = lambda k: sum(1 for v in fate.values() if v == k)
    raw = lambda k: sum(groups[i]["n"] for i, v in fate.items() if v == k)
    return {"steps": steps, "groups": len(groups), "unknown": len(unknown), "known": len(known), "emitted": cnt("emit"), "overwrite": cnt("ow"),
            "cap": cnt("cap"), "end": cnt("end"), "overwrite_raw": raw("ow"), "cap_raw": raw("cap"), "end_raw": raw("end")}


def n_steps_of(frames: int, s: int = STEP_FRAMES) -> int:
    return math.ceil(frames / s)
