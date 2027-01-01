import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from uranium.fsutil import write_durable
from uranium.runner.plan import Matchup, Plan, Side

SUSPECT_FRAMES = 300
MS_PER_FRAME = 42.0


def wilson(wins: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 100.0
    z, p = 1.96, wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def lines(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return []
    out = []
    for ln in text.splitlines():
        try:
            v = json.loads(ln)
        except ValueError:
            continue
        if isinstance(v, dict):
            out.append(v)
    return out


@dataclass(frozen=True)
class Verdict:
    kind: str
    winner: int | None = None
    disagree: bool = False
    end_frame: int | None = None


def judge(sessions: list[dict]) -> Verdict:
    if not sessions:
        return Verdict("no_session")
    disagree = len(sessions) == 2 and sessions[0].get("winner") != sessions[1].get("winner")
    if len(sessions) == 2 and all(s.get("reason") == "Surrender" and s.get("winner") is not None and s.get("winner") == s.get("slot") for s in sessions):
        return Verdict("dropped", None, disagree)
    best = sessions[0]
    for s in sessions[1:]:
        if (s.get("end_frame") or 0) > (best.get("end_frame") or 0):
            best = s
    w = best.get("winner")
    frame = best.get("end_frame")
    if isinstance(frame, int) and frame < SUSPECT_FRAMES:
        return Verdict("suspect", w, disagree, frame)
    return Verdict("draw" if w is None else "win", w, disagree, frame)


def side_name(s: Side) -> str:
    if s.kind == "t0":
        return f"T0 {s.race}" if s.build == "standard" else f"T0 {s.race} `{s.build}`"
    if s.kind == "oss":
        return f"{s.name} ({s.race})"
    return f"model `{s.checkpoint}` ({s.sample})"


@dataclass
class Row:
    games: int = 0
    outcomes: dict = field(default_factory=lambda: defaultdict(int))
    p0: int = 0
    p1: int = 0
    draws: int = 0
    undecided: int = 0
    disagree: int = 0
    dropped: int = 0
    suspect: int = 0
    no_session: int = 0
    results_missing: int = 0
    minutes: list = field(default_factory=list)
    opponents: set = field(default_factory=set)


def p0_won(sessions: list[dict], v: Verdict, matchup: Matchup | None = None) -> bool | None:
    s = next((x for x in sessions if x.get("slot") == v.winner), None)
    if s is not None:
        idx = s.get("player_index")
        return idx == 0 if idx in (0, 1) else None
    if matchup is not None and len(sessions) == 1 and isinstance(sessions[0].get("slot"), int):
        idx = sessions[0].get("player_index")
        if idx == 0 and matchup.p0.kind != "oss" and matchup.p1.kind == "oss":
            return False
        if idx == 1 and matchup.p1.kind != "oss" and matchup.p0.kind == "oss":
            return True
    return None


def latest_sessions(sessions: list[dict]) -> dict[int, list[dict]]:
    by_hostd: dict[int, list[dict]] = defaultdict(list)
    for s in sessions:
        by_hostd[s.get("game_id")].append(s)
    for gid, ss in by_hostd.items():
        tries = [s["routed_ns"] for s in ss if isinstance(s.get("routed_ns"), int)]
        if tries:
            by_hostd[gid] = [s for s in ss if s.get("routed_ns") == max(tries)]
    return by_hostd


def summarize(plan: Plan, games: list[dict], sessions: list[dict]) -> dict:
    by_hostd = latest_sessions(sessions)
    last: dict[int, dict] = {}
    for g in games:
        last[g["game_id"]] = g
    by_game = {gid: by_hostd.get(g.get("hostd_id", gid), []) for gid, g in last.items()}
    rows: dict[tuple[int, str], Row] = {}
    for gid in sorted(last):
        g = last[gid]
        matchup = g.get("matchup", 0)
        row = rows.setdefault((matchup, g.get("map", "?")), Row())
        row.games += 1
        outcome = g.get("outcome", "?")
        if outcome == "Rejected" and (g.get("detail") or "").startswith("configuration quarantined"):
            outcome = "Rejected-quarantine"
        if outcome == "Aborted" and (g.get("detail") or "").startswith("bridge never connected"):
            outcome = "Aborted-bridge-never-connected"
        row.outcomes[outcome] += 1
        row.results_missing += int(g.get("session_results_missing") or 0)
        if g.get("opponent"):
            row.opponents.add(g["opponent"])
        if g.get("outcome") != "Finished":
            continue
        ss = by_game.get(gid, [])
        v = judge(ss)
        row.disagree += v.disagree
        if v.end_frame is not None:
            row.minutes.append(v.end_frame * MS_PER_FRAME / 60_000)
        if v.kind == "no_session":
            row.no_session += 1
        elif v.kind == "dropped":
            row.dropped += 1
        elif v.kind == "suspect":
            row.suspect += 1
        elif v.kind == "draw":
            row.draws += 1
        else:
            who = p0_won(ss, v, plan.matchups[matchup])
            if who is None:
                row.undecided += 1
            elif who:
                row.p0 += 1
            else:
                row.p1 += 1
    return rows


def markdown(plan: Plan, rows: dict) -> str:
    out = [f"# {plan.name} — matchup summary\n",
           "| # | p0 | p1 | map | games | outcomes | p0 wins | p1 wins | draws | p0 win% [95% CI] | undecided | winner disagree | dropped | suspect (<300 frames) | no session | game min p50 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (mi, map_), r in sorted(rows.items()):
        m = plan.matchups[mi]
        p1 = side_name(m.p1)
        if m.p1_random_ratio > 0:
            p1 += f" (random {m.p1_random_ratio * 100:.0f}%)"
        if r.opponents:
            p1 += " `" + ", ".join(sorted(r.opponents)) + "`"
        n = r.p0 + r.p1 + r.draws
        lo, hi = wilson(r.p0, n)
        rate = f"{100 * r.p0 / n:.0f}% [{lo:.0f}, {hi:.0f}]" if n else "-"
        mins = sorted(r.minutes)
        p50 = f"{mins[len(mins) // 2]:.1f}" if mins else "-"
        outcomes = ", ".join(f"{k} {v}" for k, v in sorted(r.outcomes.items()))
        out.append(f"| {mi} | {side_name(m.p0)} | {p1} | {map_} | {r.games} | {outcomes} | {r.p0} | {r.p1} | {r.draws} | {rate} | {r.undecided} | "
                   f"{r.disagree} | {r.dropped} | {r.suspect} | {r.no_session} | {p50} |")
    out.append("")
    out.append("- winner: later-ending session (020-R13); dropped = both sessions report a Surrender win; no session = oss-vs-oss games (winner from the replay build)")
    missing = sum(r.results_missing for r in rows.values())
    if missing:
        out.append(f"- session results missing: {missing} (connected sessions whose end record never reached the scheduler, 020-R13)")
    return "\n".join(out) + "\n"


def write(out: Path, plan: Plan) -> str:
    md = markdown(plan, summarize(plan, lines(out / "games.jsonl"), lines(out / "results.jsonl")))
    write_durable(out / "summary.md", md.encode("utf-8"))
    return md
