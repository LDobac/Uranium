import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from uranium.fsutil import write_durable
from uranium.runner.plan import Matchup, Plan, Side

SUSPECT_FRAMES = 300
MS_PER_FRAME = 42.0
AT_8M = 11_520
LATE_RULES = ("army", "one_base")
RUSH_EVIDENCE = ("pool_start", "pool_done", "lings", "drones", "one_base")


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
    violations: int | None = None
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
        seen = [v for s in by_game[gid] if isinstance(v := s.get("visibility_violations"), int)]
        if seen:
            row.violations = (row.violations or 0) + sum(seen)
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
           "| # | p0 | p1 | map | games | outcomes | p0 wins | p1 wins | draws | p0 win% [95% CI] | undecided | winner disagree | dropped | suspect (<300 frames) | no session | game min p50 | violations |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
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
                   f"{r.disagree} | {r.dropped} | {r.suspect} | {r.no_session} | {p50} | {'-' if r.violations is None else r.violations} |")
    out.append("")
    out.append("- winner: later-ending session (020-R13); dropped = both sessions report a Surrender win; no session = oss-vs-oss games (winner from the replay build)")
    out.append("- violations: enemy units outside own vision in the observations, must be 0 (010-AC6); - = not recorded")
    missing = sum(r.results_missing for r in rows.values())
    if missing:
        out.append(f"- session results missing: {missing} (connected sessions whose end record never reached the scheduler, 020-R13)")
    return "\n".join(out) + "\n"


@dataclass
class T0Row:
    sessions: int = 0
    held: int = 0
    won: int = 0
    bunker_4m: int = 0
    preemptive: int = 0
    evidence: int = 0
    expand_4m: int = 0
    judged: list = field(default_factory=lambda: [0, 0, 0, 0])
    early_wins: int = 0
    lost: int = 0
    scv_8m: list = field(default_factory=list)
    expand: list = field(default_factory=list)
    rules: dict = field(default_factory=lambda: defaultdict(int))


def _t0_add(c: T0Row, s: dict) -> None:
    m = s["scripted"]
    react = m.get("react")
    c.sessions += 1
    c.won += s.get("won") is True
    if "metrics_error" in m:
        c.lost += 1
        return
    rules = (react or {}).get("rules_s") or {}
    expand = (react or {}).get("expand_s")
    bunker = m.get("bunker_s")
    c.held += (m.get("scv_min_1m") or 0) > 4
    if bunker is not None and bunker < 240:
        c.bunker_4m += 1
        c.preemptive += all(rules.get(k) is None or rules[k] > bunker for k in LATE_RULES)
    c.evidence += any(rules.get(k) is not None for k in RUSH_EVIDENCE)
    c.expand_4m += expand is not None and expand <= 240
    scv = m.get("scv_8m")
    if scv is not None:
        c.scv_8m.append(scv)
        c.judged = [a + b for a, b in zip(c.judged, (scv >= 16, scv >= 14, scv >= 8, 1))]
    elif s.get("won") is not None and isinstance(s.get("end_frame"), int) and s["end_frame"] < AT_8M:
        c.early_wins += s["won"]
        c.judged = [a + b for a, b in zip(c.judged, (s["won"], s["won"], s["won"], 1))]
    if react is not None:
        c.rules[react.get("rush_rule") or "none"] += 1
    if expand is not None:
        c.expand.append(expand)


def t0_terran(games: list[dict], sessions: list[dict]) -> dict[tuple[int, str, str], T0Row]:
    by_hostd = latest_sessions(sessions)
    cells: dict[tuple[int, str, str], T0Row] = {}
    for gid, g in {g["game_id"]: g for g in games}.items():
        if g.get("outcome") != "Finished":
            continue
        for s in by_hostd.get(g.get("hostd_id", gid), []):
            if isinstance(s.get("scripted"), dict) and s.get("end_frame") is not None and not s.get("error"):
                key = (g.get("matchup", 0), s.get("t0_build") or "?", g.get("map", "?"))
                _t0_add(cells.setdefault(key, T0Row()), s)
    return cells


def t0_markdown(cells: dict) -> str:
    if not cells:
        return ""
    out = ["", "## T0 Terran sessions (050-R8)", "",
           "| # | build | map | sessions | held (scv_min_1m > 4) | won | bunker < 4:00 | pre-emptive bunker | ①②④′④″ held | expand ≤ 4:00 | "
           "scv_8m ≥ 16 / ≥ 14 / ≥ 8 / judged (early wins) | scv_8m p50 | first rule (021-R8) | expand s p50 | metrics lost |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    mid = lambda v: f"{statistics.median(v):.0f}" if v else "-"  # noqa: E731
    for (mi, build, map_), c in sorted(cells.items()):
        rules = ", ".join(f"{k} {v}" for k, v in sorted(c.rules.items())) or "-"
        out.append(f"| {mi} | {build} | {map_} | {c.sessions} | {c.held} | {c.won} | {c.bunker_4m} | {c.preemptive} | {c.evidence} | {c.expand_4m} | "
                   f"{' / '.join(map(str, map(int, c.judged)))} ({c.early_wins}) | {mid(c.scv_8m)} | {rules} | {mid(c.expand)} | {c.lost} |")
    return "\n".join(out) + "\n"


def render(plan: Plan, games: list[dict], sessions: list[dict]) -> str:
    return markdown(plan, summarize(plan, games, sessions)) + t0_markdown(t0_terran(games, sessions))


def write(out: Path, plan: Plan) -> str:
    md = render(plan, lines(out / "games.jsonl"), lines(out / "results.jsonl"))
    write_durable(out / "summary.md", md.encode("utf-8"))
    return md
