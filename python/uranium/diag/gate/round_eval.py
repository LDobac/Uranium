import json
import math
from collections import defaultdict
from pathlib import Path

from uranium.diag.gate import tables as gt
from uranium.measure import eval_common as ec, lineage
from uranium.runner import report
from uranium.runner.plan import MAPS, expand, parse_plan
from uranium.runner.start_slots import start_slots

PLAN_ID = "gate_oss"
MAP_KEYS = {value: key for key, value in MAPS.items()}
BOT_NAMES = {name.lower(): name for name in gt.BOTS}
DIAGONAL_SLOTS = {(0, 2), (1, 3)}


def _result(game: dict, sessions: list[dict], matchup) -> str:
    if game["outcome"] != "Finished":
        return gt.INVALID
    ended = [s for s in sessions if s.get("end_frame") is not None and not s.get("error") and s.get("player_index") == 0]
    if len(ended) != 1 or ended[0].get("reason") in ("AgentTimeout", "Aborted"):
        return gt.INVALID
    if ended[0].get("reason") == "TimeLimitDraw":
        return gt.TIME_LIMIT
    verdict = report.judge(ended)
    if verdict.kind == "draw":
        return gt.DRAW
    if verdict.kind == "win":
        won = report.p0_won(ended, verdict, matchup)
        if won is not None:
            return gt.WON if won else gt.LOST
    return gt.INVALID


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_stage(stage: Path) -> list[dict]:
    plans = [raw for _, _, raw in ec.job_stages(stage.parent) if raw["name"] == stage.name]
    if len(plans) != 1 or lineage.identify(lineage.load_lineage(), plans[0], prefer=(PLAN_ID,)) != PLAN_ID:
        raise ValueError(f"{stage}: expected a {PLAN_ID} stage")
    plan = parse_plan(plans[0])
    jobs = expand(plan, "")
    sessions = defaultdict(list)
    for row in _jsonl(stage / "results.jsonl"):
        sessions[row["game_id"], row["hostd_id"]].append(row)
    games = _jsonl(stage / "games.jsonl")
    ids = [row["game_id"] for row in games]
    if sorted(ids) != list(range(1, len(jobs) + 1)):
        raise ValueError(f"{stage}: incomplete or duplicate game records, run eval-status after completion")
    rows = []
    for game in sorted(games, key=lambda row: row["game_id"]):
        job = jobs[game["game_id"] - 1]
        p1 = job.spec.players[1]
        if (game["matchup"], game["seed"], game["map"], game["races"], game["p1_kind"]) != (
            job.matchup, job.spec.seed, job.spec.map, [p.race for p in job.spec.players], f"oss:{p1.bot}"
        ):
            raise ValueError(f"{stage}: game {game['game_id']} does not match its plan")
        slots = tuple(sorted(start_slots(game["seed"])))
        rows.append({"bot": BOT_NAMES[p1.bot], "race": p1.race.lower(), "map": MAP_KEYS[game["map"]],
                     "start": "diagonal" if slots in DIAGONAL_SLOTS else "adjacent",
                     "result": _result(game, sessions[game["game_id"], game["hostd_id"]], plan.matchups[job.matchup])})
    return rows


def markdown(games: list[dict], previous: list[dict] | None, stage_two: list[dict] | None, agreement: dict) -> str:
    refs = {"직전 라운드": previous, "단계 ② 끝": stage_two, "T0 기준": (63, 236), "Checkpoint 4 기록": (54, 297)}
    rates = gt.md_table_a(gt.table_a(games, refs, by_race=True), "## 표 A. 공개 봇 300판 (탐색 끔)")
    lines = ["## 교사 일치율", "",
             "| 지표 | 이번(%) | 95% 구간(%) | 직전 라운드 대비 차(%p) | 차 95% 구간(%p) |",
             "|---|---|---|---|---|"]
    for key, label in (("agree", "행동 종류 (주)"), ("agree_full", "전체 행동")):
        cur = agreement[f"②-6.{key}"]
        diff = agreement.get("vs_prev", {}).get(key, {})
        cells = [label, _percent(cur["value"]), _span(cur), _percent(diff.get("diff")), _span(diff)]
        lines.append("| " + " | ".join(cells) + " |")
    return rates + "\n" + "\n".join(lines) + "\n"


def _percent(value: float | None) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{100 * value:.2f}"


def _span(interval: dict) -> str:
    return f"{_percent(interval['lo'])}~{_percent(interval['hi'])}" if interval else "—"
