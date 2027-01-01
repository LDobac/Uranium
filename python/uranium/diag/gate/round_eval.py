import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from uranium.diag.gate import tables as gt
from uranium.measure import eval_common as ec, protocol
from uranium.runner import report
from uranium.runner.plan import MAPS, expand, parse_plan
from uranium.runner.run import QUARANTINED, SESSION_LOST
from uranium.runner.start_slots import start_slots
from uranium.shard.build import is_source

PLAN_ID = "gate_oss"
MAP_KEYS = {value: key for key, value in MAPS.items()}
BOT_NAMES = {name.lower(): name for name in gt.BOTS}
DIAGONAL_SLOTS = {(0, 2), (1, 3)}
DAGGER = ("dagger",)
VAL_LIST = "val-list:"
MIX_END, PREV_ROUND = "교사 섞기 끝", "직전 라운드"
T0_REF = (63, 236)
CP4_REF = {"전체": (50, 293), "UAlbertaBot": (31, 50), "Steamhammer": (5, 43), "ZZZKBot": (3, 50), "Stardust": (0, 50), "Iron": (3, 50), "McRave": (8, 50)}
FIXED_CONDITIONS = (
    ("T0 기준", "T0 `terran_react`·`terran_tp`", "12칸 × 20판, 명시 seed 240개", "Python 실행기", "Linux 두 대, 동시 20판", "유효 236(무효 4 제외)"),
    ("Checkpoint 4 기록", "`m2b-teacher-t2/ckpt-3246`", "옛 T1 plan `t1_bc`, seed 46,001~46,300, `zero_last_failed` 켬", "Rust 실행기, CUDA bf16",
     "Windows 한 대", "유효 293(무효 7 제외, 무승부 5 포함)"),
)


@dataclass
class Stage:
    path: Path
    games: list[dict]
    record: dict
    seeds: tuple[int, int]
    backends: list[str]


class Incomplete(ValueError):
    pass


def _result(game: dict, sessions: list[dict], matchup, policy_version: str) -> str:
    if game["outcome"] != "Finished":
        return gt.INVALID
    ended = [s for s in sessions if s.get("end_frame") is not None and not s.get("error")]
    mine = [s for s in ended if s.get("player_index") == 0]
    if len(mine) != 1:
        raise Incomplete(f"game {game['game_id']}: {len(mine)} ended model session rows in results.jsonl for a Finished game; "
                         "run eval-status again (050-R20, 020-R15)")
    if mine[0].get("policy") != "model" or mine[0].get("policy_version") != policy_version:
        raise ValueError(f"game {game['game_id']}: session ran {mine[0].get('policy_version')!r}, the job records {policy_version!r} (050-R9)")
    if mine[0].get("reason") in ("AgentTimeout", "Aborted"):
        return gt.INVALID
    if mine[0].get("reason") == "TimeLimitDraw":
        return gt.TIME_LIMIT
    verdict = report.judge(ended)
    if verdict.kind == "draw":
        return gt.DRAW
    if verdict.kind == "win":
        won = report.p0_won(ended, verdict, matchup)
        if won is not None:
            return gt.WON if won else gt.LOST
    return gt.INVALID


def void_reason(game: dict) -> str:
    if game["outcome"] == "Rejected" and (game.get("detail") or "").startswith(QUARANTINED):
        return "격리"
    if game.get("no_result") == SESSION_LOST:
        return "세션 끊김"
    if ec.opponent_crashes([game]):
        return "상대 크래시"
    if ec.opponent_lost(game):
        return "상대 접속 끊김"
    return "우리 쪽 중단·승패 모름" if game["outcome"] == "Finished" else f"그 밖({game['outcome']})"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_stage(stage: Path) -> Stage:
    stage = Path(stage)
    job = stage.parent
    rec, plan_file, raw = protocol.gate_job_record(job, PLAN_ID, stage.name)
    files = [f for _, f, r in ec.job_stages(job) if r.get("name") == stage.name]
    if len(files) != 1 or files[0].resolve() != plan_file.resolve():
        raise ValueError(f"{stage}: job.toml stage is not the recorded plan {plan_file.name} (protocol.py gate-job)")
    plan = parse_plan(raw)
    jobs = expand(plan, "")
    side = plan.matchups[0].p0
    policy_version = f"{rec['checkpoint_id']}:{side.sample}"
    hosts = {h["addr"] for h in rec["hosts"]}
    sessions = defaultdict(list)
    for row in _jsonl(stage / "results.jsonl"):
        sessions[row["game_id"], row["hostd_id"]].append(row)
    games = _jsonl(stage / "games.jsonl")
    ids = [row["game_id"] for row in games]
    if sorted(ids) != list(range(1, len(jobs) + 1)):
        raise Incomplete(f"{stage}: incomplete or duplicate game records, run eval-status after completion")
    rows = []
    for game in sorted(games, key=lambda row: row["game_id"]):
        job_ = jobs[game["game_id"] - 1]
        p1 = job_.spec.players[1]
        if (game["matchup"], game["seed"], game["map"], game["races"], game["p1_kind"]) != (
            job_.matchup, job_.spec.seed, job_.spec.map, [p.race for p in job_.spec.players], f"oss:{p1.bot}"
        ):
            raise ValueError(f"{stage}: game {game['game_id']} does not match its plan")
        if game["outcome"] == "Finished" and (game.get("host") not in hosts or game.get("host_games") != rec["host_games"]):
            raise ValueError(f"{stage}: game {game['game_id']} ran on {game.get('host')!r} with host_games {game.get('host_games')}, "
                             f"the job records hosts {sorted(hosts)} and host_games {rec['host_games']} (050-R9)")
        slots = tuple(sorted(start_slots(game["seed"])))
        rows.append({"bot": BOT_NAMES[p1.bot], "race": p1.race.lower(), "map": MAP_KEYS[game["map"]],
                     "start": "diagonal" if slots in DIAGONAL_SLOTS else "adjacent",
                     "quarantined": game["outcome"] == "Rejected" and (game.get("detail") or "").startswith(QUARANTINED),
                     "void": void_reason(game),
                     "result": _result(game, sessions[game["game_id"], game["hostd_id"]], plan.matchups[job_.matchup], policy_version)})
    seeds = [j.spec.seed for j in jobs]
    backends = sorted({str(g.get("backend")) for g in games if g["outcome"] == "Finished"})
    return Stage(stage, rows, rec, (min(seeds), max(seeds)), backends)


def list_tag(units) -> str:
    return VAL_LIST + hashlib.sha256("".join(u + "\n" for u in sorted(units)).encode()).hexdigest()


def dagger_val_units(items: list, rules) -> frozenset[str]:
    from uranium.shard import loader, split

    val = split.select(items, rules)[split.VAL]
    units = frozenset(split.unit_of(it.meta) for it in val if is_source(str(it.meta.get("src", "")), DAGGER) and not loader.bc_excluded(it.meta))
    if not units:
        raise ValueError("no DAgger games with BC labels in the validation share of these folders (K483)")
    return units


def fixed_val_items(items: list, rules, listed: frozenset[str]) -> tuple[list, str]:
    from uranium.shard import split

    val = split.select(items, rules)[split.VAL]
    keep = sorted((it for it in val if split.unit_of(it.meta) in listed), key=lambda it: it.key)
    missing = set(listed) - {split.unit_of(it.meta) for it in keep}
    if missing or not listed:
        raise ValueError(f"{len(missing)} of {len(listed)} listed games are not in the validation share of these folders (K483 fixed list)"
                         + (f", e.g. {sorted(missing)[0]}" if missing else ""))
    return keep, list_tag(listed)


def _check_score(run, stage: Stage) -> None:
    sha = run.meta.get("checkpoint_sha256")
    if sha != stage.record["checkpoint_sha256"]:
        raise ValueError(f"{run.out}: scored checkpoint {str(sha)[:12]} is not the checkpoint of {stage.path} ({stage.record['checkpoint_id']})")
    data = str(run.meta.get("data", ""))
    if not data.startswith(VAL_LIST):
        raise ValueError(f"{run.out}: scored on {data!r}, not the fixed DAgger validation list (gate run --val-list, K483)")
    other = sorted({str(u.get("src")) for u in run.units if not is_source(str(u.get("src", "")), DAGGER)})
    if other or not run.units:
        raise ValueError(f"{run.out}: not DAgger validation games only (sources {other or 'none'}, K483)")


def agreement(cur: Stage, score: Path, prev: Stage | None, prev_score: Path | None, n_boot: int, seed: int) -> dict:
    from uranium.diag.gate import report as gr

    if (prev is None) != (prev_score is None):
        raise ValueError("give the previous round's stage and its score run together")
    run = gr.Run(score)
    _check_score(run, cur)
    ref = None
    if prev is not None:
        ref = gr.Run(prev_score)
        _check_score(ref, prev)
        if (ref.meta["data"], ref.meta["items"]) != (run.meta["data"], run.meta["items"]):
            raise ValueError(f"{prev_score} and {score} did not score the same fixed validation games (K483)")
    out = gr.dagger_round(run, ref, n_boot, seed)
    if ref is not None and not all(out["vs_prev"][k].get("paired") for k in ("agree", "agree_full")):
        raise ValueError("teacher agreement of the two rounds is not paired on the same validation games (K483)")
    out["list"] = run.meta["data"]
    out["units"] = len(run.units)
    out["checkpoint"] = cur.record["checkpoint_id"]
    return out


def quarantine_note(name: str, s: Stage) -> str | None:
    cells = Counter((g["map"], g["race"], g["bot"]) for g in s.games if g["quarantined"])
    if not cells:
        return None
    maps, races = dict(gt.MAPS), dict(gt.RACES)
    listed = ", ".join(f"{maps[m]} {races[r]} {b} {n}" for (m, r, b), n in sorted(cells.items()))
    return f"{name}: 무효 가운데 격리로 안 둔 판 {sum(cells.values())} ({listed})"


def _conditions(name: str, s: Stage) -> tuple:
    c = gt.tally(s.games)
    hosts = ", ".join(s.record["platforms"]) + f", host_games {s.record['host_games']}"
    limits = s.record.get("bot_host_games")
    if limits:
        hosts += ", 봇별 상한 " + "·".join(f"{b} {n}" for b, n in limits.items())
    return (name, f"`{s.record['checkpoint_id']}`", f"`{PLAN_ID}`, seed {s.seeds[0]:,}~{s.seeds[1]:,}, 붕괴 항복 끔",
            "Python 실행기, " + ", ".join(s.backends or ["—"]), hosts,
            f"유효 {c['n']}(무효 {c[gt.INVALID]} 제외, 무승부 {c[gt.DRAW] + c[gt.TIME_LIMIT]} 포함)")


def prev_label(round_no: int) -> str:
    return MIX_END if round_no == 1 else PREV_ROUND


def markdown(cur: Stage, previous: Stage | None, stage_two: Stage | None, agree: dict, prev_name: str = PREV_ROUND) -> str:
    refs = {prev_name: previous.games if previous else None, "단계 ② 끝": stage_two.games if stage_two else None,
            "T0 기준": T0_REF, "Checkpoint 4 기록": CP4_REF}
    rates = gt.md_table_a(gt.table_a(cur.games, refs, by_race=True), "## 표 A. 공개 봇 300판 (탐색 끔)")
    stages = [(name, s) for name, s in (("이번", cur), (prev_name, previous), ("단계 ② 끝", stage_two)) if s is not None]
    for note in filter(None, (quarantine_note(name, s) for name, s in stages)):
        rates += f"- {note}\n"
        print(f"WARNING: {note} (020-R4)", file=sys.stderr)
    cond = ["## 비교 조건 (050-R9)", "", "| 기준 | 체크포인트 | plan·seed | 실행·추론 | 호스트·동시 판 | 승률 분모 |", "|---|---|---|---|---|---|"]
    cond += ["| " + " | ".join(_conditions(name, s)) + " |" for name, s in stages]
    cond += ["| " + " | ".join(r) + " |" for r in FIXED_CONDITIONS]
    lines = ["## 교사 일치율", "", f"- 고정 DAgger 검증 판 목록 `{agree['list'][len(VAL_LIST):][:16]}`, 관점 {agree['units']}, 체크포인트 `{agree['checkpoint']}`", "",
             f"| 지표 | 이번(%) | 95% 구간(%) | {prev_name} 대비 차(%p) | 차 95% 구간(%p) |",
             "|---|---|---|---|---|"]
    for key, label in (("agree", "행동 종류 (주)"), ("agree_full", "전체 행동")):
        c = agree[f"②-6.{key}"]
        diff = agree.get("vs_prev", {}).get(key, {})
        cells = [label, _percent(c["value"]), _span(c), _percent(diff.get("diff")), _span(diff)]
        lines.append("| " + " | ".join(cells) + " |")
    return rates + "\n" + "\n".join(cond) + "\n\n" + "\n".join(lines) + "\n"


def _percent(value: float | None) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{100 * value:.2f}"


def _span(interval: dict) -> str:
    return f"{_percent(interval['lo'])}~{_percent(interval['hi'])}" if interval else "—"
