import json
from collections import Counter

import pytest

from uranium.diag.gate import round_eval
from uranium.diag.gate.__main__ import main
from uranium.measure import lineage, tables
from uranium.runner import plan, seeds
from uranium.runner.run import game_record

GATE_OSS = "gate_oss"


def test_050_r1_r12_r18_r19_gate_oss_plan():
    lin = lineage.load_lineage()
    raw = lineage.check_template(lin, GATE_OSS)
    p = plan.parse_plan(raw)
    seed_table = seeds.load_ranges(seeds.DEFAULT_TABLE)
    path = lineage.ROOT / lin["plan"][GATE_OSS]["template"]
    assert p.games() == 300
    assert not seeds.check_seeds(p.all_seeds(), "eval", seed_table)
    assert not (set(p.all_seeds()) & seeds.taken_seeds([path.parents[1]], skip=[path]))
    assert p.save_replay and not p.concede and not p.privileged and not p.uses_branch_keys()
    assert p.max_frames == 86_400 and p.wall_timeout_s == 7200
    jobs = plan.expand(p, "")
    assert {j.models[0][1] for j in jobs} == {"stochastic"}
    assert Counter((j.spec.players[1].bot, j.spec.map) for j in jobs) == {
        (bot, m): 25 for bot in round_eval.BOT_NAMES for m in plan.MAPS.values()
    }
    assert {j.spec.players[1].race for j in jobs} == {"Terran", "Protoss", "Zerg"}


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _stage(job_dir, won):
    job_dir.mkdir()
    text = lineage.render(lineage.load_lineage(), GATE_OSS, "run/ckpt-1", "round")
    (job_dir / "job.toml").write_text('stages = ["plan.toml"]\nhosts = "hosts.toml"\n', encoding="utf-8")
    path = job_dir / "plan.toml"
    path.write_text(text, encoding="utf-8")
    stage = job_dir / "round"
    stage.mkdir()
    jobs = plan.expand(plan.load_plan(path), "")
    games, sessions = [], []
    for j in jobs:
        i = j.spec.game_id
        record = game_record(j, "host", "Timeout" if i == 4 else "Finished", None, 0, {})
        record["hostd_id"] = 100_000 + i
        if i == 1:
            record["hostd_id"] += 10_000_000
        games.append(record)
        if i == 4:
            continue
        session = {"game_id": i, "hostd_id": record["hostd_id"], "player_index": 0, "slot": 1, "winner": 1 if won else 0,
                   "reason": "Elimination", "end_frame": 1000}
        if i in (2, 3):
            session["winner"] = None
        if i == 2:
            session.update(reason="TimeLimitDraw", end_frame=86_400)
        if i == 1:
            sessions.append({**session, "hostd_id": 100_000 + i, "winner": 0 if won else 1})
        sessions.append(session)
    _write_jsonl(stage / "games.jsonl", games)
    _write_jsonl(stage / "results.jsonl", sessions)
    return stage, games, sessions


def test_050_r11_r12_round_report_020_r15_rebuilt_from_completed_games(tmp_path):
    current, games, sessions = _stage(tmp_path / "current", True)
    previous, _, _ = _stage(tmp_path / "previous", False)
    (subset,) = tables.subset_tables(current.parent, GATE_OSS, ops="off").values()
    assert subset["games_planned"] == 300
    rows = round_eval.read_stage(current)
    assert [g["result"] for g in rows[:5]] == ["won", "time_limit", "draw", "invalid", "won"]
    assert [g["start"] for g in rows[:4]] == ["diagonal", "adjacent", "diagonal", "diagonal"]
    assert Counter((g["map"], g["start"]) for g in rows) == {
        (m, start): n for m in plan.MAPS for start, n in (("adjacent", 93), ("diagonal", 57))
    }
    agreement = tmp_path / "agreement.json"
    agreement.write_text(json.dumps({
        "②-6.agree": {"value": 0.81, "lo": 0.79, "hi": 0.83},
        "②-6.agree_full": {"value": 0.71, "lo": 0.68, "hi": 0.74},
        "vs_prev": {"agree": {"diff": 0.05, "lo": 0.01, "hi": 0.09, "paired": True},
                    "agree_full": {"diff": 0.02, "lo": -0.01, "hi": 0.06, "paired": True}},
    }), encoding="utf-8")
    out = tmp_path / "round.md"
    args = ["round-report", "--stage", str(current), "--prev-stage", str(previous),
            "--agreement", str(agreement), "--out", str(out)]
    assert main(args) == 0
    first = out.read_bytes()
    md = first.decode()
    assert "| 전체 | 297/297(100.0) |" in md and "| 100.0 | 0.000 |" in md
    assert all(f"| {race} | " in md and f"| {race} × 투혼 | " in md for race in ("테란", "프로토스", "저그"))
    assert "무효 1, 무승부 1, 시간 상한 1, 시작 위치 모름 0" in md
    assert "| 행동 종류 (주) | 81.00 | 79.00~83.00 | 5.00 | 1.00~9.00 |" in md
    assert "| 전체 행동 | 71.00 | 68.00~74.00 | 2.00 | -1.00~6.00 |" in md
    metrics = json.loads(agreement.read_text(encoding="utf-8"))
    metrics["vs_prev"]["agree"]["paired"] = False
    agreement.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match="same validation games"):
        main(args)
    assert out.read_bytes() == first
    metrics["vs_prev"]["agree"]["paired"] = True
    agreement.write_text(json.dumps(metrics), encoding="utf-8")
    _write_jsonl(current / "games.jsonl", games[:299])
    with pytest.raises(ValueError, match="incomplete or duplicate"):
        main(args)
    assert out.read_bytes() == first
    _write_jsonl(current / "games.jsonl", reversed(games))
    _write_jsonl(current / "results.jsonl", reversed(sessions))
    assert main(args) == 0
    assert out.read_bytes() == first
