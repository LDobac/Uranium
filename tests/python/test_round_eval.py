import hashlib
import json
import tomllib
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from uranium.diag.gate import measure as gm
from uranium.diag.gate import round_eval
from uranium.diag.gate import tables as gt
from uranium.diag.gate.__main__ import main
from uranium.measure import eval_common as ec
from uranium.measure import lineage, protocol, tables
from uranium.runner import plan, seeds
from uranium.runner.run import game_record
from uranium.shard import split

GATE_OSS = "gate_oss"
HOST_GAMES = 20
HOSTS = ("host-a:7000", "host-b:7000")
CKPT = "checkpoints/run/ckpt-1"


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


def test_050_r9_gate_oss_pins_sixteen_games_and_four_mcrave_k656(env, monkeypatch):
    lin = lineage.load_lineage()
    monkeypatch.setattr(protocol, "load_lineage", lambda: lin)
    job = _gate_job(env, "pinned")
    rec = json.loads((job / lineage.RECORD).read_text(encoding="utf-8"))
    p = plan.load_plan(job / rec["plans"][0]["file"])
    assert p.host_games == rec[lineage.HOST_GAMES] == 16
    assert p.bot_host_games == rec[lineage.BOT_HOST_GAMES] == {"mcrave": 4}


def _lin(pin=HOST_GAMES, limits=None):
    lin = lineage.load_lineage()
    for key in (lineage.HOST_GAMES, lineage.BOT_HOST_GAMES):
        lin["plan"][GATE_OSS].pop(key, None)
    if pin is not None:
        lin["plan"][GATE_OSS][lineage.HOST_GAMES] = pin
    if limits is not None:
        lin["plan"][GATE_OSS][lineage.BOT_HOST_GAMES] = limits
    return lin


def _accepted(bot, i=0):
    return tomllib.loads(protocol.BOTS.read_text(encoding="utf-8"))["bot"][bot]["sha256"][i]


@pytest.fixture
def env(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    ck = shared / CKPT
    ck.mkdir(parents=True)
    (ck / protocol.WEIGHTS).write_bytes(b"weights")
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(shared))
    protocol.checkpoint_sha256.cache_clear()
    monkeypatch.setattr(protocol, "load_lineage", _lin)
    monkeypatch.setattr(protocol, "git_state", lambda: {"commit": "c" * 40, "protocol_files_dirty": False, "dirty_paths": [], "dirty_diff_sha256": None})
    hosts = tmp_path / "hosts.toml"
    hosts.write_text("".join(f'[[host]]\naddr = "{h}"\nplatform = "linux"\nmax_games = {HOST_GAMES}\n' for h in HOSTS), encoding="utf-8")
    bots = protocol.oss_bots([lineage.check_template(_lin(), GATE_OSS)])
    hashes = tmp_path / "bot_hashes.txt"
    hashes.write_text("".join(f"{h} {b} {_accepted(b)}\n" for h in HOSTS for b in bots), encoding="utf-8")
    yield SimpleNamespace(tmp=tmp_path, shared=shared, hosts=hosts, hashes=hashes, bots=bots,
                          sha=hashlib.sha256(b"weights").hexdigest(), out=tmp_path / "eval")
    protocol.checkpoint_sha256.cache_clear()


def _gate_job(e, job, name="round", extra=()):
    protocol.main(["gate-job", "--plan", GATE_OSS, "--checkpoint", CKPT, "--name", name, "--job", job, "--hosts", str(e.hosts),
                   "--bot-hashes", str(e.hashes), "--out-root", str(e.out), *extra])
    return e.out / job


def test_050_r9_gate_job_pins_host_games_and_bot_hashes(env, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="gate-job"):
        protocol.main(["render", "--plan", GATE_OSS, "--checkpoint", CKPT, "--name", "x"])
    monkeypatch.setattr(protocol, "load_lineage", lambda: _lin(None))
    with pytest.raises(SystemExit, match="host_games is not pinned"):
        _gate_job(env, "nopin")
    monkeypatch.setattr(protocol, "load_lineage", _lin)
    env.hosts.write_text(env.hosts.read_text(encoding="utf-8").replace(f"max_games = {HOST_GAMES}", "max_games = 8", 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="never run a game"):
        _gate_job(env, "small")
    env.hosts.write_text(env.hosts.read_text(encoding="utf-8").replace("max_games = 8", f"max_games = {HOST_GAMES}"), encoding="utf-8")
    good = env.hashes.read_text(encoding="utf-8")
    env.hashes.write_text(good.replace(_accepted("iron"), "0" * 64, 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="not an accepted NDEBUG build"):
        _gate_job(env, "badbot")
    env.hashes.write_text(good.replace(f"{HOSTS[1]} iron {_accepted('iron')}", f"{HOSTS[1]} iron {_accepted('iron', 1)}"), encoding="utf-8")
    with pytest.raises(SystemExit, match="different builds"):
        _gate_job(env, "mixed")
    env.hashes.write_text(good, encoding="utf-8")
    assert not (env.out / "nopin").exists() and not (env.out / "mixed").exists()
    job = _gate_job(env, "ok")
    rec = json.loads((job / lineage.RECORD).read_text(encoding="utf-8"))
    p = plan.load_plan(job / rec["plans"][0]["file"])
    assert p.host_games == HOST_GAMES == rec["host_games"] and rec["checkpoint_id"] == f"ckpt-1@{env.sha[:12]}"
    assert set(rec["bot_hashes"]) == set(HOSTS) and all(set(v) == set(env.bots) for v in rec["bot_hashes"].values())
    raw = tomllib.loads((job / rec["plans"][0]["file"]).read_text(encoding="utf-8"))
    assert lineage.identify(lineage.load_lineage(), raw, prefer=(GATE_OSS,)) == GATE_OSS
    assert lineage.conditions_sha256(raw, True) == lineage.load_lineage()["plan"][GATE_OSS]["conditions_sha256"] != lineage.conditions_sha256(raw)
    capsys.readouterr()


def test_050_r9_host_games_outside_the_condition_hash_only_for_gate_plans():
    lin = lineage.load_lineage()
    assert not lineage.is_gate(lin, "t1_bc") and lineage.is_gate(lin, GATE_OSS)
    raw = tomllib.loads(lineage.render(lin, "t1_bc", CKPT, "x"))
    assert lineage.identify(lin, raw) == "t1_bc"
    assert lineage.identify(lin, {**raw, lineage.HOST_GAMES: 3}) is None
    with pytest.raises(lineage.Refused, match="changed its conditions"):
        lineage.render(lin, "t1_bc", CKPT, "x", host_games=3)
    gate = tomllib.loads(lineage.render(_lin(), GATE_OSS, CKPT, "x", host_games=HOST_GAMES))
    assert gate[lineage.HOST_GAMES] == HOST_GAMES and lineage.identify(lin, gate) == GATE_OSS


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _stage(e, job_name, won):
    job = _gate_job(e, job_name)
    stage = job / "round"
    stage.mkdir()
    jobs = plan.expand(plan.load_plan(next((job / "plans").iterdir())), "")
    version = f"ckpt-1@{e.sha[:12]}:stochastic"
    games, sessions = [], []
    for j in jobs:
        i = j.spec.game_id
        record = game_record(j, HOSTS[i % 2], "Timeout" if i == 4 else "Finished", None, 0, {}, HOST_GAMES)
        record.update(hostd_id=100_000 + i, backend="rocm", infer_host="infer")
        if i == 1:
            record["hostd_id"] += 10_000_000
        games.append(record)
        if i == 4:
            continue
        session = {"game_id": i, "hostd_id": record["hostd_id"], "player_index": 0, "slot": 1, "winner": 1 if won else 0,
                   "reason": "Elimination", "end_frame": 1000, "policy": "model", "policy_version": version}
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


def _score(path, sha, agree, full, data=None, src="dagger_r1", units=12):
    path.mkdir(parents=True)
    u = units
    ones = np.full(u, 10.0)
    acc = {"exp_sum": np.ones((u, 1, len(gm.TERMS))), "exp_cnt": np.ones((u, 1, len(gm.TERMS))), "bel_sum": ones, "bel_cnt": ones,
           "rec_sum": ones, "rec_cnt": ones, "bc_sum": ones * 0.5, "bc_cnt": ones, "agree_sum": ones * agree, "agree_full_sum": ones * full,
           "bc_bad": np.zeros(u), "bc_deferred": np.zeros(u), "bc_no_obs": np.zeros(u)}
    np.savez(gm.snap_path(path, gm.ACC, 1), **acc)
    listed = [hashlib.sha256(bytes([k])).hexdigest() for k in range(u)]
    meta = {"version": gm.VERSION, "done": True, "snap": 1, "parts": 0, "checkpoint_sha256": sha, "data": data or round_eval.list_tag(listed),
            "items": "same-items", "units": [{"rep": r, "persp": 0, "src": src} for r in listed]}
    (path / gm.STATE).write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_050_r12_checkpoint4_baseline_k667():
    total, *bots = round_eval.CP4_REF.values()
    assert total == (50, 293) == tuple(map(sum, zip(*bots))) and len(bots) == len(gt.BOTS)


def test_050_r12_void_reasons_under_the_gate_table():
    base = {"game_id": 1, "detail": None}
    for want, game in (("격리", {"outcome": "Rejected", "detail": round_eval.QUARANTINED + ": x"}),
                       ("세션 끊김", {"outcome": "Aborted", "no_result": round_eval.SESSION_LOST}),
                       ("상대 접속 끊김", {"outcome": "Timeout"}),
                       ("그 밖(Rejected)", {"outcome": "Rejected"}),
                       ("우리 쪽 중단·승패 모름", {"outcome": "Finished"})):
        assert round_eval.void_reason({**base, **game}) == want
    crash = {**base, "outcome": "Aborted", "detail": "launcher exit codes [0, 139]"}
    assert round_eval.void_reason(crash) == "상대 크래시"


def test_050_r11_r12_round_report_020_r15_rebuilt_from_completed_games(env):
    current, games, sessions = _stage(env, "current", True)
    previous, _, _ = _stage(env, "previous", False)
    (subset,) = tables.subset_tables(current.parent, GATE_OSS, ops="off").values()
    assert subset["games_planned"] == 300
    rows = round_eval.read_stage(current).games
    assert [g["result"] for g in rows[:5]] == ["won", "time_limit", "draw", "invalid", "won"]
    assert [g["start"] for g in rows[:4]] == ["diagonal", "adjacent", "diagonal", "diagonal"]
    assert Counter((g["map"], g["start"]) for g in rows) == {
        (m, start): n for m in plan.MAPS for start, n in (("adjacent", 93), ("diagonal", 57))
    }
    score = _score(env.tmp / "score", env.sha, 0.8, 0.7)
    prev_score = _score(env.tmp / "prev_score", env.sha, 0.75, 0.69)
    out = env.tmp / "round.md"
    args = ["round-report", "--stage", str(current), "--prev-stage", str(previous), "--score", str(score), "--prev-score", str(prev_score),
            "--boot", "50", "--out", str(out), "--round", "2"]
    assert main(args) == 0
    first = out.read_bytes()
    md = first.decode()
    assert "| 전체 | 297/299(99.3) |" in md
    assert all(f"| {race} | " in md and f"| {race} × 투혼 | " in md for race in ("테란", "프로토스", "저그"))
    assert "무효 1, 무승부 1, 시간 상한 1, 시작 위치 모름 0" in md and "- 무효 이유: 상대 접속 끊김 1\n" in md
    ualberta = next(line for line in md.splitlines() if line.startswith("| UAlbertaBot |"))
    assert ualberta.endswith(f"| {100 * (47 / 49 - 31 / 50):.1f} | {ec.fisher_p(47, 49, 31, 50):.3f} |")
    assert "| 이번 | `ckpt-1@" in md and f"host_games {HOST_GAMES}" in md and "| 유효 299(무효 1 제외, 무승부 2 포함) |" in md
    assert "| Checkpoint 4 기록 | `m2b-teacher-t2/ckpt-3246` |" in md and "Rust 실행기" in md
    assert "| 행동 종류 (주) | 80.00 | 80.00~80.00 | 5.00 | 5.00~5.00 |" in md
    assert "| 전체 행동 | 70.00 | 70.00~70.00 | 1.00 | 1.00~1.00 |" in md

    def refused(match, argv=args):
        with pytest.raises((ValueError, protocol.Refused), match=match):
            main(argv)
        assert out.read_bytes() == first

    other = _score(env.tmp / "other_ckpt", "f" * 64, 0.8, 0.7)
    refused("not the checkpoint", [*args[:5], "--score", str(other), *args[7:]])
    train = _score(env.tmp / "train_share", env.sha, 0.8, 0.7, data="train")
    refused("not the fixed DAgger validation list", [*args[:5], "--score", str(train), *args[7:]])
    teacher = _score(env.tmp / "teacher_games", env.sha, 0.8, 0.7, src="botgen")
    refused("not DAgger validation games", [*args[:5], "--score", str(teacher), *args[7:]])
    fewer = _score(env.tmp / "fewer", env.sha, 0.75, 0.69, units=11)
    refused("same fixed validation games", [*args[:7], "--prev-score", str(fewer), *args[9:]])
    refused("together", [a for k, a in enumerate(args) if k not in (7, 8)])

    _write_jsonl(current / "results.jsonl", [s for s in sessions if s["game_id"] != 7])
    refused("run eval-status again")
    _write_jsonl(current / "results.jsonl", [s for s in sessions if s["game_id"] < 200])
    refused("run eval-status again")
    _write_jsonl(current / "results.jsonl", sessions)
    _write_jsonl(current / "games.jsonl", games[:299])
    refused("incomplete or duplicate")
    _write_jsonl(current / "games.jsonl", [dict(g, host_games=8) if g["game_id"] == 9 else g for g in games])
    refused("host_games")
    _write_jsonl(current / "games.jsonl", reversed(games))
    _write_jsonl(current / "results.jsonl", reversed(sessions))
    assert main(args) == 0
    assert out.read_bytes() == first

    record = current.parent / lineage.RECORD
    saved = record.read_bytes()
    record.unlink()
    refused("protocol.py gate-job")
    rec = json.loads(saved)
    rec["bot_hashes"][HOSTS[0]]["iron"] = "0" * 64
    record.write_text(json.dumps(rec), encoding="utf-8")
    refused("accepted NDEBUG build")
    record.write_bytes(saved)
    plan_file = next((current.parent / "plans").iterdir())
    raw = plan_file.read_bytes()
    plan_file.write_bytes(raw.replace(f"host_games = {HOST_GAMES}".encode(), b"host_games = 8"))
    refused("content_sha256")
    plan_file.write_bytes(raw)
    assert main(args) == 0 and out.read_bytes() == first


def test_020_r4_round_report_lists_quarantined_games_by_map_race_and_bot(env, capsys):
    current, games, sessions = _stage(env, "current", True)
    previous, _, _ = _stage(env, "previous", False)
    jobs = plan.expand(plan.load_plan(next((current.parent / "plans").iterdir())), "")
    circuit = plan.MAPS["circuit_breaker"]
    cell = [j.spec.game_id for j in jobs if (j.spec.players[1].bot, j.spec.players[1].race, j.spec.map) == ("mcrave", "Zerg", circuit)]
    assert len(cell) >= 5
    crash = dict(outcome="Aborted", detail="launcher exit codes [None, -11]; p0:  ; p1: ")
    held = dict(outcome="Rejected", detail=f"configuration quarantined after 3 aborts: {circuit}|Terran/bridge|Zerg/oss:mcrave")
    change = {**{i: crash for i in cell[:3]}, **{i: held for i in cell[3:]}}
    played = [s for s in sessions if s["game_id"] not in change]
    score = _score(env.tmp / "score", env.sha, 0.8, 0.7)
    prev_score = _score(env.tmp / "prev_score", env.sha, 0.75, 0.69)

    def report(name, stage):
        out = env.tmp / name
        assert main(["round-report", "--stage", str(stage), "--prev-stage", str(previous), "--score", str(score), "--prev-score", str(prev_score),
                     "--boot", "50", "--out", str(out), "--round", "2"]) == 0
        return out.read_text(encoding="utf-8"), capsys.readouterr().err

    md, err = report("plain.md", current)
    assert "격리" not in md and "격리" not in err
    _write_jsonl(current / "games.jsonl", [{**g, **change.get(g["game_id"], {})} for g in games])
    _write_jsonl(current / "results.jsonl", played)
    md, err = report("held.md", current)
    n = len(cell) - 3
    note = f"이번: 무효 가운데 격리로 안 둔 판 {n} (서킷브레이커 저그 McRave {n})"
    assert f"무효 {1 + len(cell)}, " in md and f"- {note}\n" in md and f"WARNING: {note}" in err
    assert f"/{299 - len(cell)}(" in next(x for x in md.splitlines() if x.startswith("| 전체 |"))
    lines = md.splitlines()
    assert lines.index(f"- {note}") < lines.index("## 비교 조건 (050-R9)")
    _write_jsonl(current / "games.jsonl", [{**g, **(crash if g["game_id"] in change else {})} for g in games])
    crashed, err = report("crashed.md", current)
    reasons = [next(x for x in t.splitlines() if x.startswith("- 무효 이유: ")) for t in (md, crashed)]
    assert reasons == [f"- 무효 이유: 격리 {n}, 상대 접속 끊김 1, 상대 크래시 3", f"- 무효 이유: 상대 접속 끊김 1, 상대 크래시 {len(cell)}"]
    assert "격리" not in crashed and crashed == md.replace(f"- {note}\n", "").replace(*reasons)


def _cells(md, row):
    line = next(x for x in md.splitlines() if x.startswith(f"| {row} |"))
    return [c.strip() for c in line.strip().strip("|").split("|")]


def test_050_r11_first_round_vs_teacher_mix_end_k511_and_stage_two_report(env):
    current, _, _ = _stage(env, "current", True)
    mix_end, _, _ = _stage(env, "mix_end", False)
    stage_two, _, _ = _stage(env, "stage_two", False)
    score = _score(env.tmp / "score", env.sha, 0.8, 0.7)
    mix_score = _score(env.tmp / "mix_score", env.sha, 0.75, 0.69)
    out = env.tmp / "first.md"
    args = ["round-report", "--round", "1", "--stage", str(current), "--score", str(score), "--boot", "50", "--out", str(out)]
    for argv in (args, [*args, "--prev-stage", str(mix_end)]):
        with pytest.raises(ValueError, match="K511"):
            main(argv)
    assert not out.exists()
    with pytest.raises(ValueError, match="outside 1..5"):
        main([*args[:2], "6", *args[3:], "--prev-stage", str(mix_end), "--prev-score", str(mix_score)])
    full = [*args, "--prev-stage", str(mix_end), "--prev-score", str(mix_score)]
    assert main(full) == 0
    md = out.read_text(encoding="utf-8")
    assert "| 이번 | `ckpt-1@" in md and _cells(md, "교사 섞기 끝")[1].startswith("`ckpt-1@") and "직전 라운드" not in md
    assert "교사 섞기 끝 대비 차(%p)" in md and "| 행동 종류 (주) | 80.00 | 80.00~80.00 | 5.00 | 5.00~5.00 |" in md
    assert "| 단계 ② 끝 | `" not in md
    assert main([*full, "--stage-two", str(stage_two)]) == 0
    md = out.read_text(encoding="utf-8")
    ua = _cells(md, "UAlbertaBot")
    c = gt.tally([g for g in round_eval.read_stage(stage_two).games if gt.BOT_LABEL.get(g["bot"], g["bot"]) == "UAlbertaBot"])
    assert ua[5] == f"{100 * (47 / 49 - c['won'] / c['n']):.1f}" and ua[6] == f"{ec.fisher_p(47, 49, c['won'], c['n']):.3f}"
    assert _cells(md, "단계 ② 끝")[1].startswith("`ckpt-1@") and "직전 라운드" not in md
    second = env.tmp / "second.md"
    assert main([*full[:2], "2", *full[3:-6], "--out", str(second), *full[-4:]]) == 0
    md2 = second.read_text(encoding="utf-8")
    assert "직전 라운드 대비 차(%p)" in md2 and "교사 섞기 끝" not in md2


def _items(n, src="dagger_r1"):
    out = []
    for k in range(n):
        h = hashlib.sha256(f"g{k}".encode()).hexdigest()
        for persp in (0, 1):
            out.append(SimpleNamespace(key=(h, persp), meta={"rep_sha256": h, "src": src}))
    return out


def test_k483_fixed_dagger_validation_list():
    rules = split.SplitRules(seed=1, half_round=frozenset())
    items = _items(400)
    val = {it.key[0] for it in items if split.share(it.meta, rules) == split.VAL}
    assert val and len(val) < 400
    units = round_eval.dagger_val_units(items, rules)
    assert units == val
    teacher = [SimpleNamespace(key=it.key, meta={**it.meta, "src": "botgen"}) for it in items]
    with pytest.raises(ValueError, match="no DAgger games"):
        round_eval.dagger_val_units(teacher, rules)
    flagged = [SimpleNamespace(key=it.key, meta={**it.meta, "bc_short": True}) for it in items]
    with pytest.raises(ValueError, match="no DAgger games"):
        round_eval.dagger_val_units(flagged, rules)
    keep, tag = round_eval.fixed_val_items(items, rules, units)
    assert {it.key[0] for it in keep} == val and len(keep) == 2 * len(val) and tag == round_eval.list_tag(units)
    train = next(it.key[0] for it in items if split.share(it.meta, rules) == split.TRAIN)
    with pytest.raises(ValueError, match="not in the validation share"):
        round_eval.fixed_val_items(items, rules, units | {train})
    with pytest.raises(ValueError, match="not in the validation share"):
        round_eval.fixed_val_items([it for it in items if it.key[0] != min(val)], rules, units)


def test_k483_val_list_and_fingerprint_ignore_folder_order():
    rules = split.SplitRules(seed=1, half_round=frozenset())
    items = [SimpleNamespace(key=it.key, meta=it.meta, entry=SimpleNamespace(n_steps=10 + k)) for k, it in enumerate(_items(400))]
    units = round_eval.dagger_val_units(items, rules)
    fwd, tag = round_eval.fixed_val_items(items, rules, units)
    back, back_tag = round_eval.fixed_val_items(list(reversed(items)), rules, units)
    assert [it.key for it in back] == [it.key for it in fwd] == sorted(it.key for it in fwd) and back_tag == tag
    assert gm.items_fingerprint(list(reversed(fwd))) == gm.items_fingerprint(fwd) == gm.items_fingerprint(back)
    assert gm.items_fingerprint(fwd[1:]) != gm.items_fingerprint(fwd)


def test_050_r9_gate_job_pins_and_records_bot_limits(env, monkeypatch, capsys):
    plain = _gate_job(env, "plain")
    old = json.loads((plain / lineage.RECORD).read_text(encoding="utf-8"))
    assert old[lineage.BOT_HOST_GAMES] == {} and "bot_host_games" not in (plain / old["plans"][0]["file"]).read_text(encoding="utf-8")
    monkeypatch.setattr(protocol, "load_lineage", lambda: _lin(limits={"mcravee": 4}))
    with pytest.raises(SystemExit, match="no public bot 'mcravee'"):
        _gate_job(env, "typo")
    assert not (env.out / "typo").exists()
    for bad in ({"mcrave": True}, {"mcrave": 0}, 4):
        monkeypatch.setattr(protocol, "load_lineage", lambda: _lin(limits=bad))
        with pytest.raises(SystemExit, match="bot_host_games"):
            _gate_job(env, "typo")
        assert not (env.out / "typo").exists()
    monkeypatch.setattr(protocol, "load_lineage", lambda: _lin(limits={"mcrave": 4}))
    job = _gate_job(env, "capped")
    rec = json.loads((job / lineage.RECORD).read_text(encoding="utf-8"))
    p = plan.load_plan(job / rec["plans"][0]["file"])
    assert p.bot_host_games == {"mcrave": 4} == rec[lineage.BOT_HOST_GAMES] and p.host_games == HOST_GAMES
    assert rec["plans"][0]["conditions_sha256"] == old["plans"][0]["conditions_sha256"]
    assert protocol.gate_job_record(job, GATE_OSS, "round")[0] == rec
    (job / lineage.RECORD).write_text(json.dumps({**rec, lineage.BOT_HOST_GAMES: {"mcrave": 5}}), encoding="utf-8")
    with pytest.raises(lineage.Refused, match="bot_host_games"):
        protocol.gate_job_record(job, GATE_OSS, "round")
    unpinned = {k: v for k, v in rec.items() if k != lineage.BOT_HOST_GAMES}
    (job / lineage.RECORD).write_text(json.dumps(unpinned), encoding="utf-8")
    with pytest.raises(lineage.Refused, match="bot_host_games"):
        protocol.gate_job_record(job, GATE_OSS, "round")
    (plain / lineage.RECORD).write_text(json.dumps({k: v for k, v in old.items() if k != lineage.BOT_HOST_GAMES}), encoding="utf-8")
    assert protocol.gate_job_record(plain, GATE_OSS, "round")[2]["name"] == "round", "a record from before the key stays valid"
    stage = SimpleNamespace(record={**rec, "platforms": ["linux"]}, games=[], seeds=(1, 2), backends=[])
    assert "host_games 20, 봇별 상한 mcrave 4" in round_eval._conditions("x", stage)[4]
    capsys.readouterr()


def test_050_r9_bot_limits_outside_the_condition_hash_only_for_gate_plans():
    lin = lineage.load_lineage()
    limits = {"mcrave": 4}
    for pid, spec in lin["plan"].items():
        raw = lineage.check_template(lin, pid)
        gate = lineage.is_gate(lin, pid)
        assert lineage.conditions_sha256(raw, gate) == spec["conditions_sha256"], "plans without the key keep their hash"
        assert (lineage.conditions_sha256({**raw, lineage.BOT_HOST_GAMES: limits}, gate) == spec["conditions_sha256"]) == gate
    gate = tomllib.loads(lineage.render(_lin(), GATE_OSS, CKPT, "x", host_games=HOST_GAMES, bot_host_games=limits))
    assert gate[lineage.BOT_HOST_GAMES] == limits and lineage.identify(lin, gate) == GATE_OSS
    with pytest.raises(lineage.Refused, match="changed its conditions"):
        lineage.render(lin, "t1_bc", CKPT, "x", bot_host_games=limits)


def test_050_r9_template_must_not_carry_the_limits(monkeypatch):
    lin = lineage.load_lineage()
    text, body = lineage.template(lin, GATE_OSS)
    monkeypatch.setattr(lineage, "template", lambda *a: (text, {**body, lineage.BOT_HOST_GAMES: {"mcrave": 4}}))
    with pytest.raises(lineage.Refused, match="`bot_host_games` comes from lineage.toml"):
        lineage.check_template(lin, GATE_OSS)
