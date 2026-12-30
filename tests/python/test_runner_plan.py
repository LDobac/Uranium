import os
import subprocess
import sys
from pathlib import Path

import pytest

from uranium.runner import plan as P
from uranium.runner import seeds as S

ROOT = Path(__file__).resolve().parents[2]

BASE = {"name": "t", "matchup": [{"map": "both", "games": 3, "p0": {"kind": "t0", "race": "terran"}, "p1": {"kind": "oss", "name": "ub", "race": "zerg"}},
                                 {"map": "circuit_breaker", "games": 2, "p0": {"kind": "model", "checkpoint": "runs/core-x/ckpt-9", "sample": "stochastic"},
                                  "p1": {"kind": "t0", "race": "zerg", "build": "zerg_rush"}}]}


def test_020_r20_seeds_and_expand():
    pl = P.parse_plan(dict(BASE))
    assert pl.games() == 5 and pl.all_seeds() == [1001, 1002, 1003, 1004, 1005]
    jobs = P.expand(pl, "127.0.0.1:7600")
    assert [j.spec.map for j in jobs] == ["FightingSpirit", "CircuitBreaker", "FightingSpirit", "CircuitBreaker", "CircuitBreaker"]
    assert [j.spec.game_id for j in jobs] == [1, 2, 3, 4, 5]
    s = jobs[0].spec
    assert s.players[0].kind == "bridge" and s.players[0].agent_addr == "127.0.0.1:7600" and s.players[0].name == "T0-terran"
    assert s.players[1].kind == "oss" and s.players[1].bot == "ub" and s.players[1].race == "Zerg" and s.players[1].name == "ub"
    s = jobs[3].spec
    assert s.players[0].race == "Terran" and s.players[0].name == "core-x" and s.players[1].name == "T0-zerg-zerg_rush"
    assert jobs[3].models == (("runs/core-x/ckpt-9", "stochastic"), None) and jobs[3].t0_builds == ("standard", "zerg_rush")
    pl = P.parse_plan({**BASE, "same_seed": True, "seed_base": 7})
    assert set(pl.all_seeds()) == {7}
    pl = P.parse_plan({**BASE, "seeds": [9, 8, 7, 6, 5]})
    assert pl.all_seeds() == [9, 8, 7, 6, 5] and P.expand(pl, "x")[4].spec.seed == 5
    with pytest.raises(P.PlanError, match="020-R20"):
        P.parse_plan({**BASE, "seeds": [1, 2]})
    with pytest.raises(P.PlanError, match="020-R20"):
        P.parse_plan({**BASE, "seeds": [1, 2, 3, 4, 5], "same_seed": True})


def test_020_r11_plan_errors():
    bad = [
        {**BASE, "surrender": "off"},
        {**BASE, "matchup": []},
        {**BASE, "matchup": [{**BASE["matchup"][0], "p0": {"kind": "t0", "race": "protoss", "build": "zerg_rush"}}]},
        {**BASE, "matchup": [{**BASE["matchup"][0], "map": "lost_temple"}]},
        {**BASE, "matchup": [{**BASE["matchup"][0], "p1": {"kind": "t0", "race": "zerg", "build": "zerg_rush"}, "p1_random_ratio": 0.5}]},
        {**BASE, "verify_state": True},
        {**BASE, "branches": "b.jsonl", "snapshots": [{}]},
    ]
    for d in bad:
        with pytest.raises(P.PlanError):
            P.parse_plan(d)


def test_020_r11_run_name_and_random_ratio():
    assert P.run_name("runs/core-abl-gtrxl-pt/ckpt-100") == "core-abl-gtrxl-pt"
    assert P.run_name("runs\\core\\last") == "core" and P.run_name("ckpt/only") == "only"
    pl = P.parse_plan({**BASE, "matchup": [{**BASE["matchup"][0], "games": 400, "p1_random_ratio": 0.25}]})
    rnd = sum(j.spec.players[1].race == "Random" for j in P.expand(pl, "x"))
    assert 60 < rnd < 140
    assert P.unit_hash(0) == P.unit_hash(0) and 0 <= P.unit_hash(12345) < 1


def test_020_r11_all_committed_plans_load():
    plans = sorted((ROOT / "config" / "plans").glob("*.toml")) + sorted((ROOT / "config" / "plans" / "protocol").glob("*.toml"))
    assert plans
    for p in plans:
        pl = P.load_plan(p)
        assert len(P.expand(pl, "127.0.0.1:7600")) == pl.games()


def test_020_r6_hosts_file(tmp_path):
    f = tmp_path / "hosts.toml"
    f.write_text('[[host]]\naddr = "h:7700"\nmax_games = 3\n[[host]]\naddr = "g:7700"\n', encoding="utf-8")
    assert P.load_hosts(f) == [P.HostEntry("h:7700", 3), P.HostEntry("g:7700", None)]
    assert P.load_hosts(ROOT / "config" / "hosts.example.toml")[0].addr


RANGES = {"range": [{"purpose": "eval", "first": 100, "last": 199}, {"purpose": "ab", "first": 200, "last": 299},
                    {"purpose": "g1", "first": 300, "last": 399}]}


def test_050_r19_seed_ranges():
    r = S.parse_ranges(RANGES)
    assert S.check_seeds([100, 150, 199], "eval", r) == []
    assert "outside the eval range" in S.check_seeds([100, 200], "eval", r)[0]
    assert S.check_seeds([1, 400, 2 ** 32 - 1], "league", r) == []
    assert "inside reserved ranges" in S.check_seeds([1, 250], "dagger", r)[0]
    assert S.check_seeds([150, 150], "eval", r) == ["duplicate seeds"]
    for bad in ({"range": RANGES["range"][:2]}, {"range": [*RANGES["range"], {"purpose": "eval", "first": 150, "last": 160}]},
                {"range": [{"purpose": "eval", "first": 5, "last": 1}, *RANGES["range"][1:]]}):
        with pytest.raises(S.SeedRangeError):
            S.parse_ranges(bad)
    wide = S.parse_ranges({"range": [{"purpose": "eval", "first": 0, "last": 2 ** 31}, {"purpose": "ab", "first": 2 ** 31 + 1, "last": 2 ** 31 + 10},
                                     {"purpose": "g1", "first": 2 ** 31 + 11, "last": 2 ** 31 + 20}]})
    gen = [S.generator_seed(k, wide) for k in range(200)]
    assert all(S.reserved(s, wide) is None for s in gen) and gen == [S.generator_seed(k, wide) for k in range(200)]


def test_050_r19_plan_check_cli(tmp_path):
    rf = tmp_path / "ranges.toml"
    rf.write_text("".join(f'[[range]]\npurpose = "{r["purpose"]}"\nfirst = {r["first"]}\nlast = {r["last"]}\n' for r in RANGES["range"]), encoding="utf-8")
    ok = tmp_path / "ok.toml"
    ok.write_text('name = "e"\nseed_base = 99\n[[matchup]]\nmap = "both"\ngames = 4\np0 = { kind = "t0", race = "terran" }\np1 = { kind = "oss", name = "ub", race = "zerg" }\n',
                  encoding="utf-8")
    bad = tmp_path / "bad.toml"
    bad.write_text(ok.read_text(encoding="utf-8").replace("seed_base = 99", "seed_base = 198"), encoding="utf-8")
    env = {**os.environ, "URANIUM_ENV_FILE": os.devnull, "PYTHONPATH": str(ROOT / "python")}
    run = lambda *a: subprocess.run([sys.executable, "-m", "uranium", "plan-check", *a, "--ranges", str(rf)], env=env, capture_output=True, text=True,
                                    timeout=120)
    r = run("--plan", str(ok), "--purpose", "eval")
    assert r.returncode == 0 and "ok" in r.stdout
    r = run("--plan", str(bad), "--purpose", "eval")
    assert r.returncode == 1 and "REFUSED" in r.stdout
    r = run("--plan", str(ok), "--purpose", "league")
    assert r.returncode == 1 and "inside reserved" in r.stdout


def test_050_r19_committed_table():
    r = S.load_ranges(ROOT / "config" / "seed_ranges.toml")
    assert {(x.purpose, x.first, x.last) for x in r} == {("eval", 10_000_000, 19_999_999), ("ab", 20_000_000, 29_999_999),
                                                         ("g1", 30_000_000, 39_999_999)}
    assert all(S.reserved(S.generator_seed(k, r), r) is None for k in range(2000))
    assert S.check_seeds([10_000_000, 19_999_999], "eval", r) == [] and S.check_seeds([39_999_999], "league", r)


def test_050_r6_teacher_check_seeds_are_the_generator_list():
    from uranium.runner import start_slots

    assert P.load_plan(ROOT / "config" / "plans" / "teacher_check.toml").all_seeds() == start_slots.check_seeds(4)


def test_020_r18_concede_key():
    assert P.parse_plan(dict(BASE)).concede is False
    assert P.parse_plan({**BASE, "concede": True}).concede is True
    with pytest.raises(P.PlanError):
        P.parse_plan({**BASE, "concede": 1})



PICK_PLAN = 'name = "{name}"\n{extra}\n[[matchup]]\nmap = "both"\ngames = {games}\np0 = {{ kind = "t0", race = "terran" }}\np1 = {{ kind = "oss", name = "ub", race = "zerg" }}\n'


def test_050_r19_pick_seeds_skips_taken(tmp_path):
    r = S.parse_ranges(RANGES)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "e1.toml").write_text(PICK_PLAN.format(name="e1", extra="seed_base = 99", games=3), encoding="utf-8")
    (tmp_path / "a" / "e2.toml").write_text(PICK_PLAN.format(name="e2", extra="seeds = [105, 150]\nzero_last_failed = true", games=2), encoding="utf-8")
    taken = S.taken_seeds([tmp_path / "a"])
    assert taken == {100, 101, 102, 105, 150}
    assert S.pick_seeds("eval", 5, r, taken) == [103, 104, 106, 107, 108]
    assert S.taken_seeds([tmp_path / "a"], skip=[tmp_path / "a" / "e2.toml"]) == {100, 101, 102}
    assert S.pick_seeds("ab", 2, r, set()) == [200, 201]
    with pytest.raises(S.SeedRangeError):
        S.pick_seeds("eval", 100, r, taken)
    with pytest.raises(S.SeedRangeError):
        S.pick_seeds("league", 1, r, taken)
    table = S.load_ranges(ROOT / "config" / "seed_ranges.toml")
    picked = S.pick_seeds("g1", 10, table, S.taken_seeds([ROOT / "config" / "plans"]))
    assert picked[0] == 30_000_000 and S.check_seeds(picked, "g1", table) == []


MIX = {"name": "mix", "seed_base": 100, "matchup": [
    {"map": "both", "games": 12, "p0": {"kind": "t0", "race": "terran"}, "p1": {"kind": "oss", "name": "ub", "race": "zerg"}},
    {"map": "both", "games": 3, "p0": {"kind": "t0", "race": "terran"}, "p1": {"kind": "oss", "name": "big", "race": "zerg"}},
    {"map": "both", "games": 3, "p0": {"kind": "t0", "race": "terran"}, "p1": {"kind": "oss", "name": "big", "race": "protoss"}},
    {"map": "both", "games": 1, "p0": {"kind": "t0", "race": "terran"}, "p1": {"kind": "t0", "race": "zerg"}}]}


def test_020_r15_start_order_spreads_bots_and_keeps_game_numbers():
    pl = P.parse_plan(MIX)
    order = P.start_order(pl)
    assert order == [1, 13, 2, 3, 14, 4, 5, 15, 6, 19, 7, 16, 8, 9, 17, 10, 11, 18, 12] == P.start_order(P.parse_plan(MIX))
    jobs = P.expand(pl, "x")
    assert [j.spec.game_id for j in jobs] == list(range(1, 20)) and [j.spec.seed for j in jobs] == list(range(101, 120))
    big = [i for i, n in enumerate(order) if "big" in P.job_bots(jobs[n - 1])]
    assert min(b - a for a, b in zip(big, big[1:])) >= 3
    one = P.parse_plan({**MIX, "matchup": MIX["matchup"][:1]})
    assert P.start_order(one) == list(range(1, 13)), "one bot keeps the plan order"
    flipped = {**MIX["matchup"][1], "p0": MIX["matchup"][1]["p1"], "p1": {"kind": "model", "checkpoint": "r/ckpt-1"}}
    assert P.bot_key(P.parse_plan({**MIX, "matchup": [flipped]}).matchups[0]) == ("oss", "big")


def test_020_r15_bot_host_games_key():
    assert P.parse_plan(MIX).bot_host_games == {}
    assert P.parse_plan({**MIX, "bot_host_games": {"big": 2}}).bot_host_games == {"big": 2}
    for bad in ({"bigg": 2}, {"big": 0}, {"big": True}, {"big": "2"}, 3, ["big"]):
        with pytest.raises(P.PlanError, match="bot_host_games"):
            P.parse_plan({**MIX, "bot_host_games": bad})
