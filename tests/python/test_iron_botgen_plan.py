import json
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from eval_helpers import ROOT

from uranium.measure import iron_botgen_plan as ibp
from uranium.measure import rush_check_plan as rcp

PLANS = ROOT / "config" / "plans"
TRACKED = PLANS / "iron_botgen.toml"
SCRIPT = ROOT / "tools" / "eval" / "iron_botgen_plan.py"
IRON = {"kind": "oss", "name": "iron", "race": "terran"}
CELLS = {("ualbertabot", "terran"), ("ualbertabot", "protoss"), ("ualbertabot", "zerg"), ("steamhammer", "terran"), ("steamhammer", "protoss"),
         ("steamhammer", "zerg"), ("mcrave", "terran"), ("mcrave", "protoss"), ("mcrave", "zerg"), ("stardust", "protoss"), ("zzzkbot", "zerg")}
MAPS = {"fighting_spirit", "circuit_breaker"}


def _load(p: Path) -> dict:
    return tomllib.loads(p.read_text(encoding="utf-8"))


def _plans(root: Path) -> Path:
    d = root / "plans"
    d.mkdir(exist_ok=True)
    return d


def _run(root: Path, name: str, plan_text: str, outcome) -> Path:
    run = root / "runs" / name
    (run / "replays").mkdir(parents=True)
    (run / "plan.toml").write_text(plan_text, encoding="utf-8")
    plan = tomllib.loads(plan_text)
    games = [m for m in plan["matchup"] for _ in range(m["games"])]
    rows = []
    for n, m in enumerate(games, start=1):
        o = outcome(n, m)
        if o is None:
            continue
        kind, replay = o
        rows.append(json.dumps({"game_id": n, "matchup": 0, "map": m["map"], "outcome": kind, "detail": None, "wall_s": 1}))
        if replay:
            (run / "replays" / f"g{n}.rep").write_bytes(b"rep")
    (run / "games.jsonl").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return run


def _ok(n, m):
    return ("Finished", True)


def _slot_counter(plan: dict) -> Counter:
    return Counter({(m["p1"]["name"], m["p1"]["race"], m["map"]): m["games"] for m in plan["matchup"]})


def test_iron_plan_composition_047_r6_ac6_020_r3():
    plan = _load(TRACKED)
    assert plan["name"] == "iron-botgen" and plan["save_replay"] is True
    assert plan["max_frames"] == 86400 and plan["wall_timeout_s"] == 7200
    assert "seed_base" not in plan and "same_seed" not in plan
    games = Counter()
    for m in plan["matchup"]:
        assert m["p0"] == IRON and m["p1"]["kind"] == "oss" and m["map"] in MAPS
        assert set(m) == {"map", "games", "p0", "p1"} and set(m["p1"]) == {"kind", "name", "race"}
        games[(m["p1"]["name"], m["p1"]["race"], m["map"])] += m["games"]
    assert games == Counter({(n, r, mp): 20 for n, r in CELLS for mp in MAPS})
    assert sum(games.values()) == 440 == len(plan["seeds"])
    text, seeds = ibp.render_main()
    assert TRACKED.read_text(encoding="utf-8") == text and plan["seeds"] == seeds


def test_iron_seeds_disjoint_047_r6_ac6_020_r20():
    plan = _load(TRACKED)
    block = rcp.iron_block()
    assert len(block) == 880 and len(ibp.seed_table()) == 880
    assert plan["seeds"] == [rcp.splitmix64(12_000_000 + (c * 2 + m) * 40 + k) >> 32 for c in range(11) for m in range(2) for k in range(1, 21)]
    assert len(set(plan["seeds"])) == 440 and set(plan["seeds"]) <= block
    tracked = set()
    for p in PLANS.rglob("*.toml"):
        if not p.name.startswith("iron_botgen"):
            tracked |= rcp.plan_seeds(p)
    assert len(tracked) > 1000
    assert not tracked & block, "no other plan in config/plans has an Iron seed, top-up seeds included"
    assert not rcp.reserved_seeds(skip_iron=True) & block
    assert block <= rcp.reserved_seeds(), "other generators keep out of the Iron block"
    assert not rcp.t1_ceiling_block() & block, "the 110 measurement games (t1_ceiling plans) are not reused"


def test_iron_generated_plans_have_no_comments_047_ac6(tmp_path):
    out = ibp.write_main(_plans(tmp_path))
    run = _run(tmp_path, "main", out.read_text(encoding="utf-8"), lambda n, m: ("Aborted", False) if n % 10 == 0 else _ok(n, m))
    _, top = ibp.write_topup(_plans(tmp_path), [run], 1)
    for p in (TRACKED, out, top):
        assert "#" not in p.read_text(encoding="utf-8"), p


def test_iron_topup_replaces_invalid_games_047_r6_ac6(tmp_path):
    text, main_seeds = ibp.render_main()
    bad = {1: ("Aborted", False), 2: ("Timeout", False), 3: ("Finished", False), 25: ("Stopped", False), 440: ("Aborted", True)}
    run = _run(tmp_path, "main", text, lambda n, m: bad.get(n, ("Finished", True)))
    (run / "replays" / "g7.rep").write_bytes(b"")
    s = ibp.status(ibp.collect([run]))
    assert (s.attempts, s.valid, s.invalid, s.pending, s.stop) == (440, 434, 6, 0, False)
    _, out = ibp.write_topup(_plans(tmp_path), [run], 1)
    assert out == tmp_path / "plans" / "iron_botgen_x1.toml"
    plan = _load(out)
    assert plan["name"] == "iron-botgen-x1" and plan["max_frames"] == 86400 and plan["wall_timeout_s"] == 7200 and plan["save_replay"] is True
    want = Counter({("ualbertabot", "terran", "fighting_spirit"): 4, ("ualbertabot", "terran", "circuit_breaker"): 1,
                    ("zzzkbot", "zerg", "circuit_breaker"): 1})
    assert _slot_counter(plan) == want and all(m["p0"] == IRON for m in plan["matchup"])
    seeds = plan["seeds"]
    assert seeds[:4] == [ibp.seed(0, 0, k) for k in range(21, 25)] and seeds[4] == ibp.seed(0, 1, 21) and seeds[5] == ibp.seed(10, 1, 21)
    assert not set(seeds) & set(main_seeds) and len(set(seeds)) == 6
    run2 = _run(tmp_path, "x1", out.read_text(encoding="utf-8"), lambda n, m: ("Aborted", False) if n == 1 else _ok(n, m))
    s2, out2 = ibp.write_topup(_plans(tmp_path), [run, run2], 2)
    assert (s2.attempts, s2.valid, s2.invalid) == (446, 439, 7)
    assert _load(out2)["seeds"] == [ibp.seed(0, 0, 25)]
    run3 = _run(tmp_path, "x2", out2.read_text(encoding="utf-8"), _ok)
    s3, out3 = ibp.write_topup(_plans(tmp_path), [run, run2, run3], 3)
    assert out3 is None and not s3.need and not s3.short and s3.valid == 440
    assert not (tmp_path / "plans" / "iron_botgen_x3.toml").exists()


def test_iron_topup_cap_reports_short_047_r6_ac6(tmp_path):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: ("Aborted", False) if n <= 20 else _ok(n, m))
    _, x1 = ibp.write_topup(_plans(tmp_path), [run], 1)
    assert _load(x1)["seeds"] == [ibp.seed(0, 0, k) for k in range(21, 41)]
    run1 = _run(tmp_path, "x1", x1.read_text(encoding="utf-8"), lambda n, m: _ok(n, m) if n <= 3 else ("Aborted", False))
    s, x2 = ibp.write_topup(_plans(tmp_path), [run, run1], 2)
    assert x2 is None, "the cell and map used its 40 attempts"
    assert s.short == {(0, 0): 17} and s.need == {(0, 0): 17}
    assert "SHORT: ualbertabot terran fighting_spirit: 17 games short after 40 attempts" in ibp.report(s)
    assert (s.attempts, s.invalid, s.stop) == (460, 37, False)


def test_iron_topup_partial_cap_047_r6_ac6(tmp_path):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: ("Aborted", False) if n <= 20 else _ok(n, m))
    _, x1 = ibp.write_topup(_plans(tmp_path), [run], 1)
    run1 = _run(tmp_path, "x1", x1.read_text(encoding="utf-8"), lambda n, m: ("Aborted", False) if n <= 15 else _ok(n, m))
    s, x2 = ibp.write_topup(_plans(tmp_path), [run, run1], 2)
    assert s.short == {(0, 0): 15} and s.need == {(0, 0): 15} and x2 is None


@pytest.mark.parametrize("invalid,stop", [(110, False), (111, True)])
def test_iron_stop_over_quarter_invalid_047_r12_ac6(tmp_path, invalid, stop):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: ("Timeout", False) if n <= invalid else _ok(n, m))
    s, out = ibp.write_topup(_plans(tmp_path), [run], 1)
    assert s.stop is stop and (s.attempts, s.invalid) == (440, invalid)
    assert (out is None) is stop
    r = subprocess.run([sys.executable, str(SCRIPT), "status", "--runs", str(run)], capture_output=True, text=True)
    assert r.returncode == (2 if stop else 0), r.stderr
    assert ("STOP" in r.stdout) is stop


def test_iron_stop_counts_partial_run_047_r12(tmp_path):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: None if n > 40 else ("Aborted", False) if n <= 11 else _ok(n, m))
    s = ibp.status(ibp.collect([run]))
    assert (s.attempts, s.invalid, s.pending, s.stop) == (40, 11, 400, True)
    with pytest.raises(AssertionError, match="not played yet"):
        ibp.write_topup(_plans(tmp_path), [run], 1)


def test_iron_runs_checked_047_r6(tmp_path):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "a", text, _ok)
    with pytest.raises(AssertionError, match="both"):
        ibp.collect([run, _run(tmp_path, "b", text, _ok)])
    with pytest.raises(AssertionError, match="conditions"):
        ibp.collect([_run(tmp_path, "c", text.replace("wall_timeout_s = 7200", "wall_timeout_s = 1800"), _ok)])
    with pytest.raises(AssertionError, match="belongs to"):
        ibp.collect([_run(tmp_path, "d", text.replace('name = "zzzkbot"', 'name = "ualbertabot"'), _ok)])
    with pytest.raises(AssertionError, match="not an Iron seed"):
        ibp.collect([_run(tmp_path, "e", text.replace(f" {ibp.seed(3, 1, 4)},", " 7,"), _ok)])
    for bad in (0, -1, 21, 41):
        with pytest.raises(AssertionError):
            ibp.write_topup(_plans(tmp_path), [run], bad)


def test_iron_writer_rejects_taken_seed_and_overwrite_047_r6_ac6(tmp_path):
    (_plans(tmp_path) / "clash.toml").write_text(
        f'name = "c"\nseeds = [{ibp.seed(5, 0, 33)}]\n[[matchup]]\nmap = "fighting_spirit"\ngames = 1\n'
        'p0 = { kind = "t0", race = "terran" }\np1 = { kind = "t0", race = "protoss" }\n', encoding="utf-8")
    with pytest.raises(AssertionError, match="another plan's"):
        ibp.write_main(_plans(tmp_path))
    (_plans(tmp_path) / "clash.toml").unlink()
    out = ibp.write_main(_plans(tmp_path))
    assert out.read_text(encoding="utf-8") == TRACKED.read_text(encoding="utf-8")
    assert ibp.write_main(_plans(tmp_path)).read_bytes() == out.read_bytes()
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: ("Aborted", False) if n in (1, 30) else _ok(n, m))
    _, x1 = ibp.write_topup(_plans(tmp_path), [run], 1)
    x1.write_text(x1.read_text(encoding="utf-8").replace("games = 1", "games = 2", 1), encoding="utf-8")
    with pytest.raises(AssertionError, match="refusing to overwrite"):
        ibp.write_topup(_plans(tmp_path), [run], 1)
    with pytest.raises(AssertionError, match="already in"):
        ibp.write_topup(_plans(tmp_path), [run], 2)


def test_iron_cli_047_r6(tmp_path):
    ok = subprocess.run([sys.executable, str(SCRIPT), "plan", "--out-dir", str(_plans(tmp_path))], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert (tmp_path / "plans" / "iron_botgen.toml").read_text(encoding="utf-8") == TRACKED.read_text(encoding="utf-8")
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: ("Aborted", False) if n == 21 else _ok(n, m))
    r = subprocess.run([sys.executable, str(SCRIPT), "topup", "--runs", str(run), "--part", "1", "--out-dir", str(_plans(tmp_path))],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert _load(tmp_path / "plans" / "iron_botgen_x1.toml")["seeds"] == [ibp.seed(0, 1, 21)]
    for bad in (["topup", "--runs", str(run)], ["status"], ["plan", "--runs", str(run)]):
        assert subprocess.run([sys.executable, str(SCRIPT), *bad], capture_output=True, text=True).returncode != 0, bad
