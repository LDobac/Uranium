import json
import os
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
LOST = ("Aborted", False, "hostd connection lost: reset")
IN_LIMIT = 3000
READ_FRAMES = ibp.replay_frames


@pytest.fixture(autouse=True)
def _frames(monkeypatch, tmp_path_factory):
    monkeypatch.setattr(ibp, "replay_frames", lambda rep: IN_LIMIT)
    monkeypatch.setenv("URANIUM_REPLAY_BIN", str(_fake_replay_bin(tmp_path_factory.mktemp("replay_bin"), IN_LIMIT)))


def _load(p: Path) -> dict:
    return tomllib.loads(p.read_text(encoding="utf-8"))


def _plans(root: Path) -> Path:
    d = root / "plans"
    d.mkdir(exist_ok=True)
    return d


def _run(root: Path, name: str, plan_text: str, outcome, done: bool = True) -> Path:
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
        kind, replay, *detail = o
        rows.append(json.dumps({"game_id": n, "matchup": 0, "map": m["map"], "outcome": kind, "detail": detail[0] if detail else None, "wall_s": 1}))
        if replay:
            (run / "replays" / f"g{n}.rep").write_bytes(b"rep")
    (run / "games.jsonl").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    if done:
        (run / "summary.md").write_text("done\n", encoding="utf-8")
    return run


def _ok(n, m):
    return ("Finished", True)


def _fake_replay_bin(root: Path, frames: int | None, out: str | None = None) -> Path:
    line = out if out is not None else f'{{"frames": {frames}}}'
    code = 1 if frames is None and out is None else 0
    if os.name == "nt":
        b = root / "fake_replay.cmd"
        b.write_text(f"@echo {line}\r\n@exit /b {code}\r\n", encoding="utf-8")
    else:
        b = root / "fake_replay"
        b.write_text(f"#!/bin/sh\necho '{line}'\nexit {code}\n", encoding="utf-8")
        b.chmod(0o755)
    return b


def _cli(*a, replay_bin: Path | None = None):
    env = dict(os.environ, URANIUM_REPLAY_BIN=str(replay_bin)) if replay_bin else None
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, a)], capture_output=True, text=True, env=env)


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
    assert len(block) == 1760 and len(ibp.seed_table()) == 1760, "80 seeds per cell and map"
    assert plan["seeds"] == [rcp.splitmix64(12_000_000 + (c * 2 + m) * 40 + k) >> 32 for c in range(11) for m in range(2) for k in range(1, 21)]
    assert ibp.seed(0, 0, 41) == rcp.splitmix64(12_000_000 + 881) >> 32 and ibp.seed(10, 1, 80) == rcp.splitmix64(12_000_000 + 1760) >> 32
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
    assert top.name == "iron_botgen_extra1.toml" and _load(top)["name"] == "iron-botgen-extra1"
    for p in (TRACKED, out, top):
        assert "#" not in p.read_text(encoding="utf-8"), p


def test_iron_topup_replaces_invalid_games_047_r6_ac6(tmp_path):
    text, main_seeds = ibp.render_main()
    bad = {1: ("Aborted", False), 2: ("Timeout", False), 3: ("Finished", False), 25: ("Stopped", False), 440: ("Aborted", True)}
    run = _run(tmp_path, "main", text, lambda n, m: bad.get(n, ("Finished", True)))
    (run / "replays" / "g7.rep").write_bytes(b"")
    s = ibp.status(ibp.collect([run]))
    assert (s.attempts, s.valid, s.invalid, s.unplayed, s.pending, s.stop) == (439, 434, 5, 1, 0, False)
    _, out = ibp.write_topup(_plans(tmp_path), [run], 1)
    assert out == tmp_path / "plans" / "iron_botgen_extra1.toml"
    plan = _load(out)
    assert plan["name"] == "iron-botgen-extra1" and plan["max_frames"] == 86400 and plan["wall_timeout_s"] == 7200 and plan["save_replay"] is True
    want = Counter({("ualbertabot", "terran", "fighting_spirit"): 4, ("ualbertabot", "terran", "circuit_breaker"): 1,
                    ("zzzkbot", "zerg", "circuit_breaker"): 1})
    assert _slot_counter(plan) == want and all(m["p0"] == IRON for m in plan["matchup"])
    seeds = plan["seeds"]
    assert seeds[:4] == [ibp.seed(0, 0, k) for k in range(21, 25)] and seeds[4] == ibp.seed(0, 1, 21) and seeds[5] == ibp.seed(10, 1, 21)
    assert not set(seeds) & set(main_seeds) and len(set(seeds)) == 6
    run2 = _run(tmp_path, "x1", out.read_text(encoding="utf-8"), lambda n, m: ("Aborted", False) if n == 1 else _ok(n, m))
    s2, out2 = ibp.write_topup(_plans(tmp_path), [run, run2], 2)
    assert (s2.attempts, s2.valid, s2.invalid) == (445, 439, 6)
    assert _load(out2)["seeds"] == [ibp.seed(0, 0, 25)]
    run3 = _run(tmp_path, "x2", out2.read_text(encoding="utf-8"), _ok)
    s3, out3 = ibp.write_topup(_plans(tmp_path), [run, run2, run3], 3)
    assert out3 is None and not s3.need and not s3.short and s3.valid == 440 and ibp.exit_code(s3) == 0
    assert not (tmp_path / "plans" / "iron_botgen_extra3.toml").exists()


def test_iron_topup_cap_reports_short_047_r6_ac6(tmp_path):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: ("Aborted", False) if n <= 20 else _ok(n, m))
    s0, x1 = ibp.write_topup(_plans(tmp_path), [run], 1)
    assert not s0.short and "SHORT" not in ibp.report(s0), "attempts are left: not short yet"
    assert _load(x1)["seeds"] == [ibp.seed(0, 0, k) for k in range(21, 41)]
    run1 = _run(tmp_path, "x1", x1.read_text(encoding="utf-8"), lambda n, m: _ok(n, m) if n <= 3 else ("Aborted", False))
    s, x2 = ibp.write_topup(_plans(tmp_path), [run, run1], 2)
    assert x2 is None, "the cell and map used its 40 attempts"
    assert s.short == {(0, 0): 17} and s.need == {(0, 0): 17} and ibp.exit_code(s) == ibp.EXIT_SHORT
    assert "SHORT: ualbertabot terran fighting_spirit: 17 valid games short, no attempt left (40 attempts or 80 reserved seeds used" in ibp.report(s)
    assert (s.attempts, s.invalid, s.stop) == (460, 37, False)
    r = _cli("status", "--runs", run, run1)
    assert r.returncode == ibp.EXIT_SHORT and "SHORT" in r.stdout, r.stderr


def test_iron_not_played_games_are_not_attempts_047_r6(tmp_path):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: LOST if n <= 20 else ("Stopped", False) if n == 21 else None if n == 22 else _ok(n, m))
    s, x1 = ibp.write_topup(_plans(tmp_path), [run], 1)
    assert (s.attempts, s.invalid, s.unplayed, s.stop) == (418, 0, 22, False)
    assert _load(x1)["seeds"] == [ibp.seed(0, 0, k) for k in range(21, 41)] + [ibp.seed(0, 1, 21), ibp.seed(0, 1, 22)]
    run1 = _run(tmp_path, "x1", x1.read_text(encoding="utf-8"), lambda n, m: ("Aborted", False))
    s1, x2 = ibp.write_topup(_plans(tmp_path), [run, run1], 2)
    assert (s1.attempts, s1.invalid, s1.unplayed) == (440, 22, 22) and not s1.short
    assert _load(x2)["seeds"][:20] == [ibp.seed(0, 0, k) for k in range(41, 61)], "the second seed half: 40 real attempts after 20 not played"
    run2 = _run(tmp_path, "x2", x2.read_text(encoding="utf-8"), lambda n, m: ("Aborted", False) if n <= 20 else _ok(n, m))
    s2, x3 = ibp.write_topup(_plans(tmp_path), [run, run1, run2], 3)
    assert s2.short == {(0, 0): 20} and x3 is None, "40 real attempts of the cell and map"


@pytest.mark.parametrize("invalid,stop", [(110, False), (111, True)])
def test_iron_stop_over_quarter_invalid_047_r12_ac6(tmp_path, invalid, stop):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: ("Timeout", False) if n <= invalid else _ok(n, m))
    s, out = ibp.write_topup(_plans(tmp_path), [run], 1)
    assert s.stop is stop and (s.attempts, s.invalid) == (440, invalid)
    assert (out is None) is stop
    r = _cli("status", "--runs", run)
    assert r.returncode == (ibp.EXIT_STOP if stop else 0), r.stderr
    assert ("STOP" in r.stdout) is stop


def test_iron_running_run_is_progress_only_047_r12(tmp_path):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: None if n > 40 else ("Aborted", False) if n <= 11 else ("Finished", False) if n == 40 else _ok(n, m),
               done=False)
    with (run / "games.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"game_id": 41, "outc')
    s = ibp.status(ibp.collect([run]))
    assert (s.attempts, s.invalid, s.pending, s.running, s.stop, s.short) == (39, 11, 401, 1, False, {})
    assert "progress only" in ibp.report(s) and ibp.exit_code(s) == 0
    r = _cli("status", "--runs", run)
    assert r.returncode == 0 and "STOP" not in r.stdout, r.stderr
    with pytest.raises(AssertionError, match="not ended"):
        ibp.write_topup(_plans(tmp_path), [run], 1)
    s_cut = ibp.status(ibp.collect([run], cut=[run]))
    assert (s_cut.attempts, s_cut.invalid, s_cut.unplayed, s_cut.stop) == (40, 12, 400, True), "cut for good: no record = not played"
    assert _cli("status", "--runs", run, "--cut", run).returncode == ibp.EXIT_STOP
    with pytest.raises(AssertionError, match="not in --runs"):
        ibp.collect([run], cut=[tmp_path])


def test_iron_cut_run_does_not_block_topup_047_r6(tmp_path):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: None if n > 400 else _ok(n, m), done=False)
    s, x1 = ibp.write_topup(_plans(tmp_path), [run], 1, cut=[run])
    assert (s.attempts, s.unplayed, s.stop) == (400, 40, False)
    assert _load(x1)["seeds"] == [ibp.seed(c, m, k) for c, m in ((10, 0), (10, 1)) for k in range(21, 41)]
    r = _cli("topup", "--runs", run, "--cut", run, "--part", "1", "--out-dir", _plans(tmp_path))
    assert r.returncode == 0, r.stderr


def test_iron_broken_middle_line_and_stale_replay_047_r6(tmp_path):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "a", text, _ok)
    lines = (run / "games.jsonl").read_text(encoding="utf-8").splitlines()
    lines[3] = lines[3][:10]
    (run / "games.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="line 4 is broken"):
        ibp.collect([run])
    run2 = _run(tmp_path, "b", text, _ok)
    t = (run2 / "plan.toml").stat().st_mtime
    os.utime(run2 / "replays" / "g5.rep", (t - 3600, t - 3600))
    with pytest.raises(AssertionError, match="new folder per run"):
        ibp.collect([run2])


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
    for bad in (0, -1, 61, 81):
        with pytest.raises(AssertionError):
            ibp.write_topup(_plans(tmp_path), [run], bad)


def test_iron_writer_rejects_taken_seed_and_overwrite_047_r6_ac6(tmp_path):
    (_plans(tmp_path) / "clash.toml").write_text(
        f'name = "c"\nseeds = [{ibp.seed(5, 0, 63)}]\n[[matchup]]\nmap = "fighting_spirit"\ngames = 1\n'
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
    ok = _cli("plan", "--out-dir", _plans(tmp_path))
    assert ok.returncode == 0, ok.stderr
    assert (tmp_path / "plans" / "iron_botgen.toml").read_text(encoding="utf-8") == TRACKED.read_text(encoding="utf-8")
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: ("Aborted", False) if n == 21 else _ok(n, m) if n <= 20 else None)
    r = _cli("topup", "--runs", run, "--part", "1", "--out-dir", _plans(tmp_path), replay_bin=_fake_replay_bin(tmp_path, IN_LIMIT))
    assert r.returncode == 0, r.stderr
    seeds = _load(tmp_path / "plans" / "iron_botgen_extra1.toml")["seeds"]
    assert len(seeds) == 420 and seeds[:20] == [ibp.seed(0, 1, k) for k in range(21, 41)]
    for bad in (["topup", "--runs", run], ["status"], ["plan", "--runs", run]):
        assert _cli(*bad).returncode != 0, bad


def test_iron_replay_longer_than_max_frames_is_invalid_047_r6(tmp_path, monkeypatch):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, _ok)
    long = {run / "replays" / "g3.rep": ibp.MAX_FRAMES + 1}
    monkeypatch.setattr(ibp, "replay_frames", lambda rep: long.get(rep, ibp.MAX_FRAMES))
    s = ibp.status(ibp.collect([run]))
    assert (s.valid, s.invalid, s.over) == (439, 1, 1), "a replay of exactly max_frames is a valid draw, one frame more is invalid"
    assert s.need == {(0, 0): 1}
    assert "1 invalid games have a replay longer than max_frames 86400" in ibp.report(s)
    _, out = ibp.write_topup(_plans(tmp_path), [run], 1)
    assert _load(out)["seeds"] == [ibp.seed(0, 0, 21)]


def test_iron_status_cli_reads_replay_frames_047_r6(tmp_path):
    text, _ = ibp.render_main()
    few = _run(tmp_path, "few", text, lambda n, m: _ok(n, m) if n <= 20 else None)
    ok = _cli("status", "--runs", few, replay_bin=_fake_replay_bin(tmp_path, ibp.MAX_FRAMES))
    assert ok.returncode == 0 and "(valid 20, invalid 0," in ok.stdout, ok.stdout + ok.stderr
    run = _run(tmp_path, "main", text, _ok)
    over = tmp_path / "over"
    over.mkdir()
    bad = _cli("status", "--runs", run, replay_bin=_fake_replay_bin(over, ibp.MAX_FRAMES + 1))
    assert bad.returncode == ibp.EXIT_STOP and "invalid 440" in bad.stdout, bad.stdout + bad.stderr


def test_iron_unreadable_replay_stops_status_047_r6(tmp_path, monkeypatch):
    rep = tmp_path / "g1.rep"
    rep.write_bytes(b"rep")
    monkeypatch.setenv("URANIUM_REPLAY_BIN", str(tmp_path / "missing" / "uranium-replay"))
    with pytest.raises(SystemExit, match="cargo build --release -p uranium-replay"):
        READ_FRAMES(rep)
    for name, frames, out, why in (("fail", None, None, "inspect failed"), ("junk", None, "{}", "printed no frames")):
        d = tmp_path / name
        d.mkdir()
        monkeypatch.setenv("URANIUM_REPLAY_BIN", str(_fake_replay_bin(d, frames, out)))
        with pytest.raises(SystemExit, match=why):
            READ_FRAMES(rep)
    monkeypatch.setenv("URANIUM_REPLAY_BIN", str(_fake_replay_bin(tmp_path, ibp.MAX_FRAMES)))
    assert READ_FRAMES(rep) == ibp.MAX_FRAMES


def test_valid_games_match_the_iron_build_047_ac9(tmp_path, monkeypatch):
    text, _ = ibp.render_main()
    run = _run(tmp_path, "main", text, lambda n, m: None)
    (run / "games.jsonl").write_bytes((ROOT / "tests" / "fixtures" / "iron_games_047_ac9.jsonl").read_bytes())
    for n in range(1, 10):
        (run / "replays" / f"g{n}.rep").write_bytes(b"rep")
    read = []
    monkeypatch.setattr(ibp, "replay_frames", lambda rep: read.append(rep.name) or IN_LIMIT)
    st = ibp.collect([run])
    assert sorted(read) == ["g1.rep", "g4.rep"] and st.valid == {(0, 0): 2}, "the same valid set as the Rust build test (lobby.rs, driver.rs)"
    assert st.invalid == {(0, 0): 3}, "games 2, 3, 5; game 6 Stopped is not played"
