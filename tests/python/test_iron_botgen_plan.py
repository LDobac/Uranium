import hashlib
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


MASS_CELLS = {("steamhammer", "protoss"), ("steamhammer", "terran"), ("steamhammer", "zerg"), ("zzzkbot", "zerg"),
              ("mcrave", "protoss"), ("mcrave", "terran"), ("mcrave", "zerg")}
MASS_TRACKED = [PLANS / f"iron_mass_p{p:02d}.toml" for p in range(1, 11)]


def _seed_hash(seeds) -> str:
    return hashlib.sha256(",".join(map(str, sorted(seeds))).encode()).hexdigest()


def _lf(p: Path) -> bytes:
    return p.read_bytes().replace(b"\r\n", b"\n")


def _mass_runs(root: Path, outcome=_ok, done=True) -> list[Path]:
    return [_run(root, f"p{p:02d}", ibp.render_part(p)[0], outcome, done) for p in range(1, 11)]


def test_iron_mass_seed_block_047_r15_ac13():
    seeds = rcp.iron_mass_seeds()
    assert len(seeds) == len(set(seeds)) == 14 * 1720 == rcp.IRON_MASS_SIZE
    assert rcp.IRON_MASS_SKIP == (4865, 16972, 20701) and (seeds[0], seeds[-1]) == (4156985563, 348206261)
    assert hashlib.sha256(",".join(map(str, seeds)).encode()).hexdigest() == "af48ab92eccae04112f9e4a97268751f0b9ceecc6256758f065b946b0029c64e", "the block is fixed"
    old = rcp.reserved_seeds(skip_iron_mass=True)
    assert (len(old), _seed_hash(old)) == (141076, "9cc707b43b61ebd8677e4b1d8f2355034cb3acb14e95caccf79056c3936c7162"), "the blocks reserved before 047-R15 are unchanged"
    skip = rcp.iron_mass_skip_set()
    assert rcp.iron_mass_walk(skip) == (seeds, rcp.IRON_MASS_SKIP), "the fixed skips are the values taken when the block was made"
    assert all(rcp.splitmix64(rcp.IRON_MASS_SEED_KEY + n) >> 32 in skip for n in rcp.IRON_MASS_SKIP)
    block = rcp.iron_mass_block()
    assert not block & skip and not block & rcp.iron_block()
    assert rcp.reserved_seeds() == old | block and block <= rcp.reserved_seeds(skip_iron=True)
    tracked = set()
    for p in PLANS.rglob("*.toml"):
        if not p.name.startswith("iron_mass"):
            tracked |= rcp.plan_seeds(p)
    assert len(tracked) > 1000 and not tracked & block, "no other plan in config/plans has a mass seed"
    assert set(ibp.seed_table(ibp.MASS)) == block


def test_iron_existing_plans_unchanged_047_ac13(tmp_path):
    out = ibp.write_main(_plans(tmp_path))
    assert out.read_bytes() == _lf(TRACKED) == ibp.render_main()[0].encode("utf-8")
    extra = PLANS / "iron_botgen_extra1.toml"
    plan = _load(extra)
    table = ibp.seed_table()
    blocks, it = [], iter(plan["seeds"])
    for m in plan["matchup"]:
        ks = [table[next(it)] for _ in range(m["games"])]
        c, mi = ks[0][:2]
        assert all(k[:2] == (c, mi) for k in ks)
        blocks.append((c, mi, [k[2] for k in ks]))
    assert ibp.render("iron-botgen-extra1", blocks)[0] == extra.read_text(encoding="utf-8")
    assert all(k > ibp.GAMES for _, _, ks in blocks for k in ks)


def test_iron_mass_part_plans_047_r15_ac13():
    from uranium import _core

    all_seeds, per_slot = [], Counter()
    table = ibp.seed_table(ibp.MASS)
    for p, path in enumerate(MASS_TRACKED, start=1):
        text = path.read_text(encoding="utf-8")
        assert text == ibp.render_part(p)[0] and "#" not in text, path
        plan = _load(path)
        assert plan["name"] == f"iron-mass-p{p:02d}" and plan["save_replay"] is True
        assert plan["max_frames"] == 86400 and plan["wall_timeout_s"] == 7200
        assert len(plan["seeds"]) == len(plan["matchup"]) == 602
        slots = []
        for m in plan["matchup"]:
            assert m["games"] == 1 and m["p0"] == IRON and m["map"] in MAPS
            assert set(m) == {"map", "games", "p0", "p1"} and m["p1"]["kind"] == "oss"
            slots.append((m["p1"]["name"], m["p1"]["race"], m["map"]))
        assert set(slots) == {(n, r, mp) for n, r in MASS_CELLS for mp in MAPS}
        assert Counter(slots) == Counter({s: 43 for s in set(slots)}), "43 games per cell and map in a part"
        assert all(slots[i] == slots[i % 14] for i in range(602)) and len(set(slots[:14])) == 14, "cells and maps take turns one game each"
        for s, slot in zip(plan["seeds"], slots):
            c, mi, k = table[s]
            assert (*ibp.MASS_CELLS[c], ibp.MAPS[mi]) == slot and (p - 1) * 43 < k <= p * 43
        per_slot.update(slots)
        all_seeds += plan["seeds"]
        assert _core.plan_models(str(path)) == [], "the runner reads the plan (no model player)"
    assert len(all_seeds) == len(set(all_seeds)) == 6020 and set(per_slot.values()) == {430}
    assert set(all_seeds) <= rcp.iron_mass_block()
    others = set()
    for p in PLANS.rglob("*.toml"):
        if p not in MASS_TRACKED:
            others |= rcp.plan_seeds(p)
    assert not set(all_seeds) & (others | rcp.reserved_seeds(skip_iron_mass=True)), "disjoint from every other plan and reserved block, the Iron block included"


def test_iron_mass_plan_cli_047_r15_ac13(tmp_path):
    r = _cli("mass-plan", "--out-dir", _plans(tmp_path))
    assert r.returncode == 0, r.stderr
    for path in MASS_TRACKED:
        assert (tmp_path / "plans" / path.name).read_bytes() == _lf(path)
    assert _cli("mass-plan", "--out-dir", _plans(tmp_path)).returncode == 0, "writing the same parts again is allowed"
    p = tmp_path / "plans" / "iron_mass_p03.toml"
    p.write_text(p.read_text(encoding="utf-8").replace("games = 1", "games = 2", 1), encoding="utf-8")
    bad = _cli("mass-plan", "--out-dir", _plans(tmp_path))
    assert bad.returncode != 0 and "refusing to overwrite" in bad.stderr


def _first_slot_bad(per_part: int):
    return lambda n, m: ("Aborted", False) if (n - 1) % 14 == 0 and (n - 1) // 14 < per_part else _ok(n, m)


def test_iron_mass_topup_seeds_047_r15_ac13(tmp_path):
    first = ("steamhammer", "protoss", "fighting_spirit")
    runs = _mass_runs(tmp_path, _first_slot_bad(9))
    s = ibp.status(ibp.collect(runs, kind=ibp.MASS), ibp.MASS)
    assert (s.attempts, s.valid, s.invalid, s.stop, s.short, s.stopped) == (6020, 5930, 90, False, {}, {})
    assert s.need == {(0, 0): 90}
    later = _plans(tmp_path) / "iron_mass_p11.toml"
    later.write_text(ibp.render("iron-mass-p11", [(c, m, list(range(431, 474))) for c in range(7) for m in range(2)], ibp.MASS)[0], encoding="utf-8")
    _, x1 = ibp.write_topup(_plans(tmp_path), runs, 1, kind=ibp.MASS)
    assert x1 == tmp_path / "plans" / "iron_mass_extra1.toml" and "#" not in x1.read_text(encoding="utf-8")
    plan = _load(x1)
    assert plan["name"] == "iron-mass-extra1" and plan["max_frames"] == 86400 and plan["wall_timeout_s"] == 7200 and plan["save_replay"] is True
    assert plan["seeds"] == [ibp.seed(0, 0, k, ibp.MASS) for k in range(1720, 1630, -1)], "top-up seeds from the top of the slot: a part plan added later keeps its seeds"
    assert _slot_counter(plan) == Counter({first: 90})
    assert not set(plan["seeds"]) & (rcp.reserved_seeds(skip_iron_mass=True) | set().union(*(rcp.plan_seeds(p) for p in [*MASS_TRACKED, later])))
    later.unlink()
    x1.unlink()
    assert ibp.write_topup(_plans(tmp_path), runs, 1, kind=ibp.MASS)[1].read_text(encoding="utf-8") == ibp.render("iron-mass-extra1", [(0, 0, list(range(1720, 1630, -1)))], ibp.MASS)[0], \
        "the same state gives the same top-up seeds with or without a later plan"
    x1run = _run(tmp_path, "x1", x1.read_text(encoding="utf-8"), lambda n, m: ("Stopped", False))
    s2, x2 = ibp.write_topup(_plans(tmp_path), runs + [x1run], 2, kind=ibp.MASS)
    assert (s2.attempts, s2.unplayed) == (6020, 90) and _load(x2)["seeds"] == [ibp.seed(0, 0, k, ibp.MASS) for k in range(1630, 1540, -1)], "games not played are not attempts"
    x2run = _run(tmp_path, "x2", x2.read_text(encoding="utf-8"), lambda n, m: ("Timeout", False))
    s3, x3 = ibp.write_topup(_plans(tmp_path), runs + [x1run, x2run], 3, kind=ibp.MASS)
    assert x3 is None and s3.stopped == {(0, 0): (180, 520)} and not s3.short and not s3.stop and ibp.exit_code(s3) == 0
    assert "CELL STOP: steamhammer protoss fighting_spirit: invalid 180 of 520 attempts in ended runs" in ibp.report(s3)
    with pytest.raises(AssertionError):
        ibp.write_topup(_plans(tmp_path), runs, 1291, kind=ibp.MASS)


def test_iron_mass_attempt_cap_047_r15_ac13():
    st = ibp.Slots(seeds={(0, 0): set(range(1, 861))}, valid={(0, 0): 300}, invalid={(0, 0): 560})
    s = ibp.status(st, ibp.MASS)
    assert s.short == {(0, 0): 130} and all(t[:2] != (0, 0) for t in s.topup)
    assert "SHORT: steamhammer protoss fighting_spirit: 130 valid games short, no attempt left (860 attempts or 1720 reserved seeds used, 047-R15 4)" in ibp.report(s)
    st.invalid[(0, 0)] = 559
    s = ibp.status(st, ibp.MASS)
    assert not s.short and s.topup[0] == (0, 0, [1720])


@pytest.mark.parametrize("bad,stopped", [(10, False), (11, True)])
def test_iron_mass_cell_stop_ended_runs_047_r15_ac13(tmp_path, bad, stopped):
    p01 = _run(tmp_path, "p01", ibp.render_part(1)[0], _first_slot_bad(bad))
    p02 = _run(tmp_path, "p02", ibp.render_part(2)[0], lambda n, m: ("Aborted", False) if (n - 1) % 14 == 1 else None, done=False)
    s = ibp.status(ibp.collect([p01, p02], kind=ibp.MASS), ibp.MASS)
    assert s.stopped == ({(0, 0): (bad, 43)} if stopped else {}), "ended runs only: the running part's 43 bad games of one slot do not stop it"
    assert ("CELL STOP" in ibp.report(s)) is stopped and not s.stop and ibp.exit_code(s) == 0


@pytest.mark.parametrize("tried,bad,stopped", [(39, 10, False), (40, 10, False), (40, 11, True)])
def test_iron_mass_cell_stop_needs_40_attempts_047_r15_ac13(tmp_path, tried, bad, stopped):
    run = _run(tmp_path, "p01", ibp.render_part(1)[0],
               lambda n, m: ("Aborted", False) if (n - 1) % 14 == 0 and (n - 1) // 14 < bad else None if (n - 1) % 14 == 0 and (n - 1) // 14 >= tried else _ok(n, m))
    s = ibp.status(ibp.collect([run], kind=ibp.MASS), ibp.MASS)
    assert ibp.collect([run], kind=ibp.MASS).done_invalid[(0, 0)] == bad and s.attempts == 602 - (43 - tried)
    assert ((0, 0) in s.stopped) is stopped


def test_iron_mass_cell_stays_stopped_047_r15_ac13(tmp_path):
    plans = _plans(tmp_path)
    ibp.write_parts(plans)
    tracked = {p: (plans / f"iron_mass_p{p:02d}.toml").read_bytes() for p in range(1, 11)}
    p01 = _run(tmp_path, "p01", ibp.render_part(1)[0], _first_slot_bad(11))
    p02 = _run(tmp_path, "p02", ibp.render_part(2)[0], _ok)
    s = ibp.status(ibp.collect([p01, p02], kind=ibp.MASS), ibp.MASS)
    assert s.stopped == {(0, 0): (11, 86)}, "stopped when p01 ended (11 of 43); p02's valid games (11 of 86) do not lift it"
    first = ("steamhammer", "protoss", "fighting_spirit")
    runs = [p01, p02]
    for p in range(3, 11):
        out, drop = ibp.write_run_plan(p, tmp_path / "run_plans" / f"iron_mass_p{p:02d}.toml", runs, plans=plans)
        plan = _load(out)
        assert drop == {(0, 0)} and len(plan["seeds"]) == 559 and first not in _slot_counter(plan) and plan["name"] == f"iron-mass-p{p:02d}"
        assert set(plan["seeds"]) < set(ibp.render_part(p)[1])
        runs.append(_run(tmp_path, f"p{p:02d}", out.read_text(encoding="utf-8"),
                         lambda n, m: ("Aborted", False) if p == 3 and n == 1 else _ok(n, m)))
    assert {p: (plans / f"iron_mass_p{p:02d}.toml").read_bytes() for p in range(1, 11)} == tracked, "the tracked part plans are never rewritten"
    s = ibp.status(ibp.collect(runs, kind=ibp.MASS), ibp.MASS)
    assert (0, 0) in s.stopped and not s.short and not s.stop and ibp.exit_code(s) == 0
    r = _cli("mass-status", "--runs", *runs)
    assert r.returncode == 0 and "CELL STOP: steamhammer protoss fighting_spirit" in r.stdout, r.stdout + r.stderr
    s, x1 = ibp.write_topup(plans, runs, 1, kind=ibp.MASS)
    assert _slot_counter(_load(x1)) == Counter({("steamhammer", "protoss", "circuit_breaker"): 1}), "the top-up leaves the stopped cell and map out"


def test_iron_mass_run_plan_047_r15_ac13(tmp_path):
    plans = _plans(tmp_path)
    ibp.write_parts(plans)
    out = tmp_path / "run_plans" / "p04.toml"
    ibp.write_run_plan(1, out, plans=plans)
    assert out.read_bytes() == _lf(PLANS / "iron_mass_p01.toml"), "part 1 without runs: the tracked part"
    p01 = _run(tmp_path, "p01", ibp.render_part(1)[0], _ok)
    r = _cli("mass-plan", "--part", "4", "--runs", p01, "--out", out, "--out-dir", plans)
    assert r.returncode == 0 and out.read_bytes() == _lf(PLANS / "iron_mass_p04.toml"), r.stderr
    assert _cli("mass-plan", "--part", "4", "--out-dir", plans).returncode != 0, "--part needs --out"
    assert _cli("mass-plan", "--runs", p01, "--out-dir", plans).returncode != 0, "--runs goes with --part"
    with pytest.raises(AssertionError, match="outside"):
        ibp.write_run_plan(4, plans / "x.toml", plans=plans)
    bad = _run(tmp_path, "p01b", ibp.render_part(1)[0].replace('name = "iron-mass-p01"', 'name = "iron-mass-p02"'), _ok)
    with pytest.raises(AssertionError, match="seeds outside iron_mass_p02"):
        ibp.collect([bad], kind=ibp.MASS)
    p = plans / "iron_mass_p03.toml"
    p.write_text(p.read_text(encoding="utf-8").replace("games = 1", "games = 2", 1), encoding="utf-8")
    r = _cli("mass-plan", "--out-dir", plans)
    assert r.returncode != 0 and "mass-plan --part K" in r.stderr and "use another --part" not in r.stderr


def test_iron_mass_topup_seed_cap_047_r15(tmp_path):
    runs = _mass_runs(tmp_path, lambda n, m: ("Aborted", False) if n <= 140 and (n - 1) % 14 == 0 else _ok(n, m))
    st = ibp.collect(runs, kind=ibp.MASS)
    assert st.invalid == {(0, 0): 100}
    st.seeds[(0, 0)] |= set(range(431, 1721))
    s = ibp.status(st, ibp.MASS)
    assert s.short == {(0, 0): 100} and not s.topup, "no reserved seed left before 860 attempts: short"


def test_iron_mass_topup_after_all_parts_047_r15(tmp_path):
    runs = _mass_runs(tmp_path)
    with pytest.raises(AssertionError, match="iron_mass_p07"):
        ibp.write_topup(_plans(tmp_path), runs[:6] + runs[7:], 1, kind=ibp.MASS)
    s, x = ibp.write_topup(_plans(tmp_path), runs, 1, kind=ibp.MASS)
    assert x is None and s.valid == 6020 and not s.need and ibp.exit_code(s) == 0


@pytest.mark.parametrize("invalid,stop", [(150, False), (151, True)])
def test_iron_mass_stop_counts_ended_runs_047_r15_ac13(tmp_path, invalid, stop):
    ended = _run(tmp_path, "p01", ibp.render_part(1)[0], lambda n, m: ("Timeout", False) if n <= invalid else _ok(n, m))
    running = _run(tmp_path, "p02", ibp.render_part(2)[0], lambda n, m: ("Aborted", False) if n <= 300 else None, done=False)
    s = ibp.status(ibp.collect([ended, running], kind=ibp.MASS), ibp.MASS)
    assert (s.attempts, s.invalid, s.done_attempts, s.done_invalid, s.running) == (902, invalid + 300, 602, invalid, 1)
    assert s.stop is stop and not s.short, "the stop verdict counts ended runs only, no short verdict while a run goes on"
    assert "ended runs only" in ibp.report(s) and ("STOP: invalid games" in ibp.report(s)) is stop
    r = _cli("mass-status", "--runs", ended, running)
    assert r.returncode == (ibp.EXIT_STOP if stop else 0), r.stdout + r.stderr
    old = ibp.status(ibp.collect([_run(tmp_path, "botgen", ibp.render_main()[0], lambda n, m: ("Timeout", False) if n <= 200 else None, done=False)]))
    assert not old.stop, "the 440-game status keeps no stop verdict while a run goes on (047-R12)"


def test_iron_mass_and_botgen_runs_apart_047_r15(tmp_path):
    part = _run(tmp_path, "p01", ibp.render_part(1)[0], _ok)
    main = _run(tmp_path, "main", ibp.render_main()[0], _ok)
    with pytest.raises(AssertionError, match="not an Iron seed"):
        ibp.collect([part])
    with pytest.raises(AssertionError, match="not an Iron mass seed"):
        ibp.collect([main], kind=ibp.MASS)
    with pytest.raises(AssertionError, match="in --runs twice"):
        ibp.collect([part, _run(tmp_path, "p01b", ibp.render_part(1)[0], _ok)], kind=ibp.MASS)
    r = _cli("mass-status", "--runs", part)
    assert r.returncode == 0 and "(valid 602, invalid 0," in r.stdout, r.stdout + r.stderr


def test_iron_mass_run_plan_refuses_047_r15_ac13(tmp_path):
    plans = _plans(tmp_path)
    out = tmp_path / "run_plans" / "p03.toml"
    for p in (2, 4, 10):
        with pytest.raises(AssertionError, match="needs --runs"):
            ibp.write_run_plan(p, out, plans=plans)
    r = _cli("mass-plan", "--part", "3", "--out", out, "--out-dir", plans)
    assert r.returncode != 0 and "needs --runs" in r.stderr and "config/plans/iron_mass_p03.toml" in r.stderr and not out.exists(), r.stderr
    p01 = _run(tmp_path, "p01", ibp.render_part(1)[0], _ok)
    p03 = _run(tmp_path, "p03", ibp.render_part(3)[0], lambda n, m: None, done=False)
    with pytest.raises(AssertionError, match="iron_mass_p01 is already in --runs"):
        ibp.write_run_plan(1, out, [p01], plans=plans)
    r = _cli("mass-plan", "--part", "3", "--runs", p01, p03, "--out", out, "--out-dir", plans)
    assert r.returncode != 0 and "iron_mass_p03 is already in --runs" in r.stderr and "leave its cut-off folder out" in r.stderr and not out.exists(), r.stderr
    r = _cli("mass-plan", "--part", "3", "--runs", p01, "--out", out, "--out-dir", plans)
    assert r.returncode == 0 and out.read_bytes() == _lf(PLANS / "iron_mass_p03.toml"), r.stderr


END_T = 2_000_000_000.0


def _ended_at(run: Path, t: float, name: str = "summary.md") -> Path:
    os.utime(run / name, (t, t))
    return run


@pytest.mark.parametrize("bad_first", [True, False])
def test_iron_mass_cell_stop_follows_end_time_047_r15_ac13(tmp_path, bad_first):
    t = END_T
    bad_name, good_name = ("p02", "p01") if bad_first else ("p01", "p02")
    bad = _run(tmp_path, bad_name, ibp.render_part(int(bad_name[1:]))[0], _first_slot_bad(11))
    good = _run(tmp_path, good_name, ibp.render_part(int(good_name[1:]))[0], _ok)
    _ended_at(bad, t if bad_first else t + 100)
    _ended_at(good, t + 100 if bad_first else t)
    runs = [good, bad] if bad_first else [bad, good]
    s = ibp.status(ibp.collect(runs, kind=ibp.MASS), ibp.MASS)
    assert s.stopped == ({(0, 0): (11, 86)} if bad_first else {}), \
        "bad part ended first: 11 of 43 stops the cell; good part ended first: 11 of 86 does not (the run listed or named first ends last)"
    p03 = tmp_path / "run_plans" / "p03.toml"
    _, drop = ibp.write_run_plan(3, p03, runs, plans=_plans(tmp_path))
    assert drop == ({(0, 0)} if bad_first else frozenset())


def test_iron_mass_part_without_cell_stops_it_047_r15_ac13(tmp_path):
    p01 = _run(tmp_path, "p01", ibp.render_part(1, frozenset({(3, 1)}))[0], _ok)
    st = ibp.collect([p01], kind=ibp.MASS)
    assert st.part_slots == {1: {(c, m) for c in range(7) for m in range(2)} - {(3, 1)}}
    s = ibp.status(st, ibp.MASS)
    assert s.stopped == {(3, 1): (0, 0)} and s.done_invalid == 0 and not s.stop, "no invalid game: only the part plan that ran without it stops it"
    assert "CELL STOP: zzzkbot zerg circuit_breaker: invalid 0 of 0 attempts" in ibp.report(s)
    out, drop = ibp.write_run_plan(2, tmp_path / "run_plans" / "p02.toml", [p01], plans=_plans(tmp_path))
    assert drop == {(3, 1)} and ("zzzkbot", "zerg", "circuit_breaker") not in _slot_counter(_load(out)) and len(_load(out)["seeds"]) == 559


@pytest.mark.parametrize("cut_first", [True, False])
def test_iron_mass_cut_run_ends_at_games_log_047_r15_ac13(tmp_path, cut_first):
    t = END_T
    cut = _run(tmp_path, "p01", ibp.render_part(1)[0], _first_slot_bad(11), done=False)
    good = _run(tmp_path, "p02", ibp.render_part(2)[0], _ok)
    _ended_at(cut, t - 1000, "plan.toml")
    for rep in (cut / "replays").iterdir():
        os.utime(rep, (t - 500, t - 500))
    _ended_at(cut, t if cut_first else t + 200, "games.jsonl")
    _ended_at(good, t + 100)
    st = ibp.collect([cut, good], cut=[cut], kind=ibp.MASS)
    assert not st.running and sorted(e[0] for e in st.ended) == sorted([t if cut_first else t + 200, t + 100])
    s = ibp.status(st, ibp.MASS)
    assert s.stopped == ({(0, 0): (11, 86)} if cut_first else {}), "a cut run without summary.md ends at its games.jsonl time, not its plan.toml time"
    assert ibp.status(ibp.collect([cut, good], kind=ibp.MASS), ibp.MASS).stopped == {}, "a run not ended is not in the cell stop verdict"


def test_iron_mass_end_tie_ignores_path_form_047_r15_ac13(tmp_path, monkeypatch):
    t = END_T
    good = _ended_at(_run(tmp_path, "p01", ibp.render_part(1)[0], _ok), t)
    bad = _ended_at(_run(tmp_path, "p02", ibp.render_part(2)[0], _first_slot_bad(11)), t)
    monkeypatch.chdir(tmp_path)
    rel_good, rel_bad = good.relative_to(tmp_path), bad.relative_to(tmp_path)
    forms = ([good, bad], [bad, good], [rel_good, bad], [bad, rel_good], [good, rel_bad], [rel_bad, rel_good])
    got = [ibp.stopped_slots(ibp.collect(runs, kind=ibp.MASS), ibp.MASS) for runs in forms]
    assert got == [{}] * len(forms), "the same end time: the resolved path breaks the tie, whatever the order or path form of --runs"


QUARANTINED = ("Rejected", False, "configuration quarantined after 3 aborts: zzzkbot zerg fighting_spirit")


def _first_slot(plan: dict):
    return lambda n, m: plan.get((n - 1) // 14, ("Finished", True)) if (n - 1) % 14 == 0 else _ok(n, m)


def test_iron_mass_quarantined_games_not_attempts_047_r15_ac13(tmp_path):
    p01 = _run(tmp_path, "p01", ibp.render_part(1)[0], _first_slot({i: ("Aborted", False) if i < 3 else QUARANTINED for i in range(24)}))
    p02 = _run(tmp_path, "p02", ibp.render_part(2)[0], _first_slot({i: ("Aborted", False) for i in range(4)}))
    st = ibp.collect([p01, p02], kind=ibp.MASS)
    assert (st.valid[(0, 0)], st.invalid[(0, 0)], st.rejected, st.attempts((0, 0))) == (58, 7, {(0, 0): 21}, 65)
    s = ibp.status(st, ibp.MASS)
    assert s.stopped == {} and not s.stop and ibp.exit_code(s) == 0, "7 invalid of 22 + 43 attempts: the 21 rejected games are no attempts"
    assert (s.done_attempts, s.done_invalid, s.attempts, s.invalid) == (1183, 7, 1183, 7)
    assert s.need[(0, 0)] == 430 - 58 and [len(ks) for c, m, ks in s.topup if (c, m) == (0, 0)] == [372], "rejected games are missing valid games"
    assert "REJECTED: steamhammer protoss fighting_spirit 21: games hostd rejected" in ibp.report(s)
    r = _cli("mass-status", "--runs", p01, p02)
    assert r.returncode == 0 and "REJECTED: steamhammer protoss fighting_spirit 21" in r.stdout and "CELL STOP" not in r.stdout, r.stdout + r.stderr


def test_iron_mass_other_invalid_unchanged_047_r15_ac13(tmp_path):
    other = ("Rejected", False, "control version 1 != 2")
    p01 = _run(tmp_path, "p01", ibp.render_part(1)[0], _first_slot({i: ("Aborted", False) if i < 3 else other for i in range(24)}))
    s = ibp.status(ibp.collect([p01], kind=ibp.MASS), ibp.MASS)
    assert s.rejected == {} and s.stopped == {(0, 0): (24, 43)} and "REJECTED" not in ibp.report(s), "only the quarantine record is left out of the attempts"
    p01q = _run(tmp_path, "p01q", ibp.render_part(1)[0], _first_slot({i: ("Aborted", False) if i < 11 else QUARANTINED for i in range(13)}))
    s = ibp.status(ibp.collect([p01q], kind=ibp.MASS), ibp.MASS)
    assert s.rejected == {(0, 0): 2} and s.stopped == {(0, 0): (11, 41)}, "11 aborted of 41 attempts still stops the cell and map"
    p01n = _run(tmp_path, "p01n", ibp.render_part(1)[0], _first_slot({i: ("Aborted", False) for i in range(11)}))
    s = ibp.status(ibp.collect([p01n], kind=ibp.MASS), ibp.MASS)
    assert s.rejected == {} and s.stopped == {(0, 0): (11, 43)} and "REJECTED" not in ibp.report(s)


def test_iron_botgen_quarantined_still_invalid_047_r15_ac13(tmp_path):
    run = _run(tmp_path, "main", ibp.render_main()[0], lambda n, m: QUARANTINED if n <= 5 else _ok(n, m))
    s = ibp.status(ibp.collect([run]))
    assert (s.attempts, s.valid, s.invalid, s.unplayed, s.rejected) == (440, 435, 5, 0, {}) and "REJECTED" not in ibp.report(s), \
        "the 440-game status keeps a rejected game an invalid attempt"
