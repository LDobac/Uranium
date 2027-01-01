import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest

from test_runner_run import start_hostd
from uranium.fsutil import write_durable
from uranium.runner import dagger as D
from uranium.runner import plan as P
from uranium.runner import run, seeds
from uranium.storage.config import StorageConfig
from uranium.storage.lock import LockBusy, LockInfo, lock_path

RANGES = seeds.load_ranges(seeds.DEFAULT_TABLE)
CKPT = "checkpoints/r0/ckpt-7"

OSS = """name = "dagger-round"
seed_base = 1
save_replay = true
concede = true
host_games = 2

[[matchup]]
map = "fighting_spirit"
games = 3
p0 = { kind = "oss", name = "ub", race = "terran" }
p1 = { kind = "oss", name = "zz", race = "zerg" }

[[matchup]]
map = "circuit_breaker"
games = 4
p0 = { kind = "oss", name = "ub", race = "terran" }
p1 = { kind = "oss", name = "pp", race = "protoss" }
"""


def cfg_of(tmp_path: Path, host: str = "hA", stale: float = 600.0) -> StorageConfig:
    (tmp_path / "share" / "checkpoints").mkdir(parents=True, exist_ok=True)
    return StorageConfig(tmp_path / "share", tmp_path / "cache", host, heartbeat_every=0.2, stale_after=stale)


def oss_round(tmp_path: Path, parts: int = 2) -> D.Round:
    tmp_path.mkdir(parents=True, exist_ok=True)
    t = tmp_path / "oss.toml"
    t.write_text(OSS, encoding="utf-8")
    return D.prepare(tmp_path / "round", 2, CKPT, parts, t, check=False)


def test_041_r22_round_plan_seed_base_checkpoint_and_seed_check():
    text = D.TEMPLATE.read_text(encoding="utf-8")
    for r in range(1, D.ROUNDS + 1):
        body, parts, plan = D.build(text, r, CKPT, 2, RANGES)
        d = tomllib.loads(body.decode())
        assert d["seed_base"] == 41_000_000 + 1_000 * r and d["name"] == f"dagger-r{r}"
        assert plan.games() == 900 and plan.all_seeds() == list(range(41_000_000 + 1_000 * r + 1, 41_000_000 + 1_000 * r + 901))
        assert {m["p0"]["checkpoint"] for m in d["matchup"]} == {CKPT} and all(m["p0"]["sample"] == "stochastic" for m in d["matchup"])
        assert plan.concede and plan.save_replay and plan.host_games == 20 and plan.max_frames == 14400
        tp = sum(m.games for m in plan.matchups if m.p1.race in ("terran", "protoss"))
        assert tp == 300 and plan.games() - tp == 600
        assert not seeds.check_seeds(plan.all_seeds(), "dagger", RANGES)
    for bad in (0, D.ROUNDS + 1):
        with pytest.raises(D.RoundError, match="outside 1"):
            D.build(text, bad, CKPT, 2, RANGES)
    hit = [seeds.SeedRange("eval", 41_001_500, 41_001_600), seeds.SeedRange("ab", 1, 2), seeds.SeedRange("g1", 3, 4)]
    with pytest.raises(D.RoundError, match="reserved ranges"):
        D.build(text, 1, CKPT, 2, hit)
    with pytest.raises(D.RoundError, match="p0 must be the model"):
        D.build(OSS, 1, CKPT, 2, RANGES)


def test_041_r40_parts_cover_every_game_once_with_round_seeds():
    body, parts, plan = D.build(D.TEMPLATE.read_text(encoding="utf-8"), 3, CKPT, 2, RANGES)
    owner = D.matchup_of(plan)
    assert sorted(n for _, nums in parts for n in nums) == list(range(1, 901))
    for k, (pt, nums) in enumerate(parts, 1):
        pp = P.parse_plan(tomllib.loads(pt.decode()))
        assert pp.games() == len(nums) == 450 and pp.host_games == 20 and pp.concede and pp.save_replay
        assert pp.all_seeds() == [plan.seed_of(n) for n in nums]
        assert all((n - 1) % 2 == k - 1 for n in nums)
        flat = [(m.map, m.p1) for m in pp.matchups for _ in range(m.games)]
        assert flat == [(plan.matchups[owner[n - 1]].map, plan.matchups[owner[n - 1]].p1) for n in nums]
    three = D.build(D.TEMPLATE.read_text(encoding="utf-8"), 3, CKPT, 3, RANGES)[1]
    assert [len(n) for _, n in three] == [300, 300, 300]


def test_041_r40_prepare_keeps_one_round_setup(tmp_path):
    rnd = oss_round(tmp_path)
    again = oss_round(tmp_path)
    assert again.parts == rnd.parts == [[1, 3, 5, 7], [2, 4, 6]]
    t = tmp_path / "oss.toml"
    with pytest.raises(D.RoundError, match="holds round 2"):
        D.prepare(tmp_path / "round", 2, "checkpoints/other/ckpt-1", 2, t, check=False)
    with pytest.raises(D.RoundError, match="holds round 2"):
        D.prepare(tmp_path / "round", 2, CKPT, 3, t, check=False)
    (D.part_dir(tmp_path / "round", 1) / "plan.toml").write_text("name = \"x\"\n", encoding="utf-8")
    with pytest.raises(D.RoundError, match="changed"):
        D.load(tmp_path / "round")


def write_lines(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_041_r40_merge_maps_part_games_sessions_and_replays(tmp_path):
    rnd = oss_round(tmp_path)
    rd = rnd.dir
    plan = rnd.plan
    p1, p2 = D.part_dir(rd, 1), D.part_dir(rd, 2)
    rec = lambda pg, n, outcome, attempt=0, **kw: {"game_id": pg, "hostd_id": run.hostd_id(pg, attempt), "matchup": 0, "seed": plan.seed_of(n),
                                                   "map": "FightingSpirit", "outcome": outcome, "detail": kw.get("detail"), "wall_s": 1}
    write_lines(p1 / "games.jsonl", [rec(1, 1, "Finished"), rec(2, 3, "Stopped"), rec(2, 3, "Finished", 1), rec(3, 5, "Finished"), rec(4, 7, "Timeout")])
    write_lines(p2 / "games.jsonl", [rec(1, 2, "Finished"), rec(2, 4, "Finished")])
    for pd, pg in ((p1, 1), (p1, 2), (p1, 3), (p2, 1), (p2, 2)):
        (pd / "replays").mkdir(exist_ok=True)
        (pd / "replays" / f"g{pg}.rep").write_bytes(f"{pd.name}-{pg}".encode())
    write_lines(p1 / "results.jsonl", [{"game_id": run.hostd_id(2, 1), "slot": 0, "player_index": 0, "winner": 0, "end_frame": 900}])
    write_lines(p2 / "results.jsonl", [{"game_id": run.hostd_id(2, 0), "slot": 0, "player_index": 0, "winner": 1, "end_frame": 900}])
    (rd / "memory").mkdir()
    (rd / "memory" / "hA.tsv").write_text("\t".join(D.COLUMNS) + "\n1\tp1\t5000\t-\t40\t3000\t2200\t0\n2\tp1\t3900\t-\t40\t3100\t2300\t1\n",
                                           encoding="utf-8")
    r = D.merge(rd)
    assert r["final"] == 6 and r["missing"] == 1 and not r["done"] and not (rd / "DONE").exists()
    games = {g["game_id"]: g for g in run.read_records(rd / "games.jsonl")}
    assert sorted(games) == [1, 2, 3, 4, 5, 7]
    assert games[3]["hostd_id"] == run.hostd_id(3, 1) and games[3]["part"] == 1 and games[3]["part_game_id"] == 2
    assert games[7]["matchup"] == 1 and games[1]["matchup"] == 0 and all(g["seed"] == plan.seed_of(n) for n, g in games.items())
    assert (rd / "replays" / "g3.rep").read_bytes() == b"p1-2" and (rd / "replays" / "g4.rep").read_bytes() == b"p2-2"
    assert not (rd / "replays" / "g7.rep").exists()
    sessions = [json.loads(x) for x in (rd / "results.jsonl").read_text().splitlines()]
    assert sorted(s["game_id"] for s in sessions) == sorted([run.hostd_id(3, 1), run.hostd_id(4, 0)])
    md = (rd / "summary.md").read_text(encoding="utf-8")
    assert "| hA | 2 | 3900 | - | 2300 | 1 |" in md and "6 of 7 games final" in md
    write_lines(p2 / "games.jsonl", [rec(1, 2, "Finished"), rec(2, 4, "Finished"), rec(3, 6, "Finished")])
    r = D.merge(rd)
    assert r["no_replay"] == [6] and r["final"] == 6 and not r["done"]
    (p2 / "replays" / "g3.rep").write_bytes(b"p2-3")
    for k in (1, 2):
        (D.part_dir(rd, k) / "DONE").write_bytes(b"")
    r = D.merge(rd)
    assert r["done"] and r["seeds_ok"] and (rd / "DONE").exists()
    assert D.merge(rd) == r
    write_lines(p2 / "games.jsonl", [{**rec(1, 2, "Finished"), "seed": 99}])
    with pytest.raises(D.RoundError, match="seed 99"):
        D.merge(rd)


def play(cfg, rnd, order, addr, **kw):
    o = D.PlayOpts([P.HostEntry(addr)], agent={}, every=0.05, install_signals=False, **kw)
    return D.play(cfg, rnd, order, o)


def test_041_r40_play_parts_merge_and_resume_on_another_host(tmp_path):
    srv, addr = start_hostd(tmp_path, 0.05)
    try:
        full = oss_round(tmp_path / "full")
        assert play(cfg_of(tmp_path / "full"), full, [1, 2], addr) == 0
        want = {g["game_id"]: (g["seed"], g["outcome"]) for g in run.read_records(full.dir / "games.jsonl")}
        assert sorted(want) == list(range(1, 8)) and (full.dir / "DONE").exists()
        assert not lock_path(cfg_of(tmp_path / "full"), D.lock_name(2, 1)).exists()
        assert (full.dir / "memory" / "hA.tsv").read_text().count("\n") >= 2

        cut = oss_round(tmp_path / "cut")
        cfg_a = cfg_of(tmp_path / "cut", "hA", stale=0.3)
        assert play(cfg_a, cut, [1], addr) == 1
        kept = run.read_records(D.part_dir(cut.dir, 1) / "games.jsonl")
        p2 = D.part_dir(cut.dir, 2)
        first = [g for g in run.read_records(full.dir / "parts" / "p2" / "games.jsonl") if g["game_id"] == 1]
        (p2 / "replays").mkdir()
        (p2 / "replays" / "g1.rep").write_bytes((full.dir / "parts" / "p2" / "replays" / "g1.rep").read_bytes())
        write_lines(p2 / "games.jsonl", first + [{**first[0], "game_id": 2, "seed": cut.plan.seed_of(4), "outcome": "Stopped"}])
        dead = LockInfo("hB", 1, 1, 1)
        lock_path(cfg_a, D.lock_name(2, 2)).write_bytes(dead.pretty())
        assert play(cfg_a, cut, [1, 2], addr, wait=False) == 1
        assert run.read_records(p2 / "games.jsonl")[:2] == first + [{**first[0], "game_id": 2, "seed": cut.plan.seed_of(4), "outcome": "Stopped"}]
        assert play(cfg_a, cut, [2, 1], addr) == 0
        assert run.read_records(D.part_dir(cut.dir, 1) / "games.jsonl") == kept
        p2_recs = run.read_records(p2 / "games.jsonl")
        assert p2_recs[0] == first[0] and len([g for g in p2_recs if run.is_final(g)]) == 3
        got = {g["game_id"]: (g["seed"], g["outcome"]) for g in run.read_records(cut.dir / "games.jsonl")}
        assert got == want and (cut.dir / "DONE").exists()
        assert (cut.dir / "summary.md").read_text().split("## inference")[0].split("- round")[0] == \
            (full.dir / "summary.md").read_text().split("## inference")[0].split("- round")[0]
    finally:
        srv.close()


def test_041_r40_part_lock_alive_elsewhere_or_on_this_host_is_skipped(tmp_path):
    cfg = cfg_of(tmp_path, "hA", stale=1.0)
    name = D.lock_name(2, 1)
    path = lock_path(cfg, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(LockInfo("hB", 1, 1, 1).pretty())
    stop = threading.Event()

    def beat():
        n = 2
        while not stop.wait(0.05):
            write_durable(path, LockInfo("hB", 1, 1, n).pretty())
            n += 1

    th = threading.Thread(target=beat, daemon=True)
    th.start()
    try:
        with pytest.raises(LockBusy, match="alive"):
            D.acquire(cfg, name, take_over=False, wait=True, poll=0.1)
    finally:
        stop.set()
        th.join()
    with pytest.raises(LockBusy):
        D.acquire(cfg, name, take_over=False, wait=False)
    lease = D.acquire(cfg, name, take_over=True, wait=False)
    assert LockInfo.parse(path.read_bytes()).host == "hA"
    lease.release()
    path.write_bytes(LockInfo("hA", os.getppid(), 1, 1).pretty())
    with pytest.raises(LockBusy, match="this host"):
        D.acquire(cfg, name, take_over=True, wait=False)


def test_041_r22_monitor_samples_and_warns_under_4_gib(tmp_path, capsys):
    text = "MemTotal:       16000000 kB\nMemAvailable:    5242880 kB\n"
    assert D.meminfo_available_mb(text) == 5120 and D.meminfo_available_mb("x") is None
    assert D.status_rss_mb("Name:\tpython\nVmRSS:\t  2097152 kB\n") == 2048
    vals = iter([D.Sample(1.0, 5000, None, 40, 3000, 2000), D.Sample(2.0, 4000, None, 40, 3500, 2100), D.Sample(3.0, 6000, 3000, None, None, None)])
    m = D.Monitor(tmp_path / "m" / "h.tsv", warn_mb=4096, sampler=lambda: next(vals))
    m.part = "p1"
    for _ in range(3):
        m.tick()
    rows = (tmp_path / "m" / "h.tsv").read_text().splitlines()
    assert rows[0].split("\t") == list(D.COLUMNS) and len(rows) == 4
    assert rows[2].split("\t")[-1] == "1" and rows[3].split("\t")[-1] == "1" and rows[1].split("\t")[-1] == "0"
    assert m.min_avail == 4000 and m.min_gpu == 3000 and m.low == 2
    assert capsys.readouterr().err.count("WARNING") == 1
    s = D.take_sample(os.getpid(), D.drm_device(), False)
    assert s.mem_avail_mb is None or s.mem_avail_mb > 0


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="parent death signal is Linux only")
def test_041_r40_started_inference_server_dies_with_play(tmp_path):
    code = ("import subprocess, sys\nfrom uranium.runner import dagger as D\nimport os\n"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], start_new_session=True, preexec_fn=D.die_with_parent(os.getpid()))\n"
            "print(c.pid, flush=True)\nimport time; time.sleep(120)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(Path(D.__file__).parents[2])})
    child = int(p.stdout.readline())
    assert D.pid_alive(child)
    p.kill()
    p.wait(30)
    end = time.monotonic() + 10
    while time.monotonic() < end and not gone(child):
        time.sleep(0.05)
    assert gone(child)


def gone(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def test_041_r40_taken_part_gets_no_more_records_from_the_old_host(tmp_path):
    srv, addr = start_hostd(tmp_path, 0.3)
    try:
        rnd = oss_round(tmp_path)
        cfg = StorageConfig(tmp_path / "share", tmp_path / "cache", "hA", heartbeat_every=3600.0)
        (tmp_path / "share" / "checkpoints").mkdir(parents=True)
        pd = D.part_dir(rnd.dir, 1)
        got = []
        th = threading.Thread(target=lambda: got.append(play(cfg, rnd, [1], addr)), daemon=True)
        th.start()
        end = time.monotonic() + 60
        while time.monotonic() < end and not run.read_records(pd / "games.jsonl"):
            time.sleep(0.01)
        path = lock_path(cfg, D.lock_name(2, 1))
        write_durable(path, LockInfo("hB", 99, 5, 5).pretty())
        time.sleep(0.05)
        records = (pd / "games.jsonl").read_bytes()
        replays = sorted(p.name for p in (pd / "replays").iterdir())
        th.join(60)
        assert got == [D.LOST_EXIT]
        assert 1 <= len(run.read_records(pd / "games.jsonl")) < 4
        assert (pd / "games.jsonl").read_bytes() == records
        assert sorted(p.name for p in (pd / "replays").iterdir()) == replays
        assert not (pd / "DONE").exists() and not (pd / "summary.md").exists()
        assert LockInfo.parse(path.read_bytes()).host == "hB"
    finally:
        srv.close()


def test_020_r23_run_guard_drops_records_and_starts_no_game_once_refused(tmp_path):
    srv, addr = start_hostd(tmp_path, 0.2, max_games=1)
    pf = tmp_path / "p.toml"
    pf.write_text(OSS.replace('name = "dagger-round"', 'name = "g"').replace("host_games = 2\n", ""), encoding="utf-8")
    out = tmp_path / "out"
    n = [0]

    def guard():
        n[0] = len(run.read_records(out / "games.jsonl"))
        return n[0] < 1

    try:
        assert run.run_plan(pf, out, [P.HostEntry(addr)], install_signals=False, guard=guard) == 1
        assert len(run.read_records(out / "games.jsonl")) == 1 and not (out / "summary.md").exists()
    finally:
        srv.close()


def fence_of(tmp_path, hold_s: float):
    from uranium.storage.lock import Lease

    cfg = cfg_of(tmp_path)
    return D.Fence(Lease(cfg, D.lock_name(2, 1)), hold_s, pause=0.02)


def test_041_r40_fence_holds_writes_while_the_lock_is_unreadable(tmp_path):
    f = fence_of(tmp_path, 30.0)
    path = f.lease.path()
    away = path.with_name("away")
    path.rename(away)
    threading.Timer(0.3, lambda: away.rename(path)).start()
    t0 = time.monotonic()
    assert f() and time.monotonic() - t0 >= 0.25 and not f.lost.is_set()
    assert f()


def test_041_r40_fence_gives_up_like_a_lost_part_after_a_long_outage(tmp_path):
    f = fence_of(tmp_path, 0.3)
    path = f.lease.path()
    path.rename(path.with_name("away"))
    assert not f() and f.lost.is_set() and f.stop.is_set()
    path.with_name("away").rename(path)
    assert not f()


def test_041_r40_fence_lost_only_on_another_owner(tmp_path):
    f = fence_of(tmp_path, 30.0)
    assert f()
    write_durable(f.lease.path(), LockInfo(f.lease.me.host, f.lease.me.pid, f.lease.me.started, 99).pretty())
    assert f() and not f.lost.is_set()
    write_durable(f.lease.path(), LockInfo("hB", 1, 1, 1).pretty())
    assert not f() and f.lost.is_set()


def test_041_r40_take_over_applies_to_the_first_part_only(tmp_path):
    srv, addr = start_hostd(tmp_path, 0.02)
    try:
        rnd = oss_round(tmp_path)
        cfg = cfg_of(tmp_path)
        (cfg.shared / "locks").mkdir()
        for k in (1, 2):
            lock_path(cfg, D.lock_name(2, k)).write_bytes(LockInfo("hB", 1, 1, 1).pretty())
        assert play(cfg, rnd, [1, 2], addr, take_over=True, wait=False) == 1
        assert (D.part_dir(rnd.dir, 1) / "DONE").exists() and not (D.part_dir(rnd.dir, 2) / "DONE").exists()
        assert LockInfo.parse(lock_path(cfg, D.lock_name(2, 2)).read_bytes()).host == "hB"
        assert not lock_path(cfg, D.lock_name(2, 1)).exists()
    finally:
        srv.close()


def test_041_r22_round_games_end_at_ten_minutes():
    text = D.TEMPLATE.read_text(encoding="utf-8").replace("max_frames = 14400", "max_frames = 28800")
    with pytest.raises(D.RoundError, match="14400 frames"):
        D.build(text, 1, CKPT, 2, RANGES)


@pytest.mark.cpp
def test_041_r40_inference_server_ready_line_parsed(tmp_path, monkeypatch):
    from uranium.runner import agent as ag

    monkeypatch.setenv("PYTHONPATH", str(Path(D.__file__).parents[2]))
    cmd = [sys.executable, "-m", "uranium", "agent", "--listen", "127.0.0.1:0", "--control", "127.0.0.1:0", "--policy", "random", "--require-route"]
    s = D.InferServer(cmd, tmp_path / "logs" / "a.log", ready_s=120)
    try:
        assert s.addr.startswith("127.0.0.1:") and s.addr != "127.0.0.1:0"
        assert s.control.startswith("127.0.0.1:") and s.control != "127.0.0.1:0"
        ag.RemoteAgent(s.addr, s.control).close()
    finally:
        s.close()
    assert s.proc.returncode is not None
    with pytest.raises(D.RoundError, match="did not start"):
        D.InferServer([sys.executable, "-c", "import sys; sys.exit(3)", "--listen", "x"], tmp_path / "logs" / "b.log", ready_s=30)


def test_041_r22_part_plans_keep_the_limits_of_their_bots():
    text = OSS.replace("host_games = 2\n", "host_games = 2\nbot_host_games = { pp = 1 }\n", 1)
    body, parts, plan = D.build(text, 2, CKPT, 4, RANGES, check=False)
    assert plan.bot_host_games == {"pp": 1} and b"bot_host_games" in body
    got = [(nums, P.parse_plan(tomllib.loads(t.decode())).bot_host_games) for t, nums in parts]
    assert got == [([1, 5], {"pp": 1}), ([2, 6], {"pp": 1}), ([3, 7], {"pp": 1}), ([4], {"pp": 1})]
    lone = D.build(text, 2, CKPT, 5, RANGES, check=False)[1]
    assert lone[2][1] == [3] and "bot_host_games" not in tomllib.loads(lone[2][0].decode()), "a part without the bot has no limit for it"


def test_020_r15_round_plan_limits_mcrave_k653():
    _, parts, plan = D.build(D.TEMPLATE.read_text(encoding="utf-8"), 3, CKPT, 2, RANGES)
    assert plan.host_games == 20 and plan.bot_host_games == {"mcrave": 4}
    assert [P.parse_plan(tomllib.loads(text.decode())).bot_host_games for text, _ in parts] == [{"mcrave": 4}] * 2


def test_041_r22_bot_names_that_need_quotes_stay_valid_toml():
    d = {"name": "x", "bot_host_games": {"pp": 1, "bot.v2": 2}, "matchup": []}
    assert tomllib.loads(D.plan_toml(d))["bot_host_games"] == d["bot_host_games"]
    assert "{ pp = 1, " in D.plan_toml(d)


def test_061_r6_rolling_checkpoint_warns_but_starts(tmp_path, capsys):
    for k, (ckpt, warned) in enumerate([(CKPT, True), ("checkpoints/r0/gate/mix-end", False), ("checkpoints/r0/half/stage1-half1-ckpt-7", False)]):
        rc = D.main(["plan", "--round", "2", "--checkpoint", ckpt, "--dir", str(tmp_path / f"r{k}")])
        err = capsys.readouterr().err
        assert rc == 0, err
        assert ("keep-gate" in err) == warned, err


def test_061_r6_play_warns_on_a_rolling_checkpoint(tmp_path, monkeypatch, capsys):
    (tmp_path / "shared" / "checkpoints").mkdir(parents=True)
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("URANIUM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("URANIUM_HOSTS_FILE", raising=False)
    monkeypatch.setattr(D, "hosts_file", lambda: None)
    for k, (ckpt, warned) in enumerate([(CKPT, True), ("checkpoints/r0/gate/mix-end", False)]):
        assert D.main(["play", "--round", "2", "--checkpoint", ckpt, "--dir", str(tmp_path / f"r{k}")]) == 2
        err = capsys.readouterr().err
        assert ("keep-gate" in err) == warned and "no hosts" in err, err


T0_ROUND = """name = "dagger-round"
seed_base = 1
save_replay = true
host_games = 2

[[matchup]]
map = "fighting_spirit"
games = 2
p0 = { kind = "t0", race = "terran" }
p1 = { kind = "oss", name = "zz", race = "zerg" }

[[matchup]]
map = "circuit_breaker"
games = 4
p0 = { kind = "t0", race = "terran" }
p1 = { kind = "t0", race = "zerg" }
"""


def t0_round(tmp_path: Path, parts: int = 2) -> D.Round:
    t = tmp_path / "t0.toml"
    t.write_text(T0_ROUND, encoding="utf-8")
    return D.prepare(tmp_path / "round", 2, CKPT, parts, t, check=False)


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_041_r40_merge_leaves_out_finished_games_with_a_lost_session(tmp_path, monkeypatch):
    from uranium.shard import dagger as S
    from uranium.shard import teacher as T

    rnd = t0_round(tmp_path, 1)
    rd, plan = rnd.dir, rnd.plan
    pd = D.part_dir(rd, 1)

    def rec(n, attempt=0):
        return {"game_id": n, "hostd_id": run.hostd_id(n, attempt), "matchup": 0 if n < 3 else 1, "seed": plan.seed_of(n), "map": "CircuitBreaker",
                "outcome": "Finished", "detail": None, "wall_s": 1}

    def ses(n, slot, end=900, attempt=0, **kw):
        return {"game_id": run.hostd_id(n, attempt), "slot": slot, "player_index": slot, "winner": 0, "end_frame": end, "error": 0,
                "reason": "Elimination" if end else "Disconnected", **kw}

    write_lines(pd / "games.jsonl", [rec(n) for n in range(1, 7)])
    (pd / "replays").mkdir()
    for n in range(1, 7):
        (pd / "replays" / f"g{n}.rep").write_bytes(f"try0-{n}".encode())
    good = [ses(1, 0), ses(3, 0), ses(3, 1)]
    write_lines(pd / "results.jsonl", good + [ses(2, 0, None), ses(4, 0), ses(4, 1, None), ses(5, 0, routed_ns=1), ses(5, 1, routed_ns=1),
                                             ses(5, 0, routed_ns=2), ses(5, 1, None, routed_ns=2), ses(6, 0), ses(6, 1, error=3)])
    raw = (pd / "games.jsonl").read_bytes(), (pd / "results.jsonl").read_bytes()
    (pd / "DONE").write_bytes(b"")
    r = D.merge(rd)
    assert r["final"] == 2 and r["missing"] == 4 and not r["done"] and not (rd / "DONE").exists()
    got = {g["game_id"]: (g["outcome"], g.get("no_result"), g.get("hostd_outcome")) for g in jsonl(rd / "games.jsonl")}
    lost = ("Aborted", "session lost", "Finished")
    assert got == {1: ("Finished", None, None), 2: lost, 3: ("Finished", None, None), 4: lost, 5: lost, 6: lost}
    assert sorted(p.name for p in (rd / "replays").iterdir()) == ["g1.rep", "g3.rep"]
    assert sorted((s["game_id"], s["slot"]) for s in jsonl(rd / "results.jsonl")) == [(1, 0), (3, 0), (3, 1)]
    assert "2 of 6 games final" in (rd / "summary.md").read_text(encoding="utf-8") and "041-R40): 4 games: g2 (part 1, 1 tries), g4" in (rd / "summary.md").read_text(encoding="utf-8")
    assert "2 of 6 final" in D.status(rd)
    assert raw == ((pd / "games.jsonl").read_bytes(), (pd / "results.jsonl").read_bytes())
    monkeypatch.setattr(T, "scan_bytes", lambda data: {"sha256": "0", "error": "fake"})
    assert "Aborted" in S.judge(jsonl(rd / "games.jsonl")[3], b"try0-4")[1]

    again = (2, 4, 5, 6)
    write_lines(pd / "games.jsonl", [rec(n) for n in range(1, 7)] + [rec(n, 1) for n in again])
    with open(pd / "results.jsonl", "a", encoding="utf-8") as f:
        f.writelines(json.dumps(ses(n, slot, attempt=1)) + "\n" for n in again for slot in ((0,) if n == 2 else (0, 1)))
    for n in again:
        (pd / "replays" / f"g{n}.rep").write_bytes(f"try1-{n}".encode())
    r = D.merge(rd)
    assert r["done"] and r["seeds_ok"] and r["final"] == 6
    assert [(rd / "replays" / f"g{n}.rep").read_bytes().decode() for n in range(1, 7)] == ["try0-1", "try1-2", "try0-3", "try1-4", "try1-5", "try1-6"]
    assert "lost mid-game" not in (rd / "summary.md").read_text(encoding="utf-8")


def breaking_game(broken: set[tuple[int, int]], played: list, blank: dict[int, bytes | None] | None = None):
    from test_agent_server import _bridge
    from uranium.hostd import game

    def play_game(cfg, platform, spec, stop):
        out = {}
        played.append((spec.seed, spec.game_id))
        for i, p in enumerate(spec.players):
            if p.kind == "bridge":
                _bridge(p.agent_addr, spec.game_id, i, 3, out, end=(spec.seed, i) not in broken)
        rep = (blank or {}).get(spec.seed, f"rep{spec.game_id}".encode())
        return game.Result(spec.game_id, "Finished", "", [0, 0], 1, rep if spec.save_replay else None)

    return play_game


def breaking_host(tmp_path, monkeypatch, run_game):
    from test_runner_run import SpecTag
    from uranium.hostd import server
    from uranium.hostd.config import Config
    from uranium.runner import agent as ag

    real = ag.LocalAgent.__init__
    monkeypatch.setattr(ag.LocalAgent, "__init__", lambda self, listen, results, public=None, policies=None:
                        real(self, "127.0.0.1:0", results, None, {"t0": SpecTag()}))
    h = server.Host(Config(listen="127.0.0.1:0", bwapi_dir=tmp_path, bridge_lib=tmp_path, data_dir=tmp_path, maps_dir=tmp_path, max_games=2,
                           work_dir=tmp_path / "w", oss_bots_dir=None), None, run_game)
    srv = server.listen("127.0.0.1:0")

    def accept():
        while True:
            try:
                sock, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=server.Connection(h, sock).serve, daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    return h, srv, f"127.0.0.1:{srv.getsockname()[1]}"


@pytest.mark.cpp
def test_041_r40_play_goes_on_after_a_game_that_keeps_losing_its_session(tmp_path, monkeypatch, capsys):
    rnd = t0_round(tmp_path)
    rd, plan = rnd.dir, rnd.plan
    played: list = []
    h, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game({(plan.seed_of(3), 1)}, played))
    cfg = cfg_of(tmp_path)
    try:
        for tries in (1, 2, 3):
            assert play(cfg, rnd, [1, 2], addr) == 1
            assert not (D.part_dir(rd, 1) / "DONE").exists() and (D.part_dir(rd, 2) / "DONE").exists() and not (rd / "DONE").exists()
            assert len(run.read_records(D.part_dir(rd, 2) / "games.jsonl")) == 3
            assert f"041-R40): 1 games: g3 (part 1, {tries} tries)" in (rd / "summary.md").read_text(encoding="utf-8")
            g3 = jsonl(rd / "games.jsonl")[2]
            assert (g3["game_id"], g3["outcome"], g3["no_result"]) == (3, "Aborted", "session lost")
            said = "".join(capsys.readouterr())
            assert "part 1: 2 of 3 final, 1 left out for a session lost mid-game: [3], going on" in said and "not done, left out" in said
            assert "part 1: 2 of 3 final, 1 left out" in D.status(rd)
        assert len(played) == 8 and not (rd / "replays" / "g3.rep").exists()
        h.run_game = breaking_game(set(), played)
        assert play(cfg, rnd, [1, 2], addr) == 0 and (rd / "DONE").exists() and len(played) == 9
        assert "lost mid-game" not in (rd / "summary.md").read_text(encoding="utf-8")
    finally:
        srv.close()


@pytest.mark.cpp
def test_041_r40_hosts_playing_only_their_own_part_leave_the_record(tmp_path, monkeypatch):
    for order in ([1], [2]), ([2], [1]):
        top = tmp_path / str(order[0][0])
        top.mkdir()
        rnd = t0_round(top)
        h, srv, addr = breaking_host(top, monkeypatch, breaking_game({(rnd.plan.seed_of(3), 1)}, []))
        try:
            assert play(cfg_of(top), rnd, order[0], addr) == 1 and not (rnd.dir / "summary.md").exists()
            assert play(cfg_of(top, "hB"), rnd, order[1], addr) == 1
            assert "041-R40): 1 games: g3 (part 1, 1 tries)" in (rnd.dir / "summary.md").read_text(encoding="utf-8")
        finally:
            srv.close()


def test_041_r40_merge_waits_for_another_merge_and_reads_the_newest_records(tmp_path):
    from uranium.storage.lock import NO_TAKE_OVER, Lease

    rnd = t0_round(tmp_path, 1)
    pd = D.part_dir(rnd.dir, 1)
    rec = [{"game_id": n, "hostd_id": n, "matchup": 0 if n < 3 else 1, "seed": rnd.plan.seed_of(n), "map": "m", "outcome": "Finished"} for n in range(1, 7)]
    ses = [{"game_id": n, "slot": s, "player_index": s, "winner": 0, "end_frame": 900, "error": 0} for n in range(1, 7) for s in range(1 if n < 3 else 2)]
    write_lines(pd / "games.jsonl", rec)
    write_lines(pd / "results.jsonl", ses[:-1])
    (pd / "replays").mkdir()
    for n in range(1, 7):
        (pd / "replays" / f"g{n}.rep").write_bytes(b"rep")
    other = Lease(cfg_of(tmp_path, "hB"), "dagger-r2-merge", NO_TAKE_OVER)
    out: list = []
    t = threading.Thread(target=lambda: out.append(D.merge_round(cfg_of(tmp_path), rnd, poll=0.05)), daemon=True)
    t.start()
    time.sleep(0.5)
    assert t.is_alive() and not (rnd.dir / "games.jsonl").exists()
    write_lines(pd / "results.jsonl", ses)
    other.release()
    t.join(20)
    assert out and out[0]["done"] and out[0]["lost"] == [] and (rnd.dir / "DONE").exists()
    assert not lock_path(cfg_of(tmp_path), "dagger-r2-merge").exists()


@pytest.mark.cpp
def test_041_r40_play_merges_under_the_merge_lock(tmp_path, monkeypatch):
    from uranium.storage.lock import NO_TAKE_OVER, Lease

    rnd = t0_round(tmp_path, 1)
    _, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game(set(), []))
    other = Lease(cfg_of(tmp_path, "hB"), "dagger-r2-merge", NO_TAKE_OVER)
    real = D.acquire
    asked = threading.Event()

    def acquire(cfg, name, take_over, wait, poll=30.0):
        if name.endswith("-merge"):
            asked.set()
            poll = 0.05
        return real(cfg, name, take_over, wait, poll)

    monkeypatch.setattr(D, "acquire", acquire)
    out: list = []
    t = threading.Thread(target=lambda: out.append(play(cfg_of(tmp_path), rnd, [1], addr)), daemon=True)
    try:
        t.start()
        assert asked.wait(30)
        time.sleep(0.3)
        assert t.is_alive() and not (rnd.dir / "games.jsonl").exists()
        other.release()
        t.join(30)
        assert out == [0] and (rnd.dir / "DONE").exists()
    finally:
        srv.close()


def test_041_r40_merge_round_gives_up_on_a_lock_that_stays_busy(tmp_path, monkeypatch):
    rnd = t0_round(tmp_path, 1)
    cfg = cfg_of(tmp_path, stale=0.2)
    path = lock_path(cfg, "dagger-r2-merge")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    with pytest.raises(D.RoundError, match="stayed busy"):
        D.merge_round(cfg, rnd, poll=0.05)
    assert not (rnd.dir / "games.jsonl").exists() and path.read_bytes() == b""


def test_041_r40_merge_that_loses_its_lock_while_copying_keeps_the_newer_round(tmp_path, monkeypatch):
    rnd = t0_round(tmp_path, 1)
    cfg, pd = cfg_of(tmp_path), D.part_dir(rnd.dir, 1)
    cfg.heartbeat_every = 3600
    write_lines(pd / "games.jsonl", [{"game_id": n, "hostd_id": n, "matchup": 0 if n < 3 else 1, "seed": rnd.plan.seed_of(n), "map": "m", "outcome": "Finished"}
                                     for n in range(1, 7)])
    write_lines(pd / "results.jsonl", [{"game_id": n, "slot": s, "player_index": s, "winner": 0, "end_frame": 900, "error": 0}
                                       for n in range(1, 7) for s in range(2)])
    (pd / "replays").mkdir()
    (pd / "replays" / "g1.rep").write_bytes(b"rep")
    real = D.write_durable

    def write(path, data):
        real(path, data)
        if path.suffix == ".rep":
            p = lock_path(cfg, "dagger-r2-merge")
            held = json.loads(p.read_text(encoding="utf-8"))
            p.write_text(json.dumps({**held, "host": "hB"}), encoding="utf-8")
            real(rnd.dir / "games.jsonl", b"newer")

    monkeypatch.setattr(D, "write_durable", write)
    with pytest.raises(D.RoundError, match="merge lock was taken"):
        D.merge_round(cfg, rnd, poll=0.05)
    assert (rnd.dir / "games.jsonl").read_bytes() == b"newer" and not (rnd.dir / "DONE").exists()
    assert json.loads(lock_path(cfg, "dagger-r2-merge").read_text(encoding="utf-8"))["host"] == "hB"


def test_041_r40_merge_writes_nothing_after_losing_its_lock(tmp_path):
    rnd = t0_round(tmp_path, 1)
    with pytest.raises(D.RoundError, match="merge lock"):
        D.merge(rnd.dir, lambda: False)
    assert not (rnd.dir / "games.jsonl").exists() and not (rnd.dir / "DONE").exists()


@pytest.mark.cpp
def test_041_r40_a_part_with_another_unfinished_game_is_not_only_lost(tmp_path, monkeypatch):
    from dataclasses import replace

    rnd = t0_round(tmp_path, 1)
    bad, cut = rnd.plan.seed_of(3), rnd.plan.seed_of(5)
    inner = breaking_game({(bad, 1)}, [])

    def one_stopped(cfg, platform, spec, stop):
        r = inner(cfg, platform, spec, stop)
        return replace(r, outcome="Stopped", replay=None) if spec.seed == cut else r

    _, srv, addr = breaking_host(tmp_path, monkeypatch, one_stopped)
    part, out = rnd.part_plan(1), tmp_path / "out"
    try:
        assert run.run_plan(part, out, [P.HostEntry(addr)], install_signals=False, redo_lost=True) == 1
        assert {r["outcome"] for r in run.read_records(out / "games.jsonl") if r["seed"] == cut} == {"Stopped"}
        assert run.run_plan(part, tmp_path / "plain", [P.HostEntry(addr)], install_signals=False) == 1
    finally:
        srv.close()


@pytest.mark.cpp
def test_041_r40_a_stop_request_still_stops_with_a_lost_game_left(tmp_path, monkeypatch):
    rnd = t0_round(tmp_path, 1)
    plan = rnd.plan
    played: list = []
    _, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game({(plan.seed_of(3), 1)}, played))
    part, out, hosts = rnd.part_plan(1), tmp_path / "out", [P.HostEntry(addr)]
    try:
        assert run.run_plan(part, out, hosts, install_signals=False, redo_lost=True) == run.ONLY_LOST_LEFT
        stop = threading.Event()
        stop.set()
        real = run.capabilities
        monkeypatch.setattr(run, "capabilities", lambda a: (time.sleep(0.6), real(a))[1])
        n = len(played)
        assert run.run_plan(part, out, hosts, install_signals=False, redo_lost=True, stop=stop) == 1 and len(played) == n
    finally:
        srv.close()


@pytest.mark.cpp
def test_041_r40_play_repeats_a_finished_game_with_one_broken_session(tmp_path, monkeypatch):
    rnd = t0_round(tmp_path)
    rd, plan = rnd.dir, rnd.plan
    played: list = []
    h, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game({(plan.seed_of(3), 1)}, played))
    cfg = cfg_of(tmp_path)
    p1 = D.part_dir(rd, 1)
    try:
        assert play(cfg, rnd, [2, 1], addr) != 0
        assert (D.part_dir(rd, 2) / "DONE").exists() and not (p1 / "DONE").exists() and not (rd / "DONE").exists()
        before = run.read_records(p1 / "games.jsonl")
        assert [r["outcome"] for r in before] == ["Finished"] * 3
        assert D.merge(rd)["final"] == 5 and not (rd / "replays" / "g3.rep").exists()
        first = len(played)
        h.run_game = breaking_game(set(), played)
        assert play(cfg, rnd, [1, 2], addr) == 0
        assert played[first:] == [(plan.seed_of(3), run.hostd_id(2, 1))], "only the broken game is played again, same seed, next attempt"
        assert run.read_records(p1 / "games.jsonl")[:3] == before
        games = {g["game_id"]: g for g in run.read_records(rd / "games.jsonl")}
        assert sorted(g["seed"] for g in games.values()) == plan.all_seeds() and {g["outcome"] for g in games.values()} == {"Finished"}
        assert (rd / "DONE").exists() and (rd / "replays" / "g3.rep").read_bytes() == f"rep{run.hostd_id(2, 1)}".encode()
        h.run_game = breaking_game({(plan.seed_of(3), 1)}, played)
        out = tmp_path / "plain"
        assert run.run_plan(rnd.part_plan(1), out, [P.HostEntry(addr)], install_signals=False) == 0
        n = len(played)
        assert run.run_plan(rnd.part_plan(1), out, [P.HostEntry(addr)], install_signals=False) == 0 and len(played) == n
    finally:
        srv.close()


def test_041_r40_finished_games_without_a_replay_are_played_again(tmp_path, monkeypatch, capsys):
    rnd = oss_round(tmp_path)
    rd, plan = rnd.dir, rnd.plan
    played: list = []
    blank = {plan.seed_of(3): None, plan.seed_of(5): b""}
    h, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game(set(), played, blank))
    cfg = cfg_of(tmp_path)
    p1 = D.part_dir(rd, 1)
    try:
        for tries in (1, 2):
            assert play(cfg, rnd, [1, 2], addr) == 1
            assert not (p1 / "DONE").exists() and (D.part_dir(rd, 2) / "DONE").exists() and not (rd / "DONE").exists()
            assert f"finished without a replay (left out, played again by the next play, 041-R40): 2 games: g3 (part 1, {tries} tries), g5" in \
                (rd / "summary.md").read_text(encoding="utf-8")
            assert "part 1: 2 of 4 final, 2 left out without a replay: [3, 5]" in "".join(capsys.readouterr())
            got = {g["game_id"]: (g["outcome"], g.get("no_result")) for g in jsonl(rd / "games.jsonl")}
            assert [n for n, v in got.items() if v == ("Aborted", "replay missing")] == [3, 5]
        first = len(played)
        h.run_game = breaking_game(set(), played)
        assert play(cfg, rnd, [1, 2], addr) == 0 and (rd / "DONE").exists()
        assert sorted(played[first:]) == [(plan.seed_of(3), run.hostd_id(2, 2)), (plan.seed_of(5), run.hostd_id(3, 2))]
        assert sorted(g["seed"] for g in jsonl(rd / "games.jsonl")) == plan.all_seeds()
        assert (rd / "replays" / "g3.rep").read_bytes() == f"rep{run.hostd_id(2, 2)}".encode()
        assert {g["part_replay"] for g in jsonl(rd / "games.jsonl") if g["game_id"] in (3, 5)} == {"g2-a2.rep", "g3-a2.rep"}
    finally:
        srv.close()


def test_041_r40_replays_not_asked_for_or_rounds_already_done_stay_done(tmp_path, monkeypatch):
    rnd = oss_round(tmp_path, 1)
    rd, plan = rnd.dir, rnd.plan
    played: list = []
    _, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game(set(), played, {s: None for s in plan.all_seeds()}))
    hosts = [P.HostEntry(addr)]
    bare = tmp_path / "bare.toml"
    bare.write_text(OSS.replace("save_replay = true\n", ""), encoding="utf-8")
    try:
        assert run.run_plan(bare, tmp_path / "bare", hosts, install_signals=False, redo_lost=True) == 0
        assert run.run_plan(rnd.part_plan(1), tmp_path / "plain", hosts, install_signals=False) == 0
        assert not any("replay" in r for d in ("bare", "plain") for r in run.read_records(tmp_path / d / "games.jsonl"))
    finally:
        srv.close()
    pd = D.part_dir(rd, 1)
    write_lines(pd / "games.jsonl", run.read_records(tmp_path / "plain" / "games.jsonl"))
    assert D.merge(rd)["final"] == 0 and not (rd / "DONE").exists()
    (rd / "DONE").write_bytes(b"")
    r = D.merge(rd)
    assert r["done"] and r["final"] == 7 and r["no_replay"] == []
    assert {g["outcome"] for g in jsonl(rd / "games.jsonl")} == {"Finished"} and "part 1: 7 of 7 final" in D.status(rd)


@pytest.mark.cpp
@pytest.mark.parametrize("cut", [False, True])
def test_041_r40_merge_uses_the_replay_of_the_last_try_only(tmp_path, monkeypatch, cut):
    rnd = t0_round(tmp_path, 1)
    rd, plan = rnd.dir, rnd.plan
    played: list = []
    seed = plan.seed_of(3)
    h, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game({(seed, 1)}, played))
    cfg = cfg_of(tmp_path)
    reps = D.part_dir(rd, 1) / "replays"
    try:
        assert play(cfg, rnd, [1], addr) == 1 and (reps / "g3.rep").read_bytes() == b"rep3"
        if cut:
            (reps / "g3-a1.rep").write_bytes(b"replay saved, play killed before the record")
            assert D.merge(rd)["lost"] == [3] and not (rd / "replays" / "g3.rep").exists()
        h.run_game = breaking_game(set(), played, {seed: None})
        assert play(cfg, rnd, [1], addr) == 1
        assert not (rd / "DONE").exists() and not (rd / "replays" / "g3.rep").exists()
        r = D.merge(rd)
        assert r["final"] == 5 and r["no_replay"] == [3] and r["lost"] == []
        h.run_game = breaking_game(set(), played)
        assert play(cfg, rnd, [1], addr) == 0 and (rd / "DONE").exists()
        assert (rd / "replays" / "g3.rep").read_bytes() == f"rep{run.hostd_id(3, 2)}".encode()
        assert (reps / "g3.rep").read_bytes() == b"rep3", "the replay of the lost try stays"
        assert [r.get("replay") for r in run.read_records(D.part_dir(rd, 1) / "games.jsonl") if r["game_id"] == 3] == ["g3.rep", None, "g3-a2.rep"]
        assert [p for p in played if p[0] == seed] == [(seed, run.hostd_id(3, a)) for a in range(3)]
    finally:
        srv.close()


def finished_round(tmp_path: Path) -> D.Round:
    rnd = oss_round(tmp_path, 1)
    pd = D.part_dir(rnd.dir, 1)
    write_lines(pd / "games.jsonl", [{"game_id": n, "hostd_id": n, "matchup": 0 if n < 4 else 1, "seed": rnd.plan.seed_of(n), "map": "m", "outcome": "Finished",
                                      "replay": f"g{n}.rep"} for n in range(1, 8)])
    (pd / "replays").mkdir()
    for n in range(1, 8):
        (pd / "replays" / f"g{n}.rep").write_bytes(b"rep")
    return rnd


def drive_outage(monkeypatch, name: str, good_reads: int) -> None:
    real_stat, real_read, real_text = os.stat, Path.read_bytes, Path.read_text
    left = [good_reads]

    def stat(path, *a, **kw):
        if str(path).endswith(name):
            if left[0] <= 0:
                raise OSError(5, "drive gone")
            left[0] -= 1
        return real_stat(path, *a, **kw)

    def read(self):
        if self.name == name:
            raise OSError(5, "drive gone")
        return real_read(self)

    def text(self, *a, **kw):
        if self.name == name:
            raise OSError(5, "drive gone")
        return real_text(self, *a, **kw)

    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr(Path, "read_text", text)


def test_020_r23_unreadable_replay_is_an_error_not_a_missing_replay(tmp_path, monkeypatch):
    rnd = finished_round(tmp_path)
    pd = D.part_dir(rnd.dir, 1)
    (pd / "DONE").write_bytes(b"")
    before = (pd / "games.jsonl").read_bytes()
    with monkeypatch.context() as m:
        drive_outage(m, "g3.rep", 0)
        for ask in (lambda: run.settled_games(rnd.plan, pd, redo_lost=True), lambda: D.merge(rnd.dir),
                    lambda: play(cfg_of(tmp_path), rnd, [1], "127.0.0.1:1")):
            with pytest.raises(OSError, match="drive gone"):
                ask()
    assert (pd / "games.jsonl").read_bytes() == before and not (rnd.dir / "games.jsonl").exists()
    assert D.merge(rnd.dir)["done"]


def test_041_r40_merge_does_not_skip_a_replay_it_cannot_copy(tmp_path, monkeypatch):
    rnd = finished_round(tmp_path)
    with monkeypatch.context() as m:
        drive_outage(m, "g3.rep", 2)
        with pytest.raises(OSError, match="drive gone"):
            D.merge(rnd.dir)
    assert not (rnd.dir / "DONE").exists() and not (rnd.dir / "games.jsonl").exists()
    assert D.merge(rnd.dir)["done"] and (rnd.dir / "replays" / "g3.rep").read_bytes() == b"rep"


@pytest.mark.cpp
@pytest.mark.parametrize("why", ["replay gone", "replay empty", "session lost", "hostd lost"])
def test_041_r40_a_done_part_with_a_left_out_game_is_played_again(tmp_path, monkeypatch, why):
    rnd = t0_round(tmp_path)
    rd, plan = rnd.dir, rnd.plan
    played: list = []
    seed = plan.seed_of(3)
    h, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game({(seed, 1)} if why == "session lost" else set(), played))
    cfg, p1 = cfg_of(tmp_path), D.part_dir(rd, 1)
    try:
        assert play(cfg, rnd, [1], addr) == 1 and (p1 / "DONE").exists() == (why != "session lost")
        (p1 / "DONE").write_bytes(b"")
        if why == "replay empty":
            (p1 / "replays" / "g2.rep").write_bytes(b"")
        elif why != "session lost":
            (p1 / "replays" / "g2.rep").unlink()
        tries = 1
        if why == "hostd lost":
            rec = run.latest(run.read_records(p1 / "games.jsonl"))[2]
            with open(p1 / "games.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({**rec, "hostd_id": run.hostd_id(2, 1), "outcome": "Aborted", "detail": "hostd lost: timed out"}) + "\n")
            tries = 2
        h.run_game = breaking_game(set(), played)
        first = len(played)
        assert play(cfg, rnd, [1, 2], addr) == 0 and (rd / "DONE").exists()
        part1 = {plan.seed_of(n) for n in rnd.parts[0]}
        assert [p for p in played[first:] if p[0] in part1] == [(seed, run.hostd_id(2, tries))], "only the left out game, same seed, next try"
        assert (rd / "replays" / "g3.rep").read_bytes() == f"rep{run.hostd_id(2, tries)}".encode()
        (p1 / "replays" / f"g2-a{tries}.rep").unlink()
        n = len(played)
        assert play(cfg, rnd, [1, 2], addr) == 0 and len(played) == n, "a DONE round is not checked again"
    finally:
        srv.close()


@pytest.mark.cpp
@pytest.mark.parametrize("name", ["games.jsonl", "results.jsonl"])
def test_020_r23_unreadable_records_play_no_finished_game_again(tmp_path, monkeypatch, name):
    rnd = t0_round(tmp_path, 1)
    plan, part, out = rnd.plan, rnd.part_plan(1), D.part_dir(rnd.dir, 1)
    played: list = []
    _, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game(set(), played))
    hosts = [P.HostEntry(addr)]
    again = lambda: run.run_plan(part, out, hosts, install_signals=False, redo_lost=True)
    try:
        assert again() == 0 and sorted(s for s, _ in played) == plan.all_seeds(), "no record files: every game is played"
        (out / "DONE").write_bytes(b"")
        before = [(out / f).read_bytes() for f in ("games.jsonl", "results.jsonl")]
        with monkeypatch.context() as m:
            drive_outage(m, name, 0)
            for ask in (again, lambda: play(cfg_of(tmp_path), rnd, [1], addr), lambda: D.merge(rnd.dir)):
                with pytest.raises(OSError, match="drive gone"):
                    ask()
            assert "part 1: records unreadable: " in D.status(rnd.dir)
        assert len(played) == 6 and not (rnd.dir / "games.jsonl").exists()
        assert [(out / f).read_bytes() for f in ("games.jsonl", "results.jsonl")] == before
        assert play(cfg_of(tmp_path), rnd, [1], addr) == 0 and (rnd.dir / "DONE").exists() and len(played) == 6
    finally:
        srv.close()


def test_048_r6_merge_copies_decision_records_under_round_numbers(tmp_path):
    from uranium import decisions

    rnd = oss_round(tmp_path)
    rd, p1 = rnd.dir, D.part_dir(rnd.dir, 1)
    write_lines(p1 / "games.jsonl", [{"game_id": 2, "hostd_id": run.hostd_id(2, a), "matchup": 0, "seed": rnd.plan.seed_of(3), "map": "FightingSpirit",
                                      "outcome": o, "detail": None, "wall_s": 1} for a, o in ((0, "Stopped"), (1, "Finished"))])
    (p1 / "replays").mkdir()
    (p1 / "replays" / "g2.rep").write_bytes(b"rep")
    blobs = {a: f"record {a}".encode() for a in (0, 1)}
    write_lines(p1 / "results.jsonl", [{"game_id": run.hostd_id(2, a), "slot": 0, "player_index": 0, "winner": 0, "end_frame": 900,
                                        decisions.KEY: decisions.info(b, 3)} for a, b in blobs.items()])
    with pytest.raises(D.RoundError, match="part 1 game 2.*missing"):
        D.merge(rd)
    (p1 / "records").mkdir()
    (p1 / "records" / decisions.file_name(2, 1, 0)).write_bytes(blobs[1])
    D.merge(rd)
    assert [p.name for p in (rd / "records").iterdir()] == ["g3-a1-p0.urd"]
    assert decisions.Records(rd).read(3) == blobs[1]


def test_048_r6_records_of_left_out_games_stay_out_of_the_round(tmp_path):
    from uranium import decisions

    rnd = t0_round(tmp_path, 1)
    rd, pd = rnd.dir, D.part_dir(rnd.dir, 1)

    def rec(n, attempt=0):
        return {"game_id": n, "hostd_id": run.hostd_id(n, attempt), "matchup": 0, "seed": rnd.plan.seed_of(n), "map": "CircuitBreaker",
                "outcome": "Finished", "detail": None, "wall_s": 1}

    def ses(n, end=900, attempt=0):
        blob = f"record {n} {attempt}".encode()
        (pd / "records" / decisions.file_name(n, attempt, 0)).write_bytes(blob)
        return {"game_id": run.hostd_id(n, attempt), "slot": 0, "player_index": 0, "winner": 0, "end_frame": end, "error": 0,
                "reason": "Elimination" if end else "Disconnected", decisions.KEY: decisions.info(blob, 1)}

    (pd / "records").mkdir(parents=True)
    (pd / "replays").mkdir()
    (pd / "replays" / "g1.rep").write_bytes(b"1")
    write_lines(pd / "games.jsonl", [rec(1), rec(2)])
    write_lines(pd / "results.jsonl", [ses(1), ses(2, None)])
    assert D.merge(rd)["lost"] == [2]
    assert [p.name for p in (rd / "records").iterdir()] == ["g1-p0.urd"]
    assert decisions.Records(rd).missing([1, 2]) == [2]
    (pd / "replays" / "g2.rep").write_bytes(b"2")
    write_lines(pd / "games.jsonl", [rec(1), rec(2), rec(2, 1)])
    write_lines(pd / "results.jsonl", [ses(1), ses(2, None), ses(2, attempt=1)])
    assert D.merge(rd)["lost"] == []
    assert sorted(p.name for p in (rd / "records").iterdir()) == ["g1-p0.urd", "g2-a1-p0.urd"]
    assert decisions.Records(rd).read(2) == b"record 2 1"


def write_tries(rnd: D.Round, tries: dict[int, list[str]]) -> Path:
    pd = D.part_dir(rnd.dir, 1)
    (pd / "replays").mkdir(exist_ok=True)
    games, sessions = [], []
    for n in range(1, 7):
        for a, what in enumerate(tries.get(n, ["ok"])):
            hid, name = run.hostd_id(n, a), run.replay_name(n, a)
            outcome, _, detail = what.partition(": ") if ": " in what else ("Finished", "", None)
            played = outcome == "Finished"
            kept = played and what not in ("no replay", "both")
            games.append({"game_id": n, "hostd_id": hid, "matchup": 0 if n < 3 else 1, "seed": rnd.plan.seed_of(n), "map": "m", "outcome": outcome,
                          "detail": detail, **({"replay": name if kept else None} if played else {})})
            if kept:
                (pd / "replays" / name).write_bytes(f"rep{hid}".encode())
            sessions += [{"game_id": hid, "slot": s, "player_index": s, "winner": 0, "error": 0,
                          "end_frame": None if s == 0 and what in ("lost", "both") or not played else 900} for s in range(1 if n < 3 else 2)]
    write_lines(pd / "games.jsonl", games)
    write_lines(pd / "results.jsonl", sessions)
    return pd


LOST, GONE, WALL = run.SESSION_LOST, run.REPLAY_MISSING, run.WALL_LIMIT


@pytest.mark.parametrize("tries,why", [
    (["lost"] * 4, [LOST] * 4),
    (["no replay"] * 4, [GONE] * 4),
    (["lost", "no replay", "both", "no replay"], [LOST, GONE, LOST, GONE]),
    (["lost"] * 3, None),
    (["lost", "no replay", "lost", "ok"], None),
    (["lost"] * 3 + ["Stopped: x"], None),
    (["lost"] * 3 + ["Aborted: hostd lost: timed out"], None),
    (["Aborted: bridge never connected (0 of 1 sessions)"] * 5, None),
    (["Rejected: configuration quarantined"] * 5, None),
    (["Stopped: x", "lost", "Aborted: hostd lost: timed out", "no replay", "Stopped: x", "lost", "lost"], [LOST, GONE, LOST, LOST]),
    (["lost"] * 4 + ["Aborted: hostd lost: timed out"], [LOST] * 4),
    (["lost"] * 5 + ["ok"], None),
    (["Timeout: x"], [WALL]),
    (["lost", "Timeout: x"], [LOST, WALL]),
    (["Timeout: x", "lost"], [WALL, LOST]),
    (["Timeout: x", "Aborted: hostd lost: timed out"], [WALL]),
    (["Timeout: x", "ok"], None),
])
def test_041_r40_only_broken_tries_count_to_giving_a_game_up(tmp_path, tries, why):
    rnd = t0_round(tmp_path, 1)
    rd = rnd.dir
    pd = write_tries(rnd, {3: tries})
    _, _, gave = run.lost_games(D.load_plan(rnd.part_plan(1)), pd)
    assert gave == ({3: why} if why else {})
    settled = why is not None or tries[-1] == "ok"
    assert D.part_done(rnd, 1) is False
    (pd / "DONE").write_bytes(b"")
    assert D.part_done(rnd, 1) == settled
    r = D.merge(rd)
    assert (r["done"], (rd / "DONE").exists(), r["missing"]) == (settled, settled, 0 if settled else 1)
    assert r["gave_up"] == ([3] if why else []) and r["final"] == (6 if tries[-1] == "ok" else 5)
    if why:
        assert r["lost"] == r["no_replay"] == [] and D.all_recorded(rnd, 1)
        g3 = jsonl(rd / "games.jsonl")[2]
        assert (g3["outcome"], g3["no_result"], g3["gave_up"]) == ("Aborted", why[-1], why)
        assert not (rd / "replays" / "g3.rep").exists() and not any(s["part_hostd_id"] % run.ATTEMPT_STRIDE == 3 for s in jsonl(rd / "results.jsonl"))


def test_041_r40_a_given_up_game_does_not_finish_a_round_with_another_game_missing(tmp_path):
    rnd = t0_round(tmp_path, 1)
    for other in ("Stopped: x", "Aborted: hostd lost: timed out", "lost"):
        write_tries(rnd, {3: ["lost"] * 4, 5: [other]})
        r = D.merge(rnd.dir)
        assert r["gave_up"] == [3] and r["missing"] == 1 and not r["done"] and not (rnd.dir / "DONE").exists()
    pd = D.part_dir(rnd.dir, 1)
    write_lines(pd / "games.jsonl", [g for g in run.read_records(pd / "games.jsonl") if g["game_id"] != 5])
    assert not D.merge(rnd.dir)["done"]


def test_041_r40_an_unreadable_replay_of_an_earlier_try_is_not_a_broken_try(tmp_path, monkeypatch):
    rnd = t0_round(tmp_path, 1)
    pd = write_tries(rnd, {3: ["ok", "no replay", "no replay", "no replay"]})
    with monkeypatch.context() as m:
        drive_outage(m, "g3.rep", 0)
        for ask in (lambda: run.settled_games(rnd.plan, pd, redo_lost=True), lambda: D.merge(rnd.dir)):
            with pytest.raises(OSError, match="drive gone"):
                ask()
    assert not (rnd.dir / "games.jsonl").exists()
    assert D.merge(rnd.dir)["gave_up"] == []


def test_041_r40_a_done_round_keeps_its_given_up_games(tmp_path):
    rnd = t0_round(tmp_path, 1)
    rd = rnd.dir
    pd = write_tries(rnd, {3: ["lost", "no replay", "lost", "no replay"], 4: ["lost", "lost", "lost", "ok"]})
    assert D.merge(rd)["done"]
    files = [rd / f for f in ("games.jsonl", "results.jsonl", "summary.md")]
    before, state = [f.read_bytes() for f in files], D.status(rd)
    assert "5 of 6 final, 1 given up: [3]" in state
    for f in (pd / "replays").iterdir():
        f.unlink()
    r = D.merge(rd)
    assert r["done"] and r["final"] == 5 and r["gave_up"] == [3]
    assert [f.read_bytes() for f in files] == before and D.status(rd) == state


def test_041_r40_merge_cut_before_done_gives_the_same_round(tmp_path, monkeypatch):
    rnd = t0_round(tmp_path, 1)
    rd = rnd.dir
    write_tries(rnd, {3: ["lost"] * 4})
    real = D.write_durable

    def cut(path, data):
        if path.name == "DONE":
            raise KeyboardInterrupt
        real(path, data)

    with monkeypatch.context() as m:
        m.setattr(D, "write_durable", cut)
        with pytest.raises(KeyboardInterrupt):
            D.merge(rd)
    files = [rd / f for f in ("games.jsonl", "results.jsonl", "summary.md")]
    before = [f.read_bytes() for f in files]
    assert not (rd / "DONE").exists()
    assert D.merge(rd)["done"] and (rd / "DONE").exists() and [f.read_bytes() for f in files] == before


@pytest.mark.cpp
@pytest.mark.parametrize("cut", [False, True])
def test_041_r40_a_game_broken_four_times_is_given_up_and_the_round_ends(tmp_path, monkeypatch, capsys, cut):
    from dataclasses import replace

    from uranium.replay import header as rheader
    from uranium.shard import dagger as S
    from uranium.shard import teacher as T

    rnd = t0_round(tmp_path)
    rd, plan = rnd.dir, rnd.plan
    p1, seed = D.part_dir(rd, 1), plan.seed_of(3)
    played: list = []
    broken = breaking_game({(seed, 1)}, played)
    h, srv, addr = breaking_host(tmp_path, monkeypatch, broken)
    cfg = cfg_of(tmp_path)
    try:
        for _ in range(3):
            assert play(cfg, rnd, [1, 2], addr) == 1 and not (rd / "DONE").exists()
        if cut:
            h.run_game = lambda *a: replace(broken(*a), outcome="Stopped", replay=None)
            assert play(cfg, rnd, [1, 2], addr) == 130 and not (rd / "DONE").exists()
            h.run_game = broken
            (p1 / "replays" / "g2-a4.rep").write_bytes(b"replay saved, play killed before the record")
            with open(p1 / "results.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"game_id": run.hostd_id(2, 4), "slot": 0, "player_index": 0, "end_frame": None, "error": 0, "routed_ns": 1}) + "\n")
        capsys.readouterr()
        assert play(cfg, rnd, [1, 2], addr) == 0
        assert "5 of 6 games final, DONE, given up: [3]" in "".join(capsys.readouterr())
        assert (p1 / "DONE").exists() and (rd / "DONE").exists() and len([p for p in played if p[0] == seed]) == 4 + cut
        n = len(played)
        assert play(cfg, rnd, [1, 2], addr) == 0 and len(played) == n
    finally:
        srv.close()
    games = {g["game_id"]: g for g in jsonl(rd / "games.jsonl")}
    assert {g: (x["outcome"], x.get("gave_up")) for g, x in games.items()} == {
        **{g: ("Finished", None) for g in (1, 2, 4, 5, 6)}, 3: ("Aborted", [LOST] * 4)}
    assert sorted(p.name for p in (rd / "replays").iterdir()) == [f"g{g}.rep" for g in (1, 2, 4, 5, 6)]
    md = (rd / "summary.md").read_text(encoding="utf-8")
    assert "given up after 3 more tries or at the wall-clock limit (left out for good, 041-R40): 1 games: g3 (part 1, session lost x4)" in md and "played again by" not in md
    assert "part 1: 2 of 3 final, 1 given up: [3], DONE" in D.status(rd)
    monkeypatch.setattr(T, "scan_bytes", lambda data: {"sha256": hashlib.sha256(data).hexdigest(), "frames": 900, "players": [
        {"id": 0, "race": rheader.RACE_TERRAN, "name": b"p0-t0".hex()}, {"id": 1, "race": rheader.RACE_ZERG, "name": b"p1-zz".hex()}]})
    got = S.write_list(rd, tmp_path)
    assert got["games"] == 6 and got["kept"] == 5 and len(S.list_keys(rd)) == 5
    assert "g3.rep" not in (rd / S.LIST).read_text(encoding="utf-8")
    assert [(x["game_id"], x["why"]) for x in jsonl(rd / S.DECISIONS) if not x["keep"]] == [(3, "outcome Aborted keeps no replay (020-R15)")]


def write_recorded(rnd: D.Round, tries: dict[int, list[str]]) -> Path:
    from uranium import decisions

    pd = D.part_dir(rnd.dir, 1)
    write_tries(rnd, {n: ["ok" if w == "no record" else w for w in ws] for n, ws in tries.items()})
    (pd / "records").mkdir(exist_ok=True)
    rows = jsonl(pd / "results.jsonl")
    for s in rows:
        a, n = divmod(s["game_id"], run.ATTEMPT_STRIDE)
        if s["slot"] == 0:
            s["policy"] = "model"
            if tries.get(n, ["ok"])[a] != "no record":
                blob = f"record {n} {a}".encode()
                (pd / "records" / decisions.file_name(n, a, 0)).write_bytes(blob)
                s[decisions.KEY] = decisions.info(blob, 1)
    write_lines(pd / "results.jsonl", rows)
    return pd


def test_041_r40_a_game_without_its_decision_record_is_played_again(tmp_path):
    from uranium import decisions

    none = run.RECORD_MISSING
    rnd = t0_round(tmp_path, 1)
    rd = rnd.dir
    part = D.load_plan(rnd.part_plan(1))
    pd = write_recorded(rnd, {3: ["no record"], 5: ["lost", "no record"]})
    (pd / "DONE").write_bytes(b"")
    assert rnd.recorded and run.settled_games(part, pd, True, True) == {1, 2, 4, 6} and not D.part_done(rnd, 1)
    r = D.merge(rd)
    assert r["no_record"] == [3, 5] and r["final"] == 4 and r["lost"] == r["no_replay"] == r["gave_up"] == [] and not r["done"]
    assert sorted(p.name for p in (rd / "records").iterdir()) == [f"g{n}-p0.urd" for n in (1, 2, 4, 6)]
    assert "without its decision record" in (rd / "summary.md").read_text(encoding="utf-8") and "2 left out without a decision record: [3, 5]" in D.status(rd)
    write_recorded(rnd, {3: ["no record", "ok"], 5: ["lost", "no record", "no replay", "no record"]})
    assert D.part_done(rnd, 1)
    r = D.merge(rd)
    assert r["done"] and r["no_record"] == [] and r["gave_up"] == [5] and r["final"] == 5
    assert jsonl(rd / "games.jsonl")[4]["gave_up"] == [LOST, none, GONE, none]
    assert sorted(p.name for p in (rd / "records").iterdir()) == ["g1-p0.urd", "g2-p0.urd", "g3-a1-p0.urd", "g4-p0.urd", "g6-p0.urd"]
    assert decisions.Records(rd).missing([1, 2, 3, 4, 6]) == []
    before = (rd / "games.jsonl").read_bytes()
    assert D.merge(rd)["done"] and (rd / "games.jsonl").read_bytes() == before


def test_041_r40_a_record_file_gone_before_the_merge_is_a_missing_record(tmp_path):
    rnd = t0_round(tmp_path, 1)
    pd = write_recorded(rnd, {})
    (pd / "records" / "g4-p0.urd").unlink()
    assert run.settled_games(D.load_plan(rnd.part_plan(1)), pd, True, True) == {1, 2, 3, 5, 6}
    r = D.merge(rnd.dir)
    assert r["no_record"] == [4] and r["final"] == 5 and not r["done"]


def test_041_r40_a_round_planned_without_decision_records_keeps_its_games(tmp_path):
    rnd = t0_round(tmp_path, 1)
    info = json.loads((rnd.dir / D.INFO).read_text(encoding="utf-8"))
    del info["decision_records"]
    (rnd.dir / D.INFO).write_text(json.dumps(info), encoding="utf-8")
    write_recorded(rnd, {3: ["no record"]})
    again = t0_round(tmp_path, 1)
    assert not again.recorded and D.merge(rnd.dir)["done"]


@pytest.mark.cpp
def test_041_r40_play_repeats_a_game_whose_record_was_not_written(tmp_path, monkeypatch):
    from uranium import decisions
    from test_runner_run import SpecTag

    rnd = t0_round(tmp_path)
    rd, plan = rnd.dir, rnd.plan
    played: list = []
    _, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game(set(), played))
    real_end, real_write = SpecTag.end, run.write_durable
    monkeypatch.setattr(run, "KEEP_PAUSE_S", 0.0)

    def end(self, game, result):
        out = real_end(self, game, result) or {}
        if result.player_index != 0:
            return out
        blob = f"record {game.game_id}".encode()
        return {**out, "policy": "model", decisions.KEY: decisions.info(blob, 1), decisions.BLOB_KEY: blob}

    def write(path, data):
        if path.name == "g2-p0.urd" and path.parent.parent.name == "p1":
            raise OSError("drive gone")
        real_write(path, data)

    monkeypatch.setattr(SpecTag, "end", end)
    monkeypatch.setattr(run, "write_durable", write)
    cfg, p1 = cfg_of(tmp_path), D.part_dir(rd, 1)
    try:
        assert play(cfg, rnd, [2, 1], addr) != 0
        assert (D.part_dir(rd, 2) / "DONE").exists() and not (p1 / "DONE").exists() and not (rd / "DONE").exists()
        assert D.merge(rd)["no_record"] == [3]
        first = len(played)
        assert play(cfg, rnd, [1, 2], addr) == 0
        assert played[first:] == [(plan.seed_of(3), run.hostd_id(2, 1))]
        assert (rd / "DONE").exists() and decisions.Records(rd).missing(range(1, 7)) == []
        assert decisions.Records(rd).read(3) == f"record {run.hostd_id(2, 1)}".encode()
    finally:
        srv.close()


@pytest.mark.parametrize("tries,gone", [(["lost"] * 3 + ["ok"], 3), (["ok"] + ["lost"] * 3, 0), (["lost"] * 4 + ["ok"], 4)])
def test_041_r40_a_recorded_replay_that_vanished_is_not_a_broken_try(tmp_path, tries, gone):
    rnd = t0_round(tmp_path, 1)
    rd = rnd.dir
    pd = write_tries(rnd, {3: tries})
    (pd / "DONE").write_bytes(b"")
    (pd / "replays" / run.replay_name(3, gone)).unlink()
    r = D.merge(rd)
    assert r["gave_up"] == [] and sorted(r["lost"] + r["no_replay"]) == [3] and r["missing"] == 1
    assert not r["done"] and not (rd / "DONE").exists() and not D.part_done(rnd, 1)
    assert run.settled_games(D.load_plan(rnd.part_plan(1)), pd, redo_lost=True) == {1, 2, 4, 5, 6}


def test_041_r40_a_done_round_without_its_games_file_is_not_merged_again(tmp_path):
    rnd = t0_round(tmp_path, 1)
    rd = rnd.dir
    write_tries(rnd, {3: ["lost", "lost", "lost", "no replay"]})
    assert D.merge(rd)["gave_up"] == [3]
    games = (rd / "games.jsonl").read_bytes()
    (rd / "games.jsonl").unlink()
    with pytest.raises(D.RoundError, match="remove the round DONE and run `dagger-round merge` again"):
        D.merge(rd)
    assert not (rd / "games.jsonl").exists()
    (rd / "DONE").unlink()
    assert D.merge(rd)["done"] and (rd / "games.jsonl").read_bytes() == games


@pytest.mark.parametrize("tries,gone,gave", [
    (["lost"] * 3 + ["ok"], [3], None),
    (["ok"] * 4, [0, 1, 2, 3], None),
    (["no record"] * 3 + ["ok"], [3], None),
    (["no record"] * 4, [], [run.RECORD_MISSING] * 4),
])
def test_041_r40_a_received_record_that_vanished_is_not_a_broken_try(tmp_path, tries, gone, gave):
    from uranium import decisions

    rnd = t0_round(tmp_path, 1)
    pd = write_recorded(rnd, {3: tries})
    for a in gone:
        (pd / "records" / decisions.file_name(3, a, 0)).unlink()
    r = D.merge(rnd.dir)
    assert r["gave_up"] == ([3] if gave else []) and r["no_record"] == ([] if gave else [3]) and r["done"] == bool(gave)
    _, left, got = run.lost_games(D.load_plan(rnd.part_plan(1)), pd, True)
    assert left == {3: run.RECORD_MISSING} and got == ({3: gave} if gave else {})


def many_round(tmp_path: Path, total: int, gave: int) -> D.Round:
    t = tmp_path / "many.toml"
    t.write_text(OSS.split("[[matchup]]")[0] + f"""[[matchup]]
map = "fighting_spirit"
games = {total}
p0 = {{ kind = "oss", name = "ub", race = "terran" }}
p1 = {{ kind = "oss", name = "zz", race = "zerg" }}
""", encoding="utf-8")
    rnd = D.prepare(tmp_path / "round", 2, CKPT, 2, t, check=False)
    for k, nums in enumerate(rnd.parts, 1):
        pd = D.part_dir(rnd.dir, k)
        (pd / "replays").mkdir()
        rows = []
        for g, n in enumerate(nums, 1):
            for a in range(4 if n <= gave else 1):
                rows.append({"game_id": g, "hostd_id": run.hostd_id(g, a), "matchup": 0, "seed": rnd.plan.seed_of(n), "map": "m", "outcome": "Finished",
                             "replay": None if n <= gave else f"g{g}.rep"})
            if n > gave:
                (pd / "replays" / f"g{g}.rep").write_bytes(b"rep")
        write_lines(pd / "games.jsonl", rows)
    return rnd


@pytest.mark.parametrize("total,gave,limit", [(900, 8, 9), (900, 9, 9), (900, 10, 9), (99, 1, 1), (99, 2, 1), (20, 0, 1), (199, 2, 1), (200, 2, 2)])
def test_041_r40_more_given_up_games_than_one_percent_do_not_finish_the_round(tmp_path, total, gave, limit):
    rnd = many_round(tmp_path, total, gave)
    r = D.merge(rnd.dir)
    assert r["give_up_limit"] == limit and r["gave_up"] == list(range(1, gave + 1)) and r["final"] == total - gave and r["missing"] == 0
    fits = gave <= limit
    assert (r["done"], r["over_limit"], (rnd.dir / "DONE").exists(), (rnd.dir / D.REDO).exists()) == (fits, not fits, fits, not fits)
    if not fits:
        owed = [run.owed_games({n: [GONE] * 4 for n in range(1, len(nums) + 1)}, D.part_redo(rnd, k)) for k, nums in enumerate(rnd.parts, 1)]
        assert sorted(rnd.parts[k][g - 1] for k in (0, 1) for g in owed[k]) == r["gave_up"] and all(owed)
        with pytest.raises(D.RoundError, match=f"{gave} of {total} games given up, at most {limit} may be"):
            D.refuse_over_limit(r)


def test_041_r40_over_the_limit_is_an_error_with_the_reasons(tmp_path, monkeypatch, capsys):
    rnd = t0_round(tmp_path, 1)
    rd = rnd.dir
    write_recorded(rnd, {2: ["lost"] * 4, 3: ["lost", "lost", "lost", "no replay"], 4: ["no record"] * 4, 5: ["lost"] * 4})

    def none():
        raise RuntimeError("no shared drive")

    monkeypatch.setattr(D, "storage", none)
    said = "session lost 2, replay missing 1, decision record missing 1, wall-clock limit 0"
    for first in (True, False):
        assert D.main(["merge", "--round", "2", "--dir", str(rd)]) == 2
        out = capsys.readouterr()
        assert "4 of 6 games given up, at most 1 may be" in out.err and said in out.err
        assert ("not finished yet: given up games still to be played once more: [2, 3, 4, 5]" in out.err) != first
        assert json.loads(out.out)["gave_up"] == [2, 3, 4, 5]
        md = (rd / "summary.md").read_text(encoding="utf-8")
        assert "more than the limit of 1, not DONE" in md and said in md and not (rd / "DONE").exists()
        assert json.loads((rd / D.REDO).read_text(encoding="utf-8")) == {"2": 4, "3": 4, "4": 4, "5": 4}
    assert "4 given up: [2, 3, 4, 5], to be played once more: [2, 3, 4, 5]" in D.status(rd)


@pytest.mark.parametrize("cut", [False, True])
def test_041_r40_each_given_up_game_is_played_once_more_before_the_round_ends(tmp_path, cut):
    rnd = t0_round(tmp_path, 1)
    rd, part = rnd.dir, D.load_plan(rnd.part_plan(1))
    bad = ["lost"] * 4

    def left(tries):
        pd = write_tries(rnd, tries)
        (pd / "DONE").write_bytes(b"")
        got = set(range(1, 7)) - run.settled_games(part, pd, True, rnd.recorded, D.part_redo(rnd, 1))
        assert D.part_done(rnd, 1) == (not got)
        return got

    assert left({3: bad, 4: bad}) == set()
    assert D.merge(rd)["over_limit"] and left({3: bad, 4: bad}) == {3, 4}
    if cut:
        for tries in ({3: bad + ["ok"], 4: bad}, {3: bad + ["ok"], 4: bad + ["Stopped: x"]},
                      {3: bad + ["ok"], 4: bad + ["Stopped: x", "Aborted: hostd lost: timed out"]}):
            assert left(tries) == {4}
            r = D.merge(rd)
            assert r["gave_up"] == [4] and not r["over_limit"] and not r["done"] and not (rd / "DONE").exists()
            assert "1 still to be played once more, the limit is 1" in (rd / "summary.md").read_text(encoding="utf-8")
    tries = {3: bad + ["ok"], 4: bad + (["Stopped: x", "Aborted: hostd lost: timed out"] if cut else []) + ["lost"]}
    assert left(tries) == set()
    r = D.merge(rd)
    assert r["done"] and (rd / "DONE").exists() and r["gave_up"] == [4] and r["final"] == 5
    assert jsonl(rd / "games.jsonl")[3]["gave_up"] == [LOST] * 5 and (rd / "replays" / "g3.rep").exists()


def test_041_r40_games_still_over_the_limit_are_played_once_per_play(tmp_path):
    rnd = t0_round(tmp_path, 1)
    for n in (4, 5, 6):
        write_tries(rnd, {3: ["lost"] * n, 4: ["lost"] * n})
        assert D.merge(rnd.dir)["over_limit"]
        assert D.redo_games(rnd.dir) == {3: n, 4: n}


def test_041_r40_a_done_round_is_not_measured_against_the_limit(tmp_path, monkeypatch):
    rnd = t0_round(tmp_path, 1)
    rd = rnd.dir
    write_tries(rnd, {3: ["lost"] * 4, 4: ["lost"] * 4})
    with monkeypatch.context() as m:
        m.setattr(D, "give_up_limit", lambda games: 6)
        assert D.merge(rd)["done"]
    before, state = (rd / "games.jsonl").read_bytes(), D.status(rd)
    r = D.merge(rd)
    assert r["done"] and not r["over_limit"] and r["gave_up"] == [3, 4] and not (rd / D.REDO).exists()
    assert (rd / "games.jsonl").read_bytes() == before and D.status(rd) == state
    assert play(cfg_of(tmp_path), rnd, [1], "127.0.0.1:1") == 0


@pytest.mark.cpp
@pytest.mark.parametrize("split", [False, True])
def test_041_r40_play_ends_over_the_limit_and_finishes_after_the_cause_is_fixed(tmp_path, monkeypatch, split):
    rnd = t0_round(tmp_path)
    rd, plan = rnd.dir, rnd.plan
    s3, s4 = plan.seed_of(3), plan.seed_of(4)
    assert 3 in rnd.parts[0] and 4 in rnd.parts[1]
    played: list = []
    h, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game({(s3, 1), (s4, 1)}, played))
    cfg = cfg_of(tmp_path)
    try:
        for _ in range(3):
            assert play(cfg, rnd, [1, 2], addr) == 1
        with pytest.raises(D.RoundError, match="2 of 6 games given up, at most 1 may be \\(session lost 2, replay missing 0, decision record missing 0, wall-clock limit 0\\)"):
            play(cfg, rnd, [1, 2], addr)
        assert not (rd / "DONE").exists() and len(played) == 4 + 2 * 4
        h.run_game = breaking_game({(s4, 1)}, played)
        n = len(played)
        if split:
            assert play(cfg, rnd, [1], addr) == 1 and not (rd / "DONE").exists() and [s for s, _ in played[n:]] == [s3]
            assert play(cfg_of(tmp_path, "hB"), rnd, [2], addr) == 0
        else:
            assert play(cfg, rnd, [1, 2], addr) == 0
        assert sorted(s for s, _ in played[n:]) == sorted([s3, s4]) and (rd / "DONE").exists()
        games = {g["game_id"]: g for g in jsonl(rd / "games.jsonl")}
        assert [x for x, g in games.items() if g["outcome"] != "Finished"] == [4] and games[4]["gave_up"] == [LOST] * 5
        assert (rd / "replays" / "g3.rep").read_bytes() == f"rep{run.hostd_id(2, 4)}".encode()
        n = len(played)
        assert play(cfg, rnd, [1, 2], addr) == 0 and len(played) == n
    finally:
        srv.close()


@pytest.mark.cpp
@pytest.mark.parametrize("call,error,counts", [("connected", ConnectionResetError, False), ("results", TimeoutError, False),
                                               ("connected", RuntimeError, True)])
def test_041_r40_tries_cut_by_a_dead_inference_server_do_not_count(tmp_path, monkeypatch, call, error, counts):
    from uranium.runner import agent as ag

    rnd = t0_round(tmp_path, 1)
    rd, seed = rnd.dir, rnd.plan.seed_of(3)
    played: list = []
    h, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game({(seed, 1)}, played))
    cfg = cfg_of(tmp_path)

    def gone(self, game_id, want):
        raise error("inference server gone")

    try:
        with monkeypatch.context() as m:
            m.setattr(ag.LocalAgent, call, gone)
            plain = tmp_path / "plain"
            assert run.run_plan(rnd.part_plan(1), plain, [P.HostEntry(addr)], install_signals=False) == 0
            assert not any(run.AGENT_GONE in r for r in run.read_records(plain / "games.jsonl"))
            for i in range(5):
                assert play(cfg, rnd, [1], addr) == (0 if counts and i >= 3 else 1)
        rows = [r for r in run.read_records(D.part_dir(rd, 1) / "games.jsonl") if r["seed"] == seed]
        if counts:
            assert len(rows) == 4 and not any(run.AGENT_GONE in r for r in rows) and D.merge(rd)["gave_up"] == [3]
            return
        assert len(rows) == 5 and all(r[run.AGENT_GONE] is True for r in rows) and not (rd / "DONE").exists()
        assert D.merge(rd)["gave_up"] == [] and D.merge(rd)["lost"] == [3]
        for i in range(4):
            assert play(cfg, rnd, [1], addr) == (1 if i < 3 else 0)
        assert D.merge(rd)["gave_up"] == [3] and jsonl(rd / "games.jsonl")[2]["gave_up"] == [LOST] * 4
    finally:
        srv.close()


@pytest.mark.cpp
@pytest.mark.parametrize("end", ["Aborted", "Timeout"])
def test_041_r40_a_game_aborted_by_a_dead_inference_server_is_played_again(tmp_path, monkeypatch, end):
    from dataclasses import replace

    from uranium.runner import agent as ag

    rnd = t0_round(tmp_path, 1)
    rd, seed = rnd.dir, rnd.plan.seed_of(3)
    dead = {"on": True}
    played: list = []
    cut, whole = breaking_game({(seed, 0), (seed, 1)}, played), breaking_game(set(), played)
    real = ag.LocalAgent.connected

    def both_cut(cfg, platform, spec, stop):
        if spec.seed != seed or not dead["on"]:
            return whole(cfg, platform, spec, stop)
        r = cut(cfg, platform, spec, stop)
        return replace(r, outcome=end, reason="launcher exit codes [0, -13]", replay=None)

    def connected(self, game_id, want):
        if dead["on"] and game_id % run.ATTEMPT_STRIDE == 3:
            raise BrokenPipeError("inference server gone")
        return real(self, game_id, want)

    h, srv, addr = breaking_host(tmp_path, monkeypatch, both_cut)
    monkeypatch.setattr(ag.LocalAgent, "connected", connected)
    cfg = cfg_of(tmp_path)
    try:
        for i in range(5):
            assert play(cfg, rnd, [1], addr) != 0 and not (rd / "DONE").exists() and not (D.part_dir(rd, 1) / "DONE").exists()
            h.aborts.clear()
        merged = D.merge(rd)
        assert merged["final"] == rnd.plan.games() - 1 and merged["gave_up"] == [] and not merged["done"]
        dead["on"] = False
        n = len(played)
        assert play(cfg, rnd, [1], addr) == 0 and (rd / "DONE").exists() and [s for s, _ in played[n:]] == [seed]
        assert [g["outcome"] for g in jsonl(rd / "games.jsonl")] == ["Finished"] * rnd.plan.games() and (rd / "replays" / "g3.rep").exists()
    finally:
        srv.close()


def ending(rows: dict[int, dict], played: list, cut: bool = True):
    from dataclasses import replace

    whole = breaking_game(set(), played)

    def play_game(cfg, platform, spec, stop):
        end = rows.get(spec.seed)
        if end is None:
            return whole(cfg, platform, spec, stop)
        r = breaking_game({(spec.seed, 0), (spec.seed, 1)} if cut else set(), played)(cfg, platform, spec, stop)
        return replace(r, replay=None, **end)

    return play_game


@pytest.mark.cpp
@pytest.mark.parametrize("game,why", [(3, "launcher exit codes [0, -13]; p0: a ; p1: b"), (3, "launcher exit codes [None, -13]; p0: a ; p1: b"),
                                      (3, "RuntimeError: first launcher did not open its LAN endpoint within 60 s"),
                                      (1, "launcher exit codes [0, -11]; p0: a ; p1: b"), (1, "launcher exit codes [-11, -11]; p0: a ; p1: b"),
                                      (1, "OSS launcher p1 did not exit within 30 s after bridge launcher exited")])
def test_041_r40_a_game_aborted_on_our_side_is_played_again_and_counted(tmp_path, monkeypatch, game, why):
    rnd = t0_round(tmp_path, 1)
    rd, seed = rnd.dir, rnd.plan.seed_of(game)
    played: list = []
    h, srv, addr = breaking_host(tmp_path, monkeypatch, ending({seed: {"outcome": "Aborted", "reason": why}}, played))
    cfg = cfg_of(tmp_path)
    try:
        for tries in (1, 2, 3):
            assert play(cfg, rnd, [1], addr) == 1 and not (rd / "DONE").exists() and D.merge(rd)["lost"] == [game]
            h.aborts.clear()
        assert play(cfg, rnd, [1], addr) == 0 and (rd / "DONE").exists() and len(played) == 6 + 3
        assert D.merge(rd)["gave_up"] == [game] and jsonl(rd / "games.jsonl")[game - 1]["gave_up"] == [LOST] * 4
    finally:
        srv.close()


@pytest.mark.cpp
@pytest.mark.parametrize("end,why", [
    ({"outcome": "Aborted", "reason": "launcher exit codes [0, -11]; p0: a ; p1: b"}, run.OPPONENT_CRASH),
    ({"outcome": "Aborted", "reason": "launcher exit codes [None, -11]; p0: a ; p1: b"}, run.OPPONENT_CRASH),
    ({"outcome": "Aborted", "reason": "OSS launcher p1 did not exit within 30 s after bridge launcher exited"}, run.OPPONENT_LOST),
    ({"outcome": "Timeout", "reason": ""}, run.OPPONENT_LOST),
])
def test_041_r40_games_the_opponent_broke_stay_out_with_their_reason(tmp_path, monkeypatch, end, why):
    rnd = t0_round(tmp_path, 1)
    rd = rnd.dir
    played: list = []
    _, srv, addr = breaking_host(tmp_path, monkeypatch, ending({rnd.plan.seed_of(1): end}, played, "[None," in end["reason"]))
    try:
        assert play(cfg_of(tmp_path), rnd, [1], addr) == 0 and (rd / "DONE").exists() and len(played) == 6
        assert jsonl(rd / "games.jsonl")[0]["left_out"] == why and f"g1 ({why})" in (rd / "summary.md").read_text(encoding="utf-8")
        assert play(cfg_of(tmp_path), rnd, [1], addr) == 0 and len(played) == 6
    finally:
        srv.close()


@pytest.mark.cpp
@pytest.mark.parametrize("games,ours", [([1, 2], False), ([1], True), ([3], True), ([1, 2], True), ([1, 3], True)])
def test_041_r40_only_timeouts_with_our_session_unfinished_count_to_the_limit(tmp_path, monkeypatch, games, ours):
    rnd = t0_round(tmp_path, 1)
    rd, rows = rnd.dir, {rnd.plan.seed_of(n): {"outcome": "Timeout", "reason": ""} for n in games}
    played: list = []
    h, srv, addr = breaking_host(tmp_path, monkeypatch, ending(rows, played, ours))
    cfg = cfg_of(tmp_path)
    try:
        if ours and len(games) > 1:
            for n in (6, 8):
                with pytest.raises(D.RoundError, match="2 of 6 games given up, at most 1 may be .*wall-clock limit 2"):
                    play(cfg, rnd, [1], addr)
                assert not (rd / "DONE").exists() and len(played) == n
            h.run_game = breaking_game(set(), played)
            assert play(cfg, rnd, [1], addr) == 0 and (rd / "DONE").exists()
            assert sorted(s for s, _ in played[8:]) == [rnd.plan.seed_of(n) for n in games]
            assert [g["outcome"] for g in jsonl(rd / "games.jsonl")] == ["Finished"] * 6
            return
        assert play(cfg, rnd, [1], addr) == 0 and (rd / "DONE").exists() and len(played) == 6
        merged, rec, md = D.merge(rd), jsonl(rd / "games.jsonl"), (rd / "summary.md").read_text(encoding="utf-8")
        assert merged["gave_up"] == (games if ours else []) and merged["left_out"] == ({} if ours else {n: run.OPPONENT_LOST for n in games})
        assert all(rec[n - 1].get("gave_up") == ([run.WALL_LIMIT] if ours else None) for n in games)
        assert ("wall-clock limit 1" in md) == ours and ("left out for good without a count" in md) == (not ours)
        assert play(cfg, rnd, [1], addr) == 0 and len(played) == 6
    finally:
        srv.close()


@pytest.mark.cpp
def test_041_r40_a_round_with_an_unaccounted_game_is_an_error_not_done(tmp_path, monkeypatch, capsys):
    rnd = t0_round(tmp_path, 1)
    rd, seed = rnd.dir, rnd.plan.seed_of(3)
    played: list = []
    h, srv, addr = breaking_host(tmp_path, monkeypatch, ending({seed: {"outcome": "Strange", "reason": "new kind of end"}}, played))
    cfg = cfg_of(tmp_path)
    try:
        for n in (6, 7):
            with pytest.raises(D.RoundError, match=r"not DONE: 1 games are neither .* g3 \(Strange: new kind of end\)"):
                play(cfg, rnd, [1], addr)
            assert not (rd / "DONE").exists() and not (D.part_dir(rd, 1) / "DONE").exists() and len(played) == n
        h.run_game = breaking_game(set(), played)
        assert play(cfg, rnd, [1], addr) == 0 and (rd / "DONE").exists() and len(played) == 8
    finally:
        srv.close()


def test_041_r40_games_without_their_files_in_the_round_folder_are_unaccounted(tmp_path):
    full, empty = tmp_path / "g1.rep", tmp_path / "g2.rep"
    full.write_bytes(b"rep")
    empty.write_bytes(b"")
    kept = {1: [full], 2: [empty], 3: [full, tmp_path / "g3-p0.urd"], 4: []}
    games = {5: {"outcome": "Aborted", "detail": "x"}}
    got = D.unaccounted([1, 2, 3, 4, 5, 6, 7], games, kept, {7})
    assert got == {2: "missing g2.rep", 3: "missing g3-p0.urd", 5: "Aborted: x", 6: "no record: no detail"}


def test_041_r40_games_given_up_while_others_are_redone_join_the_list_once(tmp_path):
    rnd = t0_round(tmp_path, 1)
    rd, bad = rnd.dir, ["lost"] * 4

    def merged(tries):
        write_tries(rnd, tries)
        r = D.merge(rd)
        return r["redo_added"], r["over_limit"], r["to_redo"], D.redo_games(rd), r["done"]

    assert merged({3: bad, 5: bad, 2: ["lost"] * 3, 4: ["lost"] * 3}) == (True, True, [3, 5], {3: 4, 5: 4}, False)
    every = {2: 4, 3: 4, 4: 4, 5: 4}
    assert merged({3: bad, 5: bad, 2: bad, 4: bad}) == (True, True, [2, 3, 4, 5], every, False)
    assert merged({3: bad, 5: bad, 2: bad, 4: bad}) == (False, True, [2, 3, 4, 5], every, False)
    again = {3: bad + ["ok"], 5: bad + ["lost"]}
    assert merged({**again, 2: bad, 4: bad}) == (False, True, [2, 4], every, False)
    assert merged({**again, 2: bad + ["ok"], 4: bad}) == (False, True, [4], every, False)
    assert merged({**again, 2: bad + ["ok"], 4: bad + ["ok"]}) == (False, False, [], every, True)
    assert D.given_up_games(rd) == {5: [LOST] * 5}


@pytest.mark.cpp
def test_041_r40_two_hosts_that_overlap_redo_every_given_up_game(tmp_path, monkeypatch, capsys):
    rnd = t0_round(tmp_path)
    rd, seeds_of = rnd.dir, rnd.plan.seed_of
    assert {3, 5} <= set(rnd.parts[0]) and {4, 6} <= set(rnd.parts[1])
    played: list = []
    h, srv, addr = breaking_host(tmp_path, monkeypatch, breaking_game({(seeds_of(n), 1) for n in (3, 4, 5, 6)}, played))
    a, b = cfg_of(tmp_path), cfg_of(tmp_path, "hB")
    try:
        for _ in range(3):
            assert play(a, rnd, [1, 2], addr) == 1
        with pytest.raises(D.RoundError, match="2 of 6 games given up"):
            play(a, rnd, [1], addr)
        assert D.redo_games(rd) == {3: 4, 5: 4}
        with pytest.raises(D.RoundError, match="4 of 6 games given up"):
            play(b, rnd, [2], addr)
        assert D.redo_games(rd) == {3: 4, 4: 4, 5: 4, 6: 4}
        h.run_game = breaking_game(set(), played)
        n = len(played)
        capsys.readouterr()
        assert play(a, rnd, [1], addr) == 1 and not (rd / "DONE").exists()
        assert "round 2 is not finished yet: given up games still to be played once more: [4, 6]" in "".join(capsys.readouterr())
        assert play(b, rnd, [2], addr) == 0 and (rd / "DONE").exists()
        assert sorted(s for s, _ in played[n:]) == sorted(seeds_of(x) for x in (3, 4, 5, 6))
        assert {g["outcome"] for g in jsonl(rd / "games.jsonl")} == {"Finished"} and len(list((rd / "replays").iterdir())) == 6
    finally:
        srv.close()


@pytest.mark.parametrize("text", ["{", "[1]", '{"3": null}', None])
def test_041_r40_an_unreadable_redo_list_names_the_file_and_the_way_out(tmp_path, monkeypatch, text):
    rnd = t0_round(tmp_path, 1)
    rd = rnd.dir
    write_tries(rnd, {3: ["lost"] * 4, 4: ["lost"] * 4})
    (rd / D.REDO).write_text(text or "{}", encoding="utf-8")
    with monkeypatch.context() as m:
        if text is None:
            drive_outage(m, D.REDO, 0)
        with pytest.raises(D.RoundError, match="remove the file and run `dagger-round merge`") as e:
            D.merge(rd)
        assert str(rd / D.REDO) in str(e.value) and str(rd / D.REDO) in D.status(rd)
    assert not (rd / "games.jsonl").exists() and not (rd / "DONE").exists()
    (rd / D.REDO).unlink()
    assert D.merge(rd)["redo_added"] and D.redo_games(rd) == {3: 4, 4: 4}
