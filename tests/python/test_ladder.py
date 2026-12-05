import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from uranium.ladder import api as ladder_api
from uranium.ladder import lock as ladder_lock
from uranium.ladder import cli, collect, daily, port, redact, schema
from uranium.ladder.api import Api, Http, LadderError, Limiter, RateStats, fix_lone_surrogates, parse_json
from uranium.ladder.lock import CollectorLock

ROOT = Path(__file__).resolve().parents[2]


class FakeServer:
    def __init__(self):
        self.routes: dict[str, tuple[int, bytes]] = {}
        self.arrivals: list[float] = []
        self.paths: list[str] = []
        self.downloads = 0
        self.hold: str | None = None
        self.held = threading.Event()
        self.release = threading.Event()
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                srv.arrivals.append(time.monotonic())
                srv.paths.append(self.path)
                if self.path.startswith("/files/"):
                    srv.downloads += 1
                if srv.hold is not None and self.path == srv.hold:
                    srv.held.set()
                    srv.release.wait(30)
                status, body = srv.routes.get(self.path, (404, b"not found"))
                self.send_response(status)
                if 300 <= status < 400:
                    self.send_header("Location", body.decode())
                    body = b""
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def put(self, path: str, v) -> None:
        self.routes[path] = (200, json.dumps(v).encode())

    def file(self, name: str) -> str:
        return f"http://127.0.0.1:{self.port}/files/{name}"

    def close(self) -> None:
        self.release.set()
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    s = FakeServer()
    yield s
    s.close()


def md5_of(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def api_path(p: str) -> str:
    return "/web-api" + p


def player(toon: str, race: str, results) -> dict:
    gr = {t: {"result": r, "attributes": {}} for t, r in results}
    return {"aurora_id": 1, "name": toon, "gateway_id": 30, "game_info": {"attributes": {"map_name": "Test Map", "map_md5": "00"}},
            "game_result": gr, "info_attributes": {"race": race}, "score": {"base": 2100, "bucket_new": 6, "season_id": 20}}


def replay(link: str, humans: str, t: int) -> dict:
    return {"attributes": {"replay_humans": humans}, "create_time": t, "link": link}


def read_records(paths: collect.Paths) -> list[dict]:
    return [json.loads(line) for line in paths.records.read_text(encoding="utf-8").splitlines()]


def flow_server(s: FakeServer, dup: bytes, new_rep: bytes) -> tuple[dict, dict]:
    pa = player("toonA", "Terran", [("toonA", "Win"), ("toonB", "Loss"), ("", "Undecided")])
    pb = player("toonB", "Zerg", [("toonA", "Win"), ("toonB", "Loss")])
    s.put(api_path("/v1/leaderboard"), {"leaderboards": {
        "1": {"id": 101, "gamemode_id": 1, "gateway_id": 30, "season_id": 20, "name": "Korea"},
        "2": {"id": 100, "gamemode_id": 1, "gateway_id": 30, "season_id": 19, "name": "Korea"}}})
    cols = ["rank", "toon", "gateway_id", "rating", "bucket"]
    s.put(api_path("/v1/leaderboard/101?offset=0&length=2"), {"columns": cols, "rows": [[1, "toonA", 30, 2300, 7], [2, "toonB", 30, 2100, 6]]})
    s.put(api_path("/v1/leaderboard/101?offset=2&length=2"), {"columns": cols, "rows": [[3, "toonC", 30, 1500, 3]]})
    s.put(api_path(schema.profile("toonA", 30)), {"replays": [
        replay("MM-1", "2", 1000), replay("MM-2", "2", 0xFFFFFFFF), replay("123", "2", 1000), replay("MM-3", "6", 1000)]})
    s.put(api_path(schema.profile("toonB", 30)), {"replays": [replay("MM-1", "2", 1000), replay("MM-4", "2", 1000), replay("MM-5", "2", 1000)]})
    s.put(api_path(schema.match_info("MM-1")), {"players": {"1": pa, "2": pb}, "replays": [{"md5": md5_of(new_rep), "url": s.file("1.rep")}]})
    s.put(api_path(schema.match_info("MM-4")), {"unexpected": True})
    s.put(api_path(schema.match_info("MM-5")), {"players": {"1": pa, "2": pb}, "replays": [{"md5": md5_of(dup), "url": s.file("5.rep")}]})
    s.routes["/files/1.rep"] = (200, new_rep)
    s.routes["/files/5.rep"] = (200, dup)
    return pa, pb


PLAN = collect.Plan(gateways=[30], gamemode=1, min_bucket=6, page_size=2)


def test_043_ac2_collect_flow_dedup_resume_schema(server, tmp_path):
    paths = collect.Paths(tmp_path / "ladder", tmp_path / "raw")
    dup = b"seRS fake replay already in personal"
    (paths.raw_root / "personal").mkdir(parents=True)
    (paths.raw_root / "personal" / "x.rep").write_bytes(dup)
    new_rep = b"seRS fake ladder replay 1"
    pa, pb = flow_server(server, dup, new_rep)

    s = collect.run(Http(1000.0), server.port, paths, PLAN, collect.Opts())
    assert s == collect.Summary(ok=1, skipped=1, failed=1)
    assert server.downloads == 2
    stored = list(paths.raw_src.iterdir())
    assert len(stored) == 1 and stored[0].read_bytes() == new_rep
    assert stored[0].name == hashlib.sha256(b"MM-1").hexdigest()[:32] + ".rep"

    lines = read_records(paths)
    by = {r["match"]: r for r in lines}
    assert by["MM-1"]["status"] == "ok" and by["MM-1"]["winner"] == "toonA"
    assert len(by["MM-1"]["players"]) == 2 and by["MM-1"]["map_name"] == "Test Map"
    assert list(by["MM-1"]) == ["match", "status", "sha256", "md5", "file", "season_id", "map_name", "map_md5", "players", "winner", "create_time", "collected_at"]
    assert list(by["MM-1"]["players"][0]) == ["toon", "gateway_id", "race", "rating", "bucket", "reports"]
    assert by["MM-1"]["players"][0]["reports"] == {"toonA": "Win", "toonB": "Loss"}
    assert by["MM-4"]["reason"].startswith("schema:")
    assert by["MM-5"]["reason"] == "duplicate"
    assert not {"MM-2", "MM-3", "123"} & set(by)

    assert collect.run(Http(1000.0), server.port, paths, PLAN, collect.Opts()) == collect.Summary()
    assert server.downloads == 2

    md = collect.status_markdown(paths.records)
    assert "| TvZ | 1 |" in md and "| failed (schema) | 1 |" in md
    assert "toon" not in md

    rep4 = b"seRS fake ladder replay 4"
    pb_no_score = {k: v for k, v in pb.items() if k != "score"}
    server.put(api_path(schema.match_info("MM-4")), {"players": {"1": pa, "2": pb_no_score}, "replays": [{"md5": md5_of(rep4), "url": server.file("4.rep")}]})
    server.routes["/files/4.rep"] = (200, rep4)
    retry = collect.Opts(retry_failed="schema:")
    assert collect.run(Http(1000.0), server.port, paths, PLAN, retry) == collect.Summary(ok=1)
    assert server.downloads == 3
    last = read_records(paths)[-1]
    assert (last["match"], last["status"]) == ("MM-4", "ok")
    assert sum(1 for p in last["players"] if "rating" not in p) == 1
    assert last["season_id"] == 20
    assert collect.run(Http(1000.0), server.port, paths, PLAN, retry) == collect.Summary()
    md = collect.status_markdown(paths.records)
    assert "| ok | 2 |" in md and "failed (schema)" not in md

    _, bad = collect.latest_records('{"match":"MM-9","status":"ok","collected_at":"t"}\nnot json\n')
    assert bad == 1
    with pytest.raises(LadderError):
        collect.run(Http(1000.0), server.port, paths, collect.Plan([30], 1, None, 2), collect.Opts())


def test_043_r6_record_written_after_replay_file_resumes_as_ok(server, tmp_path):
    paths = collect.Paths(tmp_path / "ladder", tmp_path / "raw")
    new_rep = b"seRS fake ladder replay 1"
    flow_server(server, b"seRS other", new_rep)
    paths.raw_src.mkdir(parents=True)
    (paths.raw_src / (hashlib.sha256(b"MM-1").hexdigest()[:32] + ".rep")).write_bytes(new_rep)
    paths.ladder.mkdir(parents=True)
    paths.records.write_bytes(b'{"match":"MM-0","status":"ok","players":[],"collected_at":"t"}\n{"match":"MM-4","sta')
    collect.run(Http(1000.0), server.port, paths, PLAN, collect.Opts())
    recs, bad = collect.latest_records(paths.records.read_text(encoding="utf-8"))
    assert bad == 1
    by = {r["match"]: r for r in recs}
    assert by["MM-1"]["status"] == "ok"
    assert by["MM-4"]["status"] == "failed"
    assert len(list(paths.raw_src.glob("*.rep"))) == 2


def _env(tmp_path: Path, port_: int) -> dict:
    e = dict(os.environ)
    e.update({"URANIUM_SHARED_DIR": str(tmp_path), "URANIUM_SCR_API_PORT": str(port_), "URANIUM_LADDER_RPS": "1000",
              "URANIUM_ENV_FILE": os.devnull, "PYTHONPATH": str(ROOT / "python")})
    return e


def _cli(tmp_path: Path, port_: int, plan: Path) -> list[str]:
    return [sys.executable, "-m", "uranium", "ladder", "collect", "--plan", str(plan)]


def _final(paths: collect.Paths) -> set[tuple[str, str, str | None]]:
    recs, _ = collect.latest_records(paths.records.read_text(encoding="utf-8"))
    return {(r["match"], r["status"], r.get("reason", "")[:7] if r.get("reason") else r.get("file")) for r in recs}


def test_043_ac2_kill_and_resume_equals_uninterrupted(server, tmp_path):
    plan = tmp_path / "plan.toml"
    plan.write_text("gateways = [30]\ngamemode = 1\npage_size = 2\nmin_bucket = 6\n", encoding="utf-8")
    dup = b"seRS fake replay already in personal"
    flow_server(server, dup, b"seRS fake ladder replay 1")

    full = tmp_path / "full"
    (full / "datasets" / "replays" / "raw" / "personal").mkdir(parents=True)
    (full / "datasets" / "replays" / "raw" / "personal" / "x.rep").write_bytes(dup)
    done = subprocess.run(_cli(full, server.port, plan), env=_env(full, server.port), capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "done: ok 1, skipped 1, failed 1" in done.stdout
    expect = _final(collect.Paths.from_shared(full))

    cut = tmp_path / "cut"
    (cut / "datasets" / "replays" / "raw" / "personal").mkdir(parents=True)
    (cut / "datasets" / "replays" / "raw" / "personal" / "x.rep").write_bytes(dup)
    server.hold = api_path(schema.match_info("MM-4"))
    proc = subprocess.Popen(_cli(cut, server.port, plan), env=_env(cut, server.port), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert server.held.wait(60)
        proc.kill()
        proc.wait(30)
    finally:
        server.hold = None
        server.release.set()
    partial = _final(collect.Paths.from_shared(cut))
    assert partial and partial != expect
    lock_file = collect.Paths.from_shared(cut).ladder / "collect.lock"
    blocked = subprocess.run(_cli(cut, server.port, plan), env=_env(cut, server.port), capture_output=True, text=True, timeout=120)
    assert blocked.returncode == 1 and "another collector holds collect.lock" in blocked.stderr
    held = json.loads(lock_file.read_bytes())
    lock_file.write_text(json.dumps({**held, "heartbeat": held["heartbeat"] - 3600}), encoding="utf-8")
    again = subprocess.run(_cli(cut, server.port, plan), env=_env(cut, server.port), capture_output=True, text=True, timeout=120)
    assert again.returncode == 0, again.stderr
    assert _final(collect.Paths.from_shared(cut)) == expect
    recs = read_records(collect.Paths.from_shared(cut))
    assert len(recs) == len({r["match"] for r in recs})
    assert "stale collect.lock" in again.stdout
    assert not lock_file.exists()


def test_043_r6_collector_lock_excludes_second_run(tmp_path):
    path = tmp_path / "ladder" / "collect.lock"
    first = CollectorLock(path, heartbeat=0)
    first.acquire()
    held = json.loads(path.read_bytes())
    assert held["pid"] == os.getpid() and held["token"] == first.token
    with pytest.raises(LadderError, match="another collector"):
        CollectorLock(path, heartbeat=0).acquire()
    paths = collect.Paths(tmp_path / "ladder", tmp_path / "raw")
    with pytest.raises(LadderError, match="another collector"):
        collect.run(Http(1000.0), 1, paths, collect.Plan([30], 1, 6), collect.Opts())
    assert not paths.records.exists()
    first.release()
    assert not path.exists()
    with CollectorLock(path, heartbeat=0):
        assert path.exists()
    assert not path.exists()


def test_043_r6_collector_lock_dead_holder_taken_over(tmp_path):
    path = tmp_path / "collect.lock"
    now = [1_800_000_000.0]
    dead = CollectorLock(path, heartbeat=0, stale=300, clock=lambda: now[0])
    dead.acquire()
    now[0] += 299
    with pytest.raises(LadderError):
        CollectorLock(path, heartbeat=0, stale=300, clock=lambda: now[0]).acquire()
    now[0] += 2
    live = CollectorLock(path, heartbeat=0, stale=300, clock=lambda: now[0])
    live.acquire()
    assert json.loads(path.read_bytes())["token"] == live.token
    dead.release()
    assert path.exists()
    live.release()
    assert not path.exists()
    path.write_text("not json", encoding="utf-8")
    old = path.stat().st_mtime
    os.utime(path, (old - 3600, old - 3600))
    with CollectorLock(path, heartbeat=0, stale=300):
        pass


def test_043_r6_collector_lock_heartbeat_refreshes(tmp_path):
    path = tmp_path / "collect.lock"
    lk = CollectorLock(path, heartbeat=0.05)
    lk.acquire()
    first = json.loads(path.read_bytes())["heartbeat"]
    deadline = time.monotonic() + 5
    while json.loads(path.read_bytes())["heartbeat"] == first and time.monotonic() < deadline:
        time.sleep(0.02)
    assert json.loads(path.read_bytes())["heartbeat"] > first
    lk.release()
    assert not path.exists()


def test_043_r4_redirects_are_paced(server):
    server.routes["/a"] = (302, f"http://127.0.0.1:{server.port}/b".encode())
    server.routes["/b"] = (200, b"x")
    http = Http(10.0)
    assert http.get(f"http://127.0.0.1:{server.port}/a").body == b"x"
    assert http.get(f"http://127.0.0.1:{server.port}/a").body == b"x"
    assert server.paths == ["/a", "/b", "/a", "/b"]
    st = http.rate_stats()
    assert st.requests == 4 and st.within(10.0)
    assert len(server.arrivals) == 4


def test_043_r2_local_api_ignores_proxy_env(server, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    server.routes["/p"] = (200, b"ok")
    assert Http(1000.0).get(f"http://127.0.0.1:{server.port}/p").body == b"ok"


def test_043_r9_consecutive_failures_stop(server, tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "MAX_CONSECUTIVE_FAILURES", 2)
    server.put(api_path("/v1/leaderboard"), {"leaderboards": {"1": {"id": 101, "gamemode_id": 1, "gateway_id": 30, "season_id": 20}}})
    server.put(api_path("/v1/leaderboard/101?offset=0&length=100"), {"columns": ["toon", "gateway_id", "rating", "bucket"], "rows": [["toonA", 30, 1, 7]]})
    server.put(api_path(schema.profile("toonA", 30)), {"replays": [replay("MM-1", "2", 1), replay("MM-2", "2", 1)]})
    server.put(api_path(schema.match_info("MM-1")), {"bad": 1})
    server.put(api_path(schema.match_info("MM-2")), {"bad": 1})
    paths = collect.Paths(tmp_path / "ladder", tmp_path / "raw")
    with pytest.raises(LadderError, match="2 failures in a row"):
        collect.run(Http(1000.0), server.port, paths, collect.Plan([30], 1, 6), collect.Opts())
    assert [r["status"] for r in read_records(paths)] == ["failed", "failed"]


def test_043_ac4_collect_requests_stay_under_the_rate(server, tmp_path):
    rep = b"seRS fake ladder replay rate"
    server.put(api_path("/v1/leaderboard"), {"leaderboards": {"1": {"id": 101, "gamemode_id": 1, "gateway_id": 30, "season_id": 20, "name": "Korea"}}})
    cols = ["rank", "toon", "gateway_id", "rating", "bucket"]
    server.put(api_path("/v1/leaderboard/101?offset=0&length=100"), {"columns": cols, "rows": [[1, "toonA", 30, 2300, 7]]})
    server.put(api_path(schema.profile("toonA", 30)), {"replays": [replay("MM-1", "2", 1000)]})
    pa = player("toonA", "Terran", [("toonA", "Win"), ("toonB", "Loss")])
    pb = player("toonB", "Zerg", [("toonA", "Win"), ("toonB", "Loss")])
    server.put(api_path(schema.match_info("MM-1")), {"players": {"1": pa, "2": pb}, "replays": [{"md5": md5_of(rep), "url": server.file("1.rep")}]})
    server.routes["/files/1.rep"] = (200, rep)
    paths = collect.Paths(tmp_path / "ladder", tmp_path / "raw")
    rps = 10.0
    http = Http(rps)
    s = collect.run(http, server.port, paths, collect.Plan([30], 1, 6), collect.Opts())
    assert s.ok == 1
    assert len(server.arrivals) == 7
    st = http.rate_stats()
    assert st.requests == 7 and st.within(rps)
    assert "within" in st.line(rps)


class FakeClock:
    def __init__(self, oversleep=0.0, undersleep=0.0):
        self.now = 100.0
        self.oversleep = oversleep
        self.undersleep = undersleep
        self.slept = []

    def clock(self):
        return self.now

    def sleep(self, d):
        self.slept.append(d)
        short = self.undersleep if len(self.slept) % 2 else 0.0
        self.now += max(0.0, d + self.oversleep - short)


def test_043_r4_limiter_late_wake_keeps_full_gap():
    for over in (0.0, 0.7, 3.0):
        fc = FakeClock(oversleep=over)
        lim = Limiter(0.5, clock=fc.clock, sleep=fc.sleep)
        for _ in range(6):
            lim.wait()
        gaps = [b - a for a, b in zip(lim.sent, lim.sent[1:])]
        assert min(gaps) >= 2.0 - 1e-9, (over, gaps)
        assert lim.stats().within(0.5)


def test_043_r4_limiter_early_wake_waits_again():
    fc = FakeClock(undersleep=0.5)
    lim = Limiter(0.5, clock=fc.clock, sleep=fc.sleep)
    for _ in range(5):
        lim.wait()
    gaps = [b - a for a, b in zip(lim.sent, lim.sent[1:])]
    assert min(gaps) >= 2.0 - 1e-9, gaps


def test_043_r4_limiter_idle_time_not_banked():
    fc = FakeClock()
    lim = Limiter(0.5, clock=fc.clock, sleep=fc.sleep)
    lim.wait()
    fc.now += 60.0
    lim.wait()
    lim.wait()
    lim.wait()
    gaps = [b - a for a, b in zip(lim.sent, lim.sent[1:])]
    assert gaps[0] == 60.0 and min(gaps[1:]) >= 2.0 - 1e-9


def test_043_r4_limiter_spaces_requests():
    lim = Limiter(0.5)
    assert lim.reserve(0.0) == 0.0
    assert lim.reserve(0.0) == 2.0
    assert lim.reserve(1.0) == 3.0
    assert lim.reserve(60.0) == 0.0


def test_043_ac4_rate_stats_from_send_times():
    lim = Limiter(0.5)
    now, sent = 0.0, []
    for _ in range(5):
        now += lim.reserve(now)
        sent.append(now)
    s = RateStats.of(sent)
    assert (s.requests, s.min_gap, s.max_per_second) == (5, 2.0, 1)
    assert s.within(0.5) and "within" in s.line(0.5)
    s = RateStats.of([0.0, 2.0, 2.4])
    assert s.max_per_second == 2 and not s.within(0.5) and "OVER" in s.line(0.5)
    assert RateStats.of([]).within(0.5)


def test_043_r4_settings_rate_and_no_daily_limit():
    s = cli.Settings.from_env({"URANIUM_LADDER_DAILY_MAX": "3"})
    assert s.rps == 0.5 and s.port is None and s.shared_dir is None
    assert not hasattr(s, "daily_max")
    assert cli.Settings.from_env({"URANIUM_LADDER_RPS": "0.25", "URANIUM_SCR_API_PORT": "57421"}).port == 57421
    for bad in ("0", "-1", "inf", "x"):
        with pytest.raises(LadderError):
            cli.Settings.from_env({"URANIUM_LADDER_RPS": bad})
    with pytest.raises(LadderError):
        cli.Settings.from_env({}).paths()


def test_043_r5_plan_needs_min_bucket_and_known_keys(tmp_path):
    p = tmp_path / "p.toml"
    p.write_text("gateways = [30, 45]\ngamemode = 1\npage_size = 100\n\nmin_bucket = 6\n", encoding="utf-8")
    assert collect.Plan.load(p) == collect.Plan([30, 45], 1, 6, 100)
    assert collect.Plan.load(ROOT / "config" / "ladder" / "kr_asia.toml") == collect.Plan([30, 45], 1, 6, 100)
    p.write_text("gateways = [30]\ngamemode = 1\nextra = 1\n", encoding="utf-8")
    with pytest.raises(LadderError):
        collect.Plan.load(p)


def test_043_r9_winner_needs_agreeing_reports():
    agree = schema.MatchInfo.parse({"players": {"1": player("a", "T", [("a", "Win"), ("b", "Loss"), ("", "Undecided")]),
                                                "2": player("b", "Z", [("a", "Win"), ("b", "Loss")])}, "replays": []})
    assert agree.agreed_winner() == "a"
    split = schema.MatchInfo.parse({"players": {"1": player("a", "T", [("a", "Undecided"), ("b", "Disconnect")]),
                                                "2": player("b", "Z", [("a", "Loss"), ("b", "Win")])}, "replays": []})
    assert split.agreed_winner() is None


def test_043_race_played_beats_race_picked():
    p = player("a", "Random", [])
    p["game_result"] = {"a": {"result": "Win", "attributes": {"race": "zerg"}}}
    assert schema.MatchPlayer.parse(p).race() == "zerg"
    assert schema.MatchPlayer.parse(player("b", "Terran", [("b", "Win")])).race() == "Terran"


def test_043_r9_match_player_without_score_and_schema_errors():
    b = player("b", "Z", [("a", "Win"), ("b", "Loss")])
    del b["score"]
    m = schema.MatchInfo.parse({"players": {"1": player("a", "T", [("a", "Win"), ("b", "Loss")]), "2": b}, "replays": []})
    assert m.players[0].score.base == 2100 and m.players[1].score is None
    assert m.agreed_winner() == "a"
    bad = player("a", "T", [])
    del bad["game_info"]
    with pytest.raises(schema.SchemaError):
        schema.MatchPlayer.parse(bad)
    secret = player("SecretToon", "T", [])
    secret["gateway_id"] = "SecretToon"
    with pytest.raises(schema.SchemaError) as e:
        schema.MatchPlayer.parse(secret)
    assert "SecretToon" not in str(e.value)


def test_043_r10_leaderboard_table_by_column_name():
    p = schema.LeaderboardPage.parse({"columns": ["rank", "toon", "gateway_id", "rating", "bucket"], "rows": [[1, "x", 30, 2500, 7], [2, "y", 45, 2100, 6]]})
    assert p.entries()[1] == schema.LeaderboardEntry("y", 45, 2100, 6)
    with pytest.raises(schema.SchemaError):
        schema.LeaderboardPage.parse({"columns": ["rank"], "rows": []}).entries()


def test_043_r10_current_leaderboard_is_latest_season():
    lists = schema.LeaderboardList.parse({"leaderboards": {
        "1": {"id": 1, "gamemode_id": 1, "gateway_id": 30, "season_id": 19},
        "2": {"id": 2, "gamemode_id": 1, "gateway_id": 30, "season_id": 20},
        "3": {"id": 3, "gamemode_id": 2, "gateway_id": 30, "season_id": 21}}})
    assert lists.current(30, 1).id == 2
    assert lists.current(45, 1) is None


def test_043_path_segment_encoding():
    assert schema.enc("a b/#c") == "a%20b%2F%23c"
    assert schema.enc("Toon_1.x") == "Toon_1.x"


def test_043_unpaired_surrogates_become_replacement_char():
    raw = r'{"a":"x\ud83dy","b":"\ud83d\ude00","c":"\ude00","d":"\\ud83d","e":"\u00e9"}'
    v = json.loads(fix_lone_surrogates(raw))
    assert v == {"a": "x\ufffdy", "b": "\U0001f600", "c": "\ufffd", "d": "\\ud83d", "e": "é"}
    assert fix_lone_surrogates('{"ok":"\\u00e9"}') == '{"ok":"\\u00e9"}'
    v = parse_json(b'{"name":"\xeb\x9e\x98\xec","n":1}')
    assert v == {"name": "\ub798\ufffd", "n": 1}
    json.dumps(v, ensure_ascii=False).encode("utf-8")


def test_043_r11_shape_drops_values():
    v = {"toon": "SomePlayer", "mmr": 2345, "ratio": 0.5, "online": True, "matches": [{"match_id": "MM-abc", "players": []}, {"match_id": "x"}],
         "SomePlayer": {"gateway_id": 30}, "987654321": {"1234567890": 1}, "10": None, "10414": None}
    s = redact.shape(v)
    text = json.dumps(s)
    for leaked in ["SomePlayer", "2345", "MM-abc", "0.5", "987654321", "1234567890"]:
        assert leaked not in text
    assert s["toon"] == "<str len=10>" and s["mmr"] == "<int>" and s["online"] == "<bool>" and s["ratio"] == "<float>"
    assert s["matches"]["<array len>"] == 2 and s["matches"]["<first>"]["players"] == []
    assert "10" in s and "10414" in s


def test_043_r11_url_host_only():
    assert redact.url_host("http://cdn.example.com/replays/MM-1.rep?sig=abc") == "http://cdn.example.com"
    assert redact.url_host("https://u:p@cdn.example.com:8443/x") == "https://cdn.example.com:8443"


def test_043_r11_collect_log_has_no_player_names(server, tmp_path, capsys):
    flow_server(server, b"seRS dup", b"seRS fake ladder replay 1")
    collect.run(Http(1000.0), server.port, collect.Paths(tmp_path / "ladder", tmp_path / "raw"), PLAN, collect.Opts())
    out = capsys.readouterr().out
    assert "toon" not in out and "MM-" not in out and "Test Map" not in out


def test_043_r2_download_link_must_come_from_saved_response(tmp_path):
    (tmp_path / "match.json").write_text(r'{"replays":[{"url":"http:\/\/cdn.example.com\/r\/MM-1.rep"}]}', encoding="utf-8")
    assert cli.link_in_saved_responses(tmp_path, "http://cdn.example.com/r/MM-1.rep")
    assert not cli.link_in_saved_responses(tmp_path, "http://other.example.com/x.rep")


def test_043_r3_listen_ports_of_pid():
    rows = [(2, "127.0.0.1", 57421, 12345), (2, "0.0.0.0", 6112, 12345), (2, "192.0.2.1", 5000, 12345), (5, "127.0.0.1", 57421, 12345), (2, "127.0.0.1", 8080, 777)]
    assert port.listen_ports(rows, {12345}) == [6112, 57421]
    assert port.listen_ports(rows, {1}) == []
    assert port.decode_tcp_row(2, 0x0100007F, 0x2DE0, 9) == (2, "127.0.0.1", 57389, 9)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows API")
def test_043_r3_windows_api_tables_readable():
    rows = port.tcp_rows()
    assert all(len(r) == 4 for r in rows)
    assert isinstance(port._process_pids("python.exe"), list)
    assert os.getpid() in port._process_pids(Path(sys.executable).name) or Path(sys.executable).name.lower() != "python.exe"


def test_043_api_connect_tries_prefixes(server):
    server.put(api_path("/v1/leaderboard"), {"leaderboards": {}})
    assert Api.connect(Http(1000.0), server.port).base == f"http://127.0.0.1:{server.port}/web-api"
    server.routes.clear()
    with pytest.raises(LadderError):
        Api.connect(Http(1000.0), server.port)


def test_043_net_retry_on_server_error(server, monkeypatch):
    monkeypatch.setattr(ladder_api, "RETRY_PAUSE", 0.0)
    server.routes["/x"] = (503, b"busy")
    with pytest.raises(ladder_api.FetchError, match="http 503"):
        Http(1000.0).get_ok(f"http://127.0.0.1:{server.port}/x")
    assert server.paths.count("/x") == 3
    server.routes["/y"] = (404, b"no")
    with pytest.raises(ladder_api.FetchError, match="http 404"):
        Http(1000.0).get_ok(f"http://127.0.0.1:{server.port}/y")
    assert server.paths.count("/y") == 1


def test_043_r1_cli_status_and_errors(tmp_path):
    e = {**os.environ, "URANIUM_ENV_FILE": os.devnull, "PYTHONPATH": str(ROOT / "python"), "URANIUM_SHARED_DIR": str(tmp_path)}
    paths = collect.Paths.from_shared(tmp_path)
    paths.ladder.mkdir(parents=True)
    paths.records.write_text('{"match":"MM-1","status":"ok","players":[{"toon":"x","gateway_id":30,"race":"Terran","reports":{}},{"toon":"y","gateway_id":30,"race":"Protoss","reports":{}}],"map_name":"M","collected_at":"t"}\n', encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "uranium", "ladder", "status"], env=e, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "| TvP | 1 |" in r.stdout
    r = subprocess.run([sys.executable, "-m", "uranium", "ladder", "collect", "--plan", str(tmp_path / "missing.toml")], env=e, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and r.stderr.strip().splitlines()[-1].startswith("Error:")


def test_043_r6_stale_takeover_backs_off_when_lock_changed(tmp_path, monkeypatch):
    path = tmp_path / "collect.lock"
    fresh = CollectorLock(path, heartbeat=0)
    fresh.acquire()
    stale_view = {"pid": 1, "token": "old", "started": "t", "heartbeat": 0}
    contender = CollectorLock(path, heartbeat=0, stale=300)
    monkeypatch.setattr(contender, "_read", lambda: dict(stale_view))
    with pytest.raises(LadderError, match="changed while taking over"):
        contender.acquire()
    assert json.loads(path.read_bytes())["token"] == fresh.token
    assert list(tmp_path.iterdir()) == [path]
    fresh.release()


def test_043_r6_lost_lock_stops_before_next_record(tmp_path):
    path = tmp_path / "collect.lock"
    lk = CollectorLock(path, heartbeat=0)
    lk.acquire()
    lk.refresh()
    lk.check()
    path.write_text(json.dumps({"pid": 1, "token": "other", "heartbeat": time.time()}), encoding="utf-8")
    lk.refresh()
    assert lk.lost
    with pytest.raises(LadderError, match="lost collect.lock"):
        lk.check()
    lk.release()
    assert json.loads(path.read_bytes())["token"] == "other"
    gone = CollectorLock(tmp_path / "b.lock", heartbeat=0)
    gone.acquire()
    (tmp_path / "b.lock").unlink()
    gone.refresh()
    assert gone.lost


def test_043_r6_collect_ends_when_lock_taken(server, tmp_path, monkeypatch):
    monkeypatch.setattr(ladder_lock, "HEARTBEAT_SECONDS", 0.05)
    flow_server(server, b"seRS dup", b"seRS fake ladder replay 1")
    paths = collect.Paths(tmp_path / "ladder", tmp_path / "raw")
    server.hold = api_path(schema.match_info("MM-4"))
    out = {}

    def go():
        try:
            out["summary"] = collect.run(Http(1000.0), server.port, paths, PLAN, collect.Opts())
        except LadderError as e:
            out["error"] = str(e)

    th = threading.Thread(target=go)
    th.start()
    assert server.held.wait(60)
    (paths.ladder / "collect.lock").write_text(json.dumps({"pid": 1, "token": "other", "heartbeat": time.time()}), encoding="utf-8")
    time.sleep(0.3)
    server.release.set()
    th.join(60)
    assert "lost collect.lock" in out.get("error", "")
    assert {r["match"] for r in read_records(paths)} == {"MM-1"}
    assert json.loads((paths.ladder / "collect.lock").read_bytes())["token"] == "other"


def test_043_daily_counts_per_collection_day(tmp_path):
    def rec(match, status, day, races=(), sha=None):
        r = {"match": match, "status": status, "players": [{"toon": "x", "gateway_id": 30, "race": race, "reports": {}} for race in races],
             "collected_at": f"{day}T10:00:00.5+09:00"}
        if sha:
            r["sha256"] = sha
        return json.dumps(r)

    lines = [rec("MM-1", "ok", "2026-12-04", ("Terran", "Zerg"), "a"), rec("MM-2", "ok", "2026-12-05", ("Terran", "terran"), "b"),
             rec("MM-3", "ok", "2026-12-05", ("Protoss", "Zerg"), "c"), rec("MM-4", "ok", "2026-12-05", ("Terran", "Zerg"), "b"),
             rec("MM-5", "failed", "2026-12-05"), rec("MM-6", "skipped", "2026-12-06"), rec("MM-7", "weird", "2026-12-06"), "not json", ""]
    rows = daily.counts(lines, "2026-12-05")
    assert sorted(rows) == ["2026-12-05", "2026-12-06"]
    assert rows["2026-12-05"] == {"ok": 2, "skipped": 0, "failed": 1, "other": 1, "terran_views": 2, "tvt": 1, "games_with_terran": 1}
    assert rows["2026-12-06"]["skipped"] == 1 and rows["2026-12-06"]["other"] == 1
    assert sorted(daily.counts(lines)) == ["2026-12-04", "2026-12-05", "2026-12-06"]
    text = daily.csv_text(rows, "T")
    assert text.splitlines()[0] == "date_kst,downloads_ok,terran_views,games_with_terran,tvt_games,skipped,failed,other,updated_at"
    assert text.splitlines()[1] == "2026-12-05,2,2,1,1,0,1,1,T"
    (tmp_path / "collect.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    daily.write(tmp_path, "2026-12-05")
    assert (tmp_path / "daily_counts.csv").read_text(encoding="utf-8").count("\n") == 3
    assert sorted(f.name for f in tmp_path.iterdir()) == ["collect.jsonl", "daily_counts.csv"]


def test_043_r1_cli_daily(tmp_path):
    e = {**os.environ, "URANIUM_ENV_FILE": os.devnull, "PYTHONPATH": str(ROOT / "python"), "URANIUM_SHARED_DIR": str(tmp_path)}
    paths = collect.Paths.from_shared(tmp_path)
    paths.ladder.mkdir(parents=True)
    paths.records.write_text('{"match":"MM-1","status":"ok","sha256":"a","players":[{"race":"Terran"}],"collected_at":"2026-12-05T01:00:00+09:00"}\n', encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "uranium", "ladder", "daily", "--since", "2026-12-05"], env=e, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert (paths.ladder / "daily_counts.csv").read_text(encoding="utf-8").splitlines()[1].startswith("2026-12-05,1,1,1,0,0,0,0,")
    r = subprocess.run([sys.executable, "-m", "uranium", "ladder", "daily", "--since", "12/05"], env=e, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and r.stderr.strip().splitlines()[-1].startswith("Error:")


def test_043_daily_since_is_normalized():
    assert cli.since_day("2026-12-05") == "2026-12-05"
    assert cli.since_day("20261205") == "2026-12-05"
    assert cli.since_day(None) is None
    for bad in ("12/05", "2026-13-01", ""):
        with pytest.raises(LadderError):
            cli.since_day(bad)
    lines = ['{"match":"MM-1","status":"ok","sha256":"a","players":[],"collected_at":"2026-12-04T23:00:00+09:00"}',
             '{"match":"MM-2","status":"ok","sha256":"b","players":[],"collected_at":"2026-12-05T01:00:00+09:00"}']
    assert sorted(daily.counts(lines, cli.since_day("20261205"))) == ["2026-12-05"]


def test_043_r9_local_401_stops_at_once_with_cause(server, tmp_path, monkeypatch):
    monkeypatch.setattr(ladder_api, "RETRY_PAUSE", 0.0)
    server.put(api_path("/v1/leaderboard"), {"leaderboards": {"1": {"id": 101, "gamemode_id": 1, "gateway_id": 30, "season_id": 20}}})
    server.put(api_path("/v1/leaderboard/101?offset=0&length=100"), {"columns": ["toon", "gateway_id", "rating", "bucket"], "rows": [["toonA", 30, 1, 7], ["toonB", 30, 1, 7]]})
    server.routes[api_path(schema.profile("toonA", 30))] = (401, b"Unauthorized")
    paths = collect.Paths(tmp_path / "ladder", tmp_path / "raw")
    with pytest.raises(LadderError, match="HTTP 401"):
        collect.run(Http(1000.0), server.port, paths, collect.Plan([30], 1, 6), collect.Opts())
    assert server.paths.count(api_path(schema.profile("toonA", 30))) == 1
    assert api_path(schema.profile("toonB", 30)) not in server.paths
    server.routes.clear()
    server.routes[api_path("/v1/leaderboard")] = (401, b"Unauthorized")
    with pytest.raises(LadderError, match="HTTP 401.*ports tried"):
        Api.connect(Http(1000.0), server.port)
    assert Http.is_local("http://127.0.0.1:5/x") and Http.is_local("http://localhost/x")
    assert not Http.is_local("https://storage.googleapis.com/x")
