import json
import threading
import time
from pathlib import Path

import pytest

from test_runner_run import start_hostd
from uranium.runner import evaljob as J
from uranium.runner import evalworker as W
from uranium.runner import run
from uranium.storage.config import StorageConfig
from uranium.storage.stop import StopState
from uranium.storage.lock import Lease, TakeOver
from uranium.storage.yields import read_yield, request_yield


def stage(name: str, games: int, seed: int, extra: str = "") -> str:
    return (f'name = "{name}"\nseed_base = {seed}\nsave_replay = true\n{extra}\n[[matchup]]\nmap = "both"\ngames = {games}\n'
            'p0 = { kind = "oss", name = "ub", race = "protoss" }\np1 = { kind = "oss", name = "zz", race = "zerg" }\n')


def make_job(tmp: Path, addr: str, games=(3, 2), extra=("", ""), name="job") -> Path:
    d = tmp / "share" / "eval" / name
    (d / "plans").mkdir(parents=True)
    for i, (n, e) in enumerate(zip(games, extra)):
        (d / "plans" / f"{i}.toml").write_text(stage("ab"[i], n, 100 * (i + 1), e), encoding="utf-8")
    (d / "job.toml").write_text("stages = [" + ", ".join(f'"plans/{i}.toml"' for i in range(len(games))) + ']\nhosts = "hosts.toml"\n', encoding="utf-8")
    (d / "hosts.toml").write_text(f'[[host]]\naddr = "{addr}"\n', encoding="utf-8")
    return d


def cfg(tmp: Path, host: str) -> StorageConfig:
    (tmp / "share").mkdir(exist_ok=True)
    return StorageConfig(tmp / "share", tmp / f"cache-{host}", host, heartbeat_every=0.2, stale_after=600.0)


def worker(tmp: Path, d: Path, host: str, priority: int = 0, stop: StopState | None = None) -> W.EvalWorker:
    return W.EvalWorker(d, cfg(tmp, host), priority, "cpu", None, stop or StopState(), tick=0.05, every=0.5)


def merged(d: Path, name: str) -> list[tuple]:
    rows = [json.loads(x) for x in (d / name / "games.jsonl").read_text(encoding="utf-8").splitlines()]
    return [(r["game_id"], r["seed"], r["outcome"], r["stage"]) for r in rows]


def test_020_r15_hostd_ids():
    assert J.hostd_id(0, 7, 0) == 100_007
    assert J.hostd_id(3, 1999, 2) == 20_401_999
    assert J.split_id(20_401_999) == (2, 3, 1999)
    assert J.split_id(J.hostd_id(0, 1, 0)) == (0, 0, 1)
    assert J.hostd_id(0, 5, 0) != J.hostd_id(1, 5, 0) != J.hostd_id(0, 5, 1)


def test_020_r15_ledger_retries_and_gives_up():
    def rec(i, outcome, detail=None):
        return J.Rec(i, outcome, detail, {})

    recs = [rec(J.hostd_id(0, 1, 0), "Finished"), rec(J.hostd_id(0, 2, 0), "Stopped"), rec(J.hostd_id(0, 3, 0), "Aborted", "hostd lost: eof"),
            rec(J.hostd_id(0, 3, 1), "Aborted", "bridge never connected (0 of 1 sessions)"), rec(J.hostd_id(0, 4, 0), "Rejected", "bad spec")]
    st = J.ledger_state(recs, 2)
    assert set(st.done) == {(0, 1), (0, 3), (0, 4)} and st.gave_up == [(0, 3)]
    assert st.attempts[(0, 2)] == 1 and st.failures == {(0, 3): 2} and st.retried == 3
    assert J.pending([(0, g) for g in range(1, 6)], st, {(0, 5)}) == [(0, 2)]
    assert J.ledger_state(recs, 3).gave_up == []


def test_020_r15_source_order_retry_requeue_and_inflight(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (2, 1))
    job = J.EvalJob.load(d)
    assert job.lease_id == "eval-job"
    src = W.LedgerSource(job, "h", "127.0.0.1:9")
    src.refresh(J.LedgerState(), J.Flights())
    a = src.next()
    assert run.hostd_id(a.spec.game_id, a.attempt) == J.hostd_id(0, 1, 0) and a.spec.seed == 101
    b = src.next()
    src.done(a, "Finished", None)
    src.done(b, "Stopped", None)
    b2 = src.next()
    assert run.hostd_id(b2.spec.game_id, b2.attempt) == J.hostd_id(0, 2, 1)
    c = src.next()
    assert J.key_of(c.spec.game_id) == (1, 1)
    inflight = json.loads(J.inflight_path(job, "h").read_text(encoding="utf-8"))
    assert inflight["games"] == sorted([J.hostd_id(1, 1, 0), J.hostd_id(0, 2, 1)])
    src.requeue(c)
    c2 = src.next()
    assert run.hostd_id(c2.spec.game_id, c2.attempt) == J.hostd_id(1, 1, 0)
    src.done(b2, "Finished", None)
    src.done(c2, "Finished", None)
    assert src.next() is None and src.complete()
    later = W.LedgerSource(job, "h", "x")
    later.finished |= src.finished
    later.refresh(J.LedgerState(), J.Flights())
    assert later.next() is None


def test_050_r9_host_games_gates_a_stage(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (3, 2), ('host_games = 2\n', ""))
    job = J.EvalJob.load(d)
    assert [s.plan.host_games for s in job.stages] == [2, None]
    src = W.LedgerSource(job, "h", "x")
    src.caps = {"A": 4, "B": 1}
    src.refresh(J.LedgerState(), J.Flights())
    got = []
    t = threading.Thread(target=lambda: got.append(src.next("B")), daemon=True)
    t.start()
    t.join(0.3)
    assert t.is_alive(), "a host below host_games gets no game of that stage"
    a1, a2 = src.next("A"), src.next("A")
    assert {J.key_of(j.spec.game_id) for j in (a1, a2)} == {(0, 1), (0, 2)}
    third = []
    t3 = threading.Thread(target=lambda: third.append(src.next("A")), daemon=True)
    t3.start()
    t3.join(0.3)
    assert t3.is_alive(), "at most host_games games at once on a host"
    src.done(a1, "Finished", None)
    t3.join(5)
    assert J.key_of(third[0].spec.game_id) == (0, 3)
    src.done(a2, "Finished", None)
    nxt = []
    t4 = threading.Thread(target=lambda: nxt.append(src.next("A")), daemon=True)
    t4.start()
    t4.join(0.3)
    assert t4.is_alive(), "no game of the next stage while a host_games stage is in flight"
    src.done(third[0], "Finished", None)
    t4.join(5)
    t.join(5)
    assert {J.key_of(nxt[0].spec.game_id), J.key_of(got[0].spec.game_id)} == {(1, 1), (1, 2)}, "B plays the stage without host_games"


def test_plan_host_games_key():
    from uranium.runner.plan import PlanError, parse_plan

    base = {"name": "x", "matchup": [{"map": "both", "games": 1, "p0": {"kind": "t0", "race": "terran"}, "p1": {"kind": "t0", "race": "zerg"}}]}
    assert parse_plan(base).host_games is None and parse_plan(dict(base, host_games=3)).host_games == 3
    with pytest.raises(PlanError):
        parse_plan(dict(base, host_games=0))
    caps = {"max_concurrent_games": 4}
    assert run.host_slots(run.HostEntry("a"), caps, None) == 4 and run.host_slots(run.HostEntry("a", 3), caps, None) == 3
    assert run.host_slots(run.HostEntry("a"), caps, 2) == 2 and run.host_slots(run.HostEntry("a", 1), caps, 2) is None


def test_020_r15_model_stage_refused(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (1,), ("",))
    p = d / "plans" / "0.toml"
    p.write_text(p.read_text(encoding="utf-8").replace('p0 = { kind = "oss", name = "ub", race = "protoss" }', 'p0 = { kind = "model", checkpoint = "r/ckpt-1" }'),
                 encoding="utf-8")
    with pytest.raises(J.JobError, match="model inference is not ported"):
        worker(tmp_path, d, "h")


def test_020_r15_050_r9_job_runs_records_host_and_merges(tmp_path):
    srv, addr = start_hostd(tmp_path, 0.02, max_games=2)
    d = make_job(tmp_path, addr, (3, 2), ("host_games = 1\n", ""))
    w = worker(tmp_path, d, "h1")
    try:
        assert w.wait_lease() == "lease"
        assert w.dispatch() == "done"
        assert w.wait_lease() == "done"
    finally:
        w.close()
        srv.close()
    recs = [json.loads(x) for x in (d / "games" / "h1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 5
    assert {(r["stage"], r["host"], r["host_games"], r["infer_host"], r["backend"]) for r in recs} == {("a", addr, 1, "h1", "cpu"), ("b", addr, 2, "h1", "cpu")}
    J.status(d, True)
    assert merged(d, "a") == [(1, 101, "Finished", "a"), (2, 102, "Finished", "a"), (3, 103, "Finished", "a")]
    assert merged(d, "b") == [(1, 201, "Finished", "b"), (2, 202, "Finished", "b")]
    assert (d / "a" / "replays" / "g1.rep").read_bytes() == b"rep101"
    md = (d / "a" / "summary.md").read_text(encoding="utf-8")
    assert "## Game hosts (050-R9)" in md and f"| {addr} | 1 | 3 |" in md
    assert not (tmp_path / "share" / "locks" / "eval-job.json").exists()
    assert not J.inflight_path(J.EvalJob.load(d), "h1").exists()


def test_020_r15_stop_and_resume_equals_uninterrupted(tmp_path):
    srv, addr = start_hostd(tmp_path, 0.3, max_games=2)
    whole = make_job(tmp_path, addr, (6, 4), ("", ""), name="whole")
    cut = make_job(tmp_path, addr, (6, 4), ("", ""), name="cut")
    w = worker(tmp_path, whole, "h1")
    assert w.wait_lease() == "lease" and w.dispatch() == "done"
    w.close()
    stop = StopState()
    w = worker(tmp_path, cut, "h1", stop=stop)
    assert w.wait_lease() == "lease"
    def press_while_a_later_game_runs():
        job = J.EvalJob.load(cut)
        first: set = set()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                done = {r.id for r in J.read_records(job)}
                flying = {g for f in J.read_inflight(job) for g in f.games}
            except (OSError, ValueError):
                time.sleep(0.01)
                continue
            if not done:
                first |= flying
            elif first <= done and flying - done - first:
                break
            time.sleep(0.01)
        stop.press()
        stop.press()

    threading.Thread(target=press_while_a_later_game_runs, daemon=True).start()
    assert w.dispatch() == "stopped"
    w.close()
    st = J.ledger_state(J.read_records(J.EvalJob.load(cut)), 3)
    assert 0 < len(st.done) < 10 and st.retried > 0, "stopped part-way, the stopped games are played again"
    w = worker(tmp_path, cut, "h1")
    assert w.wait_lease() == "lease" and w.dispatch() == "done"
    w.close()
    srv.close()
    J.status(whole, True)
    J.status(cut, True)
    for s in "ab":
        assert merged(cut, s) == merged(whole, s)
    again = [r for r in J.read_records(J.EvalJob.load(cut)) if J.split_id(r.id)[0] > 0]
    assert again and all(r.line["game_id"] == r.id for r in again), "a stopped game is played again as its next attempt"


def test_020_r15_061_r14_higher_priority_takes_over(tmp_path):
    srv, addr = start_hostd(tmp_path, 0.2, max_games=1)
    d = make_job(tmp_path, addr, (6, 2), ("", ""))
    lo = worker(tmp_path, d, "lo", priority=1)
    hi = worker(tmp_path, d, "hi", priority=10)
    try:
        assert lo.wait_lease() == "lease"
        ends = []
        t = threading.Thread(target=lambda: ends.append(lo.dispatch()), daemon=True)
        t.start()
        time.sleep(0.3)
        got = []
        th = threading.Thread(target=lambda: got.append(hi.wait_lease()), daemon=True)
        th.start()
        t.join(20)
        assert ends == ["yielded"], "the holder stops handing out games and releases on a yield request"
        th.join(20)
        assert got == ["lease"] and read_yield(hi.cfg, hi.job.lease_id) is None
        assert hi.dispatch() == "done"
    finally:
        lo.close()
        hi.close()
        srv.close()
    st = J.ledger_state(J.read_records(J.EvalJob.load(d)), 3)
    assert len(st.done) == 8 and st.retried == 0
    hosts = {json.loads(x)["infer_host"] for f in (d / "games").iterdir() for x in f.read_text(encoding="utf-8").splitlines()}
    assert hosts == {"lo", "hi"}


def test_020_r15_lower_priority_waits_without_asking(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (1,), ("",))
    hi = worker(tmp_path, d, "hi", priority=10)
    lo = worker(tmp_path, d, "lo", priority=1)
    try:
        assert hi.wait_lease() == "lease"
        stop = lo.stop
        threading.Timer(0.5, stop.press).start()
        assert lo.wait_lease() == "stopped"
        assert read_yield(lo.cfg, lo.job.lease_id) is None
    finally:
        lo.close()
        hi.close()


def test_020_r15_session_lost_counts_bridge_sides(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (1,), ("",))
    p = d / "plans" / "0.toml"
    p.write_text(p.read_text(encoding="utf-8").replace('p0 = { kind = "oss", name = "ub", race = "protoss" }', 'p0 = { kind = "t0", race = "terran" }'),
                 encoding="utf-8")
    plan = J.EvalJob.load(d).stages[0].plan
    rec = {"matchup": 0, "outcome": "Finished"}
    assert J.bridge_sessions(plan, rec) == 1
    assert J.session_lost(rec, 0, 1) and not J.session_lost(rec, 1, 1) and not J.session_lost(dict(rec, outcome="Timeout"), 0, 1)


def test_020_r15_merge_marks_lost_sessions(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (2,), ("",))
    p = d / "plans" / "0.toml"
    p.write_text(p.read_text(encoding="utf-8").replace('p0 = { kind = "oss", name = "ub", race = "protoss" }', 'p0 = { kind = "t0", race = "terran" }'),
                 encoding="utf-8")
    (d / "games").mkdir()
    (d / "results").mkdir()
    recs = [{"game_id": 100000 + g, "hostd_id": 100000 + g, "matchup": 0, "seed": 100 + g, "host": "x", "outcome": "Finished", "stage": "a"} for g in (1, 2)]
    (d / "games" / "h.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    (d / "results" / "h.jsonl").write_text(json.dumps({"game_id": 100001, "slot": 0, "winner": 0, "end_frame": 900, "error": 0}) + "\n", encoding="utf-8")
    J.status(d, True)
    rows = [json.loads(x) for x in (d / "a" / "games.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["game_id"], r["outcome"], r.get("no_result")) for r in rows] == [(1, "Finished", None), (2, "Aborted", "session lost")]
    res = [json.loads(x) for x in (d / "a" / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["game_id"], r["hostd_id"]) for r in res] == [(1, 100001)]


class FailingRecorder:
    def write(self, rec):
        raise OSError("share gone")


def test_020_r15_record_not_written_plays_again(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (2,), ("",))
    w = worker(tmp_path, d, "h")
    w.record_pause = 0.0
    try:
        src = W.LedgerSource(w.job, "h", "x")
        src.refresh(J.LedgerState(), J.Flights())
        job = src.next()
        rec = run.game_record(job, "a", "Finished", None, 1, {})
        w._finish(src, FailingRecorder(), job, dict(rec), b"rep")
        assert (0, 1) not in src.finished and src.queue[0] == (0, 1) and src.failures.get((0, 1), 0) == 0
        assert not (d / "a" / "replays" / "g1.rep").exists(), "no replay without its record"
        again = src.next()
        assert J.key_of(again.spec.game_id) == (0, 1) and again.attempt == 1
    finally:
        w.close()


def test_020_r15_inflight_written_before_the_lease_is_released(tmp_path, monkeypatch):
    d = make_job(tmp_path, "127.0.0.1:1", (2,), ("",))
    w = worker(tmp_path, d, "h")
    try:
        assert w.wait_lease() == "lease"
        src = W.LedgerSource(w.job, "h", "x")
        src.refresh(J.LedgerState(), J.Flights())
        real = src.write_inflight
        src.write_inflight = lambda: None
        job = src.next()
        src.write_inflight = real
        seen = []
        rel = w.release

        def release(why):
            seen.append(json.loads(J.inflight_path(w.job, "h").read_text(encoding="utf-8"))["games"])
            rel(why)

        monkeypatch.setattr(w, "release", release)
        request_yield(cfg(tmp_path, "other"), w.job.lease_id, 99)
        sh = run.Shared(src, None, d, {}, threading.Lock(), threading.Event(), [0])
        end, quit_ = [None], threading.Event()
        t = threading.Thread(target=w._watch, args=(src, sh, end, quit_, W.ContentObserver()), daemon=True)
        t.start()
        deadline = time.monotonic() + 10
        while end[0] is None and time.monotonic() < deadline:
            time.sleep(0.02)
        quit_.set()
        t.join(5)
        assert end == ["yielded"] and seen and run.hostd_id(job.spec.game_id, job.attempt) in seen[0]
        assert src.next() is None, "a closed source hands out nothing"
    finally:
        w.close()


def test_020_r15_unexpected_error_requeues_the_game(tmp_path):
    srv, addr = start_hostd(tmp_path, 0.01)
    plan_jobs = run.expand(run.load_plan(_plan(tmp_path)), "")
    q = run.Queue(plan_jobs[:1])
    sh = run.Shared(q, None, tmp_path, {}, threading.Lock(), threading.Event(), [0])

    def tag(job, a):
        raise ValueError("bad tag")

    sh.tag = tag
    try:
        with pytest.raises(ValueError):
            run.worker(addr, {}, sh)
        assert q.left() == 1 and not sh.inflight
    finally:
        srv.close()


def _plan(tmp: Path) -> Path:
    p = tmp / "p.toml"
    p.write_text(stage("x", 1, 1), encoding="utf-8")
    return p


def test_020_r15_leaving_host_gets_no_game(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (1,), ("",))
    job = J.EvalJob.load(d)
    J.mark_leaving(job, "10.0.0.1:7700")
    assert J.read_leaving(job) == {"10.0.0.1:7700"}
    src = W.LedgerSource(job, "h", "x")
    src.refresh(J.LedgerState(), J.Flights())
    src.leaving = J.read_leaving(job)
    assert src.next("10.0.0.1:7700") is None and list(src.queue) == [(0, 1)]
    sh = run.Shared(src, None, d, {}, threading.Lock(), threading.Event(), [0], leaving=src.leaving)
    run.play(None, "10.0.0.1:7700", {}, sh, run._Game(sh, src.next("other")))
    assert list(src.queue) == [(0, 1)], "a game taken for a leaving host goes back"
    J.clear_leaving(job, "10.0.0.1:7700")
    assert J.read_leaving(job) == set()


def test_020_r15_lost_lease_stops_handing_out(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (2,), ("",))
    w = worker(tmp_path, d, "h")
    try:
        assert w.wait_lease() == "lease"
        Lease(cfg(tmp_path, "thief"), w.job.lease_id, TakeOver.force())
        deadline = time.monotonic() + 10
        while not w.lost.is_set() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert w.lost.is_set() and w.lease is None
        src = W.LedgerSource(w.job, "h", "x")
        src.refresh(J.LedgerState(), J.Flights())
        sh = run.Shared(src, None, d, {}, threading.Lock(), threading.Event(), [0])
        end, quit_ = [None], threading.Event()
        t = threading.Thread(target=w._watch, args=(src, sh, end, quit_, W.ContentObserver()), daemon=True)
        t.start()
        while end[0] is None and time.monotonic() < deadline:
            time.sleep(0.02)
        quit_.set()
        t.join(5)
        assert end == ["lost"] and not src.is_open()
    finally:
        w.close()


def test_020_r15_killed_worker_games_come_back_with_the_next_attempt(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (2,), ("",))
    job = J.EvalJob.load(d)
    (d / "inflight").mkdir()
    (d / "inflight" / "h.json").write_text(json.dumps({"host": "h", "pid": 1, "time": 1, "games": [J.hostd_id(0, 2, 0)]}), encoding="utf-8")
    fl = J.flights(job, "h", W.ContentObserver(), 600.0)
    assert fl.busy == set() and fl.attempts == {(0, 2): 1}
    other = J.flights(job, "o", W.ContentObserver(), 600.0)
    assert other.busy == {(0, 2)}, "another host sees the game in flight until the file goes stale"
    src = W.LedgerSource(job, "h", "x")
    src.refresh(J.LedgerState(), fl)
    a, b = src.next(), src.next()
    assert (J.key_of(b.spec.game_id), b.attempt) == ((0, 2), 1) and a.attempt == 0


def test_020_r15_max_attempts_gives_up(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (1,), ("",))
    src = W.LedgerSource(J.EvalJob.load(d), "h", "x")
    src.refresh(J.LedgerState(), J.Flights())
    for n in range(3):
        j = src.next()
        assert j.attempt == n
        src.done(j, "Aborted", "bridge never connected (0 of 1 sessions)")
    assert (0, 1) in src.finished and not src.queue and src.next() is None


def test_050_r9_busy_elsewhere_holds_the_next_stage(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (1, 1), ("host_games = 1\n", ""))
    src = W.LedgerSource(J.EvalJob.load(d), "h", "x")
    src.caps = {"A": 2}
    src.refresh(J.LedgerState(), J.Flights(busy={(0, 1)}))
    got = []
    t = threading.Thread(target=lambda: got.append(src.next("A")), daemon=True)
    t.start()
    t.join(0.5)
    assert t.is_alive(), "stage b waits while another worker plays stage a"
    src.refresh(J.LedgerState(done={(0, 1): J.hostd_id(0, 1, 0)}), J.Flights())
    t.join(5)
    assert J.key_of(got[0].spec.game_id) == (1, 1)


def test_020_r22_keys_refused(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (1,), ("act_log = true\n",))
    with pytest.raises(J.JobError, match="020-R22"):
        worker(tmp_path, d, "h")
