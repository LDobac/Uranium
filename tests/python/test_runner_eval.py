import hashlib
import json
import threading
import time
from pathlib import Path

import pytest

from test_runner_run import cut_last_line, folder_game, limit_hostd, start_hostd
from uranium.fsutil import torn_file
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


def cfg(tmp: Path, host: str, stale_after: float = 600.0) -> StorageConfig:
    (tmp / "share").mkdir(exist_ok=True)
    return StorageConfig(tmp / "share", tmp / f"cache-{host}", host, heartbeat_every=0.2, stale_after=stale_after)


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


class FakeAgent:
    def __init__(self, addr: str, dead: bool = False):
        self.addr = addr
        self.routes: list = []
        self.closed = False
        self.dead = dead

    def route(self, game_id, index, spec):
        if self.dead:
            raise OSError("inference server connection refused")
        self.routes.append((game_id, index, spec))

    def connected(self, game_id, want):
        return want

    def results(self, game_id, want):
        return [{"game_id": game_id, "player_index": i, "end_frame": 100, "policy": s.kind} for g, i, s in self.routes if g == game_id and want]

    def close(self):
        self.closed = True


class FakeServer:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeStarts:
    def __init__(self, fail=(), dead=False, slow=False):
        self.calls: list = []
        self.warm: list = []
        self.made: dict = {}
        self.fail = set(fail)
        self.dead = dead
        self.slow = slow
        self.cancelled = 0

    def __call__(self, checkpoint, listen, public, backend, seed, log_path, warmup_batch=0, abort=None):
        self.calls.append((checkpoint, listen, public, backend))
        self.warm.append(warmup_batch)
        if self.slow:
            end = time.monotonic() + 10
            while not (abort is not None and abort()) and time.monotonic() < end:
                time.sleep(0.05)
            self.cancelled += 1
            raise RuntimeError("inference server start cancelled")
        if checkpoint in self.fail:
            raise RuntimeError("inference server did not start")
        oom = [[16, 512, 1.0]] if checkpoint == "r/ckpt-2" else []
        s = W.Infer(checkpoint, FakeServer(), FakeAgent(public, self.dead), 1000 + len(self.calls), {"seconds": 0.1, "out_of_memory": oom})
        self.made[checkpoint] = s
        return s


def capture_hostd(tmp_path: Path, seen: list, bots: Path | None = None):
    from test_runner_run import fake_game
    from uranium.hostd import server
    from uranium.hostd.config import Config

    inner = fake_game(0.02)

    def play(cfg, platform, spec, stop):
        seen.append(spec)
        return inner(cfg, platform, spec, stop)

    c = Config(listen="127.0.0.1:0", bwapi_dir=tmp_path, bridge_lib=tmp_path, data_dir=tmp_path, maps_dir=tmp_path, max_games=2,
               work_dir=tmp_path / "w", oss_bots_dir=bots)
    h = server.Host(c, None, play)
    srv = server.listen("127.0.0.1:0")

    def accept():
        while True:
            try:
                sock, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=server.Connection(h, sock).serve, daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    return srv, f"127.0.0.1:{srv.getsockname()[1]}"


MODEL_A = 'p0 = { kind = "model", checkpoint = "r/ckpt-1", sample = "stochastic" }\np1 = { kind = "oss", name = "zz", race = "zerg" }\n'
MODEL_B = 'p0 = { kind = "model", checkpoint = "r/ckpt-2", sample = "argmax" }\np1 = { kind = "t0", race = "zerg", build = "zerg_rush" }\n'


def model_job(tmp_path: Path, addr: str, name="job") -> Path:
    d = make_job(tmp_path, addr, (2, 2), ("concede = true\nact_log = true\n", ""), name=name)
    for i, body in enumerate((MODEL_A, MODEL_B)):
        p = d / "plans" / f"{i}.toml"
        text = p.read_text(encoding="utf-8")
        p.write_text(text[:text.index("p0 = ")] + body, encoding="utf-8")
    return d


def model_worker(tmp_path: Path, d: Path, starts: FakeStarts) -> W.EvalWorker:
    return W.EvalWorker(d, cfg(tmp_path, "h"), 0, "cpu", None, StopState(), tick=0.05, every=0.5,
                        infer={"listen": "127.0.0.1:9100", "public": "127.0.0.2"}, start_server=starts)


def test_020_r15_one_checkpoint_per_lease_060_r5_k566_051_r14(tmp_path):
    seen: list = []
    srv, addr = capture_hostd(tmp_path, seen)
    d = model_job(tmp_path, addr)
    starts = FakeStarts()
    w = model_worker(tmp_path, d, starts)
    try:
        assert w.agent is None and w.checkpoints == ["r/ckpt-1", "r/ckpt-2"]
        assert w.wait_lease() == "lease"
        assert w.dispatch() == W.NEXT_CHECKPOINT
        assert sorted(J.key_of(s.game_id)[0] for s in seen) == [0, 0] and w.server is None
        assert not (tmp_path / "share" / "locks" / "eval-job.json").exists()
        assert w.wait_lease() == "lease"
        assert w.dispatch() == "done"
        assert w.wait_lease() == "done"
    finally:
        w.close()
        srv.close()
    assert starts.calls == [("r/ckpt-1", "127.0.0.1:9100", "127.0.0.2:9100", "cpu"), ("r/ckpt-2", "127.0.0.1:9100", "127.0.0.2:9100", "cpu")]
    assert starts.warm == [2, 2]
    a, b = starts.made["r/ckpt-1"], starts.made["r/ckpt-2"]
    assert a.server.closed and a.agent.closed and b.server.closed and w.server is None
    by_stage = {J.key_of(s.game_id)[0]: s for s in seen}
    assert [p.agent_addr for p in by_stage[0].players] == ["127.0.0.2:9100", ""]
    assert [p.agent_addr for p in by_stage[1].players] == ["127.0.0.2:9100", "127.0.0.2:9100"]
    ra = {(J.key_of(g)[1], i): s for g, i, s in a.agent.routes}
    rb_ = {(J.key_of(g)[1], i): s for g, i, s in b.agent.routes}
    assert sorted(ra) == [(1, 0), (2, 0)] and sorted(rb_) == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(s.kind == "model" and s.surrender and s.sampling == "stochastic" for s in ra.values())
    assert json.loads(ra[(2, 0)].branch) == {"game": 2, "attempt": 0, "acts": str((d / "a" / "acts").resolve())}
    assert rb_[(1, 0)].kind == "model" and not rb_[(1, 0)].surrender and rb_[(1, 0)].sampling == "argmax" and rb_[(1, 0)].branch == ""
    assert rb_[(1, 1)].kind == "t0" and rb_[(1, 1)].build == "zerg_rush"
    recs = [json.loads(x) for x in (d / "games" / "h.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {(r["stage"], r["precision"], r["infer_seed"]) for r in recs} == {("a", "f32", a.seed), ("b", "f32", b.seed)}
    assert all(r["infer_warmup_oom"] == [[16, 512, 1.0]] for r in recs if r["stage"] == "b") and all("infer_warmup_oom" not in r for r in recs if r["stage"] == "a")
    infer = [json.loads(x) for x in (d / "results" / "h.infer.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(infer) == 6
    J.status(d, True)
    res = [json.loads(x) for x in (d / "b" / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted((r["game_id"], r["player_index"]) for r in res) == [(1, 0), (1, 1), (2, 0), (2, 1)]


def test_020_r15_model_load_failure_holds_its_stage(tmp_path):
    seen: list = []
    srv, addr = capture_hostd(tmp_path, seen)
    d = model_job(tmp_path, addr)
    starts = FakeStarts(fail={"r/ckpt-2"})
    w = model_worker(tmp_path, d, starts)
    try:
        assert w.wait_lease() == "lease"
        assert w.dispatch() == W.NEXT_CHECKPOINT
        assert w.wait_lease() == "lease"
        assert w.dispatch() == W.MODELS_FAILED
    finally:
        w.close()
        srv.close()
    assert sorted(J.key_of(s.game_id) for s in seen) == [(0, 1), (0, 2)]
    assert not (tmp_path / "share" / "locks" / "eval-job.json").exists()


def test_020_r15_two_checkpoints_in_a_stage_refused_060_r5(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (1,), ("",))
    p = d / "plans" / "0.toml"
    text = p.read_text(encoding="utf-8")
    p.write_text(text[:text.index("p0 = ")] + MODEL_A.split("\n")[0] + '\np1 = { kind = "model", checkpoint = "r/ckpt-2", sample = "argmax" }\n',
                 encoding="utf-8")
    with pytest.raises(J.JobError, match="060-R5"):
        model_worker(tmp_path, d, FakeStarts())


def test_020_r15_warmup_batch_capped_when_hosts_unknown(tmp_path):
    d = model_job(tmp_path, "127.0.0.1:1")
    w = model_worker(tmp_path, d, FakeStarts())
    try:
        assert w.warmup_batch("r/ckpt-1") == W.INFER_BATCH
    finally:
        w.close()


@pytest.mark.parametrize("how", ["aborted", "dead"])
def test_020_r15_model_stage_busy_elsewhere_loads_and_takes_back_its_games(tmp_path, how):
    seen: list = []
    srv, addr = capture_hostd(tmp_path, seen)
    d = make_job(tmp_path, addr, (2,), ("",))
    p = d / "plans" / "0.toml"
    text = p.read_text(encoding="utf-8")
    p.write_text(text[:text.index("p0 = ")] + MODEL_A, encoding="utf-8")
    ids = [J.hostd_id(0, g, 0) for g in (1, 2)]
    (d / "inflight").mkdir()
    (d / "inflight" / "o.json").write_text(json.dumps({"host": "o", "pid": 1, "time": 1, "games": ids}), encoding="utf-8")
    starts = FakeStarts()
    w = W.EvalWorker(d, cfg(tmp_path, "h", 1.0 if how == "dead" else 600.0), 0, "cpu", None, StopState(), tick=0.05, every=0.5,
                     infer={"listen": "127.0.0.1:9100", "public": "127.0.0.2"}, start_server=starts)
    got: list = []
    try:
        assert w.wait_lease() == "lease"
        t = threading.Thread(target=lambda: got.append(w.dispatch()), daemon=True)
        t.start()
        deadline = time.monotonic() + 5
        while not starts.calls and time.monotonic() < deadline:
            time.sleep(0.05)
        assert [c[0] for c in starts.calls] == ["r/ckpt-1"], "the stage's model is loaded although its games are in flight elsewhere"
        if how == "aborted":
            (d / "games").mkdir(exist_ok=True)
            (d / "games" / "o.jsonl").write_text("".join(json.dumps({"game_id": i, "hostd_id": i, "stage": "a", "outcome": "Aborted",
                                                                     "detail": "hostd lost: eof"}) + "\n" for i in ids), encoding="utf-8")
            (d / "inflight" / "o.json").unlink()
        t.join(30)
        assert got == ["done"]
    finally:
        w.close()
        srv.close()
    assert sorted((J.key_of(s.game_id), J.split_id(s.game_id)[0]) for s in seen) == [((0, 1), 1), ((0, 2), 1)]


def test_020_r15_inference_server_lost_ends_with_its_own_code_and_resumes(tmp_path):
    seen: list = []
    srv, addr = capture_hostd(tmp_path, seen)
    d = make_job(tmp_path, addr, (2,), ("",))
    p = d / "plans" / "0.toml"
    text = p.read_text(encoding="utf-8")
    p.write_text(text[:text.index("p0 = ")] + MODEL_A, encoding="utf-8")
    dead = FakeStarts(dead=True)
    w = model_worker(tmp_path, d, dead)
    try:
        assert w.wait_lease() == "lease"
        assert w.dispatch() == W.AGENT_LOST
        assert not (tmp_path / "share" / "locks" / "eval-job.json").exists() and w.server is None
    finally:
        w.close()
    assert seen == []
    w = model_worker(tmp_path, d, FakeStarts())
    try:
        assert w.wait_lease() == "lease"
        assert w.dispatch() == "done"
    finally:
        w.close()
        srv.close()
    assert sorted(J.key_of(s.game_id) for s in seen) == [(0, 1), (0, 2)]


def test_020_r15_ctrl_c_while_the_model_loads(tmp_path):
    d = model_job(tmp_path, "127.0.0.1:1")
    stop = StopState()
    starts = FakeStarts(slow=True)
    w = W.EvalWorker(d, cfg(tmp_path, "h"), 0, "cpu", None, stop, tick=0.05, every=0.5,
                     infer={"listen": "127.0.0.1:9100", "public": "127.0.0.2"}, start_server=starts)
    try:
        assert w.wait_lease() == "lease"
        threading.Timer(0.3, stop.press).start()
        t0 = time.monotonic()
        assert w.dispatch() == "stopped"
        assert time.monotonic() - t0 < 10 and starts.cancelled == 1 and w.server is None
        assert not (tmp_path / "share" / "locks" / "eval-job.json").exists()
    finally:
        w.close()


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


def _bot(root: Path, name: str, data: bytes) -> str:
    from uranium.hostd.config import module_file

    (root / name).mkdir(parents=True, exist_ok=True)
    (root / name / module_file()).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _record(d: Path, hashes: dict) -> None:
    (d / "protocol.json").write_text(json.dumps({"bot_hashes": hashes}), encoding="utf-8")


def test_050_r9_bot_problems():
    rec = {"h1:1": {"ub": "a" * 64, "zz": "b" * 64}, "h2:1": {"ub": "c" * 64, "zz": "b" * 64}}
    good = dict(rec["h1:1"])
    assert J.bot_problems(rec, "h1:1", good) == []
    assert J.bot_problems(rec, "h1:1", {**good, "other": "f" * 64}) == []
    assert J.bot_problems(rec, "h1:1", {**good, "ub": "c" * 64}) == ["ub cccccccccccc, recorded aaaaaaaaaaaa"]
    assert J.bot_problems(rec, "h1:1", {"ub": "a" * 64}) == ["zz None, recorded bbbbbbbbbbbb"]
    assert J.bot_problems(rec, "h3:1", {**good, "ub": "c" * 64}) == []
    assert J.bot_problems(rec, "h3:1", {**good, "ub": "d" * 64}) == ["ub dddddddddddd, recorded aaaaaaaaaaaa/cccccccccccc"]
    assert len(J.bot_problems(rec, "h1:1", None)) == 1
    assert J.bot_problems({}, "h1:1", None) == [] and J.bot_problems({"h1:1": {}}, "h1:1", None) == []


def test_050_r9_unreadable_job_record_refused(tmp_path):
    assert J.recorded_bots(tmp_path) == {}
    for text in ("{", "[]", '{"bot_hashes": [1]}'):
        (tmp_path / "protocol.json").write_text(text, encoding="utf-8")
        with pytest.raises(J.JobError):
            J.recorded_bots(tmp_path)


def test_050_r9_host_with_other_bot_files_gets_no_game(tmp_path, capfd):
    bots = tmp_path / "bots"
    want = {"ub": _bot(bots, "ub", b"one"), "zz": _bot(bots, "zz", b"two")}
    seen: list = []
    srv, addr = capture_hostd(tmp_path, seen, bots)
    d = make_job(tmp_path, addr, (2, 1))
    _record(d, {addr: want})
    _bot(bots, "zz", b"changed")
    w = worker(tmp_path, d, "h1")
    out: list = []
    t = threading.Thread(target=lambda: out.append(w.dispatch()), daemon=True)
    try:
        assert w.wait_lease() == "lease"
        t.start()
        time.sleep(2.0)
        assert seen == [] and t.is_alive()
        err = capfd.readouterr().err
        assert err.count(f"host {addr} not used") == 1 and "zz" in err and want["zz"][:12] in err
        _bot(bots, "zz", b"two")
        t.join(30)
        assert out == ["done"] and len(seen) == 3
    finally:
        w.close()
        srv.close()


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
    assert run.bridge_sessions(plan, rec) == 1
    assert run.session_lost(rec, 0, 1) and not run.session_lost(rec, 1, 1) and not run.session_lost(dict(rec, outcome="Timeout"), 0, 1)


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


def test_020_r15_unreadable_records_are_not_taken_as_none(tmp_path, monkeypatch):
    d = make_job(tmp_path, "127.0.0.1:1", (2,), ("",))
    job = J.EvalJob.load(d)
    assert J.read_records(job) == [] and J.recorded_bots(d) == {}
    (d / "games").mkdir()
    (d / "games" / "h.jsonl").write_text(json.dumps({"game_id": 100001, "hostd_id": 100001, "outcome": "Finished", "stage": "a"}) + "\n", encoding="utf-8")
    (d / J.JOB_RECORD).write_text('{"bot_hashes": {"h:1": {"ub": "a"}}}', encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(Path, "is_file", lambda _: False)
        assert [r.id for r in J.read_records(job)] == [100001]
        assert J.recorded_bots(d) == {"h:1": {"ub": "a"}}

    def gone(*_, **__):
        raise OSError("share gone")

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", gone)
        with pytest.raises(OSError):
            J.read_records(job)
        with pytest.raises(J.JobError):
            J.recorded_bots(d)

    def blink(_):
        raise FileNotFoundError("share gone for a moment")

    (d / "inflight").mkdir()
    with monkeypatch.context() as m:
        m.setattr(Path, "iterdir", blink)
        for read in (J.read_records, J.read_inflight):
            with pytest.raises(OSError):
                read(job)
    d.rename(d.with_name("away"))
    with pytest.raises(OSError):
        J.read_records(job)
    with pytest.raises(OSError):
        J.read_inflight(job)
    with pytest.raises(J.JobError):
        J.recorded_bots(d)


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


def test_020_r22_branch_list_checked_at_start(tmp_path):
    d = make_job(tmp_path, "127.0.0.1:1", (1,), ('branches = "missing.jsonl"\n',))
    p = d / "plans" / "0.toml"
    text = p.read_text(encoding="utf-8")
    p.write_text(text[:text.index("p0 = ")] + MODEL_A, encoding="utf-8")
    with pytest.raises(J.JobError, match="020-R22"):
        model_worker(tmp_path, d, FakeStarts())


def _limited_job(tmp: Path, second: bool = False) -> J.EvalJob:
    d = make_job(tmp, "127.0.0.1:1", (1, 1) if second else (1,), ("", "") if second else ("",))
    (d / "plans" / "0.toml").write_text(
        'name = "a"\nseed_base = 100\nhost_games = 3\nbot_host_games = { big = 1 }\n'
        + "".join(f'\n[[matchup]]\nmap = "both"\ngames = {n}\np0 = {{ kind = "oss", name = "ub", race = "protoss" }}\np1 = {{ kind = "oss", name = "{b}", race = "zerg" }}\n'
                  for b, n in (("big", 3), ("zz", 3))), encoding="utf-8")
    return J.EvalJob.load(d)


def _source(job: J.EvalJob, fl: J.Flights | None = None) -> W.LedgerSource:
    src = W.LedgerSource(job, "h", "x")
    src.caps = {"A": 3, "B": 3}
    src.refresh(J.LedgerState(), fl or J.Flights())
    return src


def _waits(src: W.LedgerSource, addr: str):
    got: list = []
    t = threading.Thread(target=lambda: got.append(src.next(addr)), daemon=True)
    t.start()
    t.join(0.4)
    return t, got


def test_020_r15_eval_job_order_and_bot_limit(tmp_path):
    job = _limited_job(tmp_path, second=True)
    assert job.keys() == [(0, 1), (0, 4), (0, 2), (0, 5), (0, 3), (0, 6), (1, 1)]
    src = _source(job)
    a = [src.next("A") for _ in range(3)]
    assert [J.key_of(j.spec.game_id) for j in a] == [(0, 1), (0, 4), (0, 5)], "the second game of the limited bot is skipped, not waited for"
    assert [j.spec.seed for j in a] == [101, 104, 105]
    b = src.next("B")
    assert J.key_of(b.spec.game_id) == (0, 2), "the limit is per host"
    src.done(a[1], "Finished", None)
    c = src.next("A")
    assert J.key_of(c.spec.game_id) == (0, 6)
    src.done(a[2], "Finished", None)
    t, got = _waits(src, "A")
    assert t.is_alive(), "only a limited game is left in the stage: wait, no game of the next stage"
    src.done(a[0], "Finished", None)
    t.join(5)
    assert J.key_of(got[0].spec.game_id) == (0, 3)


def test_020_r15_bot_limit_counts_games_of_the_worker_before(tmp_path):
    job = _limited_job(tmp_path)
    src = _source(job, J.Flights(busy={(0, 1)}))
    assert [J.key_of(src.next("A").spec.game_id) for _ in range(3)] == [(0, 4), (0, 5), (0, 6)]
    t, got = _waits(src, "B")
    assert t.is_alive()
    st = J.LedgerState(done={(0, 1): J.hostd_id(0, 1, 0)})
    src.refresh(st, J.Flights())
    t.join(5)
    assert J.key_of(got[0].spec.game_id) == (0, 2)
    again = _source(job, None)
    again.refresh(J.LedgerState(done={(0, g): J.hostd_id(0, g, 0) for g in (1, 4)}), J.Flights())
    assert [J.key_of(k.spec.game_id) for k in (again.next("A"), again.next("A"))] == [(0, 2), (0, 5)], "a restart goes on in the same order"


@pytest.mark.parametrize("at", ["start_game", "game"])
def test_020_r15_silent_hostd_game_goes_to_another_host_in_the_same_job(tmp_path, monkeypatch, at):
    from test_runner_run import StuckHostd, fake_game, short_waits, within

    short_waits(monkeypatch)
    bad = StuckHostd(tmp_path / "a", fake_game(0.01), at)
    srv, good = start_hostd(tmp_path / "b", 0.05)
    d = make_job(tmp_path, bad.addr, games=(4, 2))
    (d / "hosts.toml").write_text(f'[[host]]\naddr = "{bad.addr}"\n\n[[host]]\naddr = "{good}"\n', encoding="utf-8")
    real = run.capabilities
    asked = []

    def once(addr):
        asked.append(addr)
        if addr == bad.addr and asked.count(addr) > 1:
            raise OSError("down")
        return real(addr)

    monkeypatch.setattr(run, "capabilities", once)
    w = worker(tmp_path, d, "hA")
    try:
        assert w.wait_lease() == "lease"
        assert within(60, w.dispatch) == "done"
        recs = J.read_records(w.job)
        lost = [r.line for r in recs if "hostd lost" in (r.line.get("detail") or "")]
        assert len(lost) == 1 and lost[0]["retry"] is True and lost[0]["host"] == bad.addr
        ends = [r.line for r in recs if not r.line.get("retry")]
        assert sorted(r["seed"] for r in ends) == [101, 102, 103, 104, 201, 202] and {r["host"] for r in ends} == {good}
        before = len(recs)
        bad.gate.set()
        for t in bad.conns:
            t.join(10)
        assert len(J.read_records(w.job)) == before
    finally:
        bad.close()
        w.close()
        srv.close()


def test_020_r15_game_whose_record_was_cut_is_played_again_as_the_next_attempt(tmp_path, monkeypatch):
    seen: list = []
    srv, addr = limit_hostd(tmp_path, monkeypatch, folder_game(seen), 1)
    whole, cut = (make_job(tmp_path, addr, (3, 2), ("", ""), name=n) for n in ("whole", "cut"))
    for d in (whole, cut):
        w = worker(tmp_path, d, "h1")
        assert w.wait_lease() == "lease" and w.dispatch() == "done"
        w.close()
        if d == whole:
            (tmp_path / "w").rename(tmp_path / "w-whole")
    job, n = J.EvalJob.load(cut), len(seen)
    games = cut / "games" / "h1.jsonl"
    last = json.loads(games.read_bytes().splitlines()[-1])["game_id"]
    first, part = cut_last_line(games, lambda k: k // 2)
    (cut / "inflight" / "h1.json").write_text(json.dumps({"host": "h1", "pid": 1, "time": 1, "games": [last]}), encoding="utf-8")
    w = worker(tmp_path, cut, "h1")
    assert w.wait_lease() == "lease" and w.dispatch() == "done"
    w.close()
    srv.close()
    attempt, s, g = J.split_id(last)
    assert seen[n:] == [J.hostd_id(s, g, attempt + 1)], "only the cut game, as its next attempt"
    assert (tmp_path / "w" / f"g{last}" / "launcher.log").exists()
    assert games.read_bytes().startswith(first) and all(json.loads(x) for x in games.read_bytes().splitlines())
    assert torn_file(games).read_bytes() == part + b"\n"
    for d in (whole, cut):
        J.status(d, True)
    assert [merged(cut, x) for x in "ab"] == [merged(whole, x) for x in "ab"]


def test_020_r15_earlier_game_numbers_survive_a_restart_that_never_replays(tmp_path):
    job = J.EvalJob.load(make_job(tmp_path, "127.0.0.1:1", (2,), ("",)))
    (job.sub("inflight")).mkdir()
    cut = J.hostd_id(0, 2, 1)
    J.inflight_path(job, "h").write_text(json.dumps({"host": "h", "pid": 1, "time": 1, "games": [cut]}), encoding="utf-8")
    for _ in range(3):
        src = W.LedgerSource(job, "h", "x")
        src.write_inflight()
        f = json.loads(J.inflight_path(job, "h").read_text(encoding="utf-8"))
        assert f["games"] == [] and f["earlier"] == [cut]
    assert J.flights(job, "o", W.ContentObserver(), 600.0).busy == set()
    src = W.LedgerSource(job, "h", "x")
    src.write_inflight()
    src.refresh(J.LedgerState(), J.Flights())
    a, b = src.next(), src.next()
    assert a.attempt == 0 and (J.key_of(b.spec.game_id), b.attempt) == ((0, 2), 2)
    src.requeue(b)
    src.done(a, "Stopped", W.RECORD_NOT_WRITTEN)
    f = json.loads(J.inflight_path(job, "h").read_text(encoding="utf-8"))
    assert f["games"] == [] and f["earlier"] == [J.hostd_id(0, 1, 0), cut]
    src.refresh(J.LedgerState(attempts={(0, 1): 1, (0, 2): 3}), J.Flights())
    src.write_inflight()
    assert json.loads(J.inflight_path(job, "h").read_text(encoding="utf-8"))["earlier"] == []


@pytest.mark.parametrize("stop_at", ["waiting", "model"])
def test_020_r15_cut_game_number_survives_a_worker_that_closes_before_replaying(tmp_path, stop_at):
    seen: list = []
    srv, addr = capture_hostd(tmp_path, seen)
    d = model_job(tmp_path, addr)
    cut = J.hostd_id(0, 2, 0)
    (d / "inflight").mkdir()
    (d / "inflight" / "h1.json").write_text(json.dumps({"host": "h1", "pid": 1, "time": 1, "games": [cut]}), encoding="utf-8")
    first = model_worker(tmp_path, d, FakeStarts(fail={"r/ckpt-1", "r/ckpt-2"}))
    path = J.inflight_path(first.job, first.cfg.host)
    if path.name != "h1.json":
        (d / "inflight" / "h1.json").rename(path)
        path.write_text(path.read_text(encoding="utf-8").replace('"h1"', json.dumps(first.cfg.host)), encoding="utf-8")
    if stop_at == "model":
        assert first.wait_lease() == "lease" and first.dispatch() != "done"
    first.close()
    f = json.loads(path.read_text(encoding="utf-8"))
    assert f["games"] == [] and f["earlier"] == [cut] and seen == []
    w = model_worker(tmp_path, d, FakeStarts())
    try:
        while w.wait_lease() == "lease" and w.dispatch() == W.NEXT_CHECKPOINT:
            pass
    finally:
        w.close()
        srv.close()
    ids = [s.game_id for s in seen]
    assert cut not in ids and J.hostd_id(0, 2, 1) in ids and len(set(ids)) == len(ids)
    assert not path.exists(), "nothing is left once every number is in the ledger"
