import hashlib
import io
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from uranium.hostd import config, control, game, server
from uranium.hostd.control import ControlError, GameSpec, Message, PlayerSpec
from uranium.hostd.platform import PlatformError, PortPool, native
from uranium.runner.run import QUARANTINED

ROOT = Path(__file__).resolve().parents[2]


def cfg(tmp_path: Path, **kw) -> config.Config:
    base = dict(listen="127.0.0.1:0", bwapi_dir=Path("/b"), bridge_lib=Path("/b/lib.so"), data_dir=Path("/d"), maps_dir=Path("/m"), max_games=1,
                work_dir=tmp_path / "w")
    base.update(kw)
    return config.Config(**base)


def spec(seed=None, save=False, game_id=3) -> GameSpec:
    return GameSpec(game_id=game_id, map="FightingSpirit",
                    players=[PlayerSpec("Terran", "bridge", agent_addr="127.0.0.1:7600"), PlayerSpec("Random", "oss", bot="ub", name="ub")],
                    seed=seed, max_frames=1000, save_replay=save, wall_timeout_s=10)


def test_050_r9_hostd_reports_bot_file_hashes(tmp_path):
    root = tmp_path / "bots"
    for name, data in (("ub", b"one"), ("zz", b"two")):
        (root / name).mkdir(parents=True)
        (root / name / config.module_file()).write_bytes(data)
    (root / "empty").mkdir()
    want = {n: hashlib.sha256(d).hexdigest() for n, d in (("ub", b"one"), ("zz", b"two"))}
    assert cfg(tmp_path, oss_bots_dir=root).oss_bot_hashes() == want
    (root / "zz" / config.module_file()).write_bytes(b"three")
    assert cfg(tmp_path, oss_bots_dir=root).oss_bot_hashes()["zz"] == hashlib.sha256(b"three").hexdigest()
    assert cfg(tmp_path).oss_bot_hashes() == {}


def test_020_r1_control_roundtrip():
    s = spec(42, True)
    s.players[0].name = "core-abl-gtrxl-pt"
    m = control.read_message(io.BytesIO(control.encode(Message("start_game", {"spec": s.to_json()}))).read)
    assert m.kind == "start_game" and GameSpec.from_json(m.body["spec"]) == s
    fin = control.finished(7, "Aborted", [0, None], 3, "x", b"\x01\x02\x03")
    m = control.read_message(io.BytesIO(control.encode(fin)).read)
    assert m.body["outcome"] == "Aborted" and m.body["exit_codes"] == [0, None] and m.blob == b"\x01\x02\x03" and m.body["replay"]
    m = control.read_message(io.BytesIO(control.encode(control.finished(1, "Finished", [0, 0], 1))).read)
    assert m.blob is None and not m.body["replay"]
    for bad in ({"players": []}, {**s.to_json(), "map": "Lost Temple"}, {**s.to_json(), "seed": -1}, {**s.to_json(), "game_id": 2 ** 64}):
        with pytest.raises(ControlError):
            GameSpec.from_json(bad)
    bridge_no_addr = s.to_json()
    bridge_no_addr["players"][0]["agent_addr"] = ""
    with pytest.raises(ControlError):
        GameSpec.from_json(bridge_no_addr)
    with pytest.raises(EOFError):
        control.read_message(io.BytesIO(b"\x05\x00").read)


def test_020_r10_max_games_priority(tmp_path):
    quiet = lambda *_: None
    assert config.max_games(None, tmp_path, 12, quiet) == (5, "default")
    assert config.max_games(None, None, 2, quiet) == (1, "default")
    (tmp_path / "hostd_calibration.toml").write_text('max_games = 4\nmeasured_at = "2026-10-16"\ncores = 12\n', encoding="utf-8")
    assert config.max_games(None, tmp_path, 12, quiet) == (4, "calibration")
    assert config.max_games("7", tmp_path, 12, quiet) == (7, "env")
    assert config.max_games("x", tmp_path, 12, quiet) == (4, "calibration")
    (tmp_path / "hostd_calibration.toml").write_text("nonsense", encoding="utf-8")
    assert config.max_games(None, tmp_path, 12, quiet) == (5, "default")


def test_020_r9_config_from_env(tmp_path):
    env = {"URANIUM_BWAPI_DIR": str(tmp_path / "b"), "URANIUM_BRIDGE_LIB": str(tmp_path / "lib"), "URANIUM_DATA_DIR": str(tmp_path),
           "URANIUM_MAPS_DIR": str(tmp_path), "URANIUM_HOSTD_MAX_GAMES": "3", "URANIUM_HOSTD_WORK_DIR": str(tmp_path / "w")}
    c = config.Config.from_env(env, check=False, log=lambda *_: None)
    assert c.max_games == 3 and c.listen == config.DEFAULT_LISTEN and c.drop_timeout_ms == 600_000 and c.port_base == 17_000
    with pytest.raises(config.ConfigError, match="BWAPILauncher"):
        config.Config.from_env(env, log=lambda *_: None)
    with pytest.raises(config.ConfigError, match="URANIUM_BRIDGE_LIB"):
        config.Config.from_env({k: v for k, v in env.items() if k != "URANIUM_BRIDGE_LIB"}, check=False, log=lambda *_: None)


def test_020_r1_take_replay_returns_bytes_and_cleans_work_copy(tmp_path):
    work, keep = tmp_path / "g3", tmp_path / "keep"
    work.mkdir()
    keep.mkdir()
    s = spec(9)
    assert game.take_replay(cfg(tmp_path), s, work) is None
    s.save_replay = True
    assert game.take_replay(cfg(tmp_path), s, work) is None
    game.replay_file(s, work).write_bytes(b"rep")
    assert game.take_replay(cfg(tmp_path), s, work) == b"rep"
    assert not game.replay_file(s, work).exists()
    game.replay_file(s, keep).write_bytes(b"rep2")
    assert game.take_replay(cfg(tmp_path, replay_dir=keep), s, work) == b"rep2"
    assert game.replay_file(s, keep).exists()


def test_020_r1_launcher_env(tmp_path):
    env = game.launcher_env(cfg(tmp_path), spec(9), 0, Path("/b/lib.so"), Path("/w/g3"))
    assert env["BWAPI_CONFIG_AUTO_MENU__MAP"] == str(Path("/m") / "fighting_spirit_1.3.scx")
    assert env["BWAPI_CONFIG_AUTO_MENU__RACE"] == "Terran"
    assert env["URANIUM_AGENT_ADDR"] == "127.0.0.1:7600"
    assert env["URANIUM_SEED"] == "9" and env["BWAPI_CONFIG_AUTO_MENU__SAVE_REPLAY"] == "" and env["URANIUM_LAN_SLOT"] == "0"
    assert env["BWAPI_CONFIG_AUTO_MENU__CHARACTER_NAME"] == "uranium-p0" and env["URANIUM_OPENBW_DROP_TIMEOUT_MS"] == "600000"
    assert env["URANIUM_GAME_ID"] == "3" and env["URANIUM_PRIVILEGED"] == "0"
    env1 = game.launcher_env(cfg(tmp_path), spec(), 1, Path("/o/module.so"), Path("/w/g3"))
    assert "URANIUM_AGENT_ADDR" not in env1 and "URANIUM_SEED" not in env1 and env1["BWAPI_CONFIG_AUTO_MENU__RACE"] == "Random"
    s = spec(9, save=True)
    assert game.launcher_env(cfg(tmp_path), s, 0, Path("/b/lib.so"), Path("/w/g3"))["BWAPI_CONFIG_AUTO_MENU__SAVE_REPLAY"].endswith("g3-s9-p0.rep")
    assert game.launcher_env(cfg(tmp_path), s, 1, Path("/b/lib.so"), Path("/w/g3"))["BWAPI_CONFIG_AUTO_MENU__SAVE_REPLAY"] == ""


def test_020_r17_bridge_ext_and_max_frames_per_launcher(tmp_path):
    base = {game.BRIDGE_EXT_VAR: "1", game.MAX_FRAMES_VAR: "5", "KEEP": "x"}
    c = cfg(tmp_path)

    def env(s, slot):
        return game.process_env(base, c, s, slot, Path("/m.so"), Path("/w"), {"OPENBW_LAN_MODE": "LOCAL"})

    s = spec()
    assert env(s, 0)[game.BRIDGE_EXT_VAR] == "1" and env(s, 0)[game.MAX_FRAMES_VAR] == "1000"
    assert game.BRIDGE_EXT_VAR not in env(s, 1) and game.MAX_FRAMES_VAR not in env(s, 1)
    assert env(s, 1)["KEEP"] == "x" and env(s, 1)["OPENBW_LAN_MODE"] == "LOCAL"
    s.players[0] = PlayerSpec("Terran", "oss", bot="iron")
    assert env(s, 0)[game.MAX_FRAMES_VAR] == "1000" and env(s, 1)[game.MAX_FRAMES_VAR] == "1000"
    assert game.BRIDGE_EXT_VAR not in env(s, 0)
    s.players[1] = PlayerSpec("Zerg", "bridge", agent_addr="127.0.0.1:7601")
    assert game.MAX_FRAMES_VAR not in env(s, 0) and env(s, 1)[game.MAX_FRAMES_VAR] == "1000"
    both = spec()
    both.players[1] = PlayerSpec("Zerg", "bridge", agent_addr="g3_1")
    assert game.launcher_max_frames(both, 0) and game.launcher_max_frames(both, 1)
    assert env(both, 1)["URANIUM_AGENT_ADDR"] == "g3_1"


def test_020_r16_player_names(tmp_path):
    s = spec()
    assert game.player_name(s, 0) == "uranium-p0" and game.player_name(s, 1) == "p1-ub"
    s.players[0].name = "core-abl-gtrxl-pt"
    assert game.player_name(s, 0) == "p0-core-abl-gtrxl-pt"
    s.players[0].name = "a-very-long-checkpoint-run-name"
    assert game.player_name(s, 0) == "p0-a-very-long-checkpoin"
    s.players[0].name = "é" * 15
    assert len(game.player_name(s, 0).encode()) <= game.MAX_PLAYER_NAME


def test_020_r4_config_key_ignores_seed_and_id():
    a, b = spec(1, game_id=99), spec(2)
    assert game.config_key(a) == game.config_key(b) and "oss:ub" in game.config_key(a)


@pytest.mark.parametrize(
    "bridge_slot,bridge_exit,oss_exit,wall_timeout,stop_at,expected,killed_at",
    [
        (0, (10, 0), None, 7200, None, "Aborted", 190),
        (1, (10, 0), None, 7200, None, "Aborted", 190),
        (0, (10, 0), (189, 0), 7200, None, "Finished", None),
        (1, (10, 0), (190, 0), 7200, None, "Finished", None),
        (0, (10, 0), None, 7200, 190, "Stopped", 190),
        (0, (10, 0), None, 90, None, "Timeout", 91),
        (0, (10, 1), None, 240, None, "Aborted", 10),
        (1, (10, 1), None, 240, None, "Aborted", 10),
        (0, None, (10, 1), 240, None, "Aborted", 10),
        (0, None, (10, 0), 240, None, "Timeout", 241),
    ],
)
def test_020_r4_oss_launcher_exit_grace(
    tmp_path, monkeypatch, bridge_slot, bridge_exit, oss_exit, wall_timeout, stop_at, expected, killed_at,
):
    s = spec()
    if bridge_slot == 1:
        s.players.reverse()
    s.wall_timeout_s = wall_timeout
    now = 0
    killed = []
    reaped = []

    def sleep(seconds):
        nonlocal now
        now += seconds

    class Child:
        def __init__(self, slot):
            self.slot = slot
            self.returncode = None

        def poll(self):
            exit_info = bridge_exit if self.slot == bridge_slot else oss_exit
            if exit_info is not None and now >= exit_info[0]:
                self.returncode = exit_info[1]
            return self.returncode

    platform = SimpleNamespace(
        lan_setup=lambda _: SimpleNamespace(env=[{}, {}]),
        wait_first_ready=lambda *_: True,
        spawn=lambda _cmd, cwd, _env, _log: Child(int(cwd.name[1:])),
        reap=lambda child: reaped.append(child.slot),
        kill_tree=lambda child: killed.append((child.slot, now)),
        release=lambda _: None,
    )
    monkeypatch.setattr(game, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(game, "POLL_S", 1)
    monkeypatch.setattr(game, "module_for", lambda *_: (tmp_path / "bot", None))
    result = game.run(cfg(tmp_path), platform, s, lambda: stop_at is not None and now >= stop_at)
    assert result.outcome == expected
    if killed_at is None:
        assert sorted(reaped) == [0, 1]
        assert killed == []
    else:
        survivor = bridge_slot if bridge_exit is None else 1 - bridge_slot
        assert reaped == [1 - survivor] and killed == [(survivor, killed_at)]
    if expected == "Aborted":
        exit_codes = [
            exit_info[1] if exit_info is not None else None
            for exit_info in (bridge_exit, oss_exit)
        ]
        if bridge_slot == 1:
            exit_codes.reverse()
        assert result.exit_codes == exit_codes
        if 1 in exit_codes:
            assert f"launcher exit codes {exit_codes}" in result.reason
        else:
            assert "did not exit within 180 s" in result.reason


def test_020_r8_port_pool():
    pool = PortPool(17000, 2)
    assert pool.acquire(lambda _: False) == 17000 and pool.acquire(lambda _: False) == 17002
    with pytest.raises(PlatformError):
        pool.acquire(lambda _: False)
    pool.release(17000)
    assert pool.acquire(lambda _: False) == 17000
    pool = PortPool(17000, 2)
    assert pool.acquire(lambda p: p == 17001) == 17002
    with pytest.raises(PlatformError):
        pool.acquire(lambda p: p == 17001)
    with pytest.raises(PlatformError):
        PortPool(65535, 1)


class FakeGames:
    def __init__(self):
        self.release = threading.Event()
        self.outcome = "Finished"
        self.seen = []

    def __call__(self, cfg_, platform, s, stop):
        self.seen.append(s.game_id)
        while not self.release.is_set():
            if stop():
                return game.Result(s.game_id, "Stopped")
            time.sleep(0.01)
        return game.Result(s.game_id, self.outcome, "boom" if self.outcome == "Aborted" else "", [0, 0], 1, b"REP" if s.save_replay else None)


def test_020_r4_capacity_and_quarantine(tmp_path):
    fake = FakeGames()
    fake.release.set()
    h = server.Host(cfg(tmp_path, max_games=1), None, fake)
    s = spec()
    assert h.try_start(s) is None
    assert h.try_start(spec(game_id=4)) == "host at capacity"
    fake.outcome = "Aborted"
    h.finish(s, "Aborted")
    for _ in range(2):
        assert h.try_start(s) is None
        h.play(s)
    assert h.try_start(spec(game_id=9)).startswith(QUARANTINED)
    assert h.status()["quarantined"] == [game.config_key(s)]


@pytest.mark.parametrize("broken", ["reply", "thread"])
def test_020_r4_failed_start_frees_the_slot(tmp_path, monkeypatch, broken):
    fake = FakeGames()
    h = server.Host(cfg(tmp_path, max_games=1), None, fake)
    s = spec()
    h.aborts[game.config_key(s)] = 2
    a, b = socket.socketpair()
    with a, b:
        conn = server.Connection(h, a)

        def fail(*_):
            raise OSError("peer is gone") if broken == "reply" else RuntimeError("can't start new thread")

        if broken == "reply":
            monkeypatch.setattr(conn, "send", fail)
        else:
            monkeypatch.setattr(server.threading.Thread, "start", fail)
        with pytest.raises((OSError, RuntimeError)):
            conn.handle(Message("start_game", {"spec": s.to_json()}))
    assert fake.seen == [] and conn.owned == set()
    assert h.running == 0 and h.status()["running"] == []
    assert h.aborts[game.config_key(s)] == 2
    assert h.try_start(s) is None


def test_020_r4_failed_alert_log_still_frees_the_slot(tmp_path, monkeypatch):
    h = server.Host(cfg(tmp_path, max_games=1), None, FakeGames())
    s = spec()
    h.aborts[game.config_key(s)] = server.QUARANTINE_AFTER - 1
    assert h.try_start(s) is None

    def fail(_):
        raise OSError("no space left")

    monkeypatch.setattr(server, "log", fail)
    with pytest.raises(OSError):
        h.finish(s, "Aborted")
    assert h.running == 0 and h.status() == {"running": [], "quarantined": [game.config_key(s)]}


def test_020_r4_failed_log_write_does_not_stop_the_host(tmp_path, monkeypatch):
    class Full:
        def write(self, _):
            raise OSError("no space left")

    fake = FakeGames()
    fake.release.set()
    h = server.Host(cfg(tmp_path, max_games=1), None, fake)
    s = spec()
    assert h.try_start(s) is None
    monkeypatch.setattr(server.sys, "stderr", Full())
    assert h.play(s).outcome == "Finished" and h.running == 0


def _client(port: int):
    c = socket.create_connection(("127.0.0.1", port), timeout=10)
    r = c.makefile("rb")
    return c, lambda m: c.sendall(control.encode(m)), lambda: control.read_message(r.read)


def test_020_r1_server_start_stop_status_replay(tmp_path):
    fake = FakeGames()
    h = server.Host(cfg(tmp_path, max_games=2, maps_dir=tmp_path), None, fake)
    srv = server.listen("127.0.0.1:0")
    port = srv.getsockname()[1]

    def accept():
        while True:
            try:
                sock, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=server.Connection(h, sock).serve, daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    c, send, recv = _client(port)
    send(Message("hello", {"control_version": 3}))
    assert recv().kind == "rejected"
    c, send, recv = _client(port)
    send(Message("hello", {"control_version": control.CONTROL_VERSION}))
    assert recv().kind == "hello"
    send(Message("list_capabilities"))
    caps = recv()
    assert caps.kind == "capabilities" and caps.body["max_concurrent_games"] == 2 and caps.body["maps"] == []
    send(Message("start_game", {"spec": spec(5, save=True, game_id=11).to_json()}))
    assert recv().body == {"game_id": 11}
    send(Message("start_game", {"spec": spec(game_id=12).to_json()}))
    assert recv().kind == "started"
    send(Message("start_game", {"spec": spec(game_id=13).to_json()}))
    rej = recv()
    assert rej.kind == "rejected" and rej.body["reason"] == "host at capacity"
    send(Message("start_game", {"spec": {"bad": 1}}))
    assert recv().kind == "rejected"
    send(Message("status"))
    assert recv().body["running"] == [11, 12]
    send(Message("stop_game", {"game_id": 12}))
    m = recv()
    assert m.kind == "finished" and m.body["game_id"] == 12 and m.body["outcome"] == "Stopped"
    fake.release.set()
    m = recv()
    assert m.kind == "finished" and m.body["game_id"] == 11 and m.body["outcome"] == "Finished" and m.blob == b"REP"
    send(Message("no_such_op", {}))
    assert recv().kind == "unsupported"
    fake.release.clear()
    send(Message("start_game", {"spec": spec(game_id=14).to_json()}))
    assert recv().kind == "started"
    c.shutdown(socket.SHUT_RDWR)
    c.close()
    assert _wait(lambda: h.status()["running"] == [], 10)
    assert 14 in fake.seen
    srv.close()


CHILD = ("import subprocess, sys, time; g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
         "open(sys.argv[1], 'w').write(str(g.pid)); time.sleep(120)")


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
    except OSError:
        return False


def _wait(cond, timeout=20.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.1)
    return False


def test_020_r8_kill_tree_kills_grandchildren(tmp_path):
    plat = native(17_000, 1)
    with open(tmp_path / "log", "wb") as f:
        mark = tmp_path / "grand"
        p = plat.spawn([sys.executable, "-c", CHILD, str(mark)], tmp_path, dict(os.environ), f)
        try:
            other = plat.spawn([sys.executable, "-c", "import time; time.sleep(120)"], tmp_path, dict(os.environ), f)
            try:
                assert _wait(lambda: mark.exists() and mark.read_text().strip() != "")
                grand = int(mark.read_text())
                assert _alive(grand)
                plat.kill_tree(p)
                assert _wait(lambda: not _alive(grand))
                assert other.poll() is None
            finally:
                plat.kill_tree(other)
        finally:
            if p.poll() is None:
                plat.kill_tree(p)


HOSTD = """
import os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from uranium.hostd.platform import native
plat = native(17000, 1)
with open(Path(sys.argv[1]) / "log", "wb") as f:
    p = plat.spawn([sys.executable, "-c", "import time; time.sleep(120)"], sys.argv[1], dict(os.environ), f)
print(p.pid, flush=True)
time.sleep(120)
"""


def test_020_ac3_killed_hostd_leaves_no_orphans(tmp_path):
    h = subprocess.Popen([sys.executable, "-c", HOSTD, str(tmp_path), str(ROOT / "python")], stdout=subprocess.PIPE, text=True)
    child = int(h.stdout.readline())
    assert _alive(child)
    h.kill()
    h.wait()
    assert _wait(lambda: not _alive(child))
