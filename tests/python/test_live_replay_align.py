import hashlib
import threading

import numpy as np
import pytest

from uranium import env as uenv
from uranium import proto
from uranium import replay as rp
from uranium.replay import cmd as rcmd
from uranium.hostd import game as hgame
from uranium.hostd.config import Config, ConfigError
from uranium.hostd.control import GameSpec, PlayerSpec
from uranium.hostd.platform import native
from uranium.shard import relabel as rl
from uranium.shard.build import PlayConfig, slot_of

MAX_FRAMES = 2400
LIVE_ONLY = (proto.EV_CMD_FAILED, proto.EV_UNIT_REJECTED)


class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.pol: dict = {}
        self.msgs: dict = {}
        self.acts: dict = {}
        self.ends: dict = {}

    def start(self, game):
        p = rl.ShadowPolicy("terran_tp")
        p.start(game)
        with self.lock:
            self.pol[game.session] = (game.player_index, p)

    def act(self, batch):
        out = []
        for f in batch:
            idx, p = self.pol[f.game.session]
            a = p.act([f])[0]
            if idx == 0:
                self.msgs[f.frame] = f.msg
                self.acts[f.frame] = a
            out.append(a)
        return out

    def end(self, game, result):
        idx, p = self.pol[game.session]
        if idx == 0:
            self.ends[idx] = result
        return p.end(game, result)


class Shadow(rl.ShadowPolicy):
    def __init__(self):
        super().__init__("terran_tp")
        self.msgs: dict = {}
        self.result = None

    def end(self, game, result):
        self.result = result
        return super().end(game, result)

    def act(self, batch):
        for f in batch:
            self.msgs[f.frame] = f.msg
        return super().act(batch)


def without_live_only(msg: bytes) -> tuple:
    _, body, arr = proto.decode(msg)
    ev = arr["events"]
    keep = ev[~np.isin(ev["kind"], LIVE_ONLY)]
    parts = [body[k].tobytes() for k in body.dtype.names if k not in ("header", "units", "events", "effects", "visibility", "explored", "creep",
                                                                         "killed_counts", "dead_counts")]
    return tuple(parts) + tuple(np.ascontiguousarray(arr[k]).tobytes() for k in arr if k != "events") + (keep.tobytes(),)


def live_game(tmp_path, hcfg: Config) -> tuple[Recorder, bytes]:
    from uranium.agent import server as sv

    rec = Recorder()
    with sv.Server() as server:
        addr = server.listen("127.0.0.1:0")
        serve = sv.Serve(server, rec)
        ended: list = []
        stop = threading.Event()

        def loop():
            while not stop.is_set() and len(ended) < 2:
                ended.extend(serve.step(200))

        th = threading.Thread(target=loop, daemon=True)
        th.start()
        spec = GameSpec(1, "FightingSpirit", [PlayerSpec("Terran", "bridge", addr), PlayerSpec("Terran", "bridge", addr)], seed=7,
                        max_frames=MAX_FRAMES, save_replay=True, wall_timeout_s=600)
        try:
            r = hgame.run(hcfg, native(hcfg.port_base, 1), spec, lambda: False)
            th.join(30)
        finally:
            stop.set()
            th.join()
    assert r.outcome == "Finished", r.reason
    assert r.replay is not None and rec.msgs
    return rec, r.replay


@pytest.mark.cpp
@pytest.mark.host_env
def test_live_obs_equals_replay_obs_011_r24_048_r1(tmp_path):
    uenv.load()
    try:
        hcfg = Config.from_env(log=lambda *_: None)
        pcfg = PlayConfig.from_env()
    except (ConfigError, rl.ShardError) as e:
        pytest.skip(f"no game host environment: {e}")
    hcfg.work_dir = tmp_path / "hostd"
    hcfg.replay_dir = None
    rec, rep_bytes = live_game(tmp_path, hcfg)

    rep = rp.parse(rep_bytes)
    players = [p for p, _ in rep.active_players()]
    me = next(p for p in players if p.name.rstrip(b"\0").endswith(b"p0"))
    enemy = next(p for p in players if p is not me)
    rf = tmp_path / "game.rep"
    rf.write_bytes(rep.to_legacy_file())
    sh = Shadow()
    rl.shadow_play(rf, slot_of(rep, me.id), slot_of(rep, enemy.id), rep.header.frames, tmp_path / "shadow", pcfg, sh,
                   hashlib.sha256(rep.map).hexdigest())

    assert min(rec.msgs) == 1 and min(sh.msgs) == 1
    assert set(rec.msgs) == set(sh.msgs)
    _, live_end, _ = proto.decode(rec.ends[0].end)
    _, shadow_end, _ = proto.decode(sh.result.end)
    assert int(shadow_end["frame"]) == int(live_end["frame"])
    shadow_acts = {d.frame: d.act for d in sh.decisions}
    same = 0
    for frame, lm in rec.msgs.items():
        sm = sh.msgs[frame]
        same += sm == lm
        assert without_live_only(sm) == without_live_only(lm), frame
        assert shadow_acts[frame] == rec.acts[frame], frame
    assert same > 0

    decisions = []
    for frame in sorted(rec.acts):
        _, _, fa = proto.decode(rec.msgs[frame])
        decisions.append(rl.Decision(frame, rec.acts[frame], fa["units"].copy()))
    sent = {d.frame for d in decisions if rl.act_to_replay(d.act, d.units, sh.me)}
    recorded = {c.frame for c in rep.cmds() if c.player == me.id and c.op not in (rcmd.LEAVE_GAME, rcmd.CHAT)}
    assert sent and recorded
    assert recorded <= {f + rl.RECORD_DELAY for f in sent}
    assert len(recorded) >= 0.9 * len(sent)
    assert not recorded <= {f + rl.RECORD_DELAY - 1 for f in sent}

    off = Shadow()
    rl.shadow_play(rf, slot_of(rep, me.id), slot_of(rep, enemy.id), rep.header.frames, tmp_path / "shadow_off", pcfg, off,
                   hashlib.sha256(rep.map).hexdigest(), shift=rl.SHIFT - 1)
    common = sorted(set(rec.msgs) & set(off.msgs))
    assert common and sum(without_live_only(off.msgs[f]) != without_live_only(rec.msgs[f]) for f in common) > len(common) // 2
