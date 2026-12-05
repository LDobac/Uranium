import numpy as np

from uranium import proto
from uranium.agent.policies import Collapse, ConcedeRule, PolicySpec, Router, act_msg
from uranium.agent.server import Frame, Game


def raw(frame: int, supply: int) -> bytes:
    body = np.zeros(1, proto.RAW_FRAME)
    body[0]["frame"], body[0]["width_tiles"], body[0]["height_tiles"] = frame, 64, 64
    body[0]["self_state"]["supply_used"] = supply
    return proto.encode(proto.MSG_RAW_FRAME, body, {})


class Echo:
    def start(self, g):
        pass

    def act(self, batch):
        return [act_msg(8) for _ in batch]

    def end(self, g, r):
        return {"policy": "echo"}


def surrendered(m: bytes) -> bool:
    _, body, a = proto.decode(m)
    return bool(body["surrender"]) and len(a["cmds"]) == 0


def test_042_r14_collapse_rule():
    c = Collapse(ConcedeRule())
    f0 = 180 * 24
    assert not c.step(f0 - 24, 0)
    assert not c.step(f0, 8)
    assert not c.step(f0 + 120 * 24 - 1, 8)
    assert not c.step(f0 + 120 * 24, 9)
    assert not c.step(f0 + 121 * 24, 8)
    assert c.step(f0 + 241 * 24, 2)


def test_020_r18_router_surrenders_model_session_once_per_game():
    r = Router({"t0": Echo(), "model": Echo()})
    games = []
    for s, (kind, surrender) in enumerate([("model", True), ("model", True), ("t0", True)]):
        g = Game(session=s, game_id=5 if s < 2 else 6, slot=s % 2, mode=0, info=b"", player_index=s % 2)
        r.route(g.game_id, g.player_index, PolicySpec(kind=kind, surrender=surrender))
        r.start(g)
        games.append(g)
    hold = 180 * 24
    out = r.act([Frame(g, hold, raw(hold, 4), None) for g in games])
    assert not any(surrendered(m) for m in out)
    end = hold + 120 * 24
    out = r.act([Frame(g, end, raw(end, 4), None) for g in games])
    assert [surrendered(m) for m in out] == [True, False, False]
    out = r.act([Frame(g, end + 8, raw(end + 8, 4), None) for g in games])
    assert [surrendered(m) for m in out] == [False, False, False], "one surrender, then the policy (as the Rust judge)"
    assert r.end(games[0], None)["conceded"]["frame"] == end
    assert "conceded" not in r.end(games[1], None) and "conceded" not in r.end(games[2], None)


def test_020_r18_runner_turns_concede_on_for_model_only():
    from uranium.runner import plan as P
    from uranium.runner.run import policy_spec

    plan = P.parse_plan({"name": "c", "concede": True, "matchup": [{"map": "fighting_spirit", "games": 1,
                         "p0": {"kind": "model", "checkpoint": "a/ckpt-1"}, "p1": {"kind": "t0", "race": "zerg"}}]})
    job = P.expand(plan, "x:1")[0]
    assert policy_spec(plan.concede, job, 0).surrender and policy_spec(plan.concede, job, 0).kind == "model"
    assert not policy_spec(plan.concede, job, 1).surrender


def test_010_r13_surrender_chat_gg():
    from uranium.agent.policies import surrender_msg

    _, body, a = proto.decode(surrender_msg())
    assert body["surrender"] == 1 and a["surrender_chat"].tobytes() == b"gg"


def test_020_r18_same_game_id_concedes_again_after_the_game_ends():
    r = Router({"model": Echo()})
    end = 180 * 24 + 120 * 24
    for run in range(2):
        gs = []
        for slot in range(2):
            g = Game(session=10 * run + slot, game_id=1, slot=slot, mode=0, info=b"", player_index=slot)
            r.route(1, slot, PolicySpec(kind="model", surrender=True))
            r.start(g)
            gs.append(g)
        r.act([Frame(g, 180 * 24, raw(180 * 24, 4), None) for g in gs])
        out = r.act([Frame(g, end, raw(end, 4), None) for g in gs])
        assert [surrendered(m) for m in out] == [True, False], run
        for g in gs:
            r.end(g, None)
    assert r.games_conceded == set() and r.live == {}


def test_020_r4_router_counts_started_sessions():
    r = Router({"model": Echo()}, require_route=True)
    g = Game(session=1, game_id=9, slot=0, mode=0, info=b"", player_index=0)
    r.route(9, 0, PolicySpec(kind="model"))
    r.start(g)
    try:
        r.start(Game(session=2, game_id=9, slot=1, mode=0, info=b"", player_index=1))
    except RuntimeError:
        pass
    assert r.sessions(9, pop=False) == 1 and r.sessions(9) == 1 and r.sessions(9) == 0
