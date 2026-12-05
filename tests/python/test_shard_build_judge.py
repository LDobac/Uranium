from types import SimpleNamespace

from uranium.replay.select import Coverage
from uranium.shard.build import judge


def _rep(frames):
    return SimpleNamespace(header=SimpleNamespace(frames=frames))


def test_time_limit_drops_leave_and_winner_040_ac8():
    units = {9: (None, 200, 40)}
    r = {"winner": 0, "game_end_frame": 14400}
    res, why = judge(_rep(14400), r, 0, 1, 0, 1, units, (0, 10), Coverage(), 14400, None)
    assert (res["result"], res["result_source"], res["end_reason"], why) == (0, "none", "time_limit", [])
    res, why = judge(_rep(14399), {**r, "game_end_frame": 14399}, 0, 1, 0, 1, units, (0, 10), Coverage(), 14400, None)
    assert (res["result"], res["result_source"], res["end_reason"]) == (1, "bridge", "surrender")
    res, _ = judge(_rep(9000), {"winner": 0, "game_end_frame": 9000}, 0, 1, 0, 1, {}, None, Coverage(), 14400, None)
    assert (res["result"], res["end_reason"], res["time_limit"]) == (1, "natural", 14400)
    assert why == ["leaver ahead before leaving (200 vs 40)"]


def test_leave_loses_and_end_reasons_040_r8():
    res, why = judge(_rep(1000), {"winner": -1, "game_end_frame": 1000}, 0, 1, 0, 1, {}, (1, 500), Coverage(), None, None)
    assert (res["result"], res["result_source"], res["end_reason"], why) == (1, "leave", "surrender", [])
    res, why = judge(_rep(1000), {"winner": -1, "game_end_frame": 990}, 0, 1, 0, 1, {}, None, Coverage(), None, None)
    assert (res["result"], res["end_reason"]) == (0, "unknown") and why == ["ended at 990 before recorded frame 1000"]


def _c(frame, op, data):
    from uranium.replay.cmd import Cmd

    return Cmd(frame, 0, op, bytes(data))


def _spam_frame(frame, n):
    out = []
    for t in range(n):
        out.append(_c(frame, 0x09, [1, 10 + t, 0]))
        out.append(_c(frame, 0x14, [64, 0, 64, 0, 0, 0, 0xE4, 0, 0]))
    return out


def test_automation_definition_a_040_ac13():
    from uranium.shard.build import BOT_SOURCES, HUMAN_SOURCES, _is, automation_frames, single_select_ratio

    two = _spam_frame(10, 13) + _spam_frame(20, 13) + _spam_frame(30, 12)
    three = _spam_frame(10, 13) + _spam_frame(20, 13) + _spam_frame(30, 13)
    assert automation_frames(two) == 2 and automation_frames(three) == 3
    assert automation_frames(_spam_frame(5, 13)[:-2] + [_c(5, 0x14, [96, 0, 64, 0, 0, 0, 0xE4, 0, 0])]) == 0
    assert single_select_ratio(three) == 1.0
    assert single_select_ratio([_c(1, 0x09, [2, 1, 0, 2, 0]), _c(1, 0x14, [0] * 9)]) == 0.0
    assert all(_is(s, BOT_SOURCES) for s in ("bot", "botgen", "dagger_m2b", "distill", "iron", "branch", "probe", "self_m2b"))
    assert all(_is(s, HUMAN_SOURCES) and not _is(s, BOT_SOURCES) for s in ("stardata", "scr_ladder", "user", "personal"))
