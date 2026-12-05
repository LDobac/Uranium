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
    assert (res["result"], res["result_source"], res["end_reason"]) == (1, "bridge", "natural")
    assert why == ["leaver ahead before leaving (200 vs 40)"]


def test_leave_loses_and_end_reasons_040_r8():
    res, why = judge(_rep(1000), {"winner": -1, "game_end_frame": 1000}, 0, 1, 0, 1, {}, (1, 500), Coverage(), None, None)
    assert (res["result"], res["result_source"], res["end_reason"], why) == (1, "leave", "surrender", [])
    res, why = judge(_rep(1000), {"winner": -1, "game_end_frame": 990}, 0, 1, 0, 1, {}, None, Coverage(), None, None)
    assert (res["result"], res["end_reason"]) == (0, "unknown") and why == ["ended at 990 before recorded frame 1000"]
