import tomllib

from uranium.hostd.config import max_games
from uranium.runner import calibrate as C


def step(games, p99, aborted=0):
    return C.Step(games, 4, aborted, p99, p99, 0.0, 0.0)


def test_020_r10_recommend_largest_passing_prefix():
    assert C.recommend([step(1, 120), step(2, 200), step(3, 290), step(4, 900)]) == 3
    assert C.recommend([step(1, 120), step(2, 400), step(3, 200)]) == 1
    assert C.recommend([step(1, 120), step(2, 150, 1)]) == 1
    assert C.recommend([step(1, 500)]) == 1
    assert C.recommend([]) == 1


def test_020_r10_step_plan_fills_every_slot_twice():
    from uranium.runner.plan import parse_plan

    for n in range(1, 8):
        p = parse_plan(tomllib.loads(C.step_plan(n, 8000)))
        assert p.games() == 2 * n and p.max_frames == 8000
        assert all(m.p0.kind == "t0" and m.p1.kind == "t0" for m in p.matchups)


def test_020_r10_summarize_median_of_session_p99():
    s = lambda p, slot: {"slot": slot, "end_frame": 1000, "stats": {"serialize_us_p99": p, "game_frames": 1000.0, "game_time_ms": 500.0}}
    st = C.summarize(2, [s(100.0, 0), s(400.0, 1), s(200.0, 0)], [{"outcome": "Finished"}, {"outcome": "Aborted"}], 1.0)
    assert st.serialize_p99_median_us == 200.0 and st.serialize_p99_max_us == 400.0
    assert st.aborted == 1 and st.throughput_fps == 2000.0 and st.engine_fps_p50 == 2000.0


def test_020_ac5_calibration_file_read_by_hostd(tmp_path):
    (tmp_path / "hostd_calibration.toml").write_text(C.calibration_toml(3, 8, 8000, [step(1, 100), step(4, float("nan"))]), encoding="utf-8")
    assert max_games(None, tmp_path, 8, log=lambda m: None) == (3, "calibration")
    assert max_games("2", tmp_path, 8, log=lambda m: None) == (2, "env")


def test_020_r10_finished_step_is_reused(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(C, "spawn_hostd", lambda *a: calls.append(a))
    d = tmp_path / "n1"
    d.mkdir()
    (d / "step.json").write_text('{"games": 1, "sessions": 2, "aborted": 0, "serialize_p99_median_us": 90.0, "serialize_p99_max_us": 95.0, '
                                 '"engine_fps_p50": 1.0, "throughput_fps": 1.0}', encoding="utf-8")
    assert C.run_step(1, 8000, d).serialize_p99_median_us == 90.0 and calls == []


def test_020_r10_cut_step_starts_over(tmp_path, monkeypatch):
    seen = []
    d = tmp_path / "n2"
    (d / "out").mkdir(parents=True)
    (d / "out" / "games.jsonl").write_text('{"game_id": 1, "outcome": "Finished"}\n', encoding="utf-8")
    monkeypatch.setattr(C, "spawn_hostd", lambda *a: None)
    monkeypatch.setattr(C, "stop_hostd", lambda c: None)

    def plan(pf, out, hosts, agent, install_signals):
        seen.append(out.exists())
        out.mkdir()
        (out / "games.jsonl").write_text('{"game_id": 1, "outcome": "Aborted"}\n{"game_id": 1, "outcome": "Finished"}\n', encoding="utf-8")
        return 0

    monkeypatch.setattr(C.run, "run_plan", plan)
    s = C.run_step(2, 3000, d)
    assert seen == [False] and s.aborted == 1 and (d / "step.json").is_file()
