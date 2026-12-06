import json
import struct

import pytest

from uranium.replay import container, header
from uranium.shard import build as B
from uranium.shard import teacher as T

TP = '{ kind = "t0", race = "terran", build = "terran_tp" }'
REACT = '{ kind = "t0", race = "terran", build = "terran_react" }'
IRON = '{ kind = "oss", name = "iron", race = "terran" }'
RACE = {"Terran": header.RACE_TERRAN, "Zerg": header.RACE_ZERG, "Protoss": header.RACE_PROTOSS}


def _rep(players, frames=2000):
    h = bytearray(container.HEADER_SIZE)
    h[1:5] = struct.pack("<I", frames)
    h[0x34:0x38] = struct.pack("<HH", 128, 128)
    for i, (name, race) in enumerate(players):
        o = 0xA1 + 36 * i
        struct.pack_into("<H", h, o, i)
        h[o + 4] = i
        h[o + 8] = header.KIND_HUMAN
        h[o + 9] = race
        h[o + 11:o + 11 + len(name)] = name
    return container.write_legacy(bytes(h), b"", b"MAP")


def _run(root, rel, p0, max_frames, games, reps, extra=""):
    d = root / rel
    (d / "replays").mkdir(parents=True)
    (d / "plan.toml").write_text(f'name = "x"\nmax_frames = {max_frames}\n[[matchup]]\np0 = {p0}\np1 = {{ kind = "t0" }}\n', encoding="utf-8")
    (d / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games) + extra, encoding="utf-8")
    for gid, data in reps.items():
        (d / "replays" / f"g{gid}.rep").write_bytes(data)


def _g(gid, races=("Terran", "Protoss"), outcome="Finished"):
    return {"game_id": gid, "races": list(races), "outcome": outcome}


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "shared"
    raw = "datasets/replays/raw"
    tp = (b"p0-T0-terran-terran_tp", RACE["Terran"])
    _run(r, f"{raw}/botgen/tp/run", TP, 14400,
         [_g(1), _g(2, outcome="Aborted"), _g(2), _g(3, ("Terran", "Zerg")), _g(4, ("Terran", "Terran")), _g(5), _g(7)],
         {1: _rep([(b"p1-T0-protoss", RACE["Protoss"]), tp]), 2: _rep([tp, (b"p1-x", RACE["Protoss"])], 900),
          3: _rep([tp, (b"p1-z", RACE["Zerg"])]), 4: _rep([tp, (b"p1-t", RACE["Protoss"])]),
          5: _rep([(b"p0-T0-terran-other", RACE["Terran"]), (b"p1-p", RACE["Protoss"])]), 6: _rep([tp, (b"p1-p", RACE["Protoss"])])})
    _run(r, f"{raw}/botgen/tp_copy/run", TP, 14400, [_g(1)], {1: _rep([(b"p1-T0-protoss", RACE["Protoss"]), tp])})
    _run(r, f"{raw}/botgen/react/run", REACT, 14400, [_g(1, ("Terran", "Zerg"))],
         {1: _rep([(b"p0-T0-terran-terran_reac", RACE["Terran"]), (b"p1-T0-zerg", RACE["Zerg"])], 9000)})
    iron = (b"p0-iron", RACE["Terran"])
    _run(r, f"{raw}/iron/d/a/run", IRON, 86400,
         [_g(1, ("Terran", "Zerg")), _g(2, ("Terran", "Zerg")), _g(3, outcome="Aborted"), _g(4, outcome="Rejected"),
          _g(5, outcome="Finished"), _g(6, ("Terran", "Terran"))],
         {1: _rep([(b"p1-zzz", RACE["Zerg"]), iron], 7000), 2: _rep([iron, (b"p1-zzz", RACE["Zerg"])], 86401),
          3: _rep([iron, (b"p1-a", RACE["Protoss"])]), 6: _rep([iron, (b"p1-t", RACE["Terran"])], 100)},
         extra='{"game_id": 9, "outc')
    (r / raw / "botgen" / "g1-s60001-p0.rep").write_bytes(_rep([(b"bwapi", 0), (b"bwapi", 1)]))
    return r


def _items(work):
    return [json.loads(ln) for ln in (work / T.DECISIONS).read_text(encoding="utf-8").splitlines()]


def test_teacher_list_rules_047_r1_r6_040_botgen(root, tmp_path):
    out, work = tmp_path / "list.tsv", tmp_path / "w"
    s = T.build_list(root, out, work, {})
    rows = [B.Row.parse(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
    got = {(r.src, r.rel.split("/")[4], r.rel.rsplit("/", 1)[1], r.player_id, r.time_limit, r.teacher) for r in rows}
    assert got == {("botgen", "react", "g1.rep", 0, 14400, "terran_react"), ("botgen", "tp", "g1.rep", 1, 14400, "terran_tp"),
                   ("botgen", "tp", "g2.rep", 0, 14400, "terran_tp"), ("iron", "d", "g1.rep", 1, 86400, ""),
                   ("iron", "d", "g6.rep", 0, 86400, "")}
    assert all(r.recorded_winner_id is None and r.plan.endswith("/plan.toml") and r.trunk == "" for r in rows)
    why = {(x["src"], (x["run"] or "").split("/")[4] if x["run"] else None, x["game_id"]): x["why"] for x in _items(work) if not x["keep"]}
    assert "Zerg" in why[("botgen", "tp", 3)]
    assert "lobby races differ" in why[("botgen", "tp", 4)]
    assert "not the 022 teacher" in why[("botgen", "tp", 5)]
    assert why[("botgen", "tp", 6)].startswith("no games.jsonl line")
    assert why[("botgen", "tp", 7)] == "no replay file"
    assert why[("botgen", "tp_copy", 1)].startswith("same replay sha256")
    assert "047-R6 ③" in why[("iron", "d", 2)]
    assert "Aborted" in why[("iron", "d", 3)] and "Rejected" in why[("iron", "d", 4)]
    assert why[("iron", "d", 5)] == "no replay file"
    assert ("iron", "d", 9) not in why
    assert "teacher is not identified" in why[("botgen", None, None)]
    assert s["botgen"]["kept"] == 3 and s["iron"]["kept"] == 2


def test_teacher_list_skip_and_unknown_run(root, tmp_path):
    run = "datasets/replays/raw/botgen/tp/run"
    T.build_list(root, tmp_path / "l.tsv", tmp_path / "w", {run: "user decision"})
    items = [x for x in _items(tmp_path / "w") if x["run"] == run]
    assert items and all(not x["keep"] and x["why"] == "run left out: user decision" for x in items)
    with pytest.raises(T.TeacherListError):
        T.build_list(root, tmp_path / "l2.tsv", tmp_path / "w2", {"datasets/replays/raw/botgen/none": "x"})


def test_teacher_list_react_without_line_stops(root, tmp_path):
    p = root / "datasets/replays/raw/botgen/react/run/replays/g2.rep"
    p.write_bytes(_rep([(b"p0-T0-terran-terran_reac", RACE["Terran"]), (b"p1-z", RACE["Zerg"])]))
    with pytest.raises(T.TeacherListError):
        T.build_list(root, tmp_path / "l.tsv", tmp_path / "w", {})


def test_teacher_list_resume_same_output(root, tmp_path):
    full_out, full_work = tmp_path / "full.tsv", tmp_path / "full"
    T.build_list(root, full_out, full_work, {})
    out, work = tmp_path / "part.tsv", tmp_path / "part"
    assert T.build_list(root, out, work, {}, limit=4) is None
    assert not out.exists()
    lines = (work / T.SCAN).read_bytes()
    (work / T.SCAN).write_bytes(lines + b'{"rel": "cut')
    assert T.build_list(root, out, work, {}, limit=3) is None
    T.build_list(root, out, work, {})
    assert out.read_bytes() == full_out.read_bytes()
    assert (work / T.DECISIONS).read_bytes() == (full_work / T.DECISIONS).read_bytes()
    assert (work / T.SUMMARY).read_bytes() == (full_work / T.SUMMARY).read_bytes()


def test_teacher_list_environment_error_stops_and_rereads(root, tmp_path, monkeypatch):
    from uranium import cpp

    bad = root / "datasets/replays/raw/iron/d/a/run/replays/g7.rep"
    bad.write_bytes(b"\0" * 10)
    work = tmp_path / "w"

    def missing():
        raise cpp.NativeError("C++ library not found")

    monkeypatch.setattr(cpp, "load", missing)
    with pytest.raises(T.TeacherListError, match="environment"):
        T.build_list(root, tmp_path / "l.tsv", work, {})
    assert not (tmp_path / "l.tsv").exists()
    assert all(json.loads(ln)["rel"] != bad.relative_to(root).as_posix() for ln in (work / T.SCAN).read_text(encoding="utf-8").splitlines())
    monkeypatch.setattr(cpp, "load", lambda: None)
    T.build_list(root, tmp_path / "l.tsv", work, {})
    why = {x["rel"]: x["why"] for x in _items(work) if x["rel"]}
    assert why[bad.relative_to(root).as_posix()] == "no games.jsonl line (047-R6 ④)"
    scans = T.read_scan(work / T.SCAN)
    assert "error" in scans[bad.relative_to(root).as_posix()]


def test_teacher_list_frames_at_limit_kept_and_iron_name(root, tmp_path):
    run = root / "datasets/replays/raw/iron/d/a/run"
    (run / "replays" / "g5.rep").write_bytes(_rep([(b"p0-iron", RACE["Terran"]), (b"p1-x", RACE["Protoss"])], 86400))
    (run / "replays" / "g10.rep").write_bytes(_rep([(b"p0-ironx", RACE["Terran"]), (b"p1-x", RACE["Protoss"])]))
    g = run / "games.jsonl"
    g.write_text(g.read_text(encoding="utf-8").replace('{"game_id": 9, "outc', json.dumps(_g(10)) + "\n"), encoding="utf-8")
    T.build_list(root, tmp_path / "l.tsv", tmp_path / "w", {})
    why = {x["game_id"]: x for x in _items(tmp_path / "w") if x["src"] == "iron"}
    assert why[5]["keep"]
    assert not why[10]["keep"] and "p0-iron" in why[10]["why"]


def test_teacher_list_missing_max_frames_stops(root, tmp_path):
    p = root / "datasets/replays/raw/iron/d/a/run/plan.toml"
    p.write_text(p.read_text(encoding="utf-8").replace("max_frames = 86400\n", ""), encoding="utf-8")
    with pytest.raises(T.TeacherListError, match="max_frames"):
        T.build_list(root, tmp_path / "l.tsv", tmp_path / "w", {})


@pytest.mark.parametrize("extra", ['{"game_id": 9, "outc', json.dumps(_g(1, ("Terran", "Terran"))) + "\n", '{"outcome": "Finished"}\n'])
def test_teacher_list_botgen_lines_strict(root, tmp_path, extra):
    with open(root / "datasets/replays/raw/botgen/tp/run/games.jsonl", "a", encoding="utf-8") as f:
        f.write(extra)
    with pytest.raises(T.TeacherListError):
        T.build_list(root, tmp_path / "l.tsv", tmp_path / "w", {})


def test_teacher_list_jobs_same_output(root, tmp_path):
    T.build_list(root, tmp_path / "a.tsv", tmp_path / "a", {})
    T.build_list(root, tmp_path / "b.tsv", tmp_path / "b", {}, jobs=2)
    assert (tmp_path / "a.tsv").read_bytes() == (tmp_path / "b.tsv").read_bytes()
    assert (tmp_path / "a" / T.DECISIONS).read_bytes() == (tmp_path / "b" / T.DECISIONS).read_bytes()


def test_teacher_list_bc_exclude_column_040_r30(root, tmp_path):
    run = "datasets/replays/raw/botgen/tp/run"
    s = T.build_list(root, tmp_path / "l.tsv", tmp_path / "w", {}, bc_exclude={run: "teacher_v1_below_022_ac3"})
    rows = [B.Row.parse(ln) for ln in (tmp_path / "l.tsv").read_text(encoding="utf-8").splitlines()]
    assert {r.rel.split("/")[4]: r.bc_excluded for r in rows if r.rel.startswith(run)} == {"tp": "teacher_v1_below_022_ac3"}
    assert sum(r.bc_excluded != "" for r in rows) == 2 and s[f"botgen:{run}"]["bc_excluded"] == 2
    for bad in ({"datasets/replays/raw/botgen/none": "x"}, {run: "two words"}, {run: ""}):
        with pytest.raises(T.TeacherListError):
            T.build_list(root, tmp_path / "l2.tsv", tmp_path / "w2", {}, bc_exclude=bad)


def test_teacher_list_include_run_mixed_builds_dp8(root, tmp_path):
    d = root / "archive/t1c/out/run"
    (d / "replays").mkdir(parents=True)
    (d / "plan.toml").write_text(f'name = "x"\nmax_frames = 86400\n[[matchup]]\np0 = {REACT}\np1 = {{ kind = "oss" }}\n'
                                 f'[[matchup]]\np0 = {TP}\np1 = {{ kind = "oss" }}\n', encoding="utf-8")
    lines = [{"game_id": 1, "matchup": 0, "races": ["Terran", "Zerg"], "outcome": "Finished"},
             {"game_id": 2, "matchup": 1, "races": ["Terran", "Protoss"], "outcome": "Finished"},
             {"game_id": 3, "matchup": 1, "races": ["Terran", "Protoss"], "outcome": "Aborted"},
             {"game_id": 4, "matchup": 1, "races": ["Terran", "Protoss"], "outcome": "Timeout"}]
    (d / "games.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    react, tp = (b"p0-T0-terran-terran_reac", RACE["Terran"]), (b"p0-T0-terran-terran_tp", RACE["Terran"])
    (d / "replays/g1.rep").write_bytes(_rep([react, (b"p1-z", RACE["Zerg"])], 3000))
    (d / "replays/g2.rep").write_bytes(_rep([tp, (b"p1-p", RACE["Protoss"])], 3001))
    (d / "replays/g3.rep").write_bytes(_rep([tp, (b"p1-p", RACE["Protoss"])], 3002))
    run = "archive/t1c/out/run"
    T.build_list(root, tmp_path / "l.tsv", tmp_path / "w", {}, include=[("botgen", run)])
    items = {x["game_id"]: x for x in _items(tmp_path / "w") if x["run"] == run}
    assert items[1]["keep"] and items[1]["teacher"] == "terran_react" and items[1]["src"] == "botgen"
    assert items[2]["keep"] and items[2]["teacher"] == "terran_tp"
    assert items[3]["why"].startswith("outcome Aborted is not Finished") and items[4]["why"].startswith("outcome Timeout")
    rows = [B.Row.parse(ln) for ln in (tmp_path / "l.tsv").read_text(encoding="utf-8").splitlines()]
    assert {(r.rel, r.teacher) for r in rows if r.rel.startswith(run)} == {
        (f"{run}/replays/g1.rep", "terran_react"), (f"{run}/replays/g2.rep", "terran_tp")}
    T.build_list(root, tmp_path / "base.tsv", tmp_path / "b", {})
    assert set((tmp_path / "base.tsv").read_text(encoding="utf-8").splitlines()) < set((tmp_path / "l.tsv").read_text(encoding="utf-8").splitlines())
    with pytest.raises(T.TeacherListError):
        T.build_list(root, tmp_path / "x.tsv", tmp_path / "x", {}, include=[("botgen", "datasets/replays/raw/botgen/tp/run")])
    with pytest.raises(T.TeacherListError):
        T.build_list(root, tmp_path / "y.tsv", tmp_path / "y", {}, include=[("dagger", run)])
    lines[0].pop("matchup")
    (d / "games.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    with pytest.raises(T.TeacherListError, match="matchup index"):
        T.build_list(root, tmp_path / "z.tsv", tmp_path / "z", {}, include=[("botgen", run)])


def test_teacher_list_include_run_resume(root, tmp_path):
    d = root / "archive/c/run"
    (d / "replays").mkdir(parents=True)
    (d / "plan.toml").write_text(f'name = "x"\nmax_frames = 86400\n[[matchup]]\np0 = {IRON}\np1 = {{ kind = "oss" }}\n', encoding="utf-8")
    (d / "games.jsonl").write_text("".join(json.dumps(_g(i, ("Terran", "Zerg"))) + "\n" for i in (1, 2)), encoding="utf-8")
    for i in (1, 2):
        (d / f"replays/g{i}.rep").write_bytes(_rep([(b"p0-iron", RACE["Terran"]), (b"p1-z", RACE["Zerg"])], 4000 + i))
    inc = [("iron", "archive/c/run")]
    T.build_list(root, tmp_path / "full.tsv", tmp_path / "full", {}, include=inc)
    assert T.build_list(root, tmp_path / "part.tsv", tmp_path / "part", {}, limit=2, include=inc) is None
    T.build_list(root, tmp_path / "part.tsv", tmp_path / "part", {}, include=inc)
    assert (tmp_path / "part.tsv").read_bytes() == (tmp_path / "full.tsv").read_bytes()
    assert (tmp_path / "part" / T.DECISIONS).read_bytes() == (tmp_path / "full" / T.DECISIONS).read_bytes()
