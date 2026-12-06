import hashlib
import json
import struct

import pytest

from uranium.replay import cmd, container, header
from uranium.shard import build
from uranium.shard.build import Row
from uranium.shard.model_games import ARCHIVE, BC_EXCLUDED, build_list, pending_counts
from uranium.shard.teacher import TeacherListError


def _replay(seed, *, model_slot=0, model_race=header.RACE_TERRAN, width=128, leave=False):
    data = bytearray(container.HEADER_SIZE)
    struct.pack_into("<I", data, 1, 200)
    struct.pack_into("<I", data, 8, seed)
    struct.pack_into("<HH", data, 0x34, width, 128)
    train = []
    for player, slot in enumerate((1, 0)):
        ofs = 0xA1 + 36 * player
        struct.pack_into("<H", data, ofs, player)
        data[ofs + 4] = player
        data[ofs + 8] = header.KIND_HUMAN
        data[ofs + 9] = model_race if slot == model_slot else header.RACE_TERRAN
        name = f"p{slot}-bot".encode()
        data[ofs + 11:ofs + 11 + len(name)] = name
        train.append(cmd.Cmd(20, player, cmd.TRAIN, b"\x01\x00"))
    blocks = [cmd.Block(20, tuple(train))]
    if leave:
        blocks.append(cmd.Block(195, (cmd.Cmd(195, 1, cmd.LEAVE_GAME, b"\x01"),)))
    return container.write_legacy(bytes(data), cmd.encode(blocks), b"map")


def _run(root, folder, name, reps, *, model_slot=0, crashed=(), plan_folder=None):
    run = root / folder
    run.mkdir(parents=True)
    plan = root / (plan_folder or folder) / "plan.toml"
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(f'name = "{name}"\nmax_frames = 14400\n[[matchup]]\np{model_slot} = {{ kind = "model" }}\n'
                    f'p{1 - model_slot} = {{ kind = "t0" }}\n', encoding="utf-8")
    games = run / "games.jsonl"
    games.write_text("".join(json.dumps({"game_id": i, "outcome": "Finished"}) + "\n" for i in sorted(set(reps) | set(crashed))),
                     encoding="utf-8")
    for i, data in reps.items():
        (run / f"g{i}.rep").write_bytes(data)
    if crashed:
        (run / "excluded_opponent_crash.json").write_text(json.dumps({"crash_games": crashed}), encoding="utf-8")
    return folder, plan.relative_to(root).as_posix(), games.relative_to(root).as_posix()


def test_model_games_040_r20_r21_r27_r30_048_r13(tmp_path):
    root = tmp_path / "share"
    raw = "datasets/replays/raw"
    a, b = _replay(1), _replay(1, leave=True)
    _run(root, f"{raw}/dagger_m2/r1", "dagger-r1",
         {1: a, 2: a, 3: _replay(3, model_race=header.RACE_ZERG), 4: _replay(4, width=256)}, crashed=[5])
    _run(root, f"{raw}/dagger_m2b/t2z", "dagger-m2b-t2-z", {1: _replay(2)})
    _run(root, f"{raw}/distill/d2", "distill-m2-d2", {1: b, 2: _replay(6), 3: b"bad"})
    pending = _run(root, "eval/check/stage", "eval", {1: _replay(7, model_slot=1)}, model_slot=1, plan_folder="eval/check/plans")
    path = root / pending[0]
    (path / "g1.rep").rename(path / "g1-s2-p1.rep")
    archive = root / ARCHIVE
    archive.parent.mkdir()
    archive.write_text(json.dumps({"files": [{"path": "eval/dagger-r1-20261107/stage/g1.rep"}]}), encoding="utf-8")
    count = pending_counts(root)
    assert count["archive"] == {"dagger-r1-20261107": 1, "dagger-r2-20261108": 0}
    assert count["eval"] == {"check": 1}

    work, fresh = tmp_path / "resumed", tmp_path / "fresh"
    out = work / "model.tsv"
    assert build_list(root, out, work, limit=1) is None
    assert not out.exists()
    with (work / "scan.jsonl").open("ab") as f:
        f.write(b'{"interrupted":')
    summary = build_list(root, out, work)
    assert summary["dagger_m2"]["kept"] == 1
    assert summary["dagger_m2"]["left_out"] == 4
    assert summary["dagger_m2b"]["kept"] == 1
    assert summary["distill"]["kept"] == 1
    assert summary["distill"]["left_out"] == 2
    build_list(root, fresh / out.name, fresh, jobs=2)
    for name in ("model.tsv", "decisions.jsonl", "summary.json"):
        assert (work / name).read_bytes() == (fresh / name).read_bytes()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert all(len(line.split("\t")) == 10 for line in lines)
    rows = [Row.parse(line) for line in lines]
    assert {row.teacher for row in rows} == {"terran_react", ""}
    assert all(row.time_limit == 14400 and row.player_id == 1 and row.bc_excluded == BC_EXCLUDED for row in rows)
    assert rows[0].sha256 == hashlib.sha256(a).hexdigest()
    items = [json.loads(line) for line in (work / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {(x["src"], x["historical_bc_cutoff"], x["historical_label_policy"]) for x in items if x["keep"]} == {
        ("dagger_m2", 11520, ""), ("dagger_m2b", 14400, ""), ("distill", None, "m2-s2e2")}
    excluded = {(x["src"], x["game_id"]): x["why"] for x in items if not x["keep"]}
    assert excluded["dagger_m2", 2].startswith("same replay sha256")
    assert excluded["dagger_m2", 3] == "no unique active Terran model view (040-R27, R30)"
    assert excluded["dagger_m2", 4] == "map axis > 128 tiles (040-R30, 030-R6)"
    assert excluded["dagger_m2", 5] == "recorded opponent crash; no replay file (040-R30)"
    assert excluded["distill", 1].startswith("duplicate game content")
    assert excluded["distill", 3] == "unreadable replay (040-R30)"

    build_list(root, out, work, extra=[("self", *pending)])
    eval_row = Row.parse(out.read_text(encoding="utf-8").splitlines()[-1])
    assert eval_row.src == "self" and eval_row.player_id == 0
    assert eval_row.rel.endswith("g1-s2-p1.rep") and eval_row.plan == pending[1]


def test_model_games_requires_source_rules_040_r27(tmp_path):
    root = tmp_path / "share"
    _run(root, "datasets/replays/raw/dagger_m2/unknown", "unknown", {1: _replay(1)})
    out = tmp_path / "model.tsv"
    with pytest.raises(TeacherListError, match="no recorded teacher rule"):
        build_list(root, out, tmp_path / "work")
    assert not out.exists()


@pytest.mark.parametrize("kind", ["same_file", "same_game", "different_game", "unreadable"])
def test_model_games_one_replay_per_log_id_040_r20_r27(tmp_path, kind):
    root = tmp_path / "share"
    first = _replay(1)
    folder, _, _ = _run(root, "datasets/replays/raw/dagger_m2/r1", "dagger-r1", {1: first})
    out, work = tmp_path / "model.tsv", tmp_path / "work"
    build_list(root, out, work)
    second = {"same_file": first, "same_game": _replay(1, leave=True), "different_game": _replay(2), "unreadable": b"bad"}[kind]
    (root / folder / "g1-s2-p0.rep").write_bytes(second)
    if kind in ("different_game", "unreadable"):
        with pytest.raises(TeacherListError, match="game 1: game ID maps to distinct or unverifiable replays"):
            build_list(root, out, work)
        assert not out.exists()
        decisions = [json.loads(line) for line in (work / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(decisions) == 2
        assert {x["rel"] for x in decisions} == {f"{folder}/g1.rep", f"{folder}/g1-s2-p0.rep"}
        assert all(x["game_id"] == 1 and not x["keep"] and x["conflicting_replays"] == sorted(y["rel"] for y in decisions)
                   for x in decisions)
    else:
        summary = build_list(root, out, work)
        assert summary["dagger_m2"]["kept"] == summary["dagger_m2"]["left_out"] == 1
        row = Row.parse(out.read_text(encoding="utf-8"))
        assert row.sha256 == min(hashlib.sha256(data).hexdigest() for data in (first, second))


@pytest.mark.parametrize("change", ["definition", "parser"])
def test_model_games_reject_changed_game_identity_cache_040_r20(tmp_path, monkeypatch, change):
    root = tmp_path / "share"
    _run(root, "datasets/replays/raw/dagger_m2/r1", "dagger-r1", {1: _replay(1)})
    out, work = tmp_path / "model.tsv", tmp_path / "work"
    build_list(root, out, work)
    scan = work / "scan.jsonl"
    before = scan.read_bytes()
    if change == "definition":
        monkeypatch.setattr(build, "CONTENT_KEYS_TAG", "uranium-content-keys\tother")
    else:
        monkeypatch.setattr(build, "tree_tag", lambda _: "changed-parser")
    with pytest.raises(TeacherListError, match="identity definition/parser changed"):
        build_list(root, out, work)
    assert scan.read_bytes() == before
    assert not out.exists()


def test_model_games_partial_rerun_invalidates_previous_tsv_040_r17(tmp_path):
    root = tmp_path / "share"
    folder, _, games = _run(root, "datasets/replays/raw/dagger_m2/r1", "dagger-r1", {1: _replay(1)})
    out, work = tmp_path / "model.tsv", tmp_path / "work"
    build_list(root, out, work)
    assert out.is_file()
    (root / folder / "g2.rep").write_bytes(_replay(2))
    with (root / games).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"game_id": 2, "outcome": "Finished"}) + "\n")
    assert build_list(root, out, work, limit=0) is None
    assert not out.exists()
    assert not (work / "decisions.jsonl").exists() and not (work / "summary.json").exists()
    assert build_list(root, out, work)["dagger_m2"]["kept"] == 2


def _eval_job(root, job, stage, reps, lines, *, plan_name=None, max_frames=None, games_file=False):
    base = root / "eval" / job
    (base / "plans").mkdir(parents=True, exist_ok=True)
    limit = "" if max_frames is None else f"max_frames = {max_frames}\n"
    (base / "plans" / f"{stage}.toml").write_text(
        f'name = "{plan_name or stage}"\n{limit}[[matchup]]\np0 = {{ kind = "model" }}\np1 = {{ kind = "t0" }}\n', encoding="utf-8")
    run = base / stage
    (run / "replays").mkdir(parents=True)
    for i, data in reps.items():
        (run / "replays" / f"g{i}.rep").write_bytes(data)
    text = "".join(json.dumps(x) + "\n" for x in lines)
    if games_file:
        (run / "games.jsonl").write_text(text, encoding="utf-8")
    else:
        (base / "games").mkdir(exist_ok=True)
        with (base / "games" / "host.jsonl").open("a", encoding="utf-8") as f:
            f.write(text)
    return run


def test_model_games_eval_runs_dp8(tmp_path):
    root = tmp_path / "share"
    known_rep, known_same, branch_rep = _replay(50), _replay(51), _replay(52)
    _run(root, "datasets/replays/raw/dagger_m2/r1", "dagger-r1", {1: _replay(1)})
    _eval_job(root, "job-a", "stage", {1: _replay(10), 2: _replay(11), 3: _replay(12), 4: known_rep, 5: _replay(51, leave=True)},
              [{"game_id": 100001, "stage": "stage", "outcome": "Aborted"},
               {"game_id": 10100001, "stage": "stage", "outcome": "Finished"},
               {"game_id": 100002, "stage": "stage", "outcome": "Aborted"},
               {"game_id": 100003, "stage": "stage", "outcome": "Timeout"},
               {"game_id": 100004, "stage": "stage", "outcome": "Finished"},
               {"game_id": 100005, "stage": "stage", "outcome": "Finished"},
               {"game_id": 100006, "stage": "stage", "outcome": "Aborted"},
               {"game_id": 200001, "stage": "other", "outcome": "Finished"}])
    _eval_job(root, "dagger-r1-20261107", "dagger-r1", {1: _replay(20)}, [{"game_id": 1, "outcome": "Finished"}],
              max_frames=14400, games_file=True)
    _eval_job(root, "branch-x", "b", {1: branch_rep}, [{"game_id": 1, "outcome": "Finished"}], games_file=True)
    t0 = _eval_job(root, "t0-job", "out", {1: _replay(30)}, [{"game_id": 1, "outcome": "Finished"}], games_file=True)
    (t0.parent / "plans" / "out.toml").write_text('name = "out"\n[[matchup]]\np0 = { kind = "t0" }\np1 = { kind = "oss" }\n',
                                                  encoding="utf-8")
    known = tmp_path / "teacher.tsv"
    known_dir = root / "datasets/replays/raw/botgen/k"
    known_dir.mkdir(parents=True)
    (known_dir / "g1.rep").write_bytes(known_rep)
    (known_dir / "g2.rep").write_bytes(known_same)
    known.write_text("".join(f"botgen\tdatasets/replays/raw/botgen/k/g{i}.rep\t{hashlib.sha256(d).hexdigest()}\t1\t14400\t\tterran_tp\tp.toml\t\t\n"
                             for i, d in ((1, known_rep), (2, known_same))), encoding="utf-8")
    skip = {"eval/t0-job": "T0 games go to the teacher list", "eval/branch-x": "user decision 12-06"}

    work, out = tmp_path / "w", tmp_path / "w" / "model.tsv"
    assert build_list(root, out, work, eval_games=True, eval_skip=skip, known=[known], limit=3) is None
    summary = build_list(root, out, work, eval_games=True, eval_skip=skip, known=[known])
    fresh = tmp_path / "fresh"
    build_list(root, fresh / "model.tsv", fresh, eval_games=True, eval_skip=skip, known=[known], jobs=2)
    for name in ("model.tsv", "decisions.jsonl", "summary.json"):
        assert (work / name).read_bytes() == (fresh / name).read_bytes()
    assert summary["dagger_m2"]["kept"] == 1 and summary["dagger"]["kept"] == 1
    items = {(x["run"], x["game_id"]): x for x in map(json.loads, (work / "decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    stage = lambda g: items["eval/job-a/stage", g]
    assert stage(1)["keep"] and stage(1)["time_limit"] == 86400 and "executor default" in stage(1)["time_limit_source"]
    assert stage(1)["src"] == "self" and stage(1)["bc_excluded"] == BC_EXCLUDED
    assert stage(2)["why"].startswith("outcome Aborted")
    assert stage(3)["keep"] and stage(3)["outcome_note"].startswith("outcome Timeout")
    assert stage(4)["why"] == "same replay already listed (040-R20): botgen in teacher.tsv"
    assert stage(5)["why"].startswith("duplicate game content already listed (040-R20)")
    assert stage(6)["why"] == "no replay file (040-R27)"
    assert ("eval/job-a/stage", 200001) not in items and ("eval/job-a/stage", 100001) not in items
    dagger = items["eval/dagger-r1-20261107/dagger-r1", 1]
    assert dagger["src"] == "dagger" and dagger["teacher"] == "terran_react" and dagger["time_limit"] == 14400
    assert items["eval/t0-job/out", 1]["why"] == "run left out: T0 games go to the teacher list"
    assert items["eval/branch-x/b", 1]["why"] == "run left out: user decision 12-06"
    rows = [Row.parse(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert sorted((r.src, r.rel) for r in rows) == [
        ("dagger", "eval/dagger-r1-20261107/dagger-r1/replays/g1.rep"), ("dagger_m2", "datasets/replays/raw/dagger_m2/r1/g1.rep"),
        ("self", "eval/job-a/stage/replays/g1.rep"), ("self", "eval/job-a/stage/replays/g3.rep")]

    with pytest.raises(TeacherListError, match=r"--eval-skip names no run folder: \['eval/none'\]"):
        build_list(root, out, tmp_path / "w2", eval_games=True, eval_skip={**skip, "eval/none": "x"})
    with pytest.raises(TeacherListError, match="recorded rule needed"):
        build_list(root, out, tmp_path / "w3", eval_games=True, eval_skip={"eval/branch-x": "x"})


def test_model_games_known_list_keeps_040_r20_order(tmp_path):
    root = tmp_path / "share"
    mine, other = _replay(60), _replay(60, leave=True)
    _eval_job(root, "job", "stage", {1: mine}, [{"game_id": 1, "outcome": "Finished"}], games_file=True)
    folder = root / "other"
    folder.mkdir(parents=True)
    (folder / "g1.rep").write_bytes(other)
    sha = hashlib.sha256(other).hexdigest()
    known = tmp_path / "other.tsv"
    for src, keep in (("zzz", True), ("botgen", False), ("branch", False)):
        known.write_text(f"{src}\tother/g1.rep\t{sha}\t1\t14400\t\t\tp.toml\t\t\n", encoding="utf-8")
        work = tmp_path / src
        build_list(root, work / "model.tsv", work, eval_games=True, known=[known])
        item = next(json.loads(x) for x in (work / "decisions.jsonl").read_text(encoding="utf-8").splitlines())
        assert item["keep"] is keep
        assert ("same_game_in_list" in item) is keep


def test_model_games_known_test_only_copy_stops_040_r20(tmp_path):
    root = tmp_path / "share"
    mine = _replay(70)
    _eval_job(root, "dagger-r1-20261107", "dagger-r1", {1: mine}, [{"game_id": 1, "outcome": "Finished"}],
              max_frames=14400, games_file=True)
    folder = root / "other"
    folder.mkdir(parents=True)
    other = _replay(70, leave=True)
    (folder / "g1.rep").write_bytes(other)
    known = tmp_path / "probe.tsv"
    known.write_text(f"probe\tother/g1.rep\t{hashlib.sha256(other).hexdigest()}\t1\t14400\t\t\tp.toml\t\t\n", encoding="utf-8")
    with pytest.raises(TeacherListError, match="test-only or branch list probe in probe.tsv"):
        build_list(root, tmp_path / "w" / "model.tsv", tmp_path / "w", eval_games=True, known=[known])
