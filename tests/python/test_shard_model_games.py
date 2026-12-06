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
