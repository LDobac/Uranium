import hashlib
import json

import pytest

from uranium.shard import branch_games as BG
from uranium.shard.build import Row
from uranium.shard.hashlist import read_hash_list, write_hash_list
from uranium.shard.teacher import TeacherListError
from test_shard_model_games import _replay

PLAN = '[[matchup]]\np0 = { kind = "model" }\np1 = { kind = "t0" }\n'


def _stage(root, folder, plan, name, games, reps, head, protocol=None):
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(f'name = "{name}"\n{head}{PLAN}', encoding="utf-8")
    (folder / "replays").mkdir(parents=True)
    extra = {} if protocol is None else {"protocol_version": protocol}
    (folder / "games.jsonl").write_text("".join(json.dumps({"game_id": g, "outcome": o, **extra}) + "\n" for g, o in games.items()),
                                        encoding="utf-8")
    for g, data in reps.items():
        (folder / "replays" / f"g{g}.rep").write_bytes(data)
    return [(folder / "replays" / f"g{g}.rep").relative_to(root).as_posix() for g in reps]


def _lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _share(tmp_path, monkeypatch):
    root = tmp_path / "share"
    j1, j2, pj = root / "eval/jb1", root / "eval/jb2", root / "eval/pr"
    trunk = _stage(root, j1 / "trunks/tr", j1 / "trunks/plans/01-trunk.toml", "tr", {1: "Finished"}, {1: _replay(1)},
                   "max_frames = 11568\n")[0]
    b1 = _stage(root, j1 / "bx", j1 / "plans/bx.toml", "bx", {1: "Finished", 2: "Finished"}, {1: _replay(2), 2: _replay(3)},
                'max_frames = 11568\nbranches = "branches_plan.jsonl"\n')
    b2 = _stage(root, j2 / "by", j2 / "plans/by.toml", "by", {1: "Finished", 2: "Aborted"}, {1: _replay(4)},
                'max_frames = 43248\nbranches = "branches_plan.jsonl"\n', protocol=7)
    probe = _stage(root, pj / "up", pj / "plans/01.toml", "up", {1: "Finished", 2: "Timeout", 3: "Aborted"},
                   {1: _replay(5), 2: _replay(6)}, "")
    point = {"point": "trunks/tr/g1#p1", "trunk": {"replay": trunk}, "f_t": 3451}
    for j, reps in ((j1, b1), (j2, b2)):
        _lines(j / "points.jsonl", [point])
        _lines(j / "branches.jsonl", [{"point": point["point"], "valid": True, "game": {"replay": r}} for r in reps])
    monkeypatch.setattr(BG, "BRANCH_JOBS", ("eval/jb1", "eval/jb2"))
    monkeypatch.setattr(BG, "B1_JOB", "eval/jb1")
    monkeypatch.setattr(BG, "PROBE_JOB", "eval/pr")
    sha = {r: hashlib.sha256((root / r).read_bytes()).hexdigest() for r in [trunk, *b1, *b2, *probe]}
    (root / BG.HASHES).mkdir(parents=True)
    write_hash_list(root / BG.TEST_ONLY_GAMES, [sha[r] for r in probe])
    return root, trunk, b1, b2, probe, sha


def test_branch_probe_list_040_r5_r21_r27_048_r13_051_r10(tmp_path, monkeypatch):
    root, trunk, b1, b2, probe, sha = _share(tmp_path, monkeypatch)
    work = tmp_path / "work"
    out = work / "branch.tsv"
    assert BG.build_list(root, out, work, limit=2) is None
    assert not out.exists()
    with (work / "scan.jsonl").open("ab") as f:
        f.write(b'{"cut":')
    res = BG.build_list(root, out, work)
    text = out.read_bytes()
    fresh = tmp_path / "fresh"
    BG.build_list(root, fresh / "branch.tsv", fresh)
    assert (fresh / "branch.tsv").read_bytes() == text
    rows = {r.rel: r for r in map(Row.parse, text.decode().splitlines())}
    assert set(rows) == {trunk, *b1, *b2, *probe}
    assert {r: len(x.split("\t")) for r, x in zip(rows, text.decode().splitlines())} == {r: 12 if r in (*b1, *b2) else 11 for r in rows}
    assert all(r.src == "branch" and r.bc_excluded == "old_model_world_only" and r.player_id == 1 and r.teacher == "" for r in rows.values())
    for r in [*b1, *b2]:
        assert rows[r].trunk == sha[trunk] and rows[r].branch_frame == 3451
    assert [rows[r].record_delay for r in [*b1, *b2]] == [2, 2, 3]
    assert (rows[trunk].trunk, rows[trunk].branch_frame, rows[trunk].time_limit) == (sha[trunk], None, 11568)
    assert rows[b2[0]].time_limit == 43248
    for r in probe:
        assert (rows[r].trunk, rows[r].branch_frame, rows[r].time_limit) == (sha[r], None, 86400)
    s = res["summary"]
    assert (s["branch"]["kept"], s["branch"]["left_out"], s["trunk"]["kept"], s["probe"]["kept"], s["probe"]["left_out"]) == (3, 1, 1, 2, 1)
    decisions = [json.loads(x) for x in (work / BG.DECISIONS).read_text(encoding="utf-8").splitlines()]
    assert all(x["why"] for x in decisions)
    assert any("runner default max_frames" in x["why"] for x in decisions if x["kind"] == "probe" and x["keep"])

    rep = BG.settle_lists(root, res["items"], write=False)
    assert rep["b1_trunks"] == {"count": 1, "file": "missing"} and rep["probe_trunks"]["count"] == 2
    rep = BG.settle_lists(root, res["items"], write=True)
    assert read_hash_list(root / BG.B1_TRUNKS) == {sha[trunk]}
    assert rep["probe_trunks"]["file"] == "missing" and not (root / BG.PROBE_TRUNKS).exists()
    write_hash_list(root / BG.PROBE_TRUNKS, [sha[r] for r in probe])
    assert BG.settle_lists(root, res["items"], write=False)["probe_trunks"]["file"] == "same"
    assert BG.settle_lists(root, res["items"], write=True)["b1_trunks"]["file"] == "same"
    write_hash_list(root / BG.B1_TRUNKS, ["0" * 64])
    assert BG.settle_lists(root, res["items"], write=True)["b1_trunks"]["file"].startswith("differs")
    assert read_hash_list(root / BG.B1_TRUNKS) == {"0" * 64}
    write_hash_list(root / BG.TEST_ONLY_GAMES, ["1" * 64])
    with pytest.raises(TeacherListError, match="not kept"):
        BG.settle_lists(root, res["items"], write=False)


@pytest.mark.parametrize("break_it, match", [
    (lambda root: (root / "eval/jb1/branches.jsonl").write_text("", encoding="utf-8"), "without a branches.jsonl line"),
    (lambda root: _lines(root / "eval/jb1/points.jsonl", [{"point": "trunks/tr/g1#p1", "trunk": {"replay": "x"}}]), "f_t"),
    (lambda root: (root / "eval/jb2/by/replays/g1.rep").unlink(), "without a replay"),
    (lambda root: (root / "eval/jb1/plans/bx.toml").unlink(), "replays without a plan"),
])
def test_branch_list_rejects_unrecorded_cases_051_r10(tmp_path, monkeypatch, break_it, match):
    root = _share(tmp_path, monkeypatch)[0]
    break_it(root)
    with pytest.raises(TeacherListError, match=match):
        BG.build_list(root, tmp_path / "w" / "o.tsv", tmp_path / "w")


def test_row_branch_frame_column_048():
    r = Row.parse("\t".join(["branch", "a.rep", "ab", "1", "11568", "", "", "p.toml", "c" * 64, "old_model_world_only", "3451"]))
    assert (r.trunk, r.bc_excluded, r.branch_frame) == ("c" * 64, "old_model_world_only", 3451)
    assert Row.parse("\t".join(["botgen", "a.rep", "ab", "0"])).branch_frame is None
    assert Row.parse("\t".join(["branch", "a.rep", "ab", "1", "", "", "", "p.toml", "c" * 64, "", "3451", "3"])).record_delay == 3


def test_branch_frame_only_on_branch_sources_048_r13():
    from uranium.shard import ShardError
    from uranium.shard.build import build_perspective
    for src, f in (("botgen", 3451), ("branch", 1)):
        with pytest.raises(ShardError, match="branch decision frame"):
            build_perspective(b"", src, 0, None, None, None, False, trunk="c" * 64, branch_frame=f)
    for f, d in ((None, 3), (3451, 4)):
        with pytest.raises(ShardError, match="record delay"):
            build_perspective(b"", "branch", 0, None, None, None, False, trunk="c" * 64, branch_frame=f, record_delay=d)
    with pytest.raises(ShardError, match="trunk game"):
        build_perspective(b"x", "branch", 0, None, None, None, False, trunk=hashlib.sha256(b"x").hexdigest(), branch_frame=3451)
