import hashlib
import json
from pathlib import Path

import pytest

from uranium import train2
from uranium.replay import header as rheader
from uranium.runner import dagger as D
from uranium.shard import INDEX, ShardError
from uranium.shard import build as B
from uranium.shard import dagger as S
from uranium.shard import teacher as T

TEMPLATE = """name = "dagger-round"
seed_base = 1
save_replay = true
concede = true
max_frames = 14400
host_games = 2

[[matchup]]
map = "fighting_spirit"
games = 4
p0 = { kind = "model", checkpoint = "checkpoints/r0/ckpt-7", sample = "stochastic" }
p1 = { kind = "t0", race = "zerg" }

[[matchup]]
map = "circuit_breaker"
games = 4
p0 = { kind = "model", checkpoint = "checkpoints/r0/ckpt-7", sample = "stochastic" }
p1 = { kind = "oss", name = "mcrave", race = "protoss" }
"""

Z, T_, P, R = rheader.RACE_ZERG, rheader.RACE_TERRAN, rheader.RACE_PROTOSS, rheader.RACE_RANDOM


def player(pid: int, race: int, name: bytes) -> dict:
    return {"id": pid, "race": race, "name": name.hex()}


SCANS = {
    1: [player(0, T_, b"p0-r0"), player(1, Z, b"p1-T0-zerg")],
    2: [player(1, T_, b"p0-r0"), player(0, Z, b"p1-T0-zerg")],
    3: [player(0, T_, b"p0-r0"), player(1, R, b"p1-T0-random")],
    4: [player(0, P, b"p0-r0"), player(1, Z, b"p1-T0-zerg")],
    5: [player(0, T_, b"p0-r0"), player(1, P, b"p1-mcrave")],
    6: [player(0, T_, b"p0-r0"), player(1, T_, b"p1-x"), player(2, P, b"p2-y")],
    7: [player(0, T_, b"x-r0"), player(1, P, b"p1-mcrave")],
}


def rep_bytes(n: int) -> bytes:
    return f"game {n}".encode()


def fake_scan(data: bytes) -> dict:
    n = int(data.split()[1])
    if n == 8:
        return {"sha256": hashlib.sha256(data).hexdigest(), "error": "ReplayError: cut"}
    return {"sha256": hashlib.sha256(data).hexdigest(), "frames": 9000, "players": SCANS[n]}


def round_dir(tmp_path: Path, outcomes: dict[int, str], done: bool = True) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    t = tmp_path / "t.toml"
    t.write_text(TEMPLATE, encoding="utf-8")
    rd = tmp_path / "share" / "dagger" / "r1"
    D.prepare(rd, 1, "checkpoints/r0/ckpt-7", 2, t, check=False)
    rows = []
    for n in range(1, 9):
        if n not in outcomes:
            continue
        rows.append({"game_id": n, "seed": n, "races": ["Terran", "Zerg"], "outcome": outcomes[n]})
        if outcomes[n] == "Finished":
            (rd / "replays").mkdir(exist_ok=True)
            (rd / "replays" / f"g{n}.rep").write_bytes(rep_bytes(n))
    (rd / "games.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if done:
        (rd / "DONE").write_bytes(b"")
    return rd


def test_041_r22_dagger_list_model_perspective_teacher_by_enemy_race(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "scan_bytes", fake_scan)
    rd = round_dir(tmp_path, {n: "Finished" for n in range(1, 9)})
    root = tmp_path / "share"
    r = S.write_list(rd, root)
    assert r["games"] == 8 and r["kept"] == 3 and r["teachers"] == {"terran_react": 2, "terran_tp": 1}
    rows = [B.Row.parse(x) for x in (rd / S.LIST).read_text(encoding="utf-8").splitlines()]
    assert [(x.src, x.rel, x.player_id, x.time_limit, x.teacher, x.plan) for x in rows] == [
        ("dagger", "dagger/r1/replays/g1.rep", 0, 14400, "terran_react", "dagger/r1/plan.toml"),
        ("dagger", "dagger/r1/replays/g2.rep", 1, 14400, "terran_react", "dagger/r1/plan.toml"),
        ("dagger", "dagger/r1/replays/g5.rep", 0, 14400, "terran_tp", "dagger/r1/plan.toml"),
    ]
    assert all(x.sha256 == hashlib.sha256(rep_bytes(int(x.rel[-5]))).hexdigest() for x in rows)
    why = {d["game_id"]: d["why"] for d in map(json.loads, (rd / S.DECISIONS).read_text(encoding="utf-8").splitlines())}
    assert "no relabel teacher" in why[3] and "not Terran" in why[4] and "not 1v1" in why[6] and "players[0]" in why[7]
    assert "unreadable" in why[8] and why[1] == ""
    before = (rd / S.LIST).read_bytes()
    assert S.write_list(rd, root)["kept"] == 3 and (rd / S.LIST).read_bytes() == before
    (rd / S.LIST).write_text("other\n", encoding="utf-8")
    with pytest.raises(ShardError, match="another list"):
        S.write_list(rd, root)


def test_041_r22_dagger_list_skips_unfinished_and_needs_done(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "scan_bytes", fake_scan)
    rd = round_dir(tmp_path, {1: "Finished", 2: "Timeout", 5: "Finished"})
    r = S.write_list(rd, tmp_path / "share")
    why = {d["game_id"]: d["why"] for d in map(json.loads, (rd / S.DECISIONS).read_text(encoding="utf-8").splitlines())}
    assert r["kept"] == 2 and "Timeout" in why[2] and why[3] == "no game record"
    rd2 = round_dir(tmp_path / "b", {1: "Finished"}, done=False)
    with pytest.raises(ShardError, match="no DONE"):
        S.write_list(rd2, tmp_path / "b" / "share")
    with pytest.raises(ShardError, match="not under the root"):
        S.write_list(rd, tmp_path / "elsewhere")


def relabel_out(folder: Path, recs: list[dict], games: dict[str, tuple[bytes, dict]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for key, (blob, meta) in games.items():
        d = folder / "games" / key
        d.mkdir(parents=True)
        (d / "teacher.zst").write_bytes(blob)
        (d / "teacher.json").write_bytes(json.dumps(meta, sort_keys=True).encode() + b"\n")
    (folder / "done.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs) + '{"key": "cut', encoding="utf-8")


def test_041_r22_build_teacher_labels_from_relabel_output(tmp_path):
    sha = "ab" * 32
    meta = {"rep_sha256": sha, "perspective": 0, "perspective_player_id": 1, "teacher": "terran_tp", "kept": 5, "repeats_dropped": 2}
    blob = b"teacher-columns"
    mb = json.dumps(meta, sort_keys=True).encode() + b"\n"
    recs = [{"key": f"{sha}_1", "status": "written", "teacher_sha256": hashlib.sha256(blob).hexdigest(), "meta_sha256": hashlib.sha256(mb).hexdigest()},
            {"key": f"{sha}_2", "status": "filtered", "why": "enemy race not Zerg, Terran or Protoss"}]
    relabel_out(tmp_path / "rl", recs, {f"{sha}_1": (blob, meta)})
    t = B.TeacherLabels(tmp_path / "rl")
    got = t.label(sha.upper(), 1)
    assert got.blob == blob and got.meta == meta
    assert got.info == {"teacher_sha256": recs[0]["teacher_sha256"], "meta_sha256": recs[0]["meta_sha256"], "kept": 5, "repeats_dropped": 2}
    assert t.label(sha, 2) == "relabel filtered: enemy race not Zerg, Terran or Protoss"
    with pytest.raises(ShardError, match="not relabeled"):
        t.label(sha, 3)
    (tmp_path / "rl" / "games" / f"{sha}_1" / "teacher.zst").write_bytes(b"changed")
    with pytest.raises(ShardError, match="differs from its done.jsonl"):
        t.label(sha, 1)
    with pytest.raises(ShardError, match="relabel the list first"):
        B.TeacherLabels(tmp_path / "none")


def test_041_r22_build_perspective_refuses_mismatched_relabel_record():
    label = B.TeacherLabel(b"x", {"rep_sha256": "00" * 32, "perspective": 0, "perspective_player_id": 0, "teacher": "terran_tp"}, {})
    with pytest.raises(ShardError, match="without a teacher kind"):
        B.build_perspective(b"", "dagger", 0, None, None, Path("."), False, teacher_label=label)


def test_041_r22_relabel_left_and_build_needs_full_relabel(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "scan_bytes", fake_scan)
    rd = round_dir(tmp_path, {1: "Finished", 5: "Finished"})
    S.write_list(rd, tmp_path / "share")
    keys = S.list_keys(rd)
    assert len(keys) == 2 and S.relabel_left(rd) == keys
    relabel_out(rd / S.RELABEL, [{"key": keys[0], "status": "filtered", "why": "x"}], {})
    assert S.relabel_left(rd) == keys[1:]
    with pytest.raises(ShardError, match="not relabeled yet"):
        S.build_part(rd, tmp_path / "share", tmp_path / "work", 0, 1)
    S.part_dir(rd, 0).mkdir(parents=True)
    (S.part_dir(rd, 0) / INDEX).write_bytes(b"")
    assert S.build_part(rd, tmp_path / "share", tmp_path / "work", 0, 1) == 0
    with pytest.raises(ShardError, match="0 <= i < n"):
        S.build_part(rd, tmp_path / "share", tmp_path / "work", 2, 2)


def test_041_r22_round_dagger_shards_entry_is_part_or_round_shard_folder(tmp_path):
    one = tmp_path / "a" / "part_0"
    one.mkdir(parents=True)
    (one / INDEX).write_bytes(b"")
    assert train2.dagger_folders(one) == [one]
    root = tmp_path / "r1" / "shard"
    for i in (10, 2, 0):
        (root / f"part_{i}").mkdir(parents=True)
        (root / f"part_{i}" / INDEX).write_bytes(b"")
    (root / "part_x").mkdir()
    assert train2.dagger_folders(root) == [root / "part_0", root / "part_2", root / "part_10"]
    (root / "part_11").mkdir()
    with pytest.raises(FileNotFoundError, match="neither"):
        train2.dagger_folders(root)
    with pytest.raises(FileNotFoundError, match="neither"):
        train2.dagger_folders(tmp_path / "r1")
