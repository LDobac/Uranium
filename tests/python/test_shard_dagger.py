import hashlib
import json
import shutil
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from uranium import cpp, maps
from uranium import replay as rp
from uranium import train2
from uranium.fsutil import write_durable
from uranium.replay import header as rheader
from uranium.runner import dagger as D
from uranium.shard import INDEX, ReplayFault, ShardError, TransientError
from uranium.shard import build as B
from uranium.shard import dagger as S
from uranium.shard import relabel as RL
from uranium.shard import teacher as T
from uranium.storage.config import StorageConfig
from uranium.storage.lock import LockInfo, lock_path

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
    monkeypatch.setattr(S, "host_ready", lambda: None)
    rd = round_dir(tmp_path, {1: "Finished", 5: "Finished"})
    S.write_list(rd, tmp_path / "share")
    keys = S.list_keys(rd)
    assert len(keys) == 2 and S.relabel_left(rd) == keys
    relabel_out(rd / S.RELABEL, [{"key": keys[0], "status": "filtered", "why": "x"}], {})
    assert S.relabel_left(rd) == keys[1:]
    with pytest.raises(ShardError, match="not relabeled yet"):
        S.build_part(rd, tmp_path / "share", tmp_path / "work", 0, 1)
    assert not (rd / S.SHARD / S.PARTS).exists()
    relabel_out(rd / S.RELABEL, [{"key": k, "status": "filtered", "why": "x"} for k in keys], {})
    S.part_dir(rd, 0).mkdir(parents=True)
    (S.part_dir(rd, 0) / INDEX).write_bytes(b"")
    assert S.build_part(rd, tmp_path / "share", tmp_path / "work", 0, 1) == 0
    with pytest.raises(ShardError, match="same n and list"):
        S.build_part(rd, tmp_path / "share", tmp_path / "work", 1, 2)
    with pytest.raises(ShardError, match="0 <= i < n"):
        S.build_part(rd, tmp_path / "share", tmp_path / "work", 2, 2)


def publish_part(d: Path, i: int, n: int, list_sha: str, index: bytes = b"") -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / INDEX).write_bytes(index)
    (d / "publish.json").write_text(json.dumps({"part": f"{i}/{n}", "manifest_sha256": list_sha}), encoding="utf-8")


def test_041_r22_round_dagger_shards_entry_is_one_shard_or_all_listed_parts(tmp_path):
    one = tmp_path / "a" / "shard"
    one.mkdir(parents=True)
    (one / INDEX).write_bytes(b"")
    assert train2.dagger_folders(one) == [one]
    lone = tmp_path / "b" / "part_1"
    publish_part(lone, 1, 2, "aa" * 32)
    with pytest.raises(FileNotFoundError, match="part 1 of 2"):
        train2.dagger_folders(lone)
    root = tmp_path / "r1" / "shard"
    for i in (2, 0):
        publish_part(root / f"part_{i}", i, 3, "aa" * 32)
    (root / "part_x").mkdir()
    with pytest.raises(FileNotFoundError, match="neither"):
        train2.dagger_folders(root)
    (root / S.PARTS).write_text(json.dumps({"parts": 3, "list_sha256": "aa" * 32}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="part_1 not published"):
        train2.dagger_folders(root)
    publish_part(root / "part_1", 1, 2, "aa" * 32)
    with pytest.raises(FileNotFoundError, match="part_1 published as part 1/2"):
        train2.dagger_folders(root)
    publish_part(root / "part_1", 1, 3, "bb" * 32)
    with pytest.raises(FileNotFoundError, match="part_1 published as part 1/3 of list bbbb"):
        train2.dagger_folders(root)
    publish_part(root / "part_1", 1, 3, "aa" * 32, b"one")
    assert train2.dagger_folders(root) == [root / "part_0", root / "part_1", root / "part_2"]
    parts = train2.dagger_parts(["r1/shard"], tmp_path)
    assert [(x["part"], x["of"]) for x in parts["r1/shard"]] == [("part_0", 3), ("part_1", 3), ("part_2", 3)]
    assert parts["r1/shard"][1]["index_sha256"] == hashlib.sha256(b"one").hexdigest()
    publish_part(root / "part_3", 3, 4, "aa" * 32)
    with pytest.raises(FileNotFoundError, match="part_3 beyond 3 parts"):
        train2.dagger_folders(root)
    with pytest.raises(FileNotFoundError, match="neither"):
        train2.dagger_folders(tmp_path / "r1")


def test_041_r22_round_fingerprint_and_resume_follow_dagger_parts():
    info = {"round": 1, "dagger_shards": ["r1"], "round_share": 0.4}
    a = {**info, "dagger_parts": {"r1": [{"part": "part_0", "of": 2, "index_sha256": "aa"}, {"part": "part_1", "of": 2, "index_sha256": "bb"}]}}
    b = {**info, "dagger_parts": {"r1": [{"part": "part_0", "of": 2, "index_sha256": "aa"}, {"part": "part_1", "of": 2, "index_sha256": "cc"}]}}
    c = {**info, "dagger_parts": {"r1": [{"part": "part_0", "of": 1, "index_sha256": "aa"}]}}
    assert len({train2.round_fingerprint("x", d) for d in (info, a, b, c)}) == 4
    tr = object.__new__(train2.Stage2Trainer)
    tr.s2 = train2.Stage2Cfg(world=0.5, teacher_sources=["botgen"], teacher_share=0.5, round_share=0.4, dagger_shards=["r1"])
    tr.dagger_parts = {"r1": a["dagger_parts"]["r1"]}
    assert tr.with_parts(None) == a
    assert tr.with_parts(a) == a
    with pytest.raises(RuntimeError, match="changed since"):
        tr.with_parts(b)
    with pytest.raises(RuntimeError, match="changed since"):
        tr.with_parts(info)


def test_041_r22_dagger_build_parts_record_one_n_per_round(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "scan_bytes", fake_scan)
    rd = round_dir(tmp_path, {1: "Finished", 5: "Finished"})
    S.write_list(rd, tmp_path / "share")
    want = {"parts": 2, "list_sha256": hashlib.sha256((rd / S.LIST).read_bytes()).hexdigest()}
    assert S.parts_record(rd, 2) == want
    assert json.loads((rd / S.SHARD / S.PARTS).read_text(encoding="utf-8")) == want
    assert S.parts_record(rd, 2) == want
    with pytest.raises(ShardError, match="same n and list"):
        S.parts_record(rd, 3)
    (rd / S.SHARD / S.PARTS).write_bytes(b'{"parts": 2')
    with pytest.raises(ShardError, match="being written by another build or was cut"):
        S.parts_record(rd, 2)


def test_041_r22_local_work_folder_per_round_part_and_list(tmp_path):
    a = {"round": "r1", "list_sha256": "aa", "step": "build", "part": "0/2"}
    d = S.local_dir(tmp_path / "w", a, "r1_p0of2")
    assert d == tmp_path / "w" / "r1_p0of2" and json.loads((d / S.STAMP).read_text(encoding="utf-8")) == a
    (d / "build").mkdir()
    assert S.local_dir(tmp_path / "w", a, "r1_p0of2") == d
    with pytest.raises(ShardError, match="another round's or list's leftovers"):
        S.local_dir(tmp_path / "w", {**a, "list_sha256": "bb"}, "r1_p0of2")
    (tmp_path / "w" / "old").mkdir()
    (tmp_path / "w" / "old" / "x").write_bytes(b"")
    with pytest.raises(ShardError, match="without a round stamp"):
        S.local_dir(tmp_path / "w", a, "old")


def relabel_rows(tmp_path: Path, n: int) -> list:
    rows = []
    (tmp_path / "in").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        data = f"game{i}".encode()
        (tmp_path / "in" / f"g{i}.rep").write_bytes(data)
        rows.append(RL.Row("dagger", f"g{i}.rep", hashlib.sha256(data).hexdigest(), 0))
    return rows


def scripted(script: dict, calls: dict):
    def fake(data, row, cfg, work, *a, **k):
        n = calls[row.key] = calls.get(row.key, 0) + 1
        errs = script.get(row.key, [])
        if n <= len(errs):
            if isinstance(errs[n - 1], dict):
                return dict(errs[n - 1])
            raise errs[n - 1]
        return {"status": "written", "blob": b"b" + data, "meta": {"rep_sha256": row.sha}}

    return fake


def test_041_r22_relabel_only_replay_faults_end_filtered(tmp_path, monkeypatch):
    rows = relabel_rows(tmp_path, 5)
    calls: dict[str, int] = {}
    script = {
        rows[0].key: [rp.ReplayError("cut")],
        rows[1].key: [ReplayFault("player slots do not match the header")],
        rows[2].key: [TransientError("replay session timed out")],
        rows[3].key: [OSError("share gone")],
    }
    monkeypatch.setattr(RL, "relabel_game", scripted(script, calls))
    r = RL.run(rows, tmp_path / "in", tmp_path / "o", tmp_path / "w", None)
    assert r["left"] == 0 and r["processed"] == {"filtered": 2, "written": 3}
    done = {d["key"]: d for d in map(json.loads, (tmp_path / "o" / RL.DONE).read_text(encoding="utf-8").splitlines())}
    assert "unplayable replay" in done[rows[0].key]["why"] and calls[rows[0].key] == 1
    assert done[rows[1].key]["why"] == "replay fault (040-R30): player slots do not match the header" and calls[rows[1].key] == 1
    assert done[rows[2].key]["status"] == "written" and calls[rows[2].key] == 2
    assert done[rows[3].key]["status"] == "written" and calls[rows[3].key] == 2

    calls.clear()
    script.clear()
    script[rows[0].key] = [TransientError("t1"), TransientError("t2"), TransientError("t3"), TransientError("t4")]
    with pytest.raises(TransientError, match="t3"):
        RL.run(rows[:1], tmp_path / "in", tmp_path / "o2", tmp_path / "w2", None)
    assert calls[rows[0].key] == RL.ATTEMPTS and not (tmp_path / "o2" / RL.DONE).exists()


@pytest.mark.parametrize("err", [ShardError("teacher start: no map precompute"), ShardError("no map precompute for the terran_tp teacher"),
                                 ShardError("bridge: 011-R25: BWAPI without patch 0018"), cpp.NativeError("t0_new failed"),
                                 maps.MapRefused("refusing the game on target map family fighting_spirit"), ValueError("x")])
def test_041_r22_relabel_host_setup_errors_stop_unrecorded(tmp_path, monkeypatch, err):
    rows = relabel_rows(tmp_path, 3)
    calls: dict[str, int] = {}
    monkeypatch.setattr(RL, "relabel_game", scripted({rows[1].key: [err, err]}, calls))
    with pytest.raises(type(err)):
        RL.run(rows, tmp_path / "in", tmp_path / "o", tmp_path / "w", None)
    done = [json.loads(x)["key"] for x in (tmp_path / "o" / RL.DONE).read_text(encoding="utf-8").splitlines()]
    assert done == [rows[0].key] and calls[rows[1].key] == 1 and rows[2].key not in calls


def test_041_r22_relabel_same_fault_in_a_row_stops_unrecorded(tmp_path, monkeypatch):
    rows = relabel_rows(tmp_path, 8)
    calls: dict[str, int] = {}
    script = {rows[k].key: [ReplayFault(f"player slots do not match the header at slot {k}")] for k in (1, 2, 5, 6)}
    script[rows[3].key] = [rp.ReplayError("cut")]
    monkeypatch.setattr(RL, "relabel_game", scripted(script, calls))
    r = RL.run(rows, tmp_path / "in", tmp_path / "o", tmp_path / "w", None)
    assert r["processed"] == {"filtered": 5, "written": 3} and r["left"] == 0
    script.clear()
    script.update({rows[k].key: [ReplayFault(f"player slots do not match the header at slot {k}")] for k in (1, 2, 3)})
    calls.clear()
    with pytest.raises(ShardError, match="3 games in a row ended for the same reason") as e:
        RL.run(rows, tmp_path / "in", tmp_path / "o2", tmp_path / "w2", None)
    assert "run the same command again" in str(e.value)
    done = [json.loads(x) for x in (tmp_path / "o2" / RL.DONE).read_text(encoding="utf-8").splitlines()]
    assert [(d["key"], d["status"]) for d in done] == [(rows[0].key, "written")]
    assert set(calls) == {rows[k].key for k in range(4)}
    script.clear()
    calls.clear()
    r = RL.run(rows, tmp_path / "in", tmp_path / "o2", tmp_path / "w2", None)
    assert r == {"done_before": 1, "processed": {"written": 7}, "left": 0}
    done = [json.loads(x)["key"] for x in (tmp_path / "o2" / RL.DONE).read_text(encoding="utf-8").splitlines()]
    assert sorted(done) == sorted(x.key for x in rows) and len(done) == len(set(done)) and rows[0].key not in calls


def test_041_r22_relabel_filtered_games_count_in_the_same_reason_streak(tmp_path, monkeypatch):
    rows = relabel_rows(tmp_path, 6)
    calls: dict[str, int] = {}
    not_terran = {"status": "filtered", "why": "perspective is not Terran (040-R30)"}
    script = {rows[1].key: [not_terran], rows[2].key: [ReplayFault("player slots do not match the header")], rows[3].key: [not_terran],
              rows[4].key: [not_terran]}
    monkeypatch.setattr(RL, "relabel_game", scripted(script, calls))
    r = RL.run(rows, tmp_path / "in", tmp_path / "o", tmp_path / "w", None)
    assert r["processed"] == {"filtered": 4, "written": 2} and r["left"] == 0
    script[rows[2].key] = [not_terran]
    calls.clear()
    with pytest.raises(ShardError, match=r"3 games in a row ended for the same reason \(perspective is not Terran"):
        RL.run(rows, tmp_path / "in", tmp_path / "o2", tmp_path / "w2", None)
    done = [json.loads(x)["key"] for x in (tmp_path / "o2" / RL.DONE).read_text(encoding="utf-8").splitlines()]
    assert done == [rows[0].key] and rows[4].key not in calls


def test_041_r22_relabel_streak_stop_with_two_jobs_records_none_of_the_streak(tmp_path, monkeypatch):
    rows = relabel_rows(tmp_path, 6)
    calls: dict[str, int] = {}
    tripped = threading.Event()

    class Spy(RL.FilterStreak):
        def hold(self, why, item):
            try:
                return super().hold(why, item)
            except ShardError:
                tripped.set()
                raise

    script = {rows[k].key: [ReplayFault(f"player slots do not match the header at slot {k}")] for k in (1, 2, 3)}
    fake = scripted(script, calls)

    def slow_first(data, row, cfg, work, *a, **k):
        if row.key == rows[0].key:
            assert tripped.wait(30)
        return fake(data, row, cfg, work)

    monkeypatch.setattr(RL, "FilterStreak", Spy)
    monkeypatch.setattr(RL, "relabel_game", slow_first)
    with pytest.raises(ShardError, match="3 games in a row ended for the same reason"):
        RL.run(rows, tmp_path / "in", tmp_path / "o", tmp_path / "w", None, jobs=2)
    done = [json.loads(x) for x in (tmp_path / "o" / RL.DONE).read_text(encoding="utf-8").splitlines()]
    assert [(d["key"], d["status"]) for d in done] == [(rows[0].key, "written")]
    script.clear()
    r = RL.run(rows, tmp_path / "in", tmp_path / "o", tmp_path / "w", None, jobs=2)
    assert r["processed"] == {"written": 5} and r["left"] == 0
    done = [json.loads(x)["key"] for x in (tmp_path / "o" / RL.DONE).read_text(encoding="utf-8").splitlines()]
    assert sorted(done) == sorted(x.key for x in rows) and len(done) == len(set(done))


def test_041_r22_build_row_tries_filter_only_replay_faults():
    def raising(*errs):
        it = iter(errs)

        def f():
            e = next(it, None)
            if e is None:
                return {"status": "written"}
            raise e

        return f

    assert B.tries(raising(rp.ReplayError("cut")))["status"] == "filtered"
    assert B.tries(raising(ReplayFault("slots"))) == {"status": "filtered", "why": "replay fault (040-R30): slots", "fault": True}
    assert B.tries(raising(TransientError("t"), TransientError("t"))) == {"status": "written"}
    assert B.tries(raising(TransientError("t"), TransientError("t"), TransientError("t"))) == {"status": "error", "why": "TransientError: t"}
    for e in (ShardError("bridge: x"), cpp.NativeError("x"), maps.MapRefused("x"), ValueError("x")):
        with pytest.raises(type(e)):
            B.tries(raising(e, e))


@pytest.mark.cpp
def test_041_r22_build_stop_on_error_stops_on_setup_error_and_same_reason_streak(tmp_path, monkeypatch, capsys):
    root = tmp_path / "share"
    rows = []
    for i in range(7):
        data = f"game {i}".encode()
        (root / "r").mkdir(parents=True, exist_ok=True)
        (root / "r" / f"g{i}.rep").write_bytes(data)
        rows.append({"src": "self", "rel": f"r/g{i}.rep", "sha256": hashlib.sha256(data).hexdigest(), "player_id": 0, "time_limit": None,
                     "teacher": "", "plan": ""})
    (root / "list.tsv").write_text("".join(T.manifest_line(x) for x in rows), encoding="utf-8")
    monkeypatch.setattr(B.PlayConfig, "from_env", staticmethod(lambda: None))
    plan: dict = {}
    default = [{"status": "filtered", "why": "not 1v1 with the perspective player active (040-R30)"}]

    def fake(data, *a, **k):
        v = plan.get(int(data.split()[1]), default[0])
        if isinstance(v, Exception):
            raise v
        return dict(v)

    monkeypatch.setattr(B, "build_perspective", fake)

    def build(name):
        argv = ["--manifest", str(root / "list.tsv"), "--root", str(root), "--out", str(tmp_path / name / "out"),
                "--work", str(tmp_path / name / "w"), "--stop-on-error"]
        rc = B.main(argv)
        p = tmp_path / name / "w" / "build_log.jsonl"
        return rc, [(x["i"], x["status"]) for x in map(json.loads, p.read_text(encoding="utf-8").splitlines())] if p.is_file() else []

    plan.update({1: ReplayFault("slots 1"), 2: cpp.NativeError("t0 library")})
    assert build("setup") == (1, [(0, "filtered"), (2, "error")])
    plan.clear()
    plan.update({k: ReplayFault(f"player slots do not match the header at {k}") for k in (1, 2, 4, 5)})
    plan[3] = rp.ReplayError("cut")
    assert build("broken") == (0, [(k, "filtered") for k in range(7)])
    plan[3] = ReplayFault("player slots do not match the header at 3")
    capsys.readouterr()
    assert build("streak") == (1, [(0, "filtered")])
    assert "3 games in a row ended for the same reason (filtered: replay fault" in capsys.readouterr().out
    plan.clear()
    default[0] = {"status": "written"}
    rc, log = build("streak")
    assert rc == 0 and log == [(0, "filtered"), (0, "skipped")] + [(k, "written") for k in range(1, 7)]
    default[0] = {"status": "filtered", "why": "perspective is not Terran (040-R30)"}
    plan.update({k: {"status": "written"} for k in (0, 4)})
    assert build("filtered") == (1, [(0, "written")])
    plan.clear()
    default[0] = {"status": "written"}
    plan[2] = {"status": "desync", "why": "self view differs at step 12"}
    capsys.readouterr()
    assert build("desync") == (1, [(0, "written"), (1, "written")])
    out = capsys.readouterr().out
    assert "desync, not a replay fault, so the row is not recorded" in out and "run the same command again" in out


def lock_cfg(tmp_path: Path) -> StorageConfig:
    return StorageConfig(tmp_path / "share", tmp_path / "cache", "hA", heartbeat_every=0.2, stale_after=30.0)


def test_041_r22_dagger_relabel_needs_the_cpp_library_before_the_first_game(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(T, "scan_bytes", fake_scan)
    rd = round_dir(tmp_path, {1: "Finished", 5: "Finished"})
    root = tmp_path / "share"
    calls: dict[str, int] = {}
    monkeypatch.setattr(RL, "relabel_game", scripted({}, calls))

    def no_lib():
        raise cpp.NativeError("C++ library not found: x")

    monkeypatch.setattr(cpp, "load", no_lib)
    argv = ["--round", "1", "--dir", str(rd), "--root", str(root), "--no-lock"]
    assert S.main(["list", *argv]) == 0
    assert S.main(["relabel", *argv, "--work", str(tmp_path / "w")]) == 2
    err = capsys.readouterr().err
    assert "C++ library not usable on this host" in err and "run the same command again" in err
    assert not calls and not (rd / S.RELABEL / RL.DONE).exists()


def test_041_r22_dagger_build_needs_the_cpp_library_before_the_first_game(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(T, "scan_bytes", fake_scan)
    rd = round_dir(tmp_path, {1: "Finished", 5: "Finished"})
    root = tmp_path / "share"
    argv = ["--round", "1", "--dir", str(rd), "--root", str(root), "--no-lock"]
    assert S.main(["list", *argv]) == 0
    relabel_out(rd / S.RELABEL, [{"key": k, "status": "filtered", "why": "x"} for k in S.list_keys(rd)], {})
    built = []
    monkeypatch.setattr(B, "main", lambda *a, **k: built.append(a) or 0)

    def no_lib():
        raise cpp.NativeError("C++ library not found: x")

    monkeypatch.setattr(cpp, "load", no_lib)
    capsys.readouterr()
    assert S.main(["build", *argv, "--work", str(tmp_path / "w")]) == 2
    err = capsys.readouterr().err
    assert "C++ library not usable on this host" in err and "run the same command again" in err
    assert not built and not (rd / S.SHARD / S.PARTS).exists() and not (tmp_path / "w").exists()


def test_041_r22_dagger_argument_and_list_errors_carry_no_resume_hint(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(T, "scan_bytes", fake_scan)
    monkeypatch.setattr(S, "host_ready", lambda: None)
    rd = round_dir(tmp_path, {1: "Finished", 5: "Finished"})
    root = tmp_path / "share"
    argv = ["--round", "1", "--dir", str(rd), "--root", str(root), "--no-lock"]
    assert S.main(["list", *argv]) == 0
    capsys.readouterr()
    assert S.main(["build", *argv, "--work", str(tmp_path / "w")]) == 2
    err = capsys.readouterr().err
    assert "not relabeled yet" in err and "resumes at the first game" not in err
    S.parts_record(rd, 2)
    relabel_out(rd / S.RELABEL, [{"key": k, "status": "filtered", "why": "x"} for k in S.list_keys(rd)], {})
    assert S.main(["build", *argv, "--work", str(tmp_path / "w"), "--part", "0/3"]) == 2
    err = capsys.readouterr().err
    assert "same n and list" in err and "resumes at the first game" not in err
    monkeypatch.setattr(B.PlayConfig, "from_env", staticmethod(lambda: None))

    def timed_out(*a, **k):
        raise TransientError("replay session timed out")

    monkeypatch.setattr(RL, "run", timed_out)
    assert S.main(["relabel", *argv, "--work", str(tmp_path / "w")]) == 2
    err = capsys.readouterr().err
    assert "TransientError: replay session timed out" in err and "resumes at the first game" in err


def test_061_r5_dagger_relabel_stops_between_games_when_the_lock_is_taken(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "scan_bytes", fake_scan)
    monkeypatch.setattr(S, "host_ready", lambda: None)
    rd = round_dir(tmp_path, {1: "Finished", 2: "Finished", 5: "Finished"})
    root = tmp_path / "share"
    cfg = replace(lock_cfg(tmp_path), heartbeat_every=60.0)
    monkeypatch.setattr(StorageConfig, "from_env", staticmethod(lambda: cfg))
    monkeypatch.setattr(B.PlayConfig, "from_env", staticmethod(lambda: None))
    path = lock_path(cfg, "dagger-r1-relabel")
    seen = []

    def fake(data, row, c, work, *a, **k):
        seen.append(row.key)
        if len(seen) == 2:
            write_durable(path, LockInfo("hB", 1, 1, 1).pretty())
        return {"status": "written", "blob": b"b" + data, "meta": {"rep_sha256": row.sha}}

    monkeypatch.setattr(RL, "relabel_game", fake)
    argv = ["--round", "1", "--dir", str(rd), "--root", str(root)]
    assert S.main(["list", *argv]) == 0
    assert S.main(["relabel", *argv, "--work", str(tmp_path / "w")]) == 3
    done = (rd / S.RELABEL / RL.DONE).read_text(encoding="utf-8").splitlines()
    assert len(seen) == 2 and [json.loads(x)["key"] for x in done] == seen[:1]
    assert LockInfo.parse(path.read_bytes()).host == "hB"
    path.unlink()
    assert S.main(["relabel", *argv, "--work", str(tmp_path / "w")]) == 0
    assert seen[2:] == S.list_keys(rd)[1:] and S.relabel_left(rd) == []
    assert (tmp_path / "w" / "r1_relabel" / S.STAMP).is_file()


@pytest.mark.cpp
def test_061_r5_build_stops_before_publish_and_resume_skips_filtered(tmp_path, monkeypatch):
    root = tmp_path / "share"
    rows = []
    for i in range(3):
        data = f"game {i}".encode()
        (root / "r").mkdir(parents=True, exist_ok=True)
        (root / "r" / f"g{i}.rep").write_bytes(data)
        rows.append({"src": "dagger", "rel": f"r/g{i}.rep", "sha256": hashlib.sha256(data).hexdigest(), "player_id": 0, "time_limit": None,
                     "teacher": "terran_tp", "plan": ""})
    (root / "list.tsv").write_text("".join(T.manifest_line(x) for x in rows), encoding="utf-8")
    relabel_out(tmp_path / "rl", [{"key": f"{x['sha256']}_0", "status": "filtered", "why": "replay fault (040-R30): x"} for x in rows], {})
    monkeypatch.setattr(B.PlayConfig, "from_env", staticmethod(lambda: None))
    monkeypatch.setattr(RL, "versions", lambda cfg: {})
    calls = []

    def guard_until(n):
        def g():
            calls.append(1)
            return len(calls) < n

        return g

    argv = ["--manifest", str(root / "list.tsv"), "--root", str(root), "--out", str(tmp_path / "out"), "--work", str(tmp_path / "w"),
            "--teacher", str(tmp_path / "rl"), "--publish", str(tmp_path / "pub"), "--stop-on-error"]
    assert B.main(argv, guard=guard_until(2)) == 3
    log = [json.loads(x) for x in (tmp_path / "w" / "build_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(x["i"], x["status"]) for x in log] == [(0, "filtered")]
    with open(tmp_path / "w" / "build_log.jsonl", "ab") as f:
        f.write('{"rel": "투'.encode()[:-1])
    calls.clear()
    assert B.main(argv, guard=guard_until(4)) == 3
    log = [json.loads(x) for x in (tmp_path / "w" / "build_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(x["i"], x["status"]) for x in log[1:]] == [(0, "skipped"), (1, "filtered"), (2, "filtered")]
    assert len(calls) == 4 and not (tmp_path / "pub" / INDEX).exists()


@pytest.mark.cpp
@pytest.mark.host_env
def test_041_r22_relabel_then_build_teacher_end_to_end_resume_048_r7(tmp_path, capsys):
    from test_live_replay_align import live_game

    from uranium import env as uenv
    from uranium.hostd.config import Config, ConfigError
    from uranium.shard import Reader, read_version

    uenv.load()
    try:
        hcfg = Config.from_env(log=lambda *_: None)
        pcfg = B.PlayConfig.from_env()
    except (ConfigError, ShardError) as e:
        pytest.skip(f"no game host environment: {e}")
    hcfg.work_dir = tmp_path / "hostd"
    hcfg.replay_dir = None
    _, rep_bytes = live_game(tmp_path, hcfg)
    root = tmp_path / "share"
    (root / "r1").mkdir(parents=True)
    (root / "r1" / "g1.rep").write_bytes(rep_bytes)
    sha = hashlib.sha256(rep_bytes).hexdigest()
    pids = sorted(p.id for p, _ in rp.parse(rep_bytes).active_players())
    items = [{"src": "dagger", "rel": "r1/g1.rep", "sha256": sha, "player_id": pid, "time_limit": None, "teacher": "terran_tp", "plan": ""}
             for pid in pids]
    lst = root / "list.tsv"
    lst.write_text("".join(T.manifest_line(x) for x in items), encoding="utf-8")
    rows = [RL.Row.parse(x) for x in lst.read_text(encoding="utf-8").splitlines()]
    r = RL.run(rows, root, tmp_path / "rl", tmp_path / "rw", pcfg)
    assert r["left"] == 0 and r["processed"] == {"written": 2}
    labels = B.TeacherLabels(tmp_path / "rl")

    def build(name, extra=(), guard=None, teacher="rl"):
        argv = ["--manifest", str(lst), "--root", str(root), "--out", str(tmp_path / name / "out"), "--work", str(tmp_path / name / "w"),
                "--teacher", str(tmp_path / teacher), "--publish", str(tmp_path / name / "pub"), "--stop-on-error", "--check-rate", "0", *extra]
        return B.main(argv, guard=guard)

    calls = []

    def lost_at_publish():
        calls.append(1)
        return len(calls) < 3

    assert build("cut", ["--limit", "1"]) == 1
    assert build("cut", guard=lost_at_publish) == 3 and len(calls) == 3 and not (tmp_path / "cut" / "pub" / INDEX).exists()
    assert build("cut") == 0
    assert build("whole") == 0
    cut, whole = tmp_path / "cut" / "pub", tmp_path / "whole" / "pub"
    names = sorted(p.name for p in whole.iterdir())
    assert names == sorted(p.name for p in cut.iterdir())
    assert all((cut / n).read_bytes() == (whole / n).read_bytes() for n in names)
    assert read_version(whole) == 2
    rd = Reader(whole)
    assert len(rd.entries) == 2
    for e in rd.entries:
        meta = rd.meta(e)
        lab = labels.label(sha, meta["perspective_player_id"])
        assert e.teacher[1] > 0 and rd.teacher(e) == lab.blob and meta["teacher"] == "terran_tp"
        assert meta["relabel"] == lab.info and set(lab.info) == {"teacher_sha256", "meta_sha256", "kept", "repeats_dropped"}

    lab = labels.label(sha, pids[0])
    other = B.TeacherLabel(lab.blob, {**lab.meta, "perspective_player_id": pids[1]}, lab.info)
    with pytest.raises(ShardError, match="is not this perspective"):
        B.build_perspective(rep_bytes, "dagger", pids[0], None, pcfg, tmp_path / "p", False, teacher="terran_tp", teacher_label=other)
    with pytest.raises(ShardError, match="is not this perspective"):
        B.build_perspective(rep_bytes, "dagger", pids[0], None, pcfg, tmp_path / "p", False, teacher="terran_react", teacher_label=lab)

    shutil.copytree(tmp_path / "rl", tmp_path / "rl2")
    tj = tmp_path / "rl2" / "games" / f"{sha}_{pids[1]}" / "teacher.json"
    m = json.loads(tj.read_bytes())
    m["versions"]["bridge"] = m["versions"]["cpp"] = "other-host-build"
    tj.write_bytes(json.dumps(m, sort_keys=True).encode() + b"\n")
    keys = [f"{sha}_{p}" for p in pids]
    assert B.TeacherLabels(tmp_path / "rl2").stale(keys, RL.versions(pcfg)) == []
    m["versions"]["src"] = "other-source"
    tj.write_bytes(json.dumps(m, sort_keys=True).encode() + b"\n")
    capsys.readouterr()
    with pytest.raises(SystemExit):
        build("stale", teacher="rl2")
    err = capsys.readouterr().err
    assert "another relabel format or source" in err and f"{sha}_{pids[1]} (src)" in err


def test_048_r6_dagger_build_passes_records_only_when_the_round_has_them(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "scan_bytes", fake_scan)
    monkeypatch.setattr(S, "host_ready", lambda: None)
    monkeypatch.setattr(S, "relabel_left", lambda rd: [])
    got = []
    monkeypatch.setattr(B, "main", lambda argv, guard=None: got.append(argv) or 0)
    rd = round_dir(tmp_path, {1: "Finished"})
    S.write_list(rd, tmp_path / "share")
    assert S.build_part(rd, tmp_path / "share", tmp_path / "w1", 0, 1) == 0
    assert got[-1][got[-1].index("--records") + 1] == str(rd)
    info = json.loads((rd / D.INFO).read_text(encoding="utf-8"))
    assert info.pop("decision_records") is True
    (rd / D.INFO).write_text(json.dumps(info), encoding="utf-8")
    assert S.build_part(rd, tmp_path / "share", tmp_path / "w2", 0, 1) == 0 and "--records" not in got[-1]
