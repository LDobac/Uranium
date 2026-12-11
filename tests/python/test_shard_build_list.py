import hashlib
import json
import struct
from collections import Counter

import pytest

from uranium.replay import cmd, container, header
from uranium.shard import ShardError, automation, build, build_list
from uranium.shard.hashlist import write_hash_list


def _replay(serial, names):
    data = bytearray(container.HEADER_SIZE)
    struct.pack_into("<I", data, 1, 9000)
    struct.pack_into("<I", data, 8, serial)
    struct.pack_into("<HH", data, 0x34, 128, 128)
    for index, (pid, name) in enumerate(zip((7, 5, 2), names)):
        offset = 0xA1 + index * 36
        struct.pack_into("<H", data, offset, index)
        data[offset + 4] = pid
        data[offset + 8] = header.KIND_HUMAN
        data[offset + 9] = header.RACE_TERRAN
        data[offset + 11:offset + 11 + len(name)] = name
    commands = tuple(cmd.Cmd(2, pid, cmd.TRAIN, b"\x07\x00") for pid in (7, 5))
    return container.write_legacy(bytes(data), cmd.encode([cmd.Block(2, commands)]), b"MAP")


def _write_automation_lists(root, hashes=(), accounts=()):
    account_list, scanned, stamp = (root / p for p in (automation.ACCOUNT_LIST, automation.SCANNED_LIST, automation.LISTS_STAMP))
    account_list.parent.mkdir(parents=True)
    write_hash_list(account_list, accounts)
    write_hash_list(scanned, hashes)
    stamp.write_text(json.dumps(automation.lists_stamp(account_list, scanned)), encoding="utf-8")


def test_final_build_list_and_ladder_winner_043_r8_040_r20_040_r28_048_r13(tmp_path):
    root, out = tmp_path / "shared", tmp_path / "local"
    ladder = root / automation.RAW / "scr_ladder"
    ladder.mkdir(parents=True)
    community = ladder.with_name("community")
    community.mkdir()
    digests = []
    for i in range(6):
        names = (b"a", "가".encode("cp949"), b"observer") if i < 5 else (b"a", b"a", b"observer")
        data = _replay(i, names)
        (ladder / f"{i}.rep").write_bytes(data)
        digests.append(hashlib.sha256(data).hexdigest())
    (ladder / "bad.rep").write_bytes(b"invalid")
    excluded = _replay(8, (b"a", b"b", b"observer"))
    (community / "excluded.rep").write_bytes(excluded)
    collect = root / build_list.COLLECT
    collect.parent.mkdir()
    records = [
        {"status": "ok", "sha256": digests[0], "winner": "가", "file": "unrelated.rep"},
        {"status": "skipped", "reason": "duplicate", "sha256": digests[0], "winner": "가"},
        {"status": "failed", "sha256": digests[0], "winner": "a"},
        {"status": "ok", "sha256": digests[1], "winner": None},
        {"status": "ok", "sha256": digests[2], "winner": "observer"},
        *({"status": "ok", "sha256": digests[3], "winner": name} for name in ("a", "가")),
        {"status": "ok", "sha256": digests[5], "winner": "a"},
    ]
    collect.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    sha = "a" * 64
    model, teacher, branch = (tmp_path / name for name in ("model.tsv", "teacher.tsv", "branch.tsv"))
    model.write_text(f"self\tr/b.rep\t{sha}\t0\nself\tr/a.rep\t{sha}\t0\n", encoding="utf-8")
    teacher.write_text(f"botgen\tr/t.rep\t{sha}\t0\t14400\t\tterran_tp\t\t\tteacher_v1_below_022_ac3\n", encoding="utf-8")
    branch.write_text(f"branch\tr/f.rep\t{sha}\t0\t14400\t\t\tplan.toml\t{'b' * 64}\tworld_only\t600\t3\n", encoding="utf-8")
    sources = (model, teacher, branch)
    hosts = (("first", 2, 2), ("second", 2, 1))
    _write_automation_lists(root, [*digests, hashlib.sha256(excluded).hexdigest()], [automation.account_key(b"b")])
    report = build_list.make_list(root, sources, out, 3, hosts, 2)
    assert report["ladder"]["raw_files"] == {
        "matched": 1, "no_record": 1, "no_winner": 1, "unmatched": 2, "conflict": 1, "parse_error": 1,
    }
    assert report["excluded"]["scr_ladder"] == {"parse_error": 1}
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    actual = before["all.tsv"].decode("utf-8").splitlines()
    assert [len(line.split("\t")) for line in actual] == [12 if line.startswith("branch\t") else 11 for line in actual]
    rows = list(map(build.Row.parse, actual))
    keys = [(r.src, r.rel, r.player_id) for r in rows]
    assert keys == sorted(keys)
    assert [r.player_id for r in rows if r.sha256 == digests[0]] == [5, 7]
    assert [r.recorded_winner_id for r in rows if r.sha256 == digests[0]] == [5, 5]
    assert all(r.recorded_winner_id is None for r in rows if r.sha256 != digests[0])
    assert rows[0].bc_excluded == "teacher_v1_below_022_ac3" and (rows[1].branch_frame, rows[1].record_delay) == (600, 3)
    assert report["excluded"]["community"] == {"automation_account": 1}
    assert report["ladder"]["emitted_rows"]["matched"] == 2
    assignments = before["parts.tsv"].decode("utf-8").splitlines()[1:]
    assert Counter(line.split("\t")[1] for line in assignments) == {"first": 1, "second": 2}
    assert sum(int(line.split("\t")[3]) for line in assignments) == len(rows)
    (out / "all.tsv.tmp").write_bytes(b"interrupted write")
    build_list.make_list(root, reversed(sources), out, 3, hosts, 1)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert len([r for r in rows if r.src == "self"]) == 2
    with pytest.raises(ShardError, match="must be local"):
        build_list.make_list(root, sources, root / "out", 3, hosts, 1)


@pytest.mark.parametrize("src", ["community", "botgen"])
def test_recorded_ladder_duplicate_joins_other_sources_043_r8(tmp_path, src):
    root, out = tmp_path / "shared", tmp_path / "local"
    (root / automation.RAW).mkdir(parents=True)
    rel = automation.RAW / src / "only.rep"
    (root / rel).parent.mkdir(parents=True)
    data = _replay(1, (b"a", b"b", b"observer"))
    (root / rel).write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    (root / build_list.COLLECT).parent.mkdir()
    record = {"status": "skipped", "reason": "duplicate", "sha256": digest, "winner": "b"}
    (root / build_list.COLLECT).write_text(json.dumps(record) + "\n", encoding="utf-8")
    sources = []
    if src == "botgen":
        manifest = tmp_path / "teacher.tsv"
        manifest.write_text(f"botgen\t{rel.as_posix()}\t{digest}\t7\n", encoding="utf-8")
        sources.append(manifest)
    _write_automation_lists(root, [digest] if src == "community" else [])

    report = build_list.make_list(root, sources, out, 1, build_list.DEFAULT_HOSTS, 1)
    rows = [build.Row.parse(line) for line in (out / "all.tsv").read_text(encoding="utf-8").splitlines()]
    assert [(row.src, row.sha256, row.player_id, row.recorded_winner_id) for row in rows] == (
        [(src, digest, 5, 5), (src, digest, 7, 5)] if src == "community" else [(src, digest, 7, 5)]
    )
    assert report["ladder"]["raw_files"]["matched"] == 0
    assert report["ladder"]["other_source_files"] == {"matched": 1}
    assert report["ladder"]["emitted_rows"] == {"matched": len(rows)}


@pytest.mark.parametrize("damage", [automation.ACCOUNT_LIST, automation.SCANNED_LIST, automation.LISTS_STAMP, "different"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_invalid_automation_lists_preserve_outputs_040_r28(tmp_path, damage, dry_run):
    root, out = tmp_path / "shared", tmp_path / "local"
    (root / automation.RAW).mkdir(parents=True)
    _write_automation_lists(root)
    out.mkdir()
    for name in ("all.tsv", "parts.tsv", "summary.json"):
        (out / name).write_bytes(name.encode("utf-8"))
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    if damage == "different":
        write_hash_list(root / automation.ACCOUNT_LIST, ["a" * 64])
    else:
        (root / damage).unlink()
    with pytest.raises(ShardError, match="040-R28"):
        build_list.make_list(root, [], out, 1, build_list.DEFAULT_HOSTS, 1, dry_run=dry_run)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize(
    ("winner", "outcome", "input_winners", "ladder_winner"),
    [(None, "no_winner", [None, 7], None), ("a", "matched", [7, 7], 7), ("b", "conflict", [None, None], None)],
)
def test_listed_winner_is_preserved_or_compared_043_r8(tmp_path, winner, outcome, input_winners, ladder_winner):
    root, out = tmp_path / "shared", tmp_path / "local"
    rel = automation.RAW / "botgen" / "same.rep"
    ladder = root / automation.RAW / "scr_ladder" / "same.rep"
    ladder.parent.mkdir(parents=True)
    (root / rel).parent.mkdir()
    data = _replay(1, (b"a", b"b", b"observer"))
    (root / rel).write_bytes(data)
    ladder.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    _write_automation_lists(root, [digest])
    collect = root / build_list.COLLECT
    collect.parent.mkdir()
    collect.write_text(json.dumps({"status": "ok", "sha256": digest, "winner": winner}) + "\n", encoding="utf-8")
    manifest = tmp_path / "model.tsv"
    manifest.write_text(
        f"botgen\t{rel.as_posix()}\t{digest}\t5\n"
        f"botgen\t{rel.as_posix()}\t{digest}\t7\t\t7\n",
        encoding="utf-8",
    )

    report = build_list.make_list(root, [manifest], out, 1, build_list.DEFAULT_HOSTS, 1)
    rows = [build.Row.parse(line) for line in (out / "all.tsv").read_text(encoding="utf-8").splitlines()]
    assert [row.recorded_winner_id for row in rows if row.src == "botgen"] == input_winners
    assert [row.recorded_winner_id for row in rows if row.src == "scr_ladder"] == [ladder_winner] * 2
    assert report["ladder"]["other_source_files"] == {outcome: 1}
    assert report["ladder"]["raw_files"][outcome] == 1
    assert report["ladder"]["emitted_rows"] == {outcome: 4}


@pytest.mark.parametrize("existing_outputs", [False, True])
def test_no_automation_lists_diagnostic_writes_nothing_040_r28(tmp_path, capsys, existing_outputs):
    root, out = tmp_path / "shared", tmp_path / "local"
    ladder = root / automation.RAW / "scr_ladder" / "sample.rep"
    ladder.parent.mkdir(parents=True)
    data = _replay(1, (b"a", b"b", b"observer"))
    ladder.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    collect = root / build_list.COLLECT
    collect.parent.mkdir()
    collect.write_text(json.dumps({"status": "ok", "sha256": digest, "winner": "b"}) + "\n", encoding="utf-8")
    model, empty = tmp_path / "model.tsv", tmp_path / "empty.tsv"
    model.write_text(f"self\tsample.rep\t{'a' * 64}\t5\n", encoding="utf-8")
    empty.touch()
    before = {}
    if existing_outputs:
        out.mkdir()
        before = {name: name.encode("utf-8") for name in ("all.tsv", "parts.tsv", "summary.json")}
        for name, content in before.items():
            (out / name).write_bytes(content)
    args = ["--root", str(root), "--model", str(model), "--teacher", str(empty), "--branch", str(empty),
            "--out", str(out), "--parts", "1", "--jobs", "1"]

    assert build_list.main([*args, "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["diagnostic_only"] is True and report["automation_lists"] is None
    assert "manifest_sha256" not in report and "parts_sha256" not in report
    assert report["rows"] == 1 and report["sources"]["scr_ladder"] == {"raw_files": 1, "rows": 0}
    assert report["excluded"]["scr_ladder"] == {"automation_lists_missing": 1}
    assert report["ladder"]["raw_files"]["matched"] == 1 and report["ladder"]["emitted_rows"] == {}
    with pytest.raises(SystemExit) as err:
        build_list.main(args)
    assert err.value.code == 2 and "040-R28" in capsys.readouterr().err
    assert out.exists() == existing_outputs
    if existing_outputs:
        assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_collect_snapshot_partial_tail_043_r8(tmp_path):
    path = tmp_path / "collect.jsonl"
    path.write_bytes(b'{"status":"failed"}\n{"status":')
    assert build_list.collect_winners(path, dry_run=True) == ({}, 1)
    with pytest.raises(ShardError, match="line 2"):
        build_list.collect_winners(path, dry_run=False)
