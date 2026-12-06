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
    branch.write_text(f"branch\tr/f.rep\t{sha}\t0\t14400\t\t\tplan.toml\t{'b' * 64}\tworld_only\t600\n", encoding="utf-8")
    sources = (model, teacher, branch)
    hosts = (("first", 2, 2), ("second", 2, 1))
    report = build_list.make_list(root, sources, out, 3, hosts, 1, dry_run=True)
    assert report["rows"] == 4
    assert report["ladder"]["raw_files"] == {
        "matched": 1, "no_record": 1, "no_winner": 1, "unmatched": 2, "conflict": 1, "parse_error": 1,
    }
    assert report["excluded"]["scr_ladder"] == {"automation_lists_missing": 6, "parse_error": 1}
    assert report["excluded"]["community"] == {"automation_lists_missing": 1}
    accounts, scanned, stamp = (root / p for p in (automation.ACCOUNT_LIST, automation.SCANNED_LIST, automation.LISTS_STAMP))
    accounts.parent.mkdir(parents=True)
    write_hash_list(accounts, [automation.account_key(b"b")])
    write_hash_list(scanned, [*digests, hashlib.sha256(excluded).hexdigest()])
    stamp.write_text(json.dumps(automation.lists_stamp(accounts, scanned)), encoding="utf-8")
    report = build_list.make_list(root, sources, out, 3, hosts, 2)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    actual = before["all.tsv"].decode("utf-8").splitlines()
    assert all(len(line.split("\t")) == 11 for line in actual)
    rows = list(map(build.Row.parse, actual))
    keys = [(r.src, r.rel, r.player_id) for r in rows]
    assert keys == sorted(keys)
    assert [r.player_id for r in rows if r.sha256 == digests[0]] == [5, 7]
    assert [r.recorded_winner_id for r in rows if r.sha256 == digests[0]] == [5, 5]
    assert all(r.recorded_winner_id is None for r in rows if r.sha256 != digests[0])
    assert rows[0].bc_excluded == "teacher_v1_below_022_ac3" and rows[1].branch_frame == 600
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


def test_collect_snapshot_partial_tail_043_r8(tmp_path):
    path = tmp_path / "collect.jsonl"
    path.write_bytes(b'{"status":"failed"}\n{"status":')
    assert build_list.collect_winners(path, dry_run=True) == ({}, 1)
    with pytest.raises(ShardError, match="line 2"):
        build_list.collect_winners(path, dry_run=False)
