import hashlib
import json
import struct
from types import SimpleNamespace

import pytest

from uranium import replay as rp
from uranium.replay import cmd, container, header
from uranium.shard import ShardError
from uranium.shard import automation as au
from uranium.shard import build as B
from uranium.shard.hashlist import read_hash_list, write_hash_list

ORDER = bytes([64, 0, 64, 0, 0, 0, 0xE4, 0, 0])


def _c(frame, op, data, player=0):
    return cmd.Cmd(frame, player, op, bytes(data))


def _sel(frame, tags, player=0):
    return _c(frame, cmd.SELECT, [len(tags)] + [b for t in tags for b in struct.pack("<H", t)], player)


def _sel121(frame, tags, player=0):
    return _c(frame, cmd.SELECT_121, [len(tags)] + [b for t in tags for b in struct.pack("<HH", t, 0)], player)


def _fan(frame, sizes, order=ORDER, op=cmd.RIGHT_CLICK, sel=_sel, player=0, first=100):
    out, t = [], first
    for n in sizes:
        out.append(sel(frame, list(range(t, t + n)), player))
        out.append(_c(frame, op, order, player))
        t += n
    return out


def test_definition_a_any_selection_size_040_r28():
    assert au.hit_frames(_fan(5, [12, 1])) == [5]
    assert au.hit_frames(_fan(5, [6, 6])) == []
    assert au.hit_frames(_fan(5, [6, 7])) == [5]
    assert au.hit_frames(_fan(5, [1] * 13)) == [5]
    assert au.hit_frames(_fan(5, [1] * 12)) == []
    assert au.hit_frames(_fan(5, [13])) == []
    assert au.hit_frames(_fan(5, [12, 12], first=100)[:2] + _fan(5, [12], first=100)) == []
    assert au.hit_frames(_fan(5, [12, 12, 12], sel=_sel121, op=cmd.RIGHT_CLICK_121, order=bytes(11))) == [5]


def test_definition_a_same_order_bytes_and_select_reset_040_r28():
    other = bytes([96, 0, 64, 0, 0, 0, 0xE4, 0, 0])
    assert au.hit_frames(_fan(5, [12])[:2] + _fan(5, [1], order=other, first=200)) == []
    split = _fan(5, [12]) + _fan(6, [1], first=200)
    assert au.hit_frames(split) == []
    reset = _fan(5, [12]) + [_sel(5, [200]), _c(5, cmd.HOTKEY, [1, 0]), _c(5, cmd.RIGHT_CLICK, ORDER)]
    assert au.hit_frames(reset) == []
    added = _fan(5, [12]) + [_sel(5, [200]), _c(5, cmd.SELECT_ADD, [1, 201, 0]), _c(5, cmd.RIGHT_CLICK, ORDER)]
    assert au.hit_frames(added) == []
    for op, data in ((cmd.SELECT_REMOVE, [1, 100, 0]), (cmd.SELECT_ADD_121, [1, 201, 0, 0, 0]), (cmd.SELECT_REMOVE_121, [1, 100, 0, 0, 0])):
        assert au.hit_frames(_fan(5, [12]) + [_sel(5, [200]), _c(5, op, data), _c(5, cmd.RIGHT_CLICK, ORDER)]) == []
    kept = _fan(5, [12]) + [_sel(5, [200]), _c(5, cmd.TRAIN, [0x07, 0]), _c(5, cmd.RIGHT_CLICK, ORDER)]
    assert au.hit_frames(kept) == [5]
    targeted = _fan(5, [7, 7], op=cmd.TARGETED_ORDER, order=bytes(10))
    assert au.hit_frames(targeted) == [5]


def test_frame_threshold_three_k152_040_r28():
    two = _fan(10, [12, 1]) + _fan(20, [12, 1])
    three = two + _fan(30, [12, 1])
    assert not au.suspect(au.hit_frames(two))
    assert au.suspect(au.hit_frames(three))
    assert au.MIN_FRAMES == 3


def _rep_bytes(names, cmds, frames=2000, races=None):
    h = bytearray(container.HEADER_SIZE)
    h[1:5] = struct.pack("<I", frames)
    h[0x34:0x38] = struct.pack("<HH", 128, 128)
    h[0x61:0x65] = b"zzzz"
    for i, name in enumerate(names):
        o = 0xA1 + 36 * i
        struct.pack_into("<H", h, o, i)
        h[o + 4] = i
        h[o + 8] = header.KIND_HUMAN
        h[o + 9] = (races or [header.RACE_TERRAN] * len(names))[i]
        h[o + 11:o + 11 + len(name)] = name
    by_frame = {}
    for c in cmds:
        by_frame.setdefault(c.frame, []).append(c)
    blocks = [cmd.Block(f, tuple(by_frame[f])) for f in sorted(by_frame)]
    return container.write_legacy(bytes(h), cmd.encode(blocks), b"MAP")


def _game(names, macro=(), frames=(10, 20, 30)):
    cmds = [_c(1, cmd.TRAIN, [0x07, 0], p) for p in range(len(names))]
    for p in macro:
        for f in frames:
            cmds += _fan(f, [12, 1], player=p, first=100 + 20 * p)
    return _rep_bytes(names, cmds)


def test_scan_bytes_all_human_players_k383_040_r28():
    data = _game([b"alice", b"bob"], macro=[1])
    out = au.scan_bytes(data)
    assert out["sha256"] == hashlib.sha256(data).hexdigest()
    assert [(p["id"], p["account"], p["hit_frames"]) for p in out["players"]] == [
        (0, hashlib.sha256("alice".encode("utf-8")).hexdigest(), []), (1, au.account_key(b"bob"), [10, 20, 30])]
    assert "error" in au.scan_bytes(b"\0" * 10)


def _raw(tmp_path):
    raw = tmp_path / "raw"
    games = {
        "scr_ladder/a.rep": _game([b"m1", b"c1"], macro=[0]),
        "scr_ladder/b.rep": _game([b"c2", b"c3"]),
        "scr_ladder/sub/c.rep": _game([b"c4", b"m2"], macro=[1]),
        "scr_ladder/d.REP": _game([b"c5", b"m3"], macro=[1], frames=(10, 20)),
        "stardata/e.rep": _game([b"m4", b"c6"], macro=[0]),
        "stardata/bad.rep": b"\0" * 10,
        "stardata/notes.txt": b"x",
        "botgen/f.rep": _game([b"bot", b"c7"], macro=[0]),
    }
    for rel, b in games.items():
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        (raw / rel).write_bytes(b)
    return raw


def _outputs(work, lst, scanned):
    return [(work / n).read_bytes() for n in (au.FLAGGED, au.SUMMARY)] + [lst.read_bytes(), scanned.read_bytes()]


def _run(raw, tmp_path, name, jobs=1, only=None, limit=None):
    return au.scan(raw, tmp_path / f"w_{name}", tmp_path / f"{name}.txt", tmp_path / f"{name}_scanned.txt", jobs, only, limit)


@pytest.mark.cpp
def test_scan_list_and_resume_equals_full_040_r28(tmp_path):
    raw = _raw(tmp_path)
    full = _run(raw, tmp_path, "full")
    assert read_hash_list(tmp_path / "full.txt") == {au.account_key(n) for n in (b"m1", b"m2", b"m4")}
    assert full["files"] == 6 and full["by_source"]["stardata"]["errors"] == 1 and "botgen" not in full["by_source"]
    shas = {hashlib.sha256((raw / r).read_bytes()).hexdigest() for r in
            ("scr_ladder/a.rep", "scr_ladder/b.rep", "scr_ladder/sub/c.rep", "scr_ladder/d.REP", "stardata/e.rep", "stardata/bad.rep")}
    assert read_hash_list(tmp_path / "full_scanned.txt") == shas
    flagged = [json.loads(x) for x in (tmp_path / "w_full" / au.FLAGGED).read_text().splitlines()]
    assert [(f["rel"], f["player_id"], f["hit_frames"]) for f in flagged] == [
        ("scr_ladder/a.rep", 0, [10, 20, 30]), ("scr_ladder/sub/c.rep", 1, [10, 20, 30]), ("stardata/e.rep", 0, [10, 20, 30])]
    assert _run(raw, tmp_path, "cut", limit=2) is None and not (tmp_path / "cut.txt").exists()
    with open(tmp_path / "w_cut" / au.SCAN, "ab") as f:
        f.write(b'{"rel": "scr_ladder/b.r')
    assert _run(raw, tmp_path, "cut", limit=1) is None
    assert _run(raw, tmp_path, "cut", jobs=2) == full
    assert _outputs(tmp_path / "w_cut", tmp_path / "cut.txt", tmp_path / "cut_scanned.txt") == _outputs(
        tmp_path / "w_full", tmp_path / "full.txt", tmp_path / "full_scanned.txt")
    lines = (tmp_path / "w_cut" / au.SCAN).read_text().splitlines()
    assert len(lines) == 6 and len({json.loads(x)["rel"] for x in lines}) == 6


@pytest.mark.cpp
def test_partial_sources_never_shrink_the_list_040_r28(tmp_path):
    raw = _raw(tmp_path)
    _run(raw, tmp_path, "s")
    before = read_hash_list(tmp_path / "s.txt")
    (raw / "scr_ladder/new.rep").write_bytes(_game([b"m5", b"c8"], macro=[0]))
    out = _run(raw, tmp_path, "s", only=["scr_ladder"])
    assert out["files"] == 7 and read_hash_list(tmp_path / "s.txt") == before | {au.account_key(b"m5")}
    (raw / "stardata/new.rep").write_bytes(_game([b"m6", b"c9"], macro=[0]))
    (raw / "scr_ladder/new2.rep").write_bytes(_game([b"c10", b"c11"]))
    assert _run(raw, tmp_path, "s", only=["scr_ladder"]) is None
    assert read_hash_list(tmp_path / "s.txt") == before | {au.account_key(b"m5")}
    assert _run(raw, tmp_path, "s", only=["stardata"])["files"] == 9
    assert au.account_key(b"m6") in read_hash_list(tmp_path / "s.txt")


@pytest.mark.cpp
def test_changed_file_is_scanned_again_040_r28(tmp_path):
    import os

    raw = _raw(tmp_path)
    _run(raw, tmp_path, "c")
    p = raw / "scr_ladder/b.rep"
    p.write_bytes(_game([b"c2", b"m7"], macro=[1]))
    os.utime(p, ns=(1, 1))
    _run(raw, tmp_path, "c")
    assert au.account_key(b"m7") in read_hash_list(tmp_path / "c.txt")
    done = au.read_scan(tmp_path / "w_c" / au.SCAN)
    assert done["scr_ladder/b.rep"]["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.cpp
def test_scan_refuses_other_definition_040_r28(tmp_path):
    raw = _raw(tmp_path)
    work = tmp_path / "w_x"
    work.mkdir()
    (work / au.SCAN_META).write_text(json.dumps({"definition": au.DEFINITION}), encoding="utf-8")
    with pytest.raises(SystemExit, match="new --work"):
        _run(raw, tmp_path, "x")


def test_scan_cli_human_sources_only_040_r14(tmp_path):
    with pytest.raises(SystemExit):
        au.main(["--root", str(tmp_path), "--sources", "botgen"])


def test_account_key_utf8_name_k383_040_r28():
    name = "테란"
    assert au.account_key(name.encode("utf-8")) == au.account_key(name.encode("cp949")) == hashlib.sha256(name.encode("utf-8")).hexdigest()


def _build(data, src="scr_ladder", pid=0, accounts=frozenset()):
    folder = SimpleNamespace(done=lambda: set())
    return B.build_perspective(data, src, pid, folder, None, None, False, accounts=accounts)


def test_build_excludes_listed_account_before_play_040_r28():
    data = _game([b"clean", b"listed"])
    assert _build(data, accounts=frozenset({au.account_key(b"listed")})) == {
        "status": "filtered", "why": "automation suspect account in the game (040-R28)"}
    assert _build(data, pid=1, accounts=frozenset({au.account_key(b"listed")}))["status"] == "filtered"
    with pytest.raises(ShardError, match="account list"):
        _build(data, accounts=None)
    with pytest.raises(ShardError, match="rescan"):
        _build(_game([b"clean", b"stale"], macro=[1]))
    with pytest.raises(ShardError, match="rescan"):
        _build(_game([b"stale", b"clean"], macro=[0]), src="stardata")


class _Played(Exception):
    pass


def test_bot_source_not_checked_040_r28(tmp_path, monkeypatch):
    def play(*a, **k):
        raise _Played

    monkeypatch.setattr(B, "play", play)
    folder = SimpleNamespace(done=lambda: set())
    data = _game([b"bot", b"listed"], macro=[0, 1])
    for accounts in (None, frozenset({au.account_key(b"listed")})):
        with pytest.raises(_Played):
            B.build_perspective(data, "botgen", 0, folder, None, tmp_path / "p", False, accounts=accounts)


def test_build_main_needs_lists_for_human_rows_040_r28(tmp_path, monkeypatch):
    for k in ("URANIUM_BWAPI_DIR", "URANIUM_BRIDGE_LIB", "URANIUM_DATA_DIR"):
        monkeypatch.setenv(k, str(tmp_path))
    man = tmp_path / "m.tsv"

    def run(src, n, sha="0" * 64):
        man.write_text("\t".join([src, "x.rep", sha, "0"]) + "\n", encoding="utf-8")
        B.main(["--manifest", str(man), "--root", str(tmp_path), "--out", str(tmp_path / f"o{n}"), "--work", str(tmp_path / f"w{n}")])
        return [json.loads(x) for x in (tmp_path / f"w{n}" / "build_log.jsonl").read_text(encoding="utf-8").splitlines()]

    assert [d["status"] for d in run("botgen", 0)] == ["error"]
    (tmp_path / au.ACCOUNT_LIST).parent.mkdir(parents=True)
    write_hash_list(tmp_path / au.ACCOUNT_LIST, [])
    with pytest.raises(SystemExit):
        run("scr_ladder", 1)
    write_hash_list(tmp_path / au.SCANNED_LIST, ["1" * 64])
    log = run("scr_ladder", 2)
    assert [d["status"] for d in log] == ["error"] and "not in the automation scan" in log[0]["why"]
    log = run("scr_ladder", 3, "1" * 64)
    assert [d["status"] for d in log] == ["error"] and "FileNotFoundError" in log[0]["why"]


def test_parse_matches_scan_cmds_040_r28():
    data = _game([b"a", b"b"], macro=[0, 1])
    rep = rp.parse(data)
    assert au.player_hits(rep) == {0: [10, 20, 30], 1: [10, 20, 30]}
