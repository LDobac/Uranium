import hashlib
import json
import os
import shutil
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
_LONG = 30000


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


def _rep_bytes(names, cmds, frames=2000, races=None, start=0):
    h = bytearray(container.HEADER_SIZE)
    h[1:5] = struct.pack("<I", frames)
    h[8:12] = struct.pack("<I", start)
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
        "scr_ladder/e.rep": _bot_game([b"c12", b"b1"]),
        "stardata/e.rep": _game([b"m4", b"c6"], macro=[0]),
        "stardata/g.rep": _bot_game([b"c13", b"b2"]),
        "stardata/bad.rep": b"\0" * 10,
        "stardata/notes.txt": b"x",
        "botgen/f.rep": _game([b"bot", b"c7"], macro=[0]),
    }
    for rel, b in games.items():
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        (raw / rel).write_bytes(b)
    return raw


def _bot_game(names):
    return _rep_bytes(names, [_c(1, cmd.TRAIN, [0x07, 0], p) for p in (0, 1)] + _bot(1), frames=_LONG)


def _outputs(work, lst, scanned):
    return [(work / n).read_bytes() for n in (au.FLAGGED, au.SUMMARY)] + [lst.read_bytes(), scanned.read_bytes()]


def _run(raw, tmp_path, name, jobs=1, only=None, limit=None):
    return au.scan(raw, tmp_path / f"w_{name}", tmp_path / f"{name}.txt", tmp_path / f"{name}_scanned.txt", jobs, only, limit)


@pytest.mark.cpp
def test_scan_list_and_resume_equals_full_040_r28(tmp_path):
    raw = _raw(tmp_path)
    full = _run(raw, tmp_path, "full")
    assert read_hash_list(tmp_path / "full.txt") == {au.account_key(n) for n in (b"m1", b"m2", b"m4", b"b1")}
    assert full["files"] == 8 and full["by_source"]["stardata"]["errors"] == 1 and "botgen" not in full["by_source"]
    shas = {hashlib.sha256((raw / r).read_bytes()).hexdigest() for r in
            ("scr_ladder/a.rep", "scr_ladder/b.rep", "scr_ladder/sub/c.rep", "scr_ladder/d.REP", "scr_ladder/e.rep", "stardata/e.rep",
             "stardata/bad.rep", "stardata/g.rep")}
    assert read_hash_list(tmp_path / "full_scanned.txt") == shas
    flagged = [json.loads(x) for x in (tmp_path / "w_full" / au.FLAGGED).read_text().splitlines()]
    assert [(f["rel"], f["player_id"], f["rules"], f["hit_frames"]) for f in flagged] == [
        ("scr_ladder/a.rep", 0, ["A"], [10, 20, 30]), ("scr_ladder/e.rep", 1, ["C1", "C2"], []),
        ("scr_ladder/sub/c.rep", 1, ["A"], [10, 20, 30]), ("stardata/e.rep", 0, ["A"], [10, 20, 30])]
    assert full["by_source"]["scr_ladder"]["by_rule"] == {"A": 2, "C1": 1, "C2": 1}
    assert full["by_source"]["stardata"]["by_rule"] == {"A": 1, "C1": 0, "C2": 0}
    assert _run(raw, tmp_path, "cut", limit=2) is None and not (tmp_path / "cut.txt").exists()
    with open(tmp_path / "w_cut" / au.SCAN, "ab") as f:
        f.write(b'{"rel": "scr_ladder/b.r')
    assert _run(raw, tmp_path, "cut", limit=1) is None
    assert _run(raw, tmp_path, "cut", jobs=2) == full
    assert _outputs(tmp_path / "w_cut", tmp_path / "cut.txt", tmp_path / "cut_scanned.txt") == _outputs(
        tmp_path / "w_full", tmp_path / "full.txt", tmp_path / "full_scanned.txt")
    lines = (tmp_path / "w_cut" / au.SCAN).read_text().splitlines()
    assert len(lines) == 8 and len({json.loads(x)["rel"] for x in lines}) == 8


@pytest.mark.cpp
def test_partial_sources_never_shrink_the_list_040_r28(tmp_path):
    raw = _raw(tmp_path)
    _run(raw, tmp_path, "s")
    before = read_hash_list(tmp_path / "s.txt")
    (raw / "scr_ladder/new.rep").write_bytes(_game([b"m5", b"c8"], macro=[0]))
    out = _run(raw, tmp_path, "s", only=["scr_ladder"])
    assert out["files"] == 9 and read_hash_list(tmp_path / "s.txt") == before | {au.account_key(b"m5")}
    (raw / "stardata/new.rep").write_bytes(_game([b"m6", b"c9"], macro=[0]))
    (raw / "scr_ladder/new2.rep").write_bytes(_game([b"c10", b"c11"]))
    assert _run(raw, tmp_path, "s", only=["scr_ladder"]) is None
    assert read_hash_list(tmp_path / "s.txt") == before | {au.account_key(b"m5")}
    assert _run(raw, tmp_path, "s", only=["stardata"])["files"] == 11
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
    v2 = {"definition": "040-R28 A: orders>=2, units>12, frames>=3", "account": au.ACCOUNT_RULE, "record": 2}
    (work / au.SCAN_META).write_text(json.dumps(v2), encoding="utf-8")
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


@pytest.mark.cpp
def test_build_main_needs_lists_for_human_rows_040_r28(tmp_path, monkeypatch):
    for k in ("URANIUM_BWAPI_DIR", "URANIUM_BRIDGE_LIB", "URANIUM_DATA_DIR"):
        monkeypatch.setenv(k, str(tmp_path))
    man = tmp_path / "m.tsv"
    data = _game([b"a", b"b"])
    (tmp_path / "x.rep").write_bytes(data)
    real = hashlib.sha256(data).hexdigest()

    def run(src, n, sha=real):
        man.write_text("\t".join([src, "x.rep", sha, "0"]) + "\n", encoding="utf-8")
        B.main(["--manifest", str(man), "--root", str(tmp_path), "--out", str(tmp_path / f"o{n}"), "--work", str(tmp_path / f"w{n}")])
        return [json.loads(x) for x in (tmp_path / f"w{n}" / "build_log.jsonl").read_text(encoding="utf-8").splitlines()]

    (tmp_path / au.ACCOUNT_LIST).parent.mkdir(parents=True)
    write_hash_list(tmp_path / au.ACCOUNT_LIST, [])
    with pytest.raises(SystemExit):
        run("scr_ladder", 1)
    write_hash_list(tmp_path / au.SCANNED_LIST, ["1" * 64])
    with pytest.raises(SystemExit):
        run("scr_ladder", 4)
    _lists(tmp_path, scanned=["1" * 64])
    log = run("scr_ladder", 2)
    assert [d["status"] for d in log] == ["error"] and "not in the automation scan" in log[0]["why"]


def _lists(root, accounts=(), scanned=()):
    (root / au.ACCOUNT_LIST).parent.mkdir(parents=True, exist_ok=True)
    write_hash_list(root / au.ACCOUNT_LIST, accounts)
    write_hash_list(root / au.SCANNED_LIST, scanned)
    (root / au.LISTS_STAMP).write_text(json.dumps(au.lists_stamp(root / au.ACCOUNT_LIST, root / au.SCANNED_LIST)), encoding="utf-8")


def _cutover(tmp_path, monkeypatch):
    from uranium import env

    data = _rep_bytes([b"human", b"bot"], _human(0) + [_c(1, cmd.TRAIN, [0x07, 0], 1)] + _bot(1), frames=_LONG)
    (tmp_path / "x.rep").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(B, "content_keys", lambda rows, *a, **k: {r.sha256: None for r in rows})
    monkeypatch.setattr(env, "load", lambda *a: None)
    monkeypatch.setattr(B.PlayConfig, "from_env", staticmethod(lambda: None))
    seen = []

    def fake(data, src, pid, folder, *a, accounts=None, **k):
        seen.append(None if accounts is None else au.account_key(b"bot") in accounts)
        if (hashlib.sha256(data).hexdigest(), pid) in folder.done():
            return {"status": "done"}
        from shard_kit import perspective

        folder.append(perspective(hashlib.sha256(data).digest(), pid, src=src))
        return {"status": "written"}

    monkeypatch.setattr(B, "build_perspective", fake)

    def run(src, out, work, *extra):
        man = tmp_path / "m.tsv"
        man.write_text("\t".join([src, "x.rep", sha, "0"]) + "\n", encoding="utf-8")
        return B.main(["--manifest", str(man), "--root", str(tmp_path), "--out", str(tmp_path / out), "--work", str(tmp_path / work),
                       "--retry-skipped", *extra])

    return sha, seen, run


def test_cutover_same_out_and_work_path_k414_040_r28(tmp_path, monkeypatch):
    sha, seen, run = _cutover(tmp_path, monkeypatch)
    _lists(tmp_path, scanned=[sha])
    run("scr_ladder", "same", "same")
    run("scr_ladder", "same", "same")
    _lists(tmp_path, accounts=[au.account_key(b"bot")], scanned=[sha])
    with pytest.raises(SystemExit):
        run("scr_ladder", "same", "same")
    (tmp_path / "same" / au.STAMP_NAME).unlink()
    with pytest.raises(SystemExit):
        run("scr_ladder", "same", "same")
    (tmp_path / "same" / "build_log.jsonl").unlink()
    with pytest.raises(SystemExit):
        run("scr_ladder", "same", "same")
    assert seen == [False, False]


def test_cutover_bot_manifest_on_human_folder_k414_040_r28(tmp_path, monkeypatch):
    sha, seen, run = _cutover(tmp_path, monkeypatch)
    _lists(tmp_path, scanned=[sha])
    run("scr_ladder", "o", "w")
    _lists(tmp_path, accounts=[au.account_key(b"bot")], scanned=[sha])
    with pytest.raises(SystemExit):
        run("botgen", "o", "w")
    for d in ("o", "w"):
        (tmp_path / d / au.STAMP_NAME).unlink()
    with pytest.raises(SystemExit):
        run("botgen", "o", "w")
    shutil.rmtree(tmp_path / "w")
    (tmp_path / "w").mkdir()
    with pytest.raises(SystemExit):
        run("botgen", "o", "w")
    assert B.human_entries(tmp_path / "o") == 1
    assert run("botgen", "o2", "w2") == 0 and B.human_entries(tmp_path / "o2") == 0
    assert run("botgen", "o2", "w2", "--publish", str(tmp_path / "pub")) == 0
    assert json.loads((tmp_path / "pub" / "publish.json").read_text(encoding="utf-8"))["automation_lists"] is None
    assert seen == [False, None, None]


def test_lists_read_once_for_check_and_use_k414_040_r28(tmp_path, monkeypatch):
    import pathlib

    sha, seen, run = _cutover(tmp_path, monkeypatch)
    _lists(tmp_path, scanned=[sha])
    target = (tmp_path / au.ACCOUNT_LIST).resolve()
    swapped = (au.account_key(b"bot") + "\n").encode()
    real = pathlib.Path.read_bytes
    reads = []

    def read_bytes(self):
        if self.resolve() == target:
            reads.append(1)
            return real(self) if len(reads) == 1 else swapped
        return real(self)

    def read_text(self, *a, **k):
        assert self.resolve() != target
        return real(self).decode(k.get("encoding") or (a[0] if a else "utf-8"))

    monkeypatch.setattr(pathlib.Path, "read_bytes", read_bytes)
    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    run("scr_ladder", "o", "w")
    assert reads == [1] and seen == [False]
    with pytest.raises(au.ShardError, match="accounts_sha256"):
        au.load_lists(tmp_path / au.ACCOUNT_LIST, tmp_path / au.SCANNED_LIST, tmp_path / au.LISTS_STAMP)
    assert len(reads) == 2


def test_build_refuses_resume_with_other_lists_k414_040_r28(tmp_path, monkeypatch):
    from uranium import env

    data = _rep_bytes([b"human", b"bot"], _human(0) + [_c(1, cmd.TRAIN, [0x07, 0], 1)] + _bot(1), frames=_LONG)
    (tmp_path / "x.rep").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    man = tmp_path / "m.tsv"
    man.write_text("\t".join(["scr_ladder", "x.rep", sha, "0"]) + "\n", encoding="utf-8")
    monkeypatch.setattr(B, "content_keys", lambda rows, *a, **k: {r.sha256: None for r in rows})
    monkeypatch.setattr(env, "load", lambda *a: None)
    monkeypatch.setattr(B.PlayConfig, "from_env", staticmethod(lambda: None))
    seen = []

    def fake(data, src, pid, folder, *a, accounts=None, **k):
        seen.append(au.account_key(b"bot") in accounts)
        if (hashlib.sha256(data).hexdigest(), pid) in folder.done():
            return {"status": "done"}
        from shard_kit import perspective

        folder.append(perspective(hashlib.sha256(data).digest(), pid, src=src))
        return {"status": "written"}

    monkeypatch.setattr(B, "build_perspective", fake)

    def run(n):
        B.main(["--manifest", str(man), "--root", str(tmp_path), "--out", str(tmp_path / f"o{n}"), "--work", str(tmp_path / f"w{n}"),
                "--retry-skipped"])

    _lists(tmp_path, scanned=[sha])
    run(0)
    run(0)
    assert seen == [False, False]
    _lists(tmp_path, accounts=[au.account_key(b"bot")], scanned=[sha])
    with pytest.raises(SystemExit):
        run(0)
    (tmp_path / "o0" / au.STAMP_NAME).unlink()
    with pytest.raises(SystemExit):
        run(0)
    shutil.rmtree(tmp_path / "w0")
    (tmp_path / "w0").mkdir()
    with pytest.raises(SystemExit):
        run(0)
    run(1)
    assert seen == [False, False, True]
    stamp = json.loads((tmp_path / "o1" / au.STAMP_NAME).read_text(encoding="utf-8"))
    assert stamp == au.lists_stamp(tmp_path / au.ACCOUNT_LIST, tmp_path / au.SCANNED_LIST) and stamp["definition"] == au.DEFINITION
    write_hash_list(tmp_path / au.ACCOUNT_LIST, [])
    with pytest.raises(SystemExit):
        run(2)
    (tmp_path / au.LISTS_STAMP).write_text(json.dumps({**stamp, "definition": "040-R28 A: orders>=2, units>12, frames>=3"}), encoding="utf-8")
    with pytest.raises(au.ShardError, match="definition"):
        au.check_lists(tmp_path / au.ACCOUNT_LIST, tmp_path / au.SCANNED_LIST, tmp_path / au.LISTS_STAMP)


def test_parse_matches_scan_cmds_040_r28():
    data = _game([b"a", b"b"], macro=[0, 1])
    rep = rp.parse(data)
    assert au.player_hits(rep) == {0: [10, 20, 30], 1: [10, 20, 30]}


def _saves(start):
    cmds = [_c(1, cmd.TRAIN, [0x07, 0], p) for p in range(2)]
    for f in (10, 20, 30):
        cmds += _fan(f, [12, 1], player=1, first=120)
    full = _rep_bytes([b"a", b"b"], cmds, start=start)
    chat = _c(15, cmd.CHAT, bytes(81), 1)
    again = _rep_bytes([b"a", b"b"], cmds + [chat, _c(40, cmd.LEAVE_GAME, [1], 0)], frames=2100, start=start)
    part = _rep_bytes([b"a", b"b"], [c for c in cmds if c.frame < 20] + [_c(12, cmd.CHAT, bytes(81), 0), _c(19, cmd.LEAVE_GAME, [1], 1)],
                      frames=900, start=start)
    return full, again, part


@pytest.mark.cpp
def test_game_key_table_and_kept_copy_040_r20(tmp_path):
    full, again, part = _saves(7)
    other = _saves(8)[0]
    bad = bytes(10)
    kf, ka, kp, ko = (B.game_key(x) for x in (full, again, part, other))
    assert again != full and kf == ka and kp.ident == kf.ident and kp.cmd_len < kf.cmd_len and ko.ident != kf.ident
    assert B.game_key(bad) is None
    files = {"full.rep": full, "again.rep": again, "part.rep": part, "other.rep": other, "bad.rep": bad}
    for k, v in files.items():
        (tmp_path / k).write_bytes(v)
    sha = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    srcs = {"full.rep": "stardata", "again.rep": "community", "part.rep": "personal", "other.rep": "stardata", "bad.rep": "community"}
    rows = [B.Row(srcs[k], k, sha[k].upper() if k == "part.rep" else sha[k], 0) for k in files]
    cache = tmp_path / "keys.tsv"
    B.content_keys(rows[:1], tmp_path, cache)
    assert cache.read_text(encoding="utf-8").splitlines()[0] == B.content_keys_tag()
    with open(cache, "a", encoding="utf-8") as f:
        f.write(sha["again.rep"] + "\tab")
    keys = B.content_keys(rows, tmp_path, cache)
    assert keys[sha["full.rep"]] == kf and keys[sha["again.rep"]] == kf and keys[sha["bad.rep"]] is None
    assert len(cache.read_text(encoding="utf-8").splitlines()) == 7
    assert B.content_keys(rows, tmp_path, cache) == keys
    tag = B.content_keys_tag()
    for n in (0, 1, len(tag)):
        cut = tmp_path / f"cut{n}.tsv"
        cut.write_text(tag[:n], encoding="utf-8")
        assert B.content_keys(rows, tmp_path, cut) == keys and cut.read_text(encoding="utf-8").splitlines()[0] == tag
    (tmp_path / "other.tsv").write_text("x", encoding="utf-8")
    with pytest.raises(B.ShardError, match="content key table"):
        B.content_keys(rows, tmp_path, tmp_path / "other.tsv")
    kept = min(("community", sha["again.rep"]), ("stardata", sha["full.rep"]))
    out = B.other_copies(rows, keys, B.commands_reader(rows, keys, tmp_path))
    assert out == {0: f"duplicate game content (040-R20): same game as {kept[1]} kept in source {kept[0]}",
                   2: f"shorter save of the same game (040-R20): commands are the start of {kept[1]} kept in source {kept[0]}"}
    with pytest.raises(B.ShardError, match="040-R20"):
        B.content_keys([B.Row("x", "gone.rep", "f" * 64, 0)], tmp_path, cache)
    with pytest.raises(B.ShardError, match="sha256 differs"):
        B.content_keys([B.Row("x", "full.rep", "e" * 64, 0)], tmp_path, cache)
    (tmp_path / "old.tsv").write_text("x\n", encoding="utf-8")
    with pytest.raises(B.ShardError, match="content key table"):
        B.content_keys(rows, tmp_path, tmp_path / "old.tsv")


@pytest.mark.cpp
def test_missing_cpp_library_stops_build_040_r20(tmp_path, monkeypatch):
    from uranium import cpp

    for k in ("URANIUM_BWAPI_DIR", "URANIUM_BRIDGE_LIB", "URANIUM_DATA_DIR"):
        monkeypatch.setenv(k, str(tmp_path))
    data = _game([b"a", b"b"])
    (tmp_path / "x.rep").write_bytes(data)
    man = tmp_path / "m.tsv"
    man.write_text("\t".join(["botgen", "x.rep", hashlib.sha256(data).hexdigest(), "0"]) + "\n", encoding="utf-8")
    (tmp_path / "nolib").mkdir()
    lib_dir = os.environ.get(cpp.LIB_DIR_KEY)
    os.environ[cpp.LIB_DIR_KEY] = str(tmp_path / "nolib")
    cpp.load.cache_clear()
    args = ["--manifest", str(man), "--root", str(tmp_path), "--out", str(tmp_path / "o"), "--work", str(tmp_path / "w")]
    try:
        with pytest.raises(SystemExit):
            B.main(args)
    finally:
        os.environ.pop(cpp.LIB_DIR_KEY)
        if lib_dir is not None:
            os.environ[cpp.LIB_DIR_KEY] = lib_dir
        cpp.load.cache_clear()
    assert not (tmp_path / "w" / "build_log.jsonl").exists() and not (tmp_path / "w" / "content_keys_v3.tsv").exists()
    B.main(args + ["--limit", "0"])
    lines = (tmp_path / "w" / "content_keys_v3.tsv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == B.content_keys_tag() and len(lines) == 2 and lines[1].split("\t")[1:] != ["", "", ""]


@pytest.mark.cpp
def test_build_main_drops_copies_before_replay_040_r20(tmp_path, monkeypatch):
    for k in ("URANIUM_BWAPI_DIR", "URANIUM_BRIDGE_LIB", "URANIUM_DATA_DIR"):
        monkeypatch.setenv(k, str(tmp_path))
    full, again, part = _saves(7)
    for k, v in {"a.rep": full, "b.rep": full, "p.rep": part}.items():
        (tmp_path / k).write_bytes(v)
    hf, hp = hashlib.sha256(full).hexdigest(), hashlib.sha256(part).hexdigest()
    man = tmp_path / "m.tsv"

    def run(lines, n, part="1/2"):
        man.write_text("".join("\t".join(x) + "\n" for x in lines), encoding="utf-8")
        B.main(["--manifest", str(man), "--root", str(tmp_path), "--out", str(tmp_path / f"o{n}"), "--work", str(tmp_path / f"w{n}"),
                "--part", part])
        return [json.loads(x) for x in (tmp_path / f"w{n}" / "build_log.jsonl").read_text(encoding="utf-8").splitlines()]

    log = run([("dagger_m2", "a.rep", hf, "0"), ("dagger_m2", "a.rep", hf, "1"), ("botgen", "b.rep", hf, "0"), ("dagger_m2", "p.rep", hp, "1")], 0)
    assert [(d["i"], d["status"]) for d in log] == [(1, "filtered"), (3, "error")]
    assert log[0]["why"] == "duplicate game in another source (040-R20): kept in source botgen"
    _lists(tmp_path, scanned=[hf, hp])
    log = run([("stardata", "a.rep", hf, "0"), ("stardata", "a.rep", hf, "1"), ("community", "p.rep", hp, "0"), ("community", "p.rep", hp, "1")], 3)
    assert log[1]["i"] == 3 and log[1]["status"] == "filtered"
    assert log[1]["why"] == f"shorter save of the same game (040-R20): commands are the start of {hf} kept in source stardata"
    with pytest.raises(SystemExit):
        run([("probe", "a.rep", hf, "0"), ("botgen", "b.rep", hf, "0")], 1)
    with pytest.raises(SystemExit):
        run([("botgen", "gone.rep", "f" * 64, "0")], 2)


def _stream(last, ui, hot=0, sel=0, single=0, player=0):
    out = []
    for i in range(sel):
        out.append(_sel(1 + i, [100] if i < single else [100, 101], player))
    for i in range(hot):
        out.append(_c(1 + sel + i, cmd.HOTKEY, [1, 0], player))
    for i in range(ui - sel - hot - 1):
        out.append(_c(1 + sel + hot + i, cmd.TRAIN, [0x07, 0], player))
    out.append(_c(last, cmd.TRAIN, [0x07, 0], player))
    out.append(_c(last + 50, 0x37, bytes(6), player))
    out.append(_c(last + 60, 0x5C, bytes(81), player))
    return out


def _c1(**k):
    return au.c1_hit(au.c1_counts(_stream(**k)))


def test_c1_boundaries_k414_040_r28():
    base = dict(last=4286, ui=500, hot=9, sel=20, single=19)
    assert au.c1_counts(_stream(**base)) == {"ui": 500, "last": 4286, "hotkey": 9, "select": 20, "single": 19}
    assert _c1(**base)
    assert not _c1(**{**base, "last": 4285, "ui": 500})
    assert _c1(**{**base, "ui": 301, "hot": 0})
    assert not _c1(**{**base, "ui": 300, "hot": 0})
    assert not _c1(**{**base, "hot": 10})
    assert not _c1(**{**base, "single": 18})
    assert not _c1(**{**base, "sel": 0, "single": 0})


def _pairs(frame, n, player=0, first=100):
    out = []
    for i in range(n):
        out.append(_sel(frame, [first + i], player))
        out.append(_c(frame, cmd.RIGHT_CLICK, bytes([i, 0, 64, 0, 0, 0, 0xE4, 0, 0]), player))
    return out


def test_c2_pair_frames_k414_040_r28():
    assert au.pair_frames(_pairs(5, 2)) == 1
    assert au.pair_frames(_pairs(5, 1) + _pairs(6, 1)) == 0
    assert au.pair_frames(_pairs(5, 1) + [_c(5, cmd.TRAIN, [0x07, 0])]) == 0
    hot = [_sel(5, [100]), _c(5, cmd.HOTKEY, [1, 0]), _c(5, cmd.RIGHT_CLICK, ORDER)] + _pairs(5, 1, first=200)
    assert au.pair_frames(hot) == 0
    added = [_sel(5, [100]), _c(5, cmd.SELECT_ADD, [1, 201, 0]), _c(5, cmd.RIGHT_CLICK, ORDER)] + _pairs(5, 1, first=200)
    assert au.pair_frames(added) == 0
    mixed = [_sel121(5, [100]), _c(5, cmd.TRAIN, [0x07, 0]), _sel(5, [101]), _c(5, 0x37, bytes(6)), _c(5, cmd.BUILD, bytes(7))]
    assert au.pair_frames(mixed) == 1
    j = lambda n: au.judge_player([c for f in range(n) for c in _pairs(10 + f, 2)])
    assert au.rules(j(29), True) == [] and au.rules(j(30), True) == ["C2"] and au.rules(j(30), False) == []
    assert au.C2_MIN_FRAMES == 30


def _human(player=0, minutes=10):
    out, f = [], 10
    while f * rp.MS_PER_FRAME < minutes * 60000:
        out.append(_c(f, cmd.HOTKEY, [1, f % 4], player))
        out.append(_c(f + 3, cmd.RIGHT_CLICK, ORDER, player))
        out.append(_sel(f + 8, [100, 101, 102], player))
        out.append(_c(f + 12, cmd.TARGETED_ORDER, bytes(10), player))
        out.append(_sel(f + 18, [103], player))
        out.append(_c(f + 21, cmd.TRAIN, [0x07, 0], player))
        f += 24
    return out


def _bot(player=0, minutes=10):
    out, f = [], 10
    while f * rp.MS_PER_FRAME < minutes * 60000:
        out += _pairs(f, 3, player, first=100 + 3 * player)
        f += 8
    return out


def test_human_and_bot_examples_k414_040_r28():
    assert au.rules(au.judge_player(_human()), True) == []
    assert au.rules(au.judge_player(_bot()), True) == ["C1", "C2"]
    assert au.rules(au.judge_player(_bot()), False) == []
    assert au.hit_frames(_bot()) == []
    macro = au.judge_player(_fan(10, [12, 1]) + _fan(20, [12, 1]) + _fan(30, [12, 1]))
    assert au.rules(macro, False) == au.rules(macro, True) == ["A"]
    assert au.is_ladder("scr_ladder") and not au.is_ladder("stardata") and not au.is_ladder("personal")


@pytest.mark.cpp
def test_scan_records_rules_k414_040_r28(tmp_path):
    raw = tmp_path / "raw"
    (raw / "scr_ladder").mkdir(parents=True)
    (raw / "scr_ladder/a.rep").write_bytes(_rep_bytes([b"human", b"bot"], _human(0) + [_c(1, cmd.TRAIN, [0x07, 0], 1)] + _bot(1), frames=_LONG))
    (raw / "scr_ladder/b.rep").write_bytes(_game([b"m1", b"c1"], macro=[0]))
    (raw / "personal").mkdir()
    (raw / "personal/c.rep").write_bytes(_rep_bytes([b"novice", b"c2"], _bot(0) + _human(1), frames=_LONG))
    out = _run(raw, tmp_path, "r")
    assert read_hash_list(tmp_path / "r.txt") == {au.account_key(b"bot"), au.account_key(b"m1")}
    flagged = {f["account"]: f for f in map(json.loads, (tmp_path / "w_r" / au.FLAGGED).read_text().splitlines())}
    assert flagged[au.account_key(b"bot")]["rules"] == ["C1", "C2"] and flagged[au.account_key(b"m1")]["rules"] == ["A"]
    assert flagged[au.account_key(b"bot")]["pair_frames"] >= au.C2_MIN_FRAMES
    assert out["by_source"]["scr_ladder"]["by_rule"] == {"A": 1, "C1": 1, "C2": 1}
    assert out["by_source"]["personal"]["flagged_players"] == 0
    with pytest.raises(ShardError, match="rescan"):
        _build((raw / "scr_ladder/a.rep").read_bytes())


def test_build_checks_c1_c2_only_on_ladder_k414_040_r28(tmp_path, monkeypatch):
    def play(*a, **k):
        raise _Played

    monkeypatch.setattr(B, "play", play)
    folder = SimpleNamespace(done=lambda: set())
    c1_only = []
    for f in range(10, 14286, 8):
        c1_only += _pairs(f, 1, 1)
    c2_only = _human(1)
    for f in range(20000, 20300, 10):
        c2_only += _pairs(f, 2, 1, first=300)
    for kind, bot_cmds, want in (("C1", c1_only, ["C1"]), ("C2", c2_only, ["C2"]), ("both", _bot(1), ["C1", "C2"])):
        data = _rep_bytes([b"human", b"bot"], _human(0) + [_c(1, cmd.TRAIN, [0x07, 0], 1)] + bot_cmds, frames=_LONG)
        rep = rp.parse(data)
        assert au.player_rules(rep, True) == {0: [], 1: want} and au.player_rules(rep, False) == {0: [], 1: []}, kind
        with pytest.raises(_Played):
            B.build_perspective(data, "stardata", 0, folder, None, tmp_path / "p", False, accounts=frozenset())
        with pytest.raises(ShardError, match="rescan"):
            B.build_perspective(data, "scr_ladder", 0, folder, None, tmp_path / "q", False, accounts=frozenset())
        listed = frozenset({au.account_key(b"bot")})
        for src in ("stardata", "scr_ladder"):
            assert B.build_perspective(data, src, 0, folder, None, tmp_path / "r", False, accounts=listed)["status"] == "filtered"


def test_c1_uses_last_ui_command_not_header_k414_040_r28():
    short = _human(0, minutes=1)
    for c in _bot(1, minutes=2):
        short.append(c)
    rep = rp.parse(_rep_bytes([b"h", b"b"], short, frames=_LONG))
    assert rep.header.frames * rp.MS_PER_FRAME > au.C1_MIN_MS
    assert au.player_rules(rep, True)[1] == ["C2"]
    assert au.c1_counts([c for c in rep.cmds() if c.player == 1])["last"] < _LONG
