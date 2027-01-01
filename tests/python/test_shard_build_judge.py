from types import SimpleNamespace

from uranium.replay.select import Coverage
from uranium.shard.build import judge


def _rep(frames):
    return SimpleNamespace(header=SimpleNamespace(frames=frames))


def test_time_limit_drops_leave_and_winner_040_ac8():
    units = {9: (None, 200, 40)}
    r = {"winner": 0, "game_end_frame": 14400}
    res, why = judge(_rep(14400), r, 0, 1, 0, 1, units, (0, 10), Coverage(), 14400, None)
    assert (res["result"], res["result_source"], res["end_reason"], why) == (0, "none", "time_limit", [])
    res, why = judge(_rep(14399), {**r, "game_end_frame": 14399}, 0, 1, 0, 1, units, (0, 10), Coverage(), 14400, None)
    assert (res["result"], res["result_source"], res["end_reason"]) == (1, "bridge", "surrender")
    res, _ = judge(_rep(9000), {"winner": 0, "game_end_frame": 9000}, 0, 1, 0, 1, {}, None, Coverage(), 14400, None)
    assert (res["result"], res["end_reason"], res["time_limit"]) == (1, "natural", 14400)
    assert why == ["leaver ahead before leaving (200 vs 40)"]


def test_leave_loses_and_end_reasons_040_r8():
    res, why = judge(_rep(1000), {"winner": -1, "game_end_frame": 1000}, 0, 1, 0, 1, {}, (1, 500), Coverage(), None, None)
    assert (res["result"], res["result_source"], res["end_reason"], why) == (1, "leave", "surrender", [])
    res, why = judge(_rep(1000), {"winner": -1, "game_end_frame": 990}, 0, 1, 0, 1, {}, None, Coverage(), None, None)
    assert (res["result"], res["end_reason"]) == (0, "unknown") and why == ["ended at 990 before recorded frame 1000"]


def test_recorded_winner_end_reason_and_time_limit_043_r8_040_r8_040_r21():
    r = {"winner": -1, "game_end_frame": 9000}
    res, why = judge(_rep(9000), r, 7, 5, 0, 1, {}, None, Coverage(), 9001, 1)
    assert (res["result"], res["result_source"], res["end_reason"], why) == (-1, "recorded", "natural", [])
    res, why = judge(_rep(9000), r, 7, 5, 0, 1, {}, None, Coverage(), 9000, 1)
    assert (res["result"], res["result_source"], res["end_reason"], why) == (0, "none", "time_limit", [])
    res, why = judge(_rep(9000), {**r, "winner": 0}, 7, 5, 0, 1, {}, None, Coverage(), None, 1)
    assert (res["result_source"], res["end_reason"]) == ("bridge", "natural")
    assert why == ["recorded winner 1 != replayed winner 0 (bridge)"]
    _, why = judge(_rep(9000), r, 7, 5, 0, 1, {}, (5, 8900), Coverage(), None, 1)
    assert why == ["recorded winner 1 != replayed winner 0 (leave)"]


def _c(frame, op, data):
    from uranium.replay.cmd import Cmd

    return Cmd(frame, 0, op, bytes(data))


def _spam_frame(frame, n):
    out = []
    for t in range(n):
        out.append(_c(frame, 0x09, [1, 10 + t, 0]))
        out.append(_c(frame, 0x14, [64, 0, 64, 0, 0, 0, 0xE4, 0, 0]))
    return out


def test_review_ratio_and_sources_040_r28():
    from uranium.shard.build import BOT_SOURCES, HUMAN_SOURCES, is_source, single_select_ratio

    three = _spam_frame(10, 13) + _spam_frame(20, 13) + _spam_frame(30, 13)
    assert single_select_ratio(three) == 1.0
    assert single_select_ratio([_c(1, 0x09, [2, 1, 0, 2, 0]), _c(1, 0x14, [0] * 9)]) == 0.0
    assert all(is_source(s, BOT_SOURCES) for s in ("bot", "botgen", "dagger_m2b", "distill", "iron", "branch", "probe", "self_m2b"))
    assert all(is_source(s, HUMAN_SOURCES) and not is_source(s, BOT_SOURCES) for s in ("stardata", "scr_ladder", "user", "personal"))


def test_trunk_column_and_branch_needs_it_048_r13():
    import pytest

    from uranium.shard import ShardError
    from uranium.shard.build import Row, build_perspective

    r = Row.parse("\t".join(["branch_b1", "r/a.rep", "ab", "0", "", "", "", "", "g12"]) + "\n")
    assert (r.src, r.player_id, r.time_limit, r.trunk) == ("branch_b1", 0, None, "g12")
    assert Row.parse("\t".join(["stardata", "r/b.rep", "cd", "1"])).trunk == ""
    with pytest.raises(ShardError, match="trunk"):
        build_perspective(b"", "branch_b1", 0, None, None, None, False)
    with pytest.raises(ShardError, match="sha256 hex"):
        build_perspective(b"", "branch_b1", 0, None, None, None, False, trunk="g12")


def test_duplicates_logged_and_shared_040_r20(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from uranium.shard.build import Row, duplicates, logged_final, on_shared

    rows = [Row.parse("\t".join(x)) for x in (("a", "p/1.rep", "h1", "0"), ("a", "p/1.rep", "h1", "1"), ("a", "q/1.rep", "h1", "0"),
                                               ("b", "q/1.rep", "h1", "0"), ("a", "p/2.rep", "h2", "0"))]
    assert duplicates(rows) == {2: 0}
    assert duplicates([Row.parse("\t".join(("a", "o/2.rep", "h2", "0")))] + rows) == {3: 1, 5: 0}
    assert duplicates(list(reversed(rows))) == {2: 0}
    log = tmp_path / "build_log.jsonl"
    lines = [{"rel": "p/1.rep", "perspective_player_id": 0, "status": "desync"},
             {"rel": "p/2.rep", "perspective_player_id": 0, "status": "filtered", "why": "excluded map (040-R16)"},
             {"rel": "q/1.rep", "perspective_player_id": 0, "status": "filtered", "why": "duplicate file in this source (040-R20): x"},
             {"rel": "p/1.rep", "perspective_player_id": 1, "status": "error"}]
    log.write_text("\n".join(json.dumps(x) for x in lines) + "\npartial", encoding="utf-8")
    assert logged_final(log) == {("p/1.rep", 0): "desync", ("p/2.rep", 0): "filtered"}
    monkeypatch.setenv("URANIUM_SHARED_DIR", str(tmp_path / "shared"))
    assert on_shared(tmp_path / "shared" / "x") and on_shared(Path("//server/share/x")) and not on_shared(tmp_path / "local")


def test_log_cut_short_is_read_and_appended_again_048_r15(tmp_path):
    import json

    from uranium.fsutil import settle_tail, torn_file
    from uranium.shard.build import logged_final

    log = tmp_path / "build_log.jsonl"
    settle_tail(log)
    assert not log.exists() and logged_final(log) == {}

    def line(rel):
        return json.dumps({"rel": rel, "perspective_player_id": 0, "status": "filtered", "why": "맵 제외"}, ensure_ascii=False).encode() + b"\n"

    first, last = line("투혼/1.rep"), line("투혼/2.rep")
    one, two = {("투혼/1.rep", 0): "filtered"}, {("투혼/1.rep", 0): "filtered", ("투혼/2.rep", 0): "filtered"}
    for n in range(len(last)):
        log.write_bytes(first + last[:n])
        settle_tail(log)
        whole = n == len(last) - 1
        assert log.read_bytes() == (first + last if whole else first) and logged_final(log) == (two if whole else one)
        with open(log, "ab") as f:
            f.write(last)
        assert logged_final(log) == two
    assert torn_file(log).read_bytes() == b"".join(last[:n] + b"\n" for n in range(1, len(last) - 1))
    log.write_bytes(first[:20])
    settle_tail(log)
    assert log.read_bytes() == b""
    log.write_bytes(last[:11] + last + first)
    settle_tail(log)
    assert log.read_bytes() == last[:11] + last + first and logged_final(log) == one


def test_cross_source_duplicates_first_source_keeps_040_r20_040_ac14():
    import pytest

    from uranium.shard.build import GameKey, Row, ShardError, other_copies

    def rows(*xs):
        return [Row.parse("\t".join(x)) for x in xs]

    r = rows(("dagger_m2b", "x/1.rep", "H1", "0"), ("botgen", "y/1.rep", "h1", "0"), ("dagger_m2", "z/1.rep", "h1", "1"),
             ("botgen", "y/2.rep", "h2", "0"), ("stardata", "s/2.rep", "h3", "0"))
    other = "duplicate game in another source (040-R20): kept in source botgen"
    assert other_copies(r) == {0: other, 2: other}
    assert other_copies(list(reversed(r))) == {4: other, 2: other}
    cmds = {"c1": b"abcd", "c2": b"ab", "c3": b"abx"}

    def k(c, ident="i"):
        return GameKey(ident, len(cmds[c]), c)

    def commands(ident, c):
        return cmds[c]

    keys = {"h1": k("c1"), "h2": k("c1"), "h3": None}
    same = "duplicate game content (040-R20): same game as h1 kept in source botgen"
    assert other_copies(r, keys, commands) == {0: other, 2: other, 3: same}
    assert other_copies(list(reversed(r)), keys, commands) == {1: same, 2: other, 4: other}
    r2 = rows(("stardata", "a.rep", "h9", "0"), ("stardata", "b.rep", "h8", "0"), ("stardata", "b.rep", "h8", "1"))
    assert other_copies(r2, {"h9": k("c1"), "h8": k("c1")}, commands) == {
        0: "duplicate game content (040-R20): same game as h8 kept in source stardata"}
    r3 = rows(("community", "a.rep", "h2", "0"), ("stardata", "b.rep", "h1", "0"), ("personal", "c.rep", "h3", "0"),
              ("scr_ladder", "d.rep", "h4", "0"))
    keys3 = {"h1": k("c1"), "h2": k("c2"), "h3": k("c3"), "h4": k("c2", "j")}
    assert other_copies(r3, keys3, commands) == {
        0: "shorter save of the same game (040-R20): commands are the start of h1 kept in source stardata"}
    assert other_copies(list(reversed(r3)), keys3, commands) == {
        3: "shorter save of the same game (040-R20): commands are the start of h1 kept in source stardata"}
    for bot in (("botgen", "botgen"), ("botgen", "stardata"), ("stardata", "branch_b1")):
        assert other_copies(rows((bot[0], "a.rep", "h1", "0"), (bot[1], "b.rep", "h2", "0")), {"h1": k("c1"), "h2": k("c2")}, commands) == {}
    with pytest.raises(ShardError, match="040-R20"):
        other_copies(rows(("probe", "a.rep", "h1", "0"), ("botgen", "b.rep", "h2", "0")), {"h1": k("c1"), "h2": k("c1")}, commands)
    assert other_copies(rows(("probe", "a.rep", "h1", "0"), ("probe", "b.rep", "h1", "0"))) == {}
    for src in ("probe", "branch_b1"):
        with pytest.raises(ShardError, match="040-R20"):
            other_copies(rows((src, "a.rep", "h1", "0"), ("stardata", "b.rep", "h1", "0")))


def test_map_exclude_and_source_tags_040_r16(tmp_path, monkeypatch):
    import pytest

    from uranium.shard import build as B

    assert B.map_excluded("00", "Radeon 1.2") and not B.map_excluded("00", "Fighting Spirit 1.3")
    assert B.map_excluded("00", "\x07Attitude SE \x052.1") and B.map_excluded("00", "\x01C\x06olorless \x02F\x06ate \x051.1")
    assert not B.map_excluded("00", "\x07투혼 \x051.4") and not B.map_excluded("00", "Attitude SE 2.2")
    bad = tmp_path / "bad" / "config"
    bad.mkdir(parents=True)
    (bad / "map_exclude.toml").write_text('[[map]]\nname = "x"\nname_patterns = ["fighting spirit"]\n', encoding="utf-8")
    monkeypatch.setattr(B, "ROOT", bad.parent)
    B._excluded.cache_clear()
    try:
        with pytest.raises(B.ShardError, match="target map family"):
            B.map_excluded("00", "Radeon 1.2")
    finally:
        B._excluded.cache_clear()
    for name, text in (("lf", b"a\nb\n"), ("crlf", b"a\r\nb\r\n")):
        d = tmp_path / name / "t"
        d.mkdir(parents=True)
        (d / "x.toml").write_bytes(text)
    monkeypatch.setattr(B, "ROOT", tmp_path / "lf")
    lf = B.tree_tag.__wrapped__(("t",))
    monkeypatch.setattr(B, "ROOT", tmp_path / "crlf")
    assert B.tree_tag.__wrapped__(("t",)) == lf
    assert set(B.SOURCE_TAGS) == {"src_build", "src_bridge", "src_openbw"}


def test_publish_blocks_on_error_rows_unless_allowed_040_r17(tmp_path, monkeypatch):
    import hashlib
    import json

    from uranium import env
    from uranium import shard as sh
    from uranium.shard import build as B

    root = tmp_path / "root"
    root.mkdir()
    for n in ("a.rep", "b.rep"):
        (root / n).write_bytes(n.encode())
    (root / B.automation.ACCOUNT_LIST).parent.mkdir(parents=True)
    (root / B.automation.ACCOUNT_LIST).write_text("", encoding="utf-8")
    (root / B.automation.SCANNED_LIST).write_text(hashlib.sha256(b"a.rep").hexdigest() + "\n" + "00" * 32 + "\n", encoding="utf-8")
    stamp = B.automation.lists_stamp(root / B.automation.ACCOUNT_LIST, root / B.automation.SCANNED_LIST)
    (root / B.automation.LISTS_STAMP).write_text(json.dumps(stamp), encoding="utf-8")
    man = tmp_path / "m.tsv"
    man.write_text("\t".join(["stardata", "a.rep", hashlib.sha256(b"a.rep").hexdigest(), "0"]) + "\n"
                   + "\t".join(["stardata", "b.rep", "00" * 32, "0"]) + "\n", encoding="utf-8")
    monkeypatch.setattr(B, "content_keys", lambda rows, *a, **k: {r.sha256: None for r in rows})

    def fake(data, src, pid, folder, *a, **k):
        sha = hashlib.sha256(data).digest()
        if (sha.hex(), pid) in folder.done():
            return {"status": "done"}
        from shard_kit import perspective

        folder.append(perspective(sha, pid, src=src))
        return {"status": "written"}

    monkeypatch.setattr(env, "load", lambda *a: None)
    monkeypatch.setattr(B.PlayConfig, "from_env", staticmethod(lambda: None))
    monkeypatch.setattr(B, "build_perspective", fake)
    monkeypatch.delenv("URANIUM_SHARED_DIR", raising=False)
    out, pub = tmp_path / "out", tmp_path / "pub"
    args = ["--manifest", str(man), "--root", str(root), "--out", str(out), "--work", str(tmp_path / "w"), "--publish", str(pub)]
    assert B.main(args) == 1
    assert not (pub / sh.INDEX).exists() and out.exists()
    assert B.main(args + ["--allow-errors"]) == 0
    rec = json.loads((pub / "publish.json").read_text(encoding="utf-8"))
    assert rec["rows"] == 2 and [(e["i"], e["rel"]) for e in rec["excluded_errors"]] == [(1, "b.rep")]
    assert "sha256 differs" in rec["excluded_errors"][0]["why"]
    assert [e.key[0] for e in sh.Reader(pub).entries] == [hashlib.sha256(b"a.rep").hexdigest()] and not out.exists()


def test_row_bc_excluded_column_040_r30():
    from uranium.shard.build import Row

    r = Row.parse("\t".join(["botgen", "r/a.rep", "ab", "0", "14400", "", "terran_tp", "p/plan.toml", "", "teacher_v1_below_022_ac3"]) + "\n")
    assert r.bc_excluded == "teacher_v1_below_022_ac3" and r.teacher == "terran_tp" and r.trunk == ""
    assert Row.parse("\t".join(["botgen", "r/a.rep", "ab", "0", "14400", "", "terran_tp", "p/plan.toml"])).bc_excluded == ""


def test_row_bc_excluded_one_word_048():
    import pytest

    from uranium.shard.build import Row
    from uranium.shard import ShardError

    with pytest.raises(ShardError):
        Row.parse("\t".join(["botgen", "r/a.rep", "ab", "0", "", "", "", "", "", "two words"]))
