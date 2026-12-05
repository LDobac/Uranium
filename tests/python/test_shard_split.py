import hashlib
from types import SimpleNamespace

import pytest

from uranium.shard import split as sp


def _meta(i: int, src: str = "user", **kw) -> dict:
    return {"rep_sha256": f"{i:064x}", "src": src, **kw}


def _ladder(i: int, me: str, enemy: str, suspect=False, enemy_suspect=False) -> dict:
    gi = {"players": [{"id": 0, "name": me}, {"id": 1, "name": enemy}]}
    return _meta(i, "scr_ladder", perspective=0, enemy=1, game_info=gi, automation_suspect=suspect,
                 enemy_automation_suspect=enemy_suspect)


def test_split_formula_k379_040_r5():
    rules = sp.SplitRules()
    for i in range(300):
        m = _meta(i)
        h = hashlib.sha256(("game:" + m["rep_sha256"]).encode()).digest()
        b = int.from_bytes(h[:8], "big") % 100
        assert sp.share(m, rules) == ("train" if b < 90 else "val" if b < 95 else "test")
    shares = [sp.share(_meta(i), rules) for i in range(20000)]
    frac = {k: shares.count(k) / len(shares) for k in (sp.TRAIN, sp.VAL, sp.TEST)}
    assert abs(frac[sp.TRAIN] - 0.90) < 0.01 and abs(frac[sp.VAL] - 0.05) < 0.006 and abs(frac[sp.TEST] - 0.05) < 0.006
    assert sp.share(_meta(5), rules) == sp.share(_meta(5, perspective=1), rules)


def test_branch_trunk_from_meta_k380_040_r5():
    rules = sp.SplitRules()
    by_trunk = {}
    for i in range(400):
        trunk = f"t{i % 40}"
        by_trunk.setdefault(trunk, set()).add(sp.share(_meta(i, "branch", trunk=trunk), rules))
    assert all(len(v) == 1 for v in by_trunk.values())
    assert sp.unit_of(_meta(1, "branch", trunk="abc")) == "trunk:abc"
    for bad in (_meta(1, "branch"), _meta(1, "branch", trunk=None), _meta(1, "branch", trunk="")):
        with pytest.raises(ValueError, match="trunk"):
            sp.share(bad, rules)


def test_test_only_probe_src_list_and_b1_k381_k396_040_r5(tmp_path):
    listed = [_meta(1000 + i, "branch", trunk=f"p{i}") for i in range(20)]
    f = tmp_path / sp.TEST_ONLY_GAMES
    f.parent.mkdir(parents=True)
    f.write_text("".join(m["rep_sha256"].upper() + "\n" for m in listed) + "\n", encoding="utf-8")
    rules = sp.load_rules(tmp_path, ["trunk:b1"])
    assert all(sp.share(m, rules) == sp.TEST for m in listed)
    assert all(sp.share(_meta(i, "probe"), rules) == sp.TEST for i in range(200))
    assert all(sp.share(_meta(i, "probe_d1"), rules) == sp.TEST for i in range(50))
    assert sp.share(_meta(1, "branch", trunk="b1"), rules) == sp.TEST
    other = [_meta(2000 + i, "branch", trunk=f"p{i}") for i in range(20)]
    s = sp.split(listed + other, rules, 1)
    assert all(x == sp.TEST for x in s.shares)
    f.write_text("xyz\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sp.load_rules(tmp_path)


def test_half_round_sample_k382_040_r5():
    val = [f"game:{i:064x}" for i in range(300)]
    a = sp.half_round_sample(val, 251, 9)
    assert len(a) == 25 and set(a) <= set(val)
    assert a == sp.half_round_sample(val[::-1], 251, 9)
    assert a != sp.half_round_sample(val, 251, 10)
    assert sp.half_round_size(255) == 26 and sp.half_round_size(254) == 25 and sp.half_round_size(4) == 0
    assert len(sp.half_round_sample(val[:3], 1000, 1)) == 3
    metas = [_meta(i) for i in range(3000)] + [_meta(5000 + i, "branch", trunk=f"t{i % 30}") for i in range(300)]
    s = sp.split(metas, sp.SplitRules(), 7)
    assert len(s.half_round) == sp.half_round_size(len(s.units[sp.TEST]))
    assert set(s.half_round) <= s.units[sp.VAL]
    assert s.half_round == sp.split(metas[::-1], sp.SplitRules(), 7).half_round


def test_automation_list_format_k383_040_r28(tmp_path):
    bad = sp.account_hash("someone")
    assert bad == hashlib.sha256("someone".encode("utf-8")).hexdigest()
    p = tmp_path / "accounts.txt"
    p.write_text(bad.upper() + "\n\n", encoding="utf-8")
    lists = {"scr_ladder": sp.read_hash_list(p)}
    gi = lambda *names: {"players": [{"name": n} for n in names]}
    assert not sp.automation_kept(_meta(1, "scr_ladder", game_info=gi("x", "someone")), lists)
    assert sp.automation_kept(_meta(1, "scr_ladder", game_info=gi("x", "y")), lists)
    assert not sp.automation_kept(_meta(1, "scr_ladder", automation_suspect=True, game_info=gi("x", "y")), lists)
    assert sp.automation_kept(_meta(1, "stardata", game_info=gi("someone")), lists)
    assert not sp.automation_kept(_meta(1, "stardata", automation_suspect=True), lists)
    assert sp.automation_kept(_meta(1, "stardata", enemy_automation_suspect=True), lists)
    assert sp.automation_kept(_meta(1, "botgen", automation_suspect=True, game_info=gi("someone")), lists)
    p.write_text("zz\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sp.read_hash_list(p)


def test_ladder_list_from_build_meta_k392_040_r28(tmp_path):
    metas = [
        _ladder(1, "auto1", "clean1", suspect=True),
        _ladder(2, "clean2", "auto2", enemy_suspect=True),
        _ladder(3, "clean3", "clean4"),
        _meta(4, "stardata", perspective=0, enemy=1, automation_suspect=True,
              game_info={"players": [{"id": 0, "name": "human"}, {"id": 1, "name": "x"}]}),
    ]
    got = sp.ladder_suspect_accounts(metas)
    assert got == {sp.account_hash("auto1"), sp.account_hash("auto2")}
    out = tmp_path / "list.sha256"
    sp.write_account_list(out, got)
    assert out.read_bytes() == "".join(h + "\n" for h in sorted(got)).encode()
    lists = {"scr_ladder": sp.read_hash_list(out), "community": frozenset()}
    later = [_ladder(10, "clean5", "auto1"), _ladder(11, "auto2", "clean6"), _ladder(12, "clean5", "clean6")]
    assert [sp.automation_kept(m, lists) for m in later] == [False, False, True]
    assert sp.automation_kept(_meta(13, "community", game_info={"players": [{"name": "auto1"}]}), lists)
    with pytest.raises(ValueError, match="game_info"):
        sp.ladder_suspect_accounts([_meta(1, "scr_ladder", perspective=0, enemy=1, automation_suspect=True)])


def test_select_split_and_filter_k379_k382_040_r28():
    metas = [_ladder(i, f"a{i}", f"b{i}") for i in range(2000)] + [_ladder(9999, "auto", "c", suspect=True)]
    items = [SimpleNamespace(meta=m) for m in metas]
    lists = {"scr_ladder": sp.ladder_suspect_accounts(metas)}
    out = sp.select(items, sp.SplitRules(), lists, 3)
    kept = {id(it) for k in (sp.TRAIN, sp.VAL, sp.TEST) for it in out[k]}
    assert len(kept) == 2000 and id(items[-1]) not in kept
    s = sp.split(metas, sp.SplitRules(), 3)
    assert {sp.unit_of(it.meta) for it in out[sp.HALF_ROUND]} == set(s.half_round)
    assert all(it in out[sp.VAL] for it in out[sp.HALF_ROUND])
