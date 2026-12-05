import pytest

from uranium.shard import split as sp


def _meta(i: int, src: str = "user", **kw) -> dict:
    return {"rep_sha256": f"{i:064x}", "src": src, **kw}


def test_split_by_game_hash_90_5_5_040_r5():
    rules = sp.SplitRules()
    shares = [sp.share(_meta(i), rules) for i in range(20000)]
    frac = {k: shares.count(k) / len(shares) for k in (sp.TRAIN, sp.VAL, sp.TEST)}
    assert abs(frac[sp.TRAIN] - 0.90) < 0.01 and abs(frac[sp.VAL] - 0.05) < 0.006 and abs(frac[sp.TEST] - 0.05) < 0.006
    assert sp.share(_meta(5), rules) == sp.share(_meta(5, perspective=1), rules)
    assert all(sp.share(_meta(i, "probe"), rules) == sp.TEST for i in range(200))
    assert all(sp.share(_meta(i, "probe_d1"), rules) == sp.TEST for i in range(50))


def test_split_branch_by_trunk_and_b1_test_only_040_r5():
    rules = sp.SplitRules(trunk_of=lambda m: m.get("trunk"))
    by_trunk = {}
    for i in range(400):
        trunk = f"t{i % 40}"
        by_trunk.setdefault(trunk, set()).add(sp.share(_meta(i, "branch", trunk=trunk), rules))
    assert all(len(v) == 1 for v in by_trunk.values())
    with pytest.raises(ValueError, match="trunk"):
        sp.share(_meta(1, "branch"), rules)
    b1 = sp.SplitRules(trunk_of=lambda m: m.get("trunk"), test_only_units=frozenset({"trunk:t3"}))
    assert sp.share(_meta(1, "branch", trunk="t3"), b1) == sp.TEST


def test_half_round_sample_fixed_seed_040_r5():
    val = [f"game:{i:064x}" for i in range(300)]
    a = sp.half_round_sample(val, 251, 9)
    assert len(a) == 25 and set(a) <= set(val)
    assert a == sp.half_round_sample(val[::-1], 251, 9)
    assert a != sp.half_round_sample(val, 251, 10)
    assert sp.half_round_size(255) == 26 and sp.half_round_size(4) == 0
    assert len(sp.half_round_sample(val[:3], 1000, 1)) == 3


def test_automation_filter_040_r28(tmp_path):
    bad = sp.account_hash("someone")
    p = tmp_path / "accounts.txt"
    p.write_text(bad.upper() + "\n\n", encoding="utf-8")
    lists = {"scr_ladder": sp.read_account_list(p)}
    gi = lambda *names: {"players": [{"name": n} for n in names]}
    assert not sp.automation_kept(_meta(1, "scr_ladder", game_info=gi("x", "someone")), lists)
    assert sp.automation_kept(_meta(1, "scr_ladder", game_info=gi("x", "y")), lists)
    assert not sp.automation_kept(_meta(1, "scr_ladder", automation_suspect=True, game_info=gi("x", "y")), lists)
    assert sp.automation_kept(_meta(1, "stardata", game_info=gi("someone")), lists)
    assert not sp.automation_kept(_meta(1, "stardata", automation_suspect=True), lists)
    assert sp.automation_kept(_meta(1, "botgen", automation_suspect=True, game_info=gi("someone")), lists)
    p.write_text("zz\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sp.read_account_list(p)
