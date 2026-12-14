import hashlib
from types import SimpleNamespace

import pytest

from uranium.shard import split as sp


def _meta(i: int, src: str = "user", **kw) -> dict:
    return {"rep_sha256": f"{i:064x}", "src": src, **kw}


def _h(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def _branch(i: int, trunk: str, src: str = "branch") -> dict:
    return _meta(i, src, trunk=trunk)


def _root(tmp_path, probe_games=(), probe_trunks=(), b1=(), seed="20261205\n", half=None):
    root = tmp_path / "shared"
    (root / sp.HASHES).mkdir(parents=True, exist_ok=True)
    sp.write_hash_list(root / sp.TEST_ONLY_GAMES, probe_games)
    sp.write_hash_list(root / sp.TEST_ONLY_PROBE_TRUNKS, probe_trunks)
    sp.write_hash_list(root / sp.TEST_ONLY_B1_TRUNKS, b1)
    (root / sp.HALF_ROUND_SEED).write_text(seed, encoding="utf-8")
    if half is not None:
        sp.write_hash_list(root / sp.HALF_ROUND_UNITS, half)
    return root


def test_split_formula_k379_040_r5():
    rules = sp.SplitRules()
    for i in range(300):
        m = _meta(i)
        h = hashlib.sha256(("game:" + m["rep_sha256"]).encode()).digest()
        b = int.from_bytes(h[:8], "big") % 100
        assert sp.share(m, rules) == ("train" if b < 90 else "val" if b < 95 else "test")
    assert sp.share(_meta(5), rules) == sp.share(_meta(5, perspective=1), rules)


def test_every_source_90_5_5_040_ac12():
    rules = sp.SplitRules()
    for k, src in enumerate(("stardata", "scr_ladder", "botgen", "iron", "self_m2b")):
        shares = [sp.share(_meta(k * 100000 + i, src), rules) for i in range(20000)]
        frac = {x: shares.count(x) / len(shares) for x in (sp.TRAIN, sp.VAL, sp.TEST)}
        assert abs(frac[sp.TRAIN] - 0.90) < 0.01 and abs(frac[sp.VAL] - 0.05) < 0.006 and abs(frac[sp.TEST] - 0.05) < 0.006
    trunks = [_h(f"t{i}") for i in range(20000)]
    shares = [sp.share(_branch(i, t), rules) for i, t in enumerate(trunks)]
    assert abs(shares.count(sp.TRAIN) / len(shares) - 0.90) < 0.01


def test_branch_unit_is_trunk_replay_k380_040_r5():
    rules = sp.SplitRules()
    trunk = _meta(77, "self_m2b")
    branches = [_branch(1000 + i, trunk["rep_sha256"]) for i in range(30)]
    assert {sp.unit_of(m) for m in branches} == {sp.unit_of(trunk)}
    assert {sp.share(m, rules) for m in branches} == {sp.share(trunk, rules)}
    for i in range(400):
        by = _h(f"t{i % 40}")
        assert sp.share(_branch(i, by), rules) == sp.share(_branch(i + 7, by), rules)
    assert sp.unit_of(_branch(1, trunk["rep_sha256"].upper())) == trunk["rep_sha256"]
    for bad in (_meta(1, "branch"), _branch(1, ""), _branch(1, "g12-p0"), _branch(1, "ab" * 31)):
        with pytest.raises(ValueError, match="trunk"):
            sp.share(bad, rules)


def test_test_only_trunk_whole_from_fixed_files_k399_040_r5(tmp_path):
    probe_trunk, other_trunk, b1_trunk = _h("probe-trunk"), _h("other"), _h("b1")
    listed = [_branch(1000 + i, probe_trunk) for i in range(5)]
    sibling = [_branch(2000 + i, probe_trunk) for i in range(5)]
    trunk_game = _meta(int(probe_trunk, 16), "self_m2b")
    assert trunk_game["rep_sha256"] == probe_trunk
    root = _root(tmp_path, [m["rep_sha256"] for m in listed], [probe_trunk], [b1_trunk])
    rules = sp.load_rules(root)
    for m in listed + sibling + [trunk_game, _branch(3000, b1_trunk), _meta(1, "probe"), _meta(2, "probe_d1")]:
        assert sp.share(m, rules) == sp.TEST
    rest = [_meta(i) for i in range(3000)] + [_branch(4000 + i, other_trunk) for i in range(5)]
    with_probe = [sp.share(m, rules) for m in rest + listed + sibling]
    without = [sp.share(m, rules) for m in rest + sibling]
    assert with_probe[:len(rest)] == without[:len(rest)]
    assert with_probe[-len(sibling):] == without[-len(sibling):]
    stale = _root(tmp_path, [m["rep_sha256"] for m in listed], [], [b1_trunk])
    with pytest.raises(ValueError, match="test-trunks"):
        sp.share(listed[0], sp.load_rules(stale))


def test_fixed_files_required_k402_040_r5(tmp_path):
    root = _root(tmp_path)
    sp.load_rules(root)
    for f in (sp.TEST_ONLY_GAMES, sp.TEST_ONLY_PROBE_TRUNKS, sp.TEST_ONLY_B1_TRUNKS, sp.HALF_ROUND_SEED):
        root = _root(tmp_path)
        (root / f).unlink()
        with pytest.raises(FileNotFoundError):
            sp.load_rules(root)
    for bad in ("x\n", "1\n2\n", ""):
        with pytest.raises(ValueError):
            sp.load_rules(_root(tmp_path, seed=bad))
    (tmp_path / "shared" / sp.TEST_ONLY_GAMES).write_text("xyz\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sp.load_rules(tmp_path / "shared")


def test_half_round_size_counts_test_only_k382_k400_040_r5(tmp_path):
    val = [_h(f"v{i}") for i in range(300)]
    a = sp.half_round_sample(val, 251, 9)
    assert len(a) == 25 and set(a) <= set(val)
    assert a == sp.half_round_sample(val[::-1], 251, 9)
    assert a != sp.half_round_sample(val, 251, 10)
    assert sp.half_round_size(255) == 26 and sp.half_round_size(254) == 25 and sp.half_round_size(4) == 0
    probe_trunks = [_h(f"p{i}") for i in range(150)]
    b1 = [_h(f"b{i}") for i in range(40)]
    root = _root(tmp_path, [], probe_trunks, b1)
    rules = sp.load_rules(root)
    metas = [_meta(i) for i in range(3000)]
    units = sp.units_by_share(metas, rules)
    drawn = sp.draw_half_round(metas, rules)
    assert len(drawn) == sp.half_round_size(len(units[sp.TEST]) + 190)
    assert set(drawn) <= units[sp.VAL]
    assert drawn == sp.draw_half_round(metas[::-1], rules)
    probe_games = [_branch(5000 + i, t) for i, t in enumerate(probe_trunks)]
    assert sp.draw_half_round(metas + probe_games, rules) == drawn


@pytest.mark.cpp
def test_half_round_cli_draws_once_k402_040_r5(tmp_path, monkeypatch):
    from shard_kit import perspective
    from uranium import shard as sh

    folder = tmp_path / "f"
    with sh.BundleFolder(folder) as f:
        for i in range(400):
            sha = bytes.fromhex(_h(f"g{i}"))
            f.append(perspective(sha, src="user"))
    root = _root(tmp_path)
    assert sp.main(["half-round", "--root", str(root), str(folder)]) == 0
    first = (root / sp.HALF_ROUND_UNITS).read_bytes()
    assert sp.main(["half-round", "--root", str(root), str(folder)]) == 1
    assert (root / sp.HALF_ROUND_UNITS).read_bytes() == first
    rules = sp.load_rules(root)
    assert rules.half_round == sp.read_hash_list(root / sp.HALF_ROUND_UNITS)
    assert len(rules.half_round) == sp.half_round_size(len(sp.units_by_share(sp._metas([folder]), rules)[sp.TEST]))


@pytest.mark.cpp
def test_test_trunks_cli_k399_040_r5(tmp_path):
    from shard_kit import perspective
    from uranium import shard as sh

    trunk = _h("tt")
    folder = tmp_path / "f"
    games = [_h(f"pg{i}") for i in range(3)]
    with sh.BundleFolder(folder) as f:
        for g in games[:2]:
            f.append(perspective(bytes.fromhex(g), src="branch", trunk=trunk))
    root = _root(tmp_path, games)
    (root / sp.TEST_ONLY_PROBE_TRUNKS).unlink()
    assert sp.main(["test-trunks", "--root", str(root), str(folder)]) == 1
    assert not (root / sp.TEST_ONLY_PROBE_TRUNKS).exists()
    assert sp.main(["test-trunks", "--allow-missing", "--root", str(root), str(folder)]) == 0
    assert sp.read_hash_list(root / sp.TEST_ONLY_PROBE_TRUNKS) == {trunk}


def test_select_split_k379_k382_040_r5(tmp_path):
    metas = [_meta(i, "scr_ladder") for i in range(2000)]
    items = [SimpleNamespace(meta=m) for m in metas]
    root = _root(tmp_path)
    with pytest.raises(ValueError, match="half-round"):
        sp.select(items, sp.load_rules(root))
    drawn = sp.draw_half_round(metas, sp.load_rules(root))
    sp.write_hash_list(root / sp.HALF_ROUND_UNITS, drawn)
    rules = sp.load_rules(root)
    out = sp.select(items, rules)
    kept = {id(it) for k in (sp.TRAIN, sp.VAL, sp.TEST) for it in out[k]}
    assert len(kept) == 2000
    assert {sp.unit_of(it.meta) for it in out[sp.HALF_ROUND]} == set(drawn)
    assert all(it in out[sp.VAL] for it in out[sp.HALF_ROUND])
    sp.write_hash_list(root / sp.HALF_ROUND_UNITS, [sp.unit_of(it.meta) for it in out[sp.TRAIN][:1]])
    with pytest.raises(ValueError, match="validation"):
        sp.select(items, sp.load_rules(root))


def test_half_round_bc_sample_bc_sources_only_k550_041_r14_040_r5(tmp_path):
    metas = [_meta(i, ("scr_ladder", "botgen", "iron", "stardata")[i % 4]) for i in range(4000)]
    root = _root(tmp_path, [], [_h(f"p{i}") for i in range(150)])
    rules = sp.load_rules(root)
    bc = ("scr_ladder", "botgen", "stardata")
    drawn, rec = sp.draw_half_round_bc(metas, rules, bc)
    units = sp.units_by_share([m for m in metas if m["src"] in bc], rules)
    assert len(drawn) == sp.half_round_size(len(units[sp.TEST])) == rec["units"] and set(drawn) <= units[sp.VAL]
    assert rec["sources"] == sorted(bc) and rec["test_units"] == len(units[sp.TEST]) and rec["seed"] == 20261205
    assert drawn == sp.draw_half_round_bc(metas[::-1], rules, reversed(bc))[0]
    full = sp.draw_half_round(metas, rules)
    iron = {sp.unit_of(m) for m in metas if m["src"] == "iron"}
    assert len(full) > len(drawn) and not iron & set(drawn)
    with pytest.raises(ValueError, match="--sources"):
        sp.draw_half_round_bc(metas, rules, ())
    items = [SimpleNamespace(meta=m) for m in metas]
    sp.write_hash_list(root / sp.HALF_ROUND_UNITS, full)
    assert sp.HALF_ROUND_BC not in sp.select(items, sp.load_rules(root))
    sp.write_hash_list(root / sp.HALF_ROUND_BC_UNITS, drawn)
    out = sp.select(items, sp.load_rules(root))
    assert {sp.unit_of(it.meta) for it in out[sp.HALF_ROUND_BC]} == set(drawn) and all(it in out[sp.VAL] for it in out[sp.HALF_ROUND_BC])
    assert {sp.unit_of(it.meta) for it in out[sp.HALF_ROUND]} == set(full)
    sp.write_hash_list(root / sp.HALF_ROUND_BC_UNITS, [sp.unit_of(it.meta) for it in out[sp.TRAIN][:1]])
    with pytest.raises(ValueError, match="validation"):
        sp.select(items, sp.load_rules(root))


@pytest.mark.cpp
def test_half_round_bc_cli_draws_once_k550_040_r5(tmp_path):
    import json

    from shard_kit import perspective
    from uranium import shard as sh

    folder = tmp_path / "f"
    with sh.BundleFolder(folder) as f:
        for i in range(600):
            f.append(perspective(bytes.fromhex(_h(f"g{i}")), src=("scr_ladder", "iron")[i % 2]))
    root = _root(tmp_path)
    with pytest.raises(SystemExit):
        sp.main(["half-round", "--bc", "--root", str(root), str(folder)])
    with pytest.raises(SystemExit):
        sp.main(["half-round", "--sources", "scr_ladder", "--root", str(root), str(folder)])
    assert sp.main(["half-round", "--bc", "--sources", "scr_ladder", "--root", str(root), str(folder)]) == 0
    first = (root / sp.HALF_ROUND_BC_UNITS).read_bytes()
    rec = json.loads((root / sp.HALF_ROUND_BC_UNITS).with_suffix(".json").read_text(encoding="utf-8"))
    assert rec["sources"] == ["scr_ladder"] and rec["units"] == len(sp.read_hash_list(root / sp.HALF_ROUND_BC_UNITS))
    assert not (root / sp.HALF_ROUND_UNITS).exists()
    assert sp.main(["half-round", "--bc", "--sources", "scr_ladder", "--root", str(root), str(folder)]) == 1
    assert (root / sp.HALF_ROUND_BC_UNITS).read_bytes() == first
    assert sp.load_rules(root).half_round_bc == sp.read_hash_list(root / sp.HALF_ROUND_BC_UNITS)
