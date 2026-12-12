import os

import numpy as np
import pytest

from uranium.diag import binstats as bs

DIMS = {"privileged": 383, "self_scalar": 449, "self_visible": 134, "self_map": 1664}


def rows(seed, n, cols):
    g = np.random.default_rng(seed)
    return g.integers(0, 40, (n, cols)) * (g.random((n, cols)) < 0.3)


def test_cli_loads_env_file_001_r9(tmp_path, monkeypatch):
    f = tmp_path / "host.env"
    f.write_text(f"URANIUM_SHARED_DIR={tmp_path / 'shared'}\n", encoding="utf-8")
    monkeypatch.setenv("URANIUM_ENV_FILE", str(f))
    monkeypatch.delenv("URANIUM_SHARED_DIR", raising=False)
    with pytest.raises(SystemExit):
        bs.main(["--help"])
    assert os.environ["URANIUM_SHARED_DIR"] == str(tmp_path / "shared")


def test_kinds_layout_035_r2():
    p, s = bs.priv_kinds(), bs.self_kinds(DIMS)
    assert len(p) == 383 and len(s) == 2247
    assert p[:5] == ["resource"] * 2 + ["supply"] * 3 and p[5:68] == ["upgrade"] * 63 and p[68:115] == ["binary"] * 47
    assert p[115:] == ["count"] * 268
    assert s[:2] == ["time"] * 2 and s[2:4] == ["resource"] * 2 and s[4:7] == ["supply"] * 3
    assert s[7:70] == ["upgrade"] * 63 and s[70:227] == ["binary"] * 157
    assert s[227:583] == ["count"] * 356 and s[583:] == ["map"] * 1664


def test_partial_sums_equal_one_pass_035_r3():
    a, b, c = rows(0, 50, 7), rows(1, 30, 7), rows(2, 20, 7)
    one = bs.Stats()
    for x in (a, b, c):
        one.add_rows("s", x)
    p1, p2 = bs.Stats(), bs.Stats()
    p1.add_rows("s", a)
    p2.add_rows("s", b)
    p2.add_rows("s", c)
    k1, c1, v1, n1 = one.final()["s"]
    k2, c2, v2, n2 = bs.Stats().merge(p2).merge(p1).final()["s"]
    assert np.array_equal(k1, k2) and np.array_equal(c1, c2) and (v1, n1) == (v2, n2) == (3, 100)
    col, val = bs.decode(k1)
    allv = np.concatenate([a, b, c])
    for j in range(7):
        u, n = np.unique(allv[:, j], return_counts=True)
        assert np.array_equal(val[col == j], u) and np.array_equal(c1[col == j], n)


def test_save_load_roundtrip(tmp_path):
    st = bs.Stats()
    st.add_rows("a", rows(3, 10, 4))
    st.add_rows("b", rows(4, 5, 4))
    st.save(tmp_path / "p.npz", {"part": "x"})
    got, meta = bs.Stats.load(tmp_path / "p.npz")
    assert meta["part"] == "x" and [s["src"] for s in meta["sources"]] == ["a", "b"]
    for s in ("a", "b"):
        x, y = st.final()[s], got.final()[s]
        assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and x[2:] == y[2:]


def test_percentile_and_reps_035_r3():
    vals, cnt = np.array([0, 1, 2, 9]), np.array([9000, 985, 10, 5])
    assert bs.percentile(vals, cnt) == 2
    assert bs.percentile(vals, cnt, 0.9997) == 9
    r = bs.log_reps(1000)
    assert len(r) == 64 and r[0] == 0.0 and r[-1] == pytest.approx(1000, rel=1e-6) and all(x < y for x, y in zip(r, r[1:]))
    m = bs.map_reps()
    assert len(m) == 16 and m[0] == 0.0 and m[-1] == 1.0


def test_table_rules_035_s2_1(tmp_path):
    n_stat = bs.stat_columns(DIMS)
    x = np.zeros((10000, n_stat), np.int64)
    x[:, 0] = np.arange(10000)
    x[:, 120] = np.where(np.arange(10000) < 9995, 3, 50)
    x[:3, 120] = 0
    st = bs.Stats()
    st.add_rows("s", x)
    k, c, v, n = st.final()["s"]
    t = bs.build_table(k, c, DIMS, {"data": "t"})
    p = t["priv"]
    assert p["mode"][0] == "reps" and p["n_bins"][0] == 64 and t["reps"][p["reps"][0]][-1] == pytest.approx(9989, rel=1e-6)
    assert p["p999"][120] == 3 and p["max"][120] == 50 and p["n_bins"][120] == 5
    assert p["n_bins"][5] == 4 and p["n_bins"][68] == 2 and p["n_bins"][200] == 2
    s = t["self"]
    assert s["n_bins"][583:] == [16] * 1664 and set(s["reps"][583:]) == {"map16"}
    assert s["mode"][0] == "reps" and s["n_bins"][0] == 64
    path = tmp_path / "b.toml"
    path.write_text(bs.to_toml(t), encoding="utf-8")
    back = bs.load_table(path)
    assert back["priv"]["n_bins"] == p["n_bins"] and back["self"]["n_bins"] == s["n_bins"]
    assert back["reps"] == t["reps"]


def test_bin_table_matches_cpp_rules():
    pytest.importorskip("uranium.wmlabel")
    from uranium import cpp

    try:
        cpp.load()
    except OSError:
        pytest.skip("C++ library not built")
    t = {"reps": {"r": bs.log_reps(100)}, "priv": {"mode": ["reps", "int"], "n_bins": [64, 5], "reps": ["r", ""]}}
    tb = bs.bin_table(t, "priv")
    r = t["reps"]["r"]
    mid = np.float32(r[10] + 0.25 * (r[11] - r[10]))
    b, w = tb.bin(np.array([[100.0, 2.0], [0.0, 9.0], [5000.0, 4.0], [mid, 3.7]], np.float32))
    assert b.tolist() == [[63, 2], [0, 4], [63, 4], [10, 3]]
    assert w[0, 0] == 0.0 and w[1, 0] == 0.0
    assert w[3, 0] == pytest.approx(0.25, abs=1e-4) and w[3, 1] == 0.0


def test_committed_table_matches_layout_035_r2():
    t = bs.load_table()
    assert t["priv"]["kind"] == bs.priv_kinds() and t["self"]["kind"] == bs.self_kinds(DIMS)
    assert all(b == 64 for k, b in zip(t["priv"]["kind"], t["priv"]["n_bins"]) if k in bs.LOG_KINDS)
    for g in bs.GROUPS:
        x = t[g]
        assert all(b == p + 2 for k, b, p in zip(x["kind"], x["n_bins"], x["p999"]) if k == "count")
        for k, r, p in zip(x["kind"], x["reps"], x["p999"]):
            if k in bs.LOG_KINDS:
                assert t["reps"][r][0] == 0.0 and t["reps"][r][-1] == pytest.approx(p, rel=1e-6)


def test_merge_checks_missing_parts(tmp_path):
    st = bs.Stats()
    st.add_rows("s", rows(5, 4, 3))
    (tmp_path / "parts").mkdir()
    st.save(tmp_path / "parts" / "part_0.npz", {"part": "part_0", "entries": 1, "skipped": {}})
    bs.write_part_list(tmp_path, ["part_0", "part_1"])
    with pytest.raises(SystemExit):
        bs.merge_dir(tmp_path)
    got, infos = bs.merge_dir(tmp_path, partial=True)
    assert len(infos) == 1
    st.save(tmp_path / "parts" / "part_1.npz", {"part": "part_1", "entries": 1, "skipped": {}})
    got, infos = bs.merge_dir(tmp_path)
    assert got.final()["s"][2] == 2
    with pytest.raises(SystemExit):
        bs.write_part_list(tmp_path, ["part_0"])
    with pytest.raises(SystemExit):
        bs.merge_dir(tmp_path / "parts")
