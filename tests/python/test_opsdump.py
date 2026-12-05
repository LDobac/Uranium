import json
from pathlib import Path

from uranium.measure import opsdump as D


def test_052_r10_cache_path_per_game():
    rep = Path("eval/job7/02-rush/replays/g12.rep")
    assert D.cache_path(Path("c"), rep, "ab") == Path("c/job7/02-rush/g12.ops.json")
    assert D.cache_path(Path("c"), Path("x/foo.rep"), "ab") == Path("c/ab.ops.json")


def test_052_r10_cached_game_is_not_counted_again(tmp_path, monkeypatch, capsys):
    rep = tmp_path / "a.rep"
    rep.write_bytes(b"rep")
    import hashlib

    sha = hashlib.sha256(b"rep").hexdigest()

    class E:
        perspective = 0
        rep_sha256 = bytes.fromhex(sha)

    class R:
        def __init__(self, folder):
            self.entries = [E()]

        def meta(self, e):
            return {"game_info": {"players": [{"is_self": True, "race": 1}]}, "map_hash": "ab"}

    calls = []
    monkeypatch.setattr(D, "Reader", R)
    monkeypatch.setattr(D, "measure", lambda *a: calls.append(a) or {"perspective": 0, "frames": 3, "ops": {}, "rush_combat": None})
    args = [str(rep), "--shards", str(tmp_path), "--cache", str(tmp_path / "c")]
    assert D.main(args) == 0 and len(calls) == 1
    assert D.main(args) == 0 and len(calls) == 1
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert lines[0] == lines[1] and lines[0]["frames"] == 3
    assert D.main(args + ["--stride", "16"]) == 1


def test_052_r7_perspectives_terran_only_and_precompute_required(tmp_path):
    import pytest

    class E:
        def __init__(self, p, race):
            self.perspective, self.race, self.rep_sha256 = p, race, bytes(32)

    class R:
        entries = [E(1, 1), E(0, 1), E(2, 0)]

        def meta(self, e):
            return {"game_info": {"players": [{"is_self": True, "race": e.race}]}}

    assert [e.perspective for e in D.perspectives(R(), "00" * 32, None)] == [0, 1]
    with pytest.raises(D.OpsDumpError, match="not a Terran"):
        D.perspectives(R(), "00" * 32, 2)
    with pytest.raises(D.OpsDumpError, match="URANIUM_MAPS_DIR"):
        D.map_pre({"map_hash": "ab"}, None)
    with pytest.raises(D.OpsDumpError, match="no map precompute"):
        D.map_pre({"map_hash": "ab"}, tmp_path)
