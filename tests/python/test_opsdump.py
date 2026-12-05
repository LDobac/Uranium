import json
from pathlib import Path

from uranium.measure import opsdump as D


def test_052_r10_cache_path_per_game():
    rep = Path("eval/job7/02-rush/replays/g12.rep")
    assert D.cache_path(Path("c"), rep, "ab", 0) == Path("c/job7/02-rush/g12.ops.json")
    assert D.cache_path(Path("c"), Path("x/foo.rep"), "ab", 1) == Path("c/ab.p1.ops.json")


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
            return {"game_info": {"players": [{"is_self": True, "race": 1}]}}

    calls = []
    monkeypatch.setattr(D, "Reader", R)
    monkeypatch.setattr(D, "measure", lambda *a: calls.append(a) or {"perspective": 0, "frames": 3, "ops": {}, "rush_combat": None})
    args = [str(rep), "--shards", str(tmp_path), "--cache", str(tmp_path / "c")]
    assert D.main(args) == 0 and len(calls) == 1
    assert D.main(args) == 0 and len(calls) == 1
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert lines[0] == lines[1] and lines[0]["frames"] == 3
    assert D.main(args + ["--stride", "16"]) == 1
