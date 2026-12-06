import json
import struct

import numpy as np

from uranium import proto
from uranium.shard import build


def test_gameinfo_keeps_cp949_slot_name_bytes_048_r3_048_r13(tmp_path, monkeypatch):
    name = "\ud14c\ub780".encode("cp949")
    players = np.zeros(2, dtype=proto.PLAYER)
    players["id"] = [0, 3]
    players["name"] = [b"Terran", name]
    path = tmp_path / "gameinfo.bin"
    path.write_bytes(struct.pack("<HHIII", 0, 0, 0, 0, len(players)) + players.tobytes())
    monkeypatch.setattr(build.cpp, "zstd_compress", lambda data, level: b"")

    meta, names = build.read_gameinfo(path)

    assert names == {0: b"Terran", 3: name}
    assert json.loads(json.dumps(meta))["players"][1]["name"] == name.decode("utf-8", errors="replace")
