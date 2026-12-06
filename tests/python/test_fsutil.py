import os
import time

from uranium.fsutil import STALE_PART_SECONDS, write_durable


def test_resume_write_durable_removes_stale_part_of_same_name(tmp_path):
    target = tmp_path / "g41.json"
    stale = tmp_path / "g41.json.1.abc.part"
    fresh = tmp_path / "g41.json.2.def.part"
    other = tmp_path / "g42.json.1.abc.part"
    for p in (stale, fresh, other):
        p.write_bytes(b"x")
    old = time.time() - STALE_PART_SECONDS - 10
    os.utime(stale, (old, old))
    os.utime(other, (old, old))
    write_durable(target, b"data")
    assert target.read_bytes() == b"data"
    assert not stale.exists()
    assert fresh.exists()
    assert other.exists()
