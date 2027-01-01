import os
import time

import pytest

from uranium import fsutil
from uranium.fsutil import STALE_PART_SECONDS, settle_tail, torn_file, torn_lines, write_durable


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


def test_settle_tail_keeps_the_cut_line_in_its_own_file_020_r23(tmp_path):
    p = tmp_path / "games.jsonl"
    settle_tail(p)
    assert not p.exists() and torn_lines(p) == 0
    first, last = '{"game_id":1}\n'.encode(), '{"game_id":2,"detail":"투혼"}\n'.encode()
    for n in range(len(last) + 1):
        torn_file(p).unlink(missing_ok=True)
        p.write_bytes(first + last[:n])
        settle_tail(p)
        settle_tail(p)
        if n >= len(last) - 1:
            assert p.read_bytes() == first + last and not torn_file(p).exists()
        else:
            assert p.read_bytes() == first and torn_lines(p) == (1 if n else 0)
            assert not n or torn_file(p).read_bytes() == last[:n] + b"\n"
    p.write_bytes(first + b"\0" * 9)
    settle_tail(p)
    assert p.read_bytes() == first and torn_file(p).read_bytes() == b"\0" * 9 + b"\n"
    p.write_bytes(first + b'{"ga')
    settle_tail(p)
    assert torn_file(p).read_bytes() == b"\0" * 9 + b'\n{"ga\n' and torn_lines(p) == 2


def test_settle_tail_interrupted_before_the_cut_loses_nothing_020_r23(tmp_path, monkeypatch):
    p = tmp_path / "games.jsonl"
    p.write_bytes(b'{"game_id":1}\n{"game')

    def stop(fd):
        raise OSError("power")

    monkeypatch.setattr(fsutil.os, "fsync", stop)
    with pytest.raises(OSError, match="power"):
        settle_tail(p)
    assert p.read_bytes() == b'{"game_id":1}\n{"game'
    monkeypatch.undo()
    settle_tail(p)
    assert p.read_bytes() == b'{"game_id":1}\n' and torn_file(p).read_bytes() == b'{"game\n{"game\n'
