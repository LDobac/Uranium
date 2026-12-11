import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

import train_dummy as td
from storage_fake_train import kill_tree
from test_shard_feed import _write_game
from uranium import ckpt
from uranium.storage import status, stop
from uranium.storage.config import StorageConfig
from uranium.storage.lock import peek_lock

pytestmark = pytest.mark.cpp

SCRIPT = Path(__file__).with_name("train_dummy.py")
TOTAL = 8


@pytest.fixture(autouse=True)
def no_stop(monkeypatch):
    monkeypatch.setattr(stop, "_state", None)


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    for g in (1, 2, 3):
        _write_game(d, g, crowd=True)
    return d


def _unbroken(data: Path, total: int = TOTAL) -> tuple[list, str]:
    r, parts = td.build(data)
    try:
        while r.step < total:
            assert r.train()
        return td.result(r, parts)
    finally:
        r.close()


def test_resume_in_process_is_bit_equal_k277_d33(tmp_path, data):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    want_loss, want = _unbroken(data)
    assert len(want_loss) == TOTAL
    for n in (1, 3, 5):
        r, parts = td.build(data)
        while r.step < n:
            assert r.train()
        d = tmp_path / f"ck{n}"
        d.mkdir()
        r.save(d)
        r.close()
        torch.manual_seed(999)
        r2, parts2 = td.build(data)
        torch.rand(5)
        r2.load(d)
        assert r2.step == n
        while r2.step < TOTAL:
            assert r2.train()
        got_loss, got = td.result(r2, parts2)
        r2.close()
        assert got_loss == want_loss and got == want, n


def test_rng_state_roundtrip():
    torch = pytest.importorskip("torch")
    import random

    import numpy as np

    s = ckpt.rng_state()
    a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    ckpt.set_rng_state(s)
    assert (random.random(), float(np.random.rand()), float(torch.rand(1))) == a


def _cfg(tmp_path: Path, host: str) -> StorageConfig:
    (tmp_path / "shared" / "checkpoints").mkdir(parents=True, exist_ok=True)
    return StorageConfig(tmp_path / "shared", tmp_path / f"cache-{host}", host)


def _spawn(tmp_path: Path, data: Path, tick: float, *extra: str) -> subprocess.Popen:
    c = _cfg(tmp_path, "pc-a")
    cmd = [sys.executable, str(SCRIPT), "--data", str(data), "--shared", str(c.shared), "--cache", str(c.cache), "--host", "pc-a",
           "--total", str(TOTAL), "--every", "2", "--tick", str(tick), *extra]
    return subprocess.Popen(cmd, stderr=subprocess.DEVNULL)


def _latest(c: StorageConfig) -> int:
    try:
        return int((c.shared / "checkpoints" / "r" / "LATEST").read_text().strip().removeprefix("ckpt-"))
    except (OSError, ValueError):
        return -1


def _final(c: StorageConfig) -> tuple[dict, Path]:
    run = c.shared / "checkpoints" / "r"
    d = run / (run / "LATEST").read_text().strip()
    return json.loads((d / ckpt.STATE).read_text()), d


def _wait(what: str, secs: float, f) -> None:
    end = time.monotonic() + secs
    while not f():
        assert time.monotonic() < end, f"timed out waiting for {what}"
        time.sleep(0.05)


def _result_of(d: Path, data: Path) -> tuple[list, str]:
    r, parts = td.build(data)
    r.load(d)
    out = td.result(r, parts)
    r.close()
    return out


def test_killed_dummy_training_resumes_bit_equal_k277_d33_061_ac1(tmp_path, data):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    want = _unbroken(data)
    c = _cfg(tmp_path, "pc-a")
    p = _spawn(tmp_path, data, 0.4)
    _wait("a pushed checkpoint", 120, lambda: _latest(c) >= 2)
    kill_tree(p)
    before = _latest(c)
    assert 2 <= before < TOTAL and not status.is_done(c, "r")
    assert _spawn(tmp_path, data, 0.0).wait(timeout=300) == 0
    assert status.is_done(c, "r")
    st, d = _final(c)
    assert st["step"] == TOTAL
    assert _result_of(d, data) == want
    starts = [l["step"] for l in status.read_devices(c, "r") if l["event"] == "start"]
    assert starts == [0, before]


def test_stop_file_checkpoints_and_releases_then_resumes(tmp_path, data):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    want = _unbroken(data)
    c = _cfg(tmp_path, "pc-a")
    flag = tmp_path / "STOP"
    p = _spawn(tmp_path, data, 0.4, "--stop-file", str(flag))
    _wait("a pushed checkpoint", 120, lambda: _latest(c) >= 2)
    flag.write_text("")
    assert p.wait(timeout=300) == 0
    at = _latest(c)
    assert at < TOTAL and not status.is_done(c, "r") and peek_lock(c, "r") is None
    stops = [l for l in status.read_devices(c, "r") if l["event"] == "stop"]
    assert stops[-1]["reason"] == "stop-file" and stops[-1]["step"] == at
    assert _spawn(tmp_path, data, 0.0, "--stop-file", str(flag)).wait(timeout=120) == 0
    assert _latest(c) == at
    flag.unlink()
    assert _spawn(tmp_path, data, 0.0, "--stop-file", str(flag)).wait(timeout=300) == 0
    st, d = _final(c)
    assert st["step"] == TOTAL and status.is_done(c, "r")
    assert _result_of(d, data) == want


def _take(r: ckpt.Resumable, n: int) -> list:
    out = []
    for _ in range(n):
        c = r.next_chunk()
        out.append((r.epoch, c.rows.tobytes(), c.label.tobytes(), c.self_obs["scalar"].tobytes()))
        c.release()
    return out


def test_resumable_saved_exactly_at_epoch_end_k277(tmp_path, data):
    r, _ = td.build(data)
    r.start()
    k = 0
    while (c := r.feed.next()) is not None:
        c.release()
        k += 1
    r.close()
    r, _ = td.build(data)
    want = _take(r, k + 4)
    r.close()
    assert want[k - 1][0] == 0 and want[k][0] == 1
    r, _ = td.build(data)
    _take(r, k)
    d = tmp_path / "end"
    d.mkdir()
    r.save(d)
    r.close()
    r, _ = td.build(data)
    r.load(d)
    assert r.epoch == 0
    assert _take(r, 4) == want[k:]
    r.close()
