import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from uranium.storage import stop  # noqa: E402
from uranium.storage.config import StorageConfig  # noqa: E402
from uranium.storage.lock import NO_TAKE_OVER, LockInfo, TakeOver  # noqa: E402
from uranium.storage.session import TrainSession  # noqa: E402


def kill_tree(p: subprocess.Popen) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        p.kill()
    p.wait()


class FakeTrainer:
    def __init__(self, seed: int = 7, tick: float = 0.0, data: int | None = None):
        self.step = 0
        self.digest = hashlib.sha256(b"init").hexdigest()
        self.rng = random.Random(seed)
        self.tick = tick
        self.data = data

    def train(self) -> bool:
        if self.data is not None and self.step >= self.data:
            return False
        if self.tick:
            time.sleep(self.tick)
        self.digest = hashlib.sha256(f"{self.digest}:{self.rng.getrandbits(64)}".encode()).hexdigest()
        self.step += 1
        return True

    def save(self, d: Path) -> None:
        v, s, g = self.rng.getstate()
        (d / "train_state.json").write_text(json.dumps({"step": self.step, "digest": self.digest, "rng": [v, list(s), g]}))

    def load(self, d: Path) -> None:
        st = json.loads((d / "train_state.json").read_text())
        self.step = st["step"]
        self.digest = st["digest"]
        v, s, g = st["rng"]
        self.rng.setstate((v, tuple(s), g))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--shared", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--total", type=int, required=True)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--tick", type=float, default=0.0)
    p.add_argument("--take-over", action="store_true")
    p.add_argument("--take-over-if")
    p.add_argument("--local", action="store_true")
    a = p.parse_args()
    stop.install_stop_handler("fake")
    cfg = StorageConfig(a.shared, a.cache, a.host, shared_local=a.local, heartbeat_every=0.2)
    take = TakeOver.force() if a.take_over else TakeOver.if_unchanged(LockInfo.from_json(json.loads(a.take_over_if))) if a.take_over_if else NO_TAKE_OVER
    s = TrainSession(cfg, a.run, a.total, a.every, 0, {"backend": "cpu", "precision": "f32"}, take, "fake")
    return s.train(FakeTrainer(tick=a.tick))


if __name__ == "__main__":
    sys.exit(main())
