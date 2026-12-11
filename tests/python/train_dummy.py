import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from uranium import ckpt  # noqa: E402
from uranium.shard import loader as ld  # noqa: E402
from uranium.shard import trainfeed  # noqa: E402
from uranium.shard.trainfeed import Options, TrainFeed  # noqa: E402
from uranium.storage import stop  # noqa: E402
from uranium.storage.config import StorageConfig  # noqa: E402
from uranium.storage.session import TrainSession  # noqa: E402

LANES, STEPS, CHUNKS, HIDDEN, ACTIONS, SEED, EPOCHS = 2, 4, 2, 16, 32, 21, 3
SOURCES = trainfeed.SOURCE_TABLE + ("test",)


class Model(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.inp = nn.Linear(n_in, HIDDEN)
        self.drop = nn.Dropout(0.2)
        self.gru = nn.GRUCell(HIDDEN, HIDDEN)
        self.head = nn.Linear(HIDDEN, ACTIONS)


class Lanes:
    def __init__(self):
        self.h = torch.zeros(LANES, HIDDEN)

    def state_dict(self) -> dict:
        return {"h": self.h.clone()}

    def load_state_dict(self, d: dict) -> None:
        self.h = d["h"].clone()


class Ema:
    def __init__(self, model: nn.Module, decay: float = 0.9):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model: nn.Module) -> None:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                self.shadow[k].mul_(self.decay).add_(v, alpha=1 - self.decay)

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, d: dict) -> None:
        self.shadow = {k: v.clone() for k, v in d.items()}


def build(folder: Path):
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    items = ld.catalog([folder])
    with TrainFeed.create(items, LANES, STEPS, seed=SEED, opt=Options(buffers=3, sources=SOURCES)) as tf:
        n_in = tf.dims["scalar"]
    model = Model(n_in)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: min(1.0, (u + 1) / 3))
    ema = Ema(model)
    lanes = Lanes()

    def feed_of(epoch: int, state: dict | None, known: dict) -> TrainFeed:
        o = Options(buffers=3, known_invalid=known, sources=SOURCES)
        if state is not None:
            return TrainFeed.resume(items, state, opt=o)
        return TrainFeed.create(items, LANES, STEPS, seed=SEED, epoch=epoch, opt=o)

    def update(r: ckpt.Resumable) -> bool:
        model.train()
        loss = torch.zeros(())
        n = 0
        for _ in range(CHUNKS):
            c = r.next_chunk()
            if c is None:
                return False
            x = torch.from_numpy(c.self_obs["scalar"].reshape(LANES, STEPS, -1).copy())
            rows = c.rows
            act = torch.from_numpy((c.label["action"].astype(np.int64) % ACTIONS).reshape(LANES, STEPS))
            w = torch.from_numpy(rows["bc_weight"].astype(np.float32) * ((rows["flags"] & trainfeed.ROW_VALID) != 0))
            start = torch.from_numpy((rows["flags"] & trainfeed.ROW_START) != 0)
            h = lanes.h
            for t in range(STEPS):
                h = torch.where(start[:, t, None], torch.zeros_like(h), h)
                h = model.gru(model.drop(torch.relu(model.inp(x[:, t]))), h)
                ce = nn.functional.cross_entropy(model.head(h), act[:, t], reduction="none")
                loss = loss + (ce * w[:, t]).sum()
                n += int(w[:, t].sum())
            lanes.h = h
            c.release()
        loss = loss / max(n, 1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        ema.update(model)
        lanes.h = lanes.h.detach()
        r.counters.setdefault("loss", []).append(float(loss.detach()))
        r.counters["epoch_at"] = r.epoch
        return True

    parts = {"model": model, "optimizer": opt, "scheduler": sched, "ema": ema, "lanes": lanes}
    return ckpt.Resumable(parts, feed_of, update, epochs=EPOCHS), parts


def result(r: ckpt.Resumable, parts: dict) -> tuple[list, str]:
    return list(r.counters.get("loss", [])), ckpt.digest({k: v.state_dict() for k, v in parts.items()})


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--shared", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--total", type=int, required=True)
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--tick", type=float, default=0.0)
    p.add_argument("--stop-file", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    stop.install_stop_handler("dummy")
    cfg = StorageConfig(a.shared, a.cache, a.host, heartbeat_every=0.2)
    r, _ = build(a.data)
    if a.tick:
        inner = r.update

        def slow(x):
            time.sleep(a.tick)
            return inner(x)

        r.update = slow
    s = TrainSession(cfg, "r", a.total, a.every, 0, {"backend": "cpu", "precision": "f32"}, tag="dummy", stop_file=a.stop_file)
    try:
        return s.train(r)
    finally:
        r.close()


if __name__ == "__main__":
    sys.exit(main())
