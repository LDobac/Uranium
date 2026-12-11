import hashlib
import json
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np

VERSION = 1
STATE = "train_state.json"
TENSORS = "train_state.pt"


def rng_state() -> dict:
    import torch

    out = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def set_rng_state(s: dict) -> None:
    import torch

    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s:
        if not torch.cuda.is_available() or torch.cuda.device_count() != len(s["cuda"]):
            raise RuntimeError("checkpoint has CUDA random states for a different device count")
        torch.cuda.set_rng_state_all(s["cuda"])


def digest(state: dict) -> str:
    import torch

    h = hashlib.sha256()

    def walk(k, v):
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous().reshape(-1)
            h.update(f"{k}:{t.dtype}:{tuple(v.shape)}\n".encode())
            h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
        elif isinstance(v, dict):
            for kk in sorted(v, key=str):
                walk(f"{k}.{kk}", v[kk])
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(f"{k}[{i}]", x)
        else:
            h.update(f"{k}={v!r}\n".encode())

    walk("", state)
    return h.hexdigest()


def _keys(d: dict) -> list:
    return [[k[0], int(k[1]), bool(v)] for k, v in sorted(d.items())]


class Resumable:
    def __init__(self, parts: dict, feed_of: Callable, update: Callable, epochs: int | None = None):
        self.parts = parts
        self.feed_of = feed_of
        self.update = update
        self.epochs = epochs
        self.step = 0
        self.epoch = 0
        self.counters: dict = {}
        self.known_invalid: dict = {}
        self.feed = None

    def _open(self, state: dict | None) -> None:
        if self.feed is not None:
            self.known_invalid.update(self.feed.known_invalid())
            self.feed.close()
        self.feed = self.feed_of(self.epoch, state, dict(self.known_invalid))

    def start(self) -> None:
        if self.feed is None:
            self._open(None)

    def next_chunk(self):
        self.start()
        while True:
            c = self.feed.next()
            if c is not None:
                return c
            if self.epochs is not None and self.epoch + 1 >= self.epochs:
                return None
            self.epoch += 1
            self._open(None)

    def train(self) -> bool:
        self.start()
        if not self.update(self):
            return False
        self.step += 1
        return True

    def save(self, d: Path) -> None:
        import torch

        d = Path(d)
        self.start()
        self.known_invalid.update(self.feed.known_invalid())
        torch.save({"version": VERSION, "parts": {k: v.state_dict() for k, v in self.parts.items()}, "rng": rng_state()}, d / TENSORS)
        meta = {"version": VERSION, "step": self.step, "epoch": self.epoch, "feed": self.feed.state(), "counters": self.counters,
                "known_invalid": _keys(self.known_invalid)}
        (d / STATE).write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")

    def load(self, d: Path) -> None:
        import torch

        d = Path(d)
        meta = json.loads((d / STATE).read_text(encoding="utf-8"))
        if meta.get("version") != VERSION:
            raise RuntimeError(f"{d / STATE}: checkpoint version {meta.get('version')}")
        blob = torch.load(d / TENSORS, map_location="cpu", weights_only=False)
        if blob.get("version") != VERSION or set(blob["parts"]) != set(self.parts):
            raise RuntimeError(f"{d / TENSORS}: parts {sorted(blob['parts'])}, expected {sorted(self.parts)}")
        for k, v in self.parts.items():
            v.load_state_dict(blob["parts"][k])
        self.step, self.epoch, self.counters = int(meta["step"]), int(meta["epoch"]), meta["counters"]
        self.known_invalid = {(h, p): bool(v) for h, p, v in meta["known_invalid"]}
        if self.feed is not None:
            self.feed.close()
            self.feed = None
        self._open(meta["feed"])
        set_rng_state(blob["rng"])

    def close(self) -> None:
        if self.feed is not None:
            self.feed.close()
            self.feed = None
