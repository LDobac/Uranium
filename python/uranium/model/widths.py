import gc
import time

import torch

from uranium.env import env_choice

GRAPH_TRIM = "URANIUM_TRAIN_GRAPH_TRIM"


def graph_trim() -> bool:
    return env_choice(GRAPH_TRIM, ("off", "on"), "off") == "on"


def collect(device) -> dict:
    before = torch.cuda.memory_allocated(device)
    t = time.perf_counter()
    gc.collect()
    s = time.perf_counter() - t
    return {"alloc_before_gib": before / 2**30, "alloc_after_gib": torch.cuda.memory_allocated(device) / 2**30, "gc_s": s}


class NewWidths:
    def __init__(self):
        self.seen: set = set()
        self.fresh: list = []
        self.spans: list = []

    def watch(self, fns: tuple) -> tuple:
        front, rows, out = fns
        return (lambda enc, obs: self._call("front", obs.entity_mask.shape, front, enc, obs),
                lambda enc, e_in, obs, fused: self._call("rows", e_in.shape[:2], rows, enc, e_in, obs, fused), out)

    def _call(self, part: str, shape, fn, *args):
        key = (part, *shape)
        if key in self.seen:
            return fn(*args)
        t = time.perf_counter()
        got = fn(*args)
        self.fresh.append({"part": part, "rows": shape[0], "width": shape[1], "s": time.perf_counter() - t})
        self.seen.add(key)
        return got

    def settle(self, device) -> None:
        if self.fresh:
            fresh, self.fresh = self.fresh, []
            self.spans.append({"new": fresh, **collect(device)})

    def take(self) -> list:
        spans, self.spans = self.spans, []
        return spans
