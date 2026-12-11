from dataclasses import dataclass, fields

import numpy as np
import torch

LONG = ("entity_cat", "entity_cell", "scalar_cat")
BOOL = ("entity_mask", "type_mask", "unit_cap", "loc_class_mask", "is_building", "last_action_unknown")
PER_ENTITY = ("entity_cat", "entity_cont", "entity_mask", "entity_cell", "entity_pos", "unit_cap", "is_building")


def _map(obj, fn):
    return type(obj)(**{f.name: fn(getattr(obj, f.name)) for f in fields(obj)})


@dataclass
class ObsBatch:
    entity_cat: torch.Tensor
    entity_cont: torch.Tensor
    entity_mask: torch.Tensor
    entity_cell: torch.Tensor
    entity_pos: torch.Tensor
    spatial: torch.Tensor
    scalar: torch.Tensor
    scalar_cat: torch.Tensor
    type_mask: torch.Tensor
    unit_cap: torch.Tensor
    loc_class_mask: torch.Tensor
    is_building: torch.Tensor
    last_action_unknown: torch.Tensor

    @property
    def rows(self) -> int:
        return self.scalar.shape[0]

    def to(self, device) -> "ObsBatch":
        return _map(self, lambda t: t.to(device))

    def index(self, idx) -> "ObsBatch":
        return _map(self, lambda t: t[idx])


@dataclass
class ActionBatch:
    action: torch.Tensor
    queued: torch.Tensor
    selected: torch.Tensor
    target_unit: torch.Tensor
    target_loc: torch.Tensor

    def to(self, device) -> "ActionBatch":
        return _map(self, lambda t: t.to(device))

    def index(self, idx) -> "ActionBatch":
        return _map(self, lambda t: t[idx])


@dataclass
class PrivBatch:
    summary: torch.Tensor

    def to(self, device) -> "PrivBatch":
        return PrivBatch(self.summary.to(device))


def _pad(a: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n, *a.shape[1:]), a.dtype)
    out[:a.shape[0]] = a[:n]
    return out


def collate(rows: list[dict], n: int | None = None) -> ObsBatch:
    n = max(1, max(len(r["entity_mask"]) for r in rows)) if n is None else n
    out = {}
    for f in fields(ObsBatch):
        k = f.name
        vals = []
        for r in rows:
            v = r.get(k)
            if v is None:
                v = np.zeros(len(r["entity_mask"]), np.uint8) if k == "is_building" else np.zeros((), np.uint8)
            v = np.asarray(v)
            vals.append(_pad(v, n) if k in PER_ENTITY else v)
        t = torch.from_numpy(np.stack(vals))
        out[k] = t.bool() if k in BOOL else t.long() if k in LONG else t.float()
    return ObsBatch(**out)
