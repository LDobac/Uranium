import numpy as np
import torch

from uranium import feat

ALIGN = 64
HOST_ONLY = ("entity_id", "is_building")
TORCH = {np.dtype(np.float32): torch.float32, np.dtype(np.int32): torch.int32, np.dtype(np.uint8): torch.uint8}


def _up(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def fields(dims: dict, n_cap: int) -> list[tuple[str, np.dtype, tuple]]:
    M, f32, i32, u8 = feat.MAP, np.dtype(np.float32), np.dtype(np.int32), np.dtype(np.uint8)
    return [("entity_cat", i32, (n_cap, feat.ENTITY_CAT)), ("entity_cont", f32, (n_cap, feat.ENTITY_CONT)), ("entity_mask", u8, (n_cap,)),
            ("entity_cell", i32, (n_cap,)), ("entity_pos", f32, (n_cap, 2)), ("spatial", f32, (feat.SPATIAL, M, M)),
            ("scalar", f32, (dims["scalar"],)), ("scalar_cat", i32, (feat.SCALAR_CAT,)), ("type_mask", u8, (dims["actions"],)),
            ("unit_cap", u8, (n_cap, feat.CAPS)), ("loc_class_mask", u8, (feat.LOC_CLASSES, M, M)), ("n", i32, ())]


class FeatBatch:
    def __init__(self, dims: dict, batch: int, n_cap: int = feat.N_MAX, device: str | torch.device = "cpu", buffers: int = 2,
                 threads: int = 1, max_bytes: int | None = None):
        if batch < 1 or buffers < 1:
            raise ValueError("batch and buffers must be >= 1")
        self.batch, self.n_cap, self.threads = batch, n_cap, threads
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.fields, off = [], 0
        for name, dt, shape in fields(dims, n_cap):
            size = dt.itemsize * int(np.prod(shape, dtype=np.int64))
            self.fields.append((name, dt, shape, off, size))
            off = _up(off + size)
        self.record = off
        self.bytes = buffers * batch * self.record * (2 if self.cuda else 1)
        if max_bytes is not None and self.bytes > max_bytes:
            raise ValueError(f"feature batch buffers need {self.bytes} bytes, over the limit {max_bytes} (batch {batch}, buffers {buffers})")
        self.copies = 0
        self.slot = 0
        self.host, self.dev, self.events, self.views, self.extra, self.recs = [], [], [], [], [], []
        for _ in range(buffers):
            h = torch.zeros(batch * self.record, dtype=torch.uint8, pin_memory=self.cuda)
            self.host.append(h)
            self.dev.append(torch.empty(batch * self.record, dtype=torch.uint8, device=self.device) if self.cuda else None)
            self.events.append(torch.cuda.Event() if self.cuda else None)
            rows = h.numpy().reshape(batch, self.record)
            v = {name: rows[:, o:o + s].view(dt).reshape((batch,) + shape) for name, dt, shape, o, s in self.fields}
            x = {"entity_id": np.zeros((batch, n_cap), np.uint32), "is_building": np.zeros((batch, n_cap), np.uint8)}
            recs = np.zeros(batch, feat.OBS)
            for i in range(batch):
                for name in feat.OBS_ARRAYS:
                    a = x[name] if name in HOST_ONLY else v[name]
                    recs[i][name] = a[i].ctypes.data
                recs[i]["n_cap"] = n_cap
            self.views.append(v)
            self.extra.append(x)
            self.recs.append(recs)
        self.n = 0

    def write(self, feats: list, frames: list[bytes]) -> np.ndarray:
        n = len(feats)
        if n != len(frames) or n > self.batch:
            raise ValueError(f"batch of {n} (frames {len(frames)}, capacity {self.batch})")
        k = self.slot
        if self.cuda:
            self.events[k].synchronize()
        msgs = [np.frombuffer(f, np.uint8) for f in frames]
        hs = np.array([f.handle for f in feats], np.uint64)
        ptrs = np.array([m.ctypes.data for m in msgs], np.uint64)
        lens = np.array([m.size for m in msgs], np.uint64)
        rc = np.zeros(n, np.int32)
        recs = self.recs[k]
        feat._check(feat.lib().ur_feat_step_batch(feat._ptr(hs), feat._ptr(ptrs), feat._ptr(lens), feat._ptr(recs), feat._ptr(rc), n,
                                                  self.threads), "ur_feat_step_batch")
        rows = self.host[k].numpy().reshape(self.batch, self.record)
        for i in np.flatnonzero(rc):
            rows[i] = 0
            for a in self.extra[k].values():
                a[i] = 0
            recs[i]["frame"], recs[i]["last_action_unknown"] = 0, 0
        self.views[k]["n"][:n] = np.where(rc == 0, recs["n"][:n], 0)
        self.n = n
        return rc

    def upload(self, copy: bool = False) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]:
        k, n = self.slot, self.n
        r = self.recs[k][:n]
        meta = {"frame": r["frame"].copy(), "last_action_unknown": r["last_action_unknown"].astype(bool),
                "entity_id": self.extra[k]["entity_id"][:n].copy(), "is_building": self.extra[k]["is_building"][:n].copy()}
        nbytes = n * self.record
        if self.cuda:
            dst = self.dev[k][:nbytes]
            with torch.cuda.device(self.device):
                dst.copy_(self.host[k][:nbytes], non_blocking=True)
                self.events[k].record(torch.cuda.current_stream(self.device))
            self.copies += 1
        else:
            dst = self.host[k][:nbytes]
        rows = dst.view(n, self.record)
        out = {name: rows[:, o:o + s].view(TORCH[dt]).view((n,) + shape) for name, dt, shape, o, s in self.fields}
        if copy:
            out = {name: t.clone() for name, t in out.items()}
        self.slot = (k + 1) % len(self.host)
        self.n = 0
        return out, meta
