import ctypes
import hashlib
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from uranium import cpp
from uranium.step import STEP_FRAMES

from . import GRID, INDEX, MID, Entry, Reader, ShardError, last_stored_frame, needs_mid, train_steps

PREFETCH_KEY = "URANIUM_BC_PREFETCH"
DEFAULT_PREFETCH = 2
STATE_VERSION = 2
END = 1
ROW_VALID = 1
ROW_START = 2
ALIGN = 64
NO_FILE = 0xFFFFFFFF

HEAD = np.dtype([("batch", "<u8"), ("arena_used", "<u8"), ("lanes", "<u4"), ("steps", "<u4"), ("valid_rows", "<u4"),
                 ("reserved", "<u4")])
ROW = np.dtype([("item", "<u8"), ("offset", "<u8", (2,)), ("size", "<u4", (2,)), ("step", "<u4"), ("frame", "<u4"),
                ("flags", "<u4"), ("reserved", "<u4")])


@dataclass(frozen=True)
class Item:
    folder: Path
    entry: Entry
    meta: dict

    @property
    def key(self) -> tuple[str, int]:
        return self.entry.key

    def steps(self, step_frames: int) -> int:
        return train_steps(self.entry.n_steps, step_frames, last_stored_frame(self.meta) if needs_mid(step_frames) else None)


BC_FLAGS = (("bc_apm_low", "apm_low"), ("bc_short", "short"))
TEACHER_BC_CUTOFF = {"terran_react": 11520, "terran_tp": 14400}
DAGGER_BC_CUTOFF = 14400


LEGACY_RECORD_DELAY = 2
RECORD_DELAY_OF_PROTOCOL = {6: 2, 7: 3}


def record_delay_of(protocol_version: int | None) -> int:
    if protocol_version is None:
        return LEGACY_RECORD_DELAY
    if protocol_version not in RECORD_DELAY_OF_PROTOCOL:
        raise ShardError(f"bridge protocol version {protocol_version}: no live command record delay known (048-R13)")
    return RECORD_DELAY_OF_PROTOCOL[protocol_version]


def command_step(frame: int, step_frames: int = STEP_FRAMES) -> int:
    return max(0, frame - 1) // step_frames


def branch_first_step(meta: dict, step_frames: int = STEP_FRAMES) -> int:
    f = meta.get("branch_frame")
    if f is None:
        return 0
    if type(f) is not int or f < 2:
        raise ShardError(f"{meta.get('rep_sha256')}: branch_frame in meta must be an integer live frame >= 2 or null (040-R5, 048-R13)")
    d = meta.get("record_delay")
    if d is None:
        d = LEGACY_RECORD_DELAY
    if d not in RECORD_DELAY_OF_PROTOCOL.values() or type(d) is not int:
        raise ShardError(f"{meta.get('rep_sha256')}: record_delay in meta must be one of {sorted(set(RECORD_DELAY_OF_PROTOCOL.values()))} or null (048-R13)")
    return command_step(f + d, step_frames)


def bc_cutoff_frame(meta: dict) -> int:
    src, teacher = str(meta.get("src", "")), str(meta.get("teacher") or "")
    if meta.get("bc_excluded") is not None or not teacher:
        return 0
    if src == "botgen" or src.startswith(("botgen_", "botgen-")):
        if teacher not in TEACHER_BC_CUTOFF:
            raise ShardError(f"{meta.get('rep_sha256')}: no BC cutoff for teacher {teacher!r} (040-R21)")
        return TEACHER_BC_CUTOFF[teacher]
    if src == "dagger" or src.startswith(("dagger_", "dagger-")):
        return DAGGER_BC_CUTOFF
    raise ShardError(f"{meta.get('rep_sha256')}: teacher {teacher!r} on source {src!r} without a BC cutoff rule (040-R21)")


def bc_excluded(meta: dict) -> tuple[str, ...]:
    out = [name for key, name in BC_FLAGS if meta.get(key)]
    reason = meta.get("bc_excluded")
    if reason is not None:
        if not isinstance(reason, str) or not reason:
            raise ShardError(f"{meta.get('rep_sha256')}: bc_excluded in meta must be a non-empty reason or null (040-R30, 048-R13)")
        out.append(reason)
    return tuple(out)


def share_strings(x, seen: dict):
    if type(x) is str:
        return seen.setdefault(x, x)
    if type(x) is dict:
        return {seen.setdefault(k, k): share_strings(v, seen) for k, v in x.items()}
    if type(x) is list:
        return [share_strings(v, seen) for v in x]
    return x


def catalog(folders: Iterable[Path]) -> list[Item]:
    out, seen, strings = [], {}, {}
    for folder in folders:
        folder = Path(folder)
        r = Reader(folder)
        if not r.valid or r.valid != (folder / INDEX).stat().st_size:
            raise ShardError(f"{folder}: {INDEX} missing, unreadable, empty or cut short (048-R8)")
        for e in r.entries:
            if e.key in seen:
                raise ShardError(f"{e.key[0]} p{e.key[1]}: in {seen[e.key]} and {folder}")
            seen[e.key] = folder
            out.append(Item(folder, e, share_strings(r.meta(e), strings)))
    return out


def shuffle(items: list[Item], seed: int) -> list[Item]:
    def k(it: Item):
        h, p = it.key
        return hashlib.sha256(f"{int(seed)}:{h}:{p}".encode()).digest(), h, p

    return sorted(items, key=k)


def lanes_of(steps: list[int], lanes: int) -> list[int]:
    load = [0] * lanes
    out = []
    for n in steps:
        lane = min(range(lanes), key=lambda i: (load[i], i))
        out.append(lane)
        load[lane] += n
    return out


def fingerprint(items: list[Item]) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(f"{it.key[0]}:{it.key[1]}:{it.entry.n_steps}\n".encode())
    return h.hexdigest()


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    if getattr(lib, "_loader_bound", False):
        return lib
    u32, i32, u64, vp = ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p
    sigs = {
        "ur_loader_last_error": (i32, [ctypes.c_char_p, u64]),
        "ur_loader_arena_offset": (u64, [u32, u32]),
        "ur_loader_new": (vp, [u32, u32, u32, u32, vp, u64]),
        "ur_loader_add_file": (i32, [vp, ctypes.c_char_p]),
        "ur_loader_add_item": (i32, [vp, u32, u64, u32, u32, u32, u32, u32, vp]),
        "ur_loader_seek": (i32, [vp, vp, u32]),
        "ur_loader_start": (i32, [vp]),
        "ur_loader_next": (i32, [vp, ctypes.POINTER(u32)]),
        "ur_loader_release": (i32, [vp, u32]),
        "ur_loader_position": (i32, [vp, vp, u32]),
        "ur_loader_open_files": (i32, [vp, vp, vp]),
        "ur_loader_free": (None, [vp]),
    }
    for name, (res, args) in sigs.items():
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
    lib._loader_bound = True
    return lib


def _lib() -> ctypes.CDLL:
    return _bind(cpp.load())


def _check(r: int, what: str) -> int:
    if r < 0:
        b = ctypes.create_string_buffer(1024)
        _lib().ur_loader_last_error(b, len(b))
        raise cpp.NativeError(f"{what}: {b.value.decode(errors='replace')}")
    return r


def arena_offset(lanes: int, steps: int) -> int:
    return int(_lib().ur_loader_arena_offset(lanes, steps))


def prefetch_depth() -> int:
    v = os.environ.get(PREFETCH_KEY, "")
    d = int(v) if v else DEFAULT_PREFETCH
    if d < 1:
        raise ValueError(f"{PREFETCH_KEY} must be >= 1")
    return d


class _Buffers:
    def __init__(self, n: int, size: int, pinned: bool):
        self.size = size
        self.tensors = []
        self.arrays = []
        if pinned:
            import torch

            for _ in range(n):
                t = torch.empty(size + ALIGN, dtype=torch.uint8, pin_memory=True)
                skip = (-t.data_ptr()) % ALIGN
                t = t[skip:skip + size]
                self.tensors.append(t)
                self.arrays.append(t.numpy())
        else:
            for _ in range(n):
                raw = np.zeros(size + ALIGN, np.uint8)
                skip = (-raw.ctypes.data) % ALIGN
                self.arrays.append(raw[skip:skip + size])
        self.ptrs = (ctypes.c_void_p * n)(*[a.ctypes.data for a in self.arrays])


class Batch:
    def __init__(self, loader: "ShardLoader", index: int):
        self._loader = loader
        self.index = index
        buf = loader._bufs.arrays[index]
        self.head = buf[:HEAD.itemsize].view(HEAD)[0]
        n = loader.lanes * loader.steps
        self.rows = buf[HEAD.itemsize:HEAD.itemsize + n * ROW.itemsize].view(ROW).reshape(loader.lanes, loader.steps)
        self.arena_start = loader.arena_start
        self.used = loader.arena_start + int(self.head["arena_used"])
        self.buffer = buf
        self._event = None
        self.released = False

    def obs(self, lane: int, t: int, view: int) -> bytes:
        r = self.rows[lane, t]
        a = self.arena_start + int(r["offset"][view])
        return self.buffer[a:a + int(r["size"][view])].tobytes()

    def item(self, lane: int, t: int) -> Item | None:
        r = self.rows[lane, t]
        return self._loader.items[int(r["item"])] if int(r["flags"]) & ROW_VALID else None

    def to(self, device):
        import torch

        src = self._loader._bufs.tensors[self.index] if self._loader._bufs.tensors else torch.from_numpy(self.buffer)
        out = src[:self.used].to(device, non_blocking=True)
        if out.device.type == "cuda":
            self._event = torch.cuda.Event()
            self._event.record()
        return out

    def release(self) -> None:
        if self.released:
            return
        if self._event is not None:
            self._event.synchronize()
        _check(self._loader._lib.ur_loader_release(self._loader._h, self.index), "loader release")
        self.released = True


class ShardLoader:
    def __init__(self, items: list[Item], lanes: int, steps: int, arena_bytes: int, *, seed: int, pos: list[int] | None = None,
                 depth: int | None = None, pinned: bool = False, step_frames: int = STEP_FRAMES):
        self._lib = _lib()
        self._h = None
        self.items = items
        self.seed = int(seed)
        self.lanes = lanes
        self.steps = steps
        self.step_frames = int(step_frames)
        mid = needs_mid(self.step_frames)
        counts = [it.steps(self.step_frames) for it in items]
        self.arena_start = arena_offset(lanes, steps)
        self.depth = prefetch_depth() if depth is None else depth
        if self.depth < 1:
            raise ValueError("prefetch depth must be >= 1")
        self._bufs = _Buffers(self.depth + 1, self.arena_start + arena_bytes, pinned)
        h = self._lib.ur_loader_new(lanes, steps, self.step_frames, self.depth + 1, ctypes.cast(self._bufs.ptrs, ctypes.c_void_p),
                                    self._bufs.size)
        if not h:
            _check(-1, "loader new")
        self._h = h
        files: dict[Path, int] = {}

        def file_id(path: Path) -> int:
            if path not in files:
                if not path.is_file():
                    raise ShardError(f"{path}: missing (step length {self.step_frames} frames reads it, 048-R8)")
                files[path] = _check(self._lib.ur_loader_add_file(h, str(path).encode("utf-8")), "loader file")
            return files[path]

        for i, (it, lane, n) in enumerate(zip(items, lanes_of(counts, lanes), counts)):
            grid = file_id(it.folder / GRID)
            mid_file = file_id(it.folder / MID) if mid else NO_FILE
            refs = np.array([[b.first_step, b.n_steps, b.grid_off, b.grid_len, b.mid_off, b.mid_len] for b in it.entry.bundles],
                            "<u8").reshape(-1)
            _check(self._lib.ur_loader_add_item(h, lane, i, grid, mid_file, it.entry.n_steps, n, len(it.entry.bundles),
                                                ctypes.c_void_p(refs.ctypes.data) if refs.size else None), "loader item")
        if pos is not None:
            p = np.array(pos, "<u8")
            _check(self._lib.ur_loader_seek(h, ctypes.c_void_p(p.ctypes.data), p.size), "loader seek")
        _check(self._lib.ur_loader_start(h), "loader start")

    @classmethod
    def create(cls, items: list[Item], seed: int, lanes: int, steps: int, arena_bytes: int, **kw) -> "ShardLoader":
        return cls(shuffle(items, seed), lanes, steps, arena_bytes, seed=seed, **kw)

    @classmethod
    def resume(cls, items: list[Item], state: dict, arena_bytes: int, **kw) -> "ShardLoader":
        if state.get("version") != STATE_VERSION:
            raise ShardError(f"loader state version {state.get('version')}")
        by_key = {it.key: it for it in items}
        order = []
        for h, p in state["order"]:
            it = by_key.get((h, int(p)))
            if it is None:
                raise ShardError(f"loader state: {h} p{p} not in the data")
            order.append(it)
        if fingerprint(order) != state["fingerprint"]:
            raise ShardError("loader state: data fingerprint differs")
        s = int(state["step_frames"])
        if kw.setdefault("step_frames", s) != s:
            raise ShardError(f"loader state: step length {s} frames, asked {kw['step_frames']}")
        return cls(order, int(state["lanes"]), int(state["steps"]), arena_bytes, seed=int(state["seed"]), pos=list(state["pos"]), **kw)

    def position(self) -> list[int]:
        n = 1 + 2 * self.lanes
        p = np.zeros(n, "<u8")
        _check(self._lib.ur_loader_position(self._h, ctypes.c_void_p(p.ctypes.data), n), "loader position")
        return [int(x) for x in p]

    def open_files(self) -> tuple[int, int]:
        now, peak = ctypes.c_uint64(), ctypes.c_uint64()
        _check(self._lib.ur_loader_open_files(self._h, ctypes.byref(now), ctypes.byref(peak)), "loader open files")
        return int(now.value), int(peak.value)

    def state(self) -> dict:
        return {"version": STATE_VERSION, "seed": self.seed, "lanes": self.lanes, "steps": self.steps, "step_frames": self.step_frames,
                "fingerprint": fingerprint(self.items), "order": [[it.key[0], it.key[1]] for it in self.items], "pos": self.position()}

    def next(self) -> Batch | None:
        i = ctypes.c_uint32()
        r = _check(self._lib.ur_loader_next(self._h, ctypes.byref(i)), "loader next")
        if r == END:
            return None
        return Batch(self, i.value)

    def __iter__(self):
        while (b := self.next()) is not None:
            yield b

    def close(self) -> None:
        if self._h:
            self._lib.ur_loader_free(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        self.close()
