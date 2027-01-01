import ctypes
from dataclasses import dataclass
from functools import cache

import numpy as np

from uranium import cpp, feat, tables
from uranium import shard as sh
from uranium import step as step_len
from uranium.step import STEP_FRAMES

VERSION = 1
MAX_DEFER, MAX_GROUP = 4, 12
UNKNOWN_ACTION = 65535
NONE = 0xFFFFFFFF
KIND_NOOP, KIND_CMD, KIND_UNKNOWN_ONLY = 0, 1, 2
DROP_CUTOFF, DROP_TEACHER_REPEAT = 1, 2
INVALID_MAX = 0.20
ERRORS = {-1: "bad argument", -2: "bad state", -3: "bad command columns", -4: "buffer too small"}
REASONS = ("valid", "unknown", "unknown_action", "type_mask", "select_empty", "select_not_visible", "target_selected", "select_cap",
           "select_building", "target_unit_missing", "target_unit_cap", "target_loc", "target_not_in_transport")
CMD_COLUMNS = ("c.frame", "c.op", "c.action", "c.n_sel", "c.sel", "c.target", "c.x", "c.y", "c.queued", "c.unknown")
CMD_DTYPES = {"c.frame": "<u4", "c.op": "u1", "c.action": "<u2", "c.n_sel": "<u2", "c.sel": "<i4", "c.target": "<i4", "c.x": "<u2",
              "c.y": "<u2", "c.queued": "u1", "c.unknown": "u1"}

CMDS = np.dtype([(n, "<u8") for n in ("frame", "tile_coords", "action", "n_sel", "sel", "target", "x", "y", "queued", "unknown")] +
                [("n", "<u8"), ("n_sel_total", "<u8")], align=True)
STEP = np.dtype([("action", "<u2"), ("kind", "u1"), ("queued", "u1"), ("drop", "u1"), ("n_sel", "u1"), ("n_raw", "<u2"),
                 ("target_unit", "<i4"), ("target_tile", "<i4"), ("obs_step", "<u4"), ("cmd_frame", "<u4"), ("first_cmd", "<u4"),
                 ("delay", "<u4"), ("sel", "<i4", (MAX_GROUP,))], align=True)
COUNTS = np.dtype([(n, "<u8") for n in ("commands", "unknown", "known", "groups", "emitted", "overwrite", "cap", "end", "overwrite_raw",
                                        "cap_raw", "end_raw")] + [("delay_hist", "<u8", (MAX_DEFER + 1,))] +
                  [(n, "<u8") for n in ("steps", "noop_steps", "unknown_only_steps", "cutoff_steps", "teacher_drop_steps")], align=True)
HOST = np.dtype([("action", "<u2"), ("queued", "u1"), ("n_selected", "u1"), ("reason", "u1"), ("weight", "u1"), ("record_action", "<u2"),
                 ("target_unit", "<i4"), ("target_loc", "<i4"), ("selected", "<u4", (feat.MAX_SELECT,)), ("n_acting", "<u4"),
                 ("acting", "<u4", (feat.MAX_SELECT,))], align=True)
VALIDITY = np.dtype([("labeled", "<u8"), ("invalid", "<u8"), ("unknown", "<u8"), ("by_reason", "<u8", (len(REASONS),)),
                     ("bc_excluded", "<u4"), ("reserved", "<u4")], align=True)
DTYPES = {"UrLabelCmds": CMDS, "UrLabelStep": STEP, "UrLabelCounts": COUNTS, "UrLabelHost": HOST, "UrLabelValidity": VALIDITY}


U32_MAX = 0xFFFFFFFF


class LabelError(RuntimeError):
    pass


@cache
def tile_coord_ops() -> np.ndarray:
    return np.array([tables.replay_orders()["build"]["opcode"]], np.uint8)


def _ptr(a: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(a.ctypes.data)


def _check(r: int, what: str) -> int:
    if r < 0:
        raise LabelError(f"{what}: {ERRORS.get(r, r)}")
    return r


@cache
def lib() -> ctypes.CDLL:
    lb = cpp.load()
    u32, i32, u64, vp = ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p
    sigs = {
        "ur_label_steps": (i32, [vp, vp, u32, u32, u32, vp, vp, vp]),
        "ur_label_resolve": (i32, [vp, vp, vp, u64, vp, u32, vp]),
        "ur_label_tally": (i32, [vp, vp, vp]),
        "ur_label_reason_name": (ctypes.c_char_p, [u32]),
        "ur_label_layout_count": (u32, []),
        "ur_label_layout_get": (i32, [u32, vp]),
    }
    for name, (res, args) in sigs.items():
        f = getattr(lb, name)
        f.restype = res
        f.argtypes = args
    return lb


def layout_mismatches() -> list[str]:
    lb = lib()
    e = np.zeros(1, cpp.DTYPES["UrLayoutEntry"])
    bad, seen = [], {}
    for i in range(lb.ur_label_layout_count()):
        _check(lb.ur_label_layout_get(i, _ptr(e)), "ur_label_layout_get")
        t, f = ctypes.string_at(int(e[0]["type_name"])).decode(), ctypes.string_at(int(e[0]["field_name"])).decode()
        dt = DTYPES.get(t)
        if dt is None:
            bad.append(f"{t}: no Python dtype")
            continue
        seen.setdefault(t, set()).add(f)
        if dt.itemsize != int(e[0]["type_size"]):
            bad.append(f"{t}: C++ size {int(e[0]['type_size'])}, Python size {dt.itemsize}")
        if f not in dt.fields:
            bad.append(f"{t}.{f}: missing in Python dtype")
            continue
        fdt, off = dt.fields[f][0], dt.fields[f][1]
        if off != int(e[0]["offset"]) or fdt.itemsize != int(e[0]["size"]):
            bad.append(f"{t}.{f}: C++ offset {int(e[0]['offset'])} size {int(e[0]['size'])}, Python offset {off} size {fdt.itemsize}")
    for t, dt in DTYPES.items():
        missing = set(dt.names) - seen.get(t, set())
        if missing:
            bad.append(f"{t}: fields missing in C++ table: {sorted(missing)}")
    return sorted(set(bad))


class Commands:
    def __init__(self, cols: dict):
        self._cols = dict(cols)
        self._tile = np.isin(cols["c.op"], tile_coord_ops()).astype(np.uint8)
        self._check()

    @property
    def cols(self) -> dict:
        return dict(self._cols)

    @property
    def n(self) -> int:
        return int(self._cols["c.frame"].size)

    def _check(self) -> None:
        for k in CMD_COLUMNS:
            a = self._cols[k]
            if not isinstance(a, np.ndarray) or a.dtype != np.dtype(CMD_DTYPES[k]) or a.ndim != 1 or not a.flags.c_contiguous:
                raise LabelError(f"{k}: bad column array")
        n = self.n
        if any(self._cols[k].size != n for k in CMD_COLUMNS if k != "c.sel") or self._tile.size != n:
            raise LabelError("command columns differ in length")
        if int(self._cols["c.n_sel"].sum(dtype=np.int64)) != self._cols["c.sel"].size:
            raise LabelError("c.sel length does not match c.n_sel")

    @classmethod
    def from_blob(cls, blob: bytes) -> "Commands":
        return cls.from_columns(cpp.shard_unpack(blob))

    @classmethod
    def from_columns(cls, raw: dict) -> "Commands":
        cols = {}
        for k in CMD_COLUMNS:
            v = raw[k]
            a = np.frombuffer(v, CMD_DTYPES[k]) if isinstance(v, (bytes, bytearray, memoryview)) else np.asarray(v, CMD_DTYPES[k])
            cols[k] = np.array(a, CMD_DTYPES[k], copy=True, order="C").reshape(-1)
            cols[k].flags.writeable = False
        return cls(cols)

    @classmethod
    def from_rows(cls, rows) -> "Commands":
        cols = {k: [] for k in CMD_COLUMNS}
        for r in rows:
            sel = list(r.get("sel", ()))
            cols["c.frame"].append(r["frame"])
            cols["c.op"].append(r.get("op", 0))
            cols["c.action"].append(r["action"])
            cols["c.n_sel"].append(len(sel))
            cols["c.sel"].extend(sel)
            cols["c.target"].append(r.get("target", -1))
            cols["c.x"].append(r.get("x", 0xFFFF))
            cols["c.y"].append(r.get("y", 0xFFFF))
            cols["c.queued"].append(int(r.get("queued", 0)))
            cols["c.unknown"].append(int(r["action"] == UNKNOWN_ACTION))
        return cls.from_columns(cols)

    def rec(self) -> np.ndarray:
        self._check()
        r = np.zeros(1, CMDS)
        for k in CMD_COLUMNS:
            if k == "c.op":
                continue
            a = self._cols[k]
            r[0][k[2:]] = a.ctypes.data if a.size else 0
        r[0]["tile_coords"] = self._tile.ctypes.data if self._tile.size else 0
        r[0]["n"], r[0]["n_sel_total"] = self.n, self._cols["c.sel"].size
        return r


def _u32(v, what: str) -> int:
    v = int(v)
    if not 0 <= v <= U32_MAX:
        raise LabelError(f"{what} out of range: {v}")
    return v


def steps(fe: "feat.Features", cmds: Commands, n_steps: int, cutoff_frame: int = 0, teacher_drop=None,
          step_frames: int = STEP_FRAMES) -> tuple[np.ndarray, dict]:
    step_frames = step_len.check(step_frames)
    n_steps, cutoff_frame = _u32(n_steps, "n_steps"), _u32(cutoff_frame, "cutoff_frame")
    out = np.zeros(max(n_steps, 1), STEP)
    counts = np.zeros(1, COUNTS)
    rec = cmds.rec()
    td = None
    if teacher_drop is not None:
        td = np.ascontiguousarray(np.asarray(teacher_drop, np.uint8))
        if td.size != n_steps:
            raise LabelError("teacher_drop length must equal n_steps")
    _check(lib().ur_label_steps(fe.handle, _ptr(rec), n_steps, step_frames, cutoff_frame, _ptr(td) if td is not None and td.size else None, _ptr(out),
                                _ptr(counts)), "ur_label_steps")
    c = counts[0]
    d = {k: int(c[k]) for k in COUNTS.names if k != "delay_hist"}
    d["delay_hist"] = [int(x) for x in c["delay_hist"]]
    return out[:n_steps], d


def teacher_steps(fe: "feat.Features", blob: bytes, n_steps: int, cutoff_frame: int = 0,
                  step_frames: int = STEP_FRAMES) -> tuple[np.ndarray, dict]:
    cols = cpp.shard_unpack(blob)
    return steps(fe, Commands.from_columns(cols), n_steps, cutoff_frame, sh.teacher_drop_cols(cols, n_steps, step_frames), step_frames)


def resolve(fe: "feat.Features", obs: "feat.Obs", step: np.ndarray, raw_frame: bytes | None = None,
            step_frames: int = STEP_FRAMES) -> np.ndarray:
    step_frames = step_len.check(step_frames)
    s = np.ascontiguousarray(np.asarray(step, STEP).reshape(1))
    if obs.frame != step_len.frame_of(int(s[0]["obs_step"]), step_frames):
        raise LabelError(f"observation frame {obs.frame} is not step {int(s[0]['obs_step'])}")
    out = np.zeros(1, HOST)
    if raw_frame is not None:
        msg = np.frombuffer(raw_frame, np.uint8)
        _check(lib().ur_label_resolve(fe.handle, _ptr(obs.rec), _ptr(msg), msg.size, _ptr(s), step_frames, _ptr(out)), "ur_label_resolve")
    else:
        _check(lib().ur_label_resolve(fe.handle, _ptr(obs.rec), None, 0, _ptr(s), step_frames, _ptr(out)), "ur_label_resolve")
    return out[0]


def record(fe: "feat.Features", host: np.ndarray) -> None:
    n = int(host["n_acting"])
    fe.record(int(host["record_action"]), [int(x) for x in host["acting"][:n]])


class Validity:
    def __init__(self):
        self.rec = np.zeros(1, VALIDITY)

    def add(self, step: np.ndarray, host: np.ndarray) -> None:
        s = np.ascontiguousarray(np.asarray(step, STEP).reshape(1))
        h = np.ascontiguousarray(np.asarray(host, HOST).reshape(1))
        _check(lib().ur_label_tally(_ptr(self.rec), _ptr(s), _ptr(h)), "ur_label_tally")

    @property
    def labeled(self) -> int:
        return int(self.rec[0]["labeled"])

    @property
    def invalid(self) -> int:
        return int(self.rec[0]["invalid"])

    @property
    def unknown(self) -> int:
        return int(self.rec[0]["unknown"])

    @property
    def bc_excluded(self) -> bool:
        return bool(self.rec[0]["bc_excluded"])

    @property
    def ratio(self) -> float:
        return self.invalid / self.labeled if self.labeled else 0.0

    def by_reason(self) -> dict:
        return {REASONS[i]: int(v) for i, v in enumerate(self.rec[0]["by_reason"]) if v}


class Labeler:
    def __init__(self, fe: "feat.Features", labels: np.ndarray, validity: "Validity | None" = None, step_frames: int = STEP_FRAMES,
                 bc_labels: np.ndarray | None = None, recorded: bool = False):
        self.fe = fe
        self.step_frames = step_len.check(step_frames)
        self.labels = np.ascontiguousarray(np.asarray(labels, STEP).reshape(-1))
        self.bc_labels = None if bc_labels is None else np.ascontiguousarray(np.asarray(bc_labels, STEP).reshape(-1))
        if self.bc_labels is not None and self.bc_labels.size != self.labels.size:
            raise LabelError("teacher label steps must equal record label steps (048-R7)")
        self.validity = validity
        self.recorded = recorded
        self.step = 0
        self.bc: tuple["feat.Obs", np.ndarray] | None = None
        self._ring = [(fe.obs(), None) for _ in range(MAX_DEFER + 1)]

    def obs_of(self, step: int) -> "feat.Obs":
        if not self.step - 1 - MAX_DEFER <= step < self.step:
            raise LabelError(f"observation of step {step} is not kept")
        o = self._ring[step % (MAX_DEFER + 1)][0]
        if o.frame != step_len.frame_of(step, self.step_frames):
            raise LabelError(f"observation of step {step} is not kept")
        return o

    def push(self, raw_frame: bytes) -> tuple["feat.Obs", np.ndarray]:
        st = self.step
        if st >= self.labels.size:
            raise LabelError("more frames than label steps")
        slot = st % (MAX_DEFER + 1)
        o = self.fe.step(raw_frame, self._ring[slot][0])
        if o.frame != step_len.frame_of(st, self.step_frames):
            raise LabelError(f"frame {o.frame} is not step {st}")
        self._ring[slot] = (o, bytes(raw_frame))
        self.step = st + 1
        s = self.labels[st]
        src = int(s["obs_step"])
        h = resolve(self.fe, self.obs_of(src), s, self._ring[src % (MAX_DEFER + 1)][1], self.step_frames)
        bs, bh, bsrc = s, h, src
        if self.bc_labels is not None:
            bs = self.bc_labels[st]
            bsrc = int(bs["obs_step"])
            bh = resolve(self.fe, self.obs_of(bsrc), bs, self._ring[bsrc % (MAX_DEFER + 1)][1], self.step_frames)
        if not self.recorded:
            record(self.fe, h)
        elif int(s["kind"]) == KIND_UNKNOWN_ONLY:
            self.fe.record_unknown()
        else:
            self.fe.record(int(s["action"]), s["sel"][:int(s["n_sel"])])
        if self.validity is not None:
            self.validity.add(bs, bh)
        self.bc = (self.obs_of(bsrc), bh)
        return self.obs_of(src), h


@dataclass
class ViewRaw:
    commands: Commands
    events: dict
    labels: np.ndarray
    counts: dict
    self_obs: list
    enemy_obs: list
    privileged: list


def decode_views(reader, entry, mid: bool = False) -> tuple[list, list]:
    views = ([], [])
    for i in range(len(entry.bundles)):
        for v, (b, _) in enumerate(cpp.shard_decode_both(*reader.bundle(entry, i, mid))):
            views[v].extend(sh.parse_obs_stream(b))
    return views


def view_raw(fe: "feat.Features", reader, entry, cutoff_frame: int = 0, teacher_drop=None, mid: bool = False,
             step_frames: int = STEP_FRAMES) -> ViewRaw:
    cmds = Commands.from_blob(reader.cmd(entry))
    events = cpp.shard_unpack(reader.event(entry))
    own, enemy = decode_views(reader, entry, mid)
    n = sh.train_steps(int(entry.n_steps), step_frames, own[-1].frame if mid and own else None)
    labels, counts = steps(fe, cmds, n, cutoff_frame, teacher_drop, step_frames)
    priv = [{"frame": o.frame, "state": o.priv, "completed": o.completed, "producing": o.producing} for o in own]
    return ViewRaw(cmds, events, labels, counts, own, enemy, priv)
