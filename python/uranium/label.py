import ctypes
from dataclasses import dataclass
from functools import cache

import numpy as np

from uranium import cpp, feat

VERSION = 1
STEP_FRAMES, MAX_DEFER, MAX_GROUP = 6, 4, 12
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

CMDS = np.dtype([(n, "<u8") for n in ("frame", "op", "action", "n_sel", "sel", "target", "x", "y", "queued", "unknown")] +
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


class LabelError(RuntimeError):
    pass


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
        "ur_label_steps": (i32, [vp, vp, u32, u32, vp, vp, vp]),
        "ur_label_resolve": (i32, [vp, vp, vp, u64, vp, vp]),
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


@dataclass
class Commands:
    cols: dict

    @property
    def n(self) -> int:
        return int(self.cols["c.frame"].size)

    @classmethod
    def from_blob(cls, blob: bytes) -> "Commands":
        return cls.from_columns(cpp.shard_unpack(blob))

    @classmethod
    def from_columns(cls, raw: dict) -> "Commands":
        cols = {}
        for k in CMD_COLUMNS:
            v = raw[k]
            cols[k] = np.ascontiguousarray(np.frombuffer(v, CMD_DTYPES[k]) if isinstance(v, (bytes, bytearray, memoryview)) else
                                           np.asarray(v, CMD_DTYPES[k]))
        n = cols["c.frame"].size
        if any(cols[k].size != n for k in CMD_COLUMNS if k != "c.sel"):
            raise LabelError("command columns differ in length")
        if int(cols["c.n_sel"].sum(dtype=np.int64)) != cols["c.sel"].size:
            raise LabelError("c.sel length does not match c.n_sel")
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
        r = np.zeros(1, CMDS)
        for k in CMD_COLUMNS:
            a = self.cols[k]
            r[0][k[2:]] = a.ctypes.data if a.size else 0
        r[0]["n"], r[0]["n_sel_total"] = self.n, self.cols["c.sel"].size
        return r


def steps(fe: "feat.Features", cmds: Commands, n_steps: int, cutoff_frame: int = 0, teacher_drop=None) -> tuple[np.ndarray, dict]:
    out = np.zeros(max(n_steps, 1), STEP)
    counts = np.zeros(1, COUNTS)
    rec = cmds.rec()
    td = None
    if teacher_drop is not None:
        td = np.ascontiguousarray(np.asarray(teacher_drop, np.uint8))
        if td.size != n_steps:
            raise LabelError("teacher_drop length must equal n_steps")
    _check(lib().ur_label_steps(fe.handle, _ptr(rec), n_steps, cutoff_frame, _ptr(td) if td is not None and td.size else None, _ptr(out),
                                _ptr(counts)), "ur_label_steps")
    c = counts[0]
    d = {k: int(c[k]) for k in COUNTS.names if k != "delay_hist"}
    d["delay_hist"] = [int(x) for x in c["delay_hist"]]
    return out[:n_steps], d


def resolve(fe: "feat.Features", obs: "feat.Obs", step: np.ndarray, raw_frame: bytes | None = None) -> np.ndarray:
    s = np.ascontiguousarray(np.asarray(step, STEP).reshape(1))
    out = np.zeros(1, HOST)
    if raw_frame is not None:
        msg = np.frombuffer(raw_frame, np.uint8)
        _check(lib().ur_label_resolve(fe.handle, _ptr(obs.rec), _ptr(msg), msg.size, _ptr(s), _ptr(out)), "ur_label_resolve")
    else:
        _check(lib().ur_label_resolve(fe.handle, _ptr(obs.rec), None, 0, _ptr(s), _ptr(out)), "ur_label_resolve")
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


@dataclass
class ViewRaw:
    commands: Commands
    events: dict
    labels: np.ndarray
    counts: dict


def view_raw(fe: "feat.Features", reader, entry, cutoff_frame: int = 0, teacher_drop=None) -> ViewRaw:
    cmds = Commands.from_blob(reader.cmd(entry))
    events = cpp.shard_unpack(reader.event(entry))
    labels, counts = steps(fe, cmds, int(entry.n_steps), cutoff_frame, teacher_drop)
    return ViewRaw(cmds, events, labels, counts)
