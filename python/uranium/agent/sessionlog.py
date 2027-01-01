import json
import os
import struct
import sys
import threading
from functools import cache
from pathlib import Path

import numpy as np

from uranium import proto, tables

DETAIL_KEY = "unit_rejection_lines"
NEUTRAL_PLAYER = 11
NO_TYPE = 0xFFFF
HIDDEN = proto.FLAG_CLOAKED | proto.FLAG_BURROWED
KINDS = ("Unit", "Build", "BuildAddon", "Train", "Morph", "Research", "Upgrade", "Cancel", "SetRally")
CANCELS = ("Construction", "Train", "Research", "Upgrade", "Addon", "Morph")
ORDERS = ("Move", "Attack", "Patrol", "Hold", "Stop", "RightClick", "Siege", "Unsiege", "Cloak", "Decloak", "Burrow", "Unburrow", "Lift", "Land",
          "Load", "UnloadAll", "Repair", "Gather", "ReturnCargo", "UseTech", "Unload")
TARGETED = (proto.ORD_MOVE, proto.ORD_ATTACK, proto.ORD_RIGHT_CLICK)
AT_POINT = (proto.ORD_PATROL, proto.ORD_LAND)
AT_UNIT = (proto.ORD_LOAD, proto.ORD_REPAIR, proto.ORD_GATHER, proto.ORD_UNLOAD)
TYPED = (proto.CMD_BUILD, proto.CMD_BUILD_ADDON, proto.CMD_TRAIN, proto.CMD_MORPH, proto.CMD_RESEARCH, proto.CMD_UPGRADE)
_ARRAY = struct.Struct("<III")
_AT = {k: proto.RAW_FRAME.fields[k][1] for k in ("frame", "width_tiles", "units", "events", "visibility")}
_CMDS_AT = proto.ACT.fields["cmds"][1]
_SIZE = struct.Struct("<HH")
_LOCK = threading.Lock()


def _array(msg: bytes, at: int, dt: np.dtype) -> np.ndarray:
    off, n, rec = _ARRAY.unpack_from(msg, at)
    if not n:
        return np.zeros(0, dt)
    return np.frombuffer(msg, proto._rec_view(dt, rec), count=n, offset=off)


def _target(c) -> dict:
    return {"Unit": int(c["target_unit"])} if int(c["target_unit"]) != proto.ID_NONE else {"Pos": [int(c["x"]), int(c["y"])]}


def _has_target(c) -> bool:
    return int(c["target_unit"]) != proto.ID_NONE or int(c["x"]) != proto.ID_NONE


def order_json(c):
    o = int(c["order"])
    name = ORDERS[o]
    if o in TARGETED:
        return {name: _target(c)}
    if o in AT_POINT:
        return {name: [int(c["x"]), int(c["y"])]}
    if o in AT_UNIT:
        return {name: int(c["target_unit"])}
    if o == proto.ORD_UNLOAD_ALL:
        return {name: [int(c["x"]), int(c["y"])] if int(c["x"]) != proto.ID_NONE else None}
    if o == proto.ORD_USE_TECH:
        return {name: {"tech": int(c["type"]), "target": _target(c) if _has_target(c) else None}}
    return name


def command_key(c) -> str:
    k = int(c["kind"])
    if k == proto.CMD_UNIT:
        what = ORDERS[int(c["order"])]
    elif k == proto.CMD_CANCEL:
        what = CANCELS[int(c["cancel_kind"])]
    else:
        what = str(int(c["type"])) if k in TYPED else "none"
    return f"{KINDS[k]}/{what}"


@cache
def _tiles(ty: int) -> tuple[int, int]:
    t = tables.units().get(ty)
    return (1, 1) if t is None else (max(int(t["tile_width"]), 1), max(int(t["tile_height"]), 1))


def visibility_violations(msg: bytes, me: int) -> int:
    u = _array(msg, _AT["units"], proto.UNIT)
    u = u[(u["owner"] != me) & (u["owner"] != NEUTRAL_PLAYER)]
    if not len(u):
        return 0
    w, h = _SIZE.unpack_from(msg, _AT["width_tiles"])
    bits = _array(msg, _AT["visibility"], proto.BYTE)
    flags = u["flags"]
    hidden = ((flags & HIDDEN) != 0) & ((flags & proto.FLAG_DETECTED) == 0)
    at = (u["y"].astype(np.int64) // 32) * w + u["x"].astype(np.int64) // 32
    inside = (u["x"] < w * 32) & (u["y"] < h * 32) & (at // 8 < len(bits))
    at = np.where(inside, at, 0)
    seen = inside & (((bits[at >> 3] >> (at & 7)) & 1) != 0) if len(bits) else np.zeros(len(u), bool)
    bad = int(np.count_nonzero(hidden))
    for i in np.flatnonzero(~seen & ~hidden):
        tw, th = _tiles(int(u["type"][i]))
        x0, y0 = int((int(u["x"][i]) - tw * 16) / 32) - 1, int((int(u["y"][i]) - th * 16) / 32) - 1
        ok = False
        for ty in range(max(y0, 0), min(y0 + th + 2, h)):
            for tx in range(max(x0, 0), min(x0 + tw + 2, w)):
                k = ty * w + tx
                if k >> 3 < len(bits) and int(bits[k >> 3]) >> (k & 7) & 1:
                    ok = True
        bad += not ok
    return bad


class SessionLog:
    def __init__(self, game_id: int, slot: int, me: int):
        self.game_id, self.slot, self.me = game_id, slot, me
        self.act: bytes | None = None
        self.commands = self.failed = self.rejected = self.violations = 0
        self.failed_by: dict[str, int] = {}
        self.rejected_by: dict[str, int] = {}
        self.lines: list[str] = []
        self.final: list[int] | None = None
        self.error: str | None = None

    def frame(self, msg: bytes) -> None:
        if self.error is None:
            try:
                self._frame(msg)
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"

    def _frame(self, msg: bytes) -> None:
        self.violations += visibility_violations(msg, self.me)
        ev = _array(msg, _AT["events"], proto.EVENT)
        if not len(ev):
            return
        ev = ev[ev["kind"] >= proto.EV_CMD_FAILED]
        if not len(ev):
            return
        cmds = _array(self.act, _CMDS_AT, proto.CMD) if self.act is not None else np.zeros(0, proto.CMD)
        frame = int.from_bytes(msg[_AT["frame"]:_AT["frame"] + 4], "little")
        for e in ev:
            kind = int(e["kind"])
            if kind == proto.EV_CMD_FAILED:
                i = int(e["unit"])
                self.failed += 1
                key = f"{command_key(cmds[i]) if 0 <= i < len(cmds) else 'none/none'}/{int(e['x'])}"
                self.failed_by[key] = self.failed_by.get(key, 0) + 1
            elif kind == proto.EV_UNIT_REJECTED:
                self._reject(e, cmds, frame)

    def _reject(self, e, cmds: np.ndarray, frame: int) -> None:
        i, command, error = int(e["x"]), int(e["command"]), int(e["y"])
        ty = None if int(e["unit_type"]) == NO_TYPE else int(e["unit_type"])
        key = f"{command}/{'none' if ty is None else ty}/{error}"
        self.rejected += 1
        self.rejected_by[key] = self.rejected_by.get(key, 0) + 1
        c = cmds[i] if 0 <= i < len(cmds) and int(cmds[i]["kind"]) == proto.CMD_UNIT else None
        line = {"game_id": self.game_id, "slot": self.slot, "frame": frame, "cmd_index": i, "order": None if c is None else order_json(c),
                "unit": int(e["unit"]), "unit_type": ty, "command": command, "error": error}
        self.lines.append(json.dumps(line, separators=(",", ":")))

    def acted(self, act: bytes) -> None:
        self.act = act
        self.commands += _ARRAY.unpack_from(act, _CMDS_AT)[1]

    def finish(self, last: bytes | None) -> None:
        if not last:
            return
        self.frame(last)
        if self.error is not None:
            return
        self.final = [int.from_bytes(last[_AT["frame"]:_AT["frame"] + 4], "little"), *(_ARRAY.unpack_from(last, _AT[k])[1] for k in ("units", "events"))]

    def record(self) -> dict:
        err = {} if self.error is None else {"session_log_error": self.error}
        return {**err, "commands": self.commands, "failed_commands": self.failed, "failed_commands_by": dict(sorted(self.failed_by.items())),
                "unit_rejections": self.rejected, "unit_rejections_by": dict(sorted(self.rejected_by.items())),
                "visibility_violations": self.violations, "final_frame": self.final}


def detail_path(results: Path) -> Path:
    results = Path(results)
    if results.parent.name == "results" and results.name != "results.jsonl":
        return results.parent / "unit_rejections" / f"{results.name.removesuffix('.jsonl').removesuffix('.infer')}.jsonl"
    return results.with_name("unit_rejections.jsonl")


def append_details(results: Path, lines: list[str]) -> None:
    if not lines:
        return
    path = detail_path(results)
    try:
        _append(path, lines)
    except OSError as e:
        print(f"[agent] WARNING: {len(lines)} unit rejection lines not written to {path} ({e}); counts stay in the session record (031-R10)",
              file=sys.stderr, flush=True)


def _append(path: Path, lines: list[str]) -> None:
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        torn = False
        if path.exists() and path.stat().st_size:
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                torn = f.read(1) != b"\n"
        with open(path, "ab") as f:
            f.write(((b"\n" if torn else b"") + "".join(x + "\n" for x in lines).encode("utf-8")))
            f.flush()
            os.fsync(f.fileno())
