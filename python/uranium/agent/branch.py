import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from uranium import cpp, proto, tables

FPS = 24
NOOP = 0
FRAME_AT = 16
STATE_MAGIC = b"URST"
STATE_VERSION = 1
SAMPLE_S = (60, 120, 240)
SAMPLE_CMDS = (8, 32)
DILUTION_S = 30
B1_ACTIONS = ("Build_Bunker", "Train_Marine")
RULE_KEYS = {"name", "from_frame", "to_frame", "any_open", "min_open_ops", "after_rule", "after_s", "after_gap"}
ALT_KEYS = {"op", "action", "from_s", "to_s"}
OPS = ("force", "ban")
INVALID = ("digest", "frame", "state", "missing_input")


class BranchError(ValueError):
    pass


def digest(msg: bytes) -> str:
    a = np.frombuffer(msg, np.uint8)
    return f"{int(cpp.load().ur_fnv1a64(cpp._ptr(a), a.size)):016x}"


def act_log_name(game: int, attempt: int, index: int) -> str:
    return f"g{game}-a{attempt}-p{index}.jsonl"


def state_id(game: int, attempt: int, i: int) -> str:
    return f"g{game}-a{attempt}-o{i}"


def frame_of(msg: bytes) -> int:
    return int.from_bytes(msg[FRAME_AT:FRAME_AT + 4], "little")


def action_id(name: str) -> int:
    try:
        return tables.action_id(name)
    except (StopIteration, KeyError, ValueError):
        raise BranchError(f"unknown action {name!r} (034)") from None


def action_name(aid: int) -> str:
    return tables.action_names().get(aid, str(aid))


def act_json(act: bytes) -> dict:
    kind, body, a = proto.decode(act)
    if kind != proto.MSG_ACT:
        raise BranchError(f"message kind {kind} is not Act")
    pool = [int(x) for x in a["unit_pool"]]
    cmds = []
    for c in a["cmds"]:
        d = {k: int(c[k]) for k in proto.CMD.names}
        d["units"] = pool[d["units_offset"]:d["units_offset"] + d["n_units"]]
        cmds.append(d)
    out = {"cmds": cmds, "pool": pool, "advance_frames": int(body["advance_frames"]), "valid_until_frame": int(body["valid_until_frame"]),
           "surrender": bytes(a["surrender_chat"]).hex() if int(body["surrender"]) else None}
    return out


def act_bytes(d: dict) -> bytes:
    body = np.zeros(1, proto.ACT)
    body[0]["advance_frames"] = d["advance_frames"]
    body[0]["valid_until_frame"] = d["valid_until_frame"]
    body[0]["surrender"] = 0 if d["surrender"] is None else 1
    cmds = np.zeros(len(d["cmds"]), proto.CMD)
    for i, c in enumerate(d["cmds"]):
        for k in proto.CMD.names:
            cmds[i][k] = c[k]
    pool = np.asarray(d["pool"], np.int32)
    chat = np.frombuffer(bytes.fromhex(d["surrender"]), np.uint8) if d["surrender"] else None
    return proto.encode(proto.MSG_ACT, body, {"cmds": cmds if len(cmds) else None, "unit_pool": pool if pool.size else None, "surrender_chat": chat})


def _dump(x: dict) -> str:
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False) + "\n"


class ActLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w", encoding="utf-8", newline="\n")
        self.i = 0
        self.decisions = 0

    def obs(self, msg: bytes, act: bytes, extra: dict | None = None) -> None:
        line = {"i": self.i, "frame": frame_of(msg), "digest": digest(msg), "act": act_json(act)}
        if extra:
            line.update(extra)
            if extra.get("decision") is not None:
                self.decisions += 1
        self.f.write(_dump(line))
        self.i += 1

    def end(self, info: dict) -> None:
        self.f.write(_dump({"end": {"obs": self.i, **info}}))
        self.close()

    def close(self) -> None:
        if not self.f.closed:
            self.f.flush()
            self.f.close()


def read_act_log(path: Path) -> tuple[list[dict], dict]:
    lines, end = [], None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            if not raw.strip():
                continue
            d = json.loads(raw)
            if "end" in d:
                end = d["end"]
                break
            lines.append(d)
    if end is None:
        raise BranchError(f"{path}: act log without its end line is incomplete (051-R2)")
    if [x["i"] for x in lines] != list(range(len(lines))) or end.get("obs") != len(lines):
        raise BranchError(f"{path}: act log observation numbers are not 0..{len(lines) - 1} (051-R2)")
    return lines, end


@dataclass(frozen=True)
class SnapRule:
    name: str
    from_frame: int
    to_frame: int
    any_open: tuple = ()
    min_open_ops: int | None = None
    after_rule: str | None = None
    after_s: int = 0
    after_gap: bool = False


def _int(v, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise BranchError(f"{what} must be a non-negative integer")
    return v


def parse_rules(raw, op_actions: frozenset | None = None) -> list[SnapRule]:
    if not isinstance(raw, list):
        raise BranchError("snapshots must be a list of tables (020-R22)")
    out: list[SnapRule] = []
    for k, d in enumerate(raw):
        if not isinstance(d, dict):
            raise BranchError(f"snapshot rule {k} must be a table")
        extra = set(d) - RULE_KEYS
        if extra:
            raise BranchError(f"snapshot rule {k}: unknown keys {sorted(extra)}")
        name = d.get("name")
        if not isinstance(name, str) or not name or any(r.name == name for r in out):
            raise BranchError(f"snapshot rule {k}: needs a unique name")
        a, b = _int(d.get("from_frame"), f"rule {name}: from_frame"), _int(d.get("to_frame"), f"rule {name}: to_frame")
        if b <= a:
            raise BranchError(f"rule {name}: empty window [{a}, {b})")
        opens = d.get("any_open", [])
        if not isinstance(opens, list) or not all(isinstance(x, str) for x in opens):
            raise BranchError(f"rule {name}: any_open must be a list of action names")
        mo = d.get("min_open_ops")
        if mo is not None:
            mo = _int(mo, f"rule {name}: min_open_ops")
            if op_actions is None:
                raise BranchError(f"rule {name}: min_open_ops needs the operations action list (054 op_actions), not ported (051-R16)")
        after = d.get("after_rule")
        if after is not None and not any(r.name == after for r in out):
            raise BranchError(f"rule {name}: after_rule {after!r} must name an earlier rule (051-R3)")
        after_s = _int(d.get("after_s", 0), f"rule {name}: after_s")
        gap = d.get("after_gap", False)
        if not isinstance(gap, bool):
            raise BranchError(f"rule {name}: after_gap must be true or false")
        if (after is None) != ("after_s" not in d):
            raise BranchError(f"rule {name}: after_rule and after_s go together (051-R3)")
        if gap and (after is None or after_s < 1):
            raise BranchError(f"rule {name}: after_gap needs after_rule and after_s >= 1 (051-R3)")
        out.append(SnapRule(name, a, b, tuple(action_id(x) for x in opens), mo, after, after_s, gap))
    return out


class Snapper:
    def __init__(self, rules: list[SnapRule], op_actions: frozenset | None = None):
        self.rules = rules
        self.ops = np.array(sorted(op_actions), np.int64) if op_actions else None
        self.hit: dict[str, int] = {}
        self.wait: dict[str, int] = {}

    def _matches(self, r: SnapRule, frame: int, mask: np.ndarray) -> bool:
        if not r.from_frame <= frame < r.to_frame:
            return False
        if r.any_open and not any(bool(mask[a]) for a in r.any_open):
            return False
        if r.min_open_ops is not None and int(np.count_nonzero(mask[self.ops])) < r.min_open_ops:
            return False
        return True

    def step(self, frame: int, mask: np.ndarray) -> list[str]:
        now: list[str] = []
        for r in self.rules:
            if r.name in self.hit or not self._matches(r, frame, mask):
                continue
            if r.after_rule is not None:
                prev = self.hit.get(r.after_rule)
                if r.after_gap:
                    if prev is None or frame < prev + r.after_s * FPS:
                        continue
                elif r.name in self.wait:
                    if frame < self.wait[r.name]:
                        continue
                elif r.after_rule in now:
                    self.wait[r.name] = frame + r.after_s * FPS
                    continue
            self.hit[r.name] = frame
            now.append(r.name)
        return now


def state_bytes(parts: dict) -> bytes:
    out = bytearray(STATE_MAGIC + struct.pack("<II", STATE_VERSION, len(parts)))
    for name, v in parts.items():
        a = np.asarray(v, dtype="<f4")
        nb = name.encode("utf-8")
        out += struct.pack("<I", len(nb)) + nb + struct.pack("<I", a.ndim) + struct.pack(f"<{a.ndim}I", *a.shape) + a.tobytes(order="C")
    return bytes(out)


def parse_state(data: bytes) -> dict:
    if data[:4] != STATE_MAGIC:
        raise BranchError("not a model state file (051-R3)")
    ver, n = struct.unpack_from("<II", data, 4)
    if ver != STATE_VERSION:
        raise BranchError(f"state file version {ver}, expected {STATE_VERSION}")
    off, out = 12, {}
    for _ in range(n):
        (ln,) = struct.unpack_from("<I", data, off)
        off += 4
        name = data[off:off + ln].decode("utf-8")
        off += ln
        (nd,) = struct.unpack_from("<I", data, off)
        off += 4
        shape = struct.unpack_from(f"<{nd}I", data, off)
        off += 4 * nd
        size = int(np.prod(shape, dtype=np.int64)) * 4
        out[name] = np.frombuffer(data, "<f4", count=size // 4, offset=off).reshape(shape).copy()
        off += size
    if off != len(data):
        raise BranchError("state file has trailing bytes")
    return out


def write_state(path: Path, parts: dict) -> str:
    from uranium.fsutil import write_durable

    data = state_bytes(parts)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_durable(Path(path), data)
    return hashlib.sha256(data).hexdigest()


def read_state(path: Path, sha256: str | None = None) -> dict:
    data = Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise BranchError(f"{path}: sha256 differs from the plan (051-R6)")
    return parse_state(data)


@dataclass(frozen=True)
class AltRule:
    op: str
    action: str
    from_s: int
    to_s: int

    @property
    def aid(self) -> int:
        return action_id(self.action)

    def at_t_only(self) -> bool:
        return self.from_s == 0 and self.to_s == 0

    def to_json(self) -> dict:
        return {"op": self.op, "action": self.action, "from_s": self.from_s, "to_s": self.to_s}


def parse_alt(raw) -> list[AltRule]:
    if not isinstance(raw, list):
        raise BranchError("alternative rules must be a list (051-R7)")
    out = []
    for k, d in enumerate(raw):
        if not isinstance(d, dict) or set(d) != ALT_KEYS:
            raise BranchError(f"alternative rule {k}: needs exactly {sorted(ALT_KEYS)} (051-R7)")
        if d["op"] not in OPS:
            raise BranchError(f"alternative rule {k}: op must be one of {OPS}")
        a, b = _int(d["from_s"], "from_s"), _int(d["to_s"], "to_s")
        if b < a or (d["op"] == "ban" and b == a):
            raise BranchError(f"alternative rule {k}: window [{a}, {b}) s")
        r = AltRule(d["op"], str(d["action"]), a, b)
        if r.op == "ban" and r.aid == NOOP:
            raise BranchError("ban NoOp: NoOp closes only under force (051-R7 ③)")
        out.append(r)
    return out


class Intervention:
    def __init__(self, rules: list[AltRule], f_t: int):
        self.rules, self.f_t = rules, f_t
        self.ids = [r.aid for r in rules]
        self.rec = [{"op": r.op, "action": r.action, "applied": 0, "frame": None, "rejected": None} for r in rules]
        self.done = [False] * len(rules)
        self.first = True
        self.pending: list[int] = []

    def _window(self, r: AltRule) -> tuple[int, int]:
        return self.f_t + r.from_s * FPS, self.f_t + r.to_s * FPS

    def narrow(self, frame: int, mask: np.ndarray) -> np.ndarray:
        m = np.asarray(mask, bool).copy()
        first, self.first = self.first, False
        self.pending = []
        for k, (r, a) in enumerate(zip(self.rules, self.ids)):
            if r.op == "ban":
                lo, hi = self._window(r)
                if lo <= frame < hi:
                    self.rec[k]["applied"] += 1
                    m[a] = False
                continue
            if self.done[k]:
                continue
            if r.at_t_only():
                self.done[k] = True
                if not first or not m[a]:
                    self.rec[k]["frame"] = "missed"
                    continue
            else:
                lo, hi = self._window(r)
                if frame >= hi:
                    self.done[k] = True
                    self.rec[k]["frame"] = "missed"
                    continue
                if frame < lo or not m[a]:
                    continue
                self.done[k] = True
            keep = m[a]
            m[:] = False
            m[a] = keep
            self.rec[k]["applied"] += 1
            self.rec[k]["frame"] = frame
            self.pending.append(k)
        if not m.any():
            raise BranchError(f"frame {frame}: the alternative closed every action (051-R7 ③)")
        return m

    def decided(self, action: int, rejected: bool) -> None:
        for k in self.pending:
            self.rec[k]["rejected"] = bool(rejected) if action == self.ids[k] else None
        self.pending = []

    def finish(self) -> list[dict]:
        for k, r in enumerate(self.rules):
            if r.op == "force" and not self.done[k]:
                self.rec[k]["frame"] = "missed"
                self.done[k] = True
        return [dict(x) for x in self.rec]


class Outcome:
    def __init__(self, f_t: int, horizon: int, watch: list[int]):
        self.f_t, self.horizon = f_t, horizon
        self.marks = [(f"t+{s}s", f_t + s * FPS) for s in SAMPLE_S] + [("horizon", horizon)]
        self.samples: dict = {k: None for k, _ in self.marks}
        for n in SAMPLE_CMDS:
            self.samples[f"cmd{n}"] = None
        self.cmds = 0
        self.watch = list(watch)
        self.dilution = {action_name(a): {"first_frame": None, "count_30s": 0} for a in watch}

    def needs_scalar(self, frame: int) -> bool:
        if any(self.samples[k] is None and frame >= f for k, f in self.marks):
            return True
        return any(self.samples[f"cmd{n}"] is None for n in SAMPLE_CMDS)

    def step(self, frame: int, scalar, action: int | None, sent: bool) -> None:
        for k, f in self.marks:
            if self.samples[k] is None and frame >= f:
                self.samples[k] = {"frame": frame, "scalar": [float(x) for x in scalar]}
        if action is None:
            return
        if sent:
            self.cmds += 1
            key = f"cmd{self.cmds}"
            if key in self.samples and self.samples[key] is None:
                self.samples[key] = {"frame": frame, "scalar": [float(x) for x in scalar]}
        if action in self.watch:
            d = self.dilution[action_name(action)]
            if d["first_frame"] is None:
                d["first_frame"] = frame
            if frame <= self.f_t + DILUTION_S * FPS:
                d["count_30s"] += 1

    def record(self) -> dict:
        return {"samples": self.samples, "dilution": self.dilution}


@dataclass
class BranchRun:
    line: dict
    trunk: list[dict]
    i_t: int
    f_t: int
    state_path: Path
    state_sha: str
    rules: list[AltRule]
    horizon: int
    verify: bool = False
    invalid: dict | None = None
    prefix_obs: int = 0
    prefix_match: int = 0
    restored: bool = False
    state_check: dict | None = None
    restore_check: bool | None = None
    intervention: Intervention | None = None
    outcome: Outcome | None = None
    errors: list = field(default_factory=list)

    @classmethod
    def from_cfg(cls, cfg: dict) -> "BranchRun":
        line = cfg["line"]
        i_t, f_t = int(line["i_t"]), int(line["f_t"])
        try:
            lines, _ = read_act_log(Path(cfg["trunk_acts"]))
        except (OSError, ValueError) as e:
            raise BranchError(f"trunk act log: {e}") from None
        if len(lines) <= i_t or lines[i_t]["frame"] != f_t:
            raise BranchError(f"trunk act log has no observation {i_t} at frame {f_t}")
        rules = parse_alt(line.get("rules", []))
        watch = [a.aid for a in rules] or [action_id(x) for x in cfg.get("dilution_actions", B1_ACTIONS)]
        run = cls(line, lines[:i_t + 1], i_t, f_t, Path(cfg["state"]), str(line["state_sha256"]), rules, int(cfg["horizon"]),
                  bool(cfg.get("verify_state", False)))
        run.intervention = Intervention(rules, f_t)
        run.outcome = Outcome(f_t, run.horizon, sorted(set(watch)))
        return run

    def check(self, i: int, frame: int, dig: str) -> bool:
        want = self.trunk[i]
        if i < self.i_t:
            self.prefix_obs += 1
        if want["frame"] != frame:
            self.invalid = {"reason": "frame", "i": i, "frame": frame, "trunk_frame": want["frame"]}
            return False
        if want["digest"] != dig:
            self.invalid = {"reason": "digest", "i": i, "frame": frame}
            return False
        if i < self.i_t:
            self.prefix_match += 1
        return True

    def recorded(self, i: int) -> tuple[bytes, dict | None]:
        t = self.trunk[i]
        return act_bytes(t["act"]), t.get("decision")

    def record(self) -> dict:
        iv = self.intervention.finish() if self.intervention is not None else []
        out = {"point": self.line.get("point"), "alt": self.line.get("alt"), "repeat": self.line.get("repeat"), "i_t": self.i_t, "f_t": self.f_t,
               "valid": self.invalid is None and self.restored, "invalid": self.invalid,
               "prefix": {"obs": self.prefix_obs, "match": self.prefix_match},
               "restored": self.restored, "restore_check": self.restore_check, "state_check": self.state_check, "intervention": iv,
               **(self.outcome.record() if self.outcome is not None else {})}
        if self.errors:
            out["errors"] = self.errors[:20]
        if self.invalid is None and not self.restored:
            out["invalid"] = {"reason": "missing_input", "detail": "game ended before t"}
        return out


def policy_top(type_logp: np.ndarray, mask: np.ndarray) -> list:
    p = np.exp(np.asarray(type_logp, np.float64))
    ids = [int(a) for a in np.flatnonzero(np.asarray(mask, bool))]
    ids.sort(key=lambda a: (-p[a], a))
    return [[a, float(p[a])] for a in ids]


def compare_state(a: dict, b: dict) -> dict:
    if set(a) != set(b) or any(a[k].shape != b[k].shape for k in a):
        return {"bit_equal": False, "max_diff": None, "shape_mismatch": True}
    eq = all(np.array_equal(a[k].view(np.uint32), b[k].view(np.uint32)) for k in a)
    diff = max((float(np.max(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)))) if a[k].size else 0.0) for k in a)
    return {"bit_equal": bool(eq), "max_diff": diff}
