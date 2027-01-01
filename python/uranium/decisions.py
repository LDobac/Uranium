import hashlib
import struct
from functools import cache
from pathlib import Path

import numpy as np

from uranium import cpp, feat, label, proto
from uranium.shard import ShardError

VERSION = 1
BLOB_KEY = "decision_record_blob"
KEY = "decision_record"
HEADS = 5
DIGESTS = 3
MAP = 128
STATUS = {name: code for code, name in feat.EXEC.items()}
ROW = np.dtype([("frame", "<u4"), ("action", "<u2"), ("queued", "u1"), ("status", "u1"), ("n_sel", "u1"), ("target", "<i4"), ("loc", "<i4"),
                ("digest", "<u8", (DIGESTS,)), ("logp", "<f4", (HEADS,))])
COLUMNS = {"r.head": "<u4", **{f"r.{n}": ROW[n].base.str for n in ROW.names}, "r.sel": "<i4", "r.value": "<f4"}
_ROW = struct.Struct("<IHBBBii3Q20s")
_ARRAY = struct.Struct("<III")
_UNITS_AT = proto.RAW_FRAME.fields["units"][1]


class RecordError(ShardError):
    pass


@cache
def target_kinds() -> tuple[np.ndarray, np.ndarray]:
    from uranium.model.heads import TARGET_LOC, TARGET_UNIT, table_columns

    kind = np.asarray(table_columns()["target_kind"])
    return kind == TARGET_UNIT, kind == TARGET_LOC


def _odd_words(n: int) -> np.ndarray:
    z = np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E37_79B9_7F4A_7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58_476D_1CE4_E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D0_49BB_1331_11EB)
    return (z ^ (z >> np.uint64(31))) | np.uint64(1)


WORDS = _odd_words(1 << 15)


def _order_words() -> np.ndarray:
    u = np.zeros(1, proto.UNIT)
    raw = u.view(np.uint8)
    for name in ("order", "order_target", "order_x", "order_y", "flags"):
        dt, at = proto.UNIT.fields[name][:2]
        raw[at:at + dt.itemsize] = 255
    return u.view("<u8").copy()


ORDER = _order_words()


def _digest(words: np.ndarray) -> int:
    return (int(np.dot(words.reshape(-1), WORDS[:words.size])) + len(words)) & 0xFFFF_FFFF_FFFF_FFFF


def units_digest(units: np.ndarray, me: int) -> tuple[int, int, int]:
    words = np.frombuffer(units.tobytes(), "<u8").reshape(len(units), -1) if len(units) else np.zeros((0, ORDER.size), "<u8")
    if words.size > WORDS.size:
        raise RecordError(f"{len(units)} units are more than a digest covers")
    mine = units["owner"] == me
    rest = words[~mine]
    return _digest(words[mine]), _digest(rest & ~ORDER), _digest(rest & ORDER)


def message_digest(msg: bytes, me: int) -> tuple[int, int, int]:
    off, n, rec = _ARRAY.unpack_from(msg, _UNITS_AT)
    if n and rec != proto.UNIT.itemsize:
        raise RecordError(f"unit record of {rec} bytes, this build knows {proto.UNIT.itemsize}")
    return units_digest(np.frombuffer(msg, proto.UNIT, n, off if n else 0), me)


class DecisionLog:
    def __init__(self, step_frames: int, me: int):
        self.step_frames = step_frames
        self.me = me
        self.rows = bytearray()
        self.sel = bytearray()
        self.n = 0

    def add(self, frame: int, action: int, queued: bool, status: str, units: list[int], target: int, loc: int, digest: tuple[int, int, int], logp: bytes) -> None:
        self.rows += _ROW.pack(frame, action, queued, STATUS[status], len(units), target, loc, *digest, logp)
        self.sel += struct.pack(f"<{len(units)}i", *units)
        self.n += 1

    def pack(self) -> bytes:
        rows = np.frombuffer(bytes(self.rows), ROW)
        cols = {"r.head": np.array([VERSION, self.step_frames], "<u4").tobytes(), **{f"r.{n}": rows[n].tobytes() for n in ROW.names},
                "r.sel": bytes(self.sel), "r.value": b""}
        return cpp.shard_pack(cols, 9)


def info(blob: bytes, n: int) -> dict:
    return {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob), "decisions": n}


def file_name(game: int, attempt: int, index: int) -> str:
    return f"g{game}-a{attempt}-p{index}.urd" if attempt else f"g{game}-p{index}.urd"


class Record:
    def __init__(self, blob: bytes):
        raw = cpp.shard_unpack(blob)
        if set(raw) != set(COLUMNS):
            raise RecordError(f"decision record columns {sorted(raw)} (048-R6)")
        cols = {k: np.frombuffer(raw[k], dt) for k, dt in COLUMNS.items()}
        head = cols["r.head"]
        if head.size != 2 or int(head[0]) != VERSION:
            raise RecordError(f"decision record head {head.tolist()}, this build reads version {VERSION} (048-R6)")
        self.step_frames = int(head[1])
        self.frame = cols["r.frame"]
        n = self.frame.size
        for k in ROW.names:
            if cols[f"r.{k}"].size != n * {"logp": HEADS, "digest": DIGESTS}.get(k, 1):
                raise RecordError(f"decision record column r.{k} length (048-R6)")
        if cols["r.value"].size not in (0, n):
            raise RecordError("decision record column r.value length (048-R6)")
        self.action, self.queued, self.status, self.n_sel = (cols[f"r.{k}"] for k in ("action", "queued", "status", "n_sel"))
        self.target, self.loc, self.digest, self.sel = (cols[f"r.{k}"] for k in ("target", "loc", "digest", "sel"))
        self.digest = self.digest.reshape(n, DIGESTS)
        self.logp = cols["r.logp"].reshape(n, HEADS)
        self.value = cols["r.value"]
        if n and int(self.n_sel.max()) > label.MAX_GROUP or int(self.n_sel.sum(dtype=np.int64)) != self.sel.size:
            raise RecordError("decision record selections do not fit (048-R6)")
        f = self.frame.astype(np.int64)
        if self.step_frames < 1 or np.any(f < 1) or np.any((f - 1) % self.step_frames) or np.any(np.diff(f) <= 0):
            raise RecordError(f"decision frames are not 1 + {self.step_frames}k in order (048-R6)")
        self.first = np.concatenate([[0], np.cumsum(self.n_sel, dtype=np.int64)])

    @property
    def n(self) -> int:
        return int(self.frame.size)

    @property
    def step(self) -> np.ndarray:
        return (self.frame.astype(np.int64) - 1) // max(self.step_frames, 1)

    def units(self, i: int) -> np.ndarray:
        return self.sel[self.first[i]:self.first[i + 1]]

    def label_steps(self, n_steps: int, step_frames: int) -> np.ndarray:
        if step_frames != self.step_frames:
            raise RecordError(f"decisions were made every {self.step_frames} frames, the step length is {step_frames} (048-R6)")
        out = np.zeros(n_steps, label.STEP)
        out["kind"], out["target_unit"], out["target_tile"] = label.KIND_UNKNOWN_ONLY, -1, -1
        out["obs_step"] = np.arange(n_steps)
        for i, s in enumerate(self.step.tolist()):
            if s >= n_steps:
                break
            r, loc = out[s], int(self.loc[i])
            r["kind"] = label.KIND_CMD if self.action[i] else label.KIND_NOOP
            r["action"], r["queued"], r["n_sel"], r["target_unit"] = self.action[i], self.queued[i], self.n_sel[i], self.target[i]
            r["n_raw"] = 1
            r["target_tile"] = -1 if loc < 0 else (loc // MAP) << 16 | loc % MAP
            r["sel"][:int(self.n_sel[i])] = self.units(i)
        return out

    def check(self, digests: np.ndarray) -> dict:
        s = self.step
        if s.size and int(s[-1]) >= len(digests):
            raise RecordError(f"decision at step {int(s[-1])}, the replay has {len(digests)} steps (048-R6)")
        own, state, order = (digests[s] != self.digest).T
        bad = np.flatnonzero(own)
        if bad.size:
            raise RecordError(f"{bad.size} of {s.size} decisions saw other own units than the replay, first at frame {int(self.frame[bad[0]])} (048-R6)")
        return {"enemy_order_differs": int(order.sum()), "enemy_state_differs": int(state.sum())}


class Records:
    def __init__(self, folder: Path):
        from uranium.runner import report, run

        self.folder = Path(folder)
        self.stride = run.ATTEMPT_STRIDE
        self.played = {n: int(g.get("hostd_id", n)) for n, g in run.latest(run.read_records(self.folder / "games.jsonl")).items()}
        rows = [r for r in report.lines(self.folder / "results.jsonl") if isinstance(r.get("game_id"), int)]
        self.of = {(s["game_id"], int(s["player_index"])): s for s in run.last_attempt_sessions(rows) if KEY in s}

    def missing(self, games) -> list[int]:
        return sorted({g for g in games if (self.played.get(g), 0) not in self.of})

    def read(self, game: int, index: int = 0) -> bytes:
        hid = self.played.get(game)
        s = self.of.get((hid, index))
        if s is None:
            raise RecordError(f"game {game} player {index}: no decision record in the sessions of {self.folder} (048-R6)")
        f = self.folder / "records" / file_name(game, hid // self.stride, index)
        blob = f.read_bytes()
        if hashlib.sha256(blob).hexdigest() != s[KEY]["sha256"]:
            raise RecordError(f"{f}: differs from the sha256 in its session record (048-R6)")
        return blob
