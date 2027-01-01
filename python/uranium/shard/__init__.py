import json
import os
import re
import struct
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from uranium import proto
from uranium import step
from uranium.replay.select import UNKNOWN_ACTION  # noqa: F401

GRID_FRAMES = 6
BUNDLE_STEPS = 256
LEVEL = 9
UNIT_TYPES = 234
INDEX = "index.bin"
GRID = "grid.zst"
MID = "mid.zst"
CMD = "cmd.zst"
EVENT = "event.zst"
META = "meta.jsonl"
TEACHER = "teacher.zst"
TEACHER_REPEAT = "t.repeat_frame"
RECORD = "record.zst"
DATA_FILES_V1 = (GRID, MID, CMD, EVENT, META)
DATA_FILES = (*DATA_FILES_V1, TEACHER)
DATA_FILES_V3 = (*DATA_FILES, RECORD)
INDEX_MAGIC = b"URIX"
INDEX_VERSION = 2
RECORD_VERSION = 3
INDEX_VERSIONS = (1, 2, 3)
FORMAT_TAG = f"048-v{INDEX_VERSION}"


class ShardError(RuntimeError):
    pass


class TransientError(ShardError):
    pass


class ReplayFault(ShardError):
    pass


FILTER_STREAK = 3
RESUME_HINT = ("find the cause in the log (C++ library, bridge or OpenBW build, maps, teacher, replays), fix it, then run the same command "
               "again: it resumes at the first game not recorded (041-R22 ②)")


def reason_kind(why: str) -> str:
    return re.sub(r"[0-9]+", "#", why)


class FilterStreak:
    def __init__(self, limit: int = FILTER_STREAK):
        self.limit = limit
        self.kind: str | None = None
        self.held: list = []
        self.stopped: str | None = None

    def hold(self, why: str, item) -> list:
        if self.stopped is not None:
            raise ShardError(self.stopped)
        kind = reason_kind(why)
        if kind != self.kind:
            out, self.held, self.kind = self.held, [], kind
        else:
            out = []
        self.held.append(item)
        if len(self.held) >= self.limit:
            self.held = []
            self.stopped = (f"stopped: {self.limit} games in a row ended for the same reason ({why}); a host setup fault is likelier "
                            f"than {self.limit} bad replays, so none of them is recorded. {RESUME_HINT}")
            raise ShardError(self.stopped)
        return out

    def release(self) -> list:
        if self.stopped is not None:
            return []
        out, self.held, self.kind = self.held, [], None
        return out


def grid_step_of_frame(frame: int) -> int:
    return max(0, (frame - 1) // GRID_FRAMES)


def is_grid_frame(frame: int) -> bool:
    return frame % GRID_FRAMES == 1


def needs_mid(step_frames: int) -> bool:
    return step.check(step_frames) % GRID_FRAMES != 0


def last_stored_frame(meta: dict) -> int | None:
    n = meta.get("observations")
    if n is not None:
        return 2 * int(n) - 1 if int(n) > 0 else None
    f = meta.get("last_frame")
    return None if f is None else int(f) - (1 - int(f) % 2)


def train_steps(n_steps: int, step_frames: int, last_frame: int | None = None) -> int:
    s = step.check(step_frames)
    if n_steps == 0:
        return 0
    if s % GRID_FRAMES == 0:
        return (n_steps - 1) // (s // GRID_FRAMES) + 1
    if last_frame is None:
        raise ShardError(f"step length {s} frames is not a multiple of {GRID_FRAMES}: needs the last stored frame (048-R1)")
    lo = 1 + GRID_FRAMES * (n_steps - 1)
    if last_frame % 2 != 1 or not lo <= last_frame <= lo + GRID_FRAMES - 2:
        raise ShardError(f"last stored frame {last_frame} does not fit {n_steps} grid steps")
    return step.count(last_frame, s)


def teacher_drop_steps(repeat_frames, n_steps: int, step_frames: int) -> np.ndarray:
    s = step.check(step_frames)
    out = np.zeros(n_steps, np.uint8)
    f = np.asarray(repeat_frames, np.int64)
    k = np.maximum(f - 1, 0) // s
    out[k[k < n_steps]] = 1
    return out


def teacher_drop_cols(cols: dict, n_steps: int, step_frames: int) -> np.ndarray:
    if TEACHER_REPEAT not in cols:
        raise ShardError(f"teacher column has no {TEACHER_REPEAT} (048 file table)")
    return teacher_drop_steps(np.frombuffer(cols[TEACHER_REPEAT], "<u4"), n_steps, step_frames)


OBS_HEAD = np.dtype([("frame", "<u4"), ("n_units", "<u4"), ("n_effects", "<u4"), ("n_completed", "<u4"), ("n_producing", "<u4"),
                     ("grid_bytes", "<u4")])


@dataclass
class Obs:
    frame: int
    state: np.ndarray
    score: np.ndarray
    killed: np.ndarray
    dead: np.ndarray
    units: np.ndarray
    effects: np.ndarray
    vis: bytes
    explored: bytes
    creep: bytes
    priv: np.ndarray
    completed: np.ndarray
    producing: np.ndarray

    def to_bytes(self) -> bytes:
        head = np.array([(self.frame, len(self.units), len(self.effects), len(self.completed), len(self.producing), len(self.vis))],
                        OBS_HEAD)
        return b"".join([head.tobytes(), self.state.tobytes(), self.score.tobytes(), self.killed.astype("<u2").tobytes(),
                         self.dead.astype("<u2").tobytes(), self.units.tobytes(), self.effects.tobytes(), self.vis, self.explored,
                         self.creep, self.priv.tobytes(), self.completed.tobytes(), self.producing.tobytes()])


def parse_obs(b: bytes, at: int = 0) -> tuple[Obs, int]:
    h = np.frombuffer(b, OBS_HEAD, 1, at)[0]
    at += OBS_HEAD.itemsize

    def take(dt, n):
        nonlocal at
        a = np.frombuffer(b, dt, n, at)
        at += a.nbytes
        return a

    def raw(n):
        nonlocal at
        v = b[at:at + n]
        at += n
        return v

    state = take(proto.PLAYER_STATE, 1)
    score = take(proto.PLAYER_SCORE, 1)
    killed = take("<u2", UNIT_TYPES)
    dead = take("<u2", UNIT_TYPES)
    units = take(proto.UNIT, int(h["n_units"]))
    effects = take(proto.EFFECT, int(h["n_effects"]))
    g = int(h["grid_bytes"])
    vis, explored, creep = raw(g), raw(g), raw(g)
    priv = take(proto.PLAYER_STATE, 1)
    completed = take(proto.TYPE_COUNT, int(h["n_completed"]))
    producing = take(proto.TYPE_COUNT, int(h["n_producing"]))
    return Obs(int(h["frame"]), state, score, killed, dead, units, effects, vis, explored, creep, priv, completed, producing), at


def parse_obs_stream(b: bytes) -> list[Obs]:
    out, at = [], 0
    while at < len(b):
        o, at = parse_obs(b, at)
        out.append(o)
    return out


@dataclass
class BundleRef:
    first_step: int
    n_steps: int
    grid_off: int
    grid_len: int
    mid_off: int
    mid_len: int


@dataclass
class Entry:
    rep_sha256: bytes
    perspective: int
    enemy: int
    n_steps: int
    bundles: list[BundleRef]
    cmd: tuple[int, int]
    event: tuple[int, int]
    meta: tuple[int, int]
    teacher: tuple[int, int] = (0, 0)
    version: int = INDEX_VERSION
    record: tuple[int, int] = (0, 0)

    @property
    def key(self) -> tuple[str, int]:
        return self.rep_sha256.hex(), self.perspective

    def ends(self) -> dict[str, int]:
        e = {GRID: 0, MID: 0, CMD: sum(self.cmd), EVENT: sum(self.event), META: sum(self.meta)}
        if self.version >= 2:
            e[TEACHER] = sum(self.teacher)
        if self.version >= RECORD_VERSION:
            e[RECORD] = sum(self.record)
        for b in self.bundles:
            e[GRID] = max(e[GRID], b.grid_off + b.grid_len)
            e[MID] = max(e[MID], b.mid_off + b.mid_len)
        return e

    def encode(self) -> bytes:
        p = struct.pack("<32sBBHII", self.rep_sha256, self.perspective, self.enemy, 0, self.n_steps, len(self.bundles))
        for b in self.bundles:
            p += struct.pack("<IIQQQQ", b.first_step, b.n_steps, b.grid_off, b.grid_len, b.mid_off, b.mid_len)
        p += struct.pack("<QQQQQQ", *self.cmd, *self.event, *self.meta)
        if self.version >= 2:
            p += struct.pack("<QQ", *self.teacher)
        elif self.teacher != (0, 0):
            raise ShardError(f"{self.key}: index version {self.version} has no teacher column (048 file table)")
        if self.version >= RECORD_VERSION:
            p += struct.pack("<QQ", *self.record)
        elif self.record != (0, 0):
            raise ShardError(f"{self.key}: index version {self.version} has no decision record (048-R6)")
        return struct.pack("<I", len(p)) + p + struct.pack("<I", zlib.crc32(p))

    @staticmethod
    def decode(p: bytes, version: int = INDEX_VERSION) -> "Entry":
        sha, persp, enemy, _, n_steps, nb = struct.unpack_from("<32sBBHII", p)
        at = struct.calcsize("<32sBBHII")
        bundles = []
        for _ in range(nb):
            bundles.append(BundleRef(*struct.unpack_from("<IIQQQQ", p, at)))
            at += struct.calcsize("<IIQQQQ")
        c0, c1, e0, e1, m0, m1 = struct.unpack_from("<QQQQQQ", p, at)
        at += 48
        teacher = (0, 0)
        if version >= 2:
            teacher = struct.unpack_from("<QQ", p, at)
            at += 16
        record = (0, 0)
        if version >= RECORD_VERSION:
            record = struct.unpack_from("<QQ", p, at)
            at += 16
        if at != len(p):
            raise ShardError("index record size")
        return Entry(sha, persp, enemy, n_steps, bundles, (c0, c1), (e0, e1), (m0, m1), teacher, version, record)


def data_files(version: int) -> tuple[str, ...]:
    return DATA_FILES_V3 if version >= RECORD_VERSION else DATA_FILES if version >= 2 else DATA_FILES_V1


def index_header(version: int) -> bytes:
    return INDEX_MAGIC + struct.pack("<HH", version, 0)


def read_version(folder: Path) -> int | None:
    p = Path(folder) / INDEX
    if not p.is_file():
        return None
    with open(p, "rb") as f:
        b = f.read(len(INDEX_MAGIC) + 4)
    if len(b) < len(INDEX_MAGIC) + 4:
        return None
    if b[:4] != INDEX_MAGIC:
        raise ShardError(f"{p}: bad magic")
    (ver,) = struct.unpack_from("<H", b, 4)
    if ver not in INDEX_VERSIONS:
        raise ShardError(f"{p}: index version {ver}")
    return ver


def read_index(folder: Path) -> tuple[list[Entry], int]:
    p = Path(folder) / INDEX
    if not p.is_file():
        return [], 0
    b = p.read_bytes()
    head = len(INDEX_MAGIC) + 4
    if len(b) < head:
        return [], 0
    if b[:4] != INDEX_MAGIC:
        raise ShardError(f"{p}: bad magic")
    (ver,) = struct.unpack_from("<H", b, 4)
    if ver not in INDEX_VERSIONS:
        raise ShardError(f"{p}: index version {ver}")
    out, at = [], head
    while at + 4 <= len(b):
        (n,) = struct.unpack_from("<I", b, at)
        end = at + 4 + n + 4
        if end > len(b):
            break
        payload = b[at + 4:at + 4 + n]
        (crc,) = struct.unpack_from("<I", b, at + 4 + n)
        if zlib.crc32(payload) != crc:
            if end < len(b):
                raise ShardError(f"{p}: index record at {at} fails its checksum before the end of the file")
            break
        out.append(Entry.decode(payload, ver))
        at = end
    return out, at


def _fsync(f) -> None:
    f.flush()
    os.fsync(f.fileno())


LOCK = ".writer.lock"
_held: dict[str, list] = {}


def _lock_file(fh) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def acquire_folder(folder: Path) -> str:
    key = str(Path(folder).resolve())
    if key in _held:
        _held[key][1] += 1
        return key
    fh = open(Path(folder) / LOCK, "a+b")
    if not _lock_file(fh):
        fh.close()
        raise ShardError(f"{folder}: another process is writing this bundle folder (048-R15)")
    _held[key] = [fh, 1]
    return key


def release_folder(key: str) -> None:
    h = _held.get(key)
    if h is None:
        return
    h[1] -= 1
    if h[1] == 0:
        h[0].close()
        del _held[key]


@dataclass
class PerspectiveData:
    rep_sha256: bytes
    perspective: int
    enemy: int
    n_steps: int
    bundles: list[tuple[int, int, bytes, bytes]]
    cmd: bytes
    event: bytes
    meta: dict = field(default_factory=dict)
    teacher: bytes = b""
    record: bytes = b""


class BundleFolder:
    def __init__(self, folder: Path, version: int | None = None):
        self.folder = Path(folder)
        self.want = version
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = acquire_folder(self.folder)
        try:
            self._recover()
        except BaseException:
            self.close()
            raise

    def _recover(self) -> None:
        self.entries, valid = read_index(self.folder)
        self.version = read_version(self.folder) or self.want or INDEX_VERSION
        if self.want is not None and self.version != self.want:
            raise ShardError(f"{self.folder}: index version {self.version}, this build writes {self.want} (048 file table)")
        self.files = data_files(self.version)
        ends = {k: 0 for k in self.files}
        for e in self.entries:
            for k, v in e.ends().items():
                ends[k] = max(ends[k], v)
        sizes = {k: p.stat().st_size if (p := self.folder / k).exists() else 0 for k in self.files}
        short = [f"{k}: {sizes[k]} < {ends[k]}" for k in self.files if sizes[k] < ends[k]]
        if short:
            raise ShardError(f"{self.folder}: files shorter than completed index (048-R15): " + ", ".join(short))
        idx = self.folder / INDEX
        if not idx.is_file() or idx.stat().st_size < len(INDEX_MAGIC) + 4:
            with open(idx, "wb") as f:
                f.write(index_header(self.version))
                _fsync(f)
        elif idx.stat().st_size != valid:
            with open(idx, "r+b") as f:
                f.truncate(valid)
                _fsync(f)
        for k, end in ends.items():
            p = self.folder / k
            if not p.exists():
                p.touch()
            if sizes[k] > end:
                with open(p, "r+b") as f:
                    f.truncate(end)
                    _fsync(f)
        self.ends = ends

    def close(self) -> None:
        if getattr(self, "_lock", ""):
            release_folder(self._lock)
            self._lock = ""

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def done(self) -> set[tuple[str, int]]:
        return {e.key for e in self.entries}

    def append(self, d: PerspectiveData, after_data=None) -> Entry:
        start = dict(self.ends)
        start[INDEX] = (self.folder / INDEX).stat().st_size
        try:
            return self._append(d, after_data)
        except BaseException:
            for k, end in start.items():
                with open(self.folder / k, "r+b") as f:
                    if os.fstat(f.fileno()).st_size > end:
                        f.truncate(end)
                        _fsync(f)
            del start[INDEX]
            self.ends = start
            raise

    def _append(self, d: PerspectiveData, after_data=None) -> Entry:
        starts = self.ends.copy()
        if d.teacher and self.version < 2:
            raise ShardError(f"{self.folder}: index version {self.version} has no teacher column (048 file table)")
        if d.record and self.version < RECORD_VERSION:
            raise ShardError(f"{self.folder}: index version {self.version} has no decision record (048-R6)")
        files = {k: open(self.folder / k, "r+b") for k in self.files}
        try:
            for f in files.values():
                f.seek(0, os.SEEK_END)

            def put(k: str, b: bytes) -> tuple[int, int]:
                off = files[k].tell()
                if off != self.ends[k]:
                    raise ShardError(f"{k}: size {off}, expected {self.ends[k]}")
                files[k].write(b)
                self.ends[k] = off + len(b)
                return off, len(b)

            refs = []
            for first, n, g, m in d.bundles:
                go, gl = put(GRID, g)
                mo, ml = put(MID, m)
                refs.append(BundleRef(first, n, go, gl, mo, ml))
            cmd = put(CMD, d.cmd)
            event = put(EVENT, d.event)
            meta_bytes = (json.dumps(d.meta, sort_keys=True, separators=(",", ":")) + "\n").encode()
            meta = put(META, meta_bytes)
            teacher = put(TEACHER, d.teacher) if self.version >= 2 else (0, 0)
            record = put(RECORD, d.record) if self.version >= RECORD_VERSION else (0, 0)
            for f in files.values():
                _fsync(f)
        finally:
            for f in files.values():
                f.close()
        if after_data:
            after_data()
        e = Entry(d.rep_sha256, d.perspective, d.enemy, d.n_steps, refs, cmd, event, meta, teacher, self.version, record)
        written = [
            (GRID, (g for _, _, g, _ in d.bundles)),
            (MID, (m for _, _, _, m in d.bundles)),
            (CMD, (d.cmd,)),
            (EVENT, (d.event,)),
            (META, (meta_bytes,)),
        ]
        if self.version >= 2:
            written.append((TEACHER, (d.teacher,)))
        if self.version >= RECORD_VERSION:
            written.append((RECORD, (d.record,)))
        for name, blocks in written:
            with open(self.folder / name, "rb") as f:
                if os.fstat(f.fileno()).st_size != self.ends[name]:
                    raise ShardError(f"{name}: perspective file length differs (048-R15)")
                f.seek(starts[name])
                for block in blocks:
                    if f.read(len(block)) != block:
                        raise ShardError(f"{name}: perspective reread differs (048-R15)")
        from .verify import verify_perspective

        if any(e.key == known.key for known in self.entries):
            raise ShardError(f"{e.key}: duplicate completed perspective (048-R15)")
        encoded = verify_perspective(self.folder, e)
        with open(self.folder / INDEX, "ab") as f:
            f.write(encoded)
            _fsync(f)
        self.entries.append(e)
        return e


def rewrite_meta(folder: Path, fn) -> int:
    folder = Path(folder)
    with BundleFolder(folder) as f:
        return _rewrite_meta(folder, f, fn)


def _rewrite_meta(folder: Path, f: BundleFolder, fn) -> int:
    r = Reader(folder)
    changed = 0
    new = []
    with open(folder / META, "r+b") as m:
        m.seek(0, os.SEEK_END)
        for e in f.entries:
            old = r.meta(e)
            meta = fn(json.loads(json.dumps(old)))
            if meta == old:
                new.append(e)
                continue
            line = (json.dumps(meta, sort_keys=True, separators=(",", ":")) + "\n").encode()
            off = m.tell()
            m.write(line)
            new.append(replace(e, meta=(off, len(line))))
            changed += 1
        _fsync(m)
    if not changed:
        return 0
    tmp = folder / (INDEX + ".new")
    with open(tmp, "wb") as x:
        x.write(index_header(f.version))
        for e in new:
            x.write(e.encode())
        _fsync(x)
    os.replace(tmp, folder / INDEX)
    return changed


class Reader:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.entries, self.valid = read_index(self.folder)

    def _read(self, name: str, off: int, n: int) -> bytes:
        with open(self.folder / name, "rb") as f:
            f.seek(off)
            b = f.read(n)
        if len(b) != n:
            raise ShardError(f"{name}: short read")
        return b

    def bundle(self, e: Entry, i: int, mid: bool = True) -> tuple[bytes, bytes | None]:
        b = e.bundles[i]
        return self._read(GRID, b.grid_off, b.grid_len), self._read(MID, b.mid_off, b.mid_len) if mid else None

    def bundle_of_step(self, e: Entry, step: int) -> int:
        for i, b in enumerate(e.bundles):
            if b.first_step <= step < b.first_step + b.n_steps:
                return i
        raise IndexError(step)

    def cmd(self, e: Entry) -> bytes:
        return self._read(CMD, *e.cmd)

    def event(self, e: Entry) -> bytes:
        return self._read(EVENT, *e.event)

    def teacher(self, e: Entry) -> bytes | None:
        return self._read(TEACHER, *e.teacher) if e.teacher[1] else None

    def record(self, e: Entry) -> bytes | None:
        return self._read(RECORD, *e.record) if e.record[1] else None

    def teacher_drop(self, e: Entry, n_steps: int, step_frames: int) -> np.ndarray | None:
        from uranium import cpp

        blob = self.teacher(e)
        if blob is None:
            return None
        return teacher_drop_cols(cpp.shard_unpack(blob), n_steps, step_frames)

    def meta(self, e: Entry) -> dict:
        return json.loads(self._read(META, *e.meta))
