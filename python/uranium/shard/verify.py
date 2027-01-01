import hashlib
import json
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from uranium import cpp, decisions, label
from uranium.storage.manifest import FileEntry, sha256_file, write_atomic

from . import (
    BUNDLE_STEPS, CMD, DATA_FILES_V1, DATA_FILES_V3, EVENT, GRID, GRID_FRAMES, INDEX, META, MID, RECORD, TEACHER, TEACHER_REPEAT,
    Entry, ShardError, data_files, last_stored_frame, parse_obs_stream, read_index, read_version,
)

BUNDLE_FILES = (INDEX, *DATA_FILES_V3)


def bundle_files(folder: Path) -> tuple[str, ...]:
    try:
        version = read_version(folder)
    except (OSError, ShardError):
        version = None
    if version is not None:
        return (INDEX, *data_files(version))
    return (INDEX, *DATA_FILES_V1, *((TEACHER,) if (Path(folder) / TEACHER).exists() else ()))
CHECK_ERRORS = (OSError, ValueError, RuntimeError, LookupError, TypeError, AttributeError, OverflowError, struct.error)
META_FIELDS = {
    "rep_sha256", "src", "map_hash", "map_family", "matchup", "race", "perspective", "enemy", "steps", "apm",
    "result", "result_source", "stage", "game_info", "end_reason", "time_limit", "bc_apm_low", "bc_short",
    "bc_excluded", "automation_frames", "enemy_automation_frames", "automation_review", "trunk", "branch_frame", "versions",
}


def _check_entry(e):
    expected = range(0, e.n_steps, BUNDLE_STEPS)
    if len(e.bundles) != len(expected) or any(
        (b.first_step, b.n_steps) != (i, min(BUNDLE_STEPS, e.n_steps - i)) for b, i in zip(e.bundles, expected)
    ):
        raise ShardError(f"{e.key}: invalid bundle step ranges")


def _check_index(folder):
    entries, valid = read_index(folder)
    if not valid or valid != (folder / INDEX).stat().st_size:
        raise ShardError("incomplete index or bad record checksum")
    if len({e.key for e in entries}) != len(entries):
        raise ShardError("duplicate completed perspective")
    for e in entries:
        _check_entry(e)
    return entries


def _read(f, off, size):
    f.seek(off)
    data = f.read(size)
    if len(data) != size:
        raise ShardError(f"short read at {off}, expected {size} bytes")
    return data


def _meta(line):
    m = json.loads(line)
    if not isinstance(m, dict):
        raise ShardError("metadata row is not an object")
    return m


def _check_meta_row(line, entry=None):
    from .feed import game_info_msg

    m = _meta(line)
    if missing := META_FIELDS - m.keys():
        raise ShardError("missing metadata fields: " + ", ".join(sorted(missing)))
    if entry is not None:
        identity = {"rep_sha256": entry.rep_sha256.hex(), "perspective": entry.perspective,
                    "enemy": entry.enemy, "steps": entry.n_steps}
        for key, value in identity.items():
            if type(m[key]) is not type(value) or m[key] != value:
                raise ShardError(f"metadata {key} differs from index")
    last = last_stored_frame(m)
    steps = m["steps"]
    if type(steps) is not int or steps < 0:
        raise ShardError("invalid metadata step count")
    if steps:
        if last is None or not 1 + GRID_FRAMES * (steps - 1) <= last < 1 + GRID_FRAMES * steps:
            raise ShardError("metadata last frame differs from step count")
    elif last is not None:
        raise ShardError("metadata has a last frame for an empty perspective")
    game_info_msg(m)
    players = m["game_info"]["players"]
    for key, flag in (("perspective", "is_self"), ("enemy", "is_enemy")):
        if [int(p["id"]) for p in players if p[flag]] != [m[key]]:
            raise ShardError(f"game_info {key} differs from metadata")
    return last


def _check_meta(path, entries):
    rows = {e.meta: e for e in entries} if entries is not None else {}
    if entries is not None and len(rows) != len(entries):
        raise ShardError("duplicate indexed metadata row")
    end = max((off + size for off, size in rows), default=0)
    with path.open("rb") as f:
        off = 0
        for line in f:
            _check_meta_row(line, rows.pop((off, len(line)), None))
            off += len(line)
        if entries is not None and (rows or off != end):
            raise ShardError("metadata row ranges or file length differ from index")


def _check_cmd(blob):
    _check_cmd_cols(cpp.shard_unpack(blob))


def _check_cmd_cols(cols):
    cmds = label.Commands.from_columns(cols)
    raw_len = np.frombuffer(cols["c.raw_len"], "<u2")
    if raw_len.size != cmds.n or raw_len.sum(dtype=np.int64) != len(cols["c.raw"]):
        raise ShardError("raw command lengths differ from command rows")


def _check_teacher(blob):
    cols = cpp.shard_unpack(blob)
    if set(cols) - {k for k in cols if k.startswith("c.")} != {TEACHER_REPEAT}:
        raise ShardError("teacher block columns differ from c.* + t.repeat_frame")
    _check_cmd_cols({k: v for k, v in cols.items() if k.startswith("c.")})
    if len(cols[TEACHER_REPEAT]) % 4:
        raise ShardError("teacher repeat frame column length")


def _check_record(blob):
    decisions.Record(blob)


def _check_event(blob):
    from .feed import Events

    Events(blob)


def _check_frames(views, first, stride, counts):
    if views[0][1] != views[1][1]:
        raise ShardError("observation counts differ between views")
    for raw, count in views:
        frames = [o.frame for o in parse_obs_stream(raw)]
        if count not in counts or frames != list(range(first, first + stride * count, stride)):
            raise ShardError(f"observation frame sequence differs from index at frame {first}")


def _check_mid(mid, grid, bundle, counts):
    if grid is None:
        cpp.shard_unpack(mid)
        return False
    try:
        views = cpp.shard_decode_both(grid, mid)
    except cpp.NativeError:
        try:
            cpp.shard_decode_both(grid, None)
        except cpp.NativeError:
            cpp.shard_unpack(mid)
            return False
        raise
    _check_frames(views, 1 + GRID_FRAMES * bundle.first_step, 2, counts)
    return True


def _mid_counts(entry, bundle, last):
    count = bundle.n_steps * (GRID_FRAMES // 2)
    if bundle is not entry.bundles[-1]:
        return (count,)
    counts = range(count - 2, count + 1)
    if last is None:
        return counts
    actual = 1 + (last - 1 - GRID_FRAMES * bundle.first_step) // 2
    return (actual,) if actual in counts else counts


def _check_grid(blob, b):
    _check_frames(cpp.shard_decode_both(blob, None), 1 + GRID_FRAMES * b.first_step, GRID_FRAMES, (b.n_steps,))


def _blob_reader(f, offsets):
    offset, size = offsets
    if size <= 0 or offset != f.tell():
        raise ShardError(f"invalid indexed block at {offset}, expected {f.tell()}")
    return _read(f, offset, size)


def _check_data(path, entries):
    name = path.name
    paired = True
    with ExitStack() as stack:
        f = stack.enter_context(path.open("rb"))
        grid = meta = None
        if name == MID:
            for dependency in (GRID, META):
                try:
                    handle = stack.enter_context((path.parent / dependency).open("rb"))
                except OSError:
                    continue
                if dependency == GRID:
                    grid = handle
                else:
                    meta = handle
        for e in entries:
            if name == CMD:
                _check_cmd(_blob_reader(f, e.cmd))
            elif name in (TEACHER, RECORD):
                at, what, check = (e.teacher, "teacher", _check_teacher) if name == TEACHER else (e.record, "record", _check_record)
                if at[1] == 0:
                    if at[0] != f.tell():
                        raise ShardError(f"invalid empty {what} block at {at[0]}, expected {f.tell()}")
                else:
                    check(_blob_reader(f, at))
            elif name == EVENT:
                _check_event(_blob_reader(f, e.event))
            elif name == GRID:
                for b in e.bundles:
                    _check_grid(_blob_reader(f, (b.grid_off, b.grid_len)), b)
            else:
                try:
                    last = last_stored_frame(_meta(_read(meta, *e.meta))) if meta is not None else None
                except CHECK_ERRORS:
                    last = None
                for b in e.bundles:
                    mid = _blob_reader(f, (b.mid_off, b.mid_len))
                    try:
                        g = _read(grid, b.grid_off, b.grid_len) if grid is not None else None
                    except (OSError, ShardError):
                        g = None
                    paired &= _check_mid(mid, g, b, _mid_counts(e, b, last))
        if os.fstat(f.fileno()).st_size != f.tell():
            raise ShardError(f"file length differs from indexed length {f.tell()}")
    if not paired:
        raise ShardError("mid deltas cannot be verified because the grid dependency is damaged")


def _packed_blocks(f):
    size = os.fstat(f.fileno()).st_size
    while f.tell() < size:
        offset = f.tell()
        magic, version, columns = struct.unpack("<4sHH", f.read(8))
        if magic != b"URS1" or version != 1:
            raise ShardError(f"bad packed column header at {offset}")
        length = 0
        for _ in range(columns):
            (name_length,) = struct.unpack("<B", f.read(1))
            f.seek(name_length, os.SEEK_CUR)
            _, compressed = struct.unpack("<QQ", f.read(16))
            length += compressed
        end = f.tell() + length
        if end > size:
            raise ShardError(f"short packed block at {offset}")
        yield _read(f, offset, end - offset)


def _check_unindexed(path):
    name = path.name
    if name == META:
        _check_meta(path, None)
    else:
        check = {CMD: _check_cmd, TEACHER: _check_teacher, RECORD: _check_record, EVENT: _check_event, GRID: lambda b: cpp.shard_decode_both(b, None), MID: cpp.shard_unpack}[name]
        with path.open("rb") as f:
            for blob in _packed_blocks(f):
                check(blob)
    raise ShardError("index unavailable, block ranges and perspective correspondence cannot be verified")


def verify_perspective(folder, entry):
    try:
        encoded = entry.encode()
        payload = encoded[4:-4]
        if struct.unpack("<I", encoded[:4])[0] != len(payload) or struct.unpack("<I", encoded[-4:])[0] != zlib.crc32(payload):
            raise ShardError("invalid encoded index checksum or length")
        if Entry.decode(payload, entry.version) != entry:
            raise ShardError("encoded index differs from perspective")
        _check_entry(entry)
        with ExitStack() as stack:
            files = {name: stack.enter_context((folder / name).open("rb")) for name in data_files(entry.version)}

            def read(name, offsets):
                try:
                    return _read(files[name], *offsets)
                except CHECK_ERRORS as exc:
                    raise ShardError(f"{name}: {exc}") from exc

            last = _check_meta_row(read(META, entry.meta), entry)
            _check_cmd(read(CMD, entry.cmd))
            _check_event(read(EVENT, entry.event))
            if entry.version >= 2 and entry.teacher[1]:
                _check_teacher(read(TEACHER, entry.teacher))
            if entry.record[1]:
                _check_record(read(RECORD, entry.record))
            for b in entry.bundles:
                grid = read(GRID, (b.grid_off, b.grid_len))
                mid = read(MID, (b.mid_off, b.mid_len))
                _check_grid(grid, b)
                if not _check_mid(mid, grid, b, _mid_counts(entry, b, last)):
                    raise ShardError("grid observations cannot be decoded")
        return encoded
    except CHECK_ERRORS as exc:
        raise ShardError(f"048-R15: {entry.key}: {exc}") from exc


def _stamp(path):
    try:
        s = path.stat()
    except FileNotFoundError:
        return None
    except OSError as e:
        return str(e)
    return [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_dev, s.st_ino]


def _scan_file(path, entry, entries, fingerprint, cache, unindexed):
    if unindexed:
        _check_unindexed(path)
    if cache is not None:
        try:
            value = json.loads(cache.read_bytes())
            if value["fingerprint"] == fingerprint and FileEntry.from_json(value["entry"]) == entry:
                return
        except (OSError, ValueError, TypeError, LookupError):
            pass
    if entries is not None:
        if path.name == META:
            _check_meta(path, entries)
        elif path.name != INDEX:
            _check_data(path, entries)
    if cache is not None:
        write_atomic(cache, json.dumps({"fingerprint": fingerprint, "entry": entry.to_json()}, separators=(",", ":")).encode())


def _collect(pool, pending, errors):
    results = {}
    try:
        for future in as_completed(pending):
            p = pending[future]
            try:
                results[p] = future.result()
            except CHECK_ERRORS as exc:
                errors[p] = f"{type(exc).__name__}: {exc}"
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    return results


def verified_files(root: Path, rels, jobs: int, work: Path | None = None) -> dict[str, FileEntry]:
    root = root.resolve()
    rels = set(map(Path, rels))
    folders = {p.parent for p in rels if p.name in (INDEX, GRID, MID, CMD, EVENT, TEACHER, RECORD)}
    files = {d: bundle_files(root / d) for d in folders}
    rels = {p for p in rels if not (p.parent in folders and p.name in BUNDLE_FILES and p.name not in files[p.parent])}
    rels.update(d / name for d in folders for name in files[d])
    stamps = {p: _stamp(root / p) for p in rels}
    if work is not None:
        work = work.resolve()
        work.mkdir(parents=True, exist_ok=True)
        verifier = Path(__file__)
        sources = [verifier, verifier.with_name("__init__.py"), verifier.with_name("feed.py"), Path(cpp.__file__), Path(label.__file__), Path(decisions.__file__)]
        version = [hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]
        if folders:
            version.append(_stamp(cpp.lib_path()))
    errors, layout = {}, {}
    for d in sorted(folders):
        try:
            layout[d] = _check_index(root / d)
        except CHECK_ERRORS as exc:
            errors[d / INDEX] = f"{type(exc).__name__}: {exc}"
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        hashes = _collect(pool, {pool.submit(sha256_file, root / p): p for p in sorted(rels) if p not in errors}, errors)
        pending = {}
        for p, entry in sorted(hashes.items()):
            shard_file = p.parent in folders and p.name in files[p.parent]
            entries = layout.get(p.parent) if shard_file else None
            unindexed = shard_file and p.parent not in layout
            cache, fingerprint = None, None
            if work is not None:
                cache = work / (hashlib.sha256(os.fsencode(root / p)).hexdigest() + ".json")
                deps = [p, p.with_name(INDEX)] if shard_file else [p]
                if shard_file and p.name == MID:
                    deps.extend(p.with_name(n) for n in (GRID, META))
                fingerprint = [version, [hashes[d].to_json() if d in hashes else None for d in deps]]
            pending[pool.submit(_scan_file, root / p, entry, entries, fingerprint, cache, unindexed)] = p
        _collect(pool, pending, errors)
    for p, stamp in stamps.items():
        if _stamp(root / p) != stamp:
            errors[p] = "file changed during verification"
    if errors:
        details = "\n".join(f"{root / p}: {err}" for p, err in sorted(errors.items()))
        raise ShardError(f"040-R17: verification failed\n{details}")
    return {p.as_posix(): entry for p, entry in hashes.items()}
