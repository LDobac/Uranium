import hashlib
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from uranium import cpp, label
from uranium.storage.manifest import FileEntry, sha256_file, write_atomic

from . import (
    BUNDLE_STEPS, CMD, DATA_FILES, EVENT, GRID, GRID_FRAMES, INDEX, META, MID,
    ShardError, last_stored_frame, parse_obs_stream, read_index,
)

BUNDLE_FILES = (INDEX, *DATA_FILES)
CHECK_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, struct.error)


def _check_index(folder):
    entries, valid = read_index(folder)
    if not valid or valid != (folder / INDEX).stat().st_size:
        raise ShardError("incomplete index or bad record checksum")
    if len({e.key for e in entries}) != len(entries):
        raise ShardError("duplicate completed perspective")
    for e in entries:
        expected = range(0, e.n_steps, BUNDLE_STEPS)
        if len(e.bundles) != len(expected) or any(
            (b.first_step, b.n_steps) != (i, min(BUNDLE_STEPS, e.n_steps - i)) for b, i in zip(e.bundles, expected)
        ):
            raise ShardError(f"{e.key}: invalid bundle step ranges")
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


def _check_meta(path, entries):
    from .feed import game_info_msg

    rows = {e.meta for e in entries}
    if len(rows) != len(entries):
        raise ShardError("duplicate indexed metadata row")
    end = max((off + size for off, size in rows), default=0)
    with path.open("rb") as f:
        off = 0
        for line in f:
            m = _meta(line)
            last_stored_frame(m)
            if "game_info" in m:
                game_info_msg(m)
            rows.discard((off, len(line)))
            off += len(line)
        if rows or off != end:
            raise ShardError("metadata row ranges or file length differ from index")


def _check_cmd(blob):
    cols = cpp.shard_unpack(blob)
    cmds = label.Commands.from_columns(cols)
    raw_len = np.frombuffer(cols["c.raw_len"], "<u2")
    if raw_len.size != cmds.n or raw_len.sum(dtype=np.int64) != len(cols["c.raw"]):
        raise ShardError("raw command lengths differ from command rows")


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
    try:
        views = cpp.shard_decode_both(grid, mid)
    except cpp.NativeError:
        try:
            cpp.shard_decode_both(grid, None)
        except cpp.NativeError:
            cpp.shard_unpack(mid)
            raise ShardError("grid dependency cannot be decoded") from None
        raise
    _check_frames(views, 1 + GRID_FRAMES * bundle.first_step, 2, counts)


def _blocks(path, entries):
    name = path.name
    if name == CMD or name == EVENT:
        for e in entries:
            yield (e.cmd if name == CMD else e.event), (_check_cmd if name == CMD else _check_event), ()
        return
    if name == GRID:
        for e in entries:
            for b in e.bundles:
                yield (b.grid_off, b.grid_len), _check_grid, (b,)
        return
    with (path.parent / GRID).open("rb") as grid:
        for e in entries:
            last = _last_frame(path, e)
            for i, b in enumerate(e.bundles):
                count = b.n_steps * (GRID_FRAMES // 2)
                counts = (count,)
                if i == len(e.bundles) - 1:
                    counts = range(count - 2, count + 1)
                    if last is not None:
                        first = 1 + GRID_FRAMES * b.first_step
                        actual = 1 + (last - first) // 2
                        counts = (actual,) if last % 2 == 1 and actual in counts else ()
                g = _read(grid, b.grid_off, b.grid_len)
                yield (b.mid_off, b.mid_len), _check_mid, (g, b, counts)


def _last_frame(path, e):
    try:
        with (path.parent / META).open("rb") as meta:
            return last_stored_frame(_meta(_read(meta, *e.meta)))
    except CHECK_ERRORS:
        return None


def _check_grid(blob, b):
    _check_frames(cpp.shard_decode_both(blob, None), 1 + GRID_FRAMES * b.first_step, GRID_FRAMES, (b.n_steps,))


def _check_data(path, entries):
    end = 0
    with path.open("rb") as f:
        for (offset, size), verify, args in _blocks(path, entries):
            if offset != end or size <= 0:
                raise ShardError(f"invalid indexed block at {offset}, expected {end}")
            verify(_read(f, offset, size), *args)
            end += size
        if os.fstat(f.fileno()).st_size != end:
            raise ShardError(f"file length differs from indexed length {end}")


def _stamp(path):
    try:
        s = path.stat()
    except FileNotFoundError:
        return None
    except OSError as e:
        return str(e)
    return [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_dev, s.st_ino]


def _scan_file(path, entries, stamp, cache):
    if cache is not None:
        try:
            value = json.loads(cache.read_bytes())
            if value["stamp"] == stamp:
                return FileEntry.from_json(value["entry"])
        except (OSError, ValueError, TypeError, KeyError):
            pass
    if entries is not None:
        if path.name == META:
            _check_meta(path, entries)
        elif path.name != INDEX:
            _check_data(path, entries)
    entry = sha256_file(path)
    if cache is not None:
        write_atomic(cache, json.dumps({"stamp": stamp, "entry": entry.to_json()}, separators=(",", ":")).encode())
    return entry


def verified_files(root: Path, rels, jobs: int, work: Path | None = None) -> dict[str, FileEntry]:
    root = root.resolve()
    rels = set(map(Path, rels))
    folders = {p.parent for p in rels if p.name in (INDEX, GRID, MID, CMD, EVENT)}
    rels.update(d / name for d in folders for name in BUNDLE_FILES)
    stamps = {p: _stamp(root / p) for p in rels}
    if work is not None:
        work = work.resolve()
        work.mkdir(parents=True, exist_ok=True)
        verifier = Path(__file__)
        sources = [verifier, verifier.with_name("__init__.py"), verifier.with_name("feed.py"), Path(cpp.__file__), Path(label.__file__)]
        version = [hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]
        if folders:
            version.append(_stamp(cpp.lib_path()))
    errors, layout = {}, {}
    for d in sorted(folders):
        try:
            layout[d] = _check_index(root / d)
        except CHECK_ERRORS as e:
            errors[d / INDEX] = str(e)
    result = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {}
        for p in sorted(rels):
            if stamps[p] is None or isinstance(stamps[p], str):
                errors.setdefault(p, stamps[p] or "missing file")
                continue
            shard_file = p.parent in folders and p.name in BUNDLE_FILES
            if shard_file and p.parent not in layout:
                continue
            entries = layout[p.parent] if shard_file else None
            cache, stamp = None, None
            if work is not None:
                cache = work / (hashlib.sha256(os.fsencode(root / p)).hexdigest() + ".json")
                deps = [p, p.with_name(INDEX)] if shard_file else [p]
                if shard_file and p.name == MID:
                    deps.extend(p.with_name(n) for n in (GRID, META))
                stamp = [version, [stamps[d] for d in deps]]
            pending[pool.submit(_scan_file, root / p, entries, stamp, cache)] = p
        try:
            for future in as_completed(pending):
                p = pending[future]
                try:
                    result[p.as_posix()] = future.result()
                except CHECK_ERRORS as e:
                    errors[p] = str(e)
        except KeyboardInterrupt:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    for p, stamp in stamps.items():
        if _stamp(root / p) != stamp:
            errors[p] = "file changed during verification"
    if errors:
        details = "\n".join(f"{root / p}: {err}" for p, err in sorted(errors.items()))
        raise ShardError(f"040-R17: verification failed\n{details}")
    return result
