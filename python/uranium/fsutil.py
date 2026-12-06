import os
import sys
import time
import uuid
from pathlib import Path


def fsync_dir(d: Path) -> None:
    if sys.platform == "win32":
        return
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


STALE_PART_SECONDS = 3600.0


def remove_stale_parts(path: Path, now: float | None = None) -> None:
    path = Path(path)
    now = time.time() if now is None else now
    try:
        for p in path.parent.glob(f"{glob_escape(path.name)}.*.part"):
            try:
                if now - p.stat().st_mtime > STALE_PART_SECONDS:
                    p.unlink(missing_ok=True)
            except OSError:
                pass
    except OSError:
        pass


def glob_escape(name: str) -> str:
    return "".join(f"[{c}]" if c in "*?[" else c for c in name)


def write_durable(path: Path, data: bytes) -> None:
    path = Path(path)
    remove_stale_parts(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.part")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    fsync_dir(path.parent)
