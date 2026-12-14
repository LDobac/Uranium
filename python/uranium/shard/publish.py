import hashlib
import json
import os
import shutil
from pathlib import Path

from uranium.storage import share_io
from uranium.storage.manifest import sha256_file

from . import INDEX, ShardError
from .verify import bundle_files, verified_files

CHUNK = 1 << 20
RETRIES = 3


def sha_from_server(p: Path) -> str:
    digest = hashlib.sha256()
    try:
        share_io.read_uncached_with(p, digest.update)
    except OSError as exc:
        if getattr(exc, "winerror", None) not in (1, 50, 87):
            raise
        share_io._warn_fallback(p)
        return sha256_file(p).sha256
    return digest.hexdigest()


def publish_file(src: Path, dst: Path, want: str) -> str:
    if dst.is_file() and sha_from_server(dst) == want:
        return want
    tmp = dst.with_name(dst.name + ".tmp")
    for _ in range(RETRIES):
        with open(src, "rb") as a, open(tmp, "wb") as b:
            shutil.copyfileobj(a, b, CHUNK)
            b.flush()
            os.fsync(b.fileno())
        if sha_from_server(tmp) == want:
            os.replace(tmp, dst)
            return want
        tmp.unlink(missing_ok=True)
    raise ShardError(f"040-R17: {dst} differs after {RETRIES} copies")


PUBLISH_RECORD = "publish.json"


def publish(local: Path, shared: Path, remove_local: bool = True, record: dict | None = None,
            work: Path | None = None, guard=None) -> dict[str, str]:
    files = bundle_files(local)
    verified = verified_files(local, files, 1, work)
    shared.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in files[1:]:
        out[name] = publish_file(local / name, shared / name, verified[name].sha256)
    if record is not None:
        (local / PUBLISH_RECORD).write_text(json.dumps(record, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        out[PUBLISH_RECORD] = publish_file(local / PUBLISH_RECORD, shared / PUBLISH_RECORD, sha256_file(local / PUBLISH_RECORD).sha256)
    if guard is not None and not guard():
        raise ShardError(f"{shared}: lock lost before the index was written; the folder stays unpublished (061-R5)")
    out[INDEX] = publish_file(local / INDEX, shared / INDEX, verified[INDEX].sha256)
    if remove_local:
        shutil.rmtree(local)
    return out
