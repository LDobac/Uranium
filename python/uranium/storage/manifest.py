import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from uranium.fsutil import write_durable
from uranium.storage import share_io, stop
from uranium.storage.config import StorageConfig, elog

MANIFEST_FILE = "manifest.json"
CHUNK = 1 << 20


class ManifestMismatch(ValueError):
    pass


@dataclass(frozen=True)
class FileEntry:
    sha256: str
    bytes: int

    def to_json(self) -> dict:
        return {"sha256": self.sha256, "bytes": self.bytes}

    @classmethod
    def from_json(cls, v) -> "FileEntry":
        if not isinstance(v, dict):
            raise ValueError("manifest entry is not an object")
        sha, n = v.get("sha256"), v.get("bytes")
        if not isinstance(sha, str) or not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError(f"bad manifest entry {v!r}")
        return cls(sha, n)


def sha256_file(path: Path) -> FileEntry:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
            n += len(b)
    return FileEntry(h.hexdigest(), n)


def write_atomic(path: Path, data: bytes) -> None:
    share_io.retry_denied(write_durable, Path(path), data)


def _walk(root: Path, d: Path, out: list[str]) -> None:
    with os.scandir(d) as it:
        entries = list(it)
    for e in entries:
        if e.name.endswith((".part", ".tmp")):
            continue
        p = Path(e.path)
        if e.is_dir(follow_symlinks=False):
            _walk(root, p, out)
        else:
            rel = p.relative_to(root).as_posix()
            if rel != MANIFEST_FILE:
                out.append(rel)


def manifest_paths(root: Path) -> list[str]:
    rels: list[str] = []
    _walk(root, root, rels)
    return sorted(rels)


def _pretty(v) -> bytes:
    return json.dumps(v, indent=2, ensure_ascii=False).encode("utf-8")


def _compact(v) -> bytes:
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


@dataclass
class Manifest:
    files: dict[str, FileEntry]

    def to_json(self) -> dict:
        return {"files": {k: self.files[k].to_json() for k in sorted(self.files, key=lambda s: s.encode("utf-8"))}}

    def compact_bytes(self) -> bytes:
        return _compact(self.to_json())

    @classmethod
    def build(cls, d: Path) -> "Manifest":
        d = Path(d)
        return cls({r: sha256_file(d / r) for r in manifest_paths(d)})

    @classmethod
    def build_dataset(cls, d: Path, jobs: int, work: Path) -> "Manifest":
        from uranium.shard.verify import verified_files

        d = Path(d)
        if work.resolve().is_relative_to(d.resolve()):
            raise ValueError("--work must be outside the dataset")
        rels = manifest_paths(d)
        files = verified_files(d, rels, jobs, work)
        if manifest_paths(d) != rels:
            raise ManifestMismatch("dataset file list changed during verification (040-R17)")
        return cls(files)

    @classmethod
    def read(cls, d: Path) -> "Manifest":
        p = Path(d) / MANIFEST_FILE
        try:
            v = json.loads(p.read_bytes())
        except OSError as e:
            raise OSError(f"reading {p}: {e}") from e
        if not isinstance(v, dict) or not isinstance(v.get("files"), dict):
            raise ValueError(f"{p}: not a manifest")
        return cls({k: FileEntry.from_json(e) for k, e in v["files"].items()})

    def write(self, d: Path) -> None:
        write_atomic(Path(d) / MANIFEST_FILE, _pretty(self.to_json()))

    def verify(self, d: Path, jobs: int = 1) -> None:
        d = Path(d)

        def check(item):
            rel, want = item
            if sha256_file(d / rel) != want:
                raise ManifestMismatch(f"{d / rel} does not match its manifest (061-R7)")

        if jobs == 1:
            for item in self.files.items():
                check(item)
        else:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                for _ in pool.map(check, self.files.items()):
                    pass

    def verify_on_server(self, d: Path) -> None:
        d = Path(d)
        for rel, want in self.files.items():
            p = d / rel
            share_io.sync_file(p)
            h = hashlib.sha256()
            n = share_io.read_uncached_with(p, h.update)
            if FileEntry(h.hexdigest(), n) != want:
                raise ManifestMismatch(f"{p} on the share does not match its manifest (061-R4)")


def verify_dir(d: Path, jobs: int = 1) -> Manifest:
    m = Manifest.read(d)
    m.verify(d, jobs)
    return m


def pull_tree(src: Path, dst: Path) -> Manifest:
    src, dst = Path(src), Path(dst)
    m = Manifest.read(src)
    n = len(m.files)
    for i, (rel, want) in enumerate(m.files.items()):
        if stop.stop_requested():
            raise stop.Interrupted(f"Ctrl+C: pull of {src} stopped after {i}/{n} files; it resumes there next time (061-R11-2)")
        to = dst / rel
        if to.is_file():
            try:
                if sha256_file(to) == want:
                    elog(f"[pull] {i + 1}/{n} {src / rel} ok ({want.bytes} B, cached)")
                    continue
            except OSError:
                pass
        elog(f"[pull] {i + 1}/{n} {src / rel} copying ({want.bytes} B)")
        to.parent.mkdir(parents=True, exist_ok=True)
        part = to.with_name(to.name + ".part")
        shutil.copyfile(src / rel, part)
        if sha256_file(part) != want:
            share_io.unlink(part, missing_ok=True)
            raise ManifestMismatch(f"{src / rel} does not match its manifest (061-R7)")
        share_io.replace(part, to)
    m.write(dst)
    return m


def open_dataset(cfg: StorageConfig, rel: Path) -> Path:
    src = cfg.shared / "datasets" / rel
    if cfg.shared_local:
        m = Manifest.read(src)
        n = len(m.files)
        for i, (r, want) in enumerate(m.files.items()):
            if stop.stop_requested():
                raise stop.Interrupted(f"Ctrl+C: verification of {src} stopped after {i}/{n} files")
            elog(f"[verify] {i + 1}/{n} {src / r} ({want.bytes} B)")
            if sha256_file(src / r) != want:
                raise ManifestMismatch(f"{src / r} does not match its manifest (061-R7)")
        return src
    dst = cfg.cache / "datasets" / rel
    pull_tree(src, dst)
    return dst


def copy_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    with os.scandir(src) as it:
        entries = list(it)
    for e in entries:
        to = dst / e.name
        if e.is_dir():
            copy_tree(Path(e.path), to)
        else:
            shutil.copyfile(e.path, to)


def dataset_dirs(datasets: list[Path], shards: list[Path], cfg: StorageConfig | None = None) -> list[Path]:
    if not datasets and not shards:
        raise ValueError("pass --dataset or --shards")
    dirs: list[Path] = []
    if datasets:
        cfg = cfg or StorageConfig.from_env()
        for d in sorted(set(map(Path, datasets))):
            dirs.append(open_dataset(cfg, d))
    dirs.extend(map(Path, shards))
    return dirs
