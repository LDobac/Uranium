import shutil
from dataclasses import dataclass
from pathlib import Path

from uranium.storage.config import StorageConfig, elog

WARN_USAGE = 0.80


@dataclass(frozen=True)
class DiskSpace:
    total: int
    available: int
    used: int

    def usage(self) -> float:
        d = self.used + self.available
        return 0.0 if d == 0 else self.used / d


def space(path: Path) -> DiskSpace:
    u = shutil.disk_usage(path)
    return DiskSpace(u.total, u.free, u.used)


@dataclass(frozen=True)
class DiskCheck:
    state: str
    space: DiskSpace | None = None
    error: str | None = None


def warn_disks(tag: str, paths: list[tuple[str, Path]]) -> list[DiskCheck]:
    out = []
    for name, p in paths:
        try:
            s = space(p)
        except OSError as e:
            elog(f"[{tag}] WARNING: could not read the disk usage of the {name} ({p}): {e} (061-R8). Training goes on.")
            out.append(DiskCheck("unknown", error=str(e)))
            continue
        if s.usage() >= WARN_USAGE:
            elog(
                f"[{tag}] WARNING: the disk of the {name} ({p}) is {s.usage() * 100:.1f}% full ({s.available >> 30} GB free of {s.total >> 30} GB; 061-R8 warns at {WARN_USAGE * 100:.0f}%). Training goes on."
            )
            out.append(DiskCheck("warn", s))
        else:
            out.append(DiskCheck("ok", s))
    return out


def warn_storage(tag: str, cfg: StorageConfig) -> list[DiskCheck]:
    paths = [("shared drive", cfg.shared)]
    if not cfg.shared_local and cfg.cache.exists():
        paths.append(("local cache", cfg.cache))
    return warn_disks(tag, paths)
