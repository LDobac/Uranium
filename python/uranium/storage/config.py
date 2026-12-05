import os
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path

FORBIDDEN = set('<>:"/\\|?*')


def elog(msg: str) -> None:
    try:
        sys.stderr.write(f"{msg}\n")
        sys.stderr.flush()
    except (OSError, ValueError):
        try:
            sys.stderr = open(os.devnull, "w")
        except OSError:
            pass


def now_secs() -> int:
    return int(time.time())


def check_name(name: str) -> None:
    if not name or name.startswith("."):
        raise ValueError(f"bad name {name!r}")
    if any(c in FORBIDDEN or ord(c) < 32 or 127 <= ord(c) < 160 for c in name):
        raise ValueError(f"name {name!r} has a character SMB/Windows forbid (061-R9)")


def _host_name() -> str:
    for k in ("URANIUM_HOST_NAME", "COMPUTERNAME", "HOSTNAME"):
        v = os.environ.get(k)
        if v:
            return v
    try:
        v = Path("/etc/hostname").read_text().strip()
        if v:
            return v
    except OSError:
        pass
    return socket.gethostname() or "host"


@dataclass
class StorageConfig:
    shared: Path
    cache: Path
    host: str
    shared_local: bool = False
    heartbeat_every: float = 60.0
    stale_after: float = 600.0
    keep_latest: int = 5

    def __post_init__(self):
        self.shared = Path(self.shared)
        self.cache = Path(self.cache)

    @classmethod
    def from_env(cls) -> "StorageConfig":
        def var(k):
            v = os.environ.get(k)
            return v if v else None

        shared = var("URANIUM_SHARED_DIR")
        if shared is None:
            raise RuntimeError("URANIUM_SHARED_DIR is not set (.env)")
        cache = var("URANIUM_CACHE_DIR")
        if cache is None:
            raise RuntimeError("URANIUM_CACHE_DIR is not set (.env)")
        return cls(Path(shared), Path(cache), _host_name(), shared_local=var("URANIUM_SHARED_LOCAL") == "1")


def share_subdir(cfg: StorageConfig, name: str) -> Path:
    d = cfg.shared / name
    try:
        d.mkdir()
    except FileExistsError:
        pass
    return d


def probe_share(cfg: StorageConfig) -> None:
    d = cfg.shared / "checkpoints"
    try:
        d.stat()
    except OSError as e:
        raise OSError(f"shared drive not reachable ({d}): {e}; on a new empty shared drive create the checkpoints folder first (061-R13)") from e
    if not d.is_dir():
        raise OSError(f"{d} is not a folder")
    with os.scandir(d) as it:
        next(it, None)
