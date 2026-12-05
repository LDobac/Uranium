import json
from dataclasses import dataclass
from pathlib import Path

from uranium.storage import share_io
from uranium.storage.config import StorageConfig, now_secs, share_subdir
from uranium.storage.manifest import write_atomic

YIELD_EXPIRY = 30 * 60.0


@dataclass(frozen=True)
class YieldRequest:
    host: str
    priority: int
    time: int

    def to_json(self) -> dict:
        return {"host": self.host, "priority": self.priority, "time": self.time}

    @classmethod
    def parse(cls, data: bytes) -> "YieldRequest":
        v = json.loads(data)
        if not isinstance(v, dict) or not isinstance(v.get("host"), str):
            raise ValueError(f"bad yield request {v!r}")
        p, t = v.get("priority"), v.get("time")
        if not isinstance(p, int) or isinstance(p, bool) or not isinstance(t, int) or isinstance(t, bool) or t < 0:
            raise ValueError(f"bad yield request {v!r}")
        return cls(v["host"], p, t)


def yield_path(cfg: StorageConfig, name: str) -> Path:
    return cfg.shared / "locks" / f"{name}.yield"


def read_yield(cfg: StorageConfig, name: str) -> YieldRequest | None:
    p = yield_path(cfg, name)
    try:
        data = p.read_bytes()
    except FileNotFoundError:
        return None
    try:
        return YieldRequest.parse(data)
    except ValueError as e:
        raise ValueError(f"parsing {p}: {e}") from e


def remove_yield_if(cfg: StorageConfig, name: str, seen: YieldRequest) -> bool:
    if read_yield(cfg, name) != seen:
        return False
    try:
        share_io.unlink(yield_path(cfg, name))
    except FileNotFoundError:
        return False
    return True


def yield_by_other(cfg: StorageConfig, name: str) -> YieldRequest | None:
    try:
        y = read_yield(cfg, name)
    except (OSError, ValueError):
        return None
    return y if y is not None and y.host != cfg.host else None


def request_yield(cfg: StorageConfig, name: str, priority: int) -> None:
    share_subdir(cfg, "locks")
    req = YieldRequest(cfg.host, priority, now_secs())
    write_atomic(yield_path(cfg, name), json.dumps(req.to_json(), indent=2, ensure_ascii=False).encode("utf-8"))


def clear_yield(cfg: StorageConfig, name: str) -> None:
    p = yield_path(cfg, name)
    try:
        data = p.read_bytes()
    except FileNotFoundError:
        return
    try:
        mine = YieldRequest.parse(data).host == cfg.host
    except ValueError:
        mine = False
    if mine:
        share_io.unlink(p, missing_ok=True)
