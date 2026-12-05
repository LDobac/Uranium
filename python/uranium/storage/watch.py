from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Absent:
    pass


@dataclass(frozen=True)
class Fresh:
    value: Any


@dataclass(frozen=True)
class Expired:
    value: Any


@dataclass(frozen=True)
class Unknown:
    error: str


Watched = Absent | Fresh | Expired | Unknown


class ContentObserver:
    def __init__(self):
        self.seen: dict[str, tuple[Any, float, float]] = {}

    def watch(self, key: str, read, now: float, limit: float) -> Watched:
        if isinstance(read, BaseException):
            self.seen.pop(key, None)
            return Unknown(str(read))
        if read is None:
            self.seen.pop(key, None)
            return Absent()
        prev = self.seen.get(key)
        continued = prev is not None and prev[0] == read and now - prev[2] <= limit / 2
        first = prev[1] if continued else now
        self.seen[key] = (read, first, now)
        return Expired(read) if now - first >= limit else Fresh(read)

    def reset(self) -> None:
        self.seen.clear()


def attempt(f, *args):
    try:
        return f(*args)
    except (OSError, ValueError) as e:
        return e
