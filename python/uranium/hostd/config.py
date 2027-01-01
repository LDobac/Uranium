import hashlib
import os
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LISTEN = "127.0.0.1:7700"
DEFAULT_PORT_BASE = 17_000
DEFAULT_DROP_TIMEOUT_MS = 600_000
CALIBRATION_FILE = "hostd_calibration.toml"


class ConfigError(RuntimeError):
    pass


def _var(environ, name: str) -> str | None:
    v = environ.get(name, "").strip()
    return v or None


def _int(environ, name: str, default: int) -> int:
    v = _var(environ, name)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        raise ConfigError(f"{name}={v!r} is not an integer") from None


def module_file() -> str:
    return "module.dll" if sys.platform == "win32" else "module.so"


def oss_module(bot_dir: Path) -> Path | None:
    f = bot_dir / module_file()
    return f if f.is_file() else None


def max_games(env_value: str | None, cache_dir: Path | None, cores: int, log=print) -> tuple[int, str]:
    if env_value is not None:
        try:
            n = int(env_value)
        except ValueError:
            n = 0
        if n > 0:
            log(f"[hostd] max concurrent games {n} (URANIUM_HOSTD_MAX_GAMES)")
            return n, "env"
    if cache_dir is not None:
        path = cache_dir / CALIBRATION_FILE
        if path.is_file():
            try:
                d = tomllib.loads(path.read_text(encoding="utf-8"))
                n = d.get("max_games")
                if isinstance(n, int) and not isinstance(n, bool) and n > 0:
                    log(f"[hostd] max concurrent games {n} (calibrated {d.get('measured_at', '?')})")
                    return n, "calibration"
            except (OSError, ValueError):
                pass
            log(f"[hostd] warning: ignoring malformed {path}")
    n = max(1, (cores - 1) // 2)
    log(f"[hostd] warning: max concurrent games {n} (uncalibrated default: no {CALIBRATION_FILE} in URANIUM_CACHE_DIR, 020-R10)")
    return n, "default"


@dataclass
class Config:
    listen: str
    bwapi_dir: Path
    bridge_lib: Path
    data_dir: Path
    maps_dir: Path
    max_games: int
    work_dir: Path
    oss_bots_dir: Path | None = None
    port_base: int = DEFAULT_PORT_BASE
    replay_dir: Path | None = None
    drop_timeout_ms: int = DEFAULT_DROP_TIMEOUT_MS

    @classmethod
    def from_env(cls, environ=os.environ, check: bool = True, log=print) -> "Config":
        def path(name: str) -> Path:
            v = _var(environ, name)
            if v is None:
                raise ConfigError(f"{name} is not set (.env, spec 020-R9)")
            return Path(v)

        cache = _var(environ, "URANIUM_CACHE_DIR")
        cfg = cls(
            listen=_var(environ, "URANIUM_HOSTD_LISTEN") or DEFAULT_LISTEN,
            bwapi_dir=path("URANIUM_BWAPI_DIR"),
            bridge_lib=path("URANIUM_BRIDGE_LIB"),
            data_dir=path("URANIUM_DATA_DIR"),
            maps_dir=path("URANIUM_MAPS_DIR"),
            max_games=max_games(_var(environ, "URANIUM_HOSTD_MAX_GAMES"), Path(cache) if cache else None, os.cpu_count() or 2, log)[0],
            work_dir=Path(_var(environ, "URANIUM_HOSTD_WORK_DIR") or Path(tempfile.gettempdir()) / "uranium-hostd"),
            oss_bots_dir=Path(v) if (v := _var(environ, "URANIUM_OSS_BOTS_DIR")) else None,
            port_base=_int(environ, "URANIUM_HOSTD_PORT_BASE", DEFAULT_PORT_BASE),
            replay_dir=Path(v) if (v := _var(environ, "URANIUM_HOSTD_REPLAY_DIR")) else None,
            drop_timeout_ms=_int(environ, "URANIUM_OPENBW_DROP_TIMEOUT_MS", DEFAULT_DROP_TIMEOUT_MS),
        )
        if check:
            for p, what in ((cfg.launcher(), "BWAPILauncher"), (cfg.bridge_lib, "bridge library"), (cfg.data_dir, "data dir"), (cfg.maps_dir, "maps dir")):
                if not p.exists():
                    raise ConfigError(f"{what} not found: {p}")
            cfg.work_dir.mkdir(parents=True, exist_ok=True)
        return cfg

    def launcher(self) -> Path:
        if sys.platform == "win32":
            return self.bwapi_dir / "bin" / "Release" / "BWAPILauncher.exe"
        return self.bwapi_dir / "bin" / "BWAPILauncher"

    def oss_bots(self) -> list[str]:
        if self.oss_bots_dir is None or not self.oss_bots_dir.is_dir():
            return []
        out = []
        for d in self.oss_bots_dir.iterdir():
            if oss_module(d) is None:
                continue
            name = d.name
            try:
                ver = (d / "VERSION").read_text(encoding="utf-8").strip()
            except OSError:
                ver = ""
            out.append(ver if ver.startswith(f"{name}@") else name)
        return sorted(out)

    def oss_bot_hashes(self) -> dict[str, str]:
        if self.oss_bots_dir is None or not self.oss_bots_dir.is_dir():
            return {}
        out = {}
        for d in sorted(self.oss_bots_dir.iterdir()):
            f = oss_module(d)
            if f is not None:
                try:
                    out[d.name] = hashlib.sha256(f.read_bytes()).hexdigest()
                except OSError:
                    continue
        return out

    def oss_bot_dir(self, name: str) -> Path | None:
        if self.oss_bots_dir is None:
            return None
        d = self.oss_bots_dir / name
        return d if oss_module(d) is not None else None
