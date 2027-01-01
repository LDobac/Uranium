"""OpenBW game host daemon (spec 020): `python -m uranium hostd serve`, settings from .env."""

import argparse
import os
import socket
import sys
import threading

from uranium.hostd import control, game
from uranium.hostd.config import Config, ConfigError
from uranium.hostd.control import CONTROL_VERSION, ControlError, GameSpec, Message
from uranium.hostd.platform import native

QUARANTINE_AFTER = 3


def log(msg: str) -> None:
    try:
        print(msg, file=sys.stderr, flush=True)
    except OSError:
        pass


class Host:
    def __init__(self, cfg: Config, platform, run_game=game.run):
        self.cfg = cfg
        self.platform = platform
        self.run_game = run_game
        self.lock = threading.Lock()
        self.running = 0
        self.games: set[int] = set()
        self.stop_requests: set[int] = set()
        self.aborts: dict[str, int] = {}

    def capabilities(self) -> dict:
        return {"os": "Windows" if sys.platform == "win32" else "Linux", "cores": os.cpu_count() or 1, "max_concurrent_games": self.cfg.max_games,
                "oss_bots": self.cfg.oss_bots(), "oss_bot_sha256": self.cfg.oss_bot_hashes(),
                "maps": [k for k, f in control.MAPS.items() if (self.cfg.maps_dir / f).is_file()]}

    def status(self) -> dict:
        with self.lock:
            return {"running": sorted(self.games), "quarantined": sorted(k for k, n in self.aborts.items() if n >= QUARANTINE_AFTER)}

    def try_start(self, spec: GameSpec) -> str | None:
        key = game.config_key(spec)
        with self.lock:
            if self.aborts.get(key, 0) >= QUARANTINE_AFTER:
                return f"configuration quarantined after {QUARANTINE_AFTER} aborts: {key}"
            if spec.game_id in self.games:
                return f"game {spec.game_id} already running"
            if self.running >= self.cfg.max_games:
                return "host at capacity"
            self.running += 1
            self.games.add(spec.game_id)
        return None

    def stop(self, game_id: int) -> None:
        with self.lock:
            if game_id in self.games:
                self.stop_requests.add(game_id)

    def finish(self, spec: GameSpec, outcome: str | None) -> None:
        key = game.config_key(spec)
        with self.lock:
            self.games.discard(spec.game_id)
            self.stop_requests.discard(spec.game_id)
            self.running -= 1
            if outcome == "Aborted":
                self.aborts[key] = self.aborts.get(key, 0) + 1
                if self.aborts[key] == QUARANTINE_AFTER:
                    log(f"[hostd] ALERT: quarantining configuration {key} after {QUARANTINE_AFTER} consecutive aborts")
            elif outcome is not None:
                self.aborts[key] = 0

    def play(self, spec: GameSpec) -> game.Result:
        gid = spec.game_id

        def stopped() -> bool:
            with self.lock:
                return gid in self.stop_requests

        try:
            r = self.run_game(self.cfg, self.platform, spec, stopped)
        except Exception as e:
            r = game.Result(gid, "Aborted", f"{type(e).__name__}: {e}")
        self.finish(spec, r.outcome)
        log(f"[hostd] game {gid}: {r.outcome} in {r.wall_s}s{' ' + r.reason if r.reason else ''}")
        return r


class Connection:
    def __init__(self, host: Host, sock: socket.socket):
        self.host = host
        self.sock = sock
        self.rfile = sock.makefile("rb")
        self.wlock = threading.Lock()
        self.owned: set[int] = set()

    def send(self, msg: Message) -> None:
        data = control.encode(msg)
        with self.wlock:
            self.sock.sendall(data)

    def serve(self) -> None:
        try:
            while True:
                if not self.handle(control.read_message(self.rfile.read)):
                    return
        except (EOFError, OSError, ControlError) as e:
            log(f"[hostd] connection closed: {e}")
        finally:
            for gid in list(self.owned):
                log(f"[hostd] stopping game {gid}: its controller is gone")
                self.host.stop(gid)
            try:
                self.sock.close()
            except OSError:
                pass

    def handle(self, m: Message) -> bool:
        h = self.host
        if m.kind == "hello":
            v = m.body.get("control_version")
            if v != CONTROL_VERSION:
                self.send(Message("rejected", {"reason": f"control version {v} != {CONTROL_VERSION}"}))
                return False
            self.send(Message("hello", {"control_version": CONTROL_VERSION, "host_name_hint": ""}))
        elif m.kind == "list_capabilities":
            self.send(Message("capabilities", h.capabilities()))
        elif m.kind == "status":
            self.send(Message("status", h.status()))
        elif m.kind == "stop_game":
            gid = m.body.get("game_id")
            if isinstance(gid, int):
                h.stop(gid)
        elif m.kind == "start_game":
            try:
                spec = GameSpec.from_json(m.body.get("spec"))
            except ControlError as e:
                self.send(Message("rejected", {"reason": f"bad game spec: {e}"}))
                return True
            why = h.try_start(spec)
            if why is not None:
                self.send(Message("rejected", {"reason": why, "game_id": spec.game_id}))
                return True
            self.owned.add(spec.game_id)
            try:
                self.send(Message("started", {"game_id": spec.game_id}))
                threading.Thread(target=self._game, args=(spec,), daemon=True).start()
            except BaseException:
                self.owned.discard(spec.game_id)
                h.finish(spec, None)
                raise
        else:
            self.send(Message("unsupported", {"what": m.kind}))
        return True

    def _game(self, spec: GameSpec) -> None:
        r = self.host.play(spec)
        self.owned.discard(spec.game_id)
        try:
            self.send(control.finished(r.game_id, r.outcome, r.exit_codes, r.wall_s, r.reason, r.replay))
        except OSError as e:
            log(f"[hostd] could not report game {r.game_id}: {e}")


def listen(addr: str) -> socket.socket:
    host, _, port = addr.rpartition(":")
    s = socket.create_server((host.strip("[]") or "0.0.0.0", int(port)), reuse_port=False)
    return s


def serve(cfg: Config, platform=None) -> None:
    host = Host(cfg, platform or native(cfg.port_base, cfg.max_games))
    srv = listen(cfg.listen)
    log(f"[hostd] listening on {cfg.listen} (max {cfg.max_games} games, oss bots {cfg.oss_bots()})")
    while True:
        sock, _ = srv.accept()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        threading.Thread(target=Connection(host, sock).serve, daemon=True).start()


def build(p: argparse.ArgumentParser) -> None:
    sub = p.add_subparsers(dest="hostd_cmd", required=True)
    q = sub.add_parser("serve", help="serve control connections (settings from .env, 020-R9)")
    q.set_defaults(hostd_fn=lambda a: serve(Config.from_env(log=log)))


def run(a) -> int:
    try:
        a.hostd_fn(a)
    except ConfigError as e:
        log(f"Error: {e}")
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("hostd", help="OpenBW game host daemon (020)", description=__doc__)
    build(p)
    p.set_defaults(fn=run)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m uranium hostd", description=__doc__)
    build(p)
    return run(p.parse_args(argv))
