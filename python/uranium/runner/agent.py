import os
import sys
import threading
import time
from pathlib import Path

from uranium.agent.policies import PolicySpec

DEFAULT_LISTEN = "127.0.0.1:7600"
SESSION_WAIT_S = 30.0
PROBE_GAME = -1


class OldServer(RuntimeError):
    pass


def listen_addr(environ=os.environ) -> str:
    return environ.get("URANIUM_AGENT_LISTEN", "").strip() or DEFAULT_LISTEN


def public_addr(listen: str, environ=os.environ) -> str:
    return environ.get("URANIUM_AGENT_PUBLIC_ADDR", "").strip() or listen


def wait_sessions(count, want: int) -> int:
    end = time.monotonic() + SESSION_WAIT_S
    while count(False) < want and time.monotonic() < end:
        time.sleep(0.05)
    return count(True)


def began(rec: dict) -> bool:
    return "start_error" not in rec and rec.get("reason") != "Rejected"


def wait_results(fetch, want: int) -> list[dict]:
    end = time.monotonic() + SESSION_WAIT_S
    while sum(map(began, fetch(False))) < want and time.monotonic() < end:
        time.sleep(0.05)
    return fetch(True)


class LocalAgent:
    remote = False

    def __init__(self, listen: str, results: Path, public: str | None = None, policies: dict | None = None):
        from uranium.agent import server as sv
        from uranium.agent.policies import Router, T0Policy

        self.server = sv.Server()
        bound = self.server.listen(listen)
        self.addr = public or bound
        self.router = Router(policies if policies is not None else {"t0": T0Policy()})
        self.serve = sv.Serve(self.server, self.router, results=str(results))
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while not self.stop.is_set():
            try:
                self.serve.step(200)
            except Exception as e:
                print(f"[run] agent loop error: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                time.sleep(0.2)

    def route(self, game_id: int, index: int, spec: PolicySpec) -> None:
        self.router.route(game_id, index, spec)

    def connected(self, game_id: int, want: int) -> int:
        return wait_sessions(lambda pop: self.router.sessions(game_id, pop), want)

    def results(self, game_id: int, want: int) -> list[dict]:
        from uranium.decisions import BLOB_KEY

        return [r for r in wait_results(lambda pop: self.router.results(game_id, pop), want) if BLOB_KEY in r]

    def close(self) -> None:
        self.stop.set()
        self.thread.join()
        self.serve.close()
        self.server.close()


class RemoteAgent:
    def __init__(self, addr: str, control: str):
        from uranium.agent.control import Client

        self.addr = addr
        self.client = Client(control)
        self.lock = threading.Lock()
        try:
            self.client.results(PROBE_GAME, pop=False)
        except RuntimeError as e:
            self.client.close()
            raise OldServer(f"inference server control {control} has no session results op (020-R11): {e}") from None

    def route(self, game_id: int, index: int, spec: PolicySpec) -> None:
        with self.lock:
            self.client.route(game_id, index, spec)

    def connected(self, game_id: int, want: int) -> int:
        def count(pop: bool) -> int:
            with self.lock:
                return self.client.sessions(game_id, pop)

        return wait_sessions(count, want)

    def results(self, game_id: int, want: int) -> list[dict]:
        def fetch(pop: bool) -> list[dict]:
            with self.lock:
                return self.client.results(game_id, pop)

        return wait_results(fetch, want)

    def close(self) -> None:
        self.client.close()
