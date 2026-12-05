import os
import sys
import threading
import time
from pathlib import Path

from uranium.agent.policies import PolicySpec

DEFAULT_LISTEN = "127.0.0.1:7600"
SESSION_WAIT_S = 10.0


def listen_addr(environ=os.environ) -> str:
    return environ.get("URANIUM_AGENT_LISTEN", "").strip() or DEFAULT_LISTEN


def public_addr(listen: str, environ=os.environ) -> str:
    return environ.get("URANIUM_AGENT_PUBLIC_ADDR", "").strip() or listen


class LocalAgent:
    def __init__(self, listen: str, results: Path, public: str | None = None, policies: dict | None = None):
        from uranium.agent import server as sv
        from uranium.agent.policies import Router, T0Policy

        self.server = sv.Server()
        bound = self.server.listen(listen)
        self.addr = public or bound
        self.router = Router(policies if policies is not None else {"t0": T0Policy()})
        self.serve = sv.Serve(self.server, self.router, results=str(results))
        self.lock = threading.Condition()
        self.seen: dict[int, list[dict]] = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while not self.stop.is_set():
            try:
                results = self.serve.step(200)
            except Exception as e:
                print(f"[run] agent loop error: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                time.sleep(0.2)
                continue
            for r in results:
                rec = r.record()
                with self.lock:
                    self.seen.setdefault(r.game_id, []).append(rec)
                    self.lock.notify_all()

    def route(self, game_id: int, index: int, spec: PolicySpec) -> None:
        self.router.route(game_id, index, spec)

    def sessions(self, game_id: int, n: int) -> list[dict]:
        end = time.monotonic() + SESSION_WAIT_S
        with self.lock:
            while len(self.seen.get(game_id, [])) < n:
                left = end - time.monotonic()
                if left <= 0:
                    break
                self.lock.wait(left)
            return list(self.seen.pop(game_id, []))

    def close(self) -> None:
        self.stop.set()
        self.thread.join()
        self.server.close()


class RemoteAgent:
    def __init__(self, addr: str, control: str):
        from uranium.agent.control import Client

        self.addr = addr
        self.client = Client(control)
        self.lock = threading.Lock()

    def route(self, game_id: int, index: int, spec: PolicySpec) -> None:
        with self.lock:
            self.client.route(game_id, index, spec)

    def sessions(self, game_id: int, n: int) -> list[dict] | None:
        return None

    def close(self) -> None:
        self.client.close()
