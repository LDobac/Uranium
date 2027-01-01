import os
import pickle
import queue
import signal
import subprocess
import sys
import threading
from pathlib import Path

from uranium.agent.sessionlog import SessionLog

FINISH_S = 8.0
QUEUE_BYTES = 256 << 20
GROUP = 256
START, FRAMES, FINISH = 0, 1, 2


class Tracked:
    def __init__(self, game_id: int, slot: int, me: int, info: bytes, metrics: bool):
        self.log = SessionLog(game_id, slot, me)
        self.metrics = None
        if metrics:
            from uranium import maps
            from uranium.measure.session import SessionMetrics

            try:
                pre = maps.for_session(info).pre
            except Exception:
                pre = None
            self.metrics = SessionMetrics.for_game(info, pre)

    def step(self, msg: bytes, act: bytes | None) -> None:
        self.log.frame(msg)
        if act is not None:
            self.log.acted(act)
        if self.metrics is not None:
            self.metrics.step(msg)

    def finish(self, final: bytes | None) -> tuple[dict, list[str], dict | None]:
        self.log.finish(final)
        return self.log.record(), self.log.lines, None if self.metrics is None else self.metrics.record(final)


def failure(why: str, metrics: bool) -> tuple[dict, list[str], dict | None]:
    return {"session_log_error": why}, [], {"metrics_error": why} if metrics else None


def work(inp, out) -> None:
    live: dict[int, Tracked] = {}
    bad: dict[int, tuple[str, bool]] = {}

    def drop(session: int, e: Exception, metrics: bool) -> None:
        live.pop(session, None)
        bad[session] = (f"{type(e).__name__}: {e}", metrics)

    while True:
        try:
            kind, data = pickle.load(inp)
        except EOFError:
            return
        if kind == START:
            session, *args = data
            bad.pop(session, None)
            try:
                live[session] = Tracked(*args)
            except Exception as e:
                drop(session, e, args[-1])
        elif kind == FRAMES:
            for session, msg, act in data:
                t = live.get(session)
                if t is None:
                    continue
                try:
                    t.step(msg, act)
                except Exception as e:
                    drop(session, e, t.metrics is not None)
        else:
            session, final = data
            t = live.pop(session, None)
            got = None
            if t is not None:
                try:
                    got = t.finish(final)
                except Exception as e:
                    drop(session, e, t.metrics is not None)
            pickle.dump(got or failure(*bad.pop(session, ("session not started", False))), out, pickle.HIGHEST_PROTOCOL)
            out.flush()


def _size(item) -> int:
    return sum(len(msg) for _, msg, _ in item[1]) if item[0] == FRAMES else 0


def _feed(q: queue.SimpleQueue, pipe, fed: list[int]) -> None:
    try:
        while (item := q.get()) is not None:
            pickle.dump(item, pipe, pickle.HIGHEST_PROTOCOL)
            fed[0] += _size(item)
            if q.empty():
                pipe.flush()
    except (OSError, ValueError):
        pass
    try:
        pipe.close()
    except OSError:
        pass


def _collect(pipe, q: queue.SimpleQueue) -> None:
    try:
        while True:
            q.put(pickle.load(pipe))
    except (EOFError, OSError, ValueError, pickle.UnpicklingError):
        q.put(None)
    pipe.close()


class Recorder:
    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.out: queue.SimpleQueue | None = None
        self.back: queue.SimpleQueue | None = None
        self.sessions: dict[int, bool] = {}
        self.lost: dict[int, tuple[str, bool]] = {}
        self.fed = [0]
        self.put = 0
        self.held: list[tuple[int, bytes, bytes | None]] = []

    def _spawn(self) -> None:
        root = str(Path(__file__).resolve().parents[2])
        path = os.environ.get("PYTHONPATH")
        env = {**os.environ, "PYTHONPATH": root if not path else root + os.pathsep + path}
        self.proc = subprocess.Popen([sys.executable, "-m", "uranium.agent.recorder"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.out, self.back = queue.SimpleQueue(), queue.SimpleQueue()
        self.fed, self.put, self.held = [0], 0, []
        threading.Thread(target=_feed, args=(self.out, self.proc.stdin, self.fed), daemon=True).start()
        threading.Thread(target=_collect, args=(self.proc.stdout, self.back), daemon=True).start()

    def start(self, session: int, game_id: int, slot: int, me: int, info: bytes, metrics: bool) -> None:
        self.lost.pop(session, None)
        if self.proc is not None and self.proc.poll() is not None:
            self._drop("session recorder stopped")
        if self.proc is None:
            try:
                self._spawn()
            except OSError as e:
                print(f"[agent] WARNING: session recorder did not start ({e}); session records miss counts and metrics", file=sys.stderr, flush=True)
                self.proc = None
                self.lost[session] = ("session recorder did not start", metrics)
                return
        self._flush()
        self.sessions[session] = metrics
        self.out.put((START, (session, game_id, slot, me, info, metrics)))

    def frames(self, rows: list[tuple[int, bytes, bytes | None]]) -> None:
        rows = [r for r in rows if r[0] in self.sessions]
        if not rows:
            return
        if self.proc.poll() is not None:
            return self._drop("session recorder stopped")
        self.held += rows
        self.put += _size((FRAMES, rows))
        if self.put - self.fed[0] > QUEUE_BYTES:
            return self._drop("session recorder too slow")
        if len(self.held) >= GROUP:
            self._flush()

    def _flush(self) -> None:
        if self.held:
            self.out.put((FRAMES, self.held))
            self.held = []

    def _drop(self, why: str) -> None:
        print(f"[agent] WARNING: {why}; records of {len(self.sessions)} live sessions miss counts and metrics", file=sys.stderr, flush=True)
        self.lost.update({s: (why, m) for s, m in self.sessions.items()})
        self.close(kill=True)

    def finish(self, session: int, final: bytes | None) -> tuple[dict, list[str], dict | None]:
        if session not in self.sessions:
            return failure(*self.lost.pop(session, ("session recorder not running", False)))
        self._flush()
        self.out.put((FINISH, (session, final)))
        try:
            got = self.back.get(timeout=FINISH_S)
        except queue.Empty:
            got = None
        if got is None:
            self._drop("session recorder stopped")
            return failure(*self.lost.pop(session))
        del self.sessions[session]
        return got

    def close(self, kill: bool = False) -> None:
        proc, self.proc = self.proc, None
        self.sessions.clear()
        if proc is None:
            return
        self.out.put(None)
        if kill:
            proc.kill()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def __del__(self):
        if self.proc is not None:
            self.out.put(None)


def main() -> None:
    from uranium import env

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    env.load()
    work(sys.stdin.buffer, out)


if __name__ == "__main__":
    main()
