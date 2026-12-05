import os
import signal
import threading

from uranium.storage.config import elog

STOP_CLEAN = 1


class Interrupted(Exception):
    pass


class StopState:
    def __init__(self):
        self.count = 0
        self.lock = threading.Lock()
        self.event = threading.Event()

    def press(self) -> int:
        with self.lock:
            n = self.count
            self.count += 1
        self.event.set()
        return n

    def stopping(self) -> bool:
        return self.count >= STOP_CLEAN


_state: StopState | None = None


def _accept_ctrl_c() -> None:
    import sys

    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)


def install_stop_handler(tag: str) -> StopState:
    global _state
    _accept_ctrl_c()
    s = StopState()
    _state = s

    def on_int(signum, frame):
        if s.press() >= STOP_CLEAN:
            elog(f"[{tag}] second Ctrl+C: exiting without saving (042-R10)")
            os._exit(130)
        elog(f"[{tag}] Ctrl+C: stopping cleanly (checkpoint, push, release; 042-R10)")

    signal.signal(signal.SIGINT, on_int)
    return s


def install_drain_handler(tag: str) -> StopState:
    global _state
    _accept_ctrl_c()
    s = StopState()
    _state = s

    def on_int(signum, frame):
        n = s.press()
        if n == 0:
            elog(f"[{tag}] Ctrl+C: finishing the games in flight, then stopping (Ctrl+C again: stop them now; 020-R15)")
        elif n == 1:
            elog(f"[{tag}] second Ctrl+C: stopping the games in flight now, they are played again later (020-R15)")
        else:
            elog(f"[{tag}] third Ctrl+C: exiting at once")
            os._exit(130)

    signal.signal(signal.SIGINT, on_int)
    return s


def stop_state() -> StopState | None:
    return _state


def stop_requested() -> bool:
    return _state is not None and _state.stopping()
