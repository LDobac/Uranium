import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path



class PlatformError(RuntimeError):
    pass


@dataclass
class LanSetup:
    env: tuple[dict, dict]
    sock: Path | None = None
    port: int | None = None


class PortPool:
    def __init__(self, base: int, pairs: int):
        pairs = max(1, pairs)
        if base < 1 or base + 2 * pairs > 65536:
            raise PlatformError(f"URANIUM_HOSTD_PORT_BASE {base} leaves no room for {pairs} port pairs")
        self.base = base
        self.taken = [False] * pairs
        self.lock = threading.Lock()

    def acquire(self, busy) -> int:
        with self.lock:
            for i, t in enumerate(self.taken):
                p = self.base + 2 * i
                if not t and not busy(p) and not busy(p + 1):
                    self.taken[i] = True
                    return p
        raise PlatformError(f"no free LAN port pair in {self.base}..{self.base + 2 * len(self.taken)}")

    def release(self, p: int) -> None:
        with self.lock:
            i = (p - self.base) // 2
            if 0 <= i < len(self.taken):
                self.taken[i] = False


def _wait_until(cond, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


class UnixPlatform:
    def __init__(self):
        base = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
        self.sock_dir = Path(base) / "uranium"
        self.sock_dir.mkdir(parents=True, exist_ok=True)

    def lan_setup(self, game_id: int) -> LanSetup:
        sock = self.sock_dir / f"h{os.getpid()}-{game_id}.sock"
        sock.unlink(missing_ok=True)
        env = {"OPENBW_LAN_MODE": "LOCAL", "OPENBW_LOCAL_PATH": str(sock)}
        return LanSetup((dict(env), dict(env)), sock=sock)

    def release(self, lan: LanSetup) -> None:
        if lan.sock is not None:
            lan.sock.unlink(missing_ok=True)

    def wait_first_ready(self, lan: LanSetup, timeout: float) -> bool:
        return lan.sock is None or _wait_until(lan.sock.exists, timeout)

    def spawn(self, args, cwd, env, stdout) -> subprocess.Popen:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        parent = os.getpid()

        def pre():
            if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
                raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG)")
            if os.getppid() != parent:
                os.kill(os.getpid(), signal.SIGKILL)

        return subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.STDOUT, process_group=0, preexec_fn=pre)

    def kill_tree(self, p: subprocess.Popen) -> None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()

    def reap(self, p: subprocess.Popen) -> None:
        p.wait()


class WindowsPlatform:
    def __init__(self, port_base: int, max_games: int):
        self.ports = PortPool(port_base, max_games)
        self.jobs: dict = {}
        self.lock = threading.Lock()

    @staticmethod
    def listening_ports() -> set[int]:
        from uranium.ladder.port import LISTEN_STATE, tcp_rows

        return {port for state, _addr, port, _pid in tcp_rows() if state == LISTEN_STATE}

    def lan_setup(self, game_id: int) -> LanSetup:
        listening = self.listening_ports()
        p = self.ports.acquire(lambda port: port in listening)

        def env(listen: int, connect: int) -> dict:
            return {"OPENBW_LAN_MODE": "TCP", "OPENBW_TCP_LISTEN_HOSTNAME": "127.0.0.1", "OPENBW_TCP_LISTEN_PORT": str(listen),
                    "OPENBW_TCP_CONNECT_HOSTNAME": "127.0.0.1", "OPENBW_TCP_CONNECT_PORT": str(connect)}

        return LanSetup((env(p, p + 1), env(p + 1, p)), port=p)

    def release(self, lan: LanSetup) -> None:
        if lan.port is not None:
            self.ports.release(lan.port)

    def wait_first_ready(self, lan: LanSetup, timeout: float) -> bool:
        return lan.port is None or _wait_until(lambda: lan.port in self.listening_ports(), timeout)

    def spawn(self, args, cwd, env, stdout) -> subprocess.Popen:
        from uranium import winjob

        p, job = winjob.spawn(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW)
        with self.lock:
            self.jobs[p.pid] = job
        return p

    def _take_job(self, p: subprocess.Popen):
        with self.lock:
            return self.jobs.pop(p.pid, None)

    def kill_tree(self, p: subprocess.Popen) -> None:
        job = self._take_job(p)
        try:
            if job:
                job.terminate()
            else:
                p.kill()
        except OSError:
            p.kill()
        finally:
            if job:
                job.close()
        p.wait()

    def reap(self, p: subprocess.Popen) -> None:
        p.wait()
        job = self._take_job(p)
        if job:
            job.close()


def native(port_base: int, max_games: int):
    if sys.platform == "win32":
        return WindowsPlatform(port_base, max_games)
    return UnixPlatform()
