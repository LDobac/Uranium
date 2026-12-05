import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path


CREATE_SUSPENDED = 0x00000004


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
        self.jobs: dict[int, int] = {}
        self.lock = threading.Lock()
        self._k32 = None

    def _kernel32(self):
        if self._k32 is None:
            import ctypes
            from ctypes import wintypes

            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.CreateJobObjectW.restype = wintypes.HANDLE
            k.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            k.CloseHandle.argtypes = [wintypes.HANDLE]
            k.OpenProcess.restype = wintypes.HANDLE
            k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            self._k32 = k
        return self._k32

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
        import ctypes

        k = self._kernel32()

        class BasicLimit(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", ctypes.c_uint32),
                        ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32), ("SchedulingClass", ctypes.c_uint32)]

        class IoCounters(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class ExtendedLimit(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BasicLimit), ("IoInfo", IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        job = k.CreateJobObjectW(None, None)
        if not job:
            raise PlatformError(f"CreateJobObjectW failed ({ctypes.get_last_error()})")
        info = ExtendedLimit()
        info.BasicLimitInformation.LimitFlags = 0x2000
        if not k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            err = ctypes.get_last_error()
            k.CloseHandle(job)
            raise PlatformError(f"SetInformationJobObject failed ({err})")
        try:
            p = subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW | CREATE_SUSPENDED)
        except OSError:
            k.CloseHandle(job)
            raise
        if not k.AssignProcessToJobObject(job, int(p._handle)):
            err = ctypes.get_last_error()
            p.kill()
            p.wait()
            k.CloseHandle(job)
            raise PlatformError(f"AssignProcessToJobObject failed ({err})")
        try:
            _resume(p.pid)
        except PlatformError:
            k.TerminateJobObject(job, 1)
            k.CloseHandle(job)
            p.wait()
            raise
        with self.lock:
            self.jobs[p.pid] = job
        return p

    def _take_job(self, p: subprocess.Popen):
        with self.lock:
            return self.jobs.pop(p.pid, None)

    def kill_tree(self, p: subprocess.Popen) -> None:
        job = self._take_job(p)
        if job:
            k = self._kernel32()
            k.TerminateJobObject(job, 1)
            k.CloseHandle(job)
        else:
            p.kill()
        p.wait()

    def reap(self, p: subprocess.Popen) -> None:
        p.wait()
        job = self._take_job(p)
        if job:
            self._kernel32().CloseHandle(job)


def _resume(pid: int) -> None:
    import ctypes
    from ctypes import wintypes

    ntdll = ctypes.WinDLL("ntdll")
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    h = k.OpenProcess(0x0800, False, pid)
    if not h:
        raise PlatformError(f"OpenProcess({pid}) failed ({ctypes.get_last_error()})")
    try:
        if ntdll.NtResumeProcess(h) != 0:
            raise PlatformError(f"NtResumeProcess({pid}) failed")
    finally:
        k.CloseHandle(h)


def native(port_base: int, max_games: int):
    if sys.platform == "win32":
        return WindowsPlatform(port_base, max_games)
    return UnixPlatform()
