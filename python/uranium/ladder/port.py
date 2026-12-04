import socket
import struct
import sys

PROCESS_IMAGE = "StarCraft.exe"
LISTEN_STATE = 2
LISTEN_HOSTS = ("127.0.0.1", "0.0.0.0")


def listen_ports(rows, pids) -> list[int]:
    out = set()
    for state, addr, port, pid in rows:
        if state == LISTEN_STATE and pid in pids and addr in LISTEN_HOSTS:
            out.add(port)
    return sorted(out)


def decode_tcp_row(state: int, local_addr: int, local_port: int, pid: int) -> tuple[str, int, int, int]:
    addr = socket.inet_ntoa(struct.pack("<I", local_addr))
    port = socket.ntohs(local_port & 0xFFFF)
    return state, addr, port, pid


def _process_pids(image: str) -> list[int]:
    import ctypes
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    snap = k32.CreateToolhelp32Snapshot(2, 0)
    if snap in (None, wintypes.HANDLE(-1).value):
        raise OSError(ctypes.get_last_error(), "CreateToolhelp32Snapshot failed")
    pids = []
    try:
        e = ProcessEntry()
        e.dwSize = ctypes.sizeof(ProcessEntry)
        ok = k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            if e.szExeFile.lower() == image.lower():
                pids.append(int(e.th32ProcessID))
            ok = k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        k32.CloseHandle(snap)
    return pids


def _tcp_rows() -> list[tuple[str, int, int, int]]:
    import ctypes
    from ctypes import wintypes

    iphlp = ctypes.WinDLL("iphlpapi")
    fn = iphlp.GetExtendedTcpTable
    fn.restype = wintypes.DWORD
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), wintypes.BOOL, wintypes.ULONG, ctypes.c_int, wintypes.ULONG]
    size = wintypes.DWORD(0)
    for _ in range(5):
        buf = ctypes.create_string_buffer(max(size.value, 4))
        rc = fn(buf, ctypes.byref(size), False, socket.AF_INET, 3, 0)
        if rc == 0:
            break
        if rc != 122:
            raise OSError(rc, "GetExtendedTcpTable failed")
    else:
        raise OSError(122, "GetExtendedTcpTable buffer kept growing")
    n = struct.unpack_from("<I", buf, 0)[0]
    rows = [struct.unpack_from("<6I", buf, 4 + 24 * i) for i in range(n)]
    return [decode_tcp_row(r[0], r[1], r[2], r[5]) for r in rows]


def candidates() -> list[int]:
    from uranium.ladder.api import LadderError

    if sys.platform != "win32":
        raise LadderError("port detection needs Windows (set URANIUM_SCR_API_PORT)")
    pids = _process_pids(PROCESS_IMAGE)
    if not pids:
        raise LadderError(f"{PROCESS_IMAGE} is not running (log in to SC:R first, or set URANIUM_SCR_API_PORT)")
    ports = listen_ports(_tcp_rows(), set(pids))
    if not ports:
        raise LadderError(f"{PROCESS_IMAGE} has no listening TCP port yet (is the client logged in?)")
    return ports
