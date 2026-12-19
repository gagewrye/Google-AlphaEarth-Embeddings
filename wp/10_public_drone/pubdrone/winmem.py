"""Memory of a process tree and of the machine, on Windows, through the Win32 API (no psutil in the env).

    tree_memory(pid) -> (working_set_bytes, private_bytes, n_processes) summed over pid and its descendants
    available_bytes() -> physical memory available to new allocations
    kill_tree(pid)

Working set counts shared pages (DLLs, mapped files) once per process, so its sum over a tree is an
upper bound; private bytes is the committed memory the tree owns.
"""
import ctypes
import ctypes.wintypes as wt
import subprocess

TH32CS_SNAPPROCESS = 0x2
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


class PROCESSENTRY32(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD),
                ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wt.DWORD),
                ("szExeFile", ctypes.c_char * 260)]


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_psapi = ctypes.WinDLL("psapi", use_last_error=True)
_k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
_k32.OpenProcess.restype = wt.HANDLE


def parents():
    """{pid: parent pid} of every running process."""
    snap = _k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    e = PROCESSENTRY32()
    e.dwSize = ctypes.sizeof(e)
    out = {}
    ok = _k32.Process32First(snap, ctypes.byref(e))
    while ok:
        out[e.th32ProcessID] = e.th32ParentProcessID
        ok = _k32.Process32Next(snap, ctypes.byref(e))
    _k32.CloseHandle(snap)
    return out


def descendants(pid):
    par = parents()
    tree, grew = {pid}, True
    while grew:
        new = {p for p, q in par.items() if q in tree and p not in tree and p != q}
        tree |= new
        grew = bool(new)
    return [p for p in tree if p in par]


def process_memory(pid):
    h = _k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return 0, 0
    c = PROCESS_MEMORY_COUNTERS_EX()
    c.cb = ctypes.sizeof(c)
    ok = _psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
    _k32.CloseHandle(h)
    return (c.WorkingSetSize, c.PrivateUsage) if ok else (0, 0)


def tree_memory(pid):
    ps = descendants(pid)
    m = [process_memory(p) for p in ps]
    return sum(x for x, _ in m), sum(y for _, y in m), len(ps)


def available_bytes():
    s = MEMORYSTATUSEX()
    s.dwLength = ctypes.sizeof(s)
    _k32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.ullAvailPhys


def kill_tree(pid):
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
