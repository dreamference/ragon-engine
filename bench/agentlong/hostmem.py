"""The host's memory as the benches and the serving gate read it, on Linux and on Windows.

mem_now() -> {"mem_available_mb", "pressure", ...}: one sample.
  Linux:   MemAvailable (/proc/meminfo) and the kernel's memory pressure, `full avg10` of /proc/pressure/memory, as
           "pressure"; also avg60 and some avg10, Cached and SwapFree.
  Windows: the available physical memory (free, zeroed and standby pages: the "Available MBytes" counter, which a GPU
           allocation on a unified-memory box takes as well), the commit charge against the commit limit, and the hard
           page faults: "Pages Input/sec" (pages read from disk to resolve faults) is "pressure", since Windows has no
           pressure-stall figure; also page faults/s and the GPU adapters' dedicated and shared usage.
mem_available_mb() -> int: the first figure alone.

Windows reads the counters through PDH: the first rate sample of a query is 0 (a rate needs two collections), so
the query is opened once and kept.
"""
from __future__ import annotations

import ctypes
import sys
import threading
from pathlib import Path

MB = 1 << 20


AMD_COUNTERS = ("vram_used", "vram_total", "gtt_used", "gtt_total")


def amdgpu_memory(drm=Path("/sys/class/drm")):
    """Bytes per AMD adapter. A missing counter stays unknown, including after a device reset."""
    result = {}
    for card in drm.glob("card*"):
        if not card.name[4:].isdigit():
            continue
        device = card / "device"
        if (device / "driver").resolve().name != "amdgpu":
            continue
        counters = {}
        for key in AMD_COUNTERS:
            try:
                counters[key] = int((device / ("mem_info_" + key)).read_text())
            except (OSError, ValueError):
                counters[key] = None
        result[card.name] = counters
    return result


def _linux():
    m = {}
    with open("/proc/meminfo") as f:
        for ln in f:
            k, v = ln.split(":")
            m[k] = int(v.split()[0]) // 1024
    psi = {}
    try:
        with open("/proc/pressure/memory") as f:
            for ln in f:
                kind, *kv = ln.split()
                for x in kv:
                    k, v = x.split("=")
                    psi[f"{kind}_{k}"] = float(v)
    except OSError:
        pass
    return {"mem_available_mb": m["MemAvailable"], "pressure": psi.get("full_avg10"), "cached_mb": m.get("Cached"),
            "amdgpu": amdgpu_memory(), "swap_free_mb": m.get("SwapFree"), "full_avg10": psi.get("full_avg10"),
            "full_avg60": psi.get("full_avg60"), "some_avg10": psi.get("some_avg10")}


class _Pdh:
    """One PDH query over the counters below; wildcard counters are summed over their instances."""
    COUNTERS = {
        "mem_available_mb": r"\Memory\Available MBytes",
        "committed_mb": r"\Memory\Committed Bytes",
        "commit_limit_mb": r"\Memory\Commit Limit",
        "pages_input_per_s": r"\Memory\Pages Input/sec",
        "page_faults_per_s": r"\Memory\Page Faults/sec",
        "gpu_dedicated_mb": r"\GPU Adapter Memory(*)\Dedicated Usage",
        "gpu_shared_mb": r"\GPU Adapter Memory(*)\Shared Usage",
    }
    BYTES = {"committed_mb", "commit_limit_mb", "gpu_dedicated_mb", "gpu_shared_mb"}
    PDH_FMT_DOUBLE, PDH_MORE_DATA = 0x200, 0x800007D2

    class _Val(ctypes.Structure):
        _fields_ = [("CStatus", ctypes.c_ulong), ("pad", ctypes.c_ulong), ("doubleValue", ctypes.c_double)]

    class _Item(ctypes.Structure):
        pass

    _Item._fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _Val)]

    def __init__(self):
        self.pdh = ctypes.WinDLL("pdh")
        self.q = ctypes.c_void_p()
        if self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.q)):
            raise OSError("PdhOpenQuery failed")
        self.h = {}
        for k, path in self.COUNTERS.items():
            h = ctypes.c_void_p()
            if self.pdh.PdhAddEnglishCounterW(self.q, path, None, ctypes.byref(h)) == 0:
                self.h[k] = h
        self.pdh.PdhCollectQueryData(self.q)
        self.lock = threading.Lock()

    def _value(self, h):
        size, n = ctypes.c_ulong(0), ctypes.c_ulong(0)
        r = self.pdh.PdhGetFormattedCounterArrayW(h, self.PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(n), None)
        if (r & 0xFFFFFFFF) != self.PDH_MORE_DATA or not size.value:
            return None
        buf = ctypes.create_string_buffer(size.value)
        if self.pdh.PdhGetFormattedCounterArrayW(h, self.PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(n), buf):
            return None
        items = ctypes.cast(buf, ctypes.POINTER(self._Item))
        return sum(items[i].FmtValue.doubleValue for i in range(n.value))

    def sample(self):
        with self.lock:
            self.pdh.PdhCollectQueryData(self.q)
            out = {}
            for k, h in self.h.items():
                v = self._value(h)
                out[k] = None if v is None else round(v / MB if k in self.BYTES else v, 1)
        if out.get("mem_available_mb") is not None:
            out["mem_available_mb"] = int(out["mem_available_mb"])
        out["pressure"] = out.get("pages_input_per_s")
        return out


_pdh = None


def _windows():
    global _pdh
    if _pdh is None:
        _pdh = _Pdh()
    return _pdh.sample()


def mem_now():
    return _windows() if sys.platform == "win32" else _linux()


def mem_available_mb():
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        s = Status()
        s.dwLength = ctypes.sizeof(Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            raise OSError("GlobalMemoryStatusEx failed")
        return int(s.ullAvailPhys // MB)
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) // 1024
    raise RuntimeError("no MemAvailable in /proc/meminfo")
