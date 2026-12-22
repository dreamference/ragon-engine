"""Host memory readings of the serving gate (docs/serving-gate.md), one definition per platform, shared by the driver,
the ballast and the tests.

Available memory is what the kernel can hand out without compressing or swapping anything:
  - Linux: MemAvailable (/proc/meminfo); pressure is /proc/pressure/memory's `full avg10`.
  - macOS: the kernel's own figure, kern.memorystatus_level (the percent of memory jetsam counts as available) of
    hw.memsize; ragon-serve judges a start by the same (serve/host_memory.hpp). It counts other programs' ordinary
    memory as available, so the server's request guard also subtracts what programs together
    took since it was ready (core/mac_memory.hpp); the gate's ballast is locked, which both see. vm_stat's free +
    file-backed + purgeable pages is sampled beside it (vm_available_mb) but not used: while memory is being taken its free pages saw-tooth by
    ~12 GB about once a second (median 18.5 GB, minimum 5.4 GB under the ballast while the level held 18-19 % =
    24 GB on a 128 GiB M2 Ultra; idle both read ~127 GB). Pressure is the kernel's pressure level
    (kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical; at 4 jetsam kills); the compressor's
    occupancy, wired memory, swap in use and swap-outs are sampled beside it.
"""
from __future__ import annotations

import platform
import re
import subprocess

MAC = platform.system() == "Darwin"
MB = 1 << 20
_VM_KEYS = {"Pages free": "free", "Pages speculative": "speculative", "Pages purgeable": "purgeable",
            "File-backed pages": "file_backed", "Anonymous pages": "anonymous", "Pages wired down": "wired",
            "Pages occupied by compressor": "compressor", "Swapouts": "swapouts", "Pageouts": "pageouts"}


def parse_vm_stat(text):
    """vm_stat's output as {key: pages} for the keys above, plus the page size in bytes."""
    m = re.search(r"page size of (\d+) bytes", text)
    out = {"page_size": int(m.group(1)) if m else 16384}
    for ln in text.splitlines():
        k, _, v = ln.partition(":")
        k = k.strip().strip('"')
        if k in _VM_KEYS:
            out[_VM_KEYS[k]] = int(v.strip().rstrip("."))
    return out


def vm_available_mb(vm):
    """vm_stat's free + file-backed + purgeable pages in MB (sampled for the record, not the available memory)."""
    return (vm["free"] + vm["file_backed"] + vm.get("purgeable", 0)) * vm["page_size"] // MB


def level_available_mb(level_percent, memsize):
    """Available MB on macOS: kern.memorystatus_level percent of hw.memsize; None when unreadable."""
    if level_percent is None or not 0 <= level_percent <= 100 or not memsize:
        return None
    return memsize // 100 * level_percent // MB


def _mac_level():
    lv, ms = (_sysctl("kern.memorystatus_level", "hw.memsize") + ["", ""])[:2]
    return level_available_mb(int(lv) if lv.strip().isdigit() else None, int(ms) if ms.strip().isdigit() else 0)


def parse_swapusage(text):
    """`sysctl -n vm.swapusage` ("total = 2048.00M  used = 1024.50M  free = ...") -> used MB, or None."""
    m = re.search(r"used = ([0-9.]+)([MG])", text)
    if not m:
        return None
    return round(float(m.group(1)) * (1024 if m.group(2) == "G" else 1))


def _sysctl(*names):
    return subprocess.run(["sysctl", "-n", *names], capture_output=True, text=True).stdout.splitlines()


def _linux_meminfo(path="/proc/meminfo"):
    m = {}
    with open(path) as f:
        for ln in f:
            k, v = ln.split(":")
            m[k] = int(v.split()[0]) // 1024
    return m


def total_mb():
    """The host's memory in MB (hw.memsize on macOS, MemTotal on Linux): the cap of the gate's room squeeze."""
    if MAC:
        ms = (_sysctl("hw.memsize") + [""])[0]
        return int(ms) // MB if ms.strip().isdigit() else 0
    return _linux_meminfo()["MemTotal"]


def available_mb():
    if MAC:
        return _mac_level()
    return _linux_meminfo()["MemAvailable"]


def sample():
    """One reading. Both platforms give mem_available_mb and `pressure` (the number the step's peak is taken of:
    full avg10 on Linux, the kernel's level on macOS); the rest is the platform's own."""
    if MAC:
        vm = parse_vm_stat(subprocess.run(["vm_stat"], capture_output=True, text=True).stdout)
        lv, sw = (_sysctl("kern.memorystatus_vm_pressure_level", "vm.swapusage") + ["", ""])[:2]
        ps = vm["page_size"]
        level = int(lv) if lv.strip().isdigit() else None
        return {"mem_available_mb": _mac_level(), "vm_available_mb": vm_available_mb(vm),
                "mem_free_mb": vm.get("free", 0) * ps // MB, "cached_mb": vm.get("file_backed", 0) * ps // MB,
                "wired_mb": vm.get("wired", 0) * ps // MB, "compressor_mb": vm.get("compressor", 0) * ps // MB,
                "swap_used_mb": parse_swapusage(sw), "swapouts": vm.get("swapouts"), "pressure_level": level,
                "pressure": level}
    m = _linux_meminfo()
    psi = {}
    with open("/proc/pressure/memory") as f:
        for ln in f:
            kind, *kv = ln.split()
            for x in kv:
                k, v = x.split("=")
                psi[f"{kind}_{k}"] = float(v)
    return {"mem_available_mb": m["MemAvailable"], "mem_free_mb": m.get("MemFree"), "cached_mb": m.get("Cached"),
            "swap_free_mb": m.get("SwapFree"),
            "full_avg10": psi.get("full_avg10"), "full_avg60": psi.get("full_avg60"),
            "some_avg10": psi.get("some_avg10"), "pressure": psi.get("full_avg10")}
