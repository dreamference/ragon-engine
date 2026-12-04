#!/usr/bin/env python3
"""The memory ballast of the serving gate (docs/serving-gate.md, steps P2 and P4): takes the host's MemAvailable
down to a target and holds it there until signalled.

    ballast.py --target-mb 10240 [--floor-mb 8192] [--cap-mb 65536] [--max-seconds 1800] [--log FILE]

It maps anonymous memory in chunks, locks each chunk (mlock, so the kernel cannot swap it out and give the memory
back; on Windows VirtualAlloc'd and VirtualLock'ed within a working-set minimum raised to match) and writes every page. Every 0.1 s it reads MemAvailable and adds a chunk while it is above the target, or
gives one back when it falls within the margin of the floor: the server's own allocations move MemAvailable too, and
the floor (8,192 MB, the line mem_guard.sh kills a server at) must never be crossed. A target closer to the floor
than the margin is refused at start.

It stops and frees everything on SIGTERM or SIGINT (on Windows the driver's terminate: the OS frees it at once), when
the process that started it exits, and after --max-seconds. On Linux its OOM score is the highest the kernel allows,
so it is the first process the kernel kills.
One JSON line per change goes to --log: time, MemAvailable, the MB held.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agentlong"))
from hostmem import mem_available_mb  # noqa: E402

MB = 1 << 20
FLOOR_MB = 8192
MARGIN_MB = 1024   # the ballast gives memory back when MemAvailable is within this of the floor
CHUNK_MB = 512     # the largest step; near the target the step is the remaining distance
SETTLE_MB = 256    # within this of the target the ballast holds still


def check_target(target_mb, floor_mb=FLOOR_MB):
    """None when the target is allowed, else the reason it is not."""
    if target_mb < floor_mb + MARGIN_MB:
        return f"target {target_mb} MB is within {MARGIN_MB} MB of the {floor_mb} MB floor"
    return None


def step_mb(avail_mb, target_mb, held_mb, floor_mb=FLOOR_MB, cap_mb=1 << 30, chunk_mb=CHUNK_MB):
    """The next change in MB: positive maps more, negative gives back, 0 holds.

    Gives back first: when MemAvailable is within the margin of the floor, the whole distance to floor + margin
    (whatever else allocated the memory). Otherwise it maps toward the target in steps of at most chunk_mb, never
    past the cap and never more than would leave floor + margin available.
    """
    low = floor_mb + MARGIN_MB
    if avail_mb < low:
        return -min(held_mb, low - avail_mb + chunk_mb // 2)
    over = avail_mb - target_mb
    if over <= SETTLE_MB:
        return 0
    n = min(over, chunk_mb, cap_mb - held_mb, avail_mb - low)
    return max(0, n)


class Chunks:
    """Anonymous mappings made with libc, so they can be locked and unmapped exactly."""
    PROT_RW, MAP_PRIVATE_ANON = 0x1 | 0x2, 0x02 | 0x20

    def __init__(self):
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.mmap.restype = ctypes.c_void_p
        self.libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_long]
        self.libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.held = []   # (address, MB)
        self.locked = True

    def mb(self):
        return sum(n for _, n in self.held)

    def _map(self, size):
        p = self.libc.mmap(None, size, self.PROT_RW, self.MAP_PRIVATE_ANON, -1, 0)
        return None if p in (None, ctypes.c_void_p(-1).value) else p

    def _lock(self, p, size):
        return self.libc.mlock(p, size) == 0   # RLIMIT_MEMLOCK: still touched, but the kernel may swap it

    def _unmap(self, p, size):
        self.libc.munmap(p, size)

    def add(self, n_mb):
        size = n_mb * MB
        p = self._map(size)
        if p is None:
            return False
        if not self._lock(p, size):
            self.locked = False
        ctypes.memset(p, 0x5a, size)
        self.held.append((p, n_mb))
        return True

    def drop(self, n_mb):
        while n_mb > 0 and self.held:
            p, n = self.held.pop()
            self._unmap(p, n * MB)
            n_mb -= n

    def drop_all(self):
        self.drop(1 << 40)


class WinChunks(Chunks):
    """The same on Windows: committed with VirtualAlloc, locked with VirtualLock. A lock needs the working-set minimum
    to cover it, so the minimum (and the maximum above it) grow with every chunk; a refused lock leaves the chunk
    touched but pageable, as RLIMIT_MEMLOCK does on Linux."""
    MEM_COMMIT_RESERVE, MEM_RELEASE, PAGE_RW = 0x3000, 0x8000, 0x04

    def __init__(self):
        k = self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.VirtualAlloc.restype = ctypes.c_void_p
        k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
        k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
        k.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        self.held, self.locked, self.base = [], True, 64 * MB

    def _ws(self):
        n = self.base + self.mb() * MB
        return self.k.SetProcessWorkingSetSize(self.k.GetCurrentProcess(), n + 64 * MB, n + 128 * MB)

    def _map(self, size):
        return self.k.VirtualAlloc(None, size, self.MEM_COMMIT_RESERVE, self.PAGE_RW) or None

    def _lock(self, p, size):
        self.held.append((p, size // MB))   # counted while the working set grows to cover it
        ok = bool(self._ws()) and bool(self.k.VirtualLock(p, size))
        self.held.pop()
        return ok

    def _unmap(self, p, size):
        self.k.VirtualFree(p, 0, self.MEM_RELEASE)


def die_with_parent(stop):
    """Stops when the process that started it exits: PR_SET_PDEATHSIG on Linux, a thread waiting on it on Windows."""
    if sys.platform == "win32":
        k = ctypes.WinDLL("kernel32")
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x00100000, False, os.getppid())   # SYNCHRONIZE
        if h:
            def wait():
                k.WaitForSingleObject(ctypes.c_void_p(h), 0xFFFFFFFF)
                stop.append(1)
            threading.Thread(target=wait, daemon=True).start()
        return
    try:
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-mb", type=int, required=True)
    ap.add_argument("--floor-mb", type=int, default=FLOOR_MB)
    ap.add_argument("--cap-mb", type=int, default=96 * 1024)
    ap.add_argument("--max-seconds", type=float, default=1800)
    ap.add_argument("--log")
    a = ap.parse_args(argv)
    why = check_target(a.target_mb, a.floor_mb)
    if why:
        print("ballast: " + why, file=sys.stderr)
        return 2
    stop = []
    die_with_parent(stop)
    try:
        with open("/proc/self/oom_score_adj", "w", encoding="utf-8") as f:
            f.write("1000")
    except OSError:
        pass
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.append(1))
    log = open(a.log, "a", encoding="utf-8") if a.log else sys.stdout
    ch, t0, last = (WinChunks() if sys.platform == "win32" else Chunks()), time.time(), None
    try:
        while not stop and time.time() - t0 < a.max_seconds:
            avail = mem_available_mb()
            d = step_mb(avail, a.target_mb, ch.mb(), a.floor_mb, a.cap_mb)
            if d > 0 and not ch.add(d):
                d = 0
            elif d < 0:
                ch.drop(-d)
            state = (ch.mb(), ch.locked)
            if d or state != last:
                log.write(json.dumps({"t": round(time.time(), 2), "mem_available_mb": avail, "change_mb": d,
                                      "held_mb": ch.mb(), "locked": ch.locked}) + "\n")
                log.flush()
                last = state
            time.sleep(0.1)
    finally:
        ch.drop_all()
        log.write(json.dumps({"t": round(time.time(), 2), "released": True,
                              "reason": "signal" if stop else "max-seconds"}) + "\n")
        log.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
