#!/usr/bin/env python3
"""The memory ballast of the serving gate (docs/serving-gate.md, steps P2 and P4): takes the host's MemAvailable
down to a target and holds it there until signalled.

    ballast.py --target-mb 10240 [--floor-mb 8192] [--cap-mb 65536] [--max-seconds 1800] [--log FILE]

It maps anonymous memory in chunks, locks each chunk (mlock, so the kernel cannot swap it out and give the memory
back; on macOS a locked page is wired, as the GPU's buffers are while it runs) and writes every page with a random
pattern (macOS compresses a page of one repeated byte to almost nothing, so an unlocked ballast of 0x5a held ~0). Every 0.1 s it reads MemAvailable and adds a chunk while it is above the target, or
gives one back when it falls within the margin of the floor: the server's own allocations move MemAvailable too, and
the floor (8,192 MB, the line mem_guard.sh kills a server at) must never be crossed. A target closer to the floor
than the margin is refused at start.

It stops and frees everything on SIGTERM, SIGINT or SIGUSR1, when the process that started it exits, and after
--max-seconds. On Linux its OOM score is the highest the kernel allows, so it is the first process the kernel kills.
One JSON line per change goes to --log: time, MemAvailable, the MB held.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import sys
import time

import hostmem

MB = 1 << 20
FLOOR_MB = 8192
MARGIN_MB = 1024   # the ballast gives memory back when MemAvailable is within this of the floor
CHUNK_MB = 512     # the largest step; near the target the step is the remaining distance
SETTLE_MB = 256    # within this of the target the ballast holds still


PATTERN = os.urandom(MB)   # one random MB, repeated: no 16 KiB page of it compresses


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
    PROT_RW = 0x1 | 0x2
    MAP_PRIVATE_ANON = 0x02 | (0x1000 if hostmem.MAC else 0x20)   # MAP_ANON is 0x1000 on macOS, 0x20 on Linux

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

    def add(self, n_mb):
        size = n_mb * MB
        p = self.libc.mmap(None, size, self.PROT_RW, self.MAP_PRIVATE_ANON, -1, 0)
        if p in (None, ctypes.c_void_p(-1).value):
            return False
        if self.libc.mlock(p, size) != 0:
            self.locked = False   # RLIMIT_MEMLOCK: still touched, but the kernel may swap it
        for off in range(0, size, MB):
            ctypes.memmove(p + off, PATTERN, min(MB, size - off))
        self.held.append((p, n_mb))
        return True

    def drop(self, n_mb):
        while n_mb > 0 and self.held:
            p, n = self.held.pop()
            self.libc.munmap(p, n * MB)
            n_mb -= n

    def drop_all(self):
        self.drop(1 << 40)


def die_with_parent():
    """Linux: the kernel kills the ballast when its parent exits. macOS has no such call: the loop checks getppid."""
    try:
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass
    return os.getppid()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-mb", type=int, required=True)
    ap.add_argument("--floor-mb", type=int, default=FLOOR_MB)
    ap.add_argument("--cap-mb", type=int, default=96 * 1024)
    ap.add_argument("--max-seconds", type=float, default=1800)
    ap.add_argument("--chunk-mb", type=int, default=CHUNK_MB)
    ap.add_argument("--log")
    a = ap.parse_args(argv)
    why = check_target(a.target_mb, a.floor_mb)
    if why:
        print("ballast: " + why, file=sys.stderr)
        return 2
    parent = die_with_parent()
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass
    stop = []
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(s, lambda *_: stop.append(1))
    log = open(a.log, "a") if a.log else sys.stdout
    ch, t0, last = Chunks(), time.time(), None
    try:
        while not stop and time.time() - t0 < a.max_seconds and os.getppid() == parent:
            avail = hostmem.available_mb()
            d = step_mb(avail, a.target_mb, ch.mb(), a.floor_mb, a.cap_mb, a.chunk_mb)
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
                              "reason": "signal" if stop else ("max-seconds" if os.getppid() == parent
                                                                               else "parent exited")}) + "\n")
        log.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
