#!/usr/bin/env python3
"""mem_guard.py pid:PID|container:NAME LOG: kills a model server before the host's memory runs out.

Linux, the rule Ragon's server start uses (dreamference/vllm_server/psi_watchdog.py): the kernel's memory pressure
`full avg10` at or above 60 % for 5 s, or `full avg60` at or above 25 %; and, before pressure builds, MemAvailable
below a floor (MEM_FLOOR_MB, default 8,192: above earlyoom's 5 % line on a 121 GB machine). On a unified-memory
machine a GPU allocation is host memory that no cgroup is charged for, so neither docker's --memory nor earlyoom
stops a server in time: node-b froze on 2026-11-04 at 08:42 UTC thirty seconds into an 8-session ragon-serve run.

Windows has no pressure-stall figure, so only the floor applies, to the smaller of the available physical memory
and the commit headroom (commit limit less the commit charge): a GPU allocation is charged to the commit as well, and
an allocation past the commit limit fails even with pages available. The hard-fault rate is recorded by the
gate's sampler, not acted on here.

Exits when the target is gone. Run it beside every server a bench starts (mem_guard.sh is this script).
"""
from __future__ import annotations

import datetime
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostmem  # noqa: E402

FLOOR = int(os.environ.get("MEM_FLOOR_MB", "8192"))


def alive(t):
    if t.startswith("pid:"):
        pid = int(t[4:])
        if sys.platform == "win32":
            r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
            return str(pid) in r.stdout
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    name = t[len("container:"):]
    r = subprocess.run(["docker", "ps", "-q", "-f", f"name=^{name}$"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def kill(t):
    if t.startswith("pid:"):
        pid = int(t[4:])
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
        else:
            os.kill(pid, 9)
    else:
        subprocess.run(["docker", "kill", t[len("container:"):]], capture_output=True)


def verdict(m, over):
    """(reason to kill or None, the new count of seconds at or above 60 % full avg10)."""
    if "commit_limit_mb" in m:   # a Windows sample (hostmem): no pressure-stall figure, the floor only
        head = m["commit_limit_mb"] - m["committed_mb"] if m.get("commit_limit_mb") else None
        low = min(x for x in (m["mem_available_mb"], head) if x is not None)
        if low < FLOOR:
            which = "available memory" if low == m["mem_available_mb"] else "commit headroom"
            return f"{which} {int(low)} MB below the {FLOOR} MB floor", 0
        return None, 0
    if m["mem_available_mb"] < FLOOR:
        return f"MemAvailable {m['mem_available_mb']} MB below the {FLOOR} MB floor", 0
    if (m.get("full_avg60") or 0) >= 25:
        return f"memory pressure full avg60 {m['full_avg60']}%", 0
    over = over + 1 if (m.get("full_avg10") or 0) >= 60 else 0
    if over >= 5:
        return f"memory pressure full avg10 {m['full_avg10']}% for 5 s", over
    return None, over


def main(argv):
    t, log = argv[0], (argv[1] if len(argv) > 1 else None)
    over = 0
    while alive(t):
        why, over = verdict(hostmem.mem_now(), over)
        if why:
            line = f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ} mem_guard: {why}; killing {t}"
            if log:
                with open(log, "a") as f:
                    f.write(line + "\n")
            else:
                print(line, file=sys.stderr)
            kill(t)
            break
        time.sleep(1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
