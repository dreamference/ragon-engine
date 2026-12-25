"""Run ragon-link-probe between two processes: every figure it reports, a lost stage and a key that is not pinned.

link_probe.py PROBE SSH_KEYGEN
"""

import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROBE, KEYGEN = sys.argv[1:3]
RECONNECTS = 5
IDLE_PINGS = 4  # one each 500 ms during the 3 quiet seconds, less one or two at the edges


def serve(root, peers):
    stage = subprocess.Popen(
        [PROBE, "serve", "--listen", "127.0.0.1:0", "--key", root / "b", "--peers", root / peers],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    return stage, re.search(r"on port (\d+)", stage.stdout.readline())[1]


def check(root, port, *more):
    return subprocess.run(
        [PROBE, "check", "--to", f"127.0.0.1:{port}", "--key", root / "a", "--peers", root / "b.pub", "--json",
         "--steps", "20", "--seconds", "1.6", *more],
        capture_output=True, text=True, timeout=50, check=False,
    )  # fmt: skip


def measured(root):
    stage, port = serve(root, "a.pub")
    done = check(root, port)
    stage.kill()
    out = json.loads(done.stdout)
    assert done.returncode == (4 if out["verdict"] == "refused" else 0), done
    assert out["lost"] is None, out
    assert out["step_1row"]["n"] == out["step_4rows"]["n"] == 20, out
    assert out["goodput_MBps"] > 0, out
    assert out["ping_idle"]["n"] >= IDLE_PINGS, out
    assert out["ping_loaded"]["n"] >= 1, out
    assert out["reconnect"]["n"] == RECONNECTS, out
    assert 0 < out["reconnect"]["p50_ms"] < 5000, out


def lost(root):
    stage, port = serve(root, "a.pub")
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(check, root, port, "--seconds", "20")
        try:
            running.result(timeout=4)
            raise AssertionError("the check ended before its stage did")
        except TimeoutError:
            stage.kill()
        done = running.result()
    out = json.loads(done.stdout)
    assert done.returncode == 4 and out["verdict"] == "refused" and out["lost"], done


def unpinned(root):
    stage, port = serve(root, "b.pub")
    done = check(root, port)
    stage.kill()
    assert done.returncode == 2 and "no connection" in done.stdout, done


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    for name in ("a", "b"):
        subprocess.run([KEYGEN, "-q", "-t", "ed25519", "-N", "", "-f", root / name], check=True)
    with ThreadPoolExecutor(3) as pool:
        for case in [pool.submit(run, root) for run in (measured, lost, unpinned)]:
            case.result()
print("link probe: figures, a lost stage and an unpinned key pass")
