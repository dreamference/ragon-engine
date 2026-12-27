#!/usr/bin/env python3
"""The Metal server's --start-wait-seconds flag: when a plan fits physical memory but exceeds what is currently
available, the start waits that many seconds for memory and then exits 3 with '(after waiting N s)'; with 0 it
refuses at once without waiting. A start whose port is taken is refused before it waits.

    python3 tests/metal_start_wait_test.py SERVER [--model DIR [--draft DIR]]      (ctest: metal_start_wait)
"""
from __future__ import annotations

import argparse
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
sys.dont_write_bytecode = True



def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAGON_")}
    if sys.platform == "darwin" and "LIBRARY_PATH" in env:
        env.setdefault("DYLD_LIBRARY_PATH", env["LIBRARY_PATH"])
    if extra:
        env.update(extra)
    return env


def host_total_mb() -> int:
    if sys.platform == "darwin":
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) >> 20
    return (os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) >> 20


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_start(server_bin: str, base_args: list[str], reserve_mb: int, wait_s: int, env: dict[str, str],
              port: int | None = None):
    argv = [server_bin, *base_args, "--port", str(port or free_port()),
            "--host-reserve-mb", str(reserve_mb), "--start-wait-seconds", str(wait_s)]
    t0 = time.monotonic()
    res = subprocess.run(argv, env=clean_env(env), capture_output=True, text=True, timeout=wait_s + 15)
    dt = time.monotonic() - t0
    return res.returncode, dt, res.stdout + res.stderr


def run_case(server_bin: str, model_dir: Path, draft_dir: Path | None, real_model: bool) -> None:
    total_mb = host_total_mb()
    env = {"RAGON_METAL_ANE": "0", "RAGON_METAL_PROJ": "q4"} if real_model else {"RAGON_METAL_SERVE_HOST_LOOP": "1"}
    base_args = ["--model", str(model_dir), "--sessions", "1", "--max-context", "16384"]
    if draft_dir is not None:
        base_args += ["--draft", str(draft_dir)]

    # Probe exact plan_mb and current avail_mb from an immediate refusal (short_by = plan_mb + probe_reserve - avail_mb).
    probe_reserve = total_mb + 1024
    rc_p, _, out_p = run_start(server_bin, base_args, probe_reserve, 0, env)
    assert rc_p == 3, out_p
    m = re.search(r"only (\d+) MB of host memory is available: short by (\d+) MB", out_p)
    assert m, out_p
    avail_mb, short_by = int(m[1]), int(m[2])
    plan_mb = short_by + avail_mb - probe_reserve
    assert avail_mb < total_mb, f"avail_mb ({avail_mb}) >= total_mb ({total_mb})"

    # Place plan_mb + reserve_mb strictly between avail_mb and total_mb so metal_start_plan waits for memory.
    target_need_mb = min(total_mb, avail_mb + max(32, (total_mb - avail_mb) // 2))
    reserve_mb = target_need_mb - plan_mb
    assert reserve_mb > 0, (total_mb, avail_mb, plan_mb, reserve_mb)

    # 1. --start-wait-seconds 0 refuses immediately without waiting.
    rc0, dt0, out0 = run_start(server_bin, base_args, reserve_mb, 0, env)
    assert rc0 == 3 and dt0 < 1.5, f"rc={rc0} dt={dt0:.2f}s out={out0}"
    assert "waiting for memory:" not in out0 and "(after waiting" not in out0, out0
    assert "loaded in" not in out0 and "listening on" not in out0, out0

    # 2. --start-wait-seconds 3 waits 3 s, logs the wait, and exits 3 with '(after waiting 3 s)'.
    wait_s = 3
    rcw, dtw, outw = run_start(server_bin, base_args, reserve_mb, wait_s, env)
    assert rcw == 3, f"rc={rcw} out={outw}"
    assert dtw >= wait_s - 0.3, f"waited only {dtw:.2f}s for --start-wait-seconds {wait_s}: {outw}"
    assert "ragon-serve: waiting for memory:" in outw and f", {wait_s} s left" in outw, outw
    assert f"(after waiting {wait_s} s)" in outw, outw
    assert "loaded in" not in outw and "listening on" not in outw, outw

    # 3. The same start beside a program that has its port: refused at once, with the port and not the memory.
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        rcp, dtp, outp = run_start(server_bin, base_args, reserve_mb, wait_s, env, port)
    assert rcp > 0 and f"cannot listen on 127.0.0.1 port {port}: " in outp, f"rc={rcp} out={outp}"
    assert dtp < wait_s and "waiting for memory:" not in outp, f"dt={dtp:.2f}s out={outp}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("server")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--draft", type=Path)
    args = ap.parse_args()

    if args.model is not None:
        run_case(args.server, args.model, args.draft, real_model=True)
    else:
        from tiny_checkpoint import write_checkpoint
        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d)
            write_checkpoint(ckpt, context=16384)
            run_case(args.server, ckpt, None, real_model=False)
    print("metal start wait: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
