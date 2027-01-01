#!/usr/bin/env python3
"""The Metal server's start memory plan and refusal: a start whose reserve or context cannot fit exits 3 with its
refusal message before opening Metal or loading weights, and a start that fits serves requests.

    python3 tests/metal_start_plan_test.py SERVER [--metal | --model DIR [--draft DIR]]      (ctest: metal_start_plan)
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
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


def post_json(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode())


def run_refused(server_bin: str, model_dir: Path, draft_dir: Path | None, extra_args: list[str], env: dict[str, str]) -> str:
    argv = [server_bin, "--model", str(model_dir), "--port", str(free_port()), "--start-wait-seconds", "0"]
    if draft_dir is not None:
        argv += ["--draft", str(draft_dir)]
    argv += extra_args
    res = subprocess.run(argv, env=clean_env(env), capture_output=True, text=True, timeout=15)
    out = res.stdout + res.stderr
    assert res.returncode == 3, f"expected exit 3, got {res.returncode}: {out[-2000:]}"
    assert "ragon-serve: refused to start:" in out, out
    assert "loaded in" not in out and "listening on" not in out and "metal serve: memory plan" not in out, out
    return out


def run_case(server_bin: str, model_dir: Path, draft_dir: Path | None, real_model: bool) -> None:
    total_mb = host_total_mb()
    env = {"RAGON_METAL_ANE": "0", "RAGON_METAL_PROJ": "q4"} if real_model else {"RAGON_METAL_SERVE_HOST_LOOP": "1", "RAGON_METAL_PROJ": "fp8"}

    # 1. Refused on a host reserve larger than available memory.
    impossible_reserve = total_mb + 4096
    out_res = run_refused(server_bin, model_dir, draft_dir,
                          ["--sessions", "1", "--max-context", "16384", "--host-reserve-mb", str(impossible_reserve)],
                          env)
    assert f"keep {impossible_reserve} MB free" in out_res and "short by" in out_res, out_res

    # 2. Refused on a context whose single-session slot does not fit the machine.
    # 1 attention layer x 1 KV head x 256 dim x 2 (K+V) x 2 bytes = 1024 bytes per token on the stand-in checkpoint.
    huge_ctx = 524288 if real_model and total_mb <= 98304 else ((total_mb + 8192) * 1024)
    out_ctx = run_refused(server_bin, model_dir, draft_dir,
                          ["--sessions", "1", "--max-context", str(huge_ctx)], env)
    assert f"{huge_ctx} tokens per session:" in out_ctx, out_ctx

    # 3. A fitting plan logs its memory plan, loads and serves.
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "serve.log"
        argv = [server_bin, "--model", str(model_dir), "--port", str(port), "--sessions", "1",
                "--max-context", "16384", "--start-wait-seconds", "0", "--reopen", "off"]
        if draft_dir is not None:
            argv += ["--draft", str(draft_dir)]
        else:
            argv += ["--chunk", "64", "--host-reserve-mb", "0", "--admit-reserve-mb", "0"]
        with log.open("w") as out:
            proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, env=clean_env(env))
        try:
            end = time.monotonic() + 90
            while "listening on" not in log.read_text(errors="replace"):
                assert proc.poll() is None and time.monotonic() < end, "no server: " + log.read_text(errors="replace")[-2000:]
                time.sleep(0.05)
            assert "metal serve: memory plan" in log.read_text(errors="replace")
            reply = post_json(port, "/v1/completions", {"prompt": "Hi.", "max_tokens": 4, "temperature": 0})
            assert reply["usage"]["completion_tokens"] >= 1, reply
        finally:
            proc.kill()
            proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("server")
    ap.add_argument("--metal", action="store_true", help="write the synthetic checkpoint for the native Metal loader")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--draft", type=Path)
    args = ap.parse_args()

    if args.metal and sys.version_info < (3, 11):
        ap.exit(1, "metal_start_plan_native requires Python 3.11 or newer\n")

    if args.model is not None:
        run_case(args.server, args.model, args.draft, real_model=True)
    else:
        from tiny_checkpoint import write_checkpoint
        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d)
            write_checkpoint(ckpt, context=16384, metal=args.metal)
            run_case(args.server, ckpt, None, real_model=False)
    print("metal start plan: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
