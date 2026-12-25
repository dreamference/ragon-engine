#!/usr/bin/env python3
"""RAGON_METAL_ANE=0 on the Metal server: turns off the Neural Engine split (0 channels on /model_info and /metrics,
no Neural Engine slices built) while answering greedy requests identically to the default start.

    python3 tests/metal_ane_test.py SERVER [--model DIR [--draft DIR]]      (ctest: metal_ane)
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


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_get(port: int, path: str) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=60) as resp:
        assert resp.status == 200
        return resp.read().decode()


def http_post(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode())


def ane_metric(metrics_text: str) -> float:
    return next(float(line.split()[-1]) for line in metrics_text.splitlines()
                if line.startswith("ragon:neural_engine_channels"))


def run_once(server_bin: str, model_dir: Path, draft_dir: Path | None, real_model: bool, ane_env: str | None):
    port = free_port()
    chunk = "2048" if real_model else "64"
    argv = [server_bin, "--model", str(model_dir), "--port", str(port), "--sessions", "1",
            "--max-context", "32768" if real_model else "16384", "--chunk", chunk, "--reopen", "off"]
    if draft_dir is not None:
        argv += ["--draft", str(draft_dir)]
    if not real_model:
        argv += ["--host-reserve-mb", "0", "--admit-reserve-mb", "0"]

    extra = {"RAGON_METAL_PROJ": "q4"} if real_model else {"RAGON_METAL_SERVE_HOST_LOOP": "1"}
    if ane_env is not None:
        extra["RAGON_METAL_ANE"] = ane_env

    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "serve.log"
        with log.open("w") as out:
            proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, env=clean_env(extra))
        try:
            end = time.monotonic() + 150
            while "listening on" not in log.read_text(errors="replace"):
                assert proc.poll() is None and time.monotonic() < end, "no server: " + log.read_text(errors="replace")[-2000:]
                time.sleep(0.05)
            info = json.loads(http_get(port, "/model_info"))
            metrics = http_get(port, "/metrics")
            ch = info["neural_engine_channels"]
            assert ane_metric(metrics) == float(ch), (ch, metrics)

            if real_model:
                long_prompt = ("Read the sequence and answer with the final code word only.\n"
                               + ("north south east west " * 560)
                               + "\nThe final code word is FALCON. What is the final code word?")
                body = {"messages": [{"role": "user", "content": long_prompt}], "max_tokens": 16,
                        "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
                ans = http_post(port, "/v1/chat/completions", body)["choices"][0]["message"]["content"]
            else:
                ans = http_post(port, "/v1/completions", {"prompt": "a" * 300, "max_tokens": 4, "temperature": 0})["choices"][0]["text"]
            return ch, ans, log.read_text(errors="replace")
        finally:
            proc.kill()
            proc.wait()
            if real_model:
                time.sleep(1.5)


def run_case(server_bin: str, model_dir: Path, draft_dir: Path | None, real_model: bool) -> None:
    ch_default, ans_default, _ = run_once(server_bin, model_dir, draft_dir, real_model, None)
    assert ch_default > 0, f"expected Neural Engine channels > 0 by default, got {ch_default}"

    ch_zero, ans_zero, log_zero = run_once(server_bin, model_dir, draft_dir, real_model, "0")
    assert ch_zero == 0, f"expected Neural Engine channels == 0 with RAGON_METAL_ANE=0, got {ch_zero}"
    assert "Neural Engine slices built at load:" not in log_zero
    assert ans_zero == ans_default, f"answer mismatch: {ans_zero!r} != {ans_default!r}"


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
    print("metal ane: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
