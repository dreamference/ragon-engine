#!/usr/bin/env python3
"""The Metal server's --spec-block flag: caps the speculative block verified per step while producing the same
greedy answer as the default block and plain non-speculative decoding.

    python3 tests/metal_spec_block_test.py SERVER [--model DIR --draft DIR]      (ctest: metal_spec_block)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
sys.dont_write_bytecode = True

LONG = "\x03"  # the stand-in answers a prompt that holds it with "OK123456"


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


def http_post(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode())


def run_server(server_bin: str, model_dir: Path, draft_dir: Path | None, spec_block: int | None, real_model: bool):
    port = free_port()
    argv = [server_bin, "--model", str(model_dir), "--port", str(port), "--sessions", "1",
            "--max-context", "16384", "--reopen", "off"]
    if not real_model:
        argv += ["--chunk", "64", "--host-reserve-mb", "0", "--admit-reserve-mb", "0"]
    if draft_dir is not None:
        argv += ["--draft", str(draft_dir)]
    if spec_block is not None:
        argv += ["--spec-block", str(spec_block)]

    env = {"RAGON_METAL_ANE": "0", "RAGON_METAL_PROJ": "q4"} if real_model else {"RAGON_METAL_SERVE_HOST_LOOP": "1"}
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "serve.log"
        with log.open("w") as out:
            proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, env=clean_env(env))
        try:
            end = time.monotonic() + 90
            while "listening on" not in log.read_text(errors="replace"):
                assert proc.poll() is None and time.monotonic() < end, "no server: " + log.read_text(errors="replace")[-2000:]
                time.sleep(0.05)
            if real_model:
                body = {"messages": [{"role": "user", "content": "List the first fifteen chemical elements in order by atomic number:"}],
                        "max_tokens": 48, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
                ans = http_post(port, "/v1/chat/completions", body)["choices"][0]["message"]["content"]
            else:
                ans = http_post(port, "/v1/completions", {"prompt": LONG, "max_tokens": 16, "temperature": 0})["choices"][0]["text"]
            return ans, log.read_text(errors="replace")
        finally:
            proc.kill()
            proc.wait()
            if real_model:
                time.sleep(1.5)


def parse_spec(log_text: str) -> tuple[int, float]:
    m = re.search(r"steps (\d+) \(speculative: ([0-9.]+) tokens a step\)", log_text)
    assert m, log_text[-1500:]
    return int(m[1]), float(m[2])


def run_case(server_bin: str, model_dir: Path, draft_dir: Path, real_model: bool) -> None:
    ans_plain, log_plain = run_server(server_bin, model_dir, None, None, real_model)
    assert "(speculative:" not in log_plain

    ans_b8, log_b8 = run_server(server_bin, model_dir, draft_dir, None, real_model)
    assert ", block 8\n" in log_b8, log_b8
    steps_b8, tps_b8 = parse_spec(log_b8)
    assert tps_b8 > 2.0, (steps_b8, tps_b8)
    assert ans_b8 == ans_plain, f"{ans_b8!r} != {ans_plain!r}"

    ans_b2, log_b2 = run_server(server_bin, model_dir, draft_dir, 2, real_model)
    assert ", block 2\n" in log_b2, log_b2
    steps_b2, tps_b2 = parse_spec(log_b2)
    assert 1.0 <= tps_b2 <= 2.0 and steps_b2 > steps_b8, (steps_b2, tps_b2, steps_b8, tps_b8)
    assert ans_b2 == ans_plain, f"{ans_b2!r} != {ans_plain!r}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("server")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--draft", type=Path)
    args = ap.parse_args()

    if args.model is not None:
        assert args.draft is not None, "--draft is required with --model"
        run_case(args.server, args.model, args.draft, real_model=True)
    else:
        from tiny_checkpoint import write_checkpoint
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ckpt, draft = root / "model", root / "draft"
            ckpt.mkdir()
            draft.mkdir()
            (draft / "sparse-head").mkdir()
            write_checkpoint(ckpt, context=16384)
            run_case(args.server, ckpt, draft, real_model=False)
    print("metal spec block: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
