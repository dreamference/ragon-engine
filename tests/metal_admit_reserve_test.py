#!/usr/bin/env python3
"""The Metal server's request reserve (--admit-reserve-mb): while available memory is below the reserve, generation
routes answer 503 host_memory_low with Retry-After and count the refusal on /metrics while /health stays 200; once
memory is back at or above the reserve, the same requests are served.

    python3 tests/metal_admit_reserve_test.py SERVER [--model DIR [--draft DIR]]      (ctest: metal_admit_reserve)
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
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
sys.dont_write_bytecode = True


CHAT = {"messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 8, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}}
ROUTES = [
    ("/v1/chat/completions", CHAT),
    ("/v1/completions", {"prompt": "OK", "max_tokens": 4}),
    ("/v1/responses", {"input": "OK", "max_output_tokens": 8}),
]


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


def request(port: int, method: str, path: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.headers, resp.read().decode()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read().decode()


def refusals_metric(port: int) -> float:
    status, _, text = request(port, "GET", "/metrics")
    assert status == 200, text
    return next(float(line.split()[-1]) for line in text.splitlines()
                if line.startswith("ragon:memory_refusals_total"))


def wait_ready(proc: subprocess.Popen, log: Path, timeout: float = 90.0) -> str:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        text = log.read_text(errors="replace")
        if "listening on" in text:
            return text
        assert proc.poll() is None, "no server: " + text[-2000:]
        time.sleep(0.05)
    raise AssertionError("startup timed out: " + log.read_text(errors="replace")[-2000:])


def host_avail_ceiling_mb() -> int:
    if Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 4096


def mac_vm_totals_mb() -> tuple[int, int]:
    out = subprocess.check_output(["vm_stat"], text=True)
    ps = int(re.search(r"page size of (\d+) bytes", out)[1])
    g = lambda k: int(re.search(rf"{k}:\s+(\d+)", out)[1])
    free, spec, purg = g("Pages free"), g("Pages speculative"), g("Pages purgeable")
    avail_mb = ((free - min(free, spec) + g("File-backed pages") + purg) * ps) >> 20
    anon_mb = ((g("Anonymous pages") - min(g("Anonymous pages"), purg)) * ps) >> 20
    return avail_mb, avail_mb + anon_mb


def mac_free_pages_mb() -> int:
    return mac_vm_totals_mb()[0]


def run_case(server_bin: str, model_dir: Path, draft_dir: Path | None, real_model: bool) -> None:
    base_flags = ["--model", str(model_dir), "--sessions", "1", "--max-context", "16384",
                  "--host-reserve-mb", "0", "--reopen", "off"]
    if draft_dir is not None:
        base_flags += ["--draft", str(draft_dir)]
    else:
        base_flags += ["--chunk", "64"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env_base = {"RAGON_METAL_ANE": "0", "RAGON_METAL_PROJ": "q4"} if real_model else {"RAGON_METAL_SERVE_HOST_LOOP": "1"}
        ballast_proc = None
        avail_file = root / "avail_mb"

        if real_model:
            port0 = free_port()
            log0 = root / "probe.log"
            with log0.open("w") as out:
                p0 = subprocess.Popen([server_bin, *base_flags, "--port", str(port0), "--admit-reserve-mb", "0"],
                                      stdout=out, stderr=subprocess.STDOUT, env=clean_env(env_base))
            try:
                txt0 = wait_ready(p0, log0)
                m = re.search(r"ready with (\d+) MB available for requests", txt0)
                assert m, txt0
                ready_mb = int(m[1])
            finally:
                p0.terminate()
                p0.wait(timeout=20)
                time.sleep(2.0)
            assert ready_mb >= 12288, f"too little headroom ({ready_mb} MB) for bounded 3584 MB ballast"
            reserve_mb = ready_mb - 1400
            ballast_mb = 3584
        else:
            # Below host_available_mb() so mac_request_mb's min(level_mb, mb) follows the stand-in reading on any runner.
            high_mb = max(256, min(2048, host_avail_ceiling_mb() - 128))
            reserve_mb = (high_mb * 3) // 4
            low_mb = high_mb // 2
            avail_file.write_text(f"{high_mb}\n")
            env_base["RAGON_STANDIN_AVAILABLE_MB"] = str(avail_file)

        port = free_port()
        log = root / "serve.log"
        with log.open("w") as out:
            proc = subprocess.Popen([server_bin, *base_flags, "--port", str(port), "--admit-reserve-mb", str(reserve_mb)],
                                    stdout=out, stderr=subprocess.STDOUT, env=clean_env(env_base))
        try:
            wait_ready(proc, log)
            assert refusals_metric(port) == 0.0

            base_pages = mac_free_pages_mb() if real_model else 0
            if real_model:
                # Private anonymous pages (bytearray) count in internal_page_count on macOS; MAP_SHARED counts in external.
                code = (
                    "import sys\n"
                    f"b = bytearray({ballast_mb} << 20)\n"
                    "for i in range(0, len(b), 16384):\n"
                    "    b[i] = ((i >> 14) & 0xff) or 1\n"
                    "sys.stdout.write('HELD\\n'); sys.stdout.flush()\n"
                    "sys.stdin.read()\n"
                )
                ballast_proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                                                stdout=subprocess.PIPE, text=True)
                assert ballast_proc.stdout.readline().strip() == "HELD"
            else:
                avail_file.write_text(f"{low_mb}\n")

            for count, (path, body) in enumerate(ROUTES, start=1):
                status, headers, raw = request(port, "POST", path, body)
                assert status == 503, f"{path}: {status} {raw[:300]}"
                retry_after = headers.get("Retry-After")
                assert retry_after is not None and int(retry_after) > 0, headers
                error = json.loads(raw)["error"]
                assert error["code"] == "host_memory_low" and f"below the {reserve_mb} MB" in error["message"], error
                assert refusals_metric(port) == float(count)

            assert request(port, "GET", "/health")[0] == 200

            if real_model:
                ballast_proc.stdin.close()
                ballast_proc.wait(timeout=10)
                ballast_proc = None
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline and mac_free_pages_mb() < base_pages - 512:
                    time.sleep(0.2)
                time.sleep(0.5)
            else:
                avail_file.write_text(f"{high_mb}\n")

            for path, body in ROUTES:
                status, _, raw = request(port, "POST", path, body)
                assert status == 200, f"{path} after recovery: {status} {raw[:300]}"
            assert refusals_metric(port) == float(len(ROUTES))
            assert "request refused: host memory low:" in log.read_text(errors="replace")
        finally:
            if ballast_proc is not None:
                ballast_proc.kill()
                ballast_proc.wait()
            proc.kill()
            proc.wait()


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
    print("metal admit reserve: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
