#!/usr/bin/env python3
"""The Metal server's --chunk flag: reads prompts in forwards of that chunk size, sizes the drafter ring and
separates --reopen drive stores by chunk while keeping greedy answers unchanged; refuses --chunk 0.

    python3 tests/metal_chunk_test.py SERVER [--model DIR [--draft DIR]]      (ctest: metal_chunk)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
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


FAILS = "<|endoftext|>"
CACHE_LINE = re.compile(
    r"(?:WARN|INFO) prompt cache: reason=(?P<reason>\w+) conversation=(?P<thread>[\w:.-]+)"
    r" surface=(?P<surface>[\w:.-]+|\?) previous=(?P<previous>\d+) read_again=(?P<read_again>\d+)"
    r" share=[\d.]+% differs_at=(?P<differs_at>\d+)"
)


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


def http_request(port: int, path: str, body: dict):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(raw)
        except ValueError:
            return err.code, raw


def check_feed_forwards(server_bin: str, model_dir: Path) -> None:
    """For one identical prompt failing 170 tokens past the kept prefix, completed forwards equal floor(170/chunk)*chunk."""
    seen = {}
    for chunk in (32, 64, 100):
        port = free_port()
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "serve.log"
            with log_path.open("w") as out:
                proc = subprocess.Popen(
                    [server_bin, "--model", str(model_dir), "--port", str(port), "--sessions", "2",
                     "--max-context", "16384", "--chunk", str(chunk), "--host-reserve-mb", "0", "--admit-reserve-mb", "0"],
                    stdout=out, stderr=subprocess.STDOUT, env=clean_env({"RAGON_METAL_SERVE_HOST_LOOP": "1"}))
            try:
                end = time.monotonic() + 30
                while "listening on" not in log_path.read_text(errors="replace"):
                    assert proc.poll() is None and time.monotonic() < end
                    time.sleep(0.05)
                tid = f"chunk-{chunk}"
                start = f"#{tid}" + "s" * 200
                meta = {"thread_id": tid, "ragon_surface": "test"}
                st1, out1 = http_request(port, "/v1/completions", {"prompt": start, "max_tokens": 1, "client_metadata": meta})
                assert st1 == 200, out1
                kept = out1["usage"]["prompt_tokens"]
                st2, out2 = http_request(port, "/v1/completions", {"prompt": start + "a" * 400, "max_tokens": 1, "client_metadata": meta})
                assert st2 == 200, out2
                st3, out3 = http_request(port, "/v1/completions",
                                         {"prompt": start + "b" * 170 + FAILS + "b" * 300, "max_tokens": 1, "client_metadata": meta})
                assert st3 == 500 and "a failed forward" in str(out3), (st3, out3)
                matches = [m.groupdict() for m in CACHE_LINE.finditer(log_path.read_text(errors="replace"))
                           if m.group("thread") == tid]
                assert len(matches) == 1, matches
                assert int(matches[0]["differs_at"]) == kept, matches[0]
                seen[chunk] = int(matches[0]["read_again"])
            finally:
                proc.kill()
                proc.wait()
    assert seen == {32: 160, 64: 128, 100: 100}, seen


def check_ring_reopen_and_answer(server_bin: str, model_dir: Path, draft_dir: Path, real_model: bool) -> None:
    bad = subprocess.run([server_bin, "--model", str(model_dir), "--chunk", "0"],
                         env=clean_env(), capture_output=True, text=True, timeout=15)
    assert bad.returncode == 2, (bad.returncode, bad.stderr)

    env = {"RAGON_METAL_ANE": "0", "RAGON_METAL_PROJ": "q4"} if real_model else {"RAGON_METAL_SERVE_HOST_LOOP": "1"}
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp) / "store"
        outputs = {}
        snap_mib = {}
        stores = {}
        for chunk in (512, 4096):
            port = free_port()
            log = Path(tmp) / f"serve-{chunk}.log"
            argv = [server_bin, "--model", str(model_dir), "--draft", str(draft_dir), "--port", str(port),
                    "--sessions", "1", "--max-context", "16384", "--chunk", str(chunk), "--reopen", str(store)]
            if not real_model:
                argv += ["--host-reserve-mb", "0", "--admit-reserve-mb", "0"]
            with log.open("w") as out:
                proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, env=clean_env(env))
            try:
                end = time.monotonic() + 90
                while "listening on" not in log.read_text(errors="replace"):
                    assert proc.poll() is None and time.monotonic() < end, log.read_text(errors="replace")[-2000:]
                    time.sleep(0.05)
                txt = log.read_text(errors="replace")
                assert f", chunk {chunk}\n" in txt, txt
                m_snap = re.search(r"snapshots of (\d+) MiB a slot", txt)
                m_store = re.search(r"reopen drive (\S+): (\d+) conversations", txt)
                assert m_snap and m_store, txt
                snap_mib[chunk] = int(m_snap[1])
                stores[chunk] = (m_store[1], int(m_store[2]))

                if real_model:
                    prompt = ("Read the passage and give the final city only.\n"
                              + ("river mountain forest valley " * 560)
                              + "\nThe final city is LISBON. Name the final city in one word.")
                    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 16,
                            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
                    st, res = http_request(port, "/v1/chat/completions", body)
                    assert st == 200, res
                    outputs[chunk] = res["choices"][0]["message"]["content"]
                else:
                    st, res = http_request(port, "/v1/completions", {"prompt": "c" * 2600, "max_tokens": 4, "temperature": 0})
                    assert st == 200, res
                    outputs[chunk] = res["choices"][0]["text"]
                proc.send_signal(signal.SIGTERM)
                assert proc.wait(timeout=40) == 0
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if real_model:
                    time.sleep(1.5)

        assert snap_mib[4096] > snap_mib[512], snap_mib
        assert stores[512][0] != stores[4096][0] and stores[4096][1] == 0, stores
        assert outputs[512] == outputs[4096], outputs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("server")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--draft", type=Path)
    args = ap.parse_args()

    if args.model is not None:
        assert args.draft is not None, "--draft is required with --model"
        check_ring_reopen_and_answer(args.server, args.model, args.draft, real_model=True)
    else:
        from tiny_checkpoint import write_checkpoint
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ckpt, draft = root / "model", root / "draft"
            ckpt.mkdir()
            draft.mkdir()
            (draft / "sparse-head").mkdir()
            write_checkpoint(ckpt, context=16384)
            check_feed_forwards(args.server, ckpt)
            check_ring_reopen_and_answer(args.server, ckpt, draft, real_model=False)
    print("metal chunk: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
