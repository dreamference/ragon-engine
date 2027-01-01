#!/usr/bin/env python3
"""RAGON_STRUCTURED=1 on the Metal server: unset (the Metal default), schema fields are read and not enforced;
with RAGON_STRUCTURED=1, /v1/chat/completions and /v1/responses return conforming JSON and unsupported schemas are
refused with 400 unsupported_json_schema.

    python3 tests/metal_structured_test.py SERVER [--grammar] [--model DIR [--draft DIR]]      (ctest: metal_structured)

Without --grammar the stand-in may lack the grammar library, and then the test is skipped (77). CMake gives --grammar
where RAGON_GRAMMAR is on: a stand-in the library was not linked into fails there.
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
import urllib.error
import urllib.request
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
sys.dont_write_bytecode = True


SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["capital", "verified"],
    "properties": {
        "capital": {"enum": ["Paris", "Lyon"]},
        "verified": {"const": True},
    },
}
BAD_SCHEMA = {"type": "string", "pattern": "^a$"}
PROSE = "Answer in one plain English sentence with NO JSON and NO braces: What is the capital of France?"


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
        return err.code, json.loads(err.read().decode())


def check_conforming(text: str) -> None:
    obj = json.loads(text, parse_float=Decimal)
    assert isinstance(obj, dict) and set(obj) == {"capital", "verified"}, obj
    assert obj["capital"] in ("Paris", "Lyon") and obj["verified"] is True, obj


def start_server(server_bin: str, model_dir: Path, draft_dir: Path | None, real_model: bool, structured: str | None, tmp: Path):
    port = free_port()
    log = tmp / f"serve-{structured or 'off'}.log"
    argv = [server_bin, "--model", str(model_dir), "--port", str(port), "--sessions", "1",
            "--max-context", "16384", "--reopen", "off"]
    if draft_dir is not None:
        argv += ["--draft", str(draft_dir)]
    if not real_model:
        argv += ["--chunk", "64", "--host-reserve-mb", "0", "--admit-reserve-mb", "0"]
    extra = {"RAGON_METAL_ANE": "0", "RAGON_METAL_PROJ": "q4"} if real_model else {"RAGON_METAL_SERVE_HOST_LOOP": "1", "RAGON_METAL_PROJ": "fp8"}
    if structured is not None:
        extra["RAGON_STRUCTURED"] = structured
    out = log.open("w")
    proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, env=clean_env(extra))
    end = time.monotonic() + 90
    while "listening on" not in log.read_text(errors="replace"):
        assert proc.poll() is None and time.monotonic() < end, "no server: " + log.read_text(errors="replace")[-2000:]
        time.sleep(0.05)
    return proc, out, log, port


# The start log's line on an ordinary tools request while structured output is off, in a build without the library too.
TOOLS_OFF = "ordinary tool requests: no grammar, structured output is off (--auto-tool-grammar off)"


def run_case(server_bin: str, model_dir: Path, draft_dir: Path | None, real_model: bool, grammar: bool) -> int:
    chat_body = {
        "messages": [{"role": "user", "content": PROSE}],
        "max_tokens": 1000,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "cap", "strict": True, "schema": SCHEMA}},
    }
    bad_body = {
        "messages": [{"role": "user", "content": "Reply."}],
        "max_tokens": 16,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "bad", "strict": True, "schema": BAD_SCHEMA}},
    }
    resp_body = {
        "input": PROSE,
        "reasoning": {"effort": "none"},
        "max_output_tokens": 1000,
        "temperature": 0,
        "text": {"format": {"type": "json_schema", "name": "cap", "strict": True, "schema": SCHEMA}},
    }

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        # 1. Unset: structured output is off, schema fields are read and not enforced.
        proc, out, log, port = start_server(server_bin, model_dir, draft_dir, real_model, None, tmp)
        try:
            assert "structured output off (the Metal default; RAGON_STRUCTURED=1 turns it on)" in log.read_text()
            assert TOOLS_OFF in log.read_text(), log.read_text()
            st_off, res_off = http_request(port, "/v1/chat/completions", chat_body)
            assert st_off == 200, res_off
            ans_off = res_off["choices"][0]["message"]["content"]
            enforced_when_off = True
            try:
                check_conforming(ans_off)
            except (AssertionError, ValueError):
                enforced_when_off = False
            assert not enforced_when_off, f"schema enforced with RAGON_STRUCTURED unset: {ans_off!r}"
            st_bad_off, _ = http_request(port, "/v1/chat/completions", bad_body)
            assert st_bad_off == 200, st_bad_off
        finally:
            proc.kill()
            proc.wait()
            out.close()
            if real_model:
                time.sleep(1.5)

        # 2. RAGON_STRUCTURED=1: schemas are compiled and enforced.
        proc, out, log, port = start_server(server_bin, model_dir, draft_dir, real_model, "1", tmp)
        try:
            txt = log.read_text()
            if not grammar and "this build has no grammar library (RAGON_GRAMMAR)" in txt:
                assert TOOLS_OFF in txt, txt
                print("metal structured: skipped (RAGON_GRAMMAR=OFF)")
                return 77
            assert "structured output on: " in txt, txt
            st_chat, res_chat = http_request(port, "/v1/chat/completions", chat_body)
            assert st_chat == 200, res_chat
            check_conforming(res_chat["choices"][0]["message"]["content"])

            st_resp, res_resp = http_request(port, "/v1/responses", resp_body)
            assert st_resp == 200, res_resp
            check_conforming(res_resp["output"][0]["content"][0]["text"])

            st_bad_on, err_bad = http_request(port, "/v1/chat/completions", bad_body)
            assert st_bad_on == 400 and err_bad["error"]["code"] == "unsupported_json_schema", (st_bad_on, err_bad)
        finally:
            proc.kill()
            proc.wait()
            out.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("server")
    ap.add_argument("--grammar", action="store_true", help="the build has the grammar library")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--draft", type=Path)
    args = ap.parse_args()

    if args.model is not None:
        rc = run_case(args.server, args.model, args.draft, real_model=True, grammar=True)
    else:
        from tiny_checkpoint import write_checkpoint
        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d)
            write_checkpoint(ckpt, context=16384, metal=True)
            rc = run_case(args.server, ckpt, None, real_model=False, grammar=args.grammar)
    if rc == 0:
        print("metal structured: ok")
    return rc


if __name__ == "__main__":
    sys.exit(main())
