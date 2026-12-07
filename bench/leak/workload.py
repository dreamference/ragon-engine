#!/usr/bin/env python3
"""The leak test against a running ragon-serve (docs/memory-tracking.md): identical cycles of every request shape that
creates and drops state, an idle-point snapshot of /metrics after each, and the rule of rules.leak_check: after the
warm-up cycles no counter may grow.

One cycle:
  sessions   SESSIONS new conversations, each with its own prompt_cache_key, two turns each (slots taken, evicted)
  forks      one conversation asked with n=2 (BATCHING P4d: the second choice is a fork of the first's session)
  abort      a stream the client drops after its first event, and a request it drops before any event
  compact    a keyed conversation continued with its history replaced by a summary (a compacted conversation resumed)
  grammar    a response_format json_schema request and a forced tool call (structured output: grammars, constraints)
  images     with --images: a request with a small generated PNG (the embedding cache, the decode buffers)
--metal leaves out forks, grammars and images, which the Metal server refuses.

    bench/leak/workload.py --url http://127.0.0.1:8300 [--warmup 2] [--cycles 6] [--images] [--out leak.jsonl]

Exit 0 when nothing grew, 1 with the grown series named (their class or kind is the leak's), 2 when the server never
went idle or has no leak-tracking gauges (a build before them).
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import socket
import struct
import sys
import time
import urllib.parse
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules  # noqa: E402

NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


class Server:
    def __init__(self, url: str, timeout: float = 600):
        u = urllib.parse.urlparse(url)
        self.host, self.port, self.timeout = u.hostname or "127.0.0.1", u.port or 80, timeout

    def request(self, path: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, str]:
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            data = json.dumps(body).encode() if body is not None else None
            h = {"Content-Type": "application/json"} if data else {}
            h.update(headers or {})
            c.request("POST" if data else "GET", path, body=data, headers=h)
            r = c.getresponse()
            return r.status, r.read().decode("utf-8", "replace")
        finally:
            c.close()

    def chat(self, messages: list, **extra) -> dict:
        body = {"messages": messages, "max_tokens": 16, "temperature": 0, **NO_THINK, **extra}
        status, text = self.request("/v1/chat/completions", body)
        if status != 200:
            raise RuntimeError(f"chat: HTTP {status}: {text[:200]}")
        return json.loads(text)

    def drop(self, messages: list, after_first_event: bool) -> None:
        """A streamed request the client closes: after its first event, or 50 ms after sending it."""
        body = json.dumps({"messages": messages, "max_tokens": 256, "temperature": 0, "stream": True, **NO_THINK})
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        try:
            s.sendall(
                (
                    f"POST /v1/chat/completions HTTP/1.1\r\nHost: {self.host}\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n{body}"
                ).encode()
            )
            if after_first_event:
                buf = b""
                while b"data:" not in buf:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
            else:
                time.sleep(0.05)
        finally:
            s.close()

    def metrics(self) -> dict[str, float]:
        status, text = self.request("/metrics")
        if status != 200:
            raise RuntimeError(f"/metrics: HTTP {status}")
        return rules.parse_metrics(text)


def text_block(tag: str, lines: int = 60) -> str:
    return "\n".join(f"def {tag}_f{i}(x):\n    return x * {i} + {len(tag)}" for i in range(lines))


def tiny_png(seed: int) -> str:
    """A 32x32 RGB PNG whose colour depends on seed, as a data URL."""
    w = h = 32
    raw = b"".join(b"\x00" + bytes([(seed * 37) % 256, (x * 8) % 256, 128]) * 1 * w for x in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def cycle(srv: Server, n: int, sessions: int, images: bool, metal: bool = False) -> None:
    for k in range(sessions):  # sessions: new keyed conversations, two turns each
        tag = f"leak{n}s{k}"
        msgs = [
            {"role": "system", "content": f"Session {tag}. Answer in one short line.\n" + text_block(tag)},
            {"role": "user", "content": f"Which {tag} function returns the most for x = 3?"},
        ]
        r = srv.chat(msgs, prompt_cache_key=tag)
        msgs += [{"role": "assistant", "content": r["choices"][0]["message"].get("content") or ""}]
        msgs += [{"role": "user", "content": "And for x = 4?"}]
        srv.chat(msgs, prompt_cache_key=tag)
    fork = [{"role": "user", "content": "Name two prime numbers.\n" + text_block(f"fork{n}", 20)}]
    if not metal:  # Metal refuses n > 1
        srv.chat(fork, n=2, temperature=0.7, seed=n)  # forks
    srv.drop([{"role": "user", "content": "Count from one to two hundred."}], after_first_event=True)  # abort
    srv.drop([{"role": "user", "content": "Summarise:\n" + text_block(f"abort{n}", 200)}], after_first_event=False)
    key = f"leak{n}c"  # compact: a conversation, then the same key with its history replaced by a summary
    long = [
        {"role": "system", "content": "You review code.\n" + text_block(key, 80)},
        {"role": "user", "content": "What does the last function return for x = 1?"},
    ]
    r = srv.chat(long, prompt_cache_key=key)
    msg = r["choices"][0]["message"]
    srv.chat(
        [
            {"role": "system", "content": "You review code. Summary so far: eighty small linear functions."},
            {"role": "user", "content": "Summary of your last answer: " + (msg.get("content") or "")},
            {"role": "user", "content": "Go on."},
        ],
        prompt_cache_key=key,
    )
    if metal:  # Metal refuses structured output and images
        return
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}
    srv.chat(  # grammar: a JSON schema, then a forced tool call
        [{"role": "user", "content": f"What is {n} + 2? Answer in JSON."}],
        response_format={"type": "json_schema", "json_schema": {"name": "a", "schema": schema}},
    )
    tool = {
        "type": "function",
        "function": {
            "name": "add",
            "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
        },
    }
    srv.chat([{"role": "user", "content": f"Add {n} and 3."}], tools=[tool], tool_choice="required")
    if images:
        srv.chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": tiny_png(n)}},
                        {"type": "text", "text": "What colour is it?"},
                    ],
                }
            ]
        )


def idle_snapshot(srv: Server, timeout_s: float = 120) -> dict[str, float]:
    """/metrics once nothing runs or waits and every dropped request's handler is gone (2 s steady)."""
    end = time.time() + timeout_s
    last = None
    while time.time() < end:
        m = srv.metrics()
        if rules.is_idle(m):
            if last is not None and all(
                m.get(k) == last.get(k) for k in m if k.startswith(("ragon:http_live_objects", "ragon:engine_objects"))
            ):
                return m
            last = m
        else:
            last = None
        time.sleep(1)
    raise TimeoutError("the server did not go idle")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8300")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--cycles", type=int, default=6)
    ap.add_argument("--sessions", type=int, default=6, help="new keyed conversations a cycle (above --sessions evicts)")
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--metal", action="store_true", help="the Metal server: no forks, grammars or images (refused)")
    ap.add_argument("--out", default="leak.jsonl", help="every snapshot, one JSON line each")
    a = ap.parse_args()
    srv = Server(a.url)
    first = idle_snapshot(srv)
    gauge = "ragon:process_threads" if a.metal else "ragon:engine_objects"  # Metal exports the process series only
    if not any(k.startswith(gauge) for k in first):
        print(f"the server has no leak-tracking gauges ({gauge}): a build before them", file=sys.stderr)
        return 2
    snaps: list[dict[str, float]] = []
    with open(a.out, "w") as out:
        out.write(json.dumps({"cycle": "start", "t": time.time(), "metrics": first}) + "\n")
        for n in range(a.warmup + a.cycles):
            t0 = time.time()
            cycle(srv, n, a.sessions, a.images, a.metal)
            try:
                snap = idle_snapshot(srv)
            except TimeoutError as e:
                print(f"cycle {n}: {e}", file=sys.stderr)
                return 2
            snaps.append(snap)
            out.write(json.dumps({"cycle": n, "warmup": n < a.warmup, "t": time.time(), "metrics": snap}) + "\n")
            out.flush()
            print(
                f"cycle {n}{' (warm-up)' if n < a.warmup else ''}: {time.time() - t0:.1f} s, "
                f"resident {snap.get('ragon:process_resident_bytes', -1) / 2**20:.0f} MiB, "
                f"device {snap.get('device_bytes', -1) / 2**20:.0f} MiB, "
                f"graphs {snap.get('ragon:engine_objects{kind=\"graphs\"}', -1):.0f}",
                flush=True,
            )
    grown = rules.leak_check(snaps[: a.warmup], snaps[a.warmup :])
    for line in grown:
        print("GREW " + line)
    print("PASS: no counter grew after the warm-up" if not grown else f"FAIL: {len(grown)} series grew")
    return 1 if grown else 0


if __name__ == "__main__":
    sys.exit(main())
