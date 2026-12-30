#!/usr/bin/env python3
"""Tests for the replay's record of how an answer ended (no GPU, no model): a stand-in server ends each turn in one way.

    python3 bench/replay/replay_test.py
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay  # noqa: E402

CAP = {"incomplete_details": {"reason": "max_output_tokens"}}
LOOP = {"stop_reason": "repetition"}
# What the turn is, its last event, the response's own fields, and whether it counts as an answer of the asked length.
ENDS = {
    "cut": ("response.incomplete", {"status": "incomplete", **CAP}, True),
    "cut, older engine": ("response.completed", {"status": "incomplete", **CAP}, True),
    "finished": ("response.completed", {"status": "completed"}, True),
    "repetition": ("response.incomplete",
                   {"status": "incomplete", "incomplete_details": {"reason": "repetition"}, **LOOP}, False),
    "repetition reported as completed": ("response.completed", {"status": "completed", **LOOP}, False),
    "no reason": ("response.incomplete", {"status": "incomplete"}, False),
}


class StandIn(BaseHTTPRequestHandler):
    def do_GET(self):  # /metrics, nothing counted
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        kind, fields, _ = ENDS[body["instructions"]]
        usage = {"input_tokens": 40, "output_tokens": 6}
        self.send_response(200)
        self.end_headers()
        for event in ({"type": "response.output_text.delta", "delta": "x"},
                      {"type": kind, "response": {"id": "r", "usage": usage, **fields}}):
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")

    def log_message(self, *_):
        pass


class HowATurnEnded(unittest.TestCase):
    def test_only_a_finished_or_a_capped_answer_counts(self):
        server = HTTPServer(("127.0.0.1", 0), StandIn)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        asked = {"usage": {"input_tokens": 40, "output_tokens": 6}, "input": []}
        with tempfile.TemporaryDirectory() as d:
            tools, out = os.path.join(d, "tools.json"), os.path.join(d, "out.jsonl")
            with open(tools, "w") as f:
                f.write("[]")
            argv = ["replay.py", "--url", f"http://127.0.0.1:{server.server_port}", "--tools", tools, "--out", out, *ENDS]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(replay, "parse_rollout", lambda path: (path, [asked])), \
                    contextlib.redirect_stdout(io.StringIO()):
                replay.main()
            with open(out) as f:
                records = [json.loads(line) for line in f]
        turns = {r["session"]: r for r in records if not r.get("summary")}
        self.assertEqual(set(turns), set(ENDS))
        for name, (event, fields, counts) in ENDS.items():
            with self.subTest(name):
                reason = fields.get("incomplete_details", {}).get("reason") or fields.get("stop_reason")
                self.assertEqual(turns[name]["end"], {"event": event, "status": fields["status"], "reason": reason})
                self.assertEqual(turns[name]["out"], 6)
                self.assertEqual("error" not in turns[name], counts, turns[name].get("error"))
        summary, = [r for r in records if r.get("summary")]
        self.assertEqual((summary["requests"], summary["errors"]), (6, 3))


if __name__ == "__main__":
    unittest.main()
