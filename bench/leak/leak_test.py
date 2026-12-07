#!/usr/bin/env python3
"""Selftest of bench/leak without a model (ctest leak_rules): the /metrics parser, the leak test's rule, the soak gate's
rules on synthetic 8-hour series, and workload.py end to end against a fake server that holds steady, then one that
keeps one step graph per cycle."""
from __future__ import annotations

import json
import random
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules  # noqa: E402
import workload  # noqa: E402

failures = 0


def check(ok: bool, what: str) -> None:
    global failures
    print(("ok   " if ok else "FAIL ") + what)
    failures += not ok


SAMPLE = """# HELP ragon:mem_live_bytes x
# TYPE ragon:mem_live_bytes gauge
ragon:mem_live_bytes{model_name="m",kind="device",class="weights"} 1000
ragon:mem_live_bytes{model_name="m",kind="pinned",class="other"} 64
ragon:mem_live_bytes{model_name="m",kind="pool",class="embed"} 24
ragon:engine_objects{model_name="m",kind="graphs"} 12
sglang:num_running_reqs{model_name="m"} 0.000000
"""


def test_parse() -> None:
    m = rules.parse_metrics(SAMPLE)
    check(m['ragon:engine_objects{kind="graphs"}'] == 12, "labels kept in order, model_name dropped")
    check(m["device_bytes"] == 1024, "device_bytes: device and pool allocations, pinned host memory apart")
    check(rules.is_idle(m), "idle when nothing runs or waits")


def test_leak_check() -> None:
    steady = [{'ragon:engine_objects{kind="graphs"}': 12, 'ragon:engine_objects{kind="history_tokens"}': 1000}] * 3
    check(rules.leak_check(steady[:2], steady[2:]) == [], "a steady server passes")
    grow = [{'ragon:engine_objects{kind="graphs"}': 12 + i} for i in range(5)]
    out = rules.leak_check(grow[:2], grow[2:])
    check(len(out) == 1 and "graphs" in out[0], "a count that rises every cycle fails, named")
    cache = [{'ragon:engine_objects{kind="history_tokens"}': v} for v in (1000, 1000, 1050, 1080)]
    check(rules.leak_check(cache[:2], cache[2:]) == [], "a cache within 10 % of its warm-up passes")


def series(hours: float, rss_slope_mib_h: float, graphs_leak: bool, gap_at: float | None = None):
    rnd = random.Random(7)
    rows = []
    t = 0.0
    while t <= hours * 3600:
        if gap_at is not None and gap_at <= t < gap_at + 1200:
            t += 60
            continue
        idle = int(t / 60) % 30 < 2  # the driver drains for two minutes every half hour
        h = t / 3600
        s = {
            "sglang:num_running_reqs": 0.0 if idle else 2.0,
            "sglang:num_queue_reqs": 0.0,
            "ragon:process_resident_bytes": 900 * 2**20 + rss_slope_mib_h * 2**20 * h + rnd.uniform(-3, 3) * 2**20,
            "device_bytes": 70 * 2**30 + (0 if idle else 2**20),
            'ragon:engine_objects{kind="graphs"}': 40 + (int(h * 10) if graphs_leak else 0) + (0 if idle else 3),
            'ragon:engine_objects{kind="history_tokens"}': 60000 + rnd.uniform(-2000, 2000),
            "ragon:process_threads": 12 if idle else 12 + rnd.randint(0, 4),
            "ragon:gpu_memory_used_bytes": 100 * 2**30 + rnd.uniform(-1, 1) * 2**30,
        }
        rows.append((t, s))
        t += 60
    return rows


def test_soak_gate() -> None:
    ok, table = rules.soak_gate(series(8, 0.3, False))
    check(ok, "8 h with allocator noise and a stationary load: PASS")
    if not ok:
        print(rules.markdown(table))
    ok, table = rules.soak_gate(series(8, 5.0, False))
    check(not ok and any("resident" in r[0] and r[-1] == "FAIL" for r in table), "resident +5 MiB/h: FAIL, named")
    ok, table = rules.soak_gate(series(8, 0.3, True))
    check(not ok and any("graphs" in r[0] and r[-1] == "FAIL" for r in table), "a graph count that rises: FAIL, named")
    ok, table = rules.soak_gate(series(8, 0.3, False, gap_at=4 * 3600))
    check(not ok and table[0][0] == "(samples)", "a 20-minute gap in the samples: FAIL as unmeasured")
    ok, _ = rules.soak_gate(series(0.9, 0.3, False))
    check(not ok, "nothing after the warm-up: FAIL")


class Fake(BaseHTTPRequestHandler):
    leak = False
    cycles = 0

    def log_message(self, *a) -> None:
        pass

    def do_GET(self) -> None:
        graphs = 40 + (Fake.cycles if Fake.leak else 0)
        body = (
            f'ragon:engine_objects{{model_name="m",kind="graphs"}} {graphs}\n'
            f'ragon:http_live_objects{{model_name="m",kind="handlers"}} 1\n'
            f'ragon:process_resident_bytes{{model_name="m"}} 1000\n'
            f'sglang:num_running_reqs{{model_name="m"}} 0\nsglang:num_queue_reqs{{model_name="m"}} 0\n'
        ).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if req.get("tool_choice") == "required":  # the last request of a cycle
            Fake.cycles += 1
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                self.wfile.write(b'data: {"choices":[]}\n\n')
            except OSError:
                pass
            return
        body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_workload(leak: bool) -> int:
    Fake.leak, Fake.cycles = leak, 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as d:
        argv = sys.argv
        sys.argv = ["workload.py", "--url", f"http://127.0.0.1:{srv.server_port}", "--warmup", "1", "--cycles", "2",
                    "--sessions", "1", "--out", str(Path(d) / "leak.jsonl")]
        try:
            return workload.main()
        finally:
            sys.argv = argv
            srv.shutdown()


def test_workload() -> None:
    check(run_workload(False) == 0, "workload.py: a server that holds steady passes")
    check(run_workload(True) == 1, "workload.py: a server that keeps a graph a cycle fails")


if __name__ == "__main__":
    test_parse()
    test_leak_check()
    test_soak_gate()
    test_workload()
    print("ALL OK" if not failures else f"FAILED ({failures})")
    sys.exit(1 if failures else 0)
