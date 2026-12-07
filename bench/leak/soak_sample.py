#!/usr/bin/env python3
"""The soak's memory sampler (docs/memory-tracking.md): runs beside any soak driver, scrapes the server's /metrics every
--every seconds (60 by default) and appends one JSON line per sample: the time, the seconds since the first request
the server counted, and every series rules.py tracks or reports. soak_gate.py reads the file.

    bench/leak/soak_sample.py --url http://127.0.0.1:8300 --out soak-mem.jsonl [--hours 8.5]

A scrape that fails is written as {"t": ..., "error": "..."} and the sampler goes on; the gate counts the gap. The
same scrape works on every platform: the server reports its own resident memory, threads and handles.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules  # noqa: E402

KEEP = rules.COUNTER_PREFIXES + rules.MEMORY_SERIES + rules.REPORTED + (
    "sglang:num_running_reqs",
    "sglang:num_queue_reqs",
    "sglang:e2e_request_latency_seconds_count",
)


def scrape(url: str, timeout: float) -> dict[str, float]:
    with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=timeout) as r:
        series = rules.parse_metrics(r.read().decode("utf-8", "replace"))
    return {k: v for k, v in series.items() if k.startswith(KEEP)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8300")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=60)
    ap.add_argument("--hours", type=float, default=8.5, help="stop after this long (the soak's length and a margin)")
    a = ap.parse_args()
    end = time.time() + a.hours * 3600
    first_request = None
    with open(a.out, "a") as out:
        while time.time() < end:
            t = time.time()
            try:
                s = scrape(a.url, timeout=min(30, a.every))
                if first_request is None and s.get("sglang:e2e_request_latency_seconds_count", 0) > 0:
                    first_request = t
                row = {"t": t, "since_first": t - first_request if first_request else None, "series": s}
            except Exception as e:  # the server busy or restarting: written, counted by the gate as a gap
                row = {"t": t, "error": str(e)[:200]}
            out.write(json.dumps(row) + "\n")
            out.flush()
            time.sleep(max(0.0, a.every - (time.time() - t)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
