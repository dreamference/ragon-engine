#!/usr/bin/env python3
"""The soak gate (docs/memory-tracking.md, the 0.9.11 plan's leak row): reads soak_sample.py's file, applies
rules.soak_gate after the first hour of traffic, prints the table in Markdown for the soak report and exits 0 (pass)
or 1 (a counter grew, a memory slope is over its bound, or the window was not measured).

    bench/leak/soak_gate.py soak-mem.jsonl [--warmup-s 3600] [--md table.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules  # noqa: E402


def load(path: str) -> list[tuple[float, dict[str, float]]]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "series" in r and r.get("since_first") is not None:
            rows.append((float(r["since_first"]), r["series"]))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples")
    ap.add_argument("--warmup-s", type=float, default=rules.WARMUP_S)
    ap.add_argument("--md", help="also write the table here")
    a = ap.parse_args()
    rows = load(a.samples)
    ok, table = rules.soak_gate(rows, a.warmup_s)
    span = (rows[-1][0] - rows[0][0]) / 3600 if rows else 0
    text = f"Soak memory gate: {'PASS' if ok else 'FAIL'} ({len(rows)} samples over {span:.2f} h)\n\n"
    text += rules.markdown(table)
    print(text)
    if a.md:
        Path(a.md).write_text(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
