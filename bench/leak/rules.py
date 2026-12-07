"""The leak test's and the soak gate's rules on recorded /metrics series (docs/memory-tracking.md).

A series is a Prometheus sample name with its labels, model_name dropped: 'ragon:engine_objects{kind="checkpoints"}'.

Counters (what the engine, the runtime and the process hold, counted), judged at idle points only (no request running
or queued: threads, sockets and handlers follow the load while it runs). After the warm-up none may grow.
  - leak test: the value at each measured idle point <= the most it reached at the warm-up's idle points (+10 % for
    the caches below).
  - soak: the most it reaches at the idle points of the second half of the window after warm-up <= the most at those
    of the first half. The caches an option bounds (CACHE_MARKS: the stores, the checkpoints, the embedding and
    grammar caches, the tokens and pages the slots hold) may exceed it by 10 %: they follow which conversations are
    resident, and their cap stops them; every other counter may not exceed it at all.
Memory (bytes the process or the device holds): the least-squares slope after warm-up <= max(2 MiB/h, 0.25 %/h of
the mean). The bound is about 3.6 times the worst slope of the 0.9.10 Windows 8-h soaks (resident +0.49 MB/h,
private +0.58 MB/h under load), so allocator noise passes and a steady leak of a few MB an hour fails.
Reported, never gated: ragon:gpu_memory_used_bytes (every process's use of the device) and the per-slot series.
"""
from __future__ import annotations

import re

SLOPE_FLOOR_BYTES_PER_H = 2 * 1024 * 1024
SLOPE_SHARE_PER_H = 0.0025
WARMUP_S = 3600
MAX_GAP_S = 600

COUNTER_PREFIXES = (
    "ragon:engine_objects",
    "ragon:mem_live_objects",
    "ragon:mem_live_bytes",
    "ragon:gpu_handles",
    "ragon:http_live_objects",
    "ragon:process_threads",
    "ragon:process_open_handles",
    "ragon:grammar_cache",
)
MEMORY_SERIES = ("ragon:process_resident_bytes", "device_bytes")  # device_bytes: mem_live_bytes of device and pool
REPORTED = ("ragon:gpu_memory_used_bytes", "ragon:session_objects")
CACHE_MARKS = (
    "store",
    "checkpoint",
    "embed",
    "prefix_kv",
    "history_tokens",
    "kv_pages_mapped",
    "sessions_owned",
    "grammar_cache",
)
CACHE_TOLERANCE = 0.10
MIN_IDLE_PER_HALF = 3

_LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)')
_LABEL = re.compile(r'(\w+)="([^"]*)"')


def parse_metrics(text: str) -> dict[str, float]:
    """The samples of a /metrics text, keyed by name and labels (model_name dropped, labels in order)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        labels = [(k, v) for k, v in _LABEL.findall(m.group(2) or "") if k != "model_name"]
        key = m.group(1) + ("{" + ",".join(f'{k}="{v}"' for k, v in labels) + "}" if labels else "")
        try:
            out[key] = float(m.group(3))
        except ValueError:
            continue
    device = [v for k, v in out.items() if k.startswith("ragon:mem_live_bytes{") and 'kind="pinned"' not in k]
    if device:
        out["device_bytes"] = sum(device)
    return out


def is_counter(series: str) -> bool:
    return series.startswith(COUNTER_PREFIXES)


def is_cache(series: str) -> bool:
    return any(m in series for m in CACHE_MARKS)


def is_idle(series: dict[str, float]) -> bool:
    """No request running or queued (the scheduler's own gauges)."""
    return series.get("sglang:num_running_reqs", 0.0) == 0 and series.get("sglang:num_queue_reqs", 0.0) == 0


def slope_per_hour(points: list[tuple[float, float]]) -> float:
    """Least-squares slope of (seconds, value) points, per hour; 0 with fewer than two distinct times."""
    n = len(points)
    if n < 2:
        return 0.0
    mx = sum(t for t, _ in points) / n
    my = sum(v for _, v in points) / n
    sxx = sum((t - mx) ** 2 for t, _ in points)
    if sxx == 0:
        return 0.0
    return sum((t - mx) * (v - my) for t, v in points) / sxx * 3600.0


def memory_bound(mean: float) -> float:
    return max(SLOPE_FLOOR_BYTES_PER_H, SLOPE_SHARE_PER_H * mean)


def leak_check(warmup: list[dict[str, float]], measured: list[dict[str, float]]) -> list[str]:
    """The leak test's rule over idle-point snapshots: the counters that grew past the warm-up's most, as lines."""
    grown = []
    keys = sorted({k for snap in warmup + measured for k in snap if is_counter(k)})
    for k in keys:
        ceiling = max((s.get(k, 0.0) for s in warmup), default=0.0)
        if is_cache(k):
            ceiling *= 1 + CACHE_TOLERANCE
        worst = max((s.get(k, 0.0) for s in measured), default=0.0)
        if worst > ceiling:
            values = " ".join(f"{s.get(k, 0.0):.0f}" for s in measured)
            grown.append(f"{k}: warm-up at most {ceiling:.0f}, then {values}")
    return grown


def soak_gate(rows: list[tuple[float, dict[str, float]]], warmup_s: float = WARMUP_S) -> tuple[bool, list[list[str]]]:
    """The soak gate over (seconds since the first request, series) samples: (pass, table rows).

    Table columns: series, rule, first half max / slope, second half max / bound, verdict.
    """
    after = [(t, s) for t, s in rows if t >= warmup_s]
    table: list[list[str]] = []
    if len(after) < 4:
        return False, [["(samples)", "a window after warm-up", f"{len(after)} samples", "at least 4", "FAIL"]]
    ok = True
    times = [t for t, _ in after]
    gaps = [b - a for a, b in zip(times, times[1:])]
    if gaps and max(gaps) > MAX_GAP_S:
        ok = False
        table.append(["(samples)", f"no gap over {MAX_GAP_S} s", f"gap {max(gaps):.0f} s", "", "FAIL"])
    mid = (times[0] + times[-1]) / 2
    idle1 = [s for t, s in after if t <= mid and is_idle(s)]
    idle2 = [s for t, s in after if t > mid and is_idle(s)]
    if min(len(idle1), len(idle2)) < MIN_IDLE_PER_HALF:
        ok = False
        table.append(
            ["(idle points)", f"{MIN_IDLE_PER_HALF} a half at least", f"{len(idle1)}", f"{len(idle2)}", "FAIL"]
        )
    keys = sorted({k for _, s in after for k in s})
    for k in keys:
        if is_counter(k):
            first = max((s.get(k, 0.0) for s in idle1), default=0.0)
            second = max((s.get(k, 0.0) for s in idle2), default=0.0)
            cache = is_cache(k)
            good = second <= first * (1 + CACHE_TOLERANCE) if cache else second <= first
            ok &= good
            rule = "cache: at most +10 % at idle" if cache else "no growth at idle"
            table.append([k, rule, f"{first:.0f}", f"{second:.0f}", "PASS" if good else "FAIL"])
        elif k in MEMORY_SERIES or k.startswith(REPORTED[0]):
            pts = [(t, s[k]) for t, s in after if k in s and s[k] >= 0]
            if len(pts) < 2:
                continue
            mean = sum(v for _, v in pts) / len(pts)
            sl = slope_per_hour(pts)
            bound = memory_bound(mean)
            gated = k in MEMORY_SERIES
            good = sl <= bound or not gated
            ok &= good
            table.append(
                [
                    k,
                    "slope <= max(2 MiB/h, 0.25 %/h)" if gated else "reported",
                    f"{sl / 2**20:+.2f} MiB/h",
                    f"{bound / 2**20:.2f} MiB/h",
                    ("PASS" if good else "FAIL") if gated else "-",
                ]
            )
    return ok, table


def markdown(table: list[list[str]]) -> str:
    head = "| series | rule | first half max / slope | second half max / bound | verdict |\n|---|---|---|---|---|\n"
    return head + "".join("| " + " | ".join(r) + " |\n" for r in table)
