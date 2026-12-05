#!/usr/bin/env python3
"""The pass rule of the serving gate (docs/serving-gate.md), on the records gate.py writes.

    passrule.py SUMMARY [--previous PREVIOUS_SUMMARY]

Prints one line per check and exits 1 when any check fails. gate.py calls evaluate() itself; this command
re-evaluates a recorded run, for instance against another previous release.

The rule, as the document writes it:
  - every greedy output equal to the previous release (L1-L4, P2, P3);
  - L1 and L2 throughput at or above the previous median minus its spread;
  - L4 time to first token within the release plan's bar (no bar yet: the number is reported);
  - P1-P4 as the table writes them, without exception;
  - no step froze: no gap over 30 s in the 0.5 s samples or the server's /health, no step killed by its watchdog.
Two checks hold with or without a previous release: the repetitions of a load give equal outputs, and every server
the gate started loaded the sparse drafter head (production's head; a run without it is not comparable).
A run without --previous is a baseline: the comparisons with the previous release read "not compared", every other
check is enforced.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys

FLOOR_MB = 8192
STREAMS = (4, 8, 16)
L2 = [f"L2-{n}-{m}" for n in STREAMS for m in ("cold", "warm")]
LOADS = ["L3", "L4", "L1"] + L2
OUTPUT_STEPS = LOADS + ["P2", "P3"]
STEPS = LOADS + ["P1", "P2", "P3", "P4"]
THROUGHPUT = {"L1": ("stream_decode_tps_mean",)}
THROUGHPUT.update({s: ("stream_decode_tps_mean", "aggregate_e2e_tps") for s in L2})
REPORTED = {"L3": ("cold_start_s",), "L4": ("ttft_s",)}
P4_ADMIT_S = 10.0
FREEZE_S = 30            # a gap without an answer from the box or the server longer than this is a freeze (R84)
L1_SPREAD_RERUN = 0.05   # an L1 spread above 5% of its median is run once more


def stats(values):
    vs = [v for v in values if v is not None]
    if not vs:
        return {"values": values, "median": None, "spread": None}
    return {"values": values, "median": round(statistics.median(vs), 3), "spread": round(max(vs) - min(vs), 3)}


def loads(records):
    """Median and spread of every number the gate reports, per load."""
    out = {}
    for step in LOADS + ["P4"]:
        keys = THROUGHPUT.get(step, ()) + REPORTED.get(step, ())
        if step in THROUGHPUT:
            keys += ("ttft_median_s", "ttft_max_s")
        if step == "P4":
            keys = ("stream_decode_tps_mean", "admitted_after_s")
        recs = [r for r in records.get(step) or [] if r.get("done")]
        out[step] = {k: stats([r.get(k, (r.get("metrics") or {}).get(k)) for r in recs]) for k in keys}
    return out


def diff(a, b):
    """Keys whose outputs differ, and keys present in only one of the two."""
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def evaluate(records, previous=None, reps=3):
    """The checks, as a list of {name, ok, detail}; ok is True, False, or None for "not compared"."""
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": ok, "detail": detail})

    for step in STEPS:
        recs = records.get(step) or []
        done = [r for r in recs if r.get("done")]
        add(f"{step} ran {reps} times", len(done) == reps, f"{len(done)} of {reps}")

    servers = [(s, r.get("rep"), r["server"]) for s in STEPS for r in records.get(s) or [] if r.get("server")]
    nosparse = [f"{s}#{rep}" for s, rep, srv in servers if not srv.get("sparse_head")]
    add("every server loaded the sparse drafter head", bool(servers) and not nosparse,
        f"{len(servers)} servers" + (f"; without it: {', '.join(nosparse)}" if nosparse else ""))

    for step in OUTPUT_STEPS:
        recs = [r for r in records.get(step) or [] if r.get("done")]
        if len(recs) < 2:
            continue
        first = recs[0].get("outputs") or {}
        bad = {r["rep"]: diff(first, r.get("outputs") or {}) for r in recs[1:]}
        if step == "P2":   # the ballast refuses a different set of requests each time: compare the common ones
            bad = {r["rep"]: [k for k in set(first) & set(r.get("outputs") or {}) if first[k] != r["outputs"][k]]
                   for r in recs[1:]}
        bad = {k: v for k, v in bad.items() if v}
        add(f"{step} outputs equal across repetitions", not bad,
            "; ".join(f"rep {k}: {', '.join(sorted(v)[:6])}" for k, v in bad.items()))

    ref = (previous or {}).get("reference_outputs") or {}
    for step in OUTPUT_STEPS:
        recs = [r for r in records.get(step) or [] if r.get("done")]
        if not recs:
            continue
        if step not in ref:
            add(f"{step} outputs equal to the previous release", None, "not compared")
            continue
        bad, compared = [], 0
        for r in recs:
            mine = r.get("outputs") or {}
            # P2's ballast refuses a different set each run (one run finished 11 of 16 turns, the next a different
            # 11): a turn either run refused has nothing to compare, so P2 compares the turns both runs finished.
            keys = set(mine) & set(ref[step]) if step == "P2" else set(mine) | set(ref[step])
            compared += len(keys)
            bad += [f"{k}#{r['rep']}" for k in sorted(keys) if mine.get(k) != ref[step].get(k)]
        if not compared:
            add(f"{step} outputs equal to the previous release", None, "not compared: no turn finished in both runs")
            continue
        add(f"{step} outputs equal to the previous release", not bad, ", ".join(bad[:8]))

    mine_loads = loads(records)
    prev_loads = (previous or {}).get("loads") or {}
    for step, keys in THROUGHPUT.items():
        for k in keys:
            cur = (mine_loads.get(step) or {}).get(k) or {}
            old = (prev_loads.get(step) or {}).get(k) or {}
            name = f"{step} {k} at or above the previous median minus spread"
            if old.get("median") is None:
                add(name, None, f"not compared (median {cur.get('median')})")
                continue
            bar = round(old["median"] - (old.get("spread") or 0), 3)
            ok = cur.get("median") is not None and cur["median"] >= bar
            add(name, ok, f"median {cur.get('median')} (spread {cur.get('spread')}) against {bar}")
    l1 = (mine_loads.get("L1") or {}).get("stream_decode_tps_mean") or {}
    if l1.get("median"):
        over = l1["spread"] / l1["median"]
        add("L1 spread within 5% of its median", True if over <= L1_SPREAD_RERUN else None,
            f"{100 * over:.1f}%" + ("" if over <= L1_SPREAD_RERUN else "; reported, the bar is median minus spread"))

    l4 = (mine_loads.get("L4") or {}).get("ttft_s") or {}
    add("L4 time to first token after an hour idle", None,
        f"median {l4.get('median')} s, spread {l4.get('spread')} s; no bar in the release plan, reported")

    # R84, the box must not freeze: no step's sampler or /health went more than FREEZE_S without an answer, and no
    # step had to be killed by the watchdog. Steps recorded before the freeze watch existed carry neither figure.
    for step in STEPS:
        for r in records.get(step) or []:
            for name, check in (r.get("gpu_release") or {}).items():
                add(f"{step}#{r.get('rep')} {name} VRAM and GTT returned to baseline", check["ok"],
                    f"after {check.get('after')}")
            gaps = {"idle sampler": (r.get("idle_memory") or {}).get("sample_gap_max_s"), "sampler": (r.get("memory") or {}).get("sample_gap_max_s"),
                    "/health": (r.get("server") or {}).get("health_gap_max_s")}
            if all(v is None for v in gaps.values()) and not r.get("watchdog"):
                continue
            frozen = [f"{k} {v} s" for k, v in gaps.items() if v is not None and v > FREEZE_S]
            add(f"{step}#{r.get('rep')} no freeze (no gap over {FREEZE_S} s, no watchdog kill)",
                not frozen and not r.get("watchdog"),
                "; ".join(frozen + ([r["watchdog"]] if r.get("watchdog") else [])) or
                ", ".join(f"{k} {v} s" for k, v in gaps.items() if v is not None))

    for r in records.get("P1") or []:
        for c in r.get("refusals") or []:
            ok = c.get("exit") == 3 and bool(c.get("reason")) and not c.get("loading_seen")
            add(f"P1#{r['rep']} {c.get('case')}: exit 3 with the reason before loading", ok,
                f"exit {c.get('exit')} after {c.get('seconds')} s; {c.get('reason') or 'no reason printed'}"
                + ("; it started loading" if c.get("loading_seen") else ""))
        if not r.get("refusals"):
            add(f"P1#{r.get('rep')} refusals recorded", False, "none")

    unloaded = {r["rep"]: r.get("outputs") or {} for r in records.get("L2-8-cold") or []}
    for r in records.get("P2") or []:
        rep, p = r["rep"], r.get("probe") or {}
        add(f"P2#{rep} a new request is refused with 503 host_memory_low and Retry-After",
            p.get("status") == 503 and p.get("code") == "host_memory_low" and bool(p.get("retry_after")),
            f"probe status {p.get('status')}, code {p.get('code')}, Retry-After {p.get('retry_after')}")
        if "streams_across_pressure" in r:
            add(f"P2#{rep} a running stream finished across the admission threshold", r["streams_across_pressure"] > 0,
                f"{r['streams_across_pressure']} streams")
        other = r.get("other_errors") or []
        add(f"P2#{rep} every request finished or was refused with host_memory_low", not other and r.get("turns_accounted", True),
            f"{len(r.get('outputs') or {})} finished, {r.get('refused', 0)} refused" +
            (f"; other errors: {'; '.join(other[:3])}" if other else ""))
        base = unloaded.get(rep)
        if base is None:
            add(f"P2#{rep} finished requests equal to the unloaded run", False, "no unloaded L2-8-cold run")
        else:
            bad = [k for k in r.get("outputs") or {} if r["outputs"][k] != base.get(k)]
            add(f"P2#{rep} finished requests equal to the unloaded run", not bad, ", ".join(bad[:8]))
        add(f"P2#{rep} /health answered throughout", r.get("health_failures") == 0 and r.get("health_checks", 0) > 0,
            f"{r.get('health_failures')} failures in {r.get('health_checks')} checks")
        add(f"P2#{rep} the memory guard never fired", r.get("guard_fired") is False, r.get("guard_line") or "")
        m = r.get("mem_available_mb_min")
        add(f"P2#{rep} MemAvailable never below {FLOOR_MB} MB", m is not None and m >= FLOOR_MB, f"minimum {m} MB")

    unloaded = {r["rep"]: r.get("outputs") or {} for r in records.get("L2-16-warm") or []}
    for r in records.get("P3") or []:
        rep = r["rep"]
        if "kv_reclaims" in r:
            add(f"P3#{rep} reclaimed KV pages under pressure", r["kv_reclaims"] > 0, f"{r['kv_reclaims']} reclaims")
        add(f"P3#{rep} no request failed", r.get("errors") == 0, f"{r.get('errors')} errors")
        evicted = r.get("kv_session_evictions") if "kv_reclaims" in r else r.get("evictions")
        add(f"P3#{rep} sessions were evicted (LRU)", (evicted or 0) > 0, f"{evicted} evictions")
        base = unloaded.get(rep)
        bad = diff(base, r.get("outputs") or {}) if base is not None else ["no unloaded L2-16-warm run"]
        add(f"P3#{rep} outputs equal to the unloaded run", not bad, ", ".join(bad[:8]))

    l1 = (mine_loads.get("L1") or {}).get("stream_decode_tps_mean") or {}
    for r in records.get("P4") or []:
        rep, t = r["rep"], r.get("admitted_after_s")
        add(f"P4#{rep} requests admitted again within {P4_ADMIT_S:.0f} s", t is not None and t <= P4_ADMIT_S,
            f"{t} s after the ballast was released")
        v = (r.get("metrics") or {}).get("stream_decode_tps_mean")
        if l1.get("median") is None:
            add(f"P4#{rep} L1 back within its spread", False, "no L1 median")
        else:
            bar = round(l1["median"] - l1["spread"], 3)
            add(f"P4#{rep} L1 back within its spread", v is not None and v >= bar,
                f"decode {v} tok/s against {bar} (L1 median {l1['median']}, spread {l1['spread']})")
    return checks


def verdict(checks):
    return all(c["ok"] is not False for c in checks)


def agreement(checks):
    """Whether the outputs agreed with the previous release: True, False or "not compared"."""
    cs = [c for c in checks if c["name"].endswith("equal to the previous release")]
    if not cs or all(c["ok"] is None for c in cs):
        return "not compared"
    return all(c["ok"] is not False for c in cs)


def render(checks):
    mark = {True: "pass", False: "FAIL", None: "info"}
    return "\n".join(f"{mark[c['ok']]:4}  {c['name']}" + (f": {c['detail']}" if c["detail"] else "") for c in checks)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary")
    ap.add_argument("--previous")
    a = ap.parse_args(argv)
    with open(a.summary) as f:
        s = json.load(f)
    prev = None
    if a.previous:
        with open(a.previous) as f:
            prev = json.load(f)
    checks = evaluate(s["records"], prev, s.get("repetitions", 3))
    print(render(checks))
    ok = verdict(checks)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
