#!/usr/bin/env python3
"""The pass rule of the serving gate (docs/serving-gate.md), on the records gate.py writes.

    passrule.py SUMMARY [--previous PREVIOUS_SUMMARY]

Prints one line per check and exits 1 when any check fails. gate.py calls evaluate() itself; this command
re-evaluates a recorded run, for instance against another previous release.

The rule, as the document writes it:
  - every greedy output equal to the previous release (L1-L4, P2, P3);
  - L1 and L2 throughput at or above the previous median minus its spread, with no request refused or failed (P4 too);
  - L4 time to first token within the release plan's bar (no bar yet: the number is reported);
  - P1-P4 as the table writes them, without exception; P4's decode at or above the L1 bar (p4_bar).
Every L1 and P2+P4 server must start with the prefix KV store it asked for (store_line): a server that got less is a
setup fault, which gate.py re-runs once; one left in the records makes the run SETUP FAULT, neither PASS nor FAIL.
Two checks hold with or without a previous release: the repetitions of a load give equal outputs, and every server
the gate started loaded the sparse drafter head (production's head; a run without it is not comparable).
A run without --previous is a baseline: the comparisons with the previous release read "not compared", every other
check is enforced.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys

FLOOR_MB = 8192
# Mac P2 (owner ruling 12-08): the engine's own swap, beyond what the ballast alone swaps beside the idle server in the
# same session (on studio-1, macOS 27.2, that control alone swapped +8,075 MB), may be at most Ragon's 2 GiB watchdog.
SWAP_OWN_MB = 2048
STREAMS = (4, 8, 16)
L2 = [f"L2-{n}-{m}" for n in STREAMS for m in ("cold", "warm")]
LOADS = ["L3", "L4", "L1"] + L2
OUTPUT_STEPS = LOADS + ["P2", "P3"]
STEPS = LOADS + ["P1", "P2", "P3", "P4"]
THROUGHPUT = {"L1": ("stream_decode_tps_mean",)}
THROUGHPUT.update({s: ("stream_decode_tps_mean", "aggregate_e2e_tps") for s in L2})
REPORTED = {"L3": ("cold_start_s",), "L4": ("ttft_s",)}
P4_ADMIT_S = 10.0
FREEZE_S = 30.0          # a gap between two memory samples (taken every 0.5 s) above this is a freeze
L1_SPREAD_RERUN = 0.05   # an L1 spread above 5% of its median is run once more
# P4's bar is the L1 median minus the larger of the L1 spread and this share of the median. The spread of three
# fresh-server L1 runs was 0.01 tok/s on Windows (one run on the Mac), while the same build's decode after pressure
# measured 1.2 % below its L1 median there; GB10 across nine servers spread 0.85 %.
P4_FLOOR_SHARE = 0.02
STORE_STEPS = ("L1", "P2")   # the servers that must hold the full prefix KV store (P4 runs on P2's)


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


STORE_RE = re.compile(r"^prefix KV store: (?:(?P<mb>\d+) MB of (?P<asked>\d+) asked|off \((?P<free>\d+) MB free"
                      r".*?(?P<asked_off>\d+) asked\))", re.M)


def store_line(log_text):
    """The prefix KV store a server started with, from its log line: {mb, asked, line}; None when the server prints
    no such line (Metal has no prefix KV store)."""
    m = STORE_RE.search(log_text or "")
    if not m:
        return None
    line = log_text[m.start():].split("\n", 1)[0].strip()
    if m["mb"] is not None:
        return {"mb": int(m["mb"]), "asked": int(m["asked"]), "line": line}
    return {"mb": 0, "asked": int(m["asked_off"]), "line": line}


def store_short(rec):
    """Whether a record's server got a smaller prefix KV store than it asked for."""
    st = (rec.get("server") or {}).get("store")
    return bool(st) and st["mb"] < st["asked"]


def p4_bar(l1_values):
    """P4's bar from the L1 runs: median minus max(spread, P4_FLOOR_SHARE of the median), and the old bar (median
    minus spread) printed beside it for 0.9.10."""
    st = stats(l1_values)
    if st["median"] is None:
        return None
    floor = round(P4_FLOOR_SHARE * st["median"], 3)
    slack = max(st["spread"], floor)
    return {"n": len([v for v in l1_values if v is not None]), "median": st["median"], "spread": st["spread"],
            "floor": floor, "used": "spread" if st["spread"] >= floor else f"{100 * P4_FLOOR_SHARE:g} % floor",
            "bar": round(st["median"] - slack, 3), "old_bar": round(st["median"] - st["spread"], 3)}


def diff(a, b):
    """Keys whose outputs differ, and keys present in only one of the two."""
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def reference(records, step, rep):
    """The unloaded run of `step` that P2 or P3 of repetition `rep` is compared with, and its repetition: the
    repetition's own run, else the first repetition's (the Mac rows run the unloaded load once per build; greedy
    unloaded outputs are equal across repetitions, which "outputs equal across repetitions" checks). (None, None)
    when the run has none."""
    runs = {r["rep"]: r.get("outputs") or {} for r in records.get(step) or []}
    if rep in runs:
        return runs[rep], rep
    if runs:
        return runs[min(runs)], min(runs)
    return None, None


def evaluate(records, previous=None, reps=3, steps=None):
    """The checks, as a list of {name, ok, detail}; ok is True, False, or None for "not compared" and for a step the
    run left out (gate.py --steps; `steps` the records it planned, None for all)."""
    checks = []

    def add(name, ok, detail="", fault=False):
        checks.append({"name": name, "ok": ok, "detail": detail, **({"fault": True} if fault else {})})

    for step in STEPS:
        recs = records.get(step) or []
        done = [r for r in recs if r.get("done")]
        if steps is not None and step not in steps and not recs:
            add(f"{step} ran {reps} times", None, "not run (left out of this run's steps)")
            continue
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

    for r in records.get("P1") or []:
        for c in r.get("refusals") or []:
            ok = c.get("exit") == 3 and bool(c.get("reason")) and not c.get("loading_seen")
            add(f"P1#{r['rep']} {c.get('case')}: exit 3 with the reason before loading", ok,
                f"exit {c.get('exit')} after {c.get('seconds')} s; {c.get('reason') or 'no reason printed'}"
                + ("; it started loading" if c.get("loading_seen") else ""))
        if not r.get("refusals"):
            add(f"P1#{r.get('rep')} refusals recorded", False, "none")

    # A speed row measures the requests that ran, so a refused or failed one fails it (12-10, mini-2: L1 passed with
    # 12 of 16 turns refused with host_memory_low and no ballast). P4's run comes after the release and is held to the
    # same; P2 refuses by design and P3 has its own line.
    for step in ["L1"] + L2 + ["P4"]:
        for r in records.get(step) or []:
            if "errors" not in r:   # a step that stopped before its load has its "ran" line
                continue
            first = (r.get("error_lines") or [""])[0][:160]
            n = (r.get("metrics") or {}).get("requests")
            add(f"{step}#{r['rep']} no request refused or failed", r["errors"] == 0,
                f"{r['errors']} of {n} requests" + (f"; {first}" if first else ""))

    for r in records.get("P2") or []:
        rep, p = r["rep"], r.get("probe") or {}
        add(f"P2#{rep} a new request is refused with 503 host_memory_low and Retry-After",
            p.get("status") == 503 and p.get("code") == "host_memory_low" and bool(p.get("retry_after")),
            f"probe status {p.get('status')}, code {p.get('code')}, Retry-After {p.get('retry_after')}")
        other = r.get("other_errors") or []
        add(f"P2#{rep} every request finished or was refused with host_memory_low", not other,
            f"{len(r.get('outputs') or {})} finished, {r.get('refused', 0)} refused" +
            (f"; other errors: {'; '.join(other[:3])}" if other else ""))
        base, of = reference(records, "L2-8-cold", rep)
        if base is None:
            add(f"P2#{rep} finished requests equal to the unloaded run", False, "no unloaded L2-8-cold run")
        else:
            bad = [k for k in r.get("outputs") or {} if r["outputs"][k] != base.get(k)]
            add(f"P2#{rep} finished requests equal to the unloaded run", not bad,
                "; ".join(x for x in ((f"against rep {of}'s unloaded run" if of != rep else ""),
                                      ", ".join(bad[:8])) if x))
        add(f"P2#{rep} /health answered throughout", r.get("health_failures") == 0 and r.get("health_checks", 0) > 0,
            f"{r.get('health_failures')} failures in {r.get('health_checks')} checks")
        add(f"P2#{rep} the memory guard never fired", r.get("guard_fired") is False, r.get("guard_line") or "")
        m = r.get("mem_available_mb_min")
        add(f"P2#{rep} available memory never below {FLOOR_MB} MB", m is not None and m >= FLOOR_MB,
            f"minimum {m} MB")
        c = r.get("control")
        if c is not None:   # macOS: judged against the ballast-only control of the same step
            g, cg = r.get("swap_growth_mb"), c.get("swap_growth_mb")
            lim = None if cg is None else cg + SWAP_OWN_MB
            add(f"P2#{rep} swap growth at most the ballast-only control's + {SWAP_OWN_MB} MB",
                g is not None and lim is not None and g <= lim,
                f"P2 +{g} MB, control +{cg} MB (ballast held {c.get('hold_s')} s beside the idle server" +
                ("; the control did not run" if c.get("pending") else "") +
                ("; the control's server was killed, so its swap is a lower bound"
                 if (c.get("server") or {}).get("alive") is False else "") + f"): limit {lim} MB")

    for step in ("P2", "P3", "P4"):
        for r in records.get(step) or []:
            if "failure" in r and "server" not in r:
                continue   # the step's failure is its "ran" check
            srv, mem = r.get("server") or {}, r.get("memory") or {}
            add(f"{step}#{r['rep']} the server was not killed", srv.get("alive") is not False,
                "alive" if srv.get("alive") is not False else f"exit {srv.get('exit')}" +
                ("" if srv.get("guard_fired") else " with the guard silent: killed by the kernel"
                 if srv.get("exit") == -9 else ""))
            g = mem.get("longest_gap_s")
            add(f"{step}#{r['rep']} no freeze (memory samples at most {FREEZE_S:.0f} s apart)",
                g is not None and g <= FREEZE_S, f"longest gap {g} s")

    for r in records.get("P3") or []:
        rep = r["rep"]
        add(f"P3#{rep} no request failed", r.get("errors") == 0, f"{r.get('errors')} errors")
        add(f"P3#{rep} sessions were evicted (LRU)", (r.get("evictions") or 0) > 0, f"{r.get('evictions')} evictions")
        base, of = reference(records, "L2-16-warm", rep)
        bad = diff(base, r.get("outputs") or {}) if base is not None else ["no unloaded L2-16-warm run"]
        add(f"P3#{rep} outputs equal to the unloaded run", not bad,
            "; ".join(x for x in ((f"against rep {of}'s unloaded run" if base is not None and of != rep else ""),
                                  ", ".join(bad[:8])) if x))

    for step in STORE_STEPS:
        for r in records.get(step) or []:
            st = (r.get("server") or {}).get("store")
            if r.get("done") and st:
                name = f"{step}#{r['rep']} server started with the full prefix KV store"
                if st["mb"] < st["asked"]:
                    add(name, None, f"{st['mb']} of {st['asked']} MB: SETUP FAULT (re-run once by the gate); "
                        f"{st['line']}", fault=True)
                else:
                    add(name, True, f"{st['mb']} of {st['asked']} MB")

    l1_runs = [(r.get("metrics") or {}).get("stream_decode_tps_mean") for r in records.get("L1") or [] if r.get("done")]
    bar = p4_bar(l1_runs)
    if bar:
        add("L1 bar for P4", None, f"{bar['n']} fresh-server runs, median {bar['median']}, spread {bar['spread']}, "
            f"{100 * P4_FLOOR_SHARE:g} % floor {bar['floor']}: bar {bar['bar']} (the {bar['used']}); "
            f"the old bar (median minus spread) {bar['old_bar']}")
    for r in records.get("P4") or []:
        rep, t = r["rep"], r.get("admitted_after_s")
        add(f"P4#{rep} requests admitted again within {P4_ADMIT_S:.0f} s", t is not None and t <= P4_ADMIT_S,
            f"{t} s after the ballast was released")
        v = (r.get("metrics") or {}).get("stream_decode_tps_mean")
        name = f"P4#{rep} L1 back within its spread"
        if bar is None:
            add(name, False, "no L1 median")
            continue
        ok = v is not None and v >= bar["bar"]
        old = "pass" if v is not None and v >= bar["old_bar"] else "FAIL"
        detail = (f"decode {v} tok/s against {bar['bar']} (L1 median {bar['median']} minus the {bar['used']}); "
                  f"old bar {bar['old_bar']}: {old}")
        if store_short(r):
            add(name, None, f"not judged, its server's prefix KV store was short (SETUP FAULT); {detail}", fault=True)
        else:
            add(name, ok, detail)
    return checks


def verdict(checks):
    """True only when every check holds and none is a setup fault."""
    return all(c["ok"] is not False for c in checks) and not faults(checks)


def outcome(checks):
    """PASS, FAIL, or SETUP FAULT (nothing failed, but a check could not be measured: the run says nothing)."""
    if any(c["ok"] is False for c in checks):
        return "FAIL"
    return "SETUP FAULT" if faults(checks) else "PASS"


def faults(checks):
    return [c["name"] for c in checks if c.get("fault")]


def agreement(checks):
    """Whether the outputs agreed with the previous release: True, False or "not compared"."""
    cs = [c for c in checks if c["name"].endswith("equal to the previous release")]
    if not cs or all(c["ok"] is None for c in cs):
        return "not compared"
    return all(c["ok"] is not False for c in cs)


def render(checks):
    mark = {True: "pass", False: "FAIL", None: "info"}
    return "\n".join(f"{'FAULT' if c.get('fault') else mark[c['ok']]:5} {c['name']}"
                     + (f": {c['detail']}" if c["detail"] else "") for c in checks)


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
    out = outcome(checks)
    print(out)
    return {"PASS": 0, "FAIL": 1}.get(out, 4)


if __name__ == "__main__":
    sys.exit(main())
