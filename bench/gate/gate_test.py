#!/usr/bin/env python3
"""Tests for the serving gate (host only, no GPU, no weights, no server): the pass rule on synthetic recorded runs,
the ballast's sizing arithmetic in a simulated host, and the driver's pieces that decide what is compared.

    python3 bench/gate/gate_test.py
"""
import copy
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ballast as b  # noqa: E402
import gate as g  # noqa: E402
import hostmem as hm  # noqa: E402
import passrule as p  # noqa: E402

sys.path.insert(0, str(g.AGENTLONG))
import n_streams as ns  # noqa: E402

TURNS = [f"t{i:02d}#0" for i in range(16)]


def outputs(salt=""):
    return {k: f"sha-{k}{salt}" for k in TURNS}


def load_rec(rep, tps, agg=None, outs=None):
    return {"done": True, "rep": rep, "server": {"sparse_head": True}, "outputs": outs or outputs(),
            "errors": 0, "metrics": {"stream_decode_tps_mean": tps, "aggregate_e2e_tps": agg or tps * 2,
                                     "ttft_median_s": 1.0, "ttft_max_s": 3.0}}


def run(reps=3):
    """A run that passes every check: three repetitions of every load and step."""
    recs = {s: [] for s in p.STEPS}
    for rep in range(1, reps + 1):
        recs["L3"].append({"done": True, "rep": rep, "server": {"sparse_head": True}, "outputs": {"t00#0": "a"},
                           "metrics": {"cold_start_s": 70.0 + rep}})
        recs["L4"].append({"done": True, "rep": rep, "server": {"sparse_head": True},
                           "outputs": {"turn1": "x", "turn2": "y"}, "ttft_s": 0.8, "metrics": {"ttft_s": 0.8}})
        recs["L1"].append(load_rec(rep, 30.0 + 0.2 * rep))
        for st in p.L2:
            recs[st].append(load_rec(rep, 20.0 + 0.1 * rep))
        recs["P1"].append({"done": True, "rep": rep, "refusals": [
            {"case": "host-reserve", "exit": 3, "reason": "refused to start: ...", "loading_seen": False,
             "seconds": 1.0},
            {"case": "pool", "exit": 3, "reason": "refused to start: 8 sessions x 17.7 GB", "loading_seen": False,
             "seconds": 1.0}]})
        some = {k: v for k, v in outputs().items() if k < "t08"}
        recs["P2"].append({"done": True, "rep": rep, "server": {"sparse_head": True},
                           "probe": {"status": 503, "code": "host_memory_low", "retry_after": "5"},
                           "outputs": some, "refused": 8, "other_errors": [], "health_checks": 100,
                           "health_failures": 0, "guard_fired": False, "mem_available_mb_min": 9900,
                           "memory": {"longest_gap_s": 0.6}})
        recs["P3"].append({"done": True, "rep": rep, "server": {"sparse_head": True}, "outputs": outputs(),
                           "errors": 0, "evictions": 12, "memory": {"longest_gap_s": 0.5}})
        recs["P4"].append({"done": True, "rep": rep, "server": {"sparse_head": True}, "admitted_after_s": 0.6,
                           "errors": 0, "metrics": {"stream_decode_tps_mean": 30.2}, "memory": {"longest_gap_s": 0.5}})
    return recs


def summary_of(recs):
    """What gate.py keeps of a run for the next one: the loads and the first repetition's outputs."""
    return {"loads": p.loads(recs), "reference_outputs": {s: recs[s][0]["outputs"] for s in p.OUTPUT_STEPS}}


def write(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)


def failing(checks):
    return [c["name"] for c in checks if c["ok"] is False]


class PassRule(unittest.TestCase):
    def test_baseline_passes_and_compares_nothing(self):
        cs = p.evaluate(run())
        self.assertEqual(failing(cs), [])
        self.assertTrue(p.verdict(cs))
        self.assertEqual(p.agreement(cs), "not compared")
        nc = [c for c in cs if c["ok"] is None and c["detail"].startswith("not compared")]
        self.assertEqual(len(nc), len(p.OUTPUT_STEPS) + 1 + 2 * len(p.L2))

    def test_same_release_passes(self):
        r = run()
        cs = p.evaluate(r, summary_of(r))
        self.assertEqual(failing(cs), [])
        self.assertIs(p.agreement(cs), True)

    def test_one_changed_output_fails(self):
        r = run()
        prev = summary_of(r)
        r["L2-8-warm"][1]["outputs"]["t05#0"] = "other"
        f = failing(p.evaluate(r, prev))
        self.assertIn("L2-8-warm outputs equal to the previous release", f)
        self.assertIn("L2-8-warm outputs equal across repetitions", f)
        self.assertIs(p.agreement(p.evaluate(r, prev)), False)

    def test_throughput_bar_is_previous_median_minus_spread(self):
        prev = summary_of(run())   # L1 values 30.2, 30.4, 30.6: median 30.4, spread 0.4, bar 30.0
        r = run()
        for rec, v in zip(r["L1"], (30.0, 30.0, 30.1)):
            rec["metrics"]["stream_decode_tps_mean"] = v
        self.assertEqual(failing(p.evaluate(r, prev)), [])
        for rec, v in zip(r["L1"], (29.9, 29.95, 30.1)):
            rec["metrics"]["stream_decode_tps_mean"] = v
        self.assertIn("L1 stream_decode_tps_mean at or above the previous median minus spread",
                      failing(p.evaluate(r, prev)))

    def test_aggregate_throughput_is_checked_too(self):
        prev = summary_of(run())
        r = run()
        for rec in r["L2-16-cold"]:
            rec["metrics"]["aggregate_e2e_tps"] = 10.0
        self.assertEqual(failing(p.evaluate(r, prev)),
                         ["L2-16-cold aggregate_e2e_tps at or above the previous median minus spread"])

    def test_l1_spread_over_five_percent_is_reported_not_failed(self):
        r = run()
        r["L1"][0]["metrics"]["stream_decode_tps_mean"] = 25.0
        cs = p.evaluate(r)
        c = next(c for c in cs if c["name"] == "L1 spread within 5% of its median")
        self.assertIsNone(c["ok"])
        self.assertTrue(p.verdict(cs))

    def test_missing_repetition_fails(self):
        r = run()
        r["P3"] = r["P3"][:2]
        self.assertIn("P3 ran 3 times", failing(p.evaluate(r)))
        r = run()
        r["L1"][2] = {"done": False, "rep": 3, "failure": "RuntimeError: ragon-serve exited 1"}
        self.assertIn("L1 ran 3 times", failing(p.evaluate(r)))

    def test_server_without_sparse_head_fails(self):
        r = run()
        r["L2-4-cold"][1]["server"]["sparse_head"] = False
        self.assertEqual(failing(p.evaluate(r)), ["every server loaded the sparse drafter head"])

    def test_p1_must_exit_3_with_reason_before_loading(self):
        for change in ({"exit": 0}, {"reason": ""}, {"loading_seen": True}):
            r = run()
            r["P1"][2]["refusals"][1].update(change)
            self.assertEqual(failing(p.evaluate(r)), ["P1#3 pool: exit 3 with the reason before loading"], change)

    def test_p2(self):
        cases = [({"probe": {"status": 200}}, "P2#2 a new request is refused with 503 host_memory_low and Retry-After"),
                 ({"probe": {"status": 503, "code": "host_memory_low", "retry_after": None}},
                  "P2#2 a new request is refused with 503 host_memory_low and Retry-After"),
                 ({"other_errors": ["t09#0: HTTP 500"]}, "P2#2 every request finished or was refused with host_memory_low"),
                 ({"health_failures": 1}, "P2#2 /health answered throughout"),
                 ({"guard_fired": True}, "P2#2 the memory guard never fired"),
                 ({"mem_available_mb_min": 8000}, "P2#2 available memory never below 8192 MB")]
        for change, name in cases:
            r = run()
            r["P2"][1].update(change)
            self.assertEqual(failing(p.evaluate(r)), [name], change)
        r = run()
        r["P2"][1]["outputs"]["t03#0"] = "other"
        self.assertIn("P2#2 finished requests equal to the unloaded run", failing(p.evaluate(r)))

    def test_p2_and_p3_fall_back_to_the_first_repetitions_unloaded_run(self):
        # row 35 (12-10, mini-2) ran L2-8-cold once and copied it into reps 2 and 3, still labelled rep 1
        r = run()
        r["L2-8-cold"] = [dict(r["L2-8-cold"][0]) for _ in range(3)]
        r["L2-16-warm"] = [r["L2-16-warm"][0]]
        cs = p.evaluate(r)
        self.assertNotIn("P2#2 finished requests equal to the unloaded run", failing(cs))
        d = {c["name"]: c["detail"] for c in cs}
        p2_3 = d["P2#3 finished requests equal to the unloaded run"]
        self.assertTrue(p2_3.startswith("against rep 1's unloaded run"), p2_3)
        self.assertEqual(d["P2#1 finished requests equal to the unloaded run"], "")
        self.assertTrue(d["P3#2 outputs equal to the unloaded run"].startswith("against rep 1's unloaded run"))
        r["P2"][2]["outputs"]["t03#0"] = "other"
        self.assertIn("P2#3 finished requests equal to the unloaded run", failing(p.evaluate(r)))
        r = run()
        r["L2-8-cold"] = []
        self.assertIn("P2#2 finished requests equal to the unloaded run", failing(p.evaluate(r)))

    def test_a_refused_request_fails_a_speed_row(self):
        # 12-10 mini-2: L1 passed with 12 of 16 turns refused with host_memory_low and no ballast
        line = ("t04#0: HTTP 503: host memory low: 14417 MB available, below the 16384 MB this server keeps free")
        for step, name in (("L1", "L1#2 no request refused or failed"),
                           ("L2-8-cold", "L2-8-cold#2 no request refused or failed"),
                           ("P4", "P4#2 no request refused or failed")):
            r = run()
            r[step][1].update(errors=12, error_lines=[line])
            r[step][1].setdefault("metrics", {})["requests"] = 16
            cs = p.evaluate(r)
            self.assertEqual(failing(cs), [name], step)
            detail = next(c["detail"] for c in cs if c["name"] == name)
            self.assertTrue(detail.startswith("12 of 16 requests; t04#0: HTTP 503"), detail)
        r = run()
        del r["L1"][1]["errors"]
        r["L1"][1]["done"] = False
        self.assertEqual(failing(p.evaluate(r)), ["L1 ran 3 times"])   # no load ran: only its "ran" line
        cs = p.evaluate(run())
        self.assertEqual(len([c for c in cs if c["name"].endswith("no request refused or failed")]),
                         3 * (2 + len(p.L2)))

    def test_p2_mac_swap_is_judged_against_the_ballast_only_control(self):
        # owner ruling 12-08: the engine's own swap beyond the ballast-only control may be at most 2,048 MB
        name = "P2#2 swap growth at most the ballast-only control's + 2048 MB"
        r = run()
        r["P2"][1].update(control={"swap_growth_mb": 8075, "hold_s": 90}, swap_growth_mb=2861)
        cs = p.evaluate(r)
        self.assertEqual(failing(cs), [])
        self.assertIn("limit 10123 MB", next(c["detail"] for c in cs if c["name"] == name))
        r["P2"][1].update(swap_growth_mb=10124)
        self.assertEqual(failing(p.evaluate(r)), [name])
        r["P2"][1].update(control={"swap_growth_mb": None, "hold_s": 90}, swap_growth_mb=0)
        self.assertEqual(failing(p.evaluate(r)), [name])
        # P2 is saved with the control pending before P4; a run cut there fails the check, it does not pass
        r["P2"][1].update(control={"swap_growth_mb": None, "pending": True}, swap_growth_mb=2861)
        cs = p.evaluate(r)
        self.assertEqual(failing(cs), [name])
        self.assertIn("the control did not run", next(c["detail"] for c in cs if c["name"] == name))
        # a control whose server was killed is a lower bound: judged, and said
        r["P2"][1].update(control={"swap_growth_mb": 5000, "hold_s": 70, "server": {"alive": False}}, swap_growth_mb=2861)
        cs = p.evaluate(r)
        self.assertEqual(failing(cs), [])
        self.assertIn("lower bound", next(c["detail"] for c in cs if c["name"] == name))
        # without a control (GB10, and Mac records from before the ruling) the check is not made
        r = run()
        self.assertNotIn(name, [c["name"] for c in p.evaluate(r)])

    def test_p2_refused_set_may_differ_between_repetitions(self):
        r = run()
        r["P2"][2]["outputs"] = {k: v for k, v in outputs().items() if k < "t05"}
        prev = summary_of(r)
        self.assertEqual(failing(p.evaluate(r, prev)), [])

    def test_p2_compares_only_turns_both_releases_finished(self):
        r = run()
        prev = summary_of(r)
        prev["reference_outputs"]["P2"] = {k: v for k, v in outputs().items() if k < "t05"}
        r["P2"][0]["outputs"] = {k: v for k, v in outputs().items() if "t03" <= k < "t10"}
        self.assertEqual(failing(p.evaluate(r, prev)), [])
        r["P2"][0]["outputs"]["t04#0"] = "other"
        self.assertEqual(failing(p.evaluate(r, prev)), ["P2 outputs equal across repetitions",
                                                        "P2 outputs equal to the previous release",
                                                        "P2#1 finished requests equal to the unloaded run"])
        r = run()
        prev["reference_outputs"]["P2"] = {k: v for k, v in outputs().items() if k >= "t08"}
        c = [c for c in p.evaluate(r, prev) if c["name"] == "P2 outputs equal to the previous release"]
        self.assertEqual([(x["ok"], x["detail"]) for x in c], [(None, "not compared: no turn finished in both runs")])

    def test_p3(self):
        for change, name in (({"errors": 1}, "P3#1 no request failed"),
                             ({"evictions": 0}, "P3#1 sessions were evicted (LRU)"),
                             ({"evictions": None}, "P3#1 sessions were evicted (LRU)")):
            r = run()
            r["P3"][0].update(change)
            self.assertEqual(failing(p.evaluate(r)), [name], change)
        r = run()
        for x in r["P3"]:
            x["outputs"]["t10#0"] = "evicted-and-different"
        self.assertEqual(failing(p.evaluate(r)), [f"P3#{i} outputs equal to the unloaded run" for i in (1, 2, 3)])

    def test_p4(self):
        r = run()
        r["P4"][0]["admitted_after_s"] = 10.5
        self.assertEqual(failing(p.evaluate(r)), ["P4#1 requests admitted again within 10 s"])
        r = run()   # L1 median 30.4, spread 0.4 < the 2 % floor 0.608: back means at or above 29.792
        r["P4"][1]["metrics"]["stream_decode_tps_mean"] = 29.8
        self.assertEqual(failing(p.evaluate(r)), [])
        r["P4"][1]["metrics"]["stream_decode_tps_mean"] = 29.7
        self.assertEqual(failing(p.evaluate(r)), ["P4#2 L1 back within its spread"])

    def test_cli_on_a_recorded_summary(self):
        r = run()
        with tempfile.TemporaryDirectory() as d:
            cur, prev = os.path.join(d, "s.json"), os.path.join(d, "prev.json")
            write(cur, {"records": r, "repetitions": 3})
            write(prev, summary_of(r))
            with open(os.devnull, "w") as null:
                so, sys.stdout = sys.stdout, null
                try:
                    self.assertEqual(p.main([cur, "--previous", prev]), 0)
                    r2 = copy.deepcopy(r)
                    r2["L4"][0]["outputs"]["turn2"] = "changed"
                    write(cur, {"records": r2, "repetitions": 3})
                    self.assertEqual(p.main([cur, "--previous", prev]), 1)
                finally:
                    sys.stdout = so


class DecodeRate(unittest.TestCase):
    @staticmethod
    def req(stream, out, decode_s, t0=100.0):
        return {"stream": stream, "out": out, "t_first": t0 + 1.0, "t_end": t0 + 1.0 + decode_s, "ttft": 1.0,
                "prompt": 1000, "cached": 0, "error": None}

    def summary(self, reqs, n):
        return ns.summarize(reqs, n, 60.0, [], None, None, "test", "greedy")

    def test_a_reply_without_a_first_token_has_no_decode_interval(self):
        no_ttft = dict(self.req(0, 49, 0.0), t_first=None, ttft=None, t_end=290.0)   # a tool call sent whole
        s = self.summary([self.req(0, 601, 20.0), no_ttft], 1)
        self.assertEqual(s["stream_decode_tps"], [30.0])
        self.assertEqual(s["request_decode_tps_pooled"], 30.0)
        self.assertEqual(s["output_tokens"], 601 + 49)

    def test_a_stream_whose_text_arrives_in_one_burst_has_no_decode_rate(self):
        steady = [self.req(j, 601, 20.0) for j in range(3)]
        for burst_s in (0.0, 0.001, 0.009):
            s = self.summary(steady + [self.req(3, 598, burst_s)], 4)
            self.assertEqual(s["stream_decode_tps"], [30.0, 30.0, 30.0, None], burst_s)
            self.assertEqual(s["stream_decode_tps_mean"], 30.0)
            self.assertEqual(s["output_tokens"], 3 * 601 + 598)   # the burst's tokens still count end to end

    def test_ten_milliseconds_of_decode_is_a_rate(self):
        s = self.summary([self.req(0, 601, 20.0), self.req(1, 11, 0.010)], 2)
        self.assertEqual(s["stream_decode_tps"], [30.0, 1000.0])

    def test_a_burst_beside_other_replies_of_the_stream_still_counts(self):
        s = self.summary([self.req(0, 601, 20.0), self.req(0, 598, 0.0, t0=200.0)], 1)
        self.assertEqual(s["stream_decode_tps"], [round(1197 / 20.0, 2)])


class Host:
    """A simulated host: MemAvailable is what the server and others leave, minus the ballast."""

    def __init__(self, free_mb):
        self.free, self.other, self.held = free_mb, 0, 0

    def avail(self):
        return self.free - self.other - self.held


class Ballast(unittest.TestCase):
    def drive(self, host, target, steps=400, cap=1 << 30, other=lambda i: 0):
        seen = []
        for i in range(steps):
            host.other = other(i)
            d = b.step_mb(host.avail(), target, host.held, cap_mb=cap)
            host.held = max(0, host.held + d)
            seen.append(host.avail())
        return seen

    def test_target_near_the_floor_is_refused(self):
        self.assertIsNotNone(b.check_target(b.FLOOR_MB))
        self.assertIsNotNone(b.check_target(6144))   # the reserve 8,192 minus 2 GB: under the floor
        self.assertIsNone(b.check_target(10240))     # the profile's P2 target: the reserve 12,288 minus 2 GB

    def test_settles_at_the_target_from_above(self):
        h = Host(40000)
        seen = self.drive(h, 10240)
        self.assertTrue(all(a >= b.FLOOR_MB for a in seen))
        self.assertLessEqual(abs(seen[-1] - 10240), b.SETTLE_MB)
        self.assertLessEqual(max(seen[i] - seen[i + 1] for i in range(len(seen) - 1)), b.CHUNK_MB)

    def test_gives_back_when_something_else_allocates(self):
        h = Host(40000)
        seen = self.drive(h, 10240, other=lambda i: 0 if i < 200 else 2500)
        self.assertGreater(min(seen[200:]), b.FLOOR_MB)
        self.assertGreaterEqual(seen[-1], b.FLOOR_MB + b.MARGIN_MB)

    def test_never_maps_past_the_cap(self):
        h = Host(40000)
        self.drive(h, 10240, cap=4096)
        self.assertEqual(h.held, 4096)

    def test_holds_nothing_when_the_host_is_already_low(self):
        h = Host(9000)
        self.drive(h, 10240)
        self.assertEqual(h.held, 0)

    def test_maps_and_frees_real_memory(self):
        c = b.Chunks()
        self.assertTrue(c.add(4))
        self.assertEqual(c.mb(), 4)
        c.drop_all()
        self.assertEqual(c.mb(), 0)


class Driver(unittest.TestCase):
    def test_loopback_port_free_or_refused(self):
        import socket
        p = g.loopback_port()
        self.assertTrue(p and p > 0)
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen(1)
            self.assertIsNone(g.loopback_port(busy.getsockname()[1]))
        self.assertEqual(g.loopback_port(p), p)

    def test_override_replaces_and_appends(self):
        args = ["--max-context", "196608", "--sessions", "3", "--graphs"]
        self.assertEqual(g.override(args, {"--sessions": "8", "--max-context": 65536, "--admit-reserve-mb": 12288}),
                         ["--max-context", "65536", "--sessions", "8", "--graphs", "--admit-reserve-mb", "12288"])
        self.assertEqual(args[1], "196608")

    def test_l3_first_turn_is_greedy(self):
        # Greedy is the only request whose output can be compared across starts and releases.
        stored = {"model": "m", "stream": True, "max_output_tokens": 522}
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({"id": "t00", "body": stored}) + "\n" + json.dumps({"id": "t01", "body": {}}) + "\n")
        try:
            tid, body = g.l3_first_turn(f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual(tid, "t00")
        self.assertEqual(body, dict(stored, temperature=0.0))
        self.assertNotIn("temperature", stored)

    def test_long_conversation_is_fixed(self):
        # The L4 conversation is compared across releases: a change to it is a new reference, not a refactor.
        q1, q2, sha = g.long_conversation()
        self.assertGreater(len(q1), 300_000)
        self.assertEqual(sha, g.long_conversation()[2])
        self.assertEqual(sha, LONG_CONVERSATION_SHA256)

    def test_profile_names_every_field(self):
        with open(os.path.join(HERE, "gb10.json")) as f:
            pr = json.load(f)
        for k in ("model", "draft", "sparse_head"):
            self.assertEqual(set(pr[k]), {"repo", "revision"})
        self.assertIn("--no-kv-pages", pr["serve_args"])
        self.assertIsNone(b.check_target(pr["p2"]["target_mb"]))
        self.assertLess(pr["p2"]["target_mb"], int(pr["p2"]["server_flags"]["--admit-reserve-mb"]))
        self.assertEqual(pr["p3"]["server_flags"]["--sessions"], "8")
        self.assertNotIn("--sparse-head-dir", pr["serve_args"])   # the driver adds it from the snapshot


LONG_CONVERSATION_SHA256 = "3ff604e15118094d066350de9f708936723d42b3874855606ad8fe5aa197c14f"

# The prefix KV store lines servers print. Verbatim: the Windows line (Windows run gm2) and the GB10 lines whose free
# figure is given below; the free figure of the others is the store plus the 16,384 MB kept (the record of those
# runs gives the store size only), which the pass rule does not read.
GB10 = ("prefix KV store: {} MB of 4096 asked ({} MB free after the engine's own memory, 16384 kept free; "
        "64 KB a token, 149 MB a state)")
OFF = "prefix KV store: off ({} MB free after the engine's own memory, 16384 kept free, 4096 asked)"
WIN = ("prefix KV store: 4096 MB of 4096 asked, allocated as used (80649 MB free before the page pool, 16384 kept "
       "free; 64 KB a token, 149 MB a state)")
PLAN = ("size: 3 sessions (given), batch 3 (given), context 196608 (given); memory: available 126.4 GB, weights and "
        "scratch 29.8 GB (the engine's fixed part 2.0 GB of it, measured), prefix KV store 4.3 GB, 0.5 GB a session")
METAL = ("metal serve: memory plan 98.2 GB (weights 23.6 GB, 4 sessions x 18.4 GB, scratch 1.1 GB), 128450 MB "
         "available, kept free 16384 MB\nmetal serve: 4 session slots of 16.23 GiB, 4 snapshots of 231 MiB a slot\n")


def full(free=25592):
    return GB10.format(4096, free)


def part(mb):
    return GB10.format(mb, 16384 + mb)


# The recorded gate-4 runs: L1 runs (decode tok/s, its server's store line), P4 runs (decode, the store line of its
# P2 server), and what the judge must say of each P4 run under option (c) and under the old bar (median minus spread).
RL1 = [(34.20, GB10.format(1390, 17774)), (34.36, full()), (34.31, full())]
RECORDED = [
    ("GB10 029e394, spread run", [(34.02, OFF.format(14441)), (34.43, full(26014)), (34.40, full(28781))],
     [(33.75, OFF.format(14734)), (34.59, full()), (34.44, full())],
     ["FAULT", "pass", "pass"], ["FAIL", "pass", "pass"], [1], "SETUP FAULT"),
    ("GB10 46ab425 baseline, first run", [(33.97, part(1800)), (34.12, full()), (34.12, full())],
     [(33.61, part(582)), (34.14, full()), (34.16, full())],
     ["FAULT", "pass", "pass"], ["FAIL", "pass", "pass"], [1], "SETUP FAULT"),
    ("GB10 8f3cc43 provisional", [(34.42, full()), (34.36, full()), (34.27, full())],
     [(34.36, full()), (34.33, full()), (35.08, full())],
     ["pass"] * 3, ["pass"] * 3, [], "PASS"),
    ("GB10 029e394 release, first run", RL1,
     [(33.52, GB10.format(1154, 17538)), (34.38, full(25592)), (34.32, full(25739))],
     ["FAULT", "pass", "pass"], ["FAIL", "pass", "pass"], [1], "SETUP FAULT"),
    ("GB10 029e394 release, P4#1 re-run", RL1,
     [(34.24, full(25168)), (34.38, full(25592)), (34.32, full(25739))],
     ["pass"] * 3, ["pass"] * 3, [1], "SETUP FAULT"),
    ("Windows gm2", [(11.30, WIN), (11.30, WIN), (11.29, WIN)],
     [(11.31, WIN), (11.19, WIN), (11.15, WIN)],
     ["pass"] * 3, ["pass", "FAIL", "FAIL"], [], "PASS"),
    ("Mac 64 GB bc960f9 (one L1 run)", [(43.64, METAL)], [(43.69, METAL), (43.71, METAL), (43.39, METAL)],
     ["pass"] * 3, ["pass", "pass", "FAIL"], [], "FAIL"),
]


def recorded_run(l1, p4):
    r = run()
    r["L1"] = [dict(load_rec(i + 1, v), server={"sparse_head": True, "store": p.store_line(ln)})
               for i, (v, ln) in enumerate(l1)]
    for i, (v, ln) in enumerate(p4):
        store = p.store_line(ln)
        r["P2"][i]["server"] = {"sparse_head": True, "store": store}
        r["P4"][i]["server"] = {"sparse_head": True, "store": store}
        r["P4"][i]["metrics"]["stream_decode_tps_mean"] = v
    return r


def judge_table():
    """One row per recorded P4 run: run, rep, decode, bar, outcome, old bar, old outcome; and per run the L1 runs
    flagged as setup faults and the verdict."""
    rows, runs = [], []
    for name, l1, p4, *_ in RECORDED:
        checks = p.evaluate(recorded_run(l1, p4))
        bar = p.p4_bar([v for v, _ in l1])
        for i, (v, _) in enumerate(p4):
            c = next(c for c in checks if c["name"] == f"P4#{i + 1} L1 back within its spread")
            out = "FAULT" if c.get("fault") else {True: "pass", False: "FAIL"}[c["ok"]]
            rows.append((name, i + 1, v, bar["bar"], out, bar["old_bar"], "pass" if v >= bar["old_bar"] else "FAIL",
                         "pass" if v >= bar["bar"] else "FAIL"))
        faults = [int(c["name"][3]) for c in checks if c.get("fault") and c["name"].startswith("L1#")]
        runs.append((name, bar, faults, p.outcome(checks)))
    return rows, runs


class StoreLine(unittest.TestCase):
    def test_gb10_full_partial_and_off(self):
        st = p.store_line(full(26014))
        self.assertEqual((st["mb"], st["asked"], st["line"]), (4096, 4096, full(26014)))
        self.assertEqual(p.store_line(GB10.format(1154, 17538))["mb"], 1154)
        st = p.store_line("loading\n" + OFF.format(14441) + "\nKV: paged\n")
        self.assertEqual((st["mb"], st["asked"], st["line"]), (0, 4096, OFF.format(14441)))

    def test_windows_allocated_as_used_is_full(self):
        self.assertEqual((p.store_line(WIN)["mb"], p.store_line(WIN)["asked"]), (4096, 4096))

    def test_the_plan_line_and_metal_are_no_store_line(self):
        self.assertIsNone(p.store_line(PLAN))
        self.assertIsNone(p.store_line(METAL))
        self.assertFalse(p.store_short({"server": {"store": None}}))

    def test_short(self):
        self.assertTrue(p.store_short({"server": {"store": p.store_line(part(1390))}}))
        self.assertFalse(p.store_short({"server": {"store": p.store_line(WIN)}}))


class RecordedRuns(unittest.TestCase):
    """The P4 bar on every recorded gate-4 run."""

    def test_judge_on_the_recorded_runs(self):
        rows, runs = judge_table()
        got = {}
        for name, rep, _, _, out, _, old, _ in rows:
            got.setdefault(name, ([], []))
            got[name][0].append(out)
            got[name][1].append(old)
        for (name, _, _, want, want_old, want_faults, want_verdict), (_, _, faults, verdict) in zip(RECORDED, runs):
            self.assertEqual(got[name], (want, want_old), name)
            self.assertEqual(faults, want_faults, name)
            self.assertEqual(verdict, want_verdict, name)

    def test_every_recorded_run_takes_the_2_percent_floor(self):
        rows, runs = judge_table()
        used = {name: bar["used"] for name, bar, _, _ in runs}
        self.assertTrue(all(u == "2 % floor" for u in used.values()))

    def test_the_store_fault_hides_a_measured_fail(self):
        rows, _ = judge_table()
        r = next(r for r in rows if r[0] == "GB10 029e394 release, first run" and r[1] == 1)
        self.assertEqual((r[4], r[7]), ("FAULT", "FAIL"))   # 33.52 under the bar 33.624, but not judged

    def test_a_setup_fault_is_never_a_pass(self):
        name, l1, p4, *_ = RECORDED[3]
        checks = p.evaluate(recorded_run(l1, p4))
        self.assertFalse(p.verdict(checks))
        self.assertEqual(p.outcome(checks), "SETUP FAULT")
        self.assertEqual(failing(checks), [])

    def test_cli_exit_4_on_a_setup_fault(self):
        name, l1, p4, *_ = RECORDED[3]
        with tempfile.TemporaryDirectory() as d:
            cur = os.path.join(d, "s.json")
            write(cur, {"records": recorded_run(l1, p4), "repetitions": 3})
            with open(os.devnull, "w") as null:
                so, sys.stdout = sys.stdout, null
                try:
                    self.assertEqual(p.main([cur]), 4)
                finally:
                    sys.stdout = so


class StoreRerun(unittest.TestCase):
    """gate.py runs an L1 or P2+P4 once more when its server's store was short, and keeps the first attempt."""

    class Sampler:
        def memory(self, label):
            return {}

    def gate(self, d):
        gt = g.Gate.__new__(g.Gate)
        gt.out, gt.deadline, gt.sampler, gt.ballasts = g.Path(d), None, self.Sampler(), []
        return gt

    def step(self, gt, lines, recs=("L1",)):
        calls = []

        def fn():
            ln = lines[len(calls)]
            calls.append(ln)
            (gt.out / "rep1" / "+".join(recs)).mkdir(parents=True, exist_ok=True)
            for r in recs:
                gt.save(1, r, {"done": True, "server": {"store": p.store_line(ln)}})
        return fn, calls

    def run_step(self, gt, fn, recs=("L1",)):
        with open(os.devnull, "w") as null:
            so, sys.stdout = sys.stdout, null
            try:
                return gt.run_step(1, "+".join(recs), list(recs), fn, 0)
            finally:
                sys.stdout = so

    def test_short_then_full(self):
        with tempfile.TemporaryDirectory() as d:
            gt = self.gate(d)
            fn, calls = self.step(gt, [part(1390), full()])
            self.assertTrue(self.run_step(gt, fn))
            self.assertEqual(len(calls), 2)
            self.assertFalse(p.store_short(json.loads(gt.path(1, "L1").read_text())))
            kept = gt.short_store_attempts()
            self.assertEqual([(a["step"], a["store"]["mb"]) for a in kept], [("L1", 1390)])
            self.assertTrue(self.run_step(gt, fn))   # done: not run again
            self.assertEqual(len(calls), 2)

    def test_short_twice_is_left_for_the_pass_rule(self):
        with tempfile.TemporaryDirectory() as d:
            gt = self.gate(d)
            fn, calls = self.step(gt, [OFF.format(14734), part(1154)], ("P2", "P4"))
            self.run_step(gt, fn, ("P2", "P4"))
            self.assertEqual(len(calls), 2)
            self.assertTrue(p.store_short(json.loads(gt.path(1, "P4").read_text())))
            self.assertTrue((gt.out / "rep1" / "P2+P4-short-store" / "P4.json").exists())

    def test_full_store_or_no_store_line_runs_once(self):
        for ln in (full(), WIN, METAL):
            with tempfile.TemporaryDirectory() as d:
                gt = self.gate(d)
                fn, calls = self.step(gt, [ln, ln])
                self.run_step(gt, fn)
                self.assertEqual(len(calls), 1)

    def test_resume_after_a_short_attempt_runs_it_again(self):
        with tempfile.TemporaryDirectory() as d:
            gt = self.gate(d)
            gt.save(1, "L1", {"done": True, "server": {"store": p.store_line(part(1800))}})
            fn, calls = self.step(gt, [full()])
            self.run_step(gt, fn)
            self.assertEqual(len(calls), 1)
            self.assertEqual(json.loads(gt.path(1, "L1").read_text())["server"]["store"]["mb"], 4096)


class MakeRoom(unittest.TestCase):
    """make_room with the host and the ballast simulated: it squeezes until the page cache is at most ROOM_CACHE_MB,
    releases, and waits for free memory to settle."""

    def test_squeeze_release_settle(self):
        seq = iter([{"mem_available_mb": 120000, "mem_free_mb": 88000, "cached_mb": 32000}] +
                   [{"mem_available_mb": 60000, "mem_free_mb": 1000, "cached_mb": 20000}] * 2 +
                   [{"mem_available_mb": 40000, "mem_free_mb": 900, "cached_mb": 8000}] * 2 +
                   [{"mem_available_mb": 118000, "mem_free_mb": 110000, "cached_mb": 8000}] +
                   [{"mem_available_mb": 118000, "mem_free_mb": 110100, "cached_mb": 8000}] * 4)
        events, labels = [], []
        sampler = StoreRerun.Sampler()
        sampler.label = "P2#1"

        class Popen:
            def __init__(self, cmd, **kw):
                events.append(("start", cmd[cmd.index("--target-mb") + 1]))
                labels.append(sampler.label)

            def poll(self):
                return None

            def send_signal(self, sig):
                events.append(("release", sig))

            def wait(self, t=None):
                return 0

        saved = (g.mem_now, g.subprocess.Popen, g.time.sleep)
        g.mem_now, g.subprocess.Popen, g.time.sleep = (lambda: next(seq)), Popen, (lambda s: None)
        try:
            with tempfile.TemporaryDirectory() as d:
                gt = StoreRerun().gate(d)
                gt.sampler = sampler
                room = gt.make_room(g.Path(d))
        finally:
            g.mem_now, g.subprocess.Popen, g.time.sleep = saved
        self.assertEqual(events, [("start", str(g.ROOM_TARGET_MB)), ("release", g.signal.SIGUSR1)])
        self.assertEqual(room["before"]["cached_mb"], 32000)
        self.assertEqual(room["cache_at_release_mb"], 8000)
        self.assertEqual(room["after"]["mem_free_mb"], 110100)
        self.assertEqual((labels, sampler.label), (["room"], "P2#1"))


class PressureSafety(unittest.TestCase):
    """The checks the Mac port added for every platform: no freeze, the server not killed, steps left out."""

    def test_a_gap_over_30_s_between_samples_is_a_freeze(self):
        r = run()
        r["P2"][1]["memory"]["longest_gap_s"] = 31.0
        self.assertEqual(failing(p.evaluate(r)), ["P2#2 no freeze (memory samples at most 30 s apart)"])

    def test_a_server_killed_during_a_step_fails_and_says_by_whom(self):
        r = run()
        r["P3"][0]["server"].update(alive=False, exit=-9, guard_fired=False)
        cs = p.evaluate(r)
        self.assertEqual(failing(cs), ["P3#1 the server was not killed"])
        self.assertIn("killed by the kernel", next(c["detail"] for c in cs if c["name"] == "P3#1 the server was not killed"))

    def test_steps_left_out_are_not_run_not_failed(self):
        r = run()
        for st in ("L3", "L4", "L2-4-cold", "L2-4-warm", "L2-8-warm", "L2-16-cold"):
            r[st] = []
        cs = p.evaluate(r, steps=["L1", "L2-8-cold", "L2-16-warm", "P1", "P2", "P4", "P3"])
        self.assertEqual(failing(cs), [])
        self.assertIsNone(next(c["ok"] for c in cs if c["name"] == "L3 ran 3 times"))
        # a planned step that did not run still fails
        r["P3"] = []
        self.assertIn("P3 ran 3 times", failing(p.evaluate(r, steps=["P3"])))


class P2Control(unittest.TestCase):
    """macOS P2: the ballast-only control before P2 and the swap limit the P2 guard gets from it."""

    def test_swap_growth_is_peak_minus_first_sample(self):
        self.assertEqual(g.swap_growth([{"swap_used_mb": 314}, {"swap_used_mb": 8389}, {"swap_used_mb": 4361}]), 8075)
        self.assertIsNone(g.swap_growth([{"mem_available_mb": 1}]))

    def test_settle_waits_until_available_stops_rising(self):
        seq = iter([36700, 89128, 124518, 124518, 124518, 124518, 124518, 124518])
        naps = []
        self.assertTrue(g.settle(read=lambda: next(seq), sleep=naps.append))
        self.assertEqual(len(naps), 7)   # two rises, then five flat readings
        self.assertFalse(g.settle(read=iter(range(10 ** 6)).__next__, sleep=lambda s: None, limit_s=20))

    def test_control_runs_the_idle_p2_server_with_the_ballast_as_long_as_p2_held_it(self):
        seen = {}

        class FakeSampler:
            label = None
            # a first attempt's samples under the same label must not count
            rows = {"P2-control#1": [{"swap_used_mb": 99999}]}

            def memory(self, label):
                raise AssertionError("the control summarises only its own samples")

        sampler = FakeSampler()

        class FakeServer:
            def __init__(self, gate, d, extra=None, guard_swap_mb=None):
                seen.update(extra=extra, guard_swap_mb=guard_swap_mb)

            def start(self):
                return self

            def wait_ready(self):
                sampler.rows[sampler.label] += [{"swap_used_mb": 314, "mem_available_mb": 52428, "t": 1.0},
                                                {"swap_used_mb": 8389, "mem_available_mb": 0, "t": 1.5}]

            def record(self):
                return {"alive": True}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

        class FakeBallast:
            def send_signal(self, sig):
                seen["released"] = sig

            def wait(self, t):
                pass

        gate = g.Gate.__new__(g.Gate)
        gate.sampler, gate.ballasts = sampler, []
        gate.start_ballast = lambda cfg, log: FakeBallast()
        cfg = {"server_flags": {"--admit-reserve-mb": "24576"}, "target_mb": 22528, "ballast_after_s": 60}
        naps = []
        old = (g.Server, g.time.sleep, g.settle)
        g.Server, g.time.sleep, g.settle = FakeServer, naps.append, (lambda: True)
        try:
            with tempfile.TemporaryDirectory() as t:
                rec = g.Gate.p2_control(gate, 1, g.Path(t), cfg, 75.04)
                self.assertTrue((g.Path(t) / "control" / "control.json").exists())
        finally:
            g.Server, g.time.sleep, g.settle = old
        self.assertEqual(seen["extra"], {"--admit-reserve-mb": "24576"})
        self.assertEqual(seen["guard_swap_mb"], g.NO_SWAP_RULE_MB)   # the control's guard has no swap rule
        self.assertEqual(naps, [60, 75.04])                         # P2's delay, then P2's hold
        self.assertEqual((rec["swap_growth_mb"], rec["hold_s"], rec["settled_before"]), (8075, 75.0, True))
        self.assertEqual(rec["memory"]["mem_available_mb_min"], 0)

    def test_every_guard_gets_its_swap_limit_explicitly(self):
        class FakeGate:
            serve_args, port, binary = [], 0, "ragon-serve"

            def make_room(self, d):
                return None

        calls = []

        class FakePopen:
            pid = 1

            def __init__(self, cmd, env=None, **kw):
                calls.append((cmd, env))

        old_popen, old_env = g.subprocess.Popen, os.environ.get("MEM_GUARD_SWAP_MB")
        g.subprocess.Popen = FakePopen
        os.environ["MEM_GUARD_SWAP_MB"] = "5"   # an operator's export must not reach the gate's guards
        try:
            with tempfile.TemporaryDirectory() as t:
                for limit, want in ((None, "2048"), (g.NO_SWAP_RULE_MB, str(g.NO_SWAP_RULE_MB))):
                    calls.clear()
                    g.Server(FakeGate(), g.Path(t), guard_swap_mb=limit).start()
                    guard = [env for cmd, env in calls if any("mem_guard.sh" in str(c) for c in cmd)]
                    self.assertEqual([e["MEM_GUARD_SWAP_MB"] for e in guard], [want])
        finally:
            g.subprocess.Popen = old_popen
            if old_env is None:
                os.environ.pop("MEM_GUARD_SWAP_MB", None)
            else:
                os.environ["MEM_GUARD_SWAP_MB"] = old_env

    def test_mem_guard_takes_its_swap_limit_from_the_environment(self):
        text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agentlong", "mem_guard.sh")).read()
        self.assertIn("SWAP_MB=${MEM_GUARD_SWAP_MB:-2048}", text)
        self.assertIn('-gt "$SWAP_MB"', text)

    def test_a_p2_whose_control_is_pending_is_run_again_on_resume(self):
        with tempfile.TemporaryDirectory() as d:
            gt = g.Gate.__new__(g.Gate)
            gt.out = g.Path(d)
            (gt.out / "rep1").mkdir()
            pending = {"done": True, "control": {"swap_growth_mb": None, "pending": True}}
            gt.path(1, "P2").write_text(json.dumps(pending))
            self.assertFalse(gt.done(1, "P2"))
            gt.path(1, "P2").write_text(json.dumps({"done": True, "control": {"swap_growth_mb": 848}}))
            self.assertTrue(gt.done(1, "P2"))
            gt.path(1, "P4").write_text(json.dumps({"done": True}))
            self.assertTrue(gt.done(1, "P4"))
            self.assertFalse(gt.done(1, "P3"))

    def test_control_estimate_holds_the_ballast_as_long_as_the_reps_l2_at_p2_streams(self):
        with tempfile.TemporaryDirectory() as d:
            gt = g.Gate.__new__(g.Gate)
            gt.out, gt.profile = g.Path(d), {"p2": {"streams": 8}}
            self.assertEqual(gt.control_estimate(1), g.MAC_CONTROL_S + g.ESTIMATE["P2+P4"])
            (gt.out / "rep1").mkdir()
            gt.path(1, "L2-8-cold").write_text(json.dumps({"done": True, "metrics": {"wall_s": 1430.5}}))
            self.assertEqual(gt.control_estimate(1), g.MAC_CONTROL_S + 1430.5)


VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                  5347384.
Pages active:                                1258529.
Pages inactive:                              1317678.
Pages speculative:                            261168.
Pages wired down:                             150086.
Pages purgeable:                               19770.
"Translation faults":                      235186933.
File-backed pages:                           2259387.
Anonymous pages:                              577988.
Pages occupied by compressor:                   1000.
Swapouts:                                         7.
"""


class MacMemory(unittest.TestCase):
    def test_available_is_the_kernel_level_of_memsize(self):
        self.assertEqual(hm.level_available_mb(97, 137438953472), 127139)   # idle 128 GiB M2 Ultra
        self.assertEqual(hm.level_available_mb(18, 137438953472), 23592)    # under the ballast
        self.assertIsNone(hm.level_available_mb(None, 137438953472))
        self.assertIsNone(hm.level_available_mb(50, 0))

    def test_vm_stat_counts(self):
        vm = hm.parse_vm_stat(VM_STAT)
        self.assertEqual(vm["page_size"], 16384)
        self.assertEqual((vm["free"], vm["file_backed"], vm["purgeable"]), (5347384, 2259387, 19770))
        self.assertEqual(hm.vm_available_mb(vm), (5347384 + 2259387 + 19770) * 16384 // (1 << 20))   # 119,164 MB
        self.assertEqual((vm["compressor"], vm["swapouts"]), (1000, 7))

    def test_swapusage(self):
        self.assertEqual(hm.parse_swapusage("total = 2048.00M  used = 1024.50M  free = 1023.50M  (encrypted)"), 1024)
        self.assertEqual(hm.parse_swapusage("total = 4.00G  used = 1.50G  free = 2.50G"), 1536)
        self.assertIsNone(hm.parse_swapusage(""))

    def test_memory_summary_on_mac_samples(self):
        rows = [{"t": 0.0, "mem_available_mb": 20000, "pressure": 1, "pressure_level": 1, "compressor_mb": 0,
                 "wired_mb": 9000, "swap_used_mb": 0, "swapouts": 7},
                {"t": 0.5, "mem_available_mb": 9000, "pressure": 2, "pressure_level": 2, "compressor_mb": 3000,
                 "wired_mb": 60000, "swap_used_mb": 512, "swapouts": 900},
                {"t": 40.5, "mem_available_mb": 12000, "pressure": 4, "pressure_level": 4, "compressor_mb": 100,
                 "wired_mb": 9000, "swap_used_mb": 256, "swapouts": 950}]
        m = g.memory_summary(rows)
        self.assertEqual((m["mem_available_mb_min"], m["pressure_peak"], m["longest_gap_s"]), (9000, 4, 40.0))
        self.assertEqual((m["compressor_mb_peak"], m["swap_used_mb_peak"], m["swapouts"]), (3000, 512, 943))
        self.assertEqual((m["seconds_warning"], m["seconds_critical"], m["memory_pressure"]), (1.0, 0.5, "level peak 4"))

    def test_entry_pressure_keeps_the_same_stop_floor(self):
        target = 16384 - 2048
        self.assertIsNone(b.check_target(target))
        self.assertEqual(b.step_mb(target, target, 8192), 0)
        # Condensed samples from the failed entry run. A 503 alone cannot pass the pressure step.
        rows = [{"t": t, "mem_available_mb": available, "pressure": level, "pressure_level": level,
                 "wired_mb": wired, "compressor_mb": compressor}
                for t, available, level, wired, compressor in
                [(0, 11796, 1, 51043, 213), (0.99, 5242, 2, 51042, 8065)]]
        memory = g.memory_summary(rows)
        recs = run(reps=1)
        recs["P2"][0].update(memory=memory, mem_available_mb_min=memory["mem_available_mb_min"], guard_fired=True)
        checks = failing(p.evaluate(recs, reps=1))
        self.assertIn("P2#1 available memory never below 8192 MB", checks)
        self.assertIn("P2#1 the memory guard never fired", checks)

    def test_ballast_maps_anonymous_memory_with_the_platform_flag(self):
        self.assertEqual(b.Chunks.MAP_PRIVATE_ANON, 0x1002 if hm.MAC else 0x22)
        self.assertEqual(len(b.PATTERN), 1 << 20)

    def test_profile_model_directories_under_models(self):
        files = {"repo": "a/b", "revision": "r1", "local": "b-dir"}
        self.assertEqual(str(g.snapshot(files, "/m")), "/m/b-dir")
        self.assertTrue(str(g.snapshot(files)).endswith("models--a--b/snapshots/r1"))

    def test_mac_profile_is_production_recipe(self):
        pr = json.load(open(os.path.join(HERE, "mac.json")))
        a = pr["serve_args"]
        self.assertNotIn("--sessions", a)  # the Mac's default start: its tier's four, fewer when memory is short
        self.assertEqual(a[a.index("--max-context") + 1], "262144")
        self.assertEqual(b.check_target(pr["p2"]["target_mb"]), None)
        self.assertGreater(int(pr["p2"]["server_flags"]["--admit-reserve-mb"]), pr["p2"]["target_mb"])

    def test_mac_loading_marker_sees_the_device_open_not_the_plan(self):
        import re
        m = json.load(open(os.path.join(HERE, "mac.json")))["loading_marker"]
        self.assertTrue(re.search(m, "metal serve: memory plan 101.5 GB\nmetal: Apple M2 Ultra: tile layout", re.M))
        self.assertTrue(re.search(m, "metal model: GDN prefill chunked", re.M))
        self.assertFalse(re.search(m, "metal serve: memory plan 101.5 GB\nragon-serve: refused to start: x", re.M))

# The prefix KV store lines servers print. Verbatim: the Windows line (Windows run gm2) and the GB10 lines whose free
# figure is given below; the free figure of the others is the store plus the 16,384 MB kept (the record of those
# runs gives the store size only), which the pass rule does not read.
GB10 = ("prefix KV store: {} MB of 4096 asked ({} MB free after the engine's own memory, 16384 kept free; "
        "64 KB a token, 149 MB a state)")
OFF = "prefix KV store: off ({} MB free after the engine's own memory, 16384 kept free, 4096 asked)"
WIN = ("prefix KV store: 4096 MB of 4096 asked, allocated as used (80649 MB free before the page pool, 16384 kept "
       "free; 64 KB a token, 149 MB a state)")
PLAN = ("size: 3 sessions (given), batch 3 (given), context 196608 (given); memory: available 126.4 GB, weights and "
        "scratch 29.8 GB (the engine's fixed part 2.0 GB of it, measured), prefix KV store 4.3 GB, 0.5 GB a session")
METAL = ("metal serve: memory plan 98.2 GB (weights 23.6 GB, 4 sessions x 18.4 GB, scratch 1.1 GB), 128450 MB "
         "available, kept free 16384 MB\nmetal serve: 4 session slots of 16.23 GiB, 4 snapshots of 231 MiB a slot\n")


def full(free=25592):
    return GB10.format(4096, free)


def part(mb):
    return GB10.format(mb, 16384 + mb)


# The recorded gate-4 runs: L1 runs (decode tok/s, its server's store line), P4 runs (decode, the store line of its
# P2 server), and what the judge must say of each P4 run under option (c) and under the old bar (median minus spread).
RL1 = [(34.20, GB10.format(1390, 17774)), (34.36, full()), (34.31, full())]
RECORDED = [
    ("GB10 029e394, spread run", [(34.02, OFF.format(14441)), (34.43, full(26014)), (34.40, full(28781))],
     [(33.75, OFF.format(14734)), (34.59, full()), (34.44, full())],
     ["FAULT", "pass", "pass"], ["FAIL", "pass", "pass"], [1], "SETUP FAULT"),
    ("GB10 46ab425 baseline, first run", [(33.97, part(1800)), (34.12, full()), (34.12, full())],
     [(33.61, part(582)), (34.14, full()), (34.16, full())],
     ["FAULT", "pass", "pass"], ["FAIL", "pass", "pass"], [1], "SETUP FAULT"),
    ("GB10 8f3cc43 provisional", [(34.42, full()), (34.36, full()), (34.27, full())],
     [(34.36, full()), (34.33, full()), (35.08, full())],
     ["pass"] * 3, ["pass"] * 3, [], "PASS"),
    ("GB10 029e394 release, first run", RL1,
     [(33.52, GB10.format(1154, 17538)), (34.38, full(25592)), (34.32, full(25739))],
     ["FAULT", "pass", "pass"], ["FAIL", "pass", "pass"], [1], "SETUP FAULT"),
    ("GB10 029e394 release, P4#1 re-run", RL1,
     [(34.24, full(25168)), (34.38, full(25592)), (34.32, full(25739))],
     ["pass"] * 3, ["pass"] * 3, [1], "SETUP FAULT"),
    ("Windows gm2", [(11.30, WIN), (11.30, WIN), (11.29, WIN)],
     [(11.31, WIN), (11.19, WIN), (11.15, WIN)],
     ["pass"] * 3, ["pass", "FAIL", "FAIL"], [], "PASS"),
    ("Mac 64 GB bc960f9 (one L1 run)", [(43.64, METAL)], [(43.69, METAL), (43.71, METAL), (43.39, METAL)],
     ["pass"] * 3, ["pass", "pass", "FAIL"], [], "FAIL"),
]


def recorded_run(l1, p4):
    r = run()
    r["L1"] = [dict(load_rec(i + 1, v), server={"sparse_head": True, "store": p.store_line(ln)})
               for i, (v, ln) in enumerate(l1)]
    for i, (v, ln) in enumerate(p4):
        store = p.store_line(ln)
        r["P2"][i]["server"] = {"sparse_head": True, "store": store}
        r["P4"][i]["server"] = {"sparse_head": True, "store": store}
        r["P4"][i]["metrics"]["stream_decode_tps_mean"] = v
    return r


def judge_table():
    """One row per recorded P4 run: run, rep, decode, bar, outcome, old bar, old outcome; and per run the L1 runs
    flagged as setup faults and the verdict."""
    rows, runs = [], []
    for name, l1, p4, *_ in RECORDED:
        checks = p.evaluate(recorded_run(l1, p4))
        bar = p.p4_bar([v for v, _ in l1])
        for i, (v, _) in enumerate(p4):
            c = next(c for c in checks if c["name"] == f"P4#{i + 1} L1 back within its spread")
            out = "FAULT" if c.get("fault") else {True: "pass", False: "FAIL"}[c["ok"]]
            rows.append((name, i + 1, v, bar["bar"], out, bar["old_bar"], "pass" if v >= bar["old_bar"] else "FAIL",
                         "pass" if v >= bar["bar"] else "FAIL"))
        faults = [int(c["name"][3]) for c in checks if c.get("fault") and c["name"].startswith("L1#")]
        runs.append((name, bar, faults, p.outcome(checks)))
    return rows, runs


class StoreLine(unittest.TestCase):
    def test_gb10_full_partial_and_off(self):
        st = p.store_line(full(26014))
        self.assertEqual((st["mb"], st["asked"], st["line"]), (4096, 4096, full(26014)))
        self.assertEqual(p.store_line(GB10.format(1154, 17538))["mb"], 1154)
        st = p.store_line("loading\n" + OFF.format(14441) + "\nKV: paged\n")
        self.assertEqual((st["mb"], st["asked"], st["line"]), (0, 4096, OFF.format(14441)))

    def test_windows_allocated_as_used_is_full(self):
        self.assertEqual((p.store_line(WIN)["mb"], p.store_line(WIN)["asked"]), (4096, 4096))

    def test_the_plan_line_and_metal_are_no_store_line(self):
        self.assertIsNone(p.store_line(PLAN))
        self.assertIsNone(p.store_line(METAL))
        self.assertFalse(p.store_short({"server": {"store": None}}))

    def test_short(self):
        self.assertTrue(p.store_short({"server": {"store": p.store_line(part(1390))}}))
        self.assertFalse(p.store_short({"server": {"store": p.store_line(WIN)}}))


class RecordedRuns(unittest.TestCase):
    """The P4 bar on every recorded gate-4 run."""

    def test_judge_on_the_recorded_runs(self):
        rows, runs = judge_table()
        got = {}
        for name, rep, _, _, out, _, old, _ in rows:
            got.setdefault(name, ([], []))
            got[name][0].append(out)
            got[name][1].append(old)
        for (name, _, _, want, want_old, want_faults, want_verdict), (_, _, faults, verdict) in zip(RECORDED, runs):
            self.assertEqual(got[name], (want, want_old), name)
            self.assertEqual(faults, want_faults, name)
            self.assertEqual(verdict, want_verdict, name)

    def test_every_recorded_run_takes_the_2_percent_floor(self):
        rows, runs = judge_table()
        used = {name: bar["used"] for name, bar, _, _ in runs}
        self.assertTrue(all(u == "2 % floor" for u in used.values()))

    def test_the_store_fault_hides_a_measured_fail(self):
        rows, _ = judge_table()
        r = next(r for r in rows if r[0] == "GB10 029e394 release, first run" and r[1] == 1)
        self.assertEqual((r[4], r[7]), ("FAULT", "FAIL"))   # 33.52 under the bar 33.624, but not judged

    def test_a_setup_fault_is_never_a_pass(self):
        name, l1, p4, *_ = RECORDED[3]
        checks = p.evaluate(recorded_run(l1, p4))
        self.assertFalse(p.verdict(checks))
        self.assertEqual(p.outcome(checks), "SETUP FAULT")
        self.assertEqual(failing(checks), [])

    def test_cli_exit_4_on_a_setup_fault(self):
        name, l1, p4, *_ = RECORDED[3]
        with tempfile.TemporaryDirectory() as d:
            cur = os.path.join(d, "s.json")
            write(cur, {"records": recorded_run(l1, p4), "repetitions": 3})
            with open(os.devnull, "w") as null:
                so, sys.stdout = sys.stdout, null
                try:
                    self.assertEqual(p.main([cur]), 4)
                finally:
                    sys.stdout = so


class StoreRerun(unittest.TestCase):
    """gate.py runs an L1 or P2+P4 once more when its server's store was short, and keeps the first attempt."""

    class Sampler:
        def memory(self, label):
            return {}

    def gate(self, d):
        gt = g.Gate.__new__(g.Gate)
        gt.out, gt.deadline, gt.sampler, gt.ballasts = g.Path(d), None, self.Sampler(), []
        return gt

    def step(self, gt, lines, recs=("L1",)):
        calls = []

        def fn():
            ln = lines[len(calls)]
            calls.append(ln)
            (gt.out / "rep1" / "+".join(recs)).mkdir(parents=True, exist_ok=True)
            for r in recs:
                gt.save(1, r, {"done": True, "server": {"store": p.store_line(ln)}})
        return fn, calls

    def run_step(self, gt, fn, recs=("L1",)):
        with open(os.devnull, "w") as null:
            so, sys.stdout = sys.stdout, null
            try:
                return gt.run_step(1, "+".join(recs), list(recs), fn, 0)
            finally:
                sys.stdout = so

    def test_short_then_full(self):
        with tempfile.TemporaryDirectory() as d:
            gt = self.gate(d)
            fn, calls = self.step(gt, [part(1390), full()])
            self.assertTrue(self.run_step(gt, fn))
            self.assertEqual(len(calls), 2)
            self.assertFalse(p.store_short(json.loads(gt.path(1, "L1").read_text())))
            kept = gt.short_store_attempts()
            self.assertEqual([(a["step"], a["store"]["mb"]) for a in kept], [("L1", 1390)])
            self.assertTrue(self.run_step(gt, fn))   # done: not run again
            self.assertEqual(len(calls), 2)

    def test_short_twice_is_left_for_the_pass_rule(self):
        with tempfile.TemporaryDirectory() as d:
            gt = self.gate(d)
            fn, calls = self.step(gt, [OFF.format(14734), part(1154)], ("P2", "P4"))
            self.run_step(gt, fn, ("P2", "P4"))
            self.assertEqual(len(calls), 2)
            self.assertTrue(p.store_short(json.loads(gt.path(1, "P4").read_text())))
            self.assertTrue((gt.out / "rep1" / "P2+P4-short-store" / "P4.json").exists())

    def test_full_store_or_no_store_line_runs_once(self):
        for ln in (full(), WIN, METAL):
            with tempfile.TemporaryDirectory() as d:
                gt = self.gate(d)
                fn, calls = self.step(gt, [ln, ln])
                self.run_step(gt, fn)
                self.assertEqual(len(calls), 1)

    def test_resume_after_a_short_attempt_runs_it_again(self):
        with tempfile.TemporaryDirectory() as d:
            gt = self.gate(d)
            gt.save(1, "L1", {"done": True, "server": {"store": p.store_line(part(1800))}})
            fn, calls = self.step(gt, [full()])
            self.run_step(gt, fn)
            self.assertEqual(len(calls), 1)
            self.assertEqual(json.loads(gt.path(1, "L1").read_text())["server"]["store"]["mb"], 4096)


class MakeRoom(unittest.TestCase):
    """make_room with the host and the ballast simulated: it squeezes until the page cache is at most ROOM_CACHE_MB,
    releases, and waits for free memory to settle."""

    def test_squeeze_release_settle(self):
        seq = iter([{"mem_available_mb": 120000, "mem_free_mb": 88000, "cached_mb": 32000}] +
                   [{"mem_available_mb": 60000, "mem_free_mb": 1000, "cached_mb": 20000}] * 2 +
                   [{"mem_available_mb": 40000, "mem_free_mb": 900, "cached_mb": 8000}] * 2 +
                   [{"mem_available_mb": 118000, "mem_free_mb": 110000, "cached_mb": 8000}] +
                   [{"mem_available_mb": 118000, "mem_free_mb": 110100, "cached_mb": 8000}] * 4)
        events, labels = [], []
        sampler = StoreRerun.Sampler()
        sampler.label = "P2#1"

        class Popen:
            def __init__(self, cmd, **kw):
                events.append(("start", cmd[cmd.index("--target-mb") + 1]))
                labels.append(sampler.label)

            def poll(self):
                return None

            def send_signal(self, sig):
                events.append(("release", sig))

            def wait(self, t=None):
                return 0

        saved = (g.mem_now, g.subprocess.Popen, g.time.sleep, g.hostmem.MAC, g.hostmem.total_mb)
        g.mem_now, g.subprocess.Popen, g.time.sleep = (lambda: next(seq)), Popen, (lambda s: None)
        g.hostmem.MAC, g.hostmem.total_mb = False, (lambda: 124000)
        try:
            with tempfile.TemporaryDirectory() as d:
                gt = StoreRerun().gate(d)
                gt.sampler = sampler
                room = gt.make_room(g.Path(d))
        finally:
            g.mem_now, g.subprocess.Popen, g.time.sleep, g.hostmem.MAC, g.hostmem.total_mb = saved
        self.assertEqual(events, [("start", str(g.ROOM_TARGET_MB)), ("release", g.signal.SIGUSR1)])
        self.assertEqual(room["before"]["cached_mb"], 32000)
        self.assertEqual(room["cache_at_release_mb"], 8000)
        self.assertEqual(room["after"]["mem_free_mb"], 110100)
        self.assertEqual((labels, sampler.label), (["room"], "P2#1"))

    def test_on_macos_only_the_ballast_goes(self):
        """Metal keeps no prefix KV store, so on macOS make_room ends the gate's ballast and starts no squeeze."""
        events = []

        class Ballast:
            def poll(self):
                return None

            def terminate(self):
                events.append("terminate")

            def wait(self, t=None):
                return 0

        def popen(cmd, **kw):
            events.append("squeeze")

        mac = {"mem_available_mb": 103800, "vm_available_mb": 98000, "cached_mb": 9000, "pressure": 1}
        saved = (g.mem_now, g.subprocess.Popen, g.hostmem.MAC)
        g.mem_now, g.subprocess.Popen, g.hostmem.MAC = (lambda: mac), popen, True
        try:
            with tempfile.TemporaryDirectory() as d:
                gt = StoreRerun().gate(d)
                gt.sampler = StoreRerun.Sampler()
                gt.ballasts = [Ballast()]
                room = gt.make_room(g.Path(d))
        finally:
            g.mem_now, g.subprocess.Popen, g.hostmem.MAC = saved
        self.assertEqual(events, ["terminate"])
        self.assertEqual(gt.ballasts, [])
        self.assertFalse(room["squeeze"])
        self.assertEqual(room["after"], {"mem_available_mb": 103800, "mem_free_mb": None, "cached_mb": 9000})


class WiredCap(unittest.TestCase):
    """macOS: the wired ceiling and the no-server refusal (12-09 watchdog incident); Linux and Windows unchanged."""

    def test_ceiling_64_gib_with_sysctl_limit(self):
        self.assertEqual(b.wired_ceiling_mb(65536, 56349970923), 56349970923 // (1 << 20) - 8192)
        self.assertEqual(b.wired_ceiling_mb(65536), 49152)

    def test_ceiling_128_gib(self):
        self.assertEqual(b.wired_ceiling_mb(131072), 98304)
        self.assertEqual(b.wired_ceiling_mb(131072, 120 << 30), 98304)   # 120 GiB limit - 8 GiB = 112 GiB: 96 GiB wins
        self.assertEqual(b.wired_ceiling_mb(131072, 100 << 30), 100 * 1024 - 8192)

    def test_unknown_memory(self):
        self.assertEqual(b.wired_ceiling_mb(0), 0)
        self.assertEqual(b.guard(65536, darwin=True, total_mb=0, wire_limit=None, server=True)[0], 0)
        self.assertIsNotNone(b.guard(65536, darwin=True, total_mb=0, wire_limit=None, server=True)[1])

    def test_small_host_says_its_ceiling_is_zero(self):
        cap, why = b.guard(1000, darwin=True, total_mb=8192, wire_limit=6270652252, server=True)
        self.assertEqual(cap, 0)
        self.assertIn("ceiling of this 8192 MB host is 0 MB", why)

    def test_cap_is_clamped_on_darwin(self):
        self.assertEqual(b.guard(1 << 30, darwin=True, total_mb=65536, wire_limit=56349970923, server=True),
                         (56349970923 // (1 << 20) - 8192, None))
        self.assertEqual(b.guard(1000, darwin=True, total_mb=131072, wire_limit=None, server=True), (1000, None))
        self.assertEqual(b.guard(131072, darwin=True, total_mb=131072, wire_limit=None, server=True), (98304, None))

    def test_no_server_refused_on_darwin(self):
        cap, why = b.guard(1000, darwin=True, total_mb=65536, wire_limit=None, server=False)
        self.assertEqual(cap, 0)
        self.assertIn("no ragon-serve", why)

    def test_no_server_allowed_with_flag_keeps_the_clamp(self):
        self.assertEqual(b.guard(1 << 30, allow_no_server=True, darwin=True, total_mb=131072, wire_limit=None,
                                 server=False), (98304, None))

    def test_other_platforms_unchanged(self):
        self.assertEqual(b.guard(1 << 30, darwin=False, total_mb=65536, server=False), (1 << 30, None))

    def test_main_refuses_without_a_server_on_darwin(self):
        import unittest.mock as um
        with um.patch.object(b.hostmem, "MAC", True), um.patch.object(b.hostmem, "total_mb", return_value=65536), \
                um.patch.object(b, "read_wire_limit", return_value=None), \
                um.patch.object(b, "server_running", return_value=False), \
                um.patch.object(b.hostmem, "available_mb", side_effect=AssertionError("must not read memory")):
            self.assertEqual(b.main(["--target-mb", "20000"]), 3)

    def test_gate_room_squeeze_passes_allow_no_server(self):
        import re
        src = open(os.path.join(HERE, "gate.py")).read()
        self.assertIn('"--cap-mb", str(cap), "--allow-no-server"', src)
        self.assertIsNone(re.search(r'start_ballast.*allow-no-server', src))


if __name__ == "__main__":
    unittest.main()
