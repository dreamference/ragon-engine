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
from pathlib import Path
from unittest.mock import Mock, patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ballast as b  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "agentlong"))
import hostmem  # noqa: E402
import mem_guard  # noqa: E402
import gate as g  # noqa: E402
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
                           "health_failures": 0, "guard_fired": False, "mem_available_mb_min": 9900})
        recs["P3"].append({"done": True, "rep": rep, "server": {"sparse_head": True}, "outputs": outputs(),
                           "errors": 0, "evictions": 12})
        recs["P4"].append({"done": True, "rep": rep, "server": {"sparse_head": True}, "admitted_after_s": 0.6,
                           "metrics": {"stream_decode_tps_mean": 30.2}})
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
                 ({"mem_available_mb_min": 8000}, "P2#2 MemAvailable never below 8192 MB")]
        for change, name in cases:
            r = run()
            r["P2"][1].update(change)
            self.assertEqual(failing(p.evaluate(r)), [name], change)
        r = run()
        r["P2"][1]["outputs"]["t03#0"] = "other"
        self.assertIn("P2#2 finished requests equal to the unloaded run", failing(p.evaluate(r)))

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
        r = run()   # L1 median 30.4, spread 0.4: back means at or above 30.0
        r["P4"][1]["metrics"]["stream_decode_tps_mean"] = 29.9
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
        c = b.WinChunks() if sys.platform == "win32" else b.Chunks()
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
        for name in ("gb10", "win2", "strix_linux"):
            with open(os.path.join(HERE, f"{name}.json")) as f:
                pr = json.load(f)
            for k in ("model", "draft", "sparse_head"):
                self.assertLessEqual({"repo", "revision"}, set(pr[k]))
                self.assertLessEqual(set(pr[k]), {"repo", "revision", "dir"})
            self.assertIsNone(b.check_target(pr["p2"]["target_mb"]))
            self.assertLess(pr["p2"]["target_mb"], int(pr["p2"]["server_flags"]["--admit-reserve-mb"]))
            self.assertEqual(pr["p3"]["server_flags"]["--sessions"], "8")
            self.assertNotIn("--sparse-head-dir", pr["serve_args"])   # the driver adds it from the snapshot
            self.assertLessEqual(set(pr.get("estimate", {})), set(g.ESTIMATE))
            self.assertEqual(len(pr["p1_cases"]), 2)

    def test_host_memory_is_readable_here(self):
        m = hostmem.mem_now()
        self.assertGreater(m["mem_available_mb"], 0)
        self.assertIn("pressure", m)
        self.assertGreater(hostmem.mem_available_mb(), 0)


class AmdMemory(unittest.TestCase):
    def test_driver_cards_only_and_partial_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp)
            driver = drm / "amdgpu"
            driver.mkdir()
            for name in ("card1", "card1-DP-1", "renderD128", "card0"):
                device = drm / name / "device"
                device.mkdir(parents=True)
                if name != "card0":
                    (device / "driver").symlink_to(driver)
                for key in hostmem.AMD_COUNTERS:
                    (device / ("mem_info_" + key)).write_text("123456789")
            self.assertEqual(hostmem.amdgpu_memory(drm), {"card1": dict.fromkeys(hostmem.AMD_COUNTERS, 123456789)})
            (drm / "card1/device/mem_info_gtt_used").unlink()
            self.assertIsNone(hostmem.amdgpu_memory(drm)["card1"]["gtt_used"])

    def test_release_checks_both_pools_and_requires_the_same_adapter(self):
        base = {"card0": {"vram_used": 64, "vram_total": 64 << 30, "gtt_used": 77, "gtt_total": 32 << 30}}
        for pool in ("vram_used", "gtt_used"):
            sample = copy.deepcopy(base)
            sample["card0"][pool] += 1 << 30
            self.assertTrue(g.gpu_released(base, sample))
            sample["card0"][pool] += 1
            self.assertFalse(g.gpu_released(base, sample))
            sample["card0"][pool] = None
            self.assertFalse(g.gpu_released(base, sample))
        self.assertFalse(g.gpu_released({}, {}))
        self.assertFalse(g.gpu_released(base, {"card1": base["card0"]}))

    def test_resume_requires_post_stop_reading_and_keeps_original_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            gate = g.Gate.__new__(g.Gate)
            gate.out, gate.check_gpu = Path(tmp), True
            step = gate.out / "rep1/L1"
            step.mkdir(parents=True)
            gate.path(1, "L1").write_text('{"done": true}')
            base = {"card0": dict.fromkeys(hostmem.AMD_COUNTERS, 1024)}
            path = step / "release.json"
            with patch.object(g, "amdgpu_memory", return_value=base):
                gate.begin_gpu_check(path)
                self.assertFalse(gate.done(1, "L1"))
                gate.end_gpu_check(path)
                self.assertTrue(gate.done(1, "L1"))
            with patch.object(g, "amdgpu_memory", return_value={}):
                with self.assertRaises(g.GpuReleaseError):
                    gate.begin_gpu_check(path)
            r = run()
            r["L1"][0]["gpu_release"] = {"release": {"ok": False}}
            self.assertIn("L1#1 release VRAM and GTT returned to baseline", failing(p.evaluate(r)))

    def test_paged_evictions_use_idle_sessions_and_recover_older_logs(self):
        r = run()
        rec = r["P3"][0]
        rec.update(kv_reclaims=3, evictions=0)
        with tempfile.TemporaryDirectory() as tmp:
            gate = g.Gate.__new__(g.Gate)
            gate.out, gate.check_gpu = Path(tmp), False
            gate.a = Mock(reps=1)
            log = gate.out / "rep1/P3/server.log"
            log.parent.mkdir(parents=True)
            record_path = gate.path(1, "P3")
            record_path.write_text(json.dumps(rec))
            prefix = "KV pool: 3 prefix KV store entries evicted for 10 pages"
            idle = "KV pool: idle session 2 evicted (3 pages its own) for 10 pages"
            for lines, expected in (([], None), ([prefix], 0), ([prefix, idle, idle], 2)):
                if lines:
                    log.write_text("\n".join(lines))
                graded = gate.records()["P3"][0]
                self.assertEqual(graded["kv_session_evictions"], expected)
                r["P3"][0] = graded
                self.assertEqual(failing(p.evaluate(r)), [] if expected else ["P3#1 sessions were evicted (LRU)"])
            self.assertEqual(json.loads(record_path.read_text()), rec)
            for measured in (0, None, 2):
                record_path.write_text(json.dumps(dict(rec, kv_session_evictions=measured)))
                self.assertEqual(gate.records()["P3"][0]["kv_session_evictions"], measured)

    def test_missing_turn_and_absent_kv_pressure_fail(self):
        r = run()
        r["P2"][0]["turns_accounted"] = False
        r["P3"][0].update(kv_reclaims=0, kv_session_evictions=1)
        self.assertEqual(failing(p.evaluate(r)), ["P2#1 every request finished or was refused with host_memory_low",
                                                  "P3#1 reclaimed KV pages under pressure"])


class Freeze(unittest.TestCase):
    def test_a_gap_over_30_s_is_a_freeze(self):
        r = run()
        r["P2"][0]["memory"] = {"sample_gap_max_s": 31.0}
        r["L1"][1].setdefault("server", {})["health_gap_max_s"] = 45.0
        self.assertEqual(failing(p.evaluate(r)), ["L1#2 no freeze (no gap over 30 s, no watchdog kill)",
                                                  "P2#1 no freeze (no gap over 30 s, no watchdog kill)"])

    def test_gaps_up_to_30_s_pass_and_old_records_are_not_judged(self):
        r = run()
        r["P3"][0]["memory"] = {"sample_gap_max_s": 30.0}
        r["P3"][0].setdefault("server", {})["health_gap_max_s"] = 12.5
        checks = p.evaluate(r)
        self.assertEqual(failing(checks), [])
        self.assertEqual(len([c for c in checks if "no freeze" in c["name"]]), 1)

    def test_a_watchdog_kill_fails(self):
        r = run()
        r["P3"][2]["watchdog"] = "watchdog: P3 of repetition 3 over 6000 s; killed 4242"
        self.assertEqual(failing(p.evaluate(r)), ["P3#3 no freeze (no gap over 30 s, no watchdog kill)"])


class Guard(unittest.TestCase):
    def test_linux_rule(self):
        ok = {"mem_available_mb": 20000, "full_avg10": 0.0, "full_avg60": 0.0}
        self.assertEqual(mem_guard.verdict(ok, 0), (None, 0))
        self.assertIn("floor", mem_guard.verdict(dict(ok, mem_available_mb=8000), 0)[0])
        self.assertIn("avg60", mem_guard.verdict(dict(ok, full_avg60=25.0), 0)[0])
        self.assertEqual(mem_guard.verdict(dict(ok, full_avg10=60.0), 3), (None, 4))
        self.assertIn("for 5 s", mem_guard.verdict(dict(ok, full_avg10=60.0), 4)[0])

    def test_windows_rule_is_the_floor_on_available_or_commit_headroom(self):
        ok = {"mem_available_mb": 20000, "committed_mb": 90000, "commit_limit_mb": 136000, "pressure": 5000.0}
        self.assertEqual(mem_guard.verdict(ok, 0), (None, 0))   # paging is recorded, not acted on
        self.assertTrue(mem_guard.verdict(dict(ok, mem_available_mb=8191), 0)[0].startswith("available memory 8191"))
        self.assertTrue(mem_guard.verdict(dict(ok, committed_mb=128000), 0)[0].startswith("commit headroom 8000"))


LONG_CONVERSATION_SHA256 = "3ff604e15118094d066350de9f708936723d42b3874855606ad8fe5aa197c14f"

if __name__ == "__main__":
    unittest.main()
