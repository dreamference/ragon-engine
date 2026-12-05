#!/usr/bin/env python3
"""Tests for the fork bench's host side (no GPU, no server): arms.sh's exit status with docker, curl and the bench
stubbed, run.py's plan after a restart, and table.py's re-read per fork.

    python3 bench/fork/fork_bench_test.py
"""
import os
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run  # noqa: E402
import table  # noqa: E402


class Table(unittest.TestCase):
    def row(self, arm):
        forks = [{"ttft": 0.5, "prompt_tokens": 400, "cached_tokens": 0, "finish": "length"} for _ in range(4)]
        return {"arm": arm, "k": 4, "forks": forks,
                "agg": {"gauges_before": {}, "gauges_peak": {}, "counters": {}, "wall_s": 1.0}}

    def test_n_arm_counts_the_shared_prompt_once(self):
        # One request with n=4 and a 400-token uncached prompt: 100 tokens re-read per fork, not 400.
        self.assertEqual(table.figures(self.row("n"), None)["reread"], 100)

    def test_requests_arm_counts_every_request(self):
        self.assertEqual(table.figures(self.row("requests"), None)["reread"], 400)


class RestartPlan(unittest.TestCase):
    def seen(self, *cases):
        return {f"tf/requests/50000/{c}/0" for c in cases}

    def test_fresh_rep_runs_every_case(self):
        self.assertEqual(run.rep_plan("tf", "requests", 50000, 0, [2, 4], True, set()), [(2, True), (4, True)])

    def test_owed_retention_row_rebuilds_its_history(self):
        # Interrupted after the last fork row: the retention row is still owed, so its parent and the last fork case
        # are run again, not recorded.
        self.assertEqual(run.rep_plan("tf", "requests", 50000, 0, [2, 4], True, self.seen(2, 4)), [(4, False)])

    def test_finished_rep_runs_nothing(self):
        self.assertEqual(run.rep_plan("tf", "requests", 50000, 0, [2, 4], True, self.seen(2, 4, "retention")), [])
        self.assertEqual(run.rep_plan("tf", "requests", 50000, 0, [2, 4], False, self.seen(2, 4)), [])

    def test_partial_rep_runs_what_is_left(self):
        self.assertEqual(run.rep_plan("tf", "requests", 50000, 0, [2, 4], True, self.seen(2)), [(4, True)])


class ArmsExit(unittest.TestCase):
    def run_arm(self, arm, bench_rc=0, pytest_rc=0):
        with tempfile.TemporaryDirectory() as d:
            bin_dir = os.path.join(d, "bin")
            os.mkdir(bin_dir)
            stubs = {
                "docker": "#!/bin/sh\ncase $1 in inspect) echo true ;; esac\nexit 0\n",
                "curl": "#!/bin/sh\nexit 0\n",
                "python3": f"#!/bin/sh\nexit {bench_rc}\n",
                "pytest-stub": f"#!/bin/sh\nexit {pytest_rc}\n",
            }
            for name, body in stubs.items():
                path = os.path.join(bin_dir, name)
                with open(path, "w") as f:
                    f.write(body)
                os.chmod(path, stat.S_IRWXU)
            env = {"PATH": bin_dir + ":/usr/bin:/bin", "HF_CACHE": d, "DF_CACHE": d, "MODEL": "m", "DRAFT": "d",
                   "SPARSE": "s", "CHAT_TEMPLATE": "t", "RAGON_IMAGE": "r", "SGLANG_IMAGE": "g", "TESTS_DIR": d,
                   "PYTEST": os.path.join(bin_dir, "pytest-stub")}
            out = os.path.join(d, "out")
            return subprocess.run(["bash", os.path.join(HERE, "arms.sh"), arm, out], env=env,
                                  capture_output=True, text=True).returncode

    def test_failed_server_tests_fail_the_arm(self):
        self.assertNotEqual(self.run_arm("paged-t", pytest_rc=1), 0)
        self.assertEqual(self.run_arm("paged-t"), 0)

    def test_failed_bench_fails_the_arm(self):
        self.assertNotEqual(self.run_arm("paged", bench_rc=1), 0)
        self.assertEqual(self.run_arm("paged"), 0)


if __name__ == "__main__":
    unittest.main()
