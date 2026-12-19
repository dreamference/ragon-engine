#!/usr/bin/env python3
"""Self-test of f5_prep.py and f5_table.py on compare_test's synthetic tokenizer: no model weights, no network."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402
import f5_prep  # noqa: E402
import f5_table  # noqa: E402
from compare_test import USER, EOS, ref, write_tokenizer  # noqa: E402

TAGS = ["coreweave:0", "coreweave:1", "coreweave:2", "pareto:0", "pareto:1", "pareto:2"]
META = {"near_tie": 0.5, "eos_ids": EOS, "pinned": "pareto"}


def line(pid, ids, digests=None, **extra):
    return {"prompt_id": pid, "effort": "low", "ids": ids, "gaps": [0.25] * len(ids),
            "digests": digests or [f"d{pid}{i}" for i in range(len(ids))], **extra}


class F5Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.vocab = compare.Vocab(write_tokenizer(self.d))
        # pA: every capture says "ab", the engine "xb": BUG over all 6 at the first token (p = 0).
        # pB: the engine says what coreweave:0 alone says: SEEN over all 6, BUG only without coreweave:0, at p = 1.
        # pC: the engine says what every capture says: never BUG, not in M.
        self.groups = {
            ("pA", "low"): [ref([0, 1, USER], TAGS, prompt="pA")],
            ("pB", "low"): [ref([0, 1, USER], TAGS[1:], prompt="pB"), ref([0, 2, USER], TAGS[:1], prompt="pB")],
            ("pC", "low"): [ref([0, 1, USER], TAGS, prompt="pC")],
        }
        self.engine = {("pA", "low"): line("pA", [5, 1, USER]), ("pB", "low"): line("pB", [0, 2, USER]),
                       ("pC", "low"): line("pC", [0, 1, USER])}
        self.loo = [{"prompt_id": "pA", "effort": "low", "status": "BUG", "subsets": ["BUG"] * 6},
                    {"prompt_id": "pB", "effort": "low", "status": "SEEN", "subsets": ["BUG"] + ["SEEN"] * 5},
                    {"prompt_id": "pC", "effort": "low", "status": "MATCH", "subsets": ["MATCH"] * 6}]

    def tearDown(self):
        self.tmp.cleanup()

    def prep(self, loo=None):
        return f5_prep.prepare(loo or self.loo, self.groups, self.engine, self.vocab, META)

    def test_m_is_every_item_bug_in_a_subset_p0_included(self):
        items, force = self.prep()
        self.assertEqual([(i["prompt_id"], i["reference"]) for i in items], [("pA", "all"), ("pB", "without coreweave:0")])
        self.assertEqual(force, [{"prompt_id": "pA", "effort": "low", "prefix": []},
                                 {"prompt_id": "pB", "effort": "low", "prefix": [0]}])
        a, b = items
        self.assertEqual((a["p"], a["captured"], a["engine_token"], a["prefix_is_engine"]), (0, {"0": TAGS}, 5, True))
        self.assertEqual(a["engine_digests"], ["dpA0"])
        # the capture the engine matched is left out of the captured tokens: the absorbed form cannot gain by it
        self.assertEqual((b["p"], b["captured"], b["engine_token"]), (1, {"1": TAGS[1:]}, 2))

    def test_rows_that_disagree_with_compare_are_refused(self):
        loo = [dict(self.loo[0], status="NEAR_TIE")] + self.loo[1:]
        with self.assertRaises(ValueError):
            self.prep(loo)
        loo = [self.loo[0], dict(self.loo[1], subsets=["SEEN"] * 5 + ["BUG"])]  # BUG without pareto:2: not so
        with self.assertRaises(ValueError):
            self.prep(loo)

    def probe(self, pid, ids, picks, digests=None):
        return line(pid, ids, digests, forced=len(ids) - 1, picks=picks)

    def table(self, ab, up, edit=None):
        items, _ = self.prep()
        if edit:
            edit(items)
        paths = []
        for name, lines in (("ab", ab), ("up", up)):
            p = self.d / f"{name}.jsonl"
            p.write_text("".join(json.dumps(o) + "\n" for o in lines))
            paths.append(str(p))
        (self.d / "items.json").write_text(json.dumps(items))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = f5_table.main([str(self.d / "items.json")] + paths)
        return code, out.getvalue(), err.getvalue()

    def absorbed(self):  # the engine's own picks: the rung f run's tokens and digests
        return [self.probe("pA", [5], [5], ["dpA0"]), self.probe("pB", [0, 2], [0, 2], ["dpB0", "dpB1"])]

    def test_upstream_captured_more_often_fails(self):
        up = [self.probe("pA", [0], [0]), self.probe("pB", [0, 1], [0, 1])]
        code, out, _ = self.table(self.absorbed(), up)
        self.assertEqual(code, 1)
        self.assertIn("N = 2 of M = 2, absorbed form at K = 0", out)
        self.assertIn("over the 1 items BUG against all captures: N = 1, K = 0", out)
        self.assertIn("rung f FAILS on f5", out)

    def test_equal_counts_do_not_fail(self):
        code, out, _ = self.table(self.absorbed(), self.absorbed())
        self.assertEqual(code, 0)
        self.assertIn("N = 0 of M = 2, absorbed form at K = 0", out)
        self.assertIn("reproduces the rung f run's digests (prefix = the engine's own ids): 2 of 2", out)

    def test_a_subset_only_item_does_not_hide_n_above_k_over_all_captures(self):
        # pA (all captures): upstream captured, absorbed not; pB (subset only): absorbed captured, upstream not.
        # Over M, N = K = 1; over the all-captures items N = 1 > K = 0: still a failure. pB's prefix is taken as
        # not the engine's own (a token-boundary item), the case where the absorbed form can give a captured token.
        def boundary(items):
            items[1].update(prefix_is_engine=False, engine_digests=None)

        ab = [self.absorbed()[0], self.probe("pB", [0, 2], [0, 1], ["x", "y"])]
        up = [self.probe("pA", [0], [0]), self.probe("pB", [0, 2], [0, 2])]
        code, out, _ = self.table(ab, up, boundary)
        self.assertIn("N = 1 of M = 2, absorbed form at K = 1", out)
        self.assertIn("rung f FAILS on f5", out)
        self.assertEqual(code, 1)

    def test_a_missing_or_misforced_line_gives_no_count(self):
        code, out, err = self.table(self.absorbed(), self.absorbed()[1:])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("pA low: no upstream probe line", err)
        code, out, err = self.table(self.absorbed(), [self.probe("pA", [0], [0]), self.probe("pB", [7, 1], [0, 1])])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("pB low: the upstream line is not forced with the item's prefix", err)

    def test_absorbed_probe_that_is_not_the_rung_f_engine(self):
        ab = [self.probe("pA", [5], [5], ["other"]), self.absorbed()[1]]
        code, out, err = self.table(ab, self.absorbed())
        self.assertEqual(code, 3)
        self.assertIn("1 of 2", out)
        self.assertIn("means nothing", err)

    def test_control_counts_picks_that_leave_the_prefix(self):
        up = [self.probe("pA", [0], [0]), self.probe("pB", [0, 1], [3, 1])]
        code, out, _ = self.table(self.absorbed(), up)
        self.assertIn("absorbed 0 of 2, upstream 1 of 2", out)
        self.assertIn("leaves at 0", out)


if __name__ == "__main__":
    unittest.main()
