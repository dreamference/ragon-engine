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


PARETO, COREWEAVE = TAGS[3:], TAGS[:3]
META_X = dict(META, second="coreweave")


class F5CrossTest(unittest.TestCase):
    """Rule version 2 (f5x): M from the per-provider references, three forms, the upstream v placebo sign test."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.vocab = compare.Vocab(write_tokenizer(self.d))
        self.groups, self.engine = {}, {}

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, pid, refs, engine_ids):
        self.groups[(pid, "low")] = [dict(r, prompt_id=pid) for r in refs]
        self.engine[(pid, "low")] = line(pid, engine_ids)

    def add_kind(self, pid, kind):
        """both: all 6 say 'ab', the engine 'xb' (BUG against both at p = 0); pareto / coreweave: only that provider
        says 'ab', the other 'xb' as the engine does (BUG against that provider alone at p = 0); none: never BUG."""
        if kind == "both":
            self.add(pid, [ref([0, 1, USER], TAGS)], [5, 1, USER])
        elif kind == "none":
            self.add(pid, [ref([0, 1, USER], TAGS)], [0, 1, USER])
        else:
            own, other = (PARETO, COREWEAVE) if kind == "pareto" else (COREWEAVE, PARETO)
            self.add(pid, [ref([0, 1, USER], own), ref([5, 1, USER], other)], [5, 1, USER])

    def rows(self):
        cal = compare.calibrate_x(self.groups, self.vocab, 0.5, ["pareto", "coreweave"], set(EOS))
        eng = {k: o["ids"] for k, o in self.engine.items()}
        return compare.judge_x(eng, self.groups, cal, self.vocab, 0.5, "pareto", set(EOS))["rows"]

    def prep(self, rows=None):
        return f5_prep.prepare_x(rows or self.rows(), self.groups, self.engine, self.vocab, META_X)

    def test_m_reference_pareto_first_and_captured_per_provider(self):
        self.add_kind("pA", "both")
        self.add_kind("pB", "pareto")
        self.add_kind("pC", "coreweave")
        self.add_kind("pE", "none")
        # pD: BUG against both at different tokens: pareto 'ab' leaves the engine's 'ac' at token 1, coreweave's 'xb'
        # at token 0: pareto's divergence is used
        self.add("pD", [ref([0, 1, USER], PARETO), ref([5, 1, USER], COREWEAVE)], [0, 2, USER])
        items, force = self.prep()
        got = {i["prompt_id"]: (i["reference"], i["both_bug"], i["p"], i["captured"]) for i in items}
        self.assertEqual(got, {"pA": ("pareto", True, 0, {"0": PARETO}),
                               "pB": ("pareto", False, 0, {"0": PARETO}),
                               "pC": ("coreweave", False, 0, {"0": COREWEAVE}),
                               "pD": ("pareto", True, 1, {"1": PARETO})})
        self.assertEqual([f["prefix"] for f in force], [[], [], [], [0]])
        d = next(i for i in items if i["prompt_id"] == "pD")
        self.assertEqual((d["refs"], d["prefix_is_engine"], d["engine_token"]),
                         ({"pareto": "BUG", "coreweave": "BUG"}, True, 2))

    def test_a_window_survives_only_from_the_references_own_captures(self):
        # all 6 say 'ab', the near-tie window for 'c' came from pareto:0: the engine's 'ac' is NEAR_TIE against
        # pareto and BUG against coreweave (margin unknown): in M, reference coreweave, not both
        near = [[-0.01, [[0, -0.01]]], [-0.5, [[1, -0.5], [2, -0.8]]]]
        self.add("pW", [ref([0, 1, USER], PARETO + COREWEAVE, lp=near)], [0, 2, USER])
        items, _ = self.prep()
        self.assertEqual([(i["reference"], i["both_bug"], i["refs"]) for i in items],
                         [("coreweave", False, {"pareto": "NEAR_TIE", "coreweave": "BUG"})])
        self.assertEqual((items[0]["provider_margin"], items[0]["margin_kind"]), (None, "none"))

    def test_rows_that_disagree_with_compare_are_refused(self):
        self.add_kind("pA", "both")
        self.add_kind("pB", "pareto")
        rows = self.rows()
        bad = [dict(rows[0], refs={"pareto": "BUG", "coreweave": "SEEN"}), rows[1]]
        with self.assertRaises(ValueError):
            self.prep(bad)
        with self.assertRaises(ValueError):
            self.prep([dict(rows[0], status="MATCH"), rows[1]])
        with self.assertRaises(ValueError):
            self.prep([dict(rows[0], refs={"pareto": "BUG"}), rows[1]])  # one provider's status missing

    def test_the_floors_rows_and_an_empty_file_are_refused(self):
        # the floor's --json rows carry D0x only: no BUG anywhere, so without the shape check M = 0 and f5x passes
        self.add_kind("pA", "both")
        self.add_kind("pE", "none")
        floor = [{"prompt_id": pid, "effort": "low", "D0x": 6.0} for pid in ("pA", "pE")]
        with self.assertRaises(ValueError):
            self.prep(floor)
        with self.assertRaises(ValueError):
            f5_prep.prepare_x([], self.groups, self.engine, self.vocab, META_X)

    def test_version_1_rows_and_rows_short_of_the_reference_are_refused(self):
        # version 1's leave-one-out rows: a status and 6 subsets, no per-provider statuses, BUG or not
        self.add_kind("pA", "both")
        self.add_kind("pE", "none")
        for st in ("BUG", "MATCH"):
            loo = [{"prompt_id": pid, "effort": "low", "D0": 9.0, "status": st, "De": 9.0, "subsets": [st] * 6}
                   for pid in ("pA", "pE")]
            with self.assertRaises(ValueError):
                self.prep(loo)
        rows = self.rows()
        self.assertEqual(len(self.prep(rows)[0]), 1)
        with self.assertRaises(ValueError):
            self.prep(rows[:1])  # one item of the reference has no row
        with self.assertRaises(ValueError):
            self.prep(rows + rows[:1])  # a second row for one item

    def probe(self, pid, pick, digest=None):
        return line(pid, [pick], [digest or f"x{pid}"], forced=0, picks=[pick])

    def table(self, kinds: dict, up_hit: set, plc_hit: set, ab_hit=frozenset(), edit=None):
        """Items of the given kinds (all at p = 0, captured token 0, the engine's pick 5); each form picks 0
        (captured) on its hit set, else 5. The absorbed form reproduces the engine's digest unless it hits."""
        for pid, kind in kinds.items():
            self.add_kind(pid, kind)
        items, _ = self.prep()
        if edit:
            edit(items)
        forms = {"ab": [self.probe(p, 0 if p in ab_hit else 5, None if p in ab_hit else f"d{p}0") for p in kinds],
                 "up": [self.probe(p, 0 if p in up_hit else 5) for p in kinds],
                 "plc": [self.probe(p, 0 if p in plc_hit else 5) for p in kinds]}
        paths = []
        for name, lines in forms.items():
            path = self.d / f"{name}.jsonl"
            path.write_text("".join(json.dumps(o) + "\n" for o in lines))
            paths.append(str(path))
        (self.d / "items.json").write_text(json.dumps(items))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = f5_table.main(["--placebo", str(self.d / "items.json")] + paths)
        return code, out.getvalue(), err.getvalue()

    def test_sign_test_edges(self):
        self.assertAlmostEqual(f5_table.sign_p(6, 9)[0], 0.849121, places=5)  # the first look's numbers
        self.assertEqual(f5_table.sign_p(6, 9)[1], False)
        self.assertEqual(f5_table.sign_p(0, 30), (1.0, False))  # K v P on the first look: never a fail of b
        self.assertEqual(f5_table.sign_p(0, 0), (1.0, False))
        self.assertEqual(f5_table.sign_p(7, 0), (1 / 128, True))
        self.assertEqual(f5_table.sign_p(6, 0), (1 / 64, False))
        self.assertEqual(f5_table.sign_p(10, 1)[1], True)  # 12 / 2048
        self.assertEqual(f5_table.sign_p(10, 2)[1], False)  # 79 / 4096 = 0.0193

    def test_upstream_beats_placebo_on_m_fails(self):
        kinds = {f"p{i}": "pareto" for i in range(7)}
        code, out, _ = self.table(kinds, up_hit=set(kinds), plc_hit=set())
        self.assertEqual(code, 1)
        self.assertIn("M (BUG against at least one reference): 7 items; captured token: upstream N = 7, absorbed "
                      "K = 0, placebo P = 0", out)
        self.assertIn("upstream v placebo: b = 7, c = 0, one-sided p = 0.007812: FAIL (p < 0.01)", out)
        self.assertIn("the items BUG against both: 0 items", out)
        self.assertIn("f5x FAILS", out)

    def test_both_bug_set_fails_on_its_own(self):
        # both-BUG items: upstream 7, placebo 0 (p = 1/128); M adds 3 pareto-only items where only the placebo
        # gets the captured token: b 7, c 3 on M, p = 0.17, a pass there; the both-BUG test still fails
        kinds = {**{f"b{i}": "both" for i in range(7)}, **{f"o{i}": "pareto" for i in range(3)}}
        both = {f"b{i}" for i in range(7)}
        code, out, _ = self.table(kinds, up_hit=both, plc_hit={f"o{i}" for i in range(3)})
        self.assertIn("upstream v placebo: b = 7, c = 3, one-sided p = 0.1719: pass", out)
        self.assertIn("the items BUG against both: 7 items", out)
        self.assertIn("b = 7, c = 0, one-sided p = 0.007812: FAIL", out)
        self.assertEqual(code, 1)

    def test_placebo_sized_gap_passes_and_k_v_p_is_only_reported(self):
        # upstream 6, placebo 9 of 12 (the first look's b 6, c 9 shape); absorbed never captured: K v P b 0, c 9
        kinds = {f"p{i}": "both" for i in range(15)}
        code, out, _ = self.table(kinds, up_hit={f"p{i}" for i in range(6)}, plc_hit={f"p{i}" for i in range(6, 15)})
        self.assertEqual(code, 0, out)
        self.assertIn("b = 6, c = 9, one-sided p = 0.8491: pass", out)
        self.assertIn("reported beside only: absorbed v placebo b = 0, c = 9", out)
        self.assertIn("f5x passes", out)
        self.assertIn("reproduces the rung f run's digests (prefix = the engine's own ids): 15 of 15", out)

    def test_missing_line_and_digest_gate(self):
        kinds = {"p0": "both", "p1": "pareto"}
        code, out, err = self.table(kinds, set(), set(), edit=lambda items: items.append(
            dict(items[0], prompt_id="p9")))  # an item with no probe line in any form
        self.assertEqual((code, out), (2, ""))
        self.assertIn("p9 low: no absorbed probe line", err)
        self.groups, self.engine = {}, {}
        code, out, err = self.table(kinds, set(), set(), ab_hit={"p0"})  # absorbed picks 0, not the run's token 5
        self.assertEqual(code, 3)
        self.assertIn("means nothing", err)

    def test_v1_call_unchanged(self):
        self.assertEqual(f5_table.main(["a", "b"]), 2)
        self.assertEqual(f5_table.main(["--placebo", "a", "b", "c"]), 2)


if __name__ == "__main__":
    unittest.main()
