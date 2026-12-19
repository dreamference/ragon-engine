#!/usr/bin/env python3
"""Self-test of compare.py and reference.py on a synthetic tokenizer: no model weights, no network."""
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402
import reference  # noqa: E402

# printable ASCII tokens are their own byte-level strings; the space byte is spelled with "Ġ"
VOCAB = {"a": 0, "b": 1, "c": 2, "ab": 3, "Ġ": 4, "x": 5, "y": 6, "</think>": 7}
USER, OBS = 10, 11
EOS = [USER, OBS]


def write_tokenizer(d: Path) -> Path:
    p = d / "tokenizer.json"
    p.write_text(json.dumps({"model": {"vocab": {k: v for k, v in VOCAB.items() if k != "</think>"}},
                             "added_tokens": [{"id": 7, "content": "</think>"}, {"id": USER, "content": "<|user|>"},
                                              {"id": OBS, "content": "<|observation|>"}]}))
    return p


def ref(ids, captures, finish="stop", lp=None, lp_offset=0, prompt="p0", effort="low", think_end=None):
    return {"prompt_id": prompt, "class": "short", "effort": effort, "ids": ids, "finish": finish,
            "think_end": think_end, "captures": captures, "lp_from": captures[0] if lp else None,
            "lp_offset": lp_offset if lp else None, "lp": lp}


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.vocab = compare.Vocab(write_tokenizer(self.d))

    def tearDown(self):
        self.tmp.cleanup()

    def cmp(self, engine, refs, t=0.5):
        return compare.compare(engine, refs, self.vocab, t, "pareto", set(EOS))

    def test_identical_is_match(self):
        r = self.cmp([0, 1, USER], [ref([0, 1, USER], ["pareto:0", "pareto:1", "pareto:2"])])
        self.assertEqual(r["status"], "MATCH")

    def test_same_text_other_tokens_is_text_match(self):
        r = self.cmp([3, USER], [ref([0, 1, USER], ["pareto:0"])])  # "ab" against "a" + "b"
        self.assertEqual(r["status"], "TEXT_MATCH")

    def test_whole_answer_of_another_capture_is_seen(self):
        refs = [ref([0, 1, USER], ["pareto:0", "pareto:1"]), ref([0, 2, USER], ["coreweave:0"])]
        self.assertEqual(self.cmp([0, 2, USER], refs)["status"], "SEEN")

    def test_small_gap_is_near_tie(self):
        lp = [[-0.01, [[0, -0.01]]], [-0.5, [[1, -0.5], [2, -0.8], [5, -3.0]]]]
        r = self.cmp([0, 2, USER], [ref([0, 1, USER], ["pareto:0"], lp=lp)])
        self.assertEqual((r["status"], r["pos"], r["margin_kind"]), ("NEAR_TIE", 1, "exact"))
        self.assertAlmostEqual(r["margin"], 0.3)

    def test_clear_gap_is_bug_and_named(self):
        lp = [[-0.01, [[0, -0.01]]], [-0.1, [[1, -0.1], [2, -2.1], [5, -3.0]]]]
        r = self.cmp([0, 2, USER], [ref([0, 1, USER], ["pareto:0"], lp=lp)])
        self.assertEqual((r["status"], r["ref_token"], r["engine_token"]), ("BUG", "b", "c"))
        self.assertAlmostEqual(r["margin"], 2.0)

    def test_token_outside_top_list_is_a_lower_bound_bug(self):
        lp = [[-0.01, [[0, -0.01]]], [-0.1, [[1, -0.1], [5, -0.4]]]]
        r = self.cmp([0, 2, USER], [ref([0, 1, USER], ["pareto:0"], lp=lp)], t=5.0)
        self.assertEqual((r["status"], r["margin_kind"]), ("BUG", "lower_bound"))

    def test_chosen_only_logprob_never_makes_a_near_tie(self):
        lp = [[-0.01, [[0, -0.01]]], [-0.69, [[1, -0.69]]]]  # p(chosen) = 0.5: the other token may be just as likely
        r = self.cmp([0, 2, USER], [ref([0, 1, USER], ["coreweave:0"], lp=lp)], t=5.0)
        self.assertEqual((r["status"], r["margin_kind"]), ("BUG", "lower_bound"))

    def test_no_logprobs_is_a_bug(self):
        r = self.cmp([0, 2, USER], [ref([0, 1, USER], ["pareto:0"])], t=100.0)
        self.assertEqual((r["status"], r["margin_kind"]), ("BUG", "none"))

    def test_truncated_reference_compares_to_its_end(self):
        self.assertEqual(self.cmp([0, 1, 2, 5, USER], [ref([0, 1], ["pareto:0"], finish="length")])["status"], "MATCH")
        # an engine at the captures' budget (as long as the longest capture, no stop token) is compared to its end
        self.assertEqual(self.cmp([0, 1, 2, 5], [ref([0, 1, 2, USER], ["pareto:0"])])["status"], "BUG")
        self.assertEqual(self.cmp([0, 1, 2, 5], [ref([0, 1, 2, 5], ["pareto:0"], finish="length")])["status"],
                         "MATCH")

    def test_empty_or_short_engine_answer_is_truncated_never_a_match(self):
        refs = [ref([0, 1, 2, USER], ["pareto:0"])]
        self.assertEqual(self.cmp([], refs)["status"], "TRUNCATED")
        self.assertEqual(self.cmp([0], refs)["status"], "TRUNCATED")
        self.assertEqual(self.cmp([0, 1], refs)["status"], "TRUNCATED")
        # an engine that stopped early (its stop token) is not a truncation
        self.assertEqual(self.cmp([0, USER], [ref([0, 1, 2, USER], ["pareto:0"])])["status"], "BUG")

    def test_divergence_is_judged_where_the_engine_leaves_the_last_capture(self):
        lp_cw = [[-0.01, [[0, -0.01]]], [-0.01, [[2, -0.01]]], [-0.2, [[5, -0.2], [6, -0.3]]]]
        refs = [ref([0, 1, USER], ["pareto:0", "pareto:1"]), ref([0, 2, 5, USER], ["coreweave:0"], lp=lp_cw)]
        r = self.cmp([0, 2, 6, USER], refs)
        self.assertEqual((r["status"], r["pos"], r["captures"]), ("NEAR_TIE", 2, ["coreweave:0"]))

    def run_main(self, refs, engine_lines, extra=()):
        meta = {"meta": {"near_tie": 0.5, "eos_ids": EOS, "pinned": "pareto", "efforts": ["low"]}}
        (self.d / "rented.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [meta] + refs))
        (self.d / "prompts.jsonl").write_text("".join(json.dumps({"id": p, "class": "short"}) + "\n" for p in ("p0", "p1")))
        (self.d / "engine.txt").write_text("".join(l + "\n" for l in engine_lines))
        out = io.StringIO()
        with redirect_stdout(out):
            code = compare.main(["--refs", str(self.d / "rented.jsonl"), "--tokenizer", str(self.d / "tokenizer.json"),
                                 "--engine", str(self.d / "engine.txt"), *extra])
        return code, out.getvalue()

    def test_answer_past_a_stopped_capture_agrees_for_the_whole_capture(self):
        # the closest capture stopped after 'ab' (no stop token kept); the engine runs on: no reference token at the
        # divergence (pos None), so the agreement length is that capture's whole length
        refs = [ref([0, 1], ["pareto:0"]), ref([0, 2, USER], TAGS[1:])]
        engine = [0, 1, 5, USER]
        res = self.cmp(engine, refs)
        self.assertEqual(res["status"], "BUG")
        self.assertIsNone(res["pos"])
        self.assertEqual(res["captures"], ["pareto:0"])
        self.assertEqual(compare.agreement(res, engine, refs), 2)

    def test_without_drops_the_left_out_capture_and_its_window(self):
        lp = [[-0.01, [[0, -0.01]]]]
        refs = [ref([0, 1, USER], ["coreweave:0", "pareto:0"], lp=lp), ref([0, 2, USER], ["coreweave:1"])]
        out = compare.without(refs, "coreweave:0")  # the window came from coreweave:0: it goes
        self.assertEqual([r["captures"] for r in out], [["pareto:0"], ["coreweave:1"]])
        self.assertEqual((out[0]["lp_from"], out[0]["lp_offset"], out[0]["lp"]), (None, None, None))
        out = compare.without(refs, "pareto:0")  # another capture left out: the window stays
        self.assertEqual((out[0]["lp_from"], out[0]["lp"]), ("coreweave:0", lp))
        out = compare.without(refs, "coreweave:1")  # an answer only the left-out capture gave leaves the reference
        self.assertEqual([r["captures"] for r in out], [["coreweave:0", "pareto:0"]])
        self.assertEqual(refs[0]["captures"], ["coreweave:0", "pareto:0"])  # the input is not changed
        self.assertEqual(refs[0]["lp"], lp)

    def test_cli_exit_codes(self):
        refs = [ref([0, 1, USER], ["pareto:0"]), ref([5, USER], ["pareto:0"], prompt="p1")]
        self.assertEqual(self.run_main(refs, ["0,1,10", "5,10"], ["--effort", "low"])[0], 0)
        code, out = self.run_main(refs, ["0,2,10", "5,10"], ["--effort", "low"])
        self.assertEqual(code, 1)
        self.assertIn("BUG p0 low: token 1", out)
        self.assertEqual(self.run_main(refs, ["0,1,10"], ["--effort", "low"])[0], 2)  # one line for two prompts
        self.assertEqual(self.run_main(refs, ["0,1,10", "5,10"])[0], 2)  # plain lines without --effort
        code, out = self.run_main(refs, [json.dumps({"prompt_id": "p0", "effort": "low", "ids": [0, 1, 10]})])
        self.assertEqual(code, 1)
        self.assertIn("| 0 | 0 | 0 | 0 | 0 | 1 |", out)  # p1 MISSING
        # an empty or one-token engine answer fails the run (exit 1), as review found it passed before
        code, out = self.run_main(refs, [json.dumps({"prompt_id": "p0", "effort": "low", "ids": []}),
                                         json.dumps({"prompt_id": "p1", "effort": "low", "ids": [5, 10]})])
        self.assertEqual(code, 1)
        self.assertIn("TRUNCATED p0 low", out)
        self.assertEqual(self.run_main(refs, ["0", "5,10"], ["--effort", "low"])[0], 1)


TAGS = ["coreweave:0", "coreweave:1", "coreweave:2", "pareto:0", "pareto:1", "pareto:2"]


class LeaveOneOutTest(unittest.TestCase):
    """Rung f (f1 to f4) on synthetic items of 6 captures each."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.vocab = compare.Vocab(write_tokenizer(self.d))

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def item(prompt, odd=(0, 2, USER), lp=None):
        """Five captures give 'ab', coreweave:2 gives 'ac' (no logprobs there: it is a BUG against the others)."""
        return [ref([0, 1, USER], [t for t in TAGS if t != "coreweave:2"], lp=lp, prompt=prompt),
                ref(list(odd), ["coreweave:2"], prompt=prompt)]

    def run_loo(self, refs, engine=None, extra=()):
        prompts = sorted({r["prompt_id"] for r in refs})
        meta = {"meta": {"near_tie": 0.5, "eos_ids": EOS, "pinned": "pareto", "efforts": ["low"]}}
        (self.d / "rented.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [meta] + refs))
        (self.d / "prompts.jsonl").write_text("".join(json.dumps({"id": p, "class": "short"}) + "\n"
                                                      for p in prompts))
        args = ["--leave-one-out", "--refs", str(self.d / "rented.jsonl"),
                "--tokenizer", str(self.d / "tokenizer.json")]
        if engine is not None:
            (self.d / "engine.jsonl").write_text("".join(
                json.dumps({"prompt_id": p, "effort": "low", "ids": ids}) + "\n" for p, ids in engine.items()))
            args += ["--engine", str(self.d / "engine.jsonl")]
        out = io.StringIO()
        with redirect_stdout(out):
            code = compare.main(args + list(extra))
        return code, out.getvalue()

    def test_f2_calibration_known_answer(self):
        # p0: only coreweave:2 is BUG when held out (D0 = median(3, 3, 3, 3, 3, 1) = 3).
        # p1: pareto:0 and pareto:1 each gave a unique answer, BUG when held out (median(1, 1, 2, 2, 2, 2) = 2).
        refs = self.item("p0") + [ref([5, 6, USER], ["pareto:0"], prompt="p1"),
                                  ref([5, 0, USER], ["pareto:1"], prompt="p1"),
                                  ref([5, USER], TAGS[:3] + ["pareto:2"], prompt="p1")]
        _, groups = self.load(refs)
        cal = compare.calibrate(groups, self.vocab, 0.5, "pareto", set(EOS))
        self.assertEqual({k: v for k, v in cal["bugs"].items() if v}, {"coreweave:2": 1, "pareto:0": 1, "pareto:1": 1})
        self.assertEqual(cal["F0"], 0.5)  # 3 BUG items over 6 roles
        self.assertEqual(cal["D0"], {("p0", "low"): 3, ("p1", "low"): 2})
        code, out = self.run_loo(refs, extra=["--noise-md", str(self.d / "NOISE.md")])
        self.assertEqual(code, 0)
        self.assertIn("F0 = 0.5000", out)
        md = (self.d / "NOISE.md").read_text()
        self.assertIn("| p1 | 2 |", md)
        self.assertIn("--tokenizer <model>/tokenizer.json", md)
        self.assertIn(compare.NOISE_APPENDS, md)
        self.run_loo(refs, extra=["--noise-md", str(self.d / "NOISE.md")])
        self.assertEqual((self.d / "NOISE.md").read_text().count("## Rung f calibration"), 2)

    def load(self, refs):
        (self.d / "r.jsonl").write_text("".join(json.dumps(x) + "\n" for x in refs))
        return compare.load_refs(self.d / "r.jsonl")

    def test_f3_bound_arithmetic(self):
        b = compare.f3_bound(46, 120)
        self.assertAlmostEqual(b, 46 + 2.33 * math.sqrt(46 * 74 / 120))
        self.assertEqual(math.floor(b), 58)  # the pre-registered example: Fe <= 58 passes, 59 fails
        self.assertTrue(58 <= b < 59)
        self.assertAlmostEqual(compare.f4_limit(16), 8 + 1.163 * 4)

    def test_f4_sign_test_pass(self):
        # D0 = 3 on all 6 items. The engine answers 'ab' on 3 items (De = 3) and 'a' then token 5 on the other 3,
        # a near tie in the logprob window (De = 1 < D0): n = 3, 3 earlier <= 1.5 + 1.163 * sqrt(3).
        lp = [[-0.01, [[0, -0.01]]], [-0.1, [[1, -0.1], [5, -0.2]]]]
        refs = [r for i in range(6) for r in self.item(f"p{i}", lp=lp)]
        engine = {f"p{i}": [0, 1, USER] if i < 3 else [0, 5, USER] for i in range(6)}
        code, out = self.run_loo(refs, engine)
        self.assertIn("F0 = 1.0000", out)  # coreweave:2 held out is a lower-bound BUG on every item
        # the window came from coreweave:0 (ref() takes the first capture's): the subset without it has none, so
        # the engine's near tie is a BUG there (3 items / 6 subsets)
        self.assertIn("Fe = 0.5000", out)
        self.assertIn("n = 3 items with De != D0, 3 with De < D0", out)
        self.assertEqual(code, 0, out)
        self.assertIn("f5: not judged here", out)  # exit 0 is f1, f3 and f4 only

    def test_f4_sign_test_fail(self):
        lp = [[-0.01, [[0, -0.01]]], [-0.1, [[1, -0.1], [5, -0.2]]]]
        refs = [r for i in range(6) for r in self.item(f"p{i}", lp=lp)]
        code, out = self.run_loo(refs, {f"p{i}": [0, 5, USER] for i in range(6)})
        self.assertIn("f3: Fe = 1.0000", out)
        self.assertIn(": pass", out.split("f3:")[2])  # f3 passes (1 <= 3.13), f4 alone fails
        self.assertIn("n = 6 items with De != D0, 6 with De < D0 <= 5.8488: FAIL", out)
        self.assertEqual(code, 1)

    def test_f3_fails_alone(self):
        # all 6 captures agree on every item: F0 = 0 and the bound is 0, so one engine BUG item fails f3 (Fe = 1)
        # while f4 passes (n = 1, 1 <= 0.5 + 1.163)
        refs = [ref([0, 1, USER], TAGS, prompt=f"p{i}") for i in range(3)]
        code, out = self.run_loo(refs, {"p0": [0, 2, USER], "p1": [0, 1, USER], "p2": [0, 1, USER]})
        self.assertIn("f3: Fe = 1.0000 <= 0.0000: FAIL", out)
        self.assertIn("f4: n = 1 items with De != D0, 1 with De < D0 <= 1.6630: pass", out)
        self.assertEqual(code, 1)

    def test_truncated_fails_in_leave_one_out(self):
        refs = [r for i in range(2) for r in self.item(f"p{i}")]
        code, out = self.run_loo(refs, {"p0": [0, 1, USER], "p1": [0]})
        self.assertEqual(code, 1)
        self.assertIn("f1: TRUNCATED p1 low", out)
        # f1 is judged against all 6 captures: without coreweave:2 (the longest, 5 tokens) a 4-token answer with no
        # stop token would reach the subset's budget and pass
        refs = self.item("p0") + self.item("p1", odd=(0, 2, 5, 5, USER))
        code, out = self.run_loo(refs, {"p0": [0, 1, USER], "p1": [0, 1, 5, 5]})
        self.assertEqual(code, 1)
        self.assertIn("f1: TRUNCATED p1 low", out)
        code, out = self.run_loo(refs, {"p0": [0, 1, USER]})  # a missing answer fails f1 too
        self.assertEqual(code, 1)
        self.assertIn("f1: MISSING p1 low", out)

    def test_near_tie_only_for_f2_without_an_engine(self):
        refs = [r for i in range(2) for r in self.item(f"p{i}")]
        engine = {"p0": [0, 1, USER], "p1": [0, 1, USER]}
        self.assertEqual(self.run_loo(refs, engine, extra=["--near-tie", "100"])[0], 2)
        self.assertEqual(self.run_loo(refs, engine)[0], 0)
        with redirect_stdout(io.StringIO()):  # the plain comparison refuses it too
            code = compare.main(["--refs", str(self.d / "rented.jsonl"), "--tokenizer", str(self.d / "tokenizer.json"),
                                 "--engine", str(self.d / "engine.jsonl"), "--near-tie", "100"])
        self.assertEqual(code, 2)
        code, out = self.run_loo(refs, extra=["--near-tie", "100"])
        self.assertEqual(code, 0)
        self.assertIn("near-tie bound T = 100 nats", out)

    def test_bad_input(self):
        refs = self.item("p0") + [ref([5, USER], TAGS[:5], prompt="p1")]  # p1 has 5 captures
        self.assertEqual(self.run_loo(refs)[0], 2)
        with redirect_stdout(io.StringIO()):
            code = compare.main(["--refs", str(self.d / "rented.jsonl"),
                                 "--tokenizer", str(self.d / "tokenizer.json")])
        self.assertEqual(code, 2)  # the default mode still needs --engine


NEAR = [[-0.01, [[0, -0.01]]], [-0.5, [[1, -0.5], [2, -0.8]]]]  # 'c' 0.3 below 'b' at token 1: a near tie at T 0.5
PARETO, COREWEAVE = TAGS[3:], TAGS[:3]


class CrossProviderTest(unittest.TestCase):
    """Rung f version 2 (f2x, f3x, f4x): each provider's 3 captures are one reference, pinned to itself."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.vocab = compare.Vocab(write_tokenizer(self.d))

    def tearDown(self):
        self.tmp.cleanup()

    def groups(self, refs):
        g = {}
        for r in refs:
            g.setdefault((r["prompt_id"], r["effort"]), []).append(r)
        return g

    def cal(self, refs):
        return compare.calibrate_x(self.groups(refs), self.vocab, 0.5, ["pareto", "coreweave"], set(EOS))

    def run_x(self, refs, engine=None, extra=()):
        prompts = sorted({r["prompt_id"] for r in refs})
        meta = {"meta": {"near_tie": 0.5, "eos_ids": EOS, "pinned": "pareto", "second": "coreweave",
                         "efforts": ["low"]}}
        (self.d / "rented.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [meta] + refs))
        (self.d / "prompts.jsonl").write_text("".join(json.dumps({"id": p, "class": "short"}) + "\n"
                                                      for p in prompts))
        args = ["--cross-provider", "--refs", str(self.d / "rented.jsonl"),
                "--tokenizer", str(self.d / "tokenizer.json")]
        if engine is not None:
            (self.d / "engine.jsonl").write_text("".join(
                json.dumps({"prompt_id": p, "effort": "low", "ids": ids}) + "\n" for p, ids in engine.items()))
            args += ["--engine", str(self.d / "engine.jsonl")]
        out = io.StringIO()
        with redirect_stdout(out):
            code = compare.main(args + list(extra))
        return code, out.getvalue()

    def test_providers_pinned_first_from_the_meta_line(self):
        self.assertEqual(compare.providers(TAGS, {"pinned": "pareto"}), ["pareto", "coreweave"])  # tags sort coreweave first
        self.assertEqual(compare.providers(TAGS, {"pinned": "coreweave"}), ["coreweave", "pareto"])
        with self.assertRaises(ValueError):
            compare.providers(TAGS + ["third:0"], {"pinned": "pareto"})
        with self.assertRaises(ValueError):
            compare.providers(TAGS, {"pinned": "pareto", "second": "other"})
        with self.assertRaises(ValueError):
            compare.providers(PARETO, {"pinned": "pareto"})

    def test_only_keeps_one_providers_captures_and_only_its_own_window(self):
        refs = [ref([0, 1, USER], ["pareto:0", "pareto:1", "coreweave:0"], lp=NEAR),  # window from pareto:0
                ref([0, 2, USER], ["coreweave:1", "coreweave:2", "pareto:2"])]
        par, cw = compare.only(refs, "pareto"), compare.only(refs, "coreweave")
        self.assertEqual([r["captures"] for r in par], [["pareto:0", "pareto:1"], ["pareto:2"]])
        self.assertEqual((par[0]["lp_from"], par[0]["lp"]), ("pareto:0", NEAR))
        self.assertEqual([r["captures"] for r in cw], [["coreweave:0"], ["coreweave:1", "coreweave:2"]])
        self.assertEqual((cw[0]["lp_from"], cw[0]["lp_offset"], cw[0]["lp"]), (None, None, None))
        self.assertEqual(compare.only([ref([0, 1, USER], PARETO)], "coreweave"), [])
        self.assertEqual(refs[0]["lp"], NEAR)  # the input is not changed

    def test_f2x_known_answer(self):
        # p0: pareto says 'ab', coreweave 'ac', no windows: every held-out capture is BUG against the other provider
        # at token 1 (D0x 1). p1: all 6 say 'ab': MATCH (pinned provider's modal answer) for all 6 (D0x 3).
        # p2: pareto 'ab' with a near-tie window for 'c'; coreweave 'ac' with a chosen-only window: a held-out
        # coreweave capture is a NEAR_TIE against pareto, a held-out pareto capture a BUG against coreweave.
        cw_lp = [[-0.01, [[0, -0.01]]], [-0.69, [[2, -0.69]]]]
        refs = [ref([0, 1, USER], PARETO), ref([0, 2, USER], COREWEAVE),
                ref([0, 1, USER], TAGS, prompt="p1"),
                ref([0, 1, USER], PARETO, lp=NEAR, prompt="p2"), ref([0, 2, USER], COREWEAVE, lp=cw_lp, prompt="p2")]
        cal = self.cal(refs)
        self.assertEqual(cal["bugs"], {t: (2 if t.startswith("pareto") else 1) for t in TAGS})
        self.assertAlmostEqual(cal["F0"], 9 / 6)
        self.assertEqual(cal["status"], {"BUG": 9, "MATCH": 6, "NEAR_TIE": 3})
        self.assertEqual(cal["D0"], {("p0", "low"): 1, ("p1", "low"): 3, ("p2", "low"): 1})
        role = cal["roles"][(("p2", "low"), "coreweave:0")]
        self.assertEqual((role["status"], role["margin_kind"]), ("NEAR_TIE", "exact"))

    def test_an_answer_both_gave_never_lends_the_other_providers_window(self):
        # 'ab' from pareto:0, pareto:1 and all of coreweave, its window from pareto:0; pareto:2 alone says 'ac'.
        # v1 (5 captures left) keeps pareto:0's window: NEAR_TIE. v2 judges pareto:2 against coreweave's captures
        # only: the window is not theirs, the margin unknown, so BUG (fail closed).
        refs = [ref([0, 1, USER], ["pareto:0", "pareto:1"] + COREWEAVE, lp=NEAR), ref([0, 2, USER], ["pareto:2"])]
        v1 = compare.compare([0, 2, USER], compare.without(refs, "pareto:2"), self.vocab, 0.5, "pareto", set(EOS))
        self.assertEqual(v1["status"], "NEAR_TIE")
        cal = self.cal(refs)
        self.assertEqual(cal["roles"][(("p0", "low"), "pareto:2")]["status"], "BUG")
        self.assertEqual(cal["roles"][(("p0", "low"), "coreweave:0")]["status"], "MATCH")  # pareto's modal answer
        # the engine path: all 6 say 'ab', the window from pareto:0; the engine's 'ac' is a near tie against pareto
        # (its own window) and a BUG against coreweave (v1: NEAR_TIE in every subset)
        refs = [ref([0, 1, USER], PARETO + COREWEAVE, lp=NEAR)]
        cal = self.cal(refs)
        j = compare.judge_x({("p0", "low"): [0, 2, USER]}, self.groups(refs), cal, self.vocab, 0.5, "pareto",
                            set(EOS))
        self.assertEqual(j["rows"][0]["refs"], {"pareto": "NEAR_TIE", "coreweave": "BUG"})
        self.assertEqual(list(j["rows"][0]["refs"]), ["pareto", "coreweave"])
        self.assertEqual((j["Fe"], j["rows"][0]["De"]), (0.5, 1.0))

    def test_a_held_out_capture_judged_by_judge_x_reproduces_its_role(self):
        refs = [ref([0, 1, USER], PARETO), ref([0, 2, USER], COREWEAVE),
                ref([0, 1, USER], TAGS[1:], prompt="p1"), ref([5, USER], TAGS[:1], prompt="p1")]
        cal = self.cal(refs)
        for tag in TAGS:
            eng = {k: next(r for r in rs if tag in r["captures"])["ids"] for k, rs in self.groups(refs).items()}
            j = compare.judge_x(eng, self.groups(refs), cal, self.vocab, 0.5, "pareto", set(EOS))
            other = "coreweave" if tag.startswith("pareto") else "pareto"
            for row in j["rows"]:
                self.assertEqual(row["refs"][other], cal["roles"][((row["prompt_id"], "low"), tag)]["status"])
            self.assertEqual(j["bugs"][other], cal["bugs"][tag])

    def test_f3x_f4x_pass_and_fail(self):
        # 4 items where the providers disagree (pareto 'ab', coreweave 'ac', no windows): F0x = 4, bound 4 + 2.33 *
        # sqrt(4 * (1 - 4 / 4)) = 4. D0x 1 everywhere.
        refs = []
        for p in ("p0", "p1", "p2", "p3"):
            refs += [ref([0, 1, USER], PARETO, prompt=p), ref([0, 2, USER], COREWEAVE, prompt=p)]
        copy = {p: [0, 1, USER] for p in ("p0", "p1", "p2", "p3")}  # pareto's answer: MATCH v pareto, BUG v coreweave
        code, out = self.run_x(refs, copy)
        self.assertEqual(code, 0, out)
        self.assertIn("f2x: F0x = 4.0000; f3x bound = 4.0000", out)
        self.assertIn("f3x: engine BUG items per reference: pareto 0, coreweave 4", out)
        self.assertIn("f3x: Fex = 2.0000 <= 4.0000: pass", out)
        # De = mean(3, 1) = 2 > D0x = 1 on all 4: none earlier
        self.assertIn("f4x: n = 4 items with De != D0x, 0 with De < D0x", out)
        wrong = {p: [5, USER] for p in ("p0", "p1", "p2", "p3")}  # leaves both at token 0: BUG v both, De 0 < 1
        code, out = self.run_x(refs, wrong)
        self.assertEqual(code, 0)  # at the bound, and 4 of 4 earlier is within 4 / 2 + 1.163 * 2
        self.assertIn("f3x: Fex = 4.0000 <= 4.0000: pass", out)
        self.assertIn("f4x: n = 4 items with De != D0x, 4 with De < D0x <= 4.3260: pass", out)
        refs += [ref([0, 1, USER], TAGS, prompt=p) for p in ("q0", "q1", "q2", "q3", "q4", "q5")]
        wrong.update({p: [5, USER] for p in ("q0", "q1", "q2", "q3", "q4", "q5")})
        code, out = self.run_x(refs, wrong)
        self.assertEqual(code, 1)
        self.assertIn("FAIL", out.split("f3x: Fex")[1].splitlines()[0])
        self.assertIn("f4x: n = 10 items with De != D0x, 10 with De < D0x", out)

    def test_f1_against_all_captures_and_json_rows(self):
        refs = [ref([0, 1, USER], PARETO), ref([0, 2, USER], COREWEAVE), ref([0, 1, USER], TAGS, prompt="p1")]
        code, out = self.run_x(refs, {"p0": [0, 2, USER], "p1": []}, ["--json", str(self.d / "rows.jsonl")])
        self.assertEqual(code, 1)
        self.assertIn("f1: TRUNCATED p1 low", out)
        rows = [json.loads(l) for l in (self.d / "rows.jsonl").read_text().splitlines()]
        self.assertEqual(rows[0], {"prompt_id": "p0", "effort": "low", "D0x": 1, "status": "SEEN",
                                   "refs": {"pareto": "BUG", "coreweave": "MATCH"}, "De": 2.0})

    def test_floor_cli_noise_md_and_bad_input(self):
        refs = [ref([0, 1, USER], PARETO), ref([0, 2, USER], COREWEAVE), ref([0, 1, USER], TAGS, prompt="p1")]
        noise = self.d / "NOISE-v2.md"
        code, out = self.run_x(refs, None, ["--noise-md", str(noise), "--json", str(self.d / "d0.jsonl")])
        self.assertEqual(code, 0)
        self.assertIn("f2x: statuses over all roles: BUG 6, MATCH 6", out)
        self.assertIn("f2x: D0x per item: p0/low=1 p1/low=3", out)
        text = noise.read_text()
        import hashlib
        self.assertIn(hashlib.sha256((self.d / "rented.jsonl").read_bytes()).hexdigest(), text)
        self.assertIn("## Rung f calibration, version 2 (f2x, across providers)", text)
        self.assertIn("--tokenizer <model>/tokenizer.json", text)
        self.assertIn("| p0 | 1 |", text)
        self.assertEqual(self.run_x(refs, None, ["--leave-one-out"])[0], 2)
        self.assertEqual(self.run_x(refs, {"p0": [0, 1, USER], "p1": [0, 1, USER]}, ["--near-tie", "1"])[0], 2)
        self.assertEqual(self.run_x(refs, None, ["--near-tie", "1"])[0], 0)
        odd = refs + [ref([0, 1, USER], ["third:0"], prompt="p1")]
        self.assertEqual(self.run_x([r for r in odd if r["prompt_id"] == "p1"])[0], 2)  # 3 providers


class ReferenceTest(unittest.TestCase):
    def test_fold_and_near_tie_bound(self):
        tmp = tempfile.TemporaryDirectory()
        d = Path(tmp.name)
        tok = write_tokenizer(d)
        lp0 = [[-0.01, [[0, -0.01]]], [-0.2, [[1, -0.2], [2, -0.9]]], [-0.01, [[USER, -0.01]]]]
        lp1 = [[-0.01, [[0, -0.01]]], [-0.3, [[2, -0.3], [1, -1.5]]], [-0.01, [[USER, -0.01]]]]
        compact = [
            {"prompt_id": "p0", "class": "short", "effort": "low", "provider": "pareto", "repeat": 0,
             "finish": "stop", "ids": [0, 1, USER], "think_end": None, "lp_offset": 0, "lp": lp0},
            {"prompt_id": "p0", "class": "short", "effort": "low", "provider": "pareto", "repeat": 1,
             "finish": "stop", "ids": [0, 1, USER], "think_end": None, "lp_offset": 0, "lp": lp0},
            {"prompt_id": "p0", "class": "short", "effort": "low", "provider": "coreweave", "repeat": 0,
             "finish": "stop", "ids": [0, 2, USER], "think_end": None, "lp_offset": 0, "lp": lp1},
        ]
        (d / "c.jsonl").write_text("".join(json.dumps(c) + "\n" for c in compact))
        (d / "prompts.jsonl").write_text('{"id": "p0"}\n')
        with redirect_stdout(io.StringIO()):
            reference.main(["--compact", str(d / "c.jsonl"), "--tokenizer", str(tok), "--prompts",
                            str(d / "prompts.jsonl"), "--out", str(d / "rented.jsonl"), "--report", str(d / "n.md")])
        lines = [json.loads(l) for l in (d / "rented.jsonl").read_text().splitlines()]
        self.assertAlmostEqual(lines[0]["meta"]["near_tie"], 1.2)  # coreweave saw the pareto token 1.2 below its own
        self.assertEqual([o["captures"] for o in lines[1:]], [["pareto:0", "pareto:1"], ["coreweave:0"]])
        self.assertIn("| short | low | 1/1 | 1/1 | 0/1 |", (d / "n.md").read_text())
        with redirect_stdout(io.StringIO()):  # the committed form is gzipped; compare.py reads either
            reference.main(["--compact", str(d / "c.jsonl"), "--tokenizer", str(tok), "--prompts",
                            str(d / "prompts.jsonl"), "--out", str(d / "rented.jsonl.gz"), "--report", str(d / "n.md")])
        meta, groups = compare.load_refs(d / "rented.jsonl.gz")
        self.assertEqual((meta["near_tie"], len(groups[("p0", "low")])), (1.2, 2))
        tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
