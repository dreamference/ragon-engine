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
