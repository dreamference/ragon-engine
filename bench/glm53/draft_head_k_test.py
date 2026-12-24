#!/usr/bin/env python3
"""bench/glm53/draft_head_k.py on synthetic data: the 2-bit format, the count and its ties, the rule, the draft rows."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "glm53"))
import draft_head_k as d  # noqa: E402
import g53bin  # noqa: E402
import ref_draft  # noqa: E402
from ref_layers import bf16  # noqa: E402

P = d.P


def bits(a):
    return g53bin.bf16_bits(a)


def heavy(rng, *shape):
    return bf16(rng.standard_t(3, shape) * 0.02).astype(np.float32)


class Format(unittest.TestCase):
    def test_scale_is_the_least_squares_one(self):
        w = heavy(np.random.default_rng(1), 40, 32)
        got = d.group_scales(w)
        for row, s in zip(np.abs(w).astype(np.float64), got):
            def error(v):
                return np.minimum((row - v) ** 2, (row - 3 * v) ** 2).sum()
            grid = min(error(v) for v in np.linspace(row.max() / 60, row.max(), 4000))
            self.assertLessEqual(error(float(s)), grid * (1 + 1e-5))
        by_max = np.abs(w).max(-1) / 3  # the scale from the largest value is clearly worse on heavy tails
        err = [sum(np.minimum((r - v) ** 2, (r - 3 * v) ** 2).sum() for r, v in zip(np.abs(w), s)) for s in (got, by_max)]
        self.assertLess(err[0], 0.8 * err[1])

    def test_levels_and_one_byte_scales(self):
        w = heavy(np.random.default_rng(2), 6, 96)
        factor = d.head_factor(bits(w))
        q, s = d.quantize(w, factor)
        self.assertEqual(set(np.unique(np.abs(q))), {1, 3})
        self.assertEqual(s.shape, (6, 3))
        self.assertTrue(np.isin((s / np.float32(factor)).astype(np.float32).round(6), d.E4M3.round(6)).all())
        self.assertTrue((np.sign(q)[w != 0] == np.sign(w)[w != 0]).all())
        r = np.abs(w).reshape(6, 3, 32) / s[..., None]
        self.assertTrue(((np.abs(q).reshape(6, 3, 32) == 3) == (r > 2)).all())


class Count(unittest.TestCase):
    def test_places_equal_a_full_sort(self):
        rng = np.random.default_rng(3)
        head, h = heavy(rng, 900, 64), heavy(rng, 50, 64)
        best, place, lead = d.ranks(bits(head), h, step=128)
        q, s = d.quantize(head, d.head_factor(bits(head)))
        low, full = h @ (q * np.repeat(s, 32, -1)).T, h @ head.T
        self.assertTrue(np.array_equal(best, full.argmax(-1)))
        for i in range(len(h)):
            order = np.lexsort((np.arange(900), -low[i]))
            self.assertLessEqual(abs(int(np.flatnonzero(order == best[i])[0]) - int(place[i])), 1)  # F32 sums by block
        self.assertTrue((lead >= 0).all())
        self.assertGreater(place.max(), 0)  # the case is not trivial: some best tokens are not first

    def test_ties_go_to_the_lower_id(self):
        row = heavy(np.random.default_rng(4), 1, 32)
        best, place, lead = d.ranks(bits(np.repeat(row, 20, 0)), row, step=7)  # 20 equal tokens
        self.assertEqual((best[0], place[0], lead[0]), (0, 0, 0.0))
        head = np.repeat(row, 20, 0)
        head[13] = bf16(row[0] * 1.0078125)  # a hair larger: the best, and its 2-bit row equals the other 19
        q, s = d.quantize(head, d.head_factor(bits(head)))
        self.assertTrue(np.array_equal(q[13] * s[13, 0], q[0] * s[0, 0]))
        best, place, _ = d.ranks(bits(head), row, step=32)
        self.assertEqual((best[0], place[0]), (13, 13))  # the 13 lower ids of the same value come first

    def test_k_counts_the_first_k_and_the_draft_steps_are_pooled(self):
        row = heavy(np.random.default_rng(5), 1, 32)
        head = np.repeat(row, 40, 0)
        head[16] = bf16(row[0] * 1.0078125)  # place 16 from 0, the 17th: outside the first 16, inside the first 32
        t = d.table({"main": row, "draft1": row, "draft2": np.repeat(row, 2, 0)}, bits(head))
        self.assertEqual((t["draft"]["n"], t["main"]["n"]), (3, 1))
        self.assertEqual((t["draft"]["hits"]["16"], t["draft"]["hits"]["32"]), (0, 3))
        self.assertEqual((t["draft"]["worst"], len(t["draft"]["miss16_leads"])), (16, 3))

    def test_captured_rows_are_read_as_they_were_written(self):
        h = heavy(np.random.default_rng(7), 5, 64)
        with tempfile.TemporaryDirectory() as tmp:
            raw, npz = os.path.join(tmp, "x.bf16"), os.path.join(tmp, "x.npz")
            bits(h).tofile(raw)
            np.savez(npz, draft1=h)
            self.assertTrue(np.array_equal(d.load_rows(raw, 64)["draft"], h))
            self.assertTrue(np.array_equal(d.load_rows(npz)["draft1"], h))
            with self.assertRaises(ValueError):
                d.load_rows(raw, 63)  # a torn capture is refused, not cut

    def test_rule(self):
        self.assertEqual([d.verdict(v) for v in (0.995, 0.9949, 0.98, 0.9799)],
                         ["build", "capture decides", "capture decides", "stop"])
        lo, hi = d.interval(1800, 1812)
        self.assertTrue(lo < 1800 / 1812 < hi)


class DraftRows(unittest.TestCase):
    def test_rows_equal_the_reference_draft_layer(self):
        rng = np.random.default_rng(6)
        w, (heads, dn, ih, topk, chosen) = ref_draft.weights(rng)
        a, m = P + "layers.45.self_attn.", P + "layers.45."
        t = {"lm_head.weight": w["lm_head"], P + "embed_tokens.weight": w["embed"], P + "norm.weight": np.ones(64),
             m + "enorm.weight": w["enorm"], m + "hnorm.weight": w["hnorm"], m + "eh_proj.weight": w["eh_proj"],
             m + "input_layernorm.weight": w["input_ln"], m + "post_attention_layernorm.weight": w["post_ln"],
             m + "shared_head.norm.weight": w["shared_head_norm"], m + "mlp.gate.weight": w["gate"],
             m + "mlp.gate.e_score_correction_bias": w["bias"], a + "q_a_proj.weight": w["q_a"],
             a + "q_a_layernorm.weight": w["q_a_norm"], a + "q_b_proj.weight": w["q_b"],
             a + "kv_a_proj_with_mqa.weight": w["kv_a"], a + "kv_a_layernorm.weight": w["kv_a_norm"],
             a + "kv_b_proj.weight": w["kv_b"], a + "o_proj.weight": w["o_proj"],
             a + "indexer.wq_b.weight": w["wq_b"], a + "indexer.wk.weight": w["wk"],
             a + "indexer.k_norm.weight": w["k_norm_w"], a + "indexer.k_norm.bias": w["k_norm_b"],
             a + "indexer.index_kpool_compress_gate": w["compress_gate"],
             a + "indexer.index_kpool_compress_ape": w["ape"], a + "indexer.weights_proj.weight": w["weights_proj"]}
        for i, n in enumerate(("gate", "up", "down")):
            t[m + f"mlp.shared_experts.{n}_proj.weight"] = w[("sg", "su", "sd")[i]]
            for e in range(len(w["eg"])):
                t[m + f"mlp.experts.{e}.{n}_proj.weight"] = w[("eg", "eu", "ed")[i]][e]

        class Fake:
            def f(self, name):
                return np.asarray(t[name], np.float64)

            def raw(self, name):
                return bits(t[name]), "BF16"

        cfg = dict(num_attention_heads=heads, qk_nope_head_dim=dn, v_head_dim=dn, index_n_heads=ih, index_topk=topk,
                   num_experts_per_tok=chosen)
        with tempfile.TemporaryDirectory() as tmp:
            dirs, toks = [], []
            for n in (17, 6):
                dirs.append(os.path.join(tmp, str(n)))
                os.mkdir(dirs[-1])
                toks.append(rng.integers(0, 50, n))
                g53bin.write(os.path.join(dirs[-1], "layer_44.g53"),
                             dict(tokens=toks[-1], streams=g53bin.Bf16(bf16(rng.standard_normal((n, 4, 64))))))
            sets, _ = d.rows("", dirs, Fake(), cfg)
        dims = (heads, dn, ih, topk, chosen)
        at = 0
        for tk in toks:
            n = len(tk)
            h = sets["main"][at:at + n].astype(np.float64)
            nxt = np.append(tk[1:], int((h[-1] @ w["lm_head"].T).argmax()))
            lg, out, x, *_ = ref_draft.draft_layer(nxt, h, w, dims)
            self.assertTrue(np.array_equal(sets["draft1"][at:at + n], out))
            for p in (0, 2, n - 1):  # every later step sees the prompt up to p and the chain from p, nothing else
                lg2, out2, x2, *_ = ref_draft.draft_layer(np.array([lg[p].argmax()]), out[p:p + 1], w, dims, prev=x[:p + 1])
                self.assertTrue(np.array_equal(sets["draft2"][at + p], out2[0]))
                _, out3, *_ = ref_draft.draft_layer(np.array([lg2[0].argmax()]), out2, w, dims, prev=x2)
                self.assertTrue(np.array_equal(sets["draft3"][at + p], out3[0]))
            at += n


if __name__ == "__main__":
    unittest.main()
