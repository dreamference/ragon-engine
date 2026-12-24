#!/usr/bin/env python3
"""bench/glm53/draft_head_k.py on synthetic data: the 2-bit format, the count and its ties, the rule, the draft
rows, and the command on good and damaged files."""
from __future__ import annotations

import json
import os
import struct
import subprocess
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
        self.assertTrue((np.sign(q)[w != 0] == np.sign(w)[w != 0]).all())
        r = np.abs(w).reshape(6, 3, 32) / s[..., None]
        self.assertTrue(((np.abs(q).reshape(6, 3, 32) == 3) == (r > 2)).all())


    def test_scales_round_to_the_nearest_e4m3_value_with_zero(self):
        # Half the group at v and half at 3 v has the least-squares scale v exactly. E4M3 has 1, 1.125, 1.25 and, at the
        # bottom, 0 and 2^-9; a half goes to the even code. Expected values written out, not taken from the quantizer.
        for v, want in ((1.0, 1.0), (1.046875, 1.0), (1.0625, 1.0), (1.078125, 1.125), (1.171875, 1.125), (1.1875, 1.25),
                        (2.0 ** -9, 2.0 ** -9), (1.5 * 2.0 ** -10, 2.0 ** -9), (2.0 ** -10, 0.0), (0.75 * 2.0 ** -10, 0.0)):
            q, s = d.quantize(np.array([[v, -3 * v] * 16], np.float32), 1.0)
            self.assertEqual((q * s).tolist(), [[want, -3 * want] * 16], v)
        q, s = d.quantize(np.zeros((2, 64), np.float32), 1.0)
        self.assertEqual(np.abs(q * np.repeat(s, 32, -1)).max(), 0.0)

    def test_the_8_bit_head(self):
        w = np.array([[127, -63.5, 2.5, 1.5], [0, 0, 0, 0], [-254, 254, 2, 1]], np.float32)
        want = [[127, -64, 2, 2], [0, 0, 0, 0], [-254, 254, 2, 0]]  # row scales 1, 1, 2; halves to even
        self.assertEqual(d.full_rows(bits(w), slice(0, 3), "w8").tolist(), want)
        self.assertEqual(d.full_rows(bits(w), slice(0, 3), "bf16").tolist(), w.tolist())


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
        t = d.table({"draft1": row, "draft4": row, "drafts": row}, bits(head))  # the rule is on draft1..draft3
        self.assertEqual(t["draft"]["n"], 1)

    def test_the_running_heads_token_is_ranked(self):
        # Exact scores 0.5 and 1. NumPy may lose the 1 between +-2^24; the kernel's lanes keep it, so its token is 1.
        head = np.zeros((2, 4096), np.float32)
        head[0, 0] = 0.5
        head[1, [838, 1995, 3545]] = 2.0 ** 24, 1, -(2.0 ** 24)
        h = np.ones((1, 4096), np.float32)
        best, place, _ = d.ranks(bits(head), h, chosen=(np.array([1]), np.array([1.0], np.float32)))
        q, s = d.quantize(head, d.head_factor(bits(head)))
        low = (q * np.repeat(s, 32, -1)).astype(np.float64).sum(-1)
        self.assertEqual((best[0], place[0]), (1, int(low[0] >= low[1])))

    def test_a_token_its_row_cannot_give_is_refused(self):
        rng = np.random.default_rng(8)
        head, h = heavy(rng, 90, 64), heavy(rng, 6, 64)
        full = h.astype(np.float64) @ head.T
        best = full.argmax(-1)
        logit = full.max(-1).astype(np.float32)
        self.assertTrue(np.array_equal(d.ranks(bits(head), h, chosen=(best, logit))[0], best))
        other = full.argsort(-1)[:, -2]
        second = full[np.arange(6), other].astype(np.float32)
        # one record off, a wrong logit, the second best token
        for token, value in ((np.roll(best, 1), np.roll(logit, 1)), (best, logit * np.float32(1.001)), (other, second)):
            with self.assertRaises(ValueError):
                d.ranks(bits(head), h, chosen=(token, value))

    def test_rule(self):
        def says(h16, h32, captured):
            return d.verdict(h16, h32, 10000, captured)
        self.assertEqual([says(h, 10000, False) for h in (9950, 9949, 9800, 9799)],
                         ["build", "capture decides", "capture decides", "stop"])
        self.assertEqual([says(*h, True) for h in ((9950, 9950), (9949, 9950), (9949, 9949), (9800, 9950), (9799, 10000))],
                         ["build", "build", "stop", "build", "stop"])
        lo, hi = d.interval(1800, 1812)
        self.assertTrue(lo < 1800 / 1812 < hi)


class Command(unittest.TestCase):
    """`count` as it is called, on a checkpoint of one small head. All values are exact in F32, so sums have no order."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.a, self.b = np.zeros((2, 64), np.float32)
        self.a[:32] = self.b[32:] = np.array([1, -3] * 16) / 16

    def head(self, winner):
        """Tokens 0-39 are one row, `winner` a hair larger, so its 2-bit place is `winner`; token 40 is another row."""
        w = np.concatenate([np.repeat(self.a[None], 40, 0), self.b[None]])
        w[winner] = bf16(w[winner] * np.float32(1.0078125))
        data = bits(w).tobytes()
        top = json.dumps({"lm_head.weight": dict(dtype="BF16", shape=list(w.shape), data_offsets=[0, len(data)])}).encode()
        with open(os.path.join(self.dir, "x.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(top)) + top + data)
        with open(os.path.join(self.dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {"lm_head.weight": "x.safetensors"}}, f)
        return w

    def capture(self, w, misses, rounds=200):
        """A file of 3 x rounds records; the first `misses` choose the winner among tokens 0-39, the others token 40."""
        rec = np.zeros(3 * rounds, d.record(64))
        rec["round"], rec["step"] = np.repeat(np.arange(rounds), 3), np.tile([1, 2, 3], rounds)
        h = np.where(np.arange(3 * rounds)[:, None] < misses, self.a, self.b)
        full = h @ w.T
        rec["token"], rec["logit"], rec["row"] = full.argmax(-1), full.max(-1), bits(h)
        return np.array([(b"G53DRAFT", 1, 64, 41, 16, 3, 0)], d.CAPTURE).tobytes(), rec

    def count(self, name, data, *more):
        path = os.path.join(self.dir, name)
        if data is not None:
            with open(path, "wb") as f:
                f.write(data)
        r = subprocess.run([sys.executable, d.__file__, "count", self.dir, path, *more], capture_output=True, text=True)
        return r.returncode, r.stdout, r.stderr

    def refused(self, name, data, why, *more):
        rc, out, err = self.count(name, data, *more)
        self.assertEqual((rc, out), (1, ""), why)
        self.assertIn(why, err)

    def test_a_capture_decides_at_both_k(self):
        for winner, misses, share, says in ((16, 0, "100.00", "build"), (16, 6, "99.00", "build"), (36, 6, "99.00", "stop"),
                                            (16, 13, "97.83", "stop")):
            top, rec = self.capture(self.head(winner), misses)
            rc, out, err = self.count("c.g53r", top + rec.tobytes())
            line = out.splitlines()[-2] if out else err
            self.assertEqual(rc, 0, err)
            self.assertTrue(line.startswith(f"captured rows, bf16 head; k = 16: {share} %") and line.endswith(": " + says), line)
            self.assertEqual(json.loads(out.splitlines()[-1])["draft"]["n"], 600)

    def test_a_damaged_capture_is_refused(self):
        w = self.head(16)
        top, rec = self.capture(w, 6)
        data = top + rec.tobytes()
        one = rec.dtype.itemsize
        for cut in (data[:-1], data + b"\0", data[:-one], data[:-2]):
            self.refused("c.g53r", cut, "whole rounds")
        self.refused("c.g53r", top, "whole rounds")
        self.refused("c.g53r", b"", "no header")
        self.refused("c.g53r", b"X" + data[1:], "not a capture")
        self.refused("c.g53r", data, "captured with the bf16 head", "--head", "w8")

        def changed(field, at, value):
            r = rec.copy()
            r[field][at] = value
            return top + r.tobytes()
        self.refused("c.g53r", changed("row", 9, 0x7FC0), "finite rows")  # all NaN
        self.refused("c.g53r", changed("row", (9, 5), 0x7F80), "finite rows")  # one infinity
        self.refused("c.g53r", changed("logit", 9, np.nan), "do not give their token")
        self.refused("c.g53r", changed("token", 9, 3), "do not give their token")
        self.refused("c.g53r", changed("token", 9, 41), "past the vocabulary")
        self.refused("c.g53r", changed("step", 9, 2), "out of order")
        self.refused("c.g53r", changed("round", 9, 2), "out of order")

    def test_derived_rows(self):
        self.head(16)
        h = np.repeat(self.b[None], 100, 0)
        miss = h.copy()
        miss[:3] = self.a

        def file(**sets):
            np.savez(os.path.join(self.dir, "r.npz"), **sets)
            return "r.npz", None
        for kind in ("bf16", "w8"):
            rc, out, _ = self.count(*file(main=h, draft1=miss, draft2=h, draft3=h), "--head", kind)
            self.assertEqual(rc, 0)
            self.assertTrue(out.splitlines()[-2].startswith(f"derived rows, {kind} head; k = 16: 99.00 %"), out)
            self.assertTrue(out.splitlines()[-2].endswith("capture decides"), out)
            more = self.count(*file(main=h, draft1=miss, draft2=h, draft3=h, draft4=self.a[None].repeat(100, 0)), "--head", kind)
            self.assertEqual((more[0], more[1].splitlines()[-2]), (0, out.splitlines()[-2]))
        self.refused(*file(main=h), "the same number of rows")
        self.refused(*file(draft1=h, draft2=h, draft3=h[1:]), "the same number of rows")
        self.refused(*file(draft1=h[:0], draft2=h[:0], draft3=h[:0]), "finite rows")
        self.refused(*file(draft1=h, draft2=h * np.nan, draft3=h), "finite rows")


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
