#!/usr/bin/env python3
"""How often the first k tokens of a 2-bit copy of the GLM-5.3-Flash output head hold the full head's best token.

A draft step reads the whole BF16 head (154,880 x 4,096, 1.27 GB) to find one token. A 2-bit copy (170 MiB) could rank
the vocabulary and the real rows score only its first k; the draft is then the full head's exactly when that token is
among the k. This script counts that on the CPU for several k, on recorded or derived hidden rows.

  draft_head_k.py rows CKPT OUT.npz DIR...   hidden rows from recorded reference runs (tests/glm53/ref_real.py): each DIR
                                             holds layer_44.g53, a prompt's streams after the last layer
  draft_head_k.py count CKPT ROWS            the table, a line for each row set, and one JSON line at the end; ROWS is that
                                             file or NAME.bf16, captured draft rows end to end (4,096 BF16 values each)
  CKPT: the checkpoint directory (the shards of the head, the final norm, the embedding and layer 45 are enough).

Row sets written by `rows`: main (the final hidden at every prompt position, what the verify pass gives the head),
draft1..draft3 (what the draft layer gives it: teacher-forced over the prompt, then fed its own token and hidden twice,
from every position). The draft layer is the CPU reference's (tests/glm53/ref_draft.py) with the checkpoint's BF16 experts;
the engine rounds those experts to NVFP4 at load, so its rows differ slightly.

The 2-bit format, fixed before the first real row was scored: levels -3 -1 1 3 times one scale per 32 columns of a row;
the scale is the least-squares one over every split of the group into small and large magnitudes, rounded to E4M3 (one
byte, so 2.25 bits a weight) against one F32 factor for the head; the codes are chosen again for the rounded scale.
Hidden rows are not rounded.

The rule, fixed at the same time, on draft1..draft3 together at k = 16: 99.5 % or more is worth a build, under 98 % stops
the idea, between them the capture of real draft rows decides. Ties: larger value first, then the lower token id.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "glm53"))
import g53bin  # noqa: E402
import nvfp4  # noqa: E402
from ref_layers import bf16, clamped_swiglu, combine, indexer_select, mla_layer, rmsnorm, router  # noqa: E402

GROUP = 32
KS = (1, 2, 4, 8, 16, 32, 64)
P = "model.language_model."
E4M3 = np.sort(np.unique(nvfp4.E4M3[np.isfinite(nvfp4.E4M3) & (nvfp4.E4M3 > 0)])).astype(np.float32)


def widen(a):
    return (np.asarray(a).astype(np.uint32) << 16).view(np.float32)


# ---- the 2-bit head ----------------------------------------------------------------------------------------------
def group_scales(w):
    """Least-squares scale of each group [..., GROUP] for the levels 1 and 3: the best over all GROUP + 1 splits."""
    m = -np.sort(-np.abs(w), axis=-1)  # the j largest magnitudes take level 3
    total = m.sum(-1, keepdims=True)
    big = np.concatenate([np.zeros_like(total), np.cumsum(m, -1)], -1)
    j = np.arange(w.shape[-1] + 1, dtype=np.float32)
    num, den = total + 2 * big, w.shape[-1] + 8 * j  # sum(|w| c), sum(c c)
    best = np.argmax(num * num / den, -1)[..., None]
    return (np.take_along_axis(num, best, -1) / den[best])[..., 0]


def quantize(w, factor):
    """w [N, K] -> (levels int8 [N, K], scales [N, K / GROUP] after E4M3 rounding)."""
    g = w.reshape(w.shape[0], -1, GROUP)
    s = group_scales(g) / factor
    i = np.clip(np.searchsorted(E4M3, s), 1, len(E4M3) - 1)
    s = np.where(s - E4M3[i - 1] <= E4M3[i] - s, E4M3[i - 1], E4M3[i]) * np.float32(factor)
    mag = np.where(np.abs(g) > 2 * s[..., None], 3, 1)
    return np.where(np.signbit(g), -mag, mag).astype(np.int8).reshape(w.shape), s


def head_factor(head, step=8192):
    """The F32 factor that puts the head's largest group scale at E4M3's largest value."""
    top = max(float(group_scales(widen(head[a:a + step]).reshape(-1, GROUP)).max()) for a in range(0, len(head), step))
    return top / float(E4M3[-1]) if top > 0 else 1.0


def ranks(head, h, step=4096, workers=6):
    """head [V, D] BF16 bits, h [n, D] F32 -> (the full head's best token, its place in the 2-bit order from 0,
    the full head's lead over its second token), each [n]."""
    factor = head_factor(head)

    def block(a):
        w = widen(head[a:a + step])
        q, s = quantize(w, factor)
        return h @ w.T, h @ (q * np.repeat(s, GROUP, -1)).T

    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(block, range(0, head.shape[0], step)))
    full, low = (np.concatenate([p[i] for p in parts], -1) for i in (0, 1))
    best = full.argmax(-1)  # the first of equal values
    at = low[np.arange(len(h)), best][:, None]
    before = np.arange(head.shape[0])[None] < best[:, None]
    place = (low > at).sum(-1) + ((low == at) & before).sum(-1)
    top2 = np.partition(full, -2, -1)[:, -2:]
    return best, place, top2[:, 1] - top2[:, 0]


def interval(hits, n, z=1.96):
    """Wilson's 95 % interval, as if the rows were independent (rows of one prompt are not: read it as a lower width)."""
    p, d = hits / n, 1 + z * z / n
    c, r = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


def verdict(share):
    return "build" if share >= 0.995 else "stop" if share < 0.98 else "capture decides"


def table(sets, head):
    """{name: rows} -> {name: {n, hits by k, worst place, misses' leads at 16}} plus "draft", draft1..3 together."""
    names = list(sets)
    _, place, lead = ranks(head, np.concatenate([sets[k] for k in names]).astype(np.float32))
    cut = np.cumsum([len(sets[k]) for k in names])[:-1]
    got = dict(zip(names, zip(np.split(place, cut), np.split(lead, cut))))
    drafts = [k for k in names if k.startswith("draft")]
    if drafts:
        got["draft"] = tuple(np.concatenate([got[k][i] for k in drafts]) for i in (0, 1))
    return {k: dict(n=len(p), hits={str(q): int((p < q).sum()) for q in KS}, worst=int(p.max()),
                    miss16_leads=[round(float(v), 4) for v in np.sort(l[p >= 16])]) for k, (p, l) in got.items()}


# ---- the checkpoint and the hidden rows --------------------------------------------------------------------------
def draft_weights(W):
    a, m = f"{P}layers.45.self_attn.", f"{P}layers.45."
    names = dict(q_a="q_a_proj.weight", q_a_norm="q_a_layernorm.weight", q_b="q_b_proj.weight",
                 kv_a="kv_a_proj_with_mqa.weight", kv_a_norm="kv_a_layernorm.weight", kv_b="kv_b_proj.weight",
                 o_proj="o_proj.weight", wq_b="indexer.wq_b.weight", wk="indexer.wk.weight",
                 k_norm_w="indexer.k_norm.weight", k_norm_b="indexer.k_norm.bias",
                 compress_gate="indexer.index_kpool_compress_gate", ape="indexer.index_kpool_compress_ape",
                 weights_proj="indexer.weights_proj.weight")
    w = {k: W.f(a + v) for k, v in names.items()}
    w.update(enorm=W.f(m + "enorm.weight"), hnorm=W.f(m + "hnorm.weight"), eh_proj=W.f(m + "eh_proj.weight"),
             input_ln=W.f(m + "input_layernorm.weight"), post_ln=W.f(m + "post_attention_layernorm.weight"),
             shared_head_norm=W.f(m + "shared_head.norm.weight"), gate=W.f(m + "mlp.gate.weight"),
             bias=W.f(m + "mlp.gate.e_score_correction_bias"))
    return w


def attention(x, w, dims):
    heads, dn, dv, ih, topk = dims
    h = bf16(rmsnorm(x, w["input_ln"]))
    q = mla_layer(h, w, heads, dn, dv)[2]
    return mla_layer(h, w, heads, dn, dv, indexer_select(h, q, w, ih, topk))[0]


_job = {}


def _last(t):
    """The attention output of a draft position whose cache is the prompt's first t + 1 positions and its own chain."""
    p, prev = t
    j = _job
    x = np.concatenate([j["base"][p[0]][:p[1] + 1]] + [c[prev][None] for c in j["chain"]])
    return attention(x, j["w"], j["dims"])[-1]


def mlp(x, W, w, topk):
    """Layer 45's mixture of experts on every row; an expert runs only on the rows that chose it (rows are independent)."""
    idx, share = router(x, w["gate"], w["bias"], topk)
    rows = {}

    def one(e):
        p, t = f"{P}layers.45.mlp.experts.{e}.", np.flatnonzero((idx == e).any(-1))
        out = np.zeros((len(x), x.shape[1]), np.float32)
        out[t] = clamped_swiglu(x[t], *(W.f(p + n + "_proj.weight") for n in ("gate", "up", "down")))
        rows[e] = out

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, [int(e) for e in np.unique(idx)]))
    p = f"{P}layers.45.mlp.shared_experts."
    return bf16(combine(rows, idx, share) + clamped_swiglu(x, *(W.f(p + n + "_proj.weight") for n in ("gate", "up", "down"))))


def best_tokens(head, h, step=8192):
    h = h.astype(np.float32)
    with ThreadPoolExecutor(6) as pool:
        return np.concatenate(list(pool.map(lambda a: h @ widen(head[a:a + step]).T, range(0, len(head), step))),
                              -1).argmax(-1)


def rows(ckpt, dirs, W=None, cfg=None):
    from ref_real import Weights, block_norm
    W = W or Weights(ckpt)
    if cfg is None:
        cfg = json.load(open(os.path.join(ckpt, "config.json")))
        cfg = cfg.get("text_config", cfg)
    head, embed = W.raw("lm_head.weight")[0], W.raw(P + "embed_tokens.weight")[0]
    w = draft_weights(W)
    dims = (cfg["num_attention_heads"], cfg["qk_nope_head_dim"], cfg["v_head_dim"], cfg["index_n_heads"], cfg["index_topk"])
    runs = [g53bin.read(os.path.join(d, "layer_44.g53")) for d in dirs]
    main = [block_norm(bf16(r["streams"].astype(np.float32).sum(1) / 4), W.f(P + "norm.weight")) for r in runs]
    pick = best_tokens(head, np.concatenate(main))
    cut = np.cumsum([len(m) for m in main])[:-1]
    # A round starts at position t with token t + 1 known; after the prompt's last position that is the head's pick.
    token = np.concatenate([np.append(r["tokens"][1:], p[-1]) for r, p in zip(runs, np.split(pick, cut))])
    hidden, sets, chain, tokens = np.concatenate(main), {"main": np.concatenate(main)}, [], []
    where = [(i, t) for i, m in enumerate(main) for t in range(len(m))]
    for step in (1, 2, 3):
        e = bf16(rmsnorm(widen(embed[token]).astype(np.float64), w["enorm"]))
        x = bf16(np.concatenate([e, bf16(rmsnorm(hidden, w["hnorm"]))], -1) @ w["eh_proj"].T)
        if step == 1:
            base = np.split(x, cut)
            att = np.concatenate([attention(b, w, dims) for b in base])
        else:
            chain.append(x)
            _job.update(base=base, chain=chain, w=w, dims=dims)
            with get_context("fork").Pool(8) as pool:
                att = np.stack(pool.map(_last, list(zip(where, range(len(where)))), chunksize=8))
        y = bf16(x + att)
        y = bf16(y + mlp(bf16(rmsnorm(y, w["post_ln"])), W, w, cfg["num_experts_per_tok"]))
        hidden = bf16(rmsnorm(y, w["shared_head_norm"]))
        token = best_tokens(head, hidden)
        sets[f"draft{step}"] = hidden
        tokens.append(token)
    # The first draft from t against the main model's pick at t + 1, both given the prompt's token t + 1.
    inner = [n for n, (i, t) in enumerate(where) if t + 1 < len(main[i])]
    agree = float(np.mean([tokens[0][n] == pick[n + 1] for n in inner]))
    return {k: v.astype(np.float32) for k, v in sets.items()}, agree


def load_rows(path, width=4096):
    if path.endswith(".bf16"):
        return {"draft": widen(np.fromfile(path, np.uint16).reshape(-1, width))}
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("ckpt"), r.add_argument("out"), r.add_argument("dirs", nargs="+")
    c = sub.add_parser("count")
    c.add_argument("ckpt"), c.add_argument("rows")
    a = ap.parse_args(argv)
    if a.cmd == "rows":
        sets, agree = rows(a.ckpt, a.dirs)
        np.savez(a.out, **sets)
        print(f"{ {k: len(v) for k, v in sets.items()} }; first draft = the main model's next pick: {agree:.3f}")
        return 0
    from ref_real import Weights
    got = table(load_rows(a.rows), Weights(a.ckpt).raw("lm_head.weight")[0])
    print("| rows | n | " + " | ".join(f"k={k}" for k in KS) + " | worst place |\n|" + "---|" * (len(KS) + 3))
    for name, t in got.items():
        print(f"| {name} | {t['n']} | " + " | ".join(f"{100 * t['hits'][str(k)] / t['n']:.2f}" for k in KS) +
              f" | {t['worst'] + 1} |")
    d = got.get("draft") or got[next(iter(got))]
    lo, hi = interval(d["hits"]["16"], d["n"])
    share = d["hits"]["16"] / d["n"]
    print(f"k = 16: {100 * share:.2f} % (95 % interval {100 * lo:.2f}-{100 * hi:.2f}): {verdict(share)}")
    print(json.dumps(got))
    return 0


if __name__ == "__main__":
    sys.exit(main())
