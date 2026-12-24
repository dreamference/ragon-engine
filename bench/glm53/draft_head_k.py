#!/usr/bin/env python3
"""How often the first k tokens of a 2-bit copy of the GLM-5.3-Flash output head hold the full head's best token.

A draft step reads the whole BF16 head (154,880 x 4,096, 1.27 GB) to find one token. A 2-bit copy (170 MiB) could rank
the vocabulary and the real rows score only its first k; the draft is then the full head's exactly when that token is
among the k. This script counts that on the CPU for several k, on recorded or derived hidden rows.

  draft_head_k.py rows CKPT OUT.npz DIR...   hidden rows from recorded reference runs (tests/glm53/ref_real.py): each DIR
                                             holds layer_44.g53, a prompt's streams after the last layer
  draft_head_k.py count CKPT ROWS            the table, a line for each row set, and one JSON line at the end; ROWS is that
        [--head bf16|w8]                     file or NAME.g53r, captured draft rows. --head: whose best token counts for
                                             derived rows (w8: the 8-bit head of glm53/w8.cuh); a capture names its own
  CKPT: the checkpoint directory (the shards of the head, the final norm, the embedding and layer 45 are enough).

Row sets written by `rows`: main (the final hidden at every prompt position, what the verify pass gives the head),
draft1..draft3 (what the draft layer gives it: teacher-forced over the prompt, then fed its own token and hidden twice,
from every position). The draft layer is the CPU reference's (tests/glm53/ref_draft.py) with the checkpoint's BF16 experts;
the engine rounds those experts to NVFP4 at load, so its rows differ slightly.

The 2-bit format, fixed before the first real row was scored: levels -3 -1 1 3 times one scale per 32 columns of a row;
the scale is the least-squares one over every split of the group into small and large magnitudes, rounded to E4M3 (one
byte, so 2.25 bits a weight; nearest value, zero included, halves to the even code) against one F32 factor for the head;
the codes are chosen again for the rounded scale. Hidden rows are not rounded.

The rule, fixed at the same time, on draft1..draft3 together at k = 16: 99.5 % or more is worth a build, under 98 % stops
the idea. Between them derived rows leave it to the capture, and captured rows build only if k = 32 holds 99.5 %.
Ties: larger value first, then the lower token id.

A capture (.g53r, little endian) is a 32-byte header, CAPTURE, then one record a draft step, record(): the round from 0,
the step from 1, the token the running full head chose, its logit, and the BF16 row that head read. The token of the
record is the one that is ranked: NumPy adds in another order than the kernel, so its own best may be another of a close
pair. A record whose token or logit the row cannot give is refused, as is any file that is cut, empty or not finite.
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
STEPS = ("draft1", "draft2", "draft3")
E4M3_MAX = 448.0
CAPTURE = np.dtype([("magic", "S8"), ("version", "<u4"), ("width", "<u4"), ("vocab", "<u4"), ("bits", "<u4"),
                    ("steps", "<u4"), ("zero", "<u4")])


def record(width):
    return np.dtype([("round", "<u4"), ("step", "<u4"), ("token", "<u4"), ("logit", "<f4"), ("row", "<u2", (width,))])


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
    s = nvfp4.E4M3[nvfp4.e4m3_encode(group_scales(g) / factor)].astype(np.float32) * np.float32(factor)
    mag = np.where(np.abs(g) > 2 * s[..., None], 3, 1)
    return np.where(np.signbit(g), -mag, mag).astype(np.int8).reshape(w.shape), s


def head_factor(head, step=8192):
    """The F32 factor that puts the head's largest group scale at E4M3's largest value."""
    top = max(float(group_scales(widen(head[a:a + step]).reshape(-1, GROUP)).max()) for a in range(0, len(head), step))
    return top / E4M3_MAX if top > 0 else 1.0


def full_rows(head, ids, kind):
    """Rows of the full head as its kernel multiplies them, F32: the BF16 values, or the 8-bit form's scale x code."""
    w = widen(head[ids])
    if kind == "bf16":
        return w
    peak = np.abs(w).max(-1, keepdims=True).astype(np.float64)
    s = np.where(peak > 0, np.maximum(peak / 127, 2.0 ** -149), 1).astype(np.float32)
    return s * np.clip(np.rint(w.astype(np.float64) / s), -127, 127).astype(np.float32)


def check_choice(head, h, token, logit, best, kind):
    """Refuses a recorded token that its row cannot have given: the exact score (F64) must agree with the recorded logit,
    and no other token may lead by more, than the kernel's rounding (128 products a lane and 5 adds, linear.cu) allows."""
    unit = 140 * 2.0 ** -24
    score, size = [], []
    for ids in (token, best):
        part = h.astype(np.float64) * full_rows(head, ids, kind)
        score.append(part.sum(-1)), size.append(np.abs(part).sum(-1))
    fits = (np.abs(score[0] - logit) <= unit * size[0]) & (score[1] - score[0] <= unit * (size[0] + size[1]))
    bad = np.flatnonzero(~fits)  # a NaN fits nothing
    if len(bad):
        i = int(bad[0])
        raise ValueError(f"{len(bad)} captured rows do not give their token; the first is record {i}: token {token[i]}, "
                         f"logit {logit[i]:.4f}, from the row {score[0][i]:.4f}, best {best[i]} at {score[1][i]:.4f}")


def ranks(head, h, step=4096, workers=6, chosen=None, kind="bf16"):
    """head [V, D] BF16 bits, h [n, D] F32 -> (the full head's best token, its place in the 2-bit order from 0,
    the full head's lead over its second token), each [n]. `chosen` = (tokens, logits) of the running head: those tokens
    are ranked instead of NumPy's best, after check_choice."""
    factor = head_factor(head)

    def block(a):
        w = widen(head[a:a + step])
        q, s = quantize(w, factor)
        return h @ full_rows(head, slice(a, a + step), kind).T, h @ (q * np.repeat(s, GROUP, -1)).T

    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(block, range(0, head.shape[0], step)))
    full, low = (np.concatenate([p[i] for p in parts], -1) for i in (0, 1))
    if not (np.isfinite(full).all() and np.isfinite(low).all()):
        raise ValueError("a score is not finite")
    best = full.argmax(-1)  # the first of equal values
    if chosen is not None:
        check_choice(head, h, chosen[0], chosen[1], best, kind)
        best = chosen[0]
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


def verdict(hits16, hits32, n, captured):
    if 1000 * hits16 >= 995 * n:
        return "build"
    if 100 * hits16 < 98 * n:
        return "stop"
    if not captured:
        return "capture decides"
    return "build" if 1000 * hits32 >= 995 * n else "stop"


def table(sets, head, chosen=None, kind="bf16"):
    """{name: rows} -> {name: {n, hits by k, worst place, misses' leads at 16}} plus "draft", draft1..3 together.
    chosen: {name: (tokens, logits)} for every set of a capture."""
    names = list(sets)
    for k, h in sets.items():
        if h.ndim != 2 or h.shape[1] != head.shape[1] or not len(h) or not np.isfinite(h).all():
            raise ValueError(f"{k}: not one or more finite rows of {head.shape[1]} values")
    if chosen is not None:
        chosen = tuple(np.concatenate([chosen[k][i] for k in names]) for i in (0, 1))
    _, place, lead = ranks(head, np.concatenate([sets[k] for k in names]).astype(np.float32), chosen=chosen, kind=kind)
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


def load_capture(path, vocab, width):
    """A .g53r file -> ({step's name: rows}, {step's name: (tokens, logits)}, the head it names)."""
    size = os.path.getsize(path)
    if size < CAPTURE.itemsize:
        raise ValueError(f"{path}: {size} bytes, no header")
    top = np.fromfile(path, CAPTURE, 1)[0]
    if (top["magic"], top["version"], top["zero"]) != (b"G53DRAFT", 1, 0) or top["bits"] not in (8, 16):
        raise ValueError(f"{path}: not a capture of this format")
    if (top["vocab"], top["width"], top["steps"]) != (vocab, width, len(STEPS)):
        raise ValueError(f"{path}: {top['steps']} steps, head {top['vocab']} x {top['width']}; expected {len(STEPS)}, "
                         f"{vocab} x {width}")
    rec, body = record(width), size - CAPTURE.itemsize
    if body == 0 or body % (rec.itemsize * len(STEPS)):
        raise ValueError(f"{path}: {body} bytes of records are not one or more whole rounds of {rec.itemsize * len(STEPS)}")
    a = np.fromfile(path, rec, offset=CAPTURE.itemsize).reshape(-1, len(STEPS))
    if (a["round"] != np.arange(len(a))[:, None]).any() or (a["step"] != np.arange(1, len(STEPS) + 1)).any():
        raise ValueError(f"{path}: a round or a step is missing or out of order")
    if (a["token"] >= vocab).any():
        raise ValueError(f"{path}: a token past the vocabulary")
    return ({k: widen(a["row"][:, i]) for i, k in enumerate(STEPS)},
            {k: (a["token"][:, i].astype(np.int64), a["logit"][:, i]) for i, k in enumerate(STEPS)},
            "bf16" if top["bits"] == 16 else "w8")


def load_derived(path):
    with np.load(path) as z:
        sets = {k: z[k] for k in z.files}
    if not set(STEPS) <= set(sets) or len({len(sets[k]) for k in STEPS}) != 1:
        raise ValueError(f"{path}: not the same number of rows for each of {', '.join(STEPS)}")
    return sets


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("ckpt"), r.add_argument("out"), r.add_argument("dirs", nargs="+")
    c = sub.add_parser("count")
    c.add_argument("ckpt"), c.add_argument("rows"), c.add_argument("--head", choices=("bf16", "w8"))
    a = ap.parse_args(argv)
    if a.cmd == "rows":
        sets, agree = rows(a.ckpt, a.dirs)
        np.savez(a.out, **sets)
        print(f"{ {k: len(v) for k, v in sets.items()} }; first draft = the main model's next pick: {agree:.3f}")
        return 0
    from ref_real import Weights
    head, captured = Weights(a.ckpt).raw("lm_head.weight")[0], a.rows.endswith(".g53r")
    try:
        if captured:
            sets, chosen, kind = load_capture(a.rows, *head.shape)
            if a.head not in (None, kind):
                raise ValueError(f"{a.rows} was captured with the {kind} head")
        else:
            sets, chosen, kind = load_derived(a.rows), None, a.head or "bf16"
        got = table(sets, head, chosen, kind)
    except ValueError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    print("| rows | n | " + " | ".join(f"k={k}" for k in KS) + " | worst place |\n|" + "---|" * (len(KS) + 3))
    for name, t in got.items():
        print(f"| {name} | {t['n']} | " + " | ".join(f"{100 * t['hits'][str(k)] / t['n']:.2f}" for k in KS) +
              f" | {t['worst'] + 1} |")
    d = got["draft"]
    n, h16, h32 = d["n"], d["hits"]["16"], d["hits"]["32"]
    lo, hi = interval(h16, n)
    print(f"{'captured' if captured else 'derived'} rows, {kind} head; k = 16: {100 * h16 / n:.2f} % (95 % interval "
          f"{100 * lo:.2f}-{100 * hi:.2f}), k = 32: {100 * h32 / n:.2f} %: {verdict(h16, h32, n, captured)}")
    print(json.dumps(got))
    return 0


if __name__ == "__main__":
    sys.exit(main())
