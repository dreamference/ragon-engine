#!/usr/bin/env python3
"""CPU reference of the GLM-5.3-Flash draft layer (the one next-token-prediction layer, checkpoint layer 45).

python3 tests/glm53/ref_draft.py           self-checks, then compares with tests/glm53/fixtures/draft.npz
python3 tests/glm53/ref_draft.py --write   (re)writes the fixture

The draft layer predicts the token after next. For position t it takes the main model's final hidden h[t] (after the
stream head and the final norm: the hidden the LM head reads) and the embedding of the token at t + 1:
    x   = eh_proj([enorm(embed(tok[t + 1])), hnorm(h[t])])        embedding half first
    x  += attention(input_layernorm(x))                            NoPE MLA, always with the DSA selector
    x  += moe(post_attention_layernorm(x))                         sigmoid router, 288 experts top 8, one shared
    out = shared_head.norm(x);  logits = out @ lm_head^T           the main model's LM head
The layer has plain residuals (no hyper-connection streams: layer 45 has no hc_ tensors) and keeps its own latent
cache. A second draft step feeds `out` back as the hidden. The layer's weights are BF16 (the checkpoint's
quantisation config excludes layer 45). Attention, selector and MoE are the functions of ref_layers.py, at the same
BF16 roundings; PROVENANCE.md names the sources.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ref_layers import bf16, f32, indexer_select, mla_layer, moe, rmsnorm, rnd  # noqa: E402

FIX = os.path.join(HERE, "fixtures", "draft.npz")


def draft_layer(tok_next, h, W, dims, prev=None):
    """Draft logits for every position of a teacher-forced run, and the hidden a further draft step reads.
    tok_next[t] is the token at t + 1, h[t] the main model's final hidden at t. prev: (x, tok_next, h) of earlier
    positions, so a stepped run equals one pass (the attention sees the earlier positions' cache)."""
    Hm, dn, Hi, topk, n_exp = dims
    e = bf16(rmsnorm(W["embed"][tok_next], W["enorm"]))
    g = bf16(rmsnorm(h, W["hnorm"]))
    x = bf16(np.concatenate([e, g], -1) @ W["eh_proj"].T)
    if prev is not None:
        x = np.concatenate([prev, x], 0)
    a_in = bf16(rmsnorm(x, W["input_ln"]))
    _, _, q_resid = mla_layer(a_in, W, Hm, dn, dn)
    sel = indexer_select(a_in, q_resid, W, Hi, topk)
    att, cache, _ = mla_layer(a_in, W, Hm, dn, dn, sel)
    y = bf16(x + att)
    m, idx, _ = moe(bf16(rmsnorm(y, W["post_ln"])), W, n_exp)
    y = bf16(y + m)
    out = bf16(rmsnorm(y, W["shared_head_norm"]))
    logits = f32(out @ W["lm_head"].T)
    n0 = 0 if prev is None else prev.shape[0]
    return logits[n0:], out[n0:], x, cache, idx[n0:], sel


def weights(rng, D=64, V=50):
    Hm, dn, R, Q, Hi, di, topk = 4, 16, 32, 24, 2, 8, 8
    E, Fe, TKe = 16, 32, 4
    W = dict(embed=rnd(rng, V, D, s=1.0), lm_head=rnd(rng, V, D, s=0.2),
             enorm=bf16(1 + rng.standard_normal(D) * .1), hnorm=bf16(1 + rng.standard_normal(D) * .1),
             eh_proj=rnd(rng, D, 2 * D, s=0.1), input_ln=bf16(1 + rng.standard_normal(D) * .1),
             post_ln=bf16(1 + rng.standard_normal(D) * .1), shared_head_norm=bf16(1 + rng.standard_normal(D) * .1),
             q_a=rnd(rng, Q, D, s=0.1), q_a_norm=bf16(1 + rng.standard_normal(Q) * .1), q_b=rnd(rng, Hm * dn, Q, s=0.2),
             kv_a=rnd(rng, R, D, s=0.1), kv_a_norm=bf16(1 + rng.standard_normal(R) * .1),
             kv_b=rnd(rng, Hm * 2 * dn, R, s=0.2), o_proj=rnd(rng, D, Hm * dn, s=0.1),
             wq_b=rnd(rng, Hi * di, Q, s=0.2), wk=rnd(rng, di, D, s=0.1), k_norm_w=bf16(1 + rng.standard_normal(di) * .1),
             k_norm_b=bf16(rng.standard_normal(di) * .1), compress_gate=rnd(rng, di, D, s=0.1),
             ape=rnd(rng, 4, di, s=0.3), weights_proj=rnd(rng, Hi, D, s=0.1),
             gate=rnd(rng, E, D, s=0.2), bias=f32(rng.standard_normal(E) * 0.1),
             eg=rnd(rng, E, Fe, D, s=0.6), eu=rnd(rng, E, Fe, D, s=0.6), ed=rnd(rng, E, D, Fe, s=0.2),
             sg=rnd(rng, Fe, D, s=0.6), su=rnd(rng, Fe, D, s=0.6), sd=rnd(rng, D, Fe, s=0.2))
    return W, (Hm, dn, Hi, topk, TKe)


def case():
    rng = np.random.default_rng(20261219)
    W, dims = weights(rng)
    T = 19                                   # past top-k 8 + tail 3, so the selector drops groups
    h = rnd(rng, T, 64, s=1.0)
    tok_next = rng.integers(0, W["embed"].shape[0], T)
    logits, out, x, cache, idx, sel = draft_layer(tok_next, h, W, dims)
    # a second draft step from the last position: its hidden is the first step's out, its token the argmax
    tok2 = np.array([int(np.argmax(logits[-1]))])
    logits2, _, _, _, _, _ = draft_layer(tok2, out[-1:], W, dims, prev=x)
    sel_m = np.full((T, 11), -1, dtype=np.int32)
    for t, s in enumerate(sel):
        sel_m[t, :len(s)] = s
    return dict(h=h, tok_next=tok_next.astype(np.int32), logits=logits, out=out, latent=cache, topk_idx=idx.astype(np.int32),
                selected=sel_m, tok2=tok2.astype(np.int32), logits2=logits2,
                **{"w_" + k: v for k, v in W.items()}), W, dims


def self_checks(c, W, dims):
    fails = []
    T = c["h"].shape[0]
    # stepped decode through the earlier positions' x equals one pass (causal, cache-only dependence)
    _, _, x5, _, _, _ = draft_layer(c["tok_next"][:12], c["h"][:12], W, dims)
    lg, _, _, _, _, _ = draft_layer(c["tok_next"][12:], c["h"][12:], W, dims, prev=x5)
    if not np.array_equal(lg, c["logits"][12:]):
        fails.append("draft: prompt + stepped positions differ from one pass")
    # the embedding half comes first: zeroing enorm removes the token's influence, zeroing hnorm the hidden's
    Wz = dict(W, enorm=np.zeros_like(W["enorm"]))
    a, _, _, _, _, _ = draft_layer(c["tok_next"], c["h"], Wz, dims)
    b, _, _, _, _, _ = draft_layer((c["tok_next"] + 1) % W["embed"].shape[0], c["h"], Wz, dims)
    if not np.array_equal(a, b):
        fails.append("draft: with enorm zero the token still changes the output")
    Wh = dict(W, hnorm=np.zeros_like(W["hnorm"]))
    a, _, _, _, _, _ = draft_layer(c["tok_next"], c["h"], Wh, dims)
    b, _, _, _, _, _ = draft_layer(c["tok_next"], c["h"] * 3 + 1, Wh, dims)
    if not np.array_equal(a, b):
        fails.append("draft: with hnorm zero the hidden still changes the output")
    # the selector: every causal token up to top-k + tail, at most top-k + 3 after
    n = (c["selected"] >= 0).sum(-1)
    if not np.array_equal(n[:11], np.arange(1, 12)) or n[11:].max() > 11:
        fails.append("draft: selection sizes are not min(t + 1, budget + tail)")
    if not np.isfinite(c["logits2"]).all() or c["logits2"].shape != (1, W["embed"].shape[0]):
        fails.append("draft: the second step does not give one row of logits")
    return fails


def main():
    c, W, dims = case()
    fails = self_checks(c, W, dims)
    arrs = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in c.items()}
    if "--write" in sys.argv:
        np.savez_compressed(FIX, **arrs)
    else:
        ref = np.load(FIX)
        for k, v in arrs.items():
            if not np.array_equal(ref[k], v):
                fails.append(f"fixture draft.{k} differs from this script's output")
    for f in fails:
        print("FAIL", f)
    print("ok" if not fails else f"{len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
