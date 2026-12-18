"""DSA layer kernel fixtures (NoPE MLA attention + the indexer's cache) at the real inner sizes: head 256, latent
512, indexer key 128, four groups positions; four heads, a 70-token prompt then 3 decode tokens.

Inputs are what the layer's BF16 projections return (docs/glm53-advisor-seq.md section 1.2): q = q_b(q_resid)
[T][H][256], kv = kv_a(x) [T][512] before its norm, ik = wk(x) [T][128] before the indexer's LayerNorm, gate =
compress_gate(x) [T][128]; the weights kv_b [H*512][512] (per head: 256 key rows, then 256 value rows), the norms'
weights and the indexer's ape [4][128].

Cache (modeling_glm5_next.py, Glm5NextTextAttention.forward and Glm5NextTextIndexer.forward):
- latent = kv_a_layernorm(kv): bf16(w * bf16(x * rsqrt(mean x^2 + 1e-5))) (Glm5NextTextRMSNorm, F32 inside).
- ki = k_norm(ik): nn.LayerNorm(128, eps 1e-6) on BF16, F32 inside, one rounding.
- pooled key per complete group of 4: a = softmax over the 4 positions of (gate.float() + ape.float()) in F32;
  k = (a.to(bf16) * ki).sum(2): every product is a BF16 tensor (rounded), the sum is F32 then one rounding.

Attention: upstream always expands the latent (is_mla False): k = bf16(kv_b_k c), v = bf16(kv_b_v c), scores
bf16(bf16(q.k) / 16), softmax F32 then BF16, out = bf16(p . v) (eager_attention_forward). Expanding every cached
token per decode step costs T * H * 512 * 512 multiply-adds (34 G per layer at 2,051 tokens), so the engine
attends in the absorbed form, with these rounding points (the `out` the kernel must meet):
  q_abs = bf16(q . kv_b_k) [H][512]; s = (q_abs . c) / 16 and p = softmax(s) in F32, p rounded to BF16 for the
  value sum (as the serving kernels and the dense MLA kernel do); o_lat = bf16(sum_j p_j c_j) [H][512];
  out = bf16(o_lat . kv_b_v^T) [H][256].
`out_up` is upstream's expanded form and `out_exact` the exact math (float64, no rounding after the BF16 inputs
and latent); the test states how far each form is from the exact one.
"""
from __future__ import annotations

import numpy as np

from fix_mhc import rmsnorm_bf16
from g53bin import Bf16
from ref_layers import bf16

DN, R, KI, POOL, TOPK = 256, 512, 128, 4, 2048
H, T0, T1 = 4, 70, 3  # the prompt ends inside a group; the second decode token completes one
# Past the window: 2 heads, 4 indexer heads, 2,300 prompt tokens then 3 decode tokens (575 groups for 512 places).
HL, IH, TL0 = 2, 4, 2300


def layernorm_bf16(x, w, b, eps=1e-6):
    x32 = x.astype(np.float32)
    mu = x32.mean(-1, keepdims=True, dtype=np.float32)
    var = ((x32 - mu) ** 2).mean(-1, keepdims=True, dtype=np.float32)
    return bf16((x32 - mu) / np.sqrt(var + np.float32(eps)) * w.astype(np.float32) + b.astype(np.float32))


def pool_keys(ki, gate, ape):
    """Pooled key of every complete group (upstream's rounding points, the sum in position order)."""
    G = ki.shape[0] // POOL
    out = np.zeros((G, KI))
    for g in range(G):
        z = gate[g * POOL:(g + 1) * POOL].astype(np.float32) + ape.astype(np.float32)
        e = np.exp(z - z.max(0))
        a = bf16(e / e.sum(0, dtype=np.float32))
        prod = bf16(a * ki[g * POOL:(g + 1) * POOL]).astype(np.float32)
        acc = np.zeros(KI, np.float32)
        for s in range(POOL):
            acc += prod[s]
        out[g] = bf16(acc)
    return out


def attend(q, lat, kv_b):
    """Causal attention of every token: (absorbed out, q_abs, o_lat), upstream's expanded out, the exact out."""
    T, H = q.shape[:2]
    wk = kv_b.reshape(H, 2 * DN, R)[:, :DN]            # [H][256][512]
    wv = kv_b.reshape(H, 2 * DN, R)[:, DN:]            # [H][256][512]
    q_abs = bf16(np.einsum("thd,hdr->thr", q, wk))
    k_up, v_up = bf16(np.einsum("hdr,jr->jhd", wk, lat)), bf16(np.einsum("hdr,jr->jhd", wv, lat))
    o_lat, out, up, ex = (np.zeros((T, H, n)) for n in (R, DN, DN, DN))
    # Each output's sum of |terms|: the scale a cancelling sum's rounding and input differences are judged against.
    q_abs_s = np.einsum("thd,hdr->thr", np.abs(q), np.abs(wk))
    o_lat_s, out_s = np.zeros((T, H, R)), np.zeros((T, H, DN))
    for t in range(T):
        c = lat[:t + 1]
        s = np.einsum("hr,jr->hj", q_abs[t], c) / 16
        p = np.exp(s - s.max(-1, keepdims=True))
        pb = bf16(p / p.sum(-1, keepdims=True))
        o_lat[t] = bf16(pb @ c)
        o_lat_s[t] = pb @ np.abs(c)
        out[t] = bf16(np.einsum("hr,hdr->hd", o_lat[t], wv))
        out_s[t] = np.einsum("hr,hdr->hd", np.abs(o_lat[t]), np.abs(wv))
        su = bf16(bf16(np.einsum("hd,jhd->hj", q[t], k_up[:t + 1])) / 16)
        pu = np.exp(su - su.max(-1, keepdims=True))
        up[t] = bf16(np.einsum("hj,jhd->hd", bf16(pu / pu.sum(-1, keepdims=True)), v_up[:t + 1]))
        se = np.einsum("hd,hdr,jr->hj", q[t], wk, c) / 16
        pe = np.exp(se - se.max(-1, keepdims=True))
        ex[t] = np.einsum("hj,hdr,jr->hd", pe / pe.sum(-1, keepdims=True), wv, c)
    return out, q_abs, o_lat, up, ex, (q_abs_s, o_lat_s, out_s)


def group_scores(qi, wi, pooled, t):
    """Indexer score of every complete group for the query at position t (Glm5NextTextIndexerSelector.forward):
    sum_h (wi_h / sqrt(heads)) relu(qi_h . K_g / sqrt(128)), here in float64."""
    n = (t + 1) // POOL
    d = np.maximum(qi[t] @ pooled[:n].T * KI ** -0.5, 0)            # [heads][n]
    return (wi[t] * qi.shape[1] ** -0.5) @ d


def select(qi, wi, pooled, t):
    """select_compression_indices: the top TOPK / 4 complete groups (ties: the lower index first, upstream's
    deterministic order), expanded into tokens, ascending, then the unfinished group's tokens."""
    n = (t + 1) // POOL
    sc = group_scores(qi, wi, pooled, t)
    top = np.sort(np.argsort(-sc, kind="stable")[: TOPK // POOL])
    return [int(g) * POOL + o for g in top for o in range(POOL)] + list(range(n * POOL, t + 1)), sc


def attend_rows(q, lat, kv_b, sel, rows):
    """The absorbed form (as attend) for the given query rows over their selections: o_lat, out and their sums of
    |terms|."""
    H = q.shape[1]
    wk = kv_b.reshape(H, 2 * DN, R)[:, :DN]
    wv = kv_b.reshape(H, 2 * DN, R)[:, DN:]
    out, out_s = np.zeros((len(rows), H, DN)), np.zeros((len(rows), H, DN))
    o_lat, o_lat_s = np.zeros((len(rows), H, R)), np.zeros((len(rows), H, R))
    for i, t in enumerate(rows):
        c = lat[sel[t]]
        qa = bf16(np.einsum("hd,hdr->hr", q[t], wk))
        sc = qa @ c.T / 16
        p = np.exp(sc - sc.max(-1, keepdims=True))
        pb = bf16(p / p.sum(-1, keepdims=True))
        o = o_lat[i] = bf16(pb @ c)
        o_lat_s[i] = pb @ np.abs(c)
        out[i] = bf16(np.einsum("hr,hdr->hd", o, wv))
        out_s[i] = np.einsum("hr,hdr->hd", np.abs(o), np.abs(wv))
    return o_lat, o_lat_s, out, out_s


def inputs(rng, T, H, IH):
    q = bf16(rng.standard_normal((T, H, DN)) * 2.0)
    kv = bf16(rng.standard_normal((T, R)) * 0.7)
    kv_a_norm = bf16(1 + rng.standard_normal(R) * 0.1)
    # Key rows scaled so the scores spread over a few units (a wrong key index or scale moves p visibly).
    kv_b = bf16(rng.standard_normal((H * 2 * DN, R)) / np.sqrt(R))
    ik = bf16(rng.standard_normal((T, KI)) * 1.5 + 0.3)
    k_norm_w, k_norm_b = bf16(1 + rng.standard_normal(KI) * 0.1), bf16(rng.standard_normal(KI) * 0.1)
    gate, ape = bf16(rng.standard_normal((T, KI)) * 2), bf16(rng.standard_normal((POOL, KI)))
    qi, wi = bf16(rng.standard_normal((T, IH, KI))), bf16(rng.standard_normal((T, IH)))
    return dict(q=q, kv=kv, kv_a_norm=kv_a_norm, kv_b=kv_b, ik=ik, k_norm_w=k_norm_w, k_norm_b=k_norm_b, gate=gate,
                ape=ape, qi=qi, wi=wi)


def cache(A):
    lat = rmsnorm_bf16(A["kv"], A["kv_a_norm"])
    ki = layernorm_bf16(A["ik"], A["k_norm_w"], A["k_norm_b"])
    return lat, ki, pool_keys(ki, A["gate"], A["ape"])


def cases():
    rng = np.random.default_rng(2026121806)
    T = T0 + T1
    A = inputs(rng, T, H, 2)
    lat, ki, pooled = cache(A)
    out, q_abs, o_lat, up, ex, sums = attend(A["q"], lat, A["kv_b"])
    dsa = {k: Bf16(v) for k, v in A.items()}
    dsa.update(latent=Bf16(lat), ki=Bf16(ki), pooled=Bf16(pooled), q_abs=Bf16(q_abs), o_lat=Bf16(o_lat), out=Bf16(out),
               out_up=Bf16(up), out_exact=ex.astype(np.float32), q_abs_sum=sums[0].astype(np.float32),
               o_lat_sum=sums[1].astype(np.float32), out_sum=sums[2].astype(np.float32),
               prompt=np.array([T0], dtype=np.int32))

    rng = np.random.default_rng(2026121807)
    T = TL0 + T1
    A = inputs(rng, T, HL, IH)
    lat, _, pooled = cache(A)
    sel = np.full((T, TOPK + POOL - 1), -1, dtype=np.int32)
    first = TOPK + POOL - 1                      # the first query that sees more than 2,051 tokens
    scores = np.zeros((T - first, T // POOL), dtype=np.float32)
    rows_sel = []
    for t in range(T):
        idx, sc = select(A["qi"], A["wi"], pooled, t)
        sel[t, :len(idx)] = idx
        rows_sel.append(idx)
        if t >= first:
            scores[t - first, :len(sc)] = sc
    rows = sorted(set(range(0, T, 97)) | set(range(first - 4, first + 12)) | {T - 3, T - 2, T - 1})
    o_lat, o_lat_s, out, out_s = attend_rows(A["q"], lat, A["kv_b"], rows_sel, rows)
    long = {k: Bf16(v) for k, v in A.items()}
    long.update(pooled=Bf16(pooled), selected=sel, scores=scores, rows=np.array(rows, dtype=np.int32),
                o_lat=Bf16(o_lat), o_lat_sum=o_lat_s.astype(np.float32), out=Bf16(out),
                out_sum=out_s.astype(np.float32), prompt=np.array([TL0], dtype=np.int32))
    return {"dsa": dsa, "dsa_long": long}
