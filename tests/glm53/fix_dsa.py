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

H, DN, R, KI, POOL = 4, 256, 512, 128, 4
T0, T1 = 70, 3  # the prompt ends inside a group; the second decode token completes one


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
    T = q.shape[0]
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


def cases():
    rng = np.random.default_rng(2026121806)
    T = T0 + T1
    q = bf16(rng.standard_normal((T, H, DN)) * 2.0)
    kv = bf16(rng.standard_normal((T, R)) * 0.7)
    kv_a_norm = bf16(1 + rng.standard_normal(R) * 0.1)
    # Key rows scaled so the scores spread over a few units (a wrong key index or scale moves p visibly).
    kv_b = bf16(rng.standard_normal((H * 2 * DN, R)) / np.sqrt(R))
    ik = bf16(rng.standard_normal((T, KI)) * 1.5 + 0.3)
    k_norm_w, k_norm_b = bf16(1 + rng.standard_normal(KI) * 0.1), bf16(rng.standard_normal(KI) * 0.1)
    gate, ape = bf16(rng.standard_normal((T, KI)) * 2), bf16(rng.standard_normal((POOL, KI)))
    lat = rmsnorm_bf16(kv, kv_a_norm)
    ki = layernorm_bf16(ik, k_norm_w, k_norm_b)
    pooled = pool_keys(ki, gate, ape)
    out, q_abs, o_lat, up, ex, sums = attend(q, lat, kv_b)
    return {
        "dsa": dict(q=Bf16(q), kv=Bf16(kv), kv_a_norm=Bf16(kv_a_norm), kv_b=Bf16(kv_b), ik=Bf16(ik),
                    k_norm_w=Bf16(k_norm_w), k_norm_b=Bf16(k_norm_b), gate=Bf16(gate), ape=Bf16(ape),
                    latent=Bf16(lat), ki=Bf16(ki), pooled=Bf16(pooled), q_abs=Bf16(q_abs), o_lat=Bf16(o_lat),
                    out=Bf16(out), out_up=Bf16(up), out_exact=ex.astype(np.float32),
                    q_abs_sum=sums[0].astype(np.float32), o_lat_sum=sums[1].astype(np.float32),
                    out_sum=sums[2].astype(np.float32), prompt=np.array([T0], dtype=np.int32)),
    }
