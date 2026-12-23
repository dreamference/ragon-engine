#!/usr/bin/env python3
"""Rung (b) of the GLM-5.3-Flash ladder: CPU references of every new layer kind at reduced size.

python3 tests/glm53/ref_layers.py           self-checks, then compares with the checked-in fixtures
python3 tests/glm53/ref_layers.py --write   (re)writes tests/glm53/fixtures/*.npz

numpy only, float64 math with the BF16 roundings of the model code at the same places (see PROVENANCE.md for the
source and its hash). Reduced sizes keep every structural constant that matters (4 streams, 20 Sinkhorn
iterations, group size 4, top-k by groups plus the tail, per-channel decay, clamp 10, router scale 2.5) and shrink
widths. The engine's CUDA tests read the fixtures' inputs and must reproduce their outputs.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
EPS = 1e-5          # rms_norm_eps
HC_EPS = 1e-6       # hc_eps


def bf16(x):
    """Round to the nearest BF16 (ties to even), returned as float64."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32).astype(np.float64)


def f32(x):
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def rmsnorm(x, w=None, eps=EPS):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return y if w is None else y * w


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


# ---- mHC: 4 residual streams, one hyper-connection around every sub-block -------------------------------------
def mhc_pre(x, fn, base, scale, iters=20):
    """x [M, N, D] BF16 streams -> (post [M, N], comb [M, N, N], collapsed [M, D] BF16)."""
    M, N, D = x.shape
    f = rmsnorm(x.reshape(M, N * D)) @ fn.T                      # unweighted norm in F32, fn as F32
    pre_w, post_w, comb_w = f[:, :N], f[:, N:2 * N], f[:, 2 * N:].reshape(M, N, N)
    pre = sigmoid(pre_w * scale[0] + base[:N]) + HC_EPS
    post = 2 * sigmoid(post_w * scale[1] + base[N:2 * N])
    z = comb_w * scale[2] + base[2 * N:].reshape(N, N)
    z = np.exp(z - z.max(-1, keepdims=True))
    comb = z / z.sum(-1, keepdims=True) + HC_EPS                 # softmax over the last index, then + eps
    comb = comb / (comb.sum(-2, keepdims=True) + HC_EPS)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdims=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdims=True) + HC_EPS)
    collapsed = bf16((pre[:, :, None] * x).sum(1))
    return post, comb, collapsed


def mhc_post(y, post, comb, residual):
    """y [M, D] block output (BF16); new stream n = post[n] y + sum_m comb[m][n] residual[m], BF16 arithmetic."""
    a = bf16(bf16(post)[:, :, None] * y[:, None, :])
    b = bf16(np.einsum("mkn,mkd->mnd", bf16(comb), residual))
    return bf16(a + b)


# ---- KDA ---------------------------------------------------------------------------------------------------------
def causal_conv_silu(x, w, state=None):
    """x [T, C], w [C, W] -> silu(depthwise causal conv) [T, C], new state (last W-1 inputs)."""
    T, C = x.shape
    W = w.shape[1]
    hist = np.zeros((W - 1, C)) if state is None else state
    xx = np.concatenate([hist, x], 0)
    out = np.stack([(xx[t:t + W] * w.T).sum(0) for t in range(T)])
    return silu(out), xx[-(W - 1):]


def l2n(x):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)


def kda_gate(x, f_a, f_b, dt_bias, A_log, heads, lower=-5.0):
    g = bf16(bf16(x @ f_a.T) @ f_b.T) + dt_bias                  # [T, H*K], projections in BF16, bias F32
    g = g.reshape(x.shape[0], heads, -1)
    return lower * sigmoid(np.exp(A_log)[None, :, None] * g)


def kda_recurrent(q, k, v, g, beta, S=None):
    """q,k [T,H,K] (already L2-normed), v [T,H,V], g [T,H,K] log-decay, beta [T,H]. Reference recurrence."""
    T, H, K = k.shape
    V = v.shape[-1]
    S = np.zeros((H, K, V)) if S is None else S.copy()
    q = q * K ** -0.5
    o = np.zeros((T, H, V))
    for t in range(T):
        S = S * np.exp(g[t])[:, :, None]
        kv = (S * k[t][:, :, None]).sum(1)
        u = (v[t] - kv) * beta[t][:, None]
        S = S + k[t][:, :, None] * u[:, None, :]
        o[t] = (S * q[t][:, :, None]).sum(1)
    return o, S


def kda_chunked(q, k, v, g, beta, S=None, C=16):
    """The chunked (WY) form the prefill kernel implements; must equal kda_recurrent."""
    T, H, K = k.shape
    V = v.shape[-1]
    S = np.zeros((H, K, V)) if S is None else S.copy()
    pad = (-T) % C
    P = lambda a: np.concatenate([a, np.zeros((pad,) + a.shape[1:])], 0)
    q, k, v, g, beta = P(q * K ** -0.5), P(k), P(v), P(g), P(beta)
    o = np.zeros((T + pad, H, V))
    for c0 in range(0, T + pad, C):
        sl = slice(c0, c0 + C)
        for h in range(H):
            qc, kc, vc, bc = q[sl, h], k[sl, h], v[sl, h], beta[sl, h]
            gc = np.cumsum(g[sl, h], 0)                          # [C, K] cumulative log-decay in the chunk
            # A[i][j] = -beta_i k_i . (k_j * exp(gc_i - gc_j)), j < i
            A = np.zeros((C, C))
            for i in range(C):
                for j in range(i):
                    A[i, j] = -bc[i] * (kc[i] * kc[j] * np.exp(gc[i] - gc[j])).sum()
            for i in range(1, C):
                A[i, :i] = A[i, :i] + A[i, :i] @ A[:i, :i]
            A = A + np.eye(C)
            u = A @ (vc * bc[:, None])
            w = A @ (kc * bc[:, None] * np.exp(gc))
            Sh = S[h]
            vnew = u - w @ Sh
            inter = (qc * np.exp(gc)) @ Sh
            intra = np.zeros((C, C))
            for i in range(C):
                for j in range(i + 1):
                    intra[i, j] = (qc[i] * kc[j] * np.exp(gc[i] - gc[j])).sum()
            o[sl, h] = inter + intra @ vnew
            S[h] = Sh * np.exp(gc[-1])[:, None] + (kc * np.exp(gc[-1] - gc)).T @ vnew
    return o[:T], S


def gated_rmsnorm(o, w, gate):
    return rmsnorm(o, w) * sigmoid(gate)


def kda_layer(x, W, heads, state=None):
    """x [T, D] collapsed + normed BF16 input; W: dict of the layer's weights. Returns (out [T, D], state)."""
    T = x.shape[0]
    conv_state, S = (None, None) if state is None else state
    qkv = bf16(np.concatenate([x @ W["q_proj"].T, x @ W["k_proj"].T, x @ W["v_proj"].T], 1))
    conv_w = np.concatenate([W["q_conv"], W["k_conv"], W["v_conv"]], 0)
    qkv, conv_state = causal_conv_silu(qkv, conv_w, conv_state)
    qkv = bf16(qkv)
    q, k, v = np.split(qkv, 3, 1)
    q, k, v = (a.reshape(T, heads, -1) for a in (q, k, v))
    g = kda_gate(x, W["f_a"], W["f_b"], W["dt_bias"], W["A_log"], heads)
    beta = bf16(sigmoid(bf16(x @ W["b_proj"].T)))                # torch.sigmoid of the BF16 projection is BF16
    o, S = kda_recurrent(l2n(q), l2n(k), v, g, beta, S)
    gate = bf16(bf16(x @ W["g_a"].T) @ W["g_b"].T).reshape(T, heads, -1)
    o = bf16(gated_rmsnorm(bf16(o), W["o_norm"], gate)).reshape(T, -1)
    return bf16(o @ W["o_proj"].T), (conv_state, S)


# ---- DSA: NoPE MLA + pooled-key indexer -------------------------------------------------------------------------
def indexer_select(x, q_resid, W, n_heads, topk, pool=4, margins=None):
    """Selected token indices per query (causal), as the model code's selector with the tail always taken.
    `margins` (a list) receives, per query, how far the last chosen group's score is above the best one left out,
    relative to it; infinity while every complete group is chosen."""
    T = x.shape[0]
    qi = bf16(q_resid @ W["wq_b"].T).reshape(T, n_heads, -1)
    kr = bf16(x @ W["wk"].T)
    mu, var = kr.mean(-1, keepdims=True), kr.var(-1, keepdims=True)
    ki = bf16((kr - mu) / np.sqrt(var + 1e-6) * W["k_norm_w"] + W["k_norm_b"])
    gi = bf16(x @ W["compress_gate"].T)
    G = T // pool
    keys = np.zeros((G, ki.shape[1]))
    for gidx in range(G):
        z = gi[gidx * pool:(gidx + 1) * pool] + W["ape"]
        a = np.exp(z - z.max(0)) / np.exp(z - z.max(0)).sum(0)
        # Every product rounded to BF16, then summed in F32 and rounded once: upstream's (weights * keys).sum() is a
        # BF16 tensor product (checked against upstream torch: 100 % bit-exact, against 68 % without the rounding).
        keys[gidx] = bf16(bf16(bf16(a) * ki[gidx * pool:(gidx + 1) * pool]).sum(0))
    w = bf16(x @ W["weights_proj"].T) * n_heads ** -0.5
    hd = qi.shape[-1]
    sel = []
    for t in range(T):
        n = t + 1
        complete = n // pool
        cand = np.maximum(np.einsum("hd,gd->hg", qi[t], keys[:complete]) * hd ** -0.5, 0)
        score = w[t] @ cand
        order = np.argsort(-score, kind="stable")
        if margins is not None:
            last, rest = score[order[: topk // pool][-1:]], score[order[topk // pool :][:1]]
            margins.append(float((last[0] - rest[0]) / (abs(last[0]) + 1e-30)) if rest.size else np.inf)
        order = order[: topk // pool]
        idx = sorted(int(gg) * pool + o for gg in order for o in range(pool))
        idx += list(range(complete * pool, n))                   # the unfinished group, outside the budget
        sel.append(idx)
    return sel


def mla_layer(x, W, heads, dn, dv, sel=None):
    """NoPE MLA, dense causal (sel None) or over the indexer's selection, in the absorbed form the serving kernels run
    (the rented model's; ruling 6): the query is taken into the latent space through kv_b's key rows, attends over the
    cached latents, and the result is expanded through kv_b's value rows. Rounding points: q_abs = bf16(q . kv_b_k);
    scores and softmax in F32 (not upstream's eager BF16 scores, whose one-ulp flips, 0.125 at a score of 16, move a
    peaked softmax by percents); P rounded to BF16; o_lat = bf16(sum_j p_j c_j); out = bf16(o_lat . kv_b_v). Upstream's
    model code expands every cached token instead: the same math with other roundings (on the real-size synthetic
    checkpoint 72 % of the outputs within 1 ulp of it, relative L2 4e-3). Returns (out, latent cache, q_resid)."""
    T = x.shape[0]
    q_resid = bf16(bf16(rmsnorm(bf16(x @ W["q_a"].T))) * W["q_a_norm"])  # upstream rounds twice
    q = bf16(q_resid @ W["q_b"].T).reshape(T, heads, dn)
    c = bf16(bf16(rmsnorm(bf16(x @ W["kv_a"].T))) * W["kv_a_norm"])  # [T, R]: the per-token cache
    kvb = W["kv_b"].reshape(heads, dn + dv, c.shape[1])
    q_abs = bf16(np.einsum("thd,hdr->thr", q, kvb[:, :dn]))
    out = np.zeros((T, heads, dv))
    for t in range(T):
        idx = list(range(t + 1)) if sel is None else sel[t]
        s = (q_abs[t] @ c[idx].T) * dn ** -0.5
        p = np.exp(s - s.max(-1, keepdims=True))
        p = bf16(p / p.sum(-1, keepdims=True))
        out[t] = bf16(np.einsum("hr,hvr->hv", bf16(p @ c[idx]), kvb[:, dn:]))
    return bf16(out.reshape(T, -1) @ W["o_proj"].T), c, q_resid


# ---- MoE ---------------------------------------------------------------------------------------------------------
def clamped_swiglu(x, gate, up, down, limit=10.0):
    g = np.minimum(bf16(x @ gate.T), limit)
    u = np.clip(bf16(x @ up.T), -limit, limit)
    return bf16(bf16(bf16(silu(g)) * u) @ down.T)                # silu(gate) is BF16 upstream


def combine(rows, idx, w):
    """Upstream's index_add_: each expert's weighted row rounded to BF16, added in BF16 in ascending expert order."""
    out = np.zeros((idx.shape[0], next(iter(rows.values())).shape[-1]))
    for t in range(idx.shape[0]):
        for j in np.argsort(idx[t], kind="stable"):
            out[t] = bf16(out[t] + bf16(rows[int(idx[t, j])][t] * w[t, j]))
    return out


def router(x, gate_w, bias, topk, scale=2.5):
    s = sigmoid(f32(x) @ f32(gate_w).T)
    choice = s + bias
    idx = np.argsort(-choice, axis=-1, kind="stable")[:, :topk]
    w = np.take_along_axis(s, idx, -1)
    w = w / (w.sum(-1, keepdims=True) + 1e-20) * scale
    return idx, w


def moe(x, W, topk):
    idx, w = router(x, W["gate"], W["bias"], topk)
    rows = {int(e): clamped_swiglu(x, W["eg"][e], W["eu"][e], W["ed"][e]) for e in np.unique(idx)}
    return bf16(combine(rows, idx, w) + clamped_swiglu(x, W["sg"], W["su"], W["sd"])), idx, w


# ---- fixtures ----------------------------------------------------------------------------------------------------
def rnd(rng, *shape, s=1.0):
    return bf16(rng.standard_normal(shape) * s)


def cases():
    rng = np.random.default_rng(20261218)
    D, N, T = 64, 4, 11
    out = {}
    # mHC around a stand-in block (y = bf16(rmsnorm(collapsed) * 0.5)).
    x = rnd(rng, T, N, D)
    fn, base, scale = rnd(rng, 24, N * D, s=0.05), f32(rng.standard_normal(24) * 0.5), f32([0.7, 0.9, 1.3])
    post, comb, col = mhc_pre(x, fn, base, scale)
    y = bf16(rmsnorm(col) * 0.5)
    out["mhc"] = dict(x=x, fn=fn, base=base, scale=scale, post=post, comb=comb, collapsed=col, y=y,
                      streams=mhc_post(y, post, comb, x))
    # KDA, H=4 heads x 16, prompt of T tokens then 3 decode tokens through the carried state.
    H, K = 4, 16
    W = dict(q_proj=rnd(rng, H * K, D, s=0.1), k_proj=rnd(rng, H * K, D, s=0.1), v_proj=rnd(rng, H * K, D, s=0.1),
             q_conv=f32(rng.standard_normal((H * K, 4)) * 0.5), k_conv=f32(rng.standard_normal((H * K, 4)) * 0.5),
             v_conv=f32(rng.standard_normal((H * K, 4)) * 0.5), f_a=rnd(rng, K, D, s=0.1), f_b=rnd(rng, H * K, K, s=0.1),
             dt_bias=f32(rng.standard_normal(H * K)), A_log=f32(rng.standard_normal(H) * 0.3),
             b_proj=rnd(rng, H, D, s=0.1), g_a=rnd(rng, K, D, s=0.1), g_b=rnd(rng, H * K, K, s=0.1),
             o_norm=bf16(1 + rng.standard_normal(K) * 0.1), o_proj=rnd(rng, D, H * K, s=0.1))
    xk = rnd(rng, T + 3, D)
    full, _ = kda_layer(xk, W, H)
    pre, st = kda_layer(xk[:T], W, H)
    dec = [pre]
    for t in range(T, T + 3):
        o, st = kda_layer(xk[t:t + 1], W, H, st)
        dec.append(o)
    out["kda"] = dict(x=xk, out=full, out_stepped=np.concatenate(dec, 0), state=st[1], conv_state=st[0],
                      **{"w_" + k: v for k, v in W.items()})
    # DSA: 4 heads, dn = dv = 16, latent 32, q rank 24, indexer 2 heads x 8, top-k 8 tokens over 23 tokens.
    Hm, dn, R, Q, Hi, di, TK, Tm = 4, 16, 32, 24, 2, 8, 8, 23
    Wm = dict(q_a=rnd(rng, Q, D, s=0.1), q_a_norm=bf16(1 + rng.standard_normal(Q) * .1), q_b=rnd(rng, Hm * dn, Q, s=0.2),
              kv_a=rnd(rng, R, D, s=0.1), kv_a_norm=bf16(1 + rng.standard_normal(R) * .1),
              kv_b=rnd(rng, Hm * 2 * dn, R, s=0.2), o_proj=rnd(rng, D, Hm * dn, s=0.1),
              wq_b=rnd(rng, Hi * di, Q, s=0.2), wk=rnd(rng, di, D, s=0.1), k_norm_w=bf16(1 + rng.standard_normal(di) * .1),
              k_norm_b=bf16(rng.standard_normal(di) * .1), compress_gate=rnd(rng, di, D, s=0.1),
              ape=rnd(rng, 4, di, s=0.3), weights_proj=rnd(rng, Hi, D, s=0.1))
    xm = rnd(rng, Tm, D)
    dense, cache, q_resid = mla_layer(xm, Wm, Hm, dn, dn)
    sel = indexer_select(xm, q_resid, Wm, Hi, TK)
    sparse, _, _ = mla_layer(xm, Wm, Hm, dn, dn, sel)
    sel_m = np.full((Tm, TK + 3), -1, dtype=np.int32)
    for t, s in enumerate(sel):
        sel_m[t, :min(len(s), TK + 3)] = s[:TK + 3]
    out["dsa"] = dict(x=xm, dense=dense, latent=cache, sparse=sparse, selected=sel_m,
                      n_selected=np.array([len(s) for s in sel], dtype=np.int32),
                      **{"w_" + k: v for k, v in Wm.items()})
    # MoE: 16 experts, top 4, expert width 32, shared width 32; inputs scaled so the clamp at 10 is hit.
    E, Fe, TKe = 16, 32, 4
    Wx = dict(gate=rnd(rng, E, D, s=0.2), bias=f32(rng.standard_normal(E) * 0.1),
              eg=rnd(rng, E, Fe, D, s=0.6), eu=rnd(rng, E, Fe, D, s=0.6), ed=rnd(rng, E, D, Fe, s=0.2),
              sg=rnd(rng, Fe, D, s=0.6), su=rnd(rng, Fe, D, s=0.6), sd=rnd(rng, D, Fe, s=0.2))
    xe = rnd(rng, T, D, s=2.0)
    mo, idx, w = moe(xe, Wx, TKe)
    out["moe"] = dict(x=xe, out=mo, topk_idx=idx.astype(np.int32), topk_w=w, **{"w_" + k: v for k, v in Wx.items()})
    return out


def self_checks(c):
    """The properties the engine relies on; each can fail."""
    fails = []
    comb = c["mhc"]["comb"]
    if not (np.abs(comb.sum(-2) - 1).max() < 1e-5 and np.abs(comb.sum(-1) - 1).max() < 1e-3):
        fails.append("mhc: comb is not close to doubly stochastic after 20 iterations")
    k = c["kda"]
    if np.abs(k["out"] - k["out_stepped"]).max() > 0:
        fails.append("kda: prompt + stepped decode differs from one pass")
    rng = np.random.default_rng(7)
    T, H, K, V = 37, 3, 8, 8
    q, kk = l2n(rng.standard_normal((T, H, K))), l2n(rng.standard_normal((T, H, K)))
    v, g, b = rng.standard_normal((T, H, V)), -5 * sigmoid(rng.standard_normal((T, H, K))), sigmoid(rng.standard_normal((T, H)))
    S0 = rng.standard_normal((H, K, V)) * 0.1
    o1, s1 = kda_recurrent(q, kk, v, g, b, S0)
    o2, s2 = kda_chunked(q, kk, v, g, b, S0, C=16)
    if max(np.abs(o1 - o2).max(), np.abs(s1 - s2).max()) > 1e-9:
        fails.append("kda: chunked form differs from the recurrence")
    d = c["dsa"]
    # At most top-k tokens + 3 tail per query; with every causal token inside the budget sparse == dense.
    # Budget 8 tokens = 2 groups of 4, plus a tail of at most 3: queries 0..10 (context <= 8 + 3) see every causal
    # token, so sparse == dense there exactly; from query 11 on (3 complete groups) one group is dropped.
    nsel = d["n_selected"]
    if not np.array_equal(nsel[:11], np.arange(1, 12)) or nsel[11:].max() > 8 + 3:
        fails.append("dsa: selection sizes are not min(t + 1, budget + tail)")
    if np.abs(d["sparse"][:11] - d["dense"][:11]).max() != 0:
        fails.append("dsa: within budget + tail the selection is not all causal tokens")
    if np.abs(d["sparse"][11:] - d["dense"][11:]).max() == 0:
        fails.append("dsa: past budget + tail the sparse output should differ from dense")
    # mhc_post mixes with comb[m][n] (stream n takes from every m); an untransposed mix differs for this comb.
    h = c["mhc"]
    m0 = h["comb"][0]
    want = bf16(bf16(bf16(h["post"][0])[:, None] * h["y"][0][None, :]) + bf16(bf16(m0).T @ h["x"][0]))
    if np.abs(m0 - m0.T).max() < 1e-3 or not np.array_equal(want, h["streams"][0]):
        fails.append("mhc: post-mix is not post[n] y + sum_m comb[m][n] x[m]")
    # Clamped SwiGLU: the gate is clamped above only, up on both sides.
    eye = np.eye(2)
    got = clamped_swiglu(np.array([[1.0, 0.0]]) * 30, eye, eye, eye)        # gate 30 -> 10, up 30 -> 10
    neg = clamped_swiglu(np.array([[-1.0, 0.0]]) * 30, eye, -eye, eye)      # gate -30 stays, up 30 -> 10
    if got[0, 0] != bf16(bf16(silu(10.0)) * 10.0) or neg[0, 0] != bf16(bf16(silu(-30.0)) * 10.0):
        fails.append("moe: SwiGLU clamps are not gate <= 10 and |up| <= 10")
    m = c["moe"]
    if not np.allclose(m["topk_w"].sum(-1), 2.5):
        fails.append("moe: routed weights do not sum to the scaling factor")
    return fails


def main():
    c = cases()
    fails = self_checks(c)
    if "--write" in sys.argv:
        os.makedirs(FIX, exist_ok=True)
        for name, arrs in c.items():
            np.savez_compressed(os.path.join(FIX, name + ".npz"),
                                **{k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in arrs.items()})
    else:
        for name, arrs in c.items():
            ref = np.load(os.path.join(FIX, name + ".npz"))
            for k, v in arrs.items():
                if not np.array_equal(ref[k], v.astype(np.float32) if v.dtype == np.float64 else v):
                    fails.append(f"fixture {name}.{k} differs from this script's output")
    for f in fails:
        print("FAIL", f)
    print("ok" if not fails else f"{len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
