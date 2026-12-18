"""KDA core fixtures at the real head size (128), two heads: a 40-token prompt then 3 decode tokens.

Inputs are the projection outputs the layer computes before the core (q, k, v before the conv, f = f_b(f_a(x)),
b = b_proj(x), gate = g_b(g_a(x)); all BF16 as the BF16 linears return them). The expected values follow the model
code (modeling_glm5_next.py `Glm5NextTextLinearAttention.forward`): conv in F32 over BF16 inputs, SiLU, BF16
(causal_conv1d returns the input dtype); l2norm(eps 1e-6) and q * 128^-0.5 in F32; g = -5 sigmoid(exp(A_log)
(f + dt_bias)); beta = BF16 sigmoid of the BF16 b; the recurrence in F32 (here float64); its output BF16; the gated
RMSNorm (eps 1e-5, F32) to BF16.
"""
from __future__ import annotations

import numpy as np

from g53bin import Bf16
from ref_layers import bf16, causal_conv_silu, f32, gated_rmsnorm, kda_recurrent, l2n, sigmoid

H, K, T0, T1 = 2, 128, 40, 3


def core(q, k, v, f, b, gate, W, conv_state=None, S=None):
    T, C = q.shape
    qkv = np.concatenate([q, k, v], 1)
    conv_w = np.concatenate([W["q_conv"], W["k_conv"], W["v_conv"]], 0)
    qkv, conv_state = causal_conv_silu(qkv, conv_w, conv_state)
    qkv = bf16(qkv)
    qc, kc, vc = (a.reshape(T, H, K) for a in np.split(qkv, 3, 1))
    g = (-5.0 * sigmoid(np.exp(W["A_log"])[None, :, None] * (f + W["dt_bias"]).reshape(T, H, K)))
    beta = bf16(sigmoid(b))
    o, S = kda_recurrent(l2n(qc), l2n(kc), vc, g, beta, S)
    out = bf16(gated_rmsnorm(bf16(o), W["o_norm"], gate.reshape(T, H, K))).reshape(T, -1)
    return out, conv_state, S, o.reshape(T, -1)


def cases():
    rng = np.random.default_rng(2026121804)
    C, T = H * K, T0 + T1
    W = dict(q_conv=f32(rng.standard_normal((C, 4)) * 0.5), k_conv=f32(rng.standard_normal((C, 4)) * 0.5),
             v_conv=f32(rng.standard_normal((C, 4)) * 0.5), dt_bias=f32(rng.standard_normal(C)),
             A_log=f32(rng.standard_normal(H) * 0.3), o_norm=bf16(1 + rng.standard_normal(K) * 0.1))
    q, k, v = (bf16(rng.standard_normal((T, C))) for _ in range(3))
    f, gate = bf16(rng.standard_normal((T, C))), bf16(rng.standard_normal((T, C)))
    b = bf16(rng.standard_normal((T, H)))
    out, cs, S, raw = core(q[:T0], k[:T0], v[:T0], f[:T0], b[:T0], gate[:T0], W)
    outs, raws = [out], [raw]
    for t in range(T0, T):
        o1, cs, S, r1 = core(q[t:t + 1], k[t:t + 1], v[t:t + 1], f[t:t + 1], b[t:t + 1], gate[t:t + 1], W, cs, S)
        outs.append(o1)
        raws.append(r1)
    # The conv window as the kernel keeps it: [q, k, v][3 taps, oldest first][C] (the last 3 BF16 inputs).
    window = np.stack([cs[:, :C], cs[:, C:2 * C], cs[:, 2 * C:]], 0)
    arrays = dict(q=Bf16(q), k=Bf16(k), v=Bf16(v), f=Bf16(f), b=Bf16(b), gate=Bf16(gate), o_norm=Bf16(W["o_norm"]),
                  out=Bf16(np.concatenate(outs, 0)), o_raw=np.concatenate(raws, 0).astype(np.float32), state=S.astype(np.float32), window=window.astype(np.float32),
                  prompt=np.array([T0], dtype=np.int32))
    arrays.update({n: W[n].astype(np.float32) for n in ("q_conv", "k_conv", "v_conv", "dt_bias", "A_log")})
    return {"kda": arrays}
