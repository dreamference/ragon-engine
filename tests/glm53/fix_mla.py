"""Dense causal NoPE MLA fixtures (the DSA layers below the indexer's budget) at the model's head sizes (256 + 256,
latent 512) with fewer heads and a smaller query rank, from ref_layers.mla_layer (checked against upstream)."""
from __future__ import annotations

import numpy as np

from g53bin import Bf16
from ref_layers import bf16, mla_layer


def cases():
    rng = np.random.default_rng(2026121807)
    T, D, Rq, R, H, dn = 37, 512, 512, 512, 4, 256
    r = lambda *s: bf16(rng.standard_normal(s) / np.sqrt(s[-1]))
    x = bf16(rng.standard_normal((T, D)))
    W = dict(q_a=r(Rq, D), q_a_norm=bf16(1 + 0.1 * rng.standard_normal(Rq)), q_b=r(H * dn, Rq) * 4,
             kv_a=r(R, D), kv_a_norm=bf16(1 + 0.1 * rng.standard_normal(R)), kv_b=r(H * 2 * dn, R) * 4,
             o_proj=r(D, H * dn))
    W["q_b"], W["kv_b"] = bf16(W["q_b"]), bf16(W["kv_b"])   # larger scores, a peakier softmax
    out, latent, q_resid = mla_layer(x, W, H, dn, dn)
    # The attention core on the reference's own q and kv (as mla_layer computes them), with the reach of one-ulp
    # flips of the BF16 probabilities: sum_j 2^-7 p_j |v_j| per output element.
    q = bf16(q_resid @ W["q_b"].T).reshape(T, H, dn)
    kv = bf16(latent @ W["kv_b"].T).reshape(T, H, 2 * dn)
    o = np.zeros((T, H, dn))
    reach = np.zeros((T, H, dn))
    for t in range(T):
        sc = np.einsum("hd,jhd->hj", q[t], kv[: t + 1, :, :dn]) * dn ** -0.5
        pr = np.exp(sc - sc.max(-1, keepdims=True))
        pr = bf16(pr / pr.sum(-1, keepdims=True))
        o[t] = np.einsum("hj,jhd->hd", pr, kv[: t + 1, :, dn:])
        reach[t] = np.einsum("hj,jhd->hd", pr * 2.0 ** -7, np.abs(kv[: t + 1, :, dn:]))
    case = dict(x=Bf16(x), out=Bf16(out), latent=Bf16(latent), prompt=np.array([30], np.int32), q=Bf16(q), kv=Bf16(kv),
                core=Bf16(bf16(o.reshape(T, -1))), core_reach=reach.reshape(T, -1).astype(np.float32))
    case.update({"w_" + k: Bf16(v) for k, v in W.items()})
    return {"mla_dense": case}
