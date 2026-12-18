"""mHC kernel fixtures at the real width (4 streams x 4096), plus the block RMSNorm and the final head mean."""
from __future__ import annotations

import numpy as np

from g53bin import Bf16
from ref_layers import EPS, bf16, f32, mhc_pre


def mhc_post_f32(y, post, comb, residual):
    """mhc_post with the mix summed in F32 in stream order, as torch's BF16 matmul accumulates (one rounding)."""
    a = bf16(bf16(post)[:, :, None] * y[:, None, :])
    c = bf16(comb).astype(np.float32)
    r = residual.astype(np.float32)
    b = np.zeros_like(r)
    for m in range(r.shape[1]):
        b += c[:, m, :, None] * r[:, m, None, :]
    return bf16(a + bf16(b))


def rmsnorm_bf16(x, w, eps=EPS):
    """The block norm: bf16(x * rsqrt(mean x^2 + eps)) * w, the product rounded to BF16 again."""
    x32 = x.astype(np.float32)
    r = 1.0 / np.sqrt((x32 * x32).mean(-1, keepdims=True, dtype=np.float32) + np.float32(eps))
    return bf16(bf16(x32 * r) * w)


def cases():
    rng = np.random.default_rng(2026121802)
    T, N, D = 5, 4, 4096
    x = bf16(rng.standard_normal((T, N, D)) * np.array([1.0, 0.5, 2.0, 0.25])[None, :, None])
    fn = bf16(rng.standard_normal((24, N * D)) * 0.02)
    base, scale = f32(rng.standard_normal(24) * 0.5), f32([0.7, 0.9, 1.3])
    post, comb, col = mhc_pre(x, fn, base, scale)
    y = bf16(rng.standard_normal((T, D)))
    w = bf16(1.0 + rng.standard_normal(D) * 0.1)
    return {
        "mhc": dict(x=Bf16(x), fn=Bf16(fn), base=base, scale=scale, post=post, comb=comb, collapsed=Bf16(col),
                    y=Bf16(y), streams=Bf16(mhc_post_f32(y, post, comb, x)), norm_w=Bf16(w),
                    normed=Bf16(rmsnorm_bf16(col, w)), head_mean=Bf16(bf16(x.astype(np.float32).sum(1) / 4))),
    }
