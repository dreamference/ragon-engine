"""BF16 projection fixtures at the model's real shapes (K = 128, 512, 1536, 4096), plus the embedding."""
from __future__ import annotations

import numpy as np

from g53bin import Bf16
from ref_layers import bf16


def cases():
    rng = np.random.default_rng(2026121803)
    out = {}
    for name, N, K in (("f_b", 384, 128), ("kv_b", 256, 512), ("q_b", 192, 1536), ("q_proj", 160, 4096)):
        x = bf16(rng.standard_normal((5, K)))
        w = bf16(rng.standard_normal((N, K)) / np.sqrt(K))
        y32 = x.astype(np.float32) @ w.astype(np.float32).T   # F32 sum; the kernel's order differs (one-ulp rule)
        out[f"linear_{name}"] = dict(x=Bf16(x), w=Bf16(w), y=Bf16(bf16(y32)), y_f32=y32.astype(np.float32))
    emb = bf16(rng.standard_normal((50, 4096)))
    tok = np.array([3, 0, 49, 3, 17], dtype=np.int32)
    out["embed"] = dict(embed=Bf16(emb), tokens=tok, streams=Bf16(np.repeat(emb[tok][:, None, :], 4, axis=1)))
    return out
