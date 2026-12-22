"""The 8-bit embedding (w8_pack.py): rows of different scales, the rows the packer writes, and the streams a stage that
holds the embedding at 8 bits starts from."""
from __future__ import annotations

import numpy as np

import w8_pack
from g53bin import Bf16
from ref_layers import bf16


def cases():
    rng = np.random.default_rng(2026122211)
    emb = bf16(rng.standard_normal((50, 4096)) * np.exp2(rng.integers(-6, 3, size=(50, 1)))).astype(np.float32)
    tok = np.array([3, 0, 49, 3, 17], dtype=np.int32)
    q, s = w8_pack.pack(emb)
    streams = np.repeat(w8_pack.stored_bf16(emb)[tok][:, None, :], 4, axis=1)
    return {"w8_embed": dict(embed=Bf16(emb), tokens=tok, q=q.view(np.uint8), scale=s, streams=Bf16(streams))}
