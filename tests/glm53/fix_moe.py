"""MoE fixtures with NVFP4 experts (fix_mlp's SwiGLU) and a BF16 shared expert, routed and combined as
ref_layers.router / ref_layers.combine (checked against upstream torch on moe.npz)."""
from __future__ import annotations

import numpy as np

from fix_mlp import nvfp4_linear, swiglu
from g53bin import Bf16
from ref_layers import bf16, clamped_swiglu, combine, router


def cases():
    rng = np.random.default_rng(2026121806)
    M, H, I, E, k = 9, 512, 256, 16, 4
    x = bf16(rng.standard_normal((M, H)) * 4)
    gate = bf16(rng.standard_normal((E, H)) / np.sqrt(H))
    bias = (rng.standard_normal(E) * 0.1).astype(np.float32)
    case = dict(x=Bf16(x), router=Bf16(gate), bias=bias)
    rows = {}
    for e in range(E):
        G, gw = nvfp4_linear(rng, I, H, 16.0)
        U, uw = nvfp4_linear(rng, I, H, 16.0)
        D, dw = nvfp4_linear(rng, H, I, 40.0)
        rows[e] = swiglu(x, gw, G["input_scale"][0], uw, U["input_scale"][0], dw, D["input_scale"][0])[0]
        for name, d in (("gate", G), ("up", U), ("down", D)):
            for key, v in d.items():
                case[f"e{e}_{name}_{key}"] = v
    sg, su = (bf16(rng.standard_normal((I, H)) / np.sqrt(H)) for _ in range(2))
    sd = bf16(rng.standard_normal((H, I)) / np.sqrt(I))
    idx, w = router(x, gate, bias, k)
    shared = clamped_swiglu(x, sg, su, sd)
    g, u = np.minimum(bf16(x @ sg.T), 10.0), np.clip(bf16(x @ su.T), -10.0, 10.0)
    from ref_layers import silu
    shared_abs = np.abs(bf16(bf16(silu(g)) * u)) @ np.abs(sd).T
    routed_abs = np.zeros_like(x)
    for t in range(M):
        for j in range(k):
            routed_abs[t] += np.abs(rows[int(idx[t, j])][t] * w[t, j])
    out = bf16(combine({e: rows[e] for e in np.unique(idx)}, idx, w) + shared)
    s_ = 1.0 / (1.0 + np.exp(-(x.astype(np.float32) @ gate.astype(np.float32).T).astype(np.float64)))
    choice = np.sort(s_ + bias, -1)[:, ::-1]
    case.update(shared_gate=Bf16(sg), shared_up=Bf16(su), shared_down=Bf16(sd), shared=Bf16(shared), out=Bf16(out),
                idx=idx.astype(np.int32), w=w.astype(np.float32), gap=(choice[:, k - 1] - choice[:, k]).astype(np.float32),
                shared_abs=shared_abs.astype(np.float32), out_abs=(routed_abs + np.abs(shared)).astype(np.float32))
    return {"moe_nvfp4": case}
