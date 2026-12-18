"""NVFP4 W4A4 MLP fixtures: the activation quantizer at its edge cases, and the clamped SwiGLU MLP (layers 0-2's
dense MLP and every expert) with NVFP4 gate/up/down, as tests/glm53/ref_real.py computes it on the checkpoint."""
from __future__ import annotations

import numpy as np

import nvfp4
from g53bin import Bf16
from ref_layers import bf16, silu


def act_cases(rng):
    """Rows of 512 BF16 values whose blocks hit the quantizer's edges; codes and scales from nvfp4.quant_act."""
    K = 512
    x = bf16(rng.standard_normal((5, K)) * 3)
    # Row 0, input_scale 1: blocks with amax 6 take scale E4M3(1.0) = 1 exactly, so values on E2M1 midpoints tie.
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -2.5, -5.0, -0.1, 0.1, -0.0, 0.0])
    x[0, :16] = bf16(ties)
    x[0, 16:32] = 0.0                                   # an all-zero block: scale 0, every code 0
    x[0, 32:48] = -0.0                                  # negative zeros: code 8 (sign kept), scale 0
    x[0, 48:64] = bf16(np.linspace(-1e-30, 1e-30, 16))  # scale underflows to 0
    x[1, :16] = bf16(np.full(16, 3.0e38))               # scale saturates at 448
    x[1, 16:32] = bf16(np.r_[np.full(15, 1e-3), 6.0])   # small values beside a large one round to 0 / -0
    scales = np.array([1.0, 1.0 / 448, 0.01, 0.003, 0.05], dtype=np.float32)
    q = np.zeros((5, K // 2), np.uint8)
    sf = np.zeros((5, K // 16), np.uint8)
    for r in range(5):
        c, s = nvfp4.quant_act(x[r].astype(np.float32), scales[r])
        q[r], sf[r] = nvfp4.pack(c), s
    return dict(x=Bf16(x), input_scale=scales, q=q, sf=sf)


def nvfp4_linear(rng, N, K, act_amax):
    w = (rng.standard_normal((N, K)) / np.sqrt(K)).astype(np.float32)
    p, s, s2 = nvfp4.quant_weight(w)
    return dict(w=p, scale=s, scale2=np.array([s2], np.float32),
                input_scale=np.array([act_amax / (6 * 448)], np.float32)), nvfp4.dequant_weight(p, s, s2)


def swiglu(x, gw, gs, uw, us, dw, ds, limit=10.0):
    a4 = lambda v, s: nvfp4.fake_quant_act(np.asarray(v, np.float32), s).astype(np.float64)
    g0, u0 = bf16(a4(x, gs) @ gw.T), bf16(a4(x, us) @ uw.T)
    swiglu.abs = np.concatenate([np.abs(a4(x, gs)) @ np.abs(gw).T, np.abs(a4(x, us)) @ np.abs(uw).T], 0)
    g, u = np.minimum(g0, limit), np.clip(u0, -limit, limit)
    h = bf16(bf16(silu(g)) * u)
    return bf16(a4(h, ds) @ dw.T), h, np.concatenate([g0, u0], 0)


def cases():
    rng = np.random.default_rng(2026121805)
    out = {"nvfp4_act": act_cases(rng)}
    H, I, M = 512, 768, 7
    x = bf16(rng.standard_normal((M, H)) * 4)             # large enough that some gate / up values pass the clamp
    G, gw = nvfp4_linear(rng, I, H, 16.0)
    U, uw = nvfp4_linear(rng, I, H, 16.0)
    D, dw = nvfp4_linear(rng, H, I, 40.0)
    y, h, gu = swiglu(x, gw, G["input_scale"][0], uw, U["input_scale"][0], dw, D["input_scale"][0])
    case = dict(x=Bf16(x), out=Bf16(y), h=Bf16(h), gu=Bf16(gu), gu_abs=swiglu.abs.astype(np.float32))
    for name, d in (("gate", G), ("up", U), ("down", D)):
        case.update({f"{name}_{k}": v for k, v in d.items()})
    out["mlp_nvfp4"] = case
    return out
