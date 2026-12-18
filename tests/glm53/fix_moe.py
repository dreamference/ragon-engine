"""MoE fixtures at the real sizes (hidden 4096, expert width 2048, dense width 12288, 288 router columns).

Upstream (modeling_glm5_next.py, Glm5NextTextTopkRouter / Glm5NextTextExperts / Glm5NextTextMLP / Glm5NextTextMoE):
- router: logits F32 = x . gate^T, s = sigmoid, choose top 8 of s + bias (one group), w = s / (sum + 1e-20) * 2.5;
  exact ties go to the lower expert index (the kernel's rule; upstream's topk leaves it open).
- expert: gate = F.linear (BF16 out), clamp(max=10); up = F.linear (BF16 out), clamp(-10, 10); F.silu(gate) is
  BF16; silu * up is BF16; down = F.linear (BF16 out); weighted row = (row * w).to(bf16); index_add_ in BF16 in
  ascending expert order; + shared expert (BF16) in BF16.
- NVFP4 linears are W4A4: the activation is quantized with the layer's static input_scale (nvfp4.quant_act) and the
  product is alpha * sum(codes x block scales), alpha = input_scale * weight_scale_2 in F32, as the kernels compute it.

Cases:
- quant: the activation quantizer's edge cases (zero block, negatives that round to zero, exact E2M1 ties, a
  saturated scale, scales that underflow to zero or are subnormal), two input scales.
- router: 288 experts, an exact tie across the 8th/9th place (rows 50 and 200 identical, same bias) and an exact
  tie inside the chosen set (rows 7 and 8); margins elsewhere >= 1e-4 so F32 cannot reorder the set.
- moe_exact: 16 experts at spread ids; activations and weights built so that every gate/up partial sum is exact
  in F32 (power-of-two block scales, |sum| < 2^20 in units of 1/4): the down input is then the same bits in any
  summation order, so the gate/up stage is checked bit for bit. Shared expert weights small integers: its gate/up
  is exact too. Clamps: gate > 10, gate < -10 and |up| > 10 all occur.
- moe_rand: 12 experts, realistic random data (normal activations with saturating outliers, random E4M3 scales):
  the summation order moves the down input by a code here and there; checked with the looser rule in the test.
- dense: the NVFP4 MLP of layers 0-2 (width 12288), exact construction for its gate/up.
Each MoE case also carries 132 filler tokens (no reference) for the row-invariance runs.
"""
from __future__ import annotations

import numpy as np

import nvfp4
from g53bin import Bf16
from ref_layers import bf16

D, I, IDENSE, E, TOPK = 4096, 2048, 12288, 288, 8
E2M1 = nvfp4.E2M1.astype(np.float64)
E4M3 = nvfp4.E4M3.astype(np.float64)
F = np.float32


def f32(x):
    return np.asarray(x, dtype=np.float32)


# ---- references, computed the way the kernels compute (an exact accumulator, then F32 alpha, then BF16) ----------
def act_units(q, sc):
    """Quantized activation codes [.., K] and scale codes [.., K/16] -> the MMA's operand values (F64)."""
    return E2M1[q] * np.repeat(E4M3[sc], 16, axis=-1)


def weight_units(packed, sc):
    return E2M1[nvfp4.unpack(packed)] * np.repeat(E4M3[sc], 16, axis=-1)


def nvfp4_linear(xu, packed, sc, alpha, rows=1024):
    """BF16 out of alpha * (xu . W^T): F64 sum (exact or nearly), rounded to F32, times alpha in F32, then BF16."""
    out = np.empty((xu.shape[0], packed.shape[0]))
    for r in range(0, packed.shape[0], rows):
        out[:, r:r + rows] = xu @ weight_units(packed[r:r + rows], sc[r:r + rows]).T
    return bf16(F(alpha) * f32(out))


def swiglu(g, u):
    """h = bf16(bf16(silu(min(g, 10))) * clip(u, -10, 10)); silu in F64 (the kernel computes it in double)."""
    g = np.minimum(g, 10.0)
    u = np.clip(u, -10.0, 10.0)
    s = bf16(g / (1.0 + np.exp(-g)))
    return bf16(f32(s) * f32(u))


def quant(x, scale):
    q, sc = nvfp4.quant_act(f32(x), F(scale))
    return q, sc


def mlp(x_codes, x_sc, W, s2, a13, a2):
    """One NVFP4 SwiGLU MLP on quantized rows -> (q2 codes, sf2, y BF16)."""
    xu = act_units(x_codes, x_sc)
    g = nvfp4_linear(xu, W["g"], W["gs"], F(a13) * F(s2[0]))
    u = nvfp4_linear(xu, W["u"], W["us"], F(a13) * F(s2[1]))
    h = swiglu(g, u)
    q2, sf2 = quant(h, a2)
    y = nvfp4_linear(act_units(q2, sf2), W["d"], W["ds"], F(a2) * F(s2[2]))
    return q2, sf2, y, g, u


def router(x, gate, bias):
    s = 1.0 / (1.0 + np.exp(-(x @ gate.T)))
    choice = s + bias
    order = np.argsort(-choice, axis=-1, kind="stable")
    idx = np.sort(order[:, :TOPK], axis=-1)
    w = np.take_along_axis(s, idx, -1)
    w = w / (w.sum(-1, keepdims=True) + 1e-20) * 2.5
    margin = np.take_along_axis(choice, order[:, TOPK - 1:TOPK], -1) - np.take_along_axis(choice, order[:, TOPK:TOPK + 1], -1)
    return idx.astype(np.int32), f32(w), margin[:, 0]


def combine(y, w, shared):
    """Each weighted row rounded to BF16 and added in BF16, ascending expert order (idx is sorted), then + shared."""
    T = w.shape[0]
    out = np.zeros((T, y.shape[-1]))
    for t in range(T):
        for j in range(TOPK):
            out[t] = bf16(f32(out[t]) + f32(bf16(f32(y[t * TOPK + j]) * F(w[t, j]))))
    return bf16(f32(out) + f32(shared))


# ---- data ----------------------------------------------------------------------------------------------------------
def exact_acts(rng, T, a13):
    """BF16 rows whose 16-blocks quantize exactly: values e2m1 * 2^kb * a13 (a13 a power of two), one +-6 per block."""
    codes = rng.integers(0, 16, size=(T, D // 16, 16))
    codes[:, :, rng.integers(0, 16)] = np.where(rng.random((T, D // 16)) < 0.5, 7, 15)
    kb = rng.integers(0, 2, size=(T, D // 16, 1))
    return (E2M1[codes] * 2.0 ** kb * a13).reshape(T, D)


def weight(rng, N, K, scale_codes):
    packed = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
    sc = rng.choice(np.asarray(scale_codes, dtype=np.uint8), size=(N, K // 16))
    return packed, sc


def expert_set(rng, n, inter, scale_codes, s2):
    ws = []
    for _ in range(n):
        g, gs = weight(rng, inter, D, scale_codes)
        u, us = weight(rng, inter, D, scale_codes)
        d, ds = weight(rng, D, inter, scale_codes)
        ws.append(dict(g=g, gs=gs, u=u, us=us, d=d, ds=ds))
    return ws, f32(np.tile(s2, (n, 1)))


def moe_case(rng, exact):
    ids = np.array([3, 17, 40, 41, 77, 100, 128, 150, 151, 199, 230, 255, 256, 270, 286, 287] if exact
                   else [0, 9, 64, 65, 111, 143, 144, 200, 222, 250, 281, 287], dtype=np.int32)
    T, FILL = 8, 132
    if exact:
        a13, a2 = 2.0 ** -8, float(F(100 / 2688))
        x = exact_acts(rng, T, a13)
        xf = exact_acts(rng, FILL, a13)
        experts, s2 = expert_set(rng, len(ids), I, [0x38, 0x40], [2.0, 1.0, 2.0 ** -7])
        sgu = bf16(rng.integers(-3, 4, size=(2 * I, D)) * 2.0)
        sdn = bf16(rng.integers(-3, 4, size=(D, I)) * 2.0 ** -6)
    else:
        a13, a2 = float(F(4 / 2688)), float(F(100 / 2688))
        x = bf16(rng.standard_normal((T, D)))
        x[np.arange(T), rng.integers(0, D, T)] *= 8.0           # one outlier per token: a saturated block scale
        x = bf16(x)
        xf = bf16(rng.standard_normal((FILL, D)))
        experts, s2 = expert_set(rng, len(ids), I, list(range(0x28, 0x52)), [0.014, 0.007, 0.0005])
        sgu = bf16(rng.standard_normal((2 * I, D)) * 0.12)
        sdn = bf16(rng.standard_normal((D, I)) * 0.02)
    gate = bf16(rng.standard_normal((E, D)) * 0.02)
    bias = np.full(E, -10.0)
    bias[ids] = rng.random(len(ids)) * 0.05
    bias = f32(bias).astype(np.float64)
    idx, w, margin = router(x, gate, bias)
    assert margin.min() > 1e-4, f"router margin {margin.min()}"
    xq, xs = quant(x, a13)
    if exact:
        assert (act_units(xq, xs) * a13 == x).all(), "exact activations must quantize exactly"
    slot = {int(e): k for k, e in enumerate(ids)}
    q2 = np.zeros((T * TOPK, I), dtype=np.uint8)
    sf2 = np.zeros((T * TOPK, I // 16), dtype=np.uint8)
    y = np.zeros((T * TOPK, D))
    gs, us = [], []
    for e in sorted(set(idx.ravel().tolist())):
        t, j = np.nonzero(idx == e)
        a, b, c, g, u = mlp(xq[t], xs[t], experts[slot[e]], s2[slot[e]], a13, a2)
        q2[t * TOPK + j], sf2[t * TOPK + j], y[t * TOPK + j] = a, b, c
        gs.append(g), us.append(u)
    g, u = np.concatenate(gs), np.concatenate(us)
    clamps = ((g > 10).mean(), (g < -10).mean(), (np.abs(u) > 10).mean())
    assert min(clamps) > 0, f"every clamp must occur {clamps}"
    sh_gu = bf16(f32(x @ sgu.T))
    sh_h = swiglu(sh_gu[:, :I], sh_gu[:, I:])
    sh = bf16(f32(sh_h @ sdn.T))
    out = combine(y, w, sh)
    arrays = dict(x=Bf16(x), xf=Bf16(xf), router=Bf16(gate), bias=f32(bias), ids=ids, s2=s2,
                  a13=f32([a13]), a2=f32([a2]), shared_gu=Bf16(sgu), shared_down=Bf16(sdn))
    for k, W in enumerate(experts):
        for n, a in W.items():
            arrays[f"{n}{k}"] = a
    arrays.update(idx=idx, w=w, xq=nvfp4.pack(xq), xs=xs, q2=nvfp4.pack(q2), sf2=sf2, y=Bf16(y), sh_gu=Bf16(sh_gu),
                  sh_h=Bf16(sh_h), sh=Bf16(sh), out=Bf16(out))
    return arrays


def quant_case(rng):
    out = {}
    for name, scale in (("a", 2.0 ** -8), ("b", float(F(3.06 / 2688)))):
        R, K = 8, 512
        x = rng.standard_normal((R, K)) * 0.6
        x[0, :16] = 0                                                       # an all-zero block
        x[0, 16:32] = -1e-6
        x[0, 16] = 2.0                                                      # negatives that round to -0
        t = np.array([6, .25, .75, 1.25, 1.75, 2.5, 3.5, 5, -.25, -.75, -1.25, -1.75, -2.5, -3.5, -5, 0])
        x[1, :16] = t * 6 * scale / 6                                       # exact E2M1 ties (scale 1 when a power of 2)
        x[1, 16:32] = t * 4 * scale                                         # ties at another scale
        x[2, :] *= 3000 * scale / 0.6                                       # saturated block scales (above 448)
        x[3, :16] = rng.standard_normal(16) * 1e-3 * scale                  # scale below E4M3's range: zero
        x[3, 16:32] = rng.standard_normal(16) * 2e-2 * scale                # subnormal E4M3 scales
        x[4] = rng.standard_normal(K) * 50 * scale
        x = bf16(x)
        q, sc = quant(x, scale)
        out.update({f"x_{name}": Bf16(x), f"scale_{name}": f32([scale]), f"q_{name}": nvfp4.pack(q), f"sf_{name}": sc})
    return out


def router_case(rng):
    T = 6
    for _ in range(100):
        x = bf16(rng.standard_normal((T, D)))
        gate = bf16(rng.standard_normal((E, D)) * 0.02)
        gate[200] = gate[50]
        gate[8] = gate[7]
        bias = rng.random(E) * 0.05 - 0.025
        bias[7] = bias[8] = 1.0                                             # always chosen: a tie inside the set
        s = 1.0 / (1.0 + np.exp(-(x[0] @ gate.T)))
        others = np.sort(np.delete(s + bias, [7, 8, 50, 200]))[::-1]
        bias[50] = bias[200] = (others[4] + others[5]) / 2 - s[50]          # 50 and 200 at places 8 and 9 for token 0
        bias = f32(bias).astype(np.float64)
        idx, w, margin = router(x, gate, bias)
        ch0 = s + bias
        fine = (idx[0] == 50).any() and not (idx[0] == 200).any() and ch0[50] == ch0[200]
        if fine and margin[1:].min() > 1e-4 and abs(others[4] - others[5]) > 2e-4:
            return dict(x=Bf16(x), router=Bf16(gate), bias=f32(bias), idx=idx, w=w)
    raise RuntimeError("router fixture: no draw with clear margins")


def dense_case(rng):
    T = 4
    a13, a2 = 2.0 ** -8, float(F(100 / 2688))
    x = exact_acts(rng, T, a13)
    W = dict(zip(("g", "gs"), weight(rng, IDENSE, D, [0x38, 0x40])))
    W.update(zip(("u", "us"), weight(rng, IDENSE, D, [0x38, 0x40])))
    W.update(zip(("d", "ds"), weight(rng, D, IDENSE, [0x38, 0x40])))
    s2 = f32([2.0, 1.0, 2.0 ** -9])
    xq, xs = quant(x, a13)
    q2, sf2, y, g, u = mlp(xq, xs, W, s2, a13, a2)
    assert min((g > 10).mean(), (g < -10).mean(), (np.abs(u) > 10).mean()) > 0
    arrays = dict(x=Bf16(x), s2=s2, a13=f32([a13]), a2=f32([a2]), xq=nvfp4.pack(xq), xs=xs, q2=nvfp4.pack(q2),
                  sf2=sf2, out=Bf16(y))
    arrays.update({f"{n}0": a for n, a in W.items()})
    return arrays


def cases():
    rng = np.random.default_rng(2026121811)
    return {"moe_quant": quant_case(rng), "moe_router": router_case(rng), "moe_exact": moe_case(rng, True),
            "moe_rand": moe_case(rng, False), "moe_dense": dense_case(rng)}
