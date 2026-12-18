"""NVFP4 in numpy, from the format's definition (the checkpoint's W4A4 recipe), for fixtures and the references.

- E2M1 values {0, 0.5, 1, 1.5, 2, 3, 4, 6} and their negatives; two per byte, low nibble first.
- E4M3 (OCP, bias 7, no infinities, 448 max) block scales, one per 16 values along K.
- Weights: w = e2m1 * e4m3(block scale) * weight_scale_2.
- Activations (static global scale g = 1 / input_scale, dynamic per 16-block): block scale sc = e4m3(g * amax / 6),
  values q = e2m1(x / (sc / g)) rounded to nearest even and saturated at 6; dequantized x' = q * sc / g. The
  product of an activation and a weight block therefore carries input_scale * weight_scale_2 once.
All arithmetic that the GPU does in F32 is done in F32 here, in the same order, so a kernel can match bit for bit.
"""
from __future__ import annotations

import numpy as np

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def _e4m3_table():
    t = np.zeros(256, dtype=np.float32)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        if e == 15 and m == 7:
            v = np.nan
        elif e == 0:
            v = m / 8 * 2.0 ** -6
        else:
            v = (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = -v if b & 0x80 else v
    return t


E4M3 = _e4m3_table()
_POS = np.array([b for b in range(127)], dtype=np.int64)  # non-negative finite codes 0..126, increasing values


def e4m3_encode(x):
    """float -> E4M3 code, round to nearest even, saturating at 448 (as cvt.rn.satfinite.e4m3x2 does)."""
    x = np.asarray(x, dtype=np.float32)
    a = np.minimum(np.abs(x), np.float32(448))
    vals = E4M3[_POS]
    i = np.clip(np.searchsorted(vals, a), 1, 126)
    lo, hi = vals[i - 1], vals[i]
    pick_hi = (a - lo > hi - a) | ((a - lo == hi - a) & ((_POS[i] & 1) == 0))
    code = np.where(pick_hi, _POS[i], _POS[i - 1])
    code = np.where(a == 0, 0, code)
    return (code | np.where(np.signbit(x) & (code != 0), 0x80, 0)).astype(np.uint8)


def e2m1_encode(x):
    """float -> E2M1 code (0..15), round to nearest even, saturating at 6; the sign is kept (cvt does)."""
    x = np.asarray(x, dtype=np.float32)
    a = np.minimum(np.abs(x), np.float32(6))
    pos = E2M1[:8]
    i = np.clip(np.searchsorted(pos, a), 1, 7)
    lo, hi = pos[i - 1], pos[i]
    pick_hi = (a - lo > hi - a) | ((a - lo == hi - a) & ((i & 1) == 0))
    code = np.where(pick_hi, i, i - 1)
    return (code | np.where(np.signbit(x), 8, 0)).astype(np.uint8)  # a negative that rounds to zero is -0 (code 8)


def pack(codes):
    """[..., K] codes -> [..., K/2] bytes, low nibble first."""
    c = np.asarray(codes, dtype=np.uint8)
    return (c[..., 0::2] | (c[..., 1::2] << 4)).astype(np.uint8)


def unpack(packed):
    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty(p.shape[:-1] + (p.shape[-1] * 2,), dtype=np.uint8)
    out[..., 0::2], out[..., 1::2] = p & 15, p >> 4
    return out


def dequant_weight(packed, scale_codes, scale2):
    """Checkpoint weight (U8 [N, K/2], F8_E4M3 [N, K/16], F32 scalar) -> F32 [N, K]."""
    v = E2M1[unpack(packed)]
    s = E4M3[np.asarray(scale_codes, dtype=np.uint8)]
    return (v * np.repeat(s, 16, axis=-1) * np.float32(scale2)).astype(np.float32)


def quant_weight(w, scale2=None):
    """F32 [N, K] -> (packed, scale codes, scale2): a random weight in the checkpoint's format, for fixtures."""
    w = np.asarray(w, dtype=np.float32)
    blocks = w.reshape(*w.shape[:-1], -1, 16)
    amax = np.abs(blocks).max(-1)
    if scale2 is None:
        scale2 = np.float32(max(amax.max(), 1e-12) / (6 * 448))
    sc = e4m3_encode(amax / np.float32(6) / np.float32(scale2))
    sv = E4M3[sc][..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(sv != 0, blocks / (sv * np.float32(scale2)), 0).astype(np.float32)
    return pack(e2m1_encode(q).reshape(w.shape)), sc, np.float32(scale2)


def quant_act(x, input_scale):
    """F32 [..., K] activation -> (codes [..., K], block scale codes [..., K/16]), as the GPU quantizes it."""
    g = np.float32(1) / np.float32(input_scale)
    blocks = np.asarray(x, dtype=np.float32).reshape(*np.shape(x)[:-1], -1, 16)
    amax = np.abs(blocks).max(-1)
    sc = e4m3_encode(g * (amax * np.float32(1 / 6)))
    sv = E4M3[sc]
    with np.errstate(divide="ignore"):
        os_ = np.where(sv != 0, np.float32(1) / (sv * (np.float32(1) / g)), np.float32(0)).astype(np.float32)
    q = e2m1_encode(blocks * os_[..., None])
    return q.reshape(np.shape(x)), sc


def fake_quant_act(x, input_scale):
    """The activation as the W4A4 product sees it: dequantize(quant_act(x)) in F32."""
    q, sc = quant_act(x, input_scale)
    g = np.float32(1) / np.float32(input_scale)
    return (E2M1[q] * np.repeat(E4M3[sc] / g, 16, axis=-1)).astype(np.float32)


def self_check():
    rng = np.random.default_rng(5)
    assert all(E2M1[e2m1_encode(v)] == v for v in E2M1[:8])
    assert e2m1_encode(np.float32(0.25)) == 0 and e2m1_encode(np.float32(0.75)) == 2      # ties to even
    assert e2m1_encode(np.float32(2.5)) == 4 and e2m1_encode(np.float32(5.0)) == 6 and e2m1_encode(9.0) == 7
    codes = np.arange(127)
    assert (e4m3_encode(E4M3[codes]) == codes).all() and e4m3_encode(1000.0) == 126
    w = rng.standard_normal((8, 64)).astype(np.float32)
    p, s, s2 = quant_weight(w)
    dq = dequant_weight(p, s, s2)
    assert np.abs(dq - w).max() <= np.abs(w).max() / 3, "weight quantization error too large"
    p2, s_2, _ = quant_weight(dq, s2)
    assert (p2 == p).all() and (s_2 == s).all(), "a dequantized weight must re-quantize to itself"
    x = rng.standard_normal((3, 64)).astype(np.float32)
    fx = fake_quant_act(x, np.float32(np.abs(x).max() / (6 * 448)))
    assert np.abs(fx - x).max() <= np.abs(x).max() / 3
    return True


if __name__ == "__main__":
    print("ok" if self_check() else "FAIL")
