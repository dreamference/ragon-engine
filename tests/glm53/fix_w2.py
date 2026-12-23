"""The 2-bit head (bench/glm53/draft_head_k.py, the script that counted its hits; not the engine's code): a head with the
groups that decide a rule, its packed form, and the scores of a few hidden rows in F64."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench", "glm53"))
import draft_head_k as dk  # noqa: E402
import nvfp4  # noqa: E402
from g53bin import Bf16  # noqa: E402
from ref_layers import bf16  # noqa: E402

K = 256
WIDE = 35 * dk.GROUP  # past 32 groups: three of the kernel's lanes sum two groups


def packed(w):
    """w [N][K], exact BF16 values -> (big [N][G], neg [N][G] uint32 masks as int32, codes uint8 [N][G], factor F32)."""
    w = w.astype(np.float32)
    factor = dk.head_factor(np.array(w.view(np.uint32) >> 16, np.uint16))
    q, s = dk.quantize(w, factor)
    g, bit = q.reshape(len(w), -1, dk.GROUP), np.uint32(1) << np.arange(dk.GROUP, dtype=np.uint32)
    code = nvfp4.e4m3_encode(dk.group_scales(w.reshape(len(w), -1, dk.GROUP)) / factor)
    assert np.array_equal(nvfp4.E4M3[code].astype(np.float32) * np.float32(factor), s)
    masks = [np.where(m, bit, 0).sum(-1).astype(np.uint32).view(np.int32) for m in (np.abs(g) == 3, g < 0)]
    return masks[0], masks[1], code, np.float32(factor)


def order_group(rng):
    """32 weights whose scale's last bit depends on the order of the sum: NumPy's eight lanes, added in pairs, against
    the lanes shifted by one and against one running sum. As a head's largest group it puts the order in the factor."""
    while True:
        g = bf16(rng.standard_normal((1, dk.GROUP))).astype(np.float32)
        m = -np.sort(-np.abs(g[0]))
        scale = dk.group_scales(g)[0]
        level = np.cumsum(np.append(np.float32(0), m), dtype=np.float32)
        lanes = np.zeros(8, np.float32)
        for i, x in enumerate(m):
            lanes[(i + 1) % 8] += x
        pairs = lanes[::2] + lanes[1::2]
        den = np.float32(dk.GROUP + 8 * np.arange(dk.GROUP + 1))
        fits = []
        for total in ((pairs[0] + pairs[1]) + (pairs[2] + pairs[3]), level[-1]):
            num = total + np.float32(2) * level
            fits.append((num / den)[np.argmax(num * num / den)])
        if scale not in fits:
            return g[0]


def rule_rows():
    """Groups of one magnitude v fit the scale v exactly, so the first 448 makes the factor 1 and the others meet the
    E4M3 rounding: halves between two codes, subnormal codes, zero and what rounds to it."""
    v = [448, 17, 19, 1.0625, 1.1875, 432, 2.0**-6, 2.0**-9, 2.0**-10, 3 * 2.0**-10, 2.0**-11, 0, 15 * 2.0**-10, 2.0**-30]
    rows = np.zeros((4, K // dk.GROUP, dk.GROUP), np.float32)
    for i, x in enumerate(v):
        rows[i // 8, i % 8] = x * np.where(np.arange(dk.GROUP) % 3 == 0, -1, 1)
    rows[2, 0, 5], rows[2, 1] = 7.0, -0.0       # one weight in an empty group; minus zero
    rows[2, 2, :8], rows[2, 2, 8:] = 6.0, 2.0   # an exact 3 : 1 split: every weight on its level
    rows[2, 3, :16], rows[2, 3, 16:] = 4.0, 2.0  # weights at twice a scale stay on level 1
    return rows.reshape(4, K)


def cases():
    rng = np.random.default_rng(2026122311)
    spread = np.exp2(rng.integers(-12, 3, size=(60, WIDE // dk.GROUP, 1)))
    w = bf16((rng.standard_normal((60, WIDE // dk.GROUP, dk.GROUP)) * spread).reshape(60, WIDE)).astype(np.float32)
    w[7, 64:96] = 16 * order_group(rng)  # above every other group: the largest scale
    out = {}
    for name, head in (("w2_random", w), ("w2_rule", rule_rows())):
        h = bf16(rng.standard_normal((3, head.shape[1]))).astype(np.float32)
        big, neg, code, factor = packed(head)
        level = np.where((big.view(np.uint32)[..., None] >> np.arange(32, dtype=np.uint32)) & 1, 3.0, 1.0)
        level = level * np.where((neg.view(np.uint32)[..., None] >> np.arange(32, dtype=np.uint32)) & 1, -1.0, 1.0)
        low = (level * (nvfp4.E4M3[code].astype(np.float32) * factor)[..., None]).reshape(head.shape).astype(np.float64)
        out[name] = dict(w=Bf16(head), big=big, neg=neg, code=code, factor=np.array([factor], np.float32), h=Bf16(h),
                         score=(h.astype(np.float64) @ low.T).astype(np.float32),
                         terms=(np.abs(h).astype(np.float64) @ np.abs(low).T).astype(np.float32))
    return out
