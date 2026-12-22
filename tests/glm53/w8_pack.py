#!/usr/bin/env python3
"""The 8-bit form of a BF16 matrix, written from the Windows packer's rule and not from the engine's code, so the
fixtures and references made with it judge src/core/glm53/w8.cu instead of repeating it.

Rule: per row, scale = F32(peak / 127) in F64 with peak = max |w| (1 for a zero row, at least 2^-149); q = w / scale in
F64, rounded half to even, within +-127. A NaN or an infinity anywhere refuses the matrix. An element reads as the F32
product scale * q; where the engine wants BF16 (the embedding) that product rounds to nearest even.

Run: python3 tests/glm53/w8_pack.py checks the rule on hand-made rows and a pinned digest.
"""
from __future__ import annotations

import hashlib
import sys

import numpy as np

import g53bin


def pack(w):
    """w [N][K], exact BF16 values as floats -> (q int8 [N][K], scale float32 [N])."""
    w = np.asarray(w, dtype=np.float64)
    if not np.isfinite(w).all():
        raise ValueError("nonfinite BF16 matrix")
    peak = np.abs(w).max(axis=1)
    scale = np.where(peak == 0, 1.0, np.maximum(peak / 127, 2.0**-149)).astype(np.float32)
    q = np.clip(np.rint(w / scale[:, None].astype(np.float64)), -127, 127).astype(np.int8)
    return q, scale


def stored_bf16(w):
    """The rows of w as a stage holding them at 8 bits reads them, in BF16 (as float32)."""
    q, scale = pack(w)
    bits = g53bin.bf16_bits(scale[:, None] * q.astype(np.float32))
    return (bits.astype(np.uint32) << 16).view(np.float32)


# sha256 of the q bytes then the scale bytes of pack() on the seeded matrix below.
PINNED = "fec853bbcc2ecc19d187125a0de50fd1694671b881a971c735822d091f23375e"


def digest():
    rng = np.random.default_rng(2026122210)
    w = rng.standard_normal((16, 512)) * np.exp2(rng.integers(-20, 6, size=(16, 1)))
    w = (g53bin.bf16_bits(w).astype(np.uint32) << 16).view(np.float32)
    q, s = pack(w)
    return hashlib.sha256(q.tobytes() + s.astype("<f4").tobytes()).hexdigest()


def main() -> int:
    q, s = pack([[127.0, 0.5, 1.5, 2.5, -0.5, -1.5], [0.0] * 6, [-1.0] * 6])
    bad = []
    if q.tolist() != [[127, 0, 2, 2, 0, -2], [0] * 6, [-127] * 6]:
        bad.append(f"rounding: {q.tolist()}")
    if s.tolist() != [1.0, 1.0, float(np.float32(1 / 127))]:
        bad.append(f"scales: {s.tolist()}")
    for v in (np.nan, np.inf, -np.inf):
        try:
            pack([[1.0, 2.0], [1.0, v]])
            bad.append(f"{v} was packed")
        except ValueError:
            pass
    if digest() != PINNED:
        bad.append(f"digest {digest()}, pinned {PINNED}")
    print("\n".join(bad) or "ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
