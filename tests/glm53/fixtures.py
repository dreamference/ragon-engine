#!/usr/bin/env python3
"""Writes every kernel fixture: `fixtures.py OUTDIR` -> OUTDIR/<case>.g53 (format: g53bin.py).

Each layer kind has its own module `fix_<kind>.py` here with `cases() -> {case name: {array name: array}}`, built
from ref_layers.py's math at the kernels' real inner sizes (head 128, hidden 4096) with few heads or tokens, so
the CUDA kernels themselves run on them. Deterministic: the same files every run (fixed seeds), so a kernel test
compares against numbers, never against a second run of the code under test.
"""
from __future__ import annotations

import glob
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import g53bin  # noqa: E402


def main() -> int:
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    kinds = sorted(os.path.basename(p)[4:-3] for p in glob.glob(os.path.join(HERE, "fix_*.py")))
    for kind in kinds:
        for name, arrays in importlib.import_module(f"fix_{kind}").cases().items():
            g53bin.write(os.path.join(out, f"{name}.g53"), arrays)
            print(f"{kind}: {name} ({len(arrays)} arrays)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
