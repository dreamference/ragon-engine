#!/usr/bin/env python3
"""Writes tests/mac_stage_pins.hpp: the first projection of advisor stage 0, computed without the engine.

y = W x for layer 0, expert 0's gate_proj of Qwen3.8-Flash-Next-NVFP4, in double precision with NumPy from the
published bytes, for the input `ragon-mac-stage` uses, x[k] = ((37 k) mod 101 - 50) / 64.

    mac_stage_pins.py CHECKPOINT_DIR > tests/mac_stage_pins.hpp

CHECKPOINT_DIR is revision 6c01ac378d22f6652c9f392c87700496eca8e5dc (the index and the shard with the matrix).
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

NAME = "model.language_model.layers.0.mlp.experts.0.gate_proj"


def tensor(root: Path, name: str) -> tuple[list[int], bytes]:
    shard = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"][name]
    with open(root / shard, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        info = json.loads(f.read(size))[name]
        begin, end = info["data_offsets"]
        f.seek(8 + size + begin)
        return info["shape"], f.read(end - begin)


def main() -> None:
    root = Path(sys.argv[1])
    (rows, width), packed = tensor(root, NAME + ".weight")
    codes = np.frombuffer(packed, np.uint8).reshape(rows, width)
    bits = np.frombuffer(tensor(root, NAME + ".weight_scale")[1], np.uint8).reshape(rows, width // 8)
    scale = float(np.frombuffer(tensor(root, NAME + ".weight_scale_2")[1], "<f4")[0])
    e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    e2m1 = np.concatenate([e2m1, -e2m1])
    values = np.empty((rows, width * 2))
    values[:, ::2], values[:, 1::2] = e2m1[codes & 15], e2m1[codes >> 4]
    exponent, mantissa = (bits >> 3 & 15).astype(int), (bits & 7) / 8.0
    group = np.where(exponent > 0, np.ldexp(1 + mantissa, exponent - 7), np.ldexp(mantissa, -6))
    x = ((37 * np.arange(width * 2)) % 101 - 50) / 64.0
    y = (values * np.repeat(group, 16, axis=1) * scale) @ x
    print("// Written by tests/tools/mac_stage_pins.py from the published bytes of Qwen3.8-Flash-Next-NVFP4, revision")
    print("// 6c01ac378d22f6652c9f392c87700496eca8e5dc: do not edit. All of y = W x for layer 0, expert 0's gate_proj and")
    print("// x[k] = ((37 k) mod 101 - 50) / 64, in double precision with NumPy.")
    print("#pragma once\n")
    print(f"inline constexpr unsigned kPinnedOut = {rows}, kPinnedIn = {width * 2};")
    print("inline constexpr double kPinnedProjection[kPinnedOut] = {")
    for at in range(0, rows, 8):
        print("    " + " ".join(f"{v:.9g}," for v in y[at:at + 8]))
    print("};")


if __name__ == "__main__":
    main()
