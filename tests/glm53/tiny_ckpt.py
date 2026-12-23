#!/usr/bin/env python3
"""Small checkpoints for the loader's test (tests/glm53_loader_tests.cu): synth_ckpt.py's five layers (dense KDA x 3,
DSA + MoE, KDA + MoE) at sizes the loader takes and no kernel but the packers runs on, a few MB each.

Usage: tiny_ckpt.py OUT_DIR writes
  OUT_DIR/good/        the checkpoint
  OUT_DIR/drafts/      the same with synth_ckpt.py's draft layer
  OUT_DIR/w8.g53       every BF16 matrix of it as w8_pack.py packs it: "<tensor>.q" (the int8 bytes), "<tensor>.s"
  OUT_DIR/<case>/      the same checkpoint with one tensor damaged
  OUT_DIR/cases.txt    a line per case: <case> <kind> <the damaged tensor>; kind nonfinite, short (its payload), shape
                       or dtype (a scalar's), differs (a scalar from its set's) or fine (another spelling of a good one)
"""
from __future__ import annotations

import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import g53bin  # noqa: E402
import synth_ckpt  # noqa: E402
import w8_pack  # noqa: E402

P = synth_ckpt.P
SIZES = dict(hidden_size=128, vocab_size=48, num_hidden_layers=5, first_k_dense_replace=3, linear_num_heads=2,
             linear_head_dim=16, num_attention_heads=2, qk_nope_head_dim=8, v_head_dim=8, q_lora_rank=24,
             kv_lora_rank=16, index_n_heads=2, index_head_dim=16, intermediate_size=256, moe_intermediate_size=128,
             n_routed_experts=3)
NAN, INF, NEG_INF = 0x7FC1, 0x7F80, 0xFF80
# (case, tensor, row, column, bits). The NaN rows hold a larger finite element, the case a max over magnitudes misses.
NONFINITE = [
    ("nan-embed", P + "embed_tokens.weight", 5, 9, NAN),
    ("inf-head", "lm_head.weight", 47, 127, INF),
    ("neginf-kda", P + "layers.1.self_attn.o_proj.weight", 0, 0, NEG_INF),
    ("nan-ape", P + "layers.3.self_attn.indexer.index_kpool_compress_ape", 3, 15, NAN),
    ("nan-shared-up", P + "layers.4.mlp.shared_experts.up_proj.weight", 2, 64, NAN),
]
SHORT = [  # tensors of each dtype the loader checks
    ("short-embed", P + "embed_tokens.weight"),
    ("short-shared-up", P + "layers.3.mlp.shared_experts.up_proj.weight"),
    ("short-norm", P + "norm.weight"),
    ("short-f32", P + "layers.0.self_attn.dt_bias"),
    ("short-expert", P + "layers.4.mlp.experts.2.down_proj.weight"),
    ("short-expert-scale", P + "layers.4.mlp.experts.2.down_proj.weight_scale"),
    ("short-input-scale", P + "layers.4.mlp.experts.1.up_proj.input_scale"),
    ("short-scale-2", P + "layers.0.mlp.down_proj.weight_scale_2"),
]
SCALARS = [  # (case, kind, an expert's scalar, the shape or the dtype its header gets)
    ("pair-input-scale", "shape", P + "layers.4.mlp.experts.1.up_proj.input_scale", [2]),
    ("pair-scale-2", "shape", P + "layers.3.mlp.experts.0.gate_proj.weight_scale_2", [2]),
    ("matrix-scale-2", "shape", P + "layers.4.mlp.experts.2.down_proj.weight_scale_2", [1, 1]),
    ("int-input-scale", "dtype", P + "layers.4.mlp.experts.1.up_proj.input_scale", "I32"),
    ("int-scale-2", "dtype", P + "layers.4.mlp.experts.1.up_proj.weight_scale_2", "I32"),
    ("one-input-scale", "fine", P + "layers.4.mlp.experts.1.up_proj.input_scale", [1]),
    ("one-scale-2", "fine", P + "layers.4.mlp.experts.1.up_proj.weight_scale_2", [1]),
]
DIFFERS = [  # the up projection against its own gate, a gate against the first expert's, a down against its set's
    ("other-up-scale", P + "layers.0.mlp.up_proj.input_scale"),
    ("other-gate-scale", P + "layers.3.mlp.experts.1.gate_proj.input_scale"),
    ("other-down-scale", P + "layers.4.mlp.experts.2.down_proj.input_scale"),
]


def edit_header(d, tensor, change):
    """Applies `change` to the entry of `tensor` in its shard's header; the payloads stay where they were."""
    shard = os.path.join(d, json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"][tensor])
    raw = open(shard, "rb").read()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    change(header[tensor])
    text = json.dumps(header).encode().ljust(n)
    with open(shard, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + raw[8 + n:])


def shorten(d, tensor):
    """Ends `tensor`'s payload one element early; the file and every other tensor stay."""
    def change(entry):
        begin, end = entry["data_offsets"]
        entry["data_offsets"] = [begin, end - (end - begin) // int(np.prod(entry["shape"]))]

    edit_header(d, tensor, change)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = sys.argv[1]
    config = json.load(open(os.path.join(HERE, "config.json")))
    c = config["text_config"]
    c.update(SIZES)
    c["layer_types"] = synth_ckpt.TYPES
    c["mlp_layer_types"] = ["dense"] * 3 + ["sparse"] * 2
    c["indexer_types"] = ["full"] * 5
    good = synth_ckpt.build(c, np.random.default_rng(2026122212))
    for name in ("good", "drafts"):
        synth_ckpt.write(os.path.join(out, name), good, config)
    synth_ckpt.write_mtp(os.path.join(out, "drafts"), c, np.random.default_rng(2026122300))
    packed = {}
    for name, bits in good.items():
        if bits.dtype == np.uint16 and bits.ndim == 2:
            q, s = w8_pack.pack((bits.astype(np.uint32) << 16).view(np.float32))
            packed[name + ".q"], packed[name + ".s"] = q.view(np.uint8), s
    g53bin.write(os.path.join(out, "w8.g53"), packed)
    lines = []
    for case, tensor, row, col, bits in NONFINITE:
        bad = good[tensor].copy()
        bad[row, col] = bits
        synth_ckpt.write(os.path.join(out, case), {**good, tensor: bad}, config)
        lines.append(f"{case} nonfinite {tensor}")
    for case, tensor in SHORT:
        synth_ckpt.write(os.path.join(out, case), good, config)
        shorten(os.path.join(out, case), tensor)
        lines.append(f"{case} short {tensor}")
    for case, kind, tensor, value in SCALARS:
        field = {"dtype" if kind == "dtype" else "shape": value}
        synth_ckpt.write(os.path.join(out, case), good, config)
        edit_header(os.path.join(out, case), tensor, lambda entry, field=field: entry.update(field))
        lines.append(f"{case} {kind} {tensor}")
    for case, tensor in DIFFERS:
        synth_ckpt.write(os.path.join(out, case), {**good, tensor: np.float32(good[tensor] * 2)}, config)
        lines.append(f"{case} differs {tensor}")
    with open(os.path.join(out, "cases.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(good)} tensors, {len(packed) // 2} matrices, {len(lines)} damaged copies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
