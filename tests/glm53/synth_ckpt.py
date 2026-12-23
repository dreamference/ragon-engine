#!/usr/bin/env python3
"""A synthetic GLM-5.3-Flash checkpoint the engine's kernels can run: the real tensor names, dtypes and sizes (the
kernels are built for this model's shapes: hidden 4096, 288 experts of width 2048, dense width 12288) with 5 layers
(KDA + dense MLP x3, DSA + MoE, KDA + MoE) and a 1,000-token vocabulary, about 10 GB, so rung c's whole path
(ref_real.py's references, ragon-glm53-stage-check on a GPU) and the two-stage tools run before the real weights
are on a box.

Usage: synth_ckpt.py TEMPLATE_CONFIG OUT_DIR [--mtp] [--small]
  TEMPLATE_CONFIG: the published config.json (its text_config is kept and the sizes below replace its own).
  --mtp: also the draft layer (layer 5, as layer 45 is the real one's: DSA + MoE with BF16 experts, eh_proj, the
  norms), in a third shard written tensor by tensor (its experts are 14.5 GB of BF16), for --draft.
  --small: one layer (KDA + MoE), and every expert of a layer the first one's bytes: 0.8 GB on disk with --mtp, what a
  CTest can write for itself. The draft layer needs that MoE before it: it takes its experts' input scales.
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

P = "model.language_model."
SIZES = dict(num_hidden_layers=5, vocab_size=1000, first_k_dense_replace=3)
# E4M3 block-scale codes of 0.5 .. 1.875 (exponent fields 6 and 7): the random weights' block scales.
SCALE_CODES = np.array([(e << 3) | m for e in (6, 7) for m in range(8)], dtype=np.uint8)
FP4_RMS = 2.9  # root mean square of the 16 E2M1 values, which uniform random bytes draw equally
TYPES = ["linear_attention"] * 3 + ["deepseek_sparse_attention", "linear_attention"]


def build(c, rng, one_expert=False):
    D, H, KD = c["hidden_size"], c["linear_num_heads"], c["linear_head_dim"]
    AH, dn, Rq, R = c["num_attention_heads"], c["qk_nope_head_dim"], c["q_lora_rank"], c["kv_lora_rank"]
    IH, ID, KP = c["index_n_heads"], c["index_head_dim"], c["index_kpool"]
    E, I, Id = c["n_routed_experts"], c["moe_intermediate_size"], c["intermediate_size"]
    t = {}
    bf = g53bin.bf16_bits

    def r(*s, sc=None):  # a projection's weight: unit gain over its fan-in unless a scale is given
        return (rng.standard_normal(s) * (sc if sc is not None else 1 / np.sqrt(s[-1]))).astype(np.float32)

    def nv(name, n, k):
        # Random codes and block scales drawn directly (no float weight to quantize: 288 experts are 7.2 G values),
        # with scale2 chosen for unit gain over the fan-in, as r() gives the BF16 projections.
        t[name + ".weight"] = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
        t[name + ".weight_scale"] = SCALE_CODES[rng.integers(0, len(SCALE_CODES), size=(n, k // 16))]
        t[name + ".weight_scale_2"] = np.array(1 / (FP4_RMS * 1.2 * np.sqrt(k)), dtype=np.float32)
        # Calibrated as the real checkpoint's are (amax / (6 * 448)): normed inputs reach about 8, the down
        # projection's silu(g) * u about 64. One gate/up scale and one down scale per layer, as the checkpoint has.
        amax = 64.0 if name.endswith("down_proj") else 8.0
        t[name + ".input_scale"] = np.array(amax / (6 * 448), dtype=np.float32)

    t[P + "embed_tokens.weight"] = bf(r(c["vocab_size"], D, sc=1.0))
    t[P + "norm.weight"] = bf(1 + r(D, sc=0.1))
    t["lm_head.weight"] = bf(r(c["vocab_size"], D))
    for L in range(c["num_hidden_layers"]):
        p = f"{P}layers.{L}."
        for w in ("attn", "ffn"):
            t[p + f"hc_{w}_fn"] = bf(r(24, 4 * D, sc=0.02))
            t[p + f"hc_{w}_base"] = r(24, sc=0.5)
            t[p + f"hc_{w}_scale"] = np.array([0.7, 0.9, 1.3], dtype=np.float32)
        t[p + "input_layernorm.weight"] = bf(1 + r(D, sc=0.1))
        t[p + "post_attention_layernorm.weight"] = bf(1 + r(D, sc=0.1))
        a = p + "self_attn."
        if TYPES[L] == "linear_attention":
            for n in ("q", "k", "v"):
                t[a + f"{n}_proj.weight"] = bf(r(H * KD, D))
                t[a + f"{n}_conv1d.weight"] = r(H * KD, 1, 4, sc=0.5)
            t[a + "f_a_proj.weight"], t[a + "f_b_proj.weight"] = bf(r(KD, D)), bf(r(H * KD, KD))
            t[a + "g_a_proj.weight"], t[a + "g_b_proj.weight"] = bf(r(KD, D)), bf(r(H * KD, KD))
            t[a + "dt_bias"], t[a + "A_log"] = r(H * KD, sc=1.0), r(H, sc=0.3)
            t[a + "b_proj.weight"], t[a + "o_norm.weight"] = bf(r(H, D)), bf(1 + r(KD, sc=0.1))
            t[a + "o_proj.weight"] = bf(r(D, H * KD))
        else:
            t[a + "q_a_proj.weight"], t[a + "q_a_layernorm.weight"] = bf(r(Rq, D)), bf(1 + r(Rq, sc=0.1))
            t[a + "q_b_proj.weight"] = bf(r(AH * dn, Rq))
            t[a + "kv_a_proj_with_mqa.weight"], t[a + "kv_a_layernorm.weight"] = bf(r(R, D)), bf(1 + r(R, sc=0.1))
            t[a + "kv_b_proj.weight"] = bf(r(AH * 2 * dn, R))
            t[a + "o_proj.weight"] = bf(r(D, AH * dn))
            x = a + "indexer."
            t[x + "wq_b.weight"], t[x + "wk.weight"] = bf(r(IH * ID, Rq)), bf(r(ID, D))
            t[x + "k_norm.weight"], t[x + "k_norm.bias"] = bf(1 + r(ID, sc=0.1)), bf(r(ID, sc=0.1))
            t[x + "index_kpool_compress_gate"] = bf(r(ID, D))
            t[x + "index_kpool_compress_ape"] = bf(r(KP, ID, sc=0.1))
            t[x + "weights_proj.weight"] = bf(r(IH, D))
        m = p + "mlp."
        if L < c["first_k_dense_replace"]:
            for n in ("gate", "up"):
                nv(m + f"{n}_proj", Id, D)
            nv(m + "down_proj", D, Id)
        else:
            t[m + "gate.weight"], t[m + "gate.e_score_correction_bias"] = bf(r(E, D)), r(E, sc=0.01)
            for e in range(1 if one_expert else E):
                for n in ("gate", "up"):
                    nv(m + f"experts.{e}.{n}_proj", I, D)
                nv(m + f"experts.{e}.down_proj", D, I)
            if one_expert:
                first = {k: v for k, v in t.items() if k.startswith(m + "experts.0.")}
                t.update({k.replace("experts.0.", f"experts.{e}."): v for e in range(1, E) for k, v in first.items()})
            for n, s in (("gate", (I, D)), ("up", (I, D)), ("down", (D, I))):
                t[m + f"shared_experts.{n}_proj.weight"] = bf(r(*s))
    return t


def write(d, tensors, config):
    """Two shards, tensors alternating, with an index, as the real checkpoint is laid out."""
    os.makedirs(d, exist_ok=True)
    code = {np.dtype(np.uint16): "BF16", np.dtype(np.float32): "F32", np.dtype(np.uint8): "U8"}
    shards, where = [{}, {}], {}
    for i, (k, v) in enumerate(sorted(tensors.items())):
        shards[i % 2][k] = v
    for s, ts in enumerate(shards):
        name = f"model-{s + 1:05d}-of-00002.safetensors"
        hdr, off, at = {}, 0, {}
        for k, v in ts.items():
            where[k] = name
            if id(v) in at:  # one array under many names: its bytes once
                hdr[k] = hdr[at[id(v)]]
                continue
            at[id(v)] = k
            dt = "F8_E4M3" if k.endswith(".weight_scale") else code[v.dtype]
            hdr[k] = dict(dtype=dt, shape=list(v.shape), data_offsets=[off, off + v.nbytes])
            off += v.nbytes
        h = json.dumps(hdr).encode()
        with open(os.path.join(d, name), "wb") as f:  # tensor by tensor: no second copy of 9 GB in memory
            f.write(struct.pack("<Q", len(h)) + h)
            for v in {id(v): v for v in ts.values()}.values():
                np.ascontiguousarray(v).tofile(f)
    json.dump(dict(metadata={}, weight_map=where), open(os.path.join(d, "model.safetensors.index.json"), "w"))
    json.dump(config, open(os.path.join(d, "config.json"), "w"), indent=1)


def write_mtp(d, c, rng, one_expert=False):
    """Layer N, the draft layer, as a third shard listed in the index. Its experts are drawn and written one tensor
    at a time: holding 864 BF16 projections of 2048 x 4096 would need 14.5 GB more memory. With `one_expert` every
    expert's entries name the first one's bytes."""
    D, E, I = c["hidden_size"], c["n_routed_experts"], c["moe_intermediate_size"]
    N = c["num_hidden_layers"]
    p, bf = f"{P}layers.{N}.", g53bin.bf16_bits
    # The small tensors are layer 3's (DSA + MoE) under the draft layer's name, minus its hyper-connections and
    # its NVFP4 experts: build() over the first 4 layers with no routed experts draws them.
    keep = f"{P}layers.3."
    small = {p + k[len(keep):]: v for k, v in build(dict(c, num_hidden_layers=4, n_routed_experts=0), rng).items()
             if k.startswith(keep) and ".hc_" not in "." + k[len(keep):]}
    small[p + "mlp.gate.weight"] = bf((rng.standard_normal((E, D)) / np.sqrt(D)).astype(np.float32))
    small[p + "mlp.gate.e_score_correction_bias"] = (rng.standard_normal(E) * 0.01).astype(np.float32)
    for n in ("enorm", "hnorm", "shared_head.norm"):
        small[p + n + ".weight"] = bf(1 + (rng.standard_normal(D) * 0.1).astype(np.float32))
    small[p + "eh_proj.weight"] = bf((rng.standard_normal((D, 2 * D)) / np.sqrt(2 * D)).astype(np.float32))
    big = [(f"{p}mlp.experts.{e}.{n}_proj.weight", (D, I) if n == "down" else (I, D))
           for e in range(E) for n in ("gate", "up", "down")]
    name = "model-mtp.safetensors"
    hdr, off = {}, 0
    for k, v in small.items():
        hdr[k] = dict(dtype="BF16" if v.dtype == np.uint16 else "F32", shape=list(v.shape),
                      data_offsets=[off, off + v.nbytes])
        off += v.nbytes
    drawn = big[:3] if one_expert else big
    for k, s in drawn:
        hdr[k] = dict(dtype="BF16", shape=list(s), data_offsets=[off, off + 2 * s[0] * s[1]])
        off += 2 * s[0] * s[1]
    for i, (k, _) in enumerate(big[len(drawn):]):
        hdr[k] = hdr[big[i % 3][0]]
    h = json.dumps(hdr).encode()
    with open(os.path.join(d, name), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for v in small.values():
            np.ascontiguousarray(v).tofile(f)
        for _, s in drawn:
            bf(rng.standard_normal(s, dtype=np.float32) / np.float32(np.sqrt(s[1]))).tofile(f)
    ix = os.path.join(d, "model.safetensors.index.json")
    index = json.load(open(ix))
    index["weight_map"].update({k: name for k in hdr})
    json.dump(index, open(ix, "w"))


def main() -> int:
    mtp, small = "--mtp" in sys.argv[3:], "--small" in sys.argv[3:]
    if len(sys.argv) != 3 + mtp + small:
        print(__doc__)
        return 2
    config = json.load(open(sys.argv[1]))
    c = config["text_config"]
    c.update(SIZES)
    if small:
        c.update(num_hidden_layers=1, first_k_dense_replace=0)
    n = c["num_hidden_layers"]
    c["layer_types"] = TYPES[:n]
    c["mlp_layer_types"] = ["dense" if L < c["first_k_dense_replace"] else "sparse" for L in range(n)]
    c["indexer_types"] = ["full"] * n
    write(sys.argv[2], build(c, np.random.default_rng(2026121808), one_expert=small), config)
    if mtp:
        write_mtp(sys.argv[2], c, np.random.default_rng(2026122045), one_expert=small)
    return 0


if __name__ == "__main__":
    sys.exit(main())
