#!/usr/bin/env python3
"""ref_real.py on a synthetic checkpoint with the real tensor names and dtypes at tiny sizes (no weights needed).

Checks: the reader finds every tensor the reference asks for (names, dtypes, shapes as the checkpoint has them);
a run split into two stages (layers 0-1, then 2-4 from the first stage's streams) equals one run of 0-4 bit for
bit; the MoE layer's chosen experts equal ref_layers.router on the same input; the head's logits have the
vocabulary's shape. Run: python3 tests/glm53/test_ref_real.py
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import g53bin  # noqa: E402
import nvfp4  # noqa: E402
from ref_layers import router  # noqa: E402
from ref_real import nvfp4_product  # noqa: E402

P = "model.language_model."
D, H, KD, E, TOPK, NL = 64, 4, 16, 8, 2, 5
TYPES = ["linear_attention"] * 3 + ["deepseek_sparse_attention", "linear_attention"]


def bf(a):
    return g53bin.bf16_bits(a)


def build(rng):
    t = {}
    r = lambda *s, sc=0.1: rng.standard_normal(s).astype(np.float32) * sc  # noqa: E731
    t[P + "embed_tokens.weight"] = bf(r(50, D, sc=1.0))
    t[P + "norm.weight"] = bf(1 + r(D))
    t["lm_head.weight"] = bf(r(50, D))

    def nv(name, n, k):
        p, s, s2 = nvfp4.quant_weight(r(n, k))
        t[name + ".weight"], t[name + ".weight_scale"] = p, s
        t[name + ".weight_scale_2"] = np.array(s2, dtype=np.float32)
        t[name + ".input_scale"] = np.array(0.02, dtype=np.float32)

    for L in range(NL):
        p = f"{P}layers.{L}."
        for w in ("attn", "ffn"):
            t[p + f"hc_{w}_fn"] = bf(r(24, 4 * D, sc=0.05))
            t[p + f"hc_{w}_base"] = r(24, sc=0.5)
            t[p + f"hc_{w}_scale"] = np.array([0.7, 0.9, 1.3], dtype=np.float32)
        t[p + "input_layernorm.weight"] = bf(1 + r(D))
        t[p + "post_attention_layernorm.weight"] = bf(1 + r(D))
        a = p + "self_attn."
        if TYPES[L] == "linear_attention":
            for n in ("q", "k", "v"):
                t[a + f"{n}_proj.weight"] = bf(r(H * KD, D))
                t[a + f"{n}_conv1d.weight"] = r(H * KD, 1, 4, sc=0.5)
            t[a + "f_a_proj.weight"], t[a + "f_b_proj.weight"] = bf(r(KD, D)), bf(r(H * KD, KD))
            t[a + "g_a_proj.weight"], t[a + "g_b_proj.weight"] = bf(r(KD, D)), bf(r(H * KD, KD))
            t[a + "dt_bias"], t[a + "A_log"] = r(H * KD, sc=1.0), r(H, sc=0.3)
            t[a + "b_proj.weight"], t[a + "o_norm.weight"] = bf(r(H, D)), bf(1 + r(KD))
            t[a + "o_proj.weight"] = bf(r(D, H * KD))
        else:
            t[a + "q_a_proj.weight"], t[a + "q_a_layernorm.weight"] = bf(r(24, D)), bf(1 + r(24))
            t[a + "q_b_proj.weight"] = bf(r(H * 16, 24))
            t[a + "kv_a_proj_with_mqa.weight"], t[a + "kv_a_layernorm.weight"] = bf(r(32, D)), bf(1 + r(32))
            t[a + "kv_b_proj.weight"] = bf(r(H * 32, 32))
            t[a + "o_proj.weight"] = bf(r(D, H * 16))
        m = p + "mlp."
        if L < 3:
            for n in ("gate", "up"):
                nv(m + f"{n}_proj", 48, D)
            nv(m + "down_proj", D, 48)
        else:
            t[m + "gate.weight"], t[m + "gate.e_score_correction_bias"] = bf(r(E, D)), r(E, sc=0.01)
            for e in range(E):
                for n in ("gate", "up"):
                    nv(m + f"experts.{e}.{n}_proj", 32, D)
                nv(m + f"experts.{e}.down_proj", D, 32)
            for n, s in (("gate", (32, D)), ("up", (32, D)), ("down", (D, 32))):
                t[m + f"shared_experts.{n}_proj.weight"] = bf(r(*s))
    return t


def write_ckpt(d, tensors):
    """Two shards, tensors alternating, with an index, as the real checkpoint is laid out."""
    code = {np.dtype(np.uint16): "BF16", np.dtype(np.float32): "F32", np.dtype(np.uint8): "U8"}
    shards, where = [{}, {}], {}
    for i, (k, v) in enumerate(sorted(tensors.items())):
        shards[i % 2][k] = v
    for s, ts in enumerate(shards):
        name = f"model-{s + 1:05d}-of-00002.safetensors"
        hdr, blobs, off = {}, [], 0
        for k, v in ts.items():
            v = np.ascontiguousarray(v)
            dt = "F8_E4M3" if k.endswith(".weight_scale") else code[v.dtype]
            hdr[k] = dict(dtype=dt, shape=list(v.shape), data_offsets=[off, off + v.nbytes])
            blobs.append(v.tobytes())
            off += v.nbytes
            where[k] = name
        h = json.dumps(hdr).encode()
        with open(os.path.join(d, name), "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    json.dump(dict(metadata={}, weight_map=where), open(os.path.join(d, "model.safetensors.index.json"), "w"))
    cfg = dict(layer_types=TYPES, linear_num_heads=H, num_attention_heads=H, qk_nope_head_dim=16, v_head_dim=16,
               first_k_dense_replace=3, num_experts_per_tok=TOPK, num_hidden_layers=NL)
    json.dump(dict(text_config=cfg), open(os.path.join(d, "config.json"), "w"))


def run(*args):
    subprocess.run([sys.executable, os.path.join(HERE, "ref_real.py"), *args], check=True, stdout=subprocess.DEVNULL)


def product_form():
    """The NVFP4 product rounds where the kernels' epilogue rounds: F32 accumulator, F32 alpha, then BF16.

    Three 16-blocks give a unit sum of 1028 + 2^-16 (block scales 16x4, 1x1, 2^-9 x 2^-7), alpha 2^-10: the exact
    value 1 + 2^-8 + 2^-26 lies 1/8 F32 ulp above a BF16 midpoint. The accumulator holds 1028 (2^-16 is below its
    half ulp), the midpoint ties to even: 1.0. Rounding the exact value once would give 1.0078125.
    """
    xu = np.zeros((1, 48)); wu = np.zeros((1, 48))
    xu[0, 0], wu[0, 0] = 4 * 16.0, 4 * 4.0
    xu[0, 16], wu[0, 16] = 1.0, 4.0
    xu[0, 32], wu[0, 32] = 2.0 ** -9, 2.0 ** -7
    got = float(nvfp4_product(xu, wu, np.float32(2.0 ** -10))[0, 0])
    return [] if got == 1.0 else [f"NVFP4 product form: {got} (the epilogue form gives 1.0)"]


def main() -> int:
    rng = np.random.default_rng(20261218)
    tensors = build(rng)
    with tempfile.TemporaryDirectory() as d:
        ck = os.path.join(d, "ck")
        os.makedirs(ck)
        write_ckpt(ck, tensors)
        toks = "3,17,0,49,8,8,21"
        run(ck, os.path.join(d, "one"), "--tokens", toks, "--layers", f"0-{NL - 1}")
        run(ck, os.path.join(d, "s0"), "--tokens", toks, "--layers", "0-1")
        run(ck, os.path.join(d, "s1"), "--tokens", toks, "--layers", f"2-{NL - 1}",
            "--streams-in", os.path.join(d, "s0", "layer_1.g53"))
        fails = product_form()
        for L in range(2, NL):
            a = g53bin.read(os.path.join(d, "one", f"layer_{L}.g53"))["streams"]
            b = g53bin.read(os.path.join(d, "s1", f"layer_{L}.g53"))["streams"]
            if not np.array_equal(a, b):
                fails.append(f"layer {L}: split run differs")
        moe = g53bin.read(os.path.join(d, "one", "layer_3.g53"))
        p = f"{P}layers.3.mlp."
        gw = (tensors[p + "gate.weight"].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        idx, _ = router(moe["mlp_in"].astype(np.float64), gw, tensors[p + "gate.e_score_correction_bias"].astype(np.float64), TOPK)
        if not np.array_equal(idx, moe["experts"]):
            fails.append("layer 3: experts differ from ref_layers.router")
        # The 8-bit embedding: every element within half its row's scale of the stored one, rounded once more to BF16.
        e8 = g53bin.read(os.path.join(d, "one", "embed_w8.g53"))["streams"].astype(np.float64)
        e = g53bin.read(os.path.join(d, "one", "embed.g53"))["streams"].astype(np.float64)
        peak = np.abs(e).max(axis=2, keepdims=True)
        if not (np.abs(e8 - e) <= peak / 254 * (1 + 1e-6) + np.abs(e8) / 256).all() or np.array_equal(e8, e):
            fails.append("embed_w8: not the embedding at 8 bits")
        head = g53bin.read(os.path.join(d, "one", "head.g53"))
        if head["logits"].shape != (7, 50) or not np.isfinite(head["logits"]).all():
            fails.append("head: logits shape or values wrong")
        st = g53bin.read(os.path.join(d, "one", f"layer_{NL - 1}.g53"))["streams"]
        if not np.isfinite(st).all() or np.abs(st).max() == 0:
            fails.append("streams not finite or all zero")
    for f in fails:
        print("FAIL:", f)
    print("ok" if not fails else "FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
