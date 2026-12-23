#!/usr/bin/env python3
"""The full-size reference on the real checkpoint (ladder rung c): one stage's layers on a short prompt, on the CPU.

    ref_real.py CKPT_DIR OUT_DIR --tokens 151331,151333,... [--layers 0-23] [--streams-in FILE]

Runs ref_layers.py's math at the model's real sizes on the checkpoint's own tensors and writes, per layer L,
OUT_DIR/layer_L.g53 with the streams after the layer ([T][4][4096] BF16) and the two sub-blocks' outputs (`attn`,
`mlp`, [T][4096] BF16), the attention sub-block's input (`attn_in`) and, for MoE layers, the chosen experts and
weights. The GPU stage (rung c) is compared with these files layer by layer: the first layer that differs beyond
the BF16 one-ulp rule is where to look. Stage 0 starts from the embedding; a later stage takes `--streams-in`
(a layer file of the previous stage).

NVFP4 linears (the dense MLPs of layers 0-2 and the routed experts) are computed in the form of the serving
kernels on the boxes' GPU class (a CUTLASS block-scaled GEMM: F32 accumulator, alpha applied once in an F32 epilogue,
BF16 out; docs/glm53-advisor-seq.md section 7): activations through the W4A4 quantizer (nvfp4.quant_act) with each
projection's static input_scale; the sum of (E2M1 code x E4M3 block scale) products in float64, rounded to F32; times
alpha = F32(input_scale * weight_scale_2) in F32; then BF16. The accumulator's own summation order is not modelled.
Everything else is BF16 as the model code rounds it (ref_layers.py).
Needs numpy only; reads the shards with memmap, so the stage's weights are never all in memory at once.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import g53bin  # noqa: E402
import nvfp4  # noqa: E402
import w8_pack  # noqa: E402
from ref_layers import bf16, clamped_swiglu, combine, f32, kda_layer, mhc_post, mhc_pre, mla_layer, rmsnorm, router, sigmoid, silu  # noqa: E402

P = "model.language_model."


class Weights:
    """Tensors of a safetensors checkpoint by name, memory-mapped."""

    def __init__(self, d):
        self.dir = d
        self.where = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.headers = {}

    def _header(self, shard):
        if shard not in self.headers:
            with open(os.path.join(self.dir, shard), "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                self.headers[shard] = (json.loads(f.read(n)), 8 + n)
        return self.headers[shard]

    def raw(self, name):
        shard = self.where[name]
        hdr, base = self._header(shard)
        meta = hdr[name]
        lo, hi = meta["data_offsets"]
        dt = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "F8_E4M3": np.uint8}[meta["dtype"]]
        a = np.memmap(os.path.join(self.dir, shard), dtype=dt, mode="r", offset=base + lo,
                      shape=tuple(meta["shape"]) if meta["shape"] else (1,))
        return a, meta["dtype"]

    def f(self, name):
        """The tensor as float64 (BF16 widened exactly)."""
        a, dt = self.raw(name)
        if dt == "BF16":
            return (np.asarray(a).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return np.asarray(a).astype(np.float64)

    def scalar(self, name):
        return np.float32(np.asarray(self.raw(name)[0])[0])

    def nvfp4(self, prefix):
        """(weight units [N, K] = E2M1 code x E4M3 block scale, exact in F64; input_scale; alpha) of an NVFP4 linear."""
        u = nvfp4.E2M1[nvfp4.unpack(np.asarray(self.raw(prefix + ".weight")[0]))].astype(np.float64)
        s = nvfp4.E4M3[np.asarray(self.raw(prefix + ".weight_scale")[0], dtype=np.uint8)].astype(np.float64)
        isc = self.scalar(prefix + ".input_scale")
        return u * np.repeat(s, 16, axis=-1), isc, np.float32(isc * self.scalar(prefix + ".weight_scale_2"))


def nvfp4_mm(x, w):
    """BF16(F32(alpha) * F32(sum of activation units x weight units)): the kernels' epilogue, as fix_moe.nvfp4_linear."""
    wu, isc, alpha = w
    q, sc = nvfp4.quant_act(np.asarray(x, dtype=np.float32), isc)
    xu = nvfp4.E2M1[q].astype(np.float64) * np.repeat(nvfp4.E4M3[sc].astype(np.float64), 16, axis=-1)
    return nvfp4_product(xu, wu, alpha)


def nvfp4_product(xu, wu, alpha):
    """The epilogue: the float64 unit sum rounded to F32 (the accumulator), one F32 multiply by alpha, then BF16."""
    return bf16(np.float32(alpha) * (xu @ wu.T).astype(np.float32))


def block_norm(x, w):
    """The block RMSNorm: bf16(bf16(x * rsqrt(mean x^2 + eps)) * w) (statistics in F32)."""
    x32 = x.astype(np.float32)
    r = np.float32(1) / np.sqrt((x32 * x32).mean(-1, keepdims=True, dtype=np.float32) + np.float32(1e-5))
    return bf16(bf16(x32 * r) * w)


def swiglu_nvfp4(x, W, prefix, limit=10.0):
    """The clamped SwiGLU with NVFP4 gate/up/down and W4A4 activations."""
    g = np.minimum(nvfp4_mm(x, W.nvfp4(prefix + ".gate_proj")), limit)
    u = np.clip(nvfp4_mm(x, W.nvfp4(prefix + ".up_proj")), -limit, limit)
    return nvfp4_mm(bf16(bf16(silu(g)) * u), W.nvfp4(prefix + ".down_proj"))


def kda_weights(W, L):
    p = f"{P}layers.{L}.self_attn."
    return dict(q_proj=W.f(p + "q_proj.weight"), k_proj=W.f(p + "k_proj.weight"), v_proj=W.f(p + "v_proj.weight"),
                q_conv=W.f(p + "q_conv1d.weight")[:, 0, :], k_conv=W.f(p + "k_conv1d.weight")[:, 0, :],
                v_conv=W.f(p + "v_conv1d.weight")[:, 0, :], f_a=W.f(p + "f_a_proj.weight"),
                f_b=W.f(p + "f_b_proj.weight"), dt_bias=W.f(p + "dt_bias"), A_log=W.f(p + "A_log"),
                b_proj=W.f(p + "b_proj.weight"), g_a=W.f(p + "g_a_proj.weight"), g_b=W.f(p + "g_b_proj.weight"),
                o_norm=W.f(p + "o_norm.weight"), o_proj=W.f(p + "o_proj.weight"))


def mla_weights(W, L):
    p = f"{P}layers.{L}.self_attn."
    return dict(q_a=W.f(p + "q_a_proj.weight"), q_a_norm=W.f(p + "q_a_layernorm.weight"),
                q_b=W.f(p + "q_b_proj.weight"), kv_a=W.f(p + "kv_a_proj_with_mqa.weight"),
                kv_a_norm=W.f(p + "kv_a_layernorm.weight"), kv_b=W.f(p + "kv_b_proj.weight"),
                o_proj=W.f(p + "o_proj.weight"))


def moe(x, W, L, topk=8):
    p = f"{P}layers.{L}.mlp."
    idx, w = router(x, W.f(p + "gate.weight"), W.f(p + "gate.e_score_correction_bias"), topk)
    choice = np.sort(sigmoid(f32(x) @ f32(W.f(p + "gate.weight")).T) + W.f(p + "gate.e_score_correction_bias"), -1)
    gap = choice[:, -topk] - choice[:, -topk - 1]  # how far the 8th choice is from the 9th (a flip's distance)
    # Each chosen expert once, on all its tokens (row-wise identical to one token at a time), then combined as
    # upstream's index_add_ does (ref_layers.combine).
    rows = {e: swiglu_nvfp4(x, W, f"{p}experts.{e}") for e in sorted({int(e) for e in idx.ravel()})}
    out = combine(rows, idx, w)
    shared = clamped_swiglu(x, W.f(p + "shared_experts.gate_proj.weight"), W.f(p + "shared_experts.up_proj.weight"),
                            W.f(p + "shared_experts.down_proj.weight"))
    return bf16(bf16(out) + shared), idx, w, gap


def hc(W, L, which):
    p = f"{P}layers.{L}.hc_{which}_"
    return W.f(p + "fn"), W.f(p + "base"), W.f(p + "scale")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--layers", default="0-23")
    ap.add_argument("--streams-in")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.ckpt, "config.json")))
    cfg = cfg.get("text_config", cfg)
    first, last = (int(v) for v in a.layers.split("-"))
    toks = np.array([int(t) for t in a.tokens.split(",")], dtype=np.int32)
    W = Weights(a.ckpt)
    os.makedirs(a.out, exist_ok=True)
    if a.streams_in:
        x = g53bin.read(a.streams_in)["streams"].astype(np.float64)
    else:
        emb = W.raw(P + "embed_tokens.weight")[0]
        x = np.repeat((np.asarray(emb[toks]).astype(np.uint32) << 16).view(np.float32)[:, None, :], 4, 1)
        x = x.astype(np.float64)
        g53bin.write(os.path.join(a.out, "embed.g53"), dict(tokens=toks, streams=g53bin.Bf16(x)))
        # The same rows held at 8 bits, the reference of ragon-glm53-stage-check's w8 mode.
        rows8 = w8_pack.stored_bf16((np.asarray(emb[toks]).astype(np.uint32) << 16).view(np.float32))
        g53bin.write(os.path.join(a.out, "embed_w8.g53"),
                     dict(tokens=toks, streams=g53bin.Bf16(np.repeat(rows8[:, None, :], 4, 1))))
    types = cfg["layer_types"]
    for L in range(first, last + 1):
        t0 = time.time()
        p = f"{P}layers.{L}."
        post, comb, col = mhc_pre(x, *hc(W, L, "attn"))
        h = block_norm(col, W.f(p + "input_layernorm.weight"))
        if types[L] == "linear_attention":
            y, _ = kda_layer(h, kda_weights(W, L), cfg["linear_num_heads"])
        else:
            y, _, _ = mla_layer(h, mla_weights(W, L), cfg["num_attention_heads"], cfg["qk_nope_head_dim"],
                                cfg["v_head_dim"])
        x = mhc_post(y, post, comb, x)
        post, comb, col = mhc_pre(x, *hc(W, L, "ffn"))
        h2 = block_norm(col, W.f(p + "post_attention_layernorm.weight"))
        extra = {}
        if L < cfg["first_k_dense_replace"]:
            m = swiglu_nvfp4(h2, W, p + "mlp")
        else:
            m, idx, w, gap = moe(h2, W, L, cfg["num_experts_per_tok"])
            extra = dict(experts=idx.astype(np.int32), expert_w=w.astype(np.float32), router_gap=gap.astype(np.float32))
        x = mhc_post(m, post, comb, x)
        g53bin.write(os.path.join(a.out, f"layer_{L}.g53"),
                     dict(tokens=toks, attn_in=g53bin.Bf16(h), attn=g53bin.Bf16(y), mlp_in=g53bin.Bf16(h2),
                          mlp=g53bin.Bf16(m), streams=g53bin.Bf16(x), **extra))
        print(f"layer {L} ({types[L]}): {time.time() - t0:.1f} s, |streams| max {np.abs(x).max():.3g}", flush=True)
    if last == cfg["num_hidden_layers"] - 1:
        hm = bf16(x.astype(np.float32).sum(1) / 4)
        hn = block_norm(hm, W.f(P + "norm.weight"))
        logits = (hn @ W.f("lm_head.weight").T).astype(np.float32)
        g53bin.write(os.path.join(a.out, "head.g53"), dict(tokens=toks, normed=g53bin.Bf16(hn), logits=logits,
                                                          argmax=logits.argmax(-1).astype(np.int32)))
        print("head: argmax", logits.argmax(-1).tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
