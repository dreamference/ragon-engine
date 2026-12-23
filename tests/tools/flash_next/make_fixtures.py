#!/usr/bin/env python3
"""Writes the reference values of Qwen3.8-Flash-Next's DeltaNet block that tests/flash_next_tests.cpp and
tests/metal_flash_next_tests.mm compare with, computed by the published model code (transformers 5.27.1, float32).

    make_fixtures.py tiny OUT.safetensors          a small seeded block: weights, four different streams, results
    make_fixtures.py layer0 CHECKPOINT OUT.safetensors   layer 0 of the checkpoint (only its own tensors are read)

The MXFP8 projections are this file's MxLinear: the checkpoint's E4M3 bytes times one power of two per 32 inputs, on
activations rounded to the same format, which is what the format's servers compute. Everything else is the published
code: the gated residual, the DeltaNet with its cache, the n-gram ids."""
import json
import struct
import sys

import torch
import transformers
from safetensors.torch import save_file
from torch import nn
from transformers import DynamicCache
from transformers.models.qwen4_exp import modeling_qwen4_exp as published
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

PREFIX = "model.language_model.layers.0."
PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")


def round_mxfp8(x):
    """x at MXFP8 precision: per 32 values the smallest power of two that keeps them within E4M3's 448."""
    b = x.float().unflatten(-1, (-1, 32))
    top = b.abs().amax(-1, keepdim=True)
    m, e = torch.frexp(top)  # top = m 2^e, m in [0.5, 1); 448 = 0.875 * 2^9
    scale = torch.where(top > 0, torch.exp2((e - 9 + (m > 0.875).int()).float()), torch.ones_like(top))
    return ((b / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2).to(x.dtype)


class MxLinear(nn.Module):
    def __init__(self, weight, scale):
        super().__init__()
        w = weight.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
        self.weight = nn.Parameter((w * torch.exp2(scale.float() - 127).unsqueeze(-1)).flatten(-2))

    def forward(self, x):
        return nn.functional.linear(round_mxfp8(x).float(), self.weight).to(x.dtype)


class Block:
    """Layer 0 up to its DeltaNet residual update. t: the block's tensors by their name after `layers.0.`"""

    def __init__(self, config, t, dtype=torch.float32):
        self.config, self.cache = config, DynamicCache(config=config)
        with torch.device("meta"):
            self.residual = published.Qwen4ExpTextGatedResidual(config)
            self.delta = published.Qwen4ExpTextGatedDeltaNet(config, 0)
        part = lambda name: {k.removeprefix(name): v for k, v in t.items() if k.startswith(name)}
        r, d = part("attn_hyper_connection."), part("linear_attn.")
        for p in PROJECTIONS:
            setattr(self.delta, p, MxLinear(d.pop(p + ".weight"), d.pop(p + ".weight_scale")))
        self.residual.load_state_dict({k: v.to(dtype) for k, v in r.items()}, assign=True)
        missing = self.delta.load_state_dict({k: v.to(dtype) for k, v in d.items()}, strict=False, assign=True)
        assert not missing.unexpected_keys and all(k.split(".")[0] in PROJECTIONS for k in missing.missing_keys)

    @torch.no_grad()
    def __call__(self, streams):  # [T, 4 D] -> mixed input, injection weights, DeltaNet output, streams after it
        mixed, kept, inject = self.residual(streams[None])
        y = self.delta(mixed, cache=self.cache)
        out = kept + (y.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
        return mixed[0], inject[0], y[0], out[0]


def run(block, streams, chunks):
    parts, at = [], 0
    for n in chunks:
        parts.append(block(streams[at : at + n]))
        at += n
    assert at == len(streams)
    return [torch.cat(p) for p in zip(*parts)]


def table_ids(tokens, chunks, vocab=248320):
    """The published n-gram ids [T, 16] of the checkpoint's table, with the token history carried across chunks."""
    config = Qwen4ExpTextConfig(vocab_size=vocab, eos_token_id=248044, ngram_vocab_size_base=20000000, ple_embed_dim=2560,
                                layer_types=["linear_attention"] * 2, num_hidden_layers=2, ple_layer_ids=[2])

    class Ids(nn.Module):  # stands for the 320,001,536-row table: gives back the row numbers
        def __init__(self, rows, width):
            super().__init__()
            self.rows, self.width, self.weight = rows, width, torch.zeros(1)

        def forward(self, ids):
            return ids.unsqueeze(-1)

    real = published.nn.Embedding
    published.nn.Embedding = Ids
    try:
        ngram = published.Qwen4ExpTextNGramEmbedding(config, 2560, 1, 0)
    finally:
        published.nn.Embedding = real
    assert (ngram.ngram_embedding.rows, ngram.ngram_embedding.width) == (320001536, 160)
    cache, out, at = DynamicCache(config=config), [], 0
    for n in chunks:
        out.append(ngram(tokens[None, at : at + n], cache)[0])
        at += n
    return torch.cat(out), ngram.layer_multipliers, ngram.ngram_heads_vocab_sizes


def tiny(out):
    g = torch.Generator().manual_seed(211)
    normal = lambda std, *s: torch.randn(*s, generator=g) * std
    uniform = lambda a, b, *s: torch.rand(*s, generator=g) * (b - a) + a
    D, R, HK, HV, DK, DV = 64, 16, 2, 6, 128, 32
    C = 2 * HK * DK + HV * DV
    config = Qwen4ExpTextConfig(
        hidden_size=D, hc_count=4, hc_lowrank=R, linear_num_key_heads=HK, linear_num_value_heads=HV, linear_key_head_dim=DK,
        linear_value_head_dim=DV, linear_conv_kernel_dim=4, output_gate_type="sigmoid", rms_norm_eps=1e-6,
        layer_types=["linear_attention"], num_hidden_layers=1, ple_layer_ids=[])
    t = {}
    a, d = "attn_hyper_connection.", "linear_attn."
    t[a + "hc_norm.weight"] = normal(0.5, 4 * D)
    t[a + "input_mix_weight_down.weight"] = normal(0.3, R, 4 * D).bfloat16()
    t[a + "input_mix_weight_up.weight"] = normal(0.6, 4 * D, R).bfloat16()
    t[a + "block_inject_weight.weight"] = normal(0.2, 4, 4 * D).bfloat16()
    for p, n, k in (("in_proj_qkv", C, D), ("in_proj_z", HV * DV, D), ("in_proj_a", HV, D), ("in_proj_b", HV, D), ("out_proj", D, HV * DV)):
        code = torch.randint(0, 254, (n, k), generator=g)  # every E4M3 byte but the two NaNs (0x7F, 0xFF)
        t[d + p + ".weight"] = (code + (code >= 127)).to(torch.uint8)
        t[d + p + ".weight_scale"] = torch.randint(113, 120, (n, k // 32), generator=g).to(torch.uint8)
    t[d + "conv1d.weight"] = (normal(0.2, C, 1, 4) + torch.tensor([0, 0, 0, 0.5])).bfloat16()
    t[d + "A_log"] = uniform(-3.6, 5.1, HV).bfloat16()  # the checkpoint's own ranges in layer 0
    t[d + "dt_bias"] = uniform(-8.0, 2.6, HV).bfloat16()
    t[d + "norm.weight"] = uniform(0.8, 1.1, DV).bfloat16()
    chunks = [7, 1, 3, 1]
    streams = normal(1.0, 12, 4, D) * torch.tensor([1.0, 3.0, 0.4, 7.0])[None, :, None]  # four different streams
    streams = streams.flatten(-2)
    block = Block(config, t)
    mixed, inject, y, after = run(block, streams, chunks)
    f = {PREFIX + k: (v.view(torch.float8_e4m3fn) if k.endswith("proj.weight") or "_proj_" in k and k.endswith(".weight") else v) for k, v in t.items()}
    f |= {"in.streams": streams, "out.mixed": mixed, "out.inject": inject, "out.delta": y, "out.streams": after,
          "out.state": block.cache.get_recurrent_state(0, state_idx=0)[0].transpose(-1, -2).flatten(0, 1).contiguous(),
          "out.conv_state": block.cache.get_conv_state(0, state_idx=0)[0].T.contiguous()}
    # Activation rounding: magnitudes over 24 octaves, a zero block, a block whose largest value is 448 * 2^-9, ties.
    x = normal(1.0, 8, 64) * torch.exp2(torch.randint(-14, 10, (8, 2), generator=g).float()).repeat_interleave(32, -1)
    x[0, :32] = 0
    x[1, :32] = torch.linspace(-0.875, 0.875, 32)
    x[2, :32] = torch.arange(32) + 224.0  # steps of 16 between 128 and 256, 32 above: ties go to even
    x[3, :32] = torch.arange(32) * 2.0**-10  # just above 448: the shared exponent goes up, and the smallest step with it
    x[3, 0] = 480.0
    # Small shared scales (down to 2^-134, itself no normal float) with values that are normal floats, and zeros' signs.
    sign = torch.tensor([1.0, -1.0]).repeat(16)
    small = [torch.full((32,), 2.0**-110), sign * torch.linspace(1, 1.99, 32) * 2.0**-109,
             sign * 1.3 * torch.exp2(-109.0 - torch.arange(32) // 2), sign * torch.linspace(1, 1.99, 32) * 2.0**-117,
             sign * 2.0**-126, sign * torch.linspace(1, 1.99, 32) * 2.0**-126,
             sign * 0.0, torch.cat([torch.ones(1), sign[1:] * 2.0**-30])]
    x = torch.cat([x, torch.cat(small).view(4, 64)])
    f |= {"round.x": x, "round.y": round_mxfp8(x)}
    tokens = torch.randint(0, 248320, (40,), generator=g)
    tokens[[9, 20, 21, 33]] = 248044  # end-of-text: no n-gram reaches back over it
    ids, mult, sizes = table_ids(tokens, [1, 12, 1, 1, 6, 1, 18])
    f |= {"ngram.tokens": tokens, "ngram.rows": ids.contiguous(), "ngram.multipliers": mult.clone(), "ngram.sizes": sizes.clone()}
    save(f, out)


def layer0(directory, out):
    index = json.load(open(directory + "/model.safetensors.index.json"))["weight_map"]
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F8_E4M3": torch.uint8, "I64": torch.int64}

    def tensor(name, rows=None):
        with open(f"{directory}/{index[name]}", "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            info = json.loads(h.read(n))[name]
            a, b = info["data_offsets"]
            if rows is None:
                h.seek(8 + n + a)
                return torch.frombuffer(bytearray(h.read(b - a)), dtype=dtypes[info["dtype"]]).view(info["shape"])
            size, got = (b - a) // info["shape"][0], bytearray()
            for r in rows:
                h.seek(8 + n + a + r * size)
                got += h.read(size)
            return torch.frombuffer(got, dtype=dtypes[info["dtype"]]).view(len(rows), -1)

    config = Qwen4ExpTextConfig(
        hidden_size=2560, hc_count=4, hc_lowrank=320, linear_num_key_heads=16, linear_num_value_heads=48, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4, output_gate_type="sigmoid", rms_norm_eps=1e-6,
        layer_types=["linear_attention"], num_hidden_layers=1, ple_layer_ids=[])
    t = {k[len(PREFIX):]: tensor(k) for k in index if k.startswith((PREFIX + "linear_attn.", PREFIX + "attn_hyper_connection."))}
    tokens = [(i * 7919 + 13) % 248000 for i in range(600)]
    chunks = [512, 85, 1, 1, 1]  # a full chunk, a short one, three decode steps
    embedded = tensor("model.language_model.embed_tokens.weight", tokens)
    kept = [0, 1, 2, 3, 63, 64, 511, 512, 596, 597, 598, 599]
    result = {}
    for dtype in (torch.float32, torch.bfloat16):
        streams = embedded.to(dtype).repeat(1, 4)
        block = Block(config, t, dtype)
        _, inject, y, after = run(block, streams, chunks)
        again = streams + (y[:, None] * inject[..., None]).flatten(-2)
        assert torch.equal(again, after)  # so y and the injection weights stand for all four streams
        result[dtype] = inject, y, after.float()
    full, half = result[torch.float32], result[torch.bfloat16]
    gap = (full[2] - half[2]).unflatten(-1, (4, -1))
    size = full[2].unflatten(-1, (4, -1)).pow(2).mean(-1).sqrt()
    print("streams, the published code in bfloat16 against float32: worst value / row rms %.3e, worst rms / row rms %.3e"
          % ((gap.abs().amax(-1) / size).max(), (gap.pow(2).mean(-1).sqrt() / size).max()))
    print("DeltaNet output rms %.4f, streams rms %.4f, injection weights %.3f .. %.3f"
          % (full[1].pow(2).mean().sqrt(), full[2].pow(2).mean().sqrt(), full[0].min(), full[0].max()))
    save({"tokens": torch.tensor(tokens), "chunks": torch.tensor(chunks), "rows": torch.tensor(kept),
          "inject": full[0][kept].contiguous(), "delta": full[1][kept].contiguous()}, out)
    want = tensor("model.language_model.layers.1.ple.ple_embedding.layer_multipliers")
    assert torch.equal(want, table_ids(torch.tensor(tokens[:4]), [4])[1]), "the checkpoint's n-gram multipliers"


def save(tensors, out):
    import hashlib

    source = hashlib.sha256(open(published.__file__, "rb").read()).hexdigest()
    save_file(tensors, out, metadata={"transformers": transformers.__version__, "model_code_sha256": source})
    print(out, len(tensors), "tensors")


if __name__ == "__main__":
    if sys.argv[1] == "tiny":
        tiny(sys.argv[2])
    else:
        layer0(sys.argv[2], sys.argv[3])
