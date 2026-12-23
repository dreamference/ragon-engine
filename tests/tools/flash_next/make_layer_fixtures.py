#!/usr/bin/env python3
"""Writes the reference values of whole Qwen3.8-Flash-Next layers (table injection, sparse attention, mixture of
experts) that tests/flash_next_layer_tests.cpp and tests/metal_flash_next_layer_tests.mm compare with, computed by the
published model code (transformers 5.27.1, float32).

    make_layer_fixtures.py tiny OUT.safetensors
        two small seeded layers: a DeltaNet layer with the table injection, a sparse-attention layer with a budget of 32
        tokens; weights, the four streams after each layer, the experts and key groups chosen
    make_layer_fixtures.py range CHECKPOINT OUT.safetensors FIRST LAST [STREAMS_IN STREAMS_OUT]
        layers FIRST .. LAST - 1 of the checkpoint on 2,600 tokens (gather_table_rows.py first): the streams of six rows after some layers. With
        LAST = 48 also the final mixer's rows and the logits. STREAMS_*: every row's streams, to hand on to the next range

The packed projections are this directory's: MXFP8 as make_fixtures.py has it; the experts' NVFP4 matrices with their
inputs rounded to NVFP4 under the checkpoint's own input scale, which is what the format's servers compute. Everything
else is the published code."""
import json
import mmap
import struct
import sys

import torch
from make_fixtures import MxLinear, save
from safetensors.torch import load_file
from torch import nn
from transformers import DynamicCache
from transformers.models.qwen4_exp import modeling_qwen4_exp as published
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

ROOT = "model.language_model."
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
CHUNKS = [512] * 5 + [37, 1, 1, 1]
ROWS = [0, 511, 1300, 2049, 2596, 2599]


def unpack_nvfp4(codes, scales, scale):
    v = torch.stack((E2M1[(codes & 15).long()], E2M1[(codes >> 4).long()]), -1).flatten(-2)
    s = scales.view(torch.float8_e4m3fn).float() * scale
    return (v.unflatten(-1, (-1, 16)) * s.unsqueeze(-1)).flatten(-2)


def round_nvfp4(x, scale):
    """x at NVFP4 precision: 16 values share an E4M3 multiple of `scale` near a sixth of their largest."""
    b = x.unflatten(-1, (-1, 16))
    s = (b.abs().amax(-1, keepdim=True) / 6 / scale).clamp(max=448).to(torch.float8_e4m3fn).float() * scale
    a = (b / torch.where(s > 0, s, 1)).abs()
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    r = ((a / step).round() * step).clamp(max=6) * b.sign() * s
    return r.flatten(-2)


class Experts(nn.Module):
    """The published experts' forward on packed matrices, unpacked one expert at a time."""

    def __init__(self, get, count):
        super().__init__()
        self.get, self.count = get, count
        self.scales = [[float(get(f"{e}.{p}.input_scale")) for p in ("gate_proj", "up_proj", "down_proj")] for e in range(count)]

    def product(self, e, p, x, scale):
        n = f"{e}.{p}."
        w = unpack_nvfp4(self.get(n + "weight"), self.get(n + "weight_scale"), float(self.get(n + "weight_scale_2")))
        return nn.functional.linear(round_nvfp4(x, scale), w)

    def forward(self, x, index, weights):
        self.chosen = index
        out = torch.zeros_like(x)
        for e in index.unique().tolist():
            token, slot = torch.where(index == e)
            a, b, c = self.scales[e]
            y = nn.functional.silu(self.product(e, "gate_proj", x[token], a)) * self.product(e, "up_proj", x[token], b)
            out.index_add_(0, token, self.product(e, "down_proj", y, c) * weights[token, slot, None])
        return out


class Table(nn.Module):
    """Stands for the n-gram table's lookup: the rows of the tokens asked, in order."""

    def __init__(self, rows):
        super().__init__()
        self.rows, self.at = rows, 0

    def forward(self, ids, cache, **kwargs):
        self.at += ids.shape[1]
        return self.rows[None, self.at - ids.shape[1] : self.at]


def build(config, get, first, last, table):
    """The published text model with layers first .. last - 1 of `get`'s tensors and nothing before or after them."""
    with torch.device("meta"):
        model = published.Qwen4ExpTextModel(config)
    model.rotary_emb = published.Qwen4ExpTextRotaryEmbedding(config)
    model.embed_tokens = nn.Identity()
    if last < config.num_hidden_layers or not get(ROOT + "hyper_connection_mixer.hc_norm.weight", True):
        model.hyper_connection_mixer = nn.Identity()
    for i in range(config.num_hidden_layers):
        if not first <= i < last:
            model.layers[i] = Skip()
            continue
        layer, name = model.layers[i], f"{ROOT}layers.{i}."
        if layer.ple is not None:
            layer.ple.ple_embedding = Table(table)
        layer.mlp.experts = Experts(lambda k, p=name + "mlp.experts.": get(p + k), config.num_experts)
        fill(layer, name, get)
    if not isinstance(model.hyper_connection_mixer, nn.Identity):
        fill(model.hyper_connection_mixer, ROOT + "hyper_connection_mixer.", get)
    return model.eval()


class Skip(nn.Module):
    def forward(self, x, **kwargs):
        return x


def fill(module, name, get):
    for path, m in list(module.named_modules()):
        for leaf, p in list(m.named_parameters(recurse=False)):
            full = name + (path + "." if path else "") + leaf
            if isinstance(m, nn.Linear) and get(full + "_scale", True):
                parent = module.get_submodule(path.rpartition(".")[0])
                setattr(parent, path.rpartition(".")[2], MxLinear(get(full).view(torch.uint8), get(full + "_scale")))
            else:
                setattr(m, leaf, nn.Parameter(get(full).float(), requires_grad=False))


@torch.no_grad()
def run(model, config, streams, chunks, first, last):
    """streams [T, 4 D] through the model in chunks; the streams after each layer, the experts, the key groups' tokens."""
    after, experts, picked = ({i: [] for i in range(first, last)} for _ in range(3))
    for i in range(first, last):
        layer = model.layers[i]
        layer.register_forward_hook(lambda m, a, y, i=i: after[i].append(y[0].clone()))
        layer.mlp.register_forward_hook(lambda m, a, y, i=i: experts[i].append(m.experts.chosen))
        if hasattr(layer, "self_attn"):
            layer.self_attn.indexer.register_forward_hook(lambda m, a, y, i=i: picked[i].append(y[0]))
    cache, at, final = DynamicCache(config=config), 0, []
    for n in chunks:
        x = streams[None, at : at + n]
        position = torch.arange(at, at + n).view(1, 1, -1).expand(3, 1, -1)
        rotary = model.rotary_emb(x, position)
        counts = torch.arange(at + n + 1)[None]
        for i in range(first, last):
            x = model.layers[i](x, position_embeddings=rotary, attention_mask=counts, cache=cache, ple_input_ids=torch.zeros(1, n, dtype=torch.long))
        final.append(model.hyper_connection_mixer(x)[0])
        at += n
        print(f"{at} tokens", flush=True)
    return {i: torch.cat(v) for i, v in after.items()}, {i: torch.cat(v) for i, v in experts.items()}, picked, torch.cat(final)


def groups(picked, budget, tokens):
    """[T, budget / 4] the chosen groups of each token in ascending order, -1 for none."""
    out = torch.full((tokens, budget // 4), -1, dtype=torch.long)
    t = 0
    for part in picked:
        for row in part:
            g = row[:budget]
            g = (g[g >= 0] // 4).unique()
            out[t, : len(g)] = g
            t += 1
    assert t == tokens
    return out


def tiny(out):
    g = torch.Generator().manual_seed(212)
    normal = lambda std, *s: torch.randn(*s, generator=g) * std
    D, R, E, M, HK, HV, DK, DV, H = 64, 16, 24, 32, 2, 6, 128, 32, 4
    C = 2 * HK * DK + HV * DV
    config = Qwen4ExpTextConfig(
        hidden_size=D, hc_count=4, hc_lowrank=R, linear_num_key_heads=HK, linear_num_value_heads=HV, linear_key_head_dim=DK,
        linear_value_head_dim=DV, linear_conv_kernel_dim=4, output_gate_type="sigmoid", rms_norm_eps=1e-6, head_dim=256,
        num_attention_heads=H, num_key_value_heads=2, indexer_budget=32, indexer_compress_ratio=4, indexer_head_dim=128,
        indexer_n_heads=4, indexer_kv_heads=1, num_experts=E, num_experts_per_tok=10, moe_intermediate_size=M,
        shared_expert_intermediate_size=M, norm_topk_prob=True, layer_types=["linear_attention", "full_attention"],
        num_hidden_layers=2, ple_layer_ids=[1], ple_embed_dim=D, ple_conv_kernel_size=4, ngram_size=3, attention_bias=False, eos_token_id=1, vocab_size=128, ngram_vocab_size_base=100,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]})
    config._attn_implementation = "eager"
    t = {}

    def mx(name, n, k, low=113):
        code = torch.randint(0, 254, (n, k), generator=g)
        t[name + ".weight"] = (code + (code >= 127)).to(torch.uint8).view(torch.float8_e4m3fn)
        t[name + ".weight_scale"] = torch.randint(low, low + 7, (n, k // 32), generator=g).to(torch.uint8)

    for i in range(2):
        p = f"{ROOT}layers.{i}."
        for a in ("attn_hyper_connection.", "mlp_hyper_connection."):
            t[p + a + "hc_norm.weight"] = normal(0.5, 4 * D)
            t[p + a + "input_mix_weight_down.weight"] = normal(0.3, R, 4 * D).bfloat16()
            t[p + a + "input_mix_weight_up.weight"] = normal(0.6, 4 * D, R).bfloat16()
            t[p + a + "block_inject_weight.weight"] = normal(0.2, 4, 4 * D).bfloat16()
        t[p + "mlp.gate.weight"] = normal(0.2, E, D).bfloat16()
        t[p + "mlp.shared_expert_gate.weight"] = normal(0.2, 1, D).bfloat16()
        for m, n, k in (("gate_proj", M, D), ("up_proj", M, D), ("down_proj", D, M)):
            mx(p + "mlp.shared_expert." + m, n, k)
            for e in range(E):
                q = f"{p}mlp.experts.{e}.{m}."
                t[q + "weight"] = torch.randint(0, 256, (n, k // 2), generator=g).to(torch.uint8)
                t[q + "weight_scale"] = torch.randint(40, 90, (n, k // 16), generator=g).to(torch.uint8).view(torch.float8_e4m3fn)
                t[q + "weight_scale_2"] = torch.tensor(0.02 + 0.001 * (e % 7))
                t[q + "input_scale"] = torch.tensor(0.011 if m != "down_proj" else 0.02 + 0.003 * (e % 5))
    p = ROOT + "layers.0."
    for m, n, k in (("in_proj_qkv", C, D), ("in_proj_z", HV * DV, D), ("in_proj_a", HV, D), ("in_proj_b", HV, D), ("out_proj", D, HV * DV)):
        mx(p + "linear_attn." + m, n, k)
    t[p + "linear_attn.conv1d.weight"] = (normal(0.2, C, 1, 4) + torch.tensor([0, 0, 0, 0.5])).bfloat16()
    t[p + "linear_attn.A_log"] = (torch.rand(HV, generator=g) * 8.7 - 3.6).bfloat16()
    t[p + "linear_attn.dt_bias"] = (torch.rand(HV, generator=g) * 10.6 - 8).bfloat16()
    t[p + "linear_attn.norm.weight"] = (torch.rand(DV, generator=g) * 0.3 + 0.8).bfloat16()
    t[p + "ple.key_proj.weight"] = normal(0.2, 4 * D, D).bfloat16()
    t[p + "ple.value_proj.weight"] = normal(0.2, D, D).bfloat16()
    for n in ("key", "query", "conv"):
        t[f"{p}ple.norm_{n}.weight"] = normal(0.5, 4 * D)
    t[p + "ple.conv1d.weight"] = normal(0.4, 4 * D, 1, 4).bfloat16()
    p = ROOT + "layers.1.self_attn."
    for m, n, k in (("q_proj", 512 * H, D), ("k_proj", 512, D), ("v_proj", 512, D), ("o_proj", D, 256 * H), ("indexer.index_qk_proj", 640, D)):
        mx(p + m, n, k)
    for n, k in (("q_norm", 256), ("k_norm", 256), ("indexer.q_layernorm", 128), ("indexer.k_layernorm", 128)):
        t[f"{p}{n}.weight"] = normal(0.3, k).bfloat16()

    def get(name, ask=False):
        return name in t if ask else t[name]

    chunks = [37, 1, 19, 1, 1, 1]
    streams = (normal(1.0, 60, 4, D) * torch.tensor([1.0, 3.0, 0.4, 7.0])[None, :, None]).flatten(-2)
    table = normal(1.0, 60, D)
    after, experts, picked, _ = run(build(config, get, 0, 2, table), config, streams, chunks, 0, 2)
    f = dict(t)
    f |= {"in.streams": streams, "in.table": table, "chunks": torch.tensor(chunks), "budget": torch.tensor([32]),
          "out.streams.0": after[0], "out.streams.1": after[1], "out.experts.0": experts[0].sort(-1).values,
          "out.experts.1": experts[1].sort(-1).values, "out.groups.1": groups(picked[1], 32, 60)}
    x = normal(1.0, 8, 64) * torch.exp2(torch.randint(-12, 9, (8, 4), generator=g).float()).repeat_interleave(16, -1)
    x[0, :16] = 0
    x[1, :16] = torch.arange(16) * 0.25 * 0.0625 * 6 / 3.75  # ties of the coarse steps
    x[2, 16:32] *= 2.0**-14  # below the smallest scale: zero
    f |= {"round4.x": x, "round4.y": round_nvfp4(x, 0.0625), "round4.scale": torch.tensor([0.0625])}
    save({k: v.contiguous() for k, v in f.items()}, out)


class Checkpoint:
    TYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "I64": torch.int64}

    def __init__(self, directory):
        self.dir, self.files = directory, {}
        self.index = json.load(open(directory + "/model.safetensors.index.json"))["weight_map"]

    def __call__(self, name, ask=False):
        if ask:
            return name in self.index
        f = self.index[name]
        if f not in self.files:
            h = open(f"{self.dir}/{f}", "rb")
            n = struct.unpack("<Q", h.read(8))[0]
            self.files[f] = 8 + n, json.loads(h.read(n)), mmap.mmap(h.fileno(), 0, access=mmap.ACCESS_READ)
        base, header, data = self.files[f]
        a, b = (base + x for x in header[name]["data_offsets"])
        return torch.frombuffer(bytearray(data[a:b]), dtype=self.TYPES[header[name]["dtype"]]).view(header[name]["shape"])


def layers(directory, out, first, last, source=None, sink=None):
    get = Checkpoint(directory)
    config = Qwen4ExpTextConfig(**{k: v for k, v in json.load(open(directory + "/config.json"))["text_config"].items() if k not in ("dtype", "mtp")})
    config._attn_implementation = "eager"
    tokens = torch.tensor([(i * 7919 + 13) % 248000 for i in range(sum(CHUNKS))])
    table = None
    if first == 0:
        e = get(ROOT + "embed_tokens.weight")[tokens].float()
        streams = e.repeat(1, 4)
        raw = load_file(directory + "/table_rows.safetensors")  # by gather_table_rows.py
        table = unpack_nvfp4(raw["codes"], raw["scales"], float(raw["scale"])).view(len(tokens), -1)
    else:
        streams = torch.load(source)
    after, experts, picked, final = run(build(config, get, first, last, table), config, streams, CHUNKS, first, last)
    keep = [i for i in (0, 1, 3, 15, 16, 31, 32, 47) if first <= i < last]
    f = {"tokens": tokens, "chunks": torch.tensor(CHUNKS), "rows": torch.tensor(ROWS)}
    for i in keep:
        f[f"out.streams.{i}"] = after[i][ROWS]
    for i in range(first, last):
        f[f"out.experts.{i}"] = experts[i][ROWS].sort(-1).values
        if picked[i]:
            f[f"out.groups.{i}"] = groups(picked[i], config.indexer_budget, len(tokens))[ROWS]
    if last == config.num_hidden_layers:
        logits = final[ROWS] @ get("lm_head.weight").float().T
        top = logits.topk(64)
        f |= {"out.mixed": final[ROWS], "out.logits.ids": top.indices, "out.logits.values": top.values}
    save({k: v.contiguous() for k, v in f.items()}, out)
    if sink:
        torch.save(after[last - 1], sink)


if __name__ == "__main__":
    if sys.argv[1] == "tiny":
        tiny(sys.argv[2])
    else:
        layers(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), *sys.argv[6:])
