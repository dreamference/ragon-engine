#!/usr/bin/env python3
"""Writes the published layers' values in float64 for the layer tests' checks on the checkpoint's own weights, on 2,600
tokens.

    double_layers.py alone CHECKPOINT OUT.safetensors LAST
        layers 0 .. LAST - 1, each from given float32 streams: every token's streams, experts and key groups
    double_layers.py chain CHECKPOINT OUT.safetensors FIRST LAST STREAMS_IN STREAMS_OUT
        layers FIRST .. LAST - 1 one after the other, without the rounding of activations: every token, and with LAST = 48
        the final mixer and the logits of six. STREAMS_*: every token's streams in float32, to hand on to the next range (its
        CHECKPOINT/streams.safetensors for the test; not read for FIRST = 0): both precisions and the test start from them.
        A stopped run goes on behind its last whole layer (OUT.part)
    double_layers.py routers CHECKPOINT RANGE.safetensors OUT.safetensors
        chain's OUT with float64's values of each layer alone, from the streams RANGE has before it: `all.router.I`
        [tokens][experts], and `all.scores.I` [tokens][key groups] with NaN for groups a token cannot read. Both less the
        lowest one the token chose, in shares of its largest. By these the tests judge a kernel's other choice. Reads no
        expert; CHECKPOINT/streams.safetensors as the tests do
    double_layers.py margin CHECKPOINT RANGE.safetensors LAYER:TOKEN ...
        for a token whose experts the tests report as another choice: float64's tenth and eleventh expert and the gap between
        them in shares of the token's largest router value. RANGE is chain's OUT and holds the layer before LAYER too

Why float64: activations go into the packed matrices rounded to 4 and 8 bits, so the last bits of a float32 sum decide
between two values half a step apart, and the published code in float32 is off its own float64 values by up to 0.69 of a
stream's rms after a single layer. `over.I` counts the tokens where it is off by more than 2^-9, and those where it
chooses other experts and other key groups; `half.I` is the median token's distance. Without the rounding the two agree
within 4e-5 after one layer, but for a token whose tenth and eleventh expert tie and change places: it is off by up to 0.5,
and moves the tokens after it. Over a chain `worst` is how far the worst token gets after each layer, and
`out.logits.bound` is the distance of the 64 largest logits of six tokens, in shares of the largest, at least 2^-9."""
import os
import sys
import types

import make_fixtures as packed
import make_layer_fixtures as fixtures
import torch
from safetensors.torch import load_file
from torch import nn

ROWS = [0, 511, 1300, 2049, 2596, 2599]
SINGLE = fixtures.published, packed.MxLinear.forward, fixtures.round_nvfp4, fixtures.unpack_nvfp4, fixtures.fill


def in_double():
    """The published module with its casts to float32 made casts to float64; positions' angles stay float32,
    but not their cosines and sines."""
    lines = open(SINGLE[0].__file__).read().split("\n")
    for i, line in enumerate(lines):
        if "inv_freq" not in line and "position_ids" not in line:
            for a, b in ((".float()", ".double()"), ("torch.float32", "torch.float64"), ("dtype=torch.float,", "dtype=torch.float64,"),
                         ("dtype=torch.float)", "dtype=torch.float64)"), ("freqs.cos()", "freqs.double().cos()"), ("freqs.sin()", "freqs.double().sin()")):
                line = line.replace(a, b)
            lines[i] = line
    m = types.ModuleType(SINGLE[0].__name__ + "_double")
    m.__package__, m.__file__ = SINGLE[0].__package__, SINGLE[0].__file__
    sys.modules[m.__name__] = m
    exec(compile("\n".join(lines), m.__name__, "exec"), m.__dict__)
    return m


def e4m3(x):
    """x to E4M3's nearest value, ties to even; torch's own cast goes through float32 and rounds twice."""
    step = torch.exp2((torch.frexp(x)[1] - 1).clamp(min=-6).double() - 3)
    return ((x / step).round() * step).clamp(-448, 448)


def mxfp8(self, x):
    b = x.unflatten(-1, (-1, 32))
    top = b.abs().amax(-1, keepdim=True)
    m, e = torch.frexp(top)
    scale = torch.where(top > 0, torch.exp2((e - 9 + (m > 0.875).int()).double()), 1.0)
    return nn.functional.linear((e4m3(b / scale) * scale).flatten(-2), self.weight.double())


def nvfp4(x, scale):
    b = x.unflatten(-1, (-1, 16))
    s = e4m3(b.abs().amax(-1, keepdim=True) / 6 / scale) * scale
    a = (b / torch.where(s > 0, s, 1)).abs()
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0)).double()
    return (((a / step).round() * step).clamp(max=6) * b.sign() * s).flatten(-2)


def fill(module, name, get):
    SINGLE[4](module, name, get)
    for m in module.modules():
        if not isinstance(m, packed.MxLinear):
            for k, p in list(m.named_parameters(recurse=False)):
                setattr(m, k, nn.Parameter(p.double(), requires_grad=False))


def unpack(codes, scales, scale):
    """The exact values: a code, its scale byte and the global scale have 31 significant bits together."""
    return SINGLE[3](codes, scales, 1.0).double() * scale


DOUBLE = in_double(), mxfp8, nvfp4, unpack, fill
PLAIN = lambda self, x: nn.functional.linear(x, self.weight.to(x.dtype)), lambda x, scale: x  # no rounding


def use(how):
    fixtures.published, packed.MxLinear.forward, fixtures.round_nvfp4, fixtures.unpack_nvfp4, fixtures.fill = how


def layer(i, how, config, get, table, streams):
    use(how)
    dtype = torch.float64 if how[0] is DOUBLE[0] else torch.float32
    model = fixtures.build(config, get, i, i + 1, None if table is None else table.to(dtype))
    after, experts, picked, _ = fixtures.run(model, config, streams.to(dtype), fixtures.CHUNKS, i, i + 1)
    assert after[i].dtype == dtype
    return after[i], experts[i].sort(-1).values, picked[i]


def apart(a, b):
    """[T] each token's largest difference from b's streams, in shares of the stream's rms (worst() of the tests)."""
    a, b = (v.double().view(len(v), 4, -1) for v in (a, b))
    return ((a - b).abs().amax(-1) / b.pow(2).mean(-1).sqrt()).amax(-1)


def other_groups(a, b):
    """[T] how many of b's key groups a token does not read in a; both [T, budget], -1 behind the last."""
    return torch.stack([(~torch.isin(y[y >= 0], x[x >= 0])).sum() for x, y in zip(a, b)])


def start(directory):
    get, ids = fixtures.Checkpoint(directory), fixtures.tokens()
    raw = load_file(directory + "/table_rows.safetensors")
    table = unpack(raw["codes"], raw["scales"], float(raw["scale"])).view(len(ids), -1)
    return get, ids, table, get(fixtures.ROOT + "embed_tokens.weight")[ids].float().repeat(1, 4)


def alone(directory, out, last):
    config = fixtures.text_config(directory)
    get, ids, table, streams = start(directory)
    f = {"tokens": ids, "chunks": torch.tensor(fixtures.CHUNKS)}
    for i in range(int(last)):
        f[f"in.streams.{i}"] = streams
        y, experts, picked = layer(i, DOUBLE, config, get, table, streams)
        single, others, picked32 = layer(i, SINGLE, config, get, table, streams)
        off = apart(single, y)
        if picked:
            f[f"all.groups.{i}"] = fixtures.groups(picked, config.indexer_budget, len(ids))
        elsewhere = other_groups(fixtures.groups(picked32, config.indexer_budget, len(ids)), f[f"all.groups.{i}"]) if picked else torch.zeros(1)
        f[f"over.{i}"] = torch.stack(((off > 2**-9).sum(), (others != experts).any(-1).sum(), (elsewhere > 0).sum()))
        f[f"half.{i}"] = off.median().float().view(1)
        print("layer", i, "float32 from float64: median", off.median().item(), "largest", off.max().item(), "over", f[f"over.{i}"].tolist(), flush=True)
        streams = y.float()
        f[f"all.streams.{i}"], f[f"all.experts.{i}"] = streams, experts
    packed.save({k: v.contiguous().clone() for k, v in f.items()}, out)


def chain(directory, out, first, last, source, sink):
    first, last, config = int(first), int(last), fixtures.text_config(directory)
    if first == 0:
        get, ids, table, single = start(directory)
    else:
        get, ids, table = fixtures.Checkpoint(directory), fixtures.tokens(), None
        single = load_file(source)["streams"]
    double = single.double()
    f = {"tokens": ids, "chunks": torch.tensor(fixtures.CHUNKS), "rows": torch.tensor(ROWS), "unrounded": torch.ones(1)}
    at, worst, part = first, [], out + ".part"
    if os.path.exists(part):
        at, worst, double, single, f = torch.load(part)
    for i in range(at, last):
        double, experts, picked = layer(i, (DOUBLE[0], *PLAIN, *DOUBLE[3:]), config, get, table, double)
        single, others, _ = layer(i, (SINGLE[0], *PLAIN, *SINGLE[3:]), config, get, table, single)
        off = apart(single, double)
        worst.append(off.max().item())
        f |= {f"all.streams.{i}": double.float(), f"all.experts.{i}": experts}
        if picked:
            f[f"all.groups.{i}"] = fixtures.groups(picked, config.indexer_budget, len(ids))
        print("layer", i, "float32 from float64: six tokens", off[ROWS].max().item(), "median", off.median().item(), "largest", off.max().item(), "tokens with other experts", (others != experts).any(-1).sum().item(), flush=True)
        torch.save((i + 1, worst, double, single, f), part + ".new")
        os.replace(part + ".new", part)
    f["worst"] = torch.tensor(worst)
    if last == config.num_hidden_layers:
        values = []
        for how, streams in ((DOUBLE, double), (SINGLE, single)):
            use(how)
            with torch.no_grad():
                x = fixtures.build(config, get, last, last, None).hyper_connection_mixer(streams[None, ROWS])[0]
            values.append(x @ get("lm_head.weight").to(x.dtype).T)
        top = values[0].topk(64)
        off = (values[1].double().gather(-1, top.indices) - top.values).abs().amax(-1) / top.values[:, 0].abs()
        print("logits, float32 from float64:", off.max().item(), "same first token in", (values[1].argmax(-1) == top.indices[:, 0]).sum().item(), flush=True)
        f |= {"out.logits.ids": top.indices, "out.logits.values": top.values.float(), "out.logits.bound": off.max().clamp(min=2**-9).float().view(1)}
    packed.save({k: v.contiguous() for k, v in f.items()}, out)
    packed.save({"streams": double.float().contiguous()}, sink)


class NoExperts(nn.Module):
    """Notes the chosen experts and leaves out their sum, which no router value of the same layer depends on."""

    def __init__(self, get, count):
        super().__init__()

    def forward(self, x, index, weights):
        self.chosen = index
        return torch.zeros_like(x)


def chosen_by(i, config, get, table, streams, want):
    """float64's router values [T, experts] of layer i alone from `streams`, without rounding, which must choose `want`; and
    its key groups' scores, a tensor [tokens, groups so far] a chunk."""
    seen, scores, build, experts = [], [], fixtures.build, fixtures.Experts
    select = DOUBLE[0].select_compression_indices

    def watched(*a):
        model = build(*a)
        model.layers[i].mlp.register_forward_pre_hook(lambda m, x: seen.append(x[0][0]))
        return model

    def noted(values, *a, **kw):
        scores.append(values[0])
        return select(values, *a, **kw)

    fixtures.build, fixtures.Experts, DOUBLE[0].select_compression_indices = watched, NoExperts, noted
    try:
        _, chosen, _ = layer(i, (DOUBLE[0], *PLAIN, *DOUBLE[3:]), config, get, table, streams)
    finally:
        fixtures.build, fixtures.Experts, DOUBLE[0].select_compression_indices = build, experts, select
    values = torch.cat(seen) @ get(f"{fixtures.ROOT}layers.{i}.mlp.gate.weight").double().T
    assert torch.equal(chosen, want), f"layer {i}: not the file's experts"
    assert torch.equal(values.topk(10).indices.sort(-1).values, want), f"layer {i}: not the layer's router"
    return values, scores


def group_shares(scores, want):
    """[T, groups]: one row a token, over the groups it can read; `want` [T, budget] are the ones it must choose."""
    out, t = torch.full((len(want), len(want) // 4), torch.nan), 0
    for part in scores:
        for row in part.double():
            row, mine = row[: (t + 1) // 4], want[t][want[t] >= 0]
            if len(row):
                share = (row - row[mine].min()) / row.max().clamp(min=1e-300)
                left = share.clone()
                left[mine] = 0
                assert len(mine) == min(len(row), want.shape[1]) and left.max() <= 0, f"token {t}: not the file's groups"
                out[t, : len(row)] = share.float()
            t += 1
    assert t == len(want)
    return out


def routers(directory, file, out):
    f, config = load_file(file), fixtures.text_config(directory)
    layers = sorted(int(k.split(".")[2]) for k in f if k.startswith("all.experts."))
    if layers[0] == 0:
        get, _, table, first = start(directory)
    else:
        get, table, first = fixtures.Checkpoint(directory), None, load_file(directory + "/streams.safetensors")["streams"]
    for i in layers:
        values, scores = chosen_by(i, config, get, table, first if i == layers[0] else f[f"all.streams.{i - 1}"], f[f"all.experts.{i}"])
        top = values.topk(11).values
        share = (values - top[:, 9:10]) / values.abs().amax(-1, keepdim=True)
        f[f"all.router.{i}"] = share.float()
        if scores:
            f[f"all.scores.{i}"] = group_shares(scores, f[f"all.groups.{i}"])
        gap, token = ((top[:, 9] - top[:, 10]) / values.abs().amax(-1)).min(0)
        print(f"layer {i}: the narrowest gap between the tenth and the eleventh expert {gap:.1e}, token {token}", flush=True)
    packed.save({k: v.contiguous() for k, v in f.items()}, out)


def margin(directory, file, *asked):
    f, config, get = load_file(file), fixtures.text_config(directory), fixtures.Checkpoint(directory)
    for i, token in (map(int, a.split(":")) for a in asked):
        values = chosen_by(i, config, get, None, f[f"all.streams.{i - 1}"], f[f"all.experts.{i}"])[0][token]
        top = values.topk(11)
        gap = (top.values[9] - top.values[10]) / values.abs().max()
        print(f"layer {i} token {token}: expert {top.indices[9]} before {top.indices[10]}, gap {gap:.1e}, a tie is at most {2**-14:.1e}", flush=True)


if __name__ == "__main__":
    {"alone": alone, "chain": chain, "routers": routers, "margin": margin}[sys.argv[1]](*sys.argv[2:])
