#!/usr/bin/env python3
"""The first tokens of the whole model, all 48 layers and the head, by the published code on the CPU: what a real run of the
three stages is compared with.

    whole_model.py on|off CHECKPOINT OUT.safetensors [TEXT.json ...]

CHECKPOINT holds the weights of all layers. A text is a JSON list of token ids with its table rows beside it
(gather_table_rows.py CHECKPOINT TEXT.safetensors TEXT.json); without one it is the 2,600 tokens of the layer tests, with
CHECKPOINT/table_rows.safetensors. Several texts must have one length. Every token is the end of a prompt of its own.

`on` rounds activations on the way into the packed matrices, as the kernels do, in four ways that differ in nothing the
format decides: `f64` and `f32`, the precision of everything else; `f64.bf16` and `f32.bf16`, the same with the streams
rounded to BF16 behind layers 15 and 31, as they go from Mac to Mac. The spread between them is what arithmetic alone does
to a token's lead: where it changes the token, none of them can judge the kernels.
`off` leaves the rounding out and starts layers 16 and 32 from f64's streams in float32: double_layers.py's chain over its
three ranges, whose logits it must give again.

OUT, for every text N, token T and way W: `ids.N.W` and `values.N.W` the eight largest logits, `same.N.W` W's logits at
f64's eight, `streams.N.W.15`, `.31` and `.47`. A stopped run goes on behind its last whole layer (OUT.part, gone once OUT is whole), but
only for the same texts, table rows, way and weights: anything else is refused."""
import hashlib
import json
import os
import sys

import double_layers as layers
import torch
from safetensors.torch import load_file

fixtures = layers.fixtures
CUTS = (15, 31)  # the last layers of stages 0 and 1
PRECISIONS = {
    "on": {"f64": layers.DOUBLE, "f32": layers.SINGLE},
    "off": {"f64": (layers.DOUBLE[0], *layers.PLAIN, *layers.DOUBLE[3:]), "f32": (layers.SINGLE[0], *layers.PLAIN, *layers.SINGLE[3:])},
}


def digest(x):
    """Of the bytes and their shape: two prompts of 45 tokens are not one of 90."""
    h = hashlib.sha256(f"{x.dtype} {list(x.shape)} ".encode())
    h.update(x.contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


class Weights:
    """CHECKPOINT's tensors; `read` has the sha256 of each one a number came from. By the bytes, not by the index: a folder
    whose layers are holes has the index of the whole one."""

    def __init__(self, directory):
        self.get, self.read = fixtures.Checkpoint(directory), {}

    def __call__(self, name, ask=False):
        x = self.get(name, ask)
        if not ask and self.read.setdefault(name, sum := digest(x)) != sum:
            raise ValueError(f"{name} is not the tensor this run began with")
        return x


def resume(part, run, get):
    """What a stopped run of the same `run` with the same weights left in `part`: the next layer, its streams, the results."""
    saved = torch.load(part)
    other = [k for k in run if saved["run"].get(k) != run[k]] if isinstance(saved, dict) and "run" in saved else ["format"]
    if other:
        raise ValueError(f"{part} is from a run with another {', '.join(other)}: remove it, or name another OUT")
    get.read |= saved["read"]
    for name in saved["read"]:
        get(name)
    print(f"goes on behind layer {saved['next'] - 1}", flush=True)
    return saved["next"], saved["streams"], saved["results"]


class Table(torch.nn.Module):
    """The rows of every text's tokens, in order."""

    def __init__(self, rows):
        super().__init__()
        self.rows, self.at = rows, 0

    def forward(self, ids, cache, **kwargs):
        self.at += ids.shape[1]
        return self.rows[:, self.at - ids.shape[1] : self.at]


def chunks(n):
    """512 tokens at a time, as the stages take a prompt; the layer tests' own length as they have it."""
    return fixtures.CHUNKS if n == sum(fixtures.CHUNKS) else [512] * (n // 512) + [n % 512] * (n % 512 > 0)


@torch.no_grad()
def layer(i, how, config, get, table, streams):
    """`streams` [N, T, 4 D] behind layer i: every text from its own start, with its own state."""
    layers.use(how)
    fixtures.Table = Table
    n, tokens = streams.shape[:2]
    model = fixtures.build(config, get, i, i + 1, None if table is None else table.to(streams.dtype))
    cache, at, out = fixtures.DynamicCache(config=config), 0, []
    for c in chunks(tokens):
        x = streams[:, at : at + c]
        rotary = model.rotary_emb(x, torch.arange(at, at + c).view(1, 1, -1).expand(3, n, -1))
        counts = torch.arange(at + c + 1).expand(n, -1).contiguous()
        out.append(model.layers[i](x, position_embeddings=rotary, attention_mask=counts, cache=cache, ple_input_ids=torch.zeros(n, c, dtype=torch.long)))
        at += c
    y = torch.cat(out, 1)
    assert y.dtype == streams.dtype and y.shape == streams.shape
    # A stage's folder has every file at its full size, with holes where the other stages' layers are.
    if torch.equal(y, streams) or not y.isfinite().all():
        raise ValueError(f"layer {i} changes nothing or gives no numbers: are its weights in CHECKPOINT?")
    return y


def hand_over(streams, texts, rounding, cut):
    """Every precision's streams as the next stage gets them. `on`: the texts unrounded, then once more rounded to BF16's
    nearest, ties to even, from float32, as a stage has them."""
    if rounding == "off":
        return {p: streams["f64"].float().to(s.dtype) for p, s in streams.items()}
    return {p: torch.cat((s[:texts], (s if cut == 0 else s[texts:]).float().bfloat16().to(s.dtype))) for p, s in streams.items()}


@torch.no_grad()
def head(how, config, get, streams, at=None):
    """The eight largest logits of every token and those at the tokens `at`."""
    layers.use(how)
    n = config.num_hidden_layers
    mixer, weight = fixtures.build(config, get, n, n, None).hyper_connection_mixer, get("lm_head.weight").to(streams.dtype).T
    ids, values, same = [], [], []
    for x, want in zip(streams.split(64), [None] * len(streams) if at is None else at.split(64)):
        y = mixer(x[None])[0] @ weight
        top = y.topk(8)
        ids.append(top.indices), values.append(top.values.double()), same.append(y.gather(-1, top.indices if want is None else want).double())
    return torch.cat(ids), torch.cat(values), torch.cat(same)


def start(directory, files):
    get, tokens, tables = Weights(directory), [], []
    for file in files or [None]:
        ids = torch.tensor(json.load(open(file))) if file else fixtures.tokens()
        raw = load_file(os.path.splitext(file)[0] + ".safetensors" if file else directory + "/table_rows.safetensors")
        tokens.append(ids), tables.append(layers.unpack(raw["codes"], raw["scales"], float(raw["scale"])).view(len(ids), -1))
    tokens = torch.stack(tokens)
    return get, tokens, torch.stack(tables), get(fixtures.ROOT + "embed_tokens.weight")[tokens].float().repeat(1, 1, 4)


def main(rounding, directory, out, *files):
    config, precisions = fixtures.text_config(directory), PRECISIONS[rounding]
    get, tokens, table, first = start(directory, files)
    texts, part = len(tokens), out + ".part"
    streams, f, begin = {p: first.to(getattr(torch, "float" + p[1:])) for p in precisions}, {"tokens": tokens}, 0
    run = {"rounding": rounding, "config": str(config), "tokens": digest(tokens), "table": digest(table)}
    if os.path.exists(part):
        begin, streams, f = resume(part, run, get)
    name = lambda b, p: f"{b % texts}.{p}" + (".bf16" if b >= texts else "")
    for i in range(begin, config.num_hidden_layers):
        streams = {p: layer(i, how, config, get, table, streams[p]) for p, how in precisions.items()}
        off = torch.stack([layers.apart(a, b) for a, b in zip(streams["f32"][:texts], streams["f64"])])
        print(f"layer {i}: f32 from f64, median {off.median().item():.1e}, largest {off.max().item():.1e}", flush=True)
        if i in (*CUTS, config.num_hidden_layers - 1):
            f |= {f"streams.{name(b, p)}.{i}": x.float().clone() for p, s in streams.items() for b, x in enumerate(s)}
        if i in CUTS:
            streams = hand_over(streams, texts, rounding, CUTS.index(i))
        torch.save({"run": run, "read": get.read, "next": i + 1, "streams": streams, "results": f}, part + ".new")
        os.replace(part + ".new", part)
    for p, how in precisions.items():
        for b, x in enumerate(streams[p]):
            w = name(b, p)
            f[f"ids.{w}"], f[f"values.{w}"], f[f"same.{w}"] = head(how, config, get, x, f.get(f"ids.{b % texts}.f64"))
    layers.packed.save({k: v.contiguous().clone() for k, v in f.items()}, out + ".new")
    os.replace(out + ".new", out)
    os.remove(part)


if __name__ == "__main__":
    main(*sys.argv[1:])
