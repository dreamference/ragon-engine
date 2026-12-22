"""Write same-pack projection and residual references for the three dense front layers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import g53bin
import nvfp4
from ref_layers import bf16, kda_layer, mhc_pre
from fix_mhc import mhc_post_f32
from ref_real import P, Weights, block_norm, hc, kda_weights, swiglu_nvfp4


class PackedWeights(Weights):
    def __init__(self, path):
        self.dir = path
        index = json.loads((path / "stage-0.index.json").read_bytes())
        self.where = {k: v["file"] for k, v in index["tensors"].items()}
        self.headers = {}

    def raw(self, name):
        shard = self.where[name]
        header, base = self._header(shard)
        meta = header[name]
        if meta["dtype"] != "I8":
            return super().raw(name)
        return np.memmap(
            self.dir / shard,
            dtype=np.int8,
            mode="r",
            offset=base + meta["data_offsets"][0],
            shape=tuple(meta["shape"]),
        ), "I8"

    def f(self, name):
        a, t = self.raw(name)
        if t == "I8":
            return (
                a.astype(np.float64) * self.raw(name + ".ragon_row_scale")[0][:, None]
            )
        if t == "U8":
            block = nvfp4.E4M3[self.raw(name + "_scale")[0]].astype(np.float64)
            return (
                nvfp4.E2M1[nvfp4.unpack(a)].astype(np.float64)
                * np.repeat(block, 16, axis=-1)
                * self.scalar(name + "_scale_2")
            )
        return super().f(name)


def write(pack, output, tokens, pin):
    manifest = pack / "manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != pin:
        raise ValueError("unexpected manifest")
    if not 1 <= len(tokens) <= 512 or min(tokens) < 0:
        raise ValueError("expected 1-512 nonnegative token IDs")
    for entry in json.loads(manifest.read_bytes())["files"]:
        if entry["half"] in (None, 0):
            with (pack / entry["name"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                    raise ValueError(f"wrong pack file: {entry['name']}")
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"tokens": tokens, "pack": pin, "arrays": {}}

    def emit(name, arr):
        raw = g53bin.bf16_bits(arr).astype("<u2").tobytes()
        (output / (name + ".bf16")).write_bytes(raw)
        metadata["arrays"][name] = hashlib.sha256(raw).hexdigest()

    w = PackedWeights(pack)
    n = P + "embed_tokens.weight"
    emb = (
        w.raw(n)[0][tokens].astype(np.float64)
        * w.raw(n + ".ragon_row_scale")[0][tokens, None]
    )
    x = np.repeat(bf16(emb)[:, None, :], 4, axis=1)
    for l in range(3):
        prefix = P + f"layers.{l}."
        post, comb, col = mhc_pre(x, *hc(w, l, "attn"))
        h = block_norm(col, w.f(prefix + "input_layernorm.weight"))
        weights = kda_weights(w, l)
        emit(f"q_{l}", bf16(h @ weights["q_proj"].T))
        y, _ = kda_layer(h, weights, len(weights["A_log"]))
        del weights
        x = mhc_post_f32(y, post, comb, x)
        post, comb, col = mhc_pre(x, *hc(w, l, "ffn"))
        h = block_norm(col, w.f(prefix + "post_attention_layernorm.weight"))
        x = mhc_post_f32(swiglu_nvfp4(h, w, prefix + "mlp"), post, comb, x)
        emit(f"layer_{l}", x)
    data = json.dumps(metadata, sort_keys=True).encode()
    (output / "reference.json").write_bytes(data)
    print(hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tokens", required=True)
    p.add_argument("--manifest-sha256", required=True)
    args = p.parse_args()
    write(
        args.pack,
        args.output,
        [int(t) for t in args.tokens.split(",")],
        args.manifest_sha256,
    )
