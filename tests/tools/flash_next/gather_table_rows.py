#!/usr/bin/env python3
"""gather_table_rows.py CHECKPOINT OUT.safetensors [TOKENS.json]: the packed n-gram table rows of the 2,600 test tokens
(make_layer_fixtures.py's), or of a JSON list of others, 16 a token, in the tokens' order: `codes` U8 [rows, 80], `scales` F8_E4M3 [rows, 10] and the
table's `scale` F32 [1]. The table is 31 GB in 128 pieces; the tests of whole layers need 3.7 MB of it. The rows are
those of src/backend/metal/ngram_rows.hpp."""
import json
import struct
import sys

TABLE = "model.language_model.layers.1.ple.ple_embedding."
MASK = 2**64 - 1


def main(directory, out, tokens=None):
    index = json.load(open(directory + "/model.safetensors.index.json"))["weight_map"]
    headers = {}

    def read(name, start=0, size=None):
        file = index[name]
        if file not in headers:
            f = open(f"{directory}/{file}", "rb")
            n = struct.unpack("<Q", f.read(8))[0]
            headers[file] = f, 8 + n, json.loads(f.read(n))
        f, base, header = headers[file]
        a, b = header[name]["data_offsets"]
        f.seek(base + a + start)
        data = f.read(b - a if size is None else size)
        assert len(data) == (b - a if size is None else size), name
        return data

    config = json.load(open(directory + "/config.json"))["text_config"]
    eos = config["eos_token_id"]
    m = struct.unpack("<3q", read(TABLE + "layer_multipliers"))
    sizes = struct.unpack("<16q", read(TABLE + "ngram_heads_vocab_sizes"))
    starts = struct.unpack("<16q", read(TABLE + "ngram_heads_offsets"))
    piece = len(read(TABLE + "ngram_embedding.shard_0.weight_scale")) // 10
    codes, scales, one, two = bytearray(), bytearray(), eos, eos
    for t in json.load(open(tokens)) if tokens else [(i * 7919 + 13) % 248000 for i in range(2600)]:
        older = eos if one == eos else two
        pair = (t * m[0] & MASK) ^ (one * m[1] & MASK)
        triple = pair ^ (older * m[2] & MASK)
        for h in range(16):
            row = starts[h] + (pair if h < 8 else triple) % sizes[h]
            name = f"{TABLE}ngram_embedding.shard_{row // piece}.weight"
            codes += read(name, row % piece * 80, 80)
            scales += read(name + "_scale", row % piece * 10, 10)
        one, two = t, one
    parts = {"codes": ("U8", [len(codes) // 80, 80], codes), "scales": ("F8_E4M3", [len(scales) // 10, 10], scales),
             "scale": ("F32", [1], read(TABLE + "ngram_embedding.weight_scale_2"))}
    header, at = {}, 0
    for name, (dtype, shape, data) in parts.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(data)]}
        at += len(data)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + b"".join(bytes(p[2]) for p in parts.values()))
    print(out, len(codes) // 80, "rows, all-zero rows:", sum(not any(codes[i : i + 80]) for i in range(0, len(codes), 80)))


main(*sys.argv[1:])
