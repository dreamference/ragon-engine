#!/usr/bin/env python3
"""Rung (a) of the GLM-5.3-Flash ladder: a checkpoint directory holds exactly the tensors the engine expects.

check: python3 tests/glm53/check_manifest.py <checkpoint dir>      (exit 0 = every tensor matches)
self-test (no weights): python3 -m unittest tests/glm53/test_manifest.py

Only the safetensors headers are read (a few MB per shard), never the weights. The manifest stores one row per
tensor-name pattern (layer and expert numbers folded) plus a sha256 over the full sorted list of
"name dtype shape bytes", so one changed scale shape among 147,661 tensors fails the check.
"""
import hashlib
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "manifest.json")
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1, "I8": 1, "I32": 4, "I64": 8}
CUT = 24          # stage 0 holds layers [0, CUT) and the embedding; stage 1 the rest, the head and layer 45
TARGET_LAYERS = 45


def read_dir_headers(ckpt_dir):
    """{name: (dtype, shape, nbytes)} from every shard the index names."""
    with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    out = {}
    for shard in sorted(set(weight_map.values())):
        with open(os.path.join(ckpt_dir, shard), "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        for name, v in header.items():
            out[name] = (v["dtype"], list(v["shape"]), v["data_offsets"][1] - v["data_offsets"][0])
    missing = set(weight_map) - set(out)
    if missing:
        raise SystemExit(f"index names {len(missing)} tensors no shard holds, e.g. {sorted(missing)[0]}")
    return out


def pattern(name):
    """Folds layer and expert numbers: (pattern, layer or -1)."""
    m = re.match(r"(.*?layers\.)(\d+)\.(.*)", name)
    if not m:
        return name, -1
    return m.group(1) + "L." + re.sub(r"experts\.\d+\.", "experts.E.", m.group(3)), int(m.group(2))


def is_vision(name):
    return name.startswith("model.visual.") or name.startswith("visual.")


def stage_of(name):
    """0 or 1 for the two-box split; None for tensors milestone 1 never loads (vision)."""
    if is_vision(name):
        return None
    _, layer = pattern(name)
    if layer < 0:
        return 0 if name.endswith("embed_tokens.weight") else 1
    return 0 if layer < CUT else 1


def build_manifest(entries):
    rows = {}
    for name, (dtype, shape, nbytes) in entries.items():
        p, layer = pattern(name)
        key = f"{p}|{dtype}|{json.dumps(shape)}"
        r = rows.setdefault(key, {"pattern": p, "dtype": dtype, "shape": shape, "count": 0, "bytes": 0, "layers": set()})
        r["count"] += 1
        r["bytes"] += nbytes
        r["layers"].add(layer)
    lines = "\n".join(f"{n} {d} {json.dumps(s)} {b}" for n, (d, s, b) in sorted(entries.items()))
    stage_bytes = [0, 0]
    for name, (_, _, b) in entries.items():
        s = stage_of(name)
        if s is not None:
            stage_bytes[s] += b
    return {
        "tensors": len(entries),
        "bytes": sum(b for _, _, b in entries.values()),
        "stage_bytes": stage_bytes,
        "sha256": hashlib.sha256(lines.encode()).hexdigest(),
        "patterns": [dict(r, layers=sorted(r["layers"])) for _, r in sorted(rows.items())],
    }


def check_entries(entries, manifest):
    """List of problems (empty = pass)."""
    problems = []
    for name, (dtype, shape, nbytes) in entries.items():
        n = 1
        for d in shape:
            n *= d
        if dtype in DTYPE_BYTES and n * DTYPE_BYTES[dtype] != nbytes:
            problems.append(f"{name}: {nbytes} bytes for {dtype} {shape}")
    got = build_manifest(entries)
    for k in ("tensors", "bytes", "stage_bytes"):
        if got[k] != manifest[k]:
            problems.append(f"{k}: {got[k]} != expected {manifest[k]}")
    want = {(r["pattern"], r["dtype"], json.dumps(r["shape"])): r for r in manifest["patterns"]}
    have = {(r["pattern"], r["dtype"], json.dumps(r["shape"])): r for r in got["patterns"]}
    for k in sorted(set(want) - set(have)):
        problems.append(f"missing pattern {k}")
    for k in sorted(set(have) - set(want)):
        problems.append(f"unexpected pattern {k}")
    for k in sorted(set(want) & set(have)):
        if [want[k][f] for f in ("count", "bytes", "layers")] != [have[k][f] for f in ("count", "bytes", "layers")]:
            problems.append(f"{k}: count, bytes or layers differ")
    if got["sha256"] != manifest["sha256"] and not problems:
        problems.append("sha256 of the sorted tensor list differs (a name changed)")
    # The two stages partition every tensor milestone 1 loads.
    for layer in range(TARGET_LAYERS + 1):
        if not any(pattern(n)[1] == layer for n in entries):
            problems.append(f"layer {layer} has no tensors")
    return problems


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    with open(MANIFEST) as f:
        manifest = json.load(f)
    problems = check_entries(read_dir_headers(argv[1]), manifest)
    for p in problems[:40]:
        print("FAIL", p)
    if problems:
        print(f"{len(problems)} problems")
        return 1
    print(f"ok: {manifest['tensors']} tensors, {manifest['bytes']} bytes, stage bytes {manifest['stage_bytes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
