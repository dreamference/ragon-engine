"""Generate a three-layer v2 front pack; run the product residual probe in both token orders."""

import hashlib
import json
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

FMT = "ragon-advisor-nvfp4-i8-v2"
P = "model.language_model."


def generate(root):
    rng = random.Random(205)
    entries, header, payload = {}, {"__metadata__": {"format": FMT}}, bytearray()
    shard = root / "stage-0-00000.safetensors"

    def put(n, t, shape, raw, scales=()):
        entries[n] = {"file": shard.name, "dtype": t, "shape": shape}
        if scales:
            entries[n]["scales"] = scales
        header[n] = {
            "dtype": t,
            "shape": shape,
            "data_offsets": [len(payload), len(payload) + len(raw)],
        }
        payload.extend(raw)

    def floats(n, shape, values):
        put(n, "F32", shape, struct.pack(f"<{len(values)}f", *values))

    def ones(n, size):
        put(n, "BF16", [size], b"\x80\x3f" * size)

    def int8(n, rows, cols):
        put(
            n,
            "I8",
            [rows, cols],
            bytes(rng.randrange(-8, 9) % 256 for _ in range(rows * cols)),
            [n + ".ragon_row_scale"],
        )
        floats(n + ".ragon_row_scale", [rows], [0.0625] * rows)

    def four(n, rows, cols, native=False):
        scales = [n + "_scale", n + "_scale_2"]
        if native:
            scales.append(n.removesuffix("weight") + "input_scale")
        put(n, "U8", [rows, cols // 2], rng.randbytes(rows * cols // 2), scales)
        put(
            scales[0],
            "F8_E4M3",
            [rows, cols // 16],
            bytes(rng.randrange(45, 58) for _ in range(rows * cols // 16)),
        )
        floats(scales[1], [], [0.0625])
        if native:
            floats(scales[2], [], [0.03125])

    hidden = 32  # Two 16-value blocks exercise per-block scales and activation offsets.
    int8(P + "embed_tokens.weight", 8, hidden)
    for l in range(3):
        prefix = P + f"layers.{l}."
        for which in ("attn", "ffn"):
            p = prefix + "hc_" + which + "_"
            int8(p + "fn", 24, 4 * hidden)
            floats(p + "base", [24], [rng.uniform(-0.3, 0.3) for _ in range(24)])
            floats(p + "scale", [3], [0.75, 1, 1.25])
        for n in ("input_layernorm", "post_attention_layernorm"):
            ones(prefix + n + ".weight", hidden)
        p = prefix + "self_attn."
        for proj in ("q", "k", "v", "o", "f_a", "f_b", "g_a", "g_b", "b"):
            rows = {"b": 2, "o": hidden}.get(proj, 16)
            cols = 16 if proj in ("o", "f_b", "g_b") else hidden
            four(p + proj + "_proj.weight", rows, cols)
        for k in ("q", "k", "v"):
            floats(
                p + k + "_conv1d.weight", [16, 1, 4], [0.03125, 0.125, 0.25, 1.0] * 16
            )
        floats(p + "dt_bias", [16], [0.125] * 16)
        floats(p + "A_log", [2], [-0.25, 0.5])
        ones(p + "o_norm.weight", 8)
        for k in ("gate", "up", "down"):
            four(prefix + "mlp." + k + "_proj.weight", hidden, hidden, True)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    shard.write_bytes(struct.pack("<Q", len(h)) + h + payload)
    index = root / "stage-0.index.json"
    index.write_text(
        json.dumps({"format": FMT, "stage": 0, "tensors": entries}, sort_keys=True)
    )
    config = root / "config.json"
    config.write_text("{}")
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "format": FMT,
                "cuts": [24],
                "files": [
                    {
                        "name": f.name,
                        "half": None if f == config else 0,
                        "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                    }
                    for f in (config, shard, index)
                ],
            },
            sort_keys=True,
        )
    )
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def run(probe, ref_data):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pin = generate(root)
        data = json.loads(Path(ref_data).read_bytes())
        assert data["pack"] == pin
        for n, raw in data.pop("values").items():
            (root / (n + ".bf16")).write_bytes(bytes.fromhex(raw))
        ref = root / "reference.json"
        ref.write_text(json.dumps(data, sort_keys=True))
        digest = hashlib.sha256(ref.read_bytes()).hexdigest()
        for phase in ("prefill", "decode"):
            subprocess.run([probe, root, pin, digest, phase], check=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
