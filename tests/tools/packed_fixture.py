"""Small packs in the v2 format with random weights: every tensor kind, name and scale the real halves have."""

import hashlib
import json
import random
import struct

FMT = "ragon-advisor-nvfp4-i8-v2"
P = "model.language_model."
HIDDEN = 32  # Two 16-value blocks exercise per-block scales and activation offsets.


class Pack:
    def __init__(self, root, stage, seed, silent=False):
        self.silent = silent
        self.root, self.stage, self.rng = root, stage, random.Random(seed)
        self.entries, self.payload = {}, bytearray()
        self.header = {"__metadata__": {"format": FMT}}
        self.shard = root / f"stage-{stage}-00000.safetensors"

    def put(self, n, t, shape, raw, scales=()):
        self.entries[n] = {"file": self.shard.name, "dtype": t, "shape": shape}
        if scales:
            self.entries[n]["scales"] = scales
        self.header[n] = {
            "dtype": t,
            "shape": shape,
            "data_offsets": [len(self.payload), len(self.payload) + len(raw)],
        }
        self.payload.extend(raw)

    def floats(self, n, shape, values):
        self.put(n, "F32", shape, struct.pack(f"<{len(values)}f", *values))

    def ones(self, n, size):
        self.put(n, "BF16", [size], b"\x80\x3f" * size)

    def near(self, n, size, middle):
        """BF16 values in steps of 1/64 around `middle`."""
        values = [middle + self.rng.randrange(-16, 17) / 64 for _ in range(size)]
        raw = b"".join(struct.pack("<f", v)[2:] for v in values)
        self.put(n, "BF16", [size], raw)

    def int8(self, n, rows, cols, scale=0.0625):
        rng = self.rng
        raw = bytes(rng.randrange(-8, 9) % 256 for _ in range(rows * cols))
        self.put(n, "I8", [rows, cols], raw, [n + ".ragon_row_scale"])
        self.floats(n + ".ragon_row_scale", [rows], [scale] * rows)

    def four(self, n, rows, cols, scale=0.0625, input_scale=None):
        rng, scales = self.rng, [n + "_scale", n + "_scale_2"]
        if input_scale:
            scales.append(n.removesuffix("weight") + "input_scale")
        raw = rng.randbytes(rows * cols // 2)
        if self.silent and (
            n.endswith("down_proj.weight")
            and ".experts." in n
            or n.endswith(".self_attn.o_proj.weight")
        ):
            raw = bytes(len(raw))
        self.put(n, "U8", [rows, cols // 2], raw, scales)
        blocks = bytes(rng.randrange(45, 58) for _ in range(rows * cols // 16))
        self.put(scales[0], "F8_E4M3", [rows, cols // 16], blocks)
        self.floats(scales[1], [], [scale])
        if input_scale:
            self.floats(scales[2], [], [input_scale])

    def connections(self, prefix):
        for which in ("attn", "ffn"):
            p = prefix + "hc_" + which + "_"
            self.int8(p + "fn", 24, 4 * HIDDEN)
            self.floats(
                p + "base", [24], [self.rng.uniform(-0.3, 0.3) for _ in range(24)]
            )
            self.floats(p + "scale", [3], [0.75, 1, 1.25])
        for n in ("input_layernorm", "post_attention_layernorm"):
            self.ones(prefix + n + ".weight", HIDDEN)

    def recurrent(self, prefix):
        p = prefix + "self_attn."
        for proj in ("q", "k", "v", "o", "f_a", "f_b", "g_a", "g_b", "b"):
            rows = {"b": 2, "o": HIDDEN}.get(proj, 16)
            cols = 16 if proj in ("o", "f_b", "g_b") else HIDDEN
            self.four(p + proj + "_proj.weight", rows, cols)
        for k in ("q", "k", "v"):
            taps = [0.03125, 0.125, 0.25, 1.0] * 16
            self.floats(p + k + "_conv1d.weight", [16, 1, 4], taps)
        self.floats(p + "dt_bias", [16], [0.125] * 16)
        self.floats(p + "A_log", [2], [-0.25, 0.5])
        self.ones(p + "o_norm.weight", 8)

    def sparse(self, prefix, heads=2, dim=16, latent=48, rank=64, index=8, readers=3):
        """Every width differs from every other, so a mixed-up dimension cannot give the right values."""
        p, ix = prefix + "self_attn.", prefix + "self_attn.indexer."
        self.four(p + "q_a_proj.weight", rank, HIDDEN)
        self.near(p + "q_a_layernorm.weight", rank, 1)
        self.four(p + "q_b_proj.weight", heads * dim, rank, 0.05)
        self.four(p + "kv_a_proj_with_mqa.weight", latent, HIDDEN)
        self.near(p + "kv_a_layernorm.weight", latent, 1)
        self.four(p + "kv_b_proj.weight", heads * 2 * dim, latent, 0.045)
        self.four(p + "o_proj.weight", HIDDEN, heads * dim)
        self.four(ix + "wq_b.weight", readers * index, rank)
        self.four(ix + "wk.weight", index, HIDDEN)
        self.near(ix + "k_norm.weight", index, 1)
        self.near(ix + "k_norm.bias", index, 0)
        self.int8(ix + "index_kpool_compress_gate", index, HIDDEN)
        self.int8(ix + "index_kpool_compress_ape", 4, index, 0.05)
        self.four(ix + "weights_proj.weight", readers, HIDDEN)

    def routed(self, prefix, experts=6, inner=48, share=1.0):
        p = prefix + "mlp."
        self.int8(p + "gate.weight", experts, HIDDEN, 0.03)
        bias = [self.rng.uniform(-0.1, 0.1) for _ in range(experts)]
        self.floats(p + "gate.e_score_correction_bias", [experts], bias)
        # Input scales as in the checkpoint: one for gate and up, another for down, neither a power of two.
        for e in range(experts):
            q = f"{p}experts.{e}."
            for k, (rows, cols) in shapes(inner).items():
                own = 0.03 + 0.01 * e + 0.002 * len(k)
                own *= share if k == "down" else 1
                self.four(q + k + "_proj.weight", rows, cols, own, INPUTS[k == "down"])
        for k, (rows, cols) in shapes(inner).items():
            self.four(f"{p}shared_experts.{k}_proj.weight", rows, cols, 0.05)

    def seal(self, config):
        """Write the pack; return the manifest's digest."""
        h = json.dumps(self.header).encode()
        h += b" " * (-len(h) % 8)
        with self.shard.open("wb") as f:
            f.writelines((struct.pack("<Q", len(h)), h, self.payload))
        index = self.root / f"stage-{self.stage}.index.json"
        body = {"format": FMT, "stage": self.stage, "tensors": self.entries}
        index.write_text(json.dumps(body, sort_keys=True))
        settings = self.root / "config.json"
        settings.write_text(json.dumps({"text_config": config}, sort_keys=True))
        files = [
            {
                "name": f.name,
                "half": None if f == settings else self.stage,
                "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
            }
            for f in (settings, self.shard, index)
        ]
        manifest = self.root / "manifest.json"
        record = {"format": FMT, "cuts": [24], "files": files}
        manifest.write_text(json.dumps(record, sort_keys=True))
        return hashlib.sha256(manifest.read_bytes()).hexdigest()


INPUTS = (0.0371, 0.0823)


def shapes(inner):
    return {"gate": (inner, HIDDEN), "up": (inner, HIDDEN), "down": (HIDDEN, inner)}


def config(topk):
    return {
        "num_attention_heads": 2,
        "index_topk": topk,
        "index_kpool": 4,
        "num_experts_per_tok": 3,
        "routed_scaling_factor": 2.5,
        "swiglu_limit": 10.0,
    }


def layers(pack, numbers, share=1.0):
    for l in numbers:
        prefix = f"{P}layers.{l}."
        pack.connections(prefix)
        if l % 4 == 3:
            pack.sparse(prefix)
        else:
            pack.recurrent(prefix)
        if l >= 3:
            pack.routed(prefix, share=share)
            continue
        for k in ("gate", "up", "down"):
            name = f"{prefix}mlp.{k}_proj.weight"
            pack.four(name, HIDDEN, HIDDEN, input_scale=0.03125)


def dense(root):
    """The three recurrent layers with a dense MLP."""
    pack = Pack(root, 0, 205)
    pack.int8(P + "embed_tokens.weight", 8, HIDDEN)
    layers(pack, range(3))
    return pack.seal(config(16))


# Of seeds 206-275, the ones whose references leave every choice of the committed prompt the widest margin.
SEEDS = (218, 232)
SILENT_SEED = 250


def half(root, stage, topk, share=1.0, silent=False):
    """A recurrent and a sparse layer, both routed, and the half's end of the model. `share` scales the experts' part.
    In a `silent` pack the experts and the mixers put out zeros, so that a wrong choice changes no stream."""
    pack = Pack(root, stage, SILENT_SEED if silent else SEEDS[stage], silent)
    if not stage:
        pack.int8(P + "embed_tokens.weight", 64, HIDDEN)
    layers(pack, (24, 27) if stage else (0, 3, 4), share)
    if stage:
        pack.near(P + "norm.weight", HIDDEN, 1)
        pack.int8("lm_head.weight", 64, HIDDEN)
    return pack.seal(config(topk))
