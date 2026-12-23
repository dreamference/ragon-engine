"""Write the CPU reference of one half of a v2 pack: every layer's rows and choices, and the back half's head.

    packed_reference.py HALF OUT --stage 0 --manifest-sha256 PIN --tokens TOKENS
    packed_reference.py HALF OUT --stage 1 --manifest-sha256 PIN --tokens TOKENS --input FRONT_OUT/layer_23.bf16
    ... --nudge   after a plain run, without --input: repeat that run from its own input moved by one BF16 step per
                  value and record how far its last layer moves per token (placebo.f32), and so each layer's router input
                  or query projection (placebo_routed_N.f32, placebo_q_N.f32): the model's own conditioning

TOKENS is a comma-separated list of ids or a file that holds one. Every layer is computed from the previous one's
rows. A sparse layer first leaves tokens out at position 2,051, so a prompt of 2,100 tokens reaches every path.
"""

import argparse
import hashlib
import json
from pathlib import Path

import g53bin
import numpy as np
import nvfp4
from fix_mhc import mhc_post_f32
from ref_layers import (
    bf16,
    clamped_swiglu,
    f32,
    indexer_select,
    kda_layer,
    mhc_pre,
    mla_layer,
    router,
    sigmoid,
)
from ref_real import (
    P,
    Weights,
    block_norm,
    hc,
    kda_weights,
    mla_weights,
    swiglu_nvfp4,
)


class PackedWeights(Weights):
    def __init__(self, path):
        self.dir = path
        index = json.loads(next(path.glob("stage-?.index.json")).read_bytes())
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


def verify(pack, stage, pin):
    manifest = pack / "manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != pin:
        raise ValueError("unexpected manifest")
    for entry in json.loads(manifest.read_bytes())["files"]:
        if entry["half"] in (None, stage):
            with (pack / entry["name"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                    raise ValueError(f"wrong pack file: {entry['name']}")


def widen(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def moved_by(moved, plain):
    """How far each token's row moved, relative to the recorded one."""
    plain = plain.reshape(len(moved), -1)
    size = np.linalg.norm(plain, axis=1)
    error = np.linalg.norm(moved.reshape(plain.shape) - plain, axis=1)
    if not (size > 0).all() or not np.isfinite(error).all():
        raise ValueError("a row of zeros or without a finite error has no placebo")
    return (error / size).astype(np.float32)


def attend(x, w, l, c, emit):
    """The sparse layer: the indexer's groups, then latent attention over them."""
    weights, p = mla_weights(w, l), f"{P}layers.{l}.self_attn.indexer."
    indexer = {
        "wq_b": w.f(p + "wq_b.weight"),
        "wk": w.f(p + "wk.weight"),
        "k_norm_w": w.f(p + "k_norm.weight"),
        "k_norm_b": w.f(p + "k_norm.bias"),
        "compress_gate": w.f(p + "index_kpool_compress_gate"),
        "ape": w.f(p + "index_kpool_compress_ape"),
        "weights_proj": w.f(p + "weights_proj.weight"),
    }
    heads, readers = c["num_attention_heads"], len(indexer["weights_proj"])
    dim = weights["kv_b"].shape[0] // (2 * heads)
    residual = bf16(block_norm(bf16(x @ weights["q_a"].T), weights["q_a_norm"]))
    scores = []
    chosen = indexer_select(
        x, residual, indexer, readers, c["index_topk"], scores=scores
    )
    budget = c["index_topk"] // 4
    # Every complete group's score, and how far the last chosen one is above the best one left out, relative to it.
    table = np.zeros((len(x), len(x) // 4), np.float32)
    least = np.inf
    for t, score in enumerate(scores):
        table[t, : len(score)] = score
        if len(score) > budget:
            rest, last = np.sort(score)[-budget - 1 :][:2]
            least = min(least, (last - rest) / (abs(last) + 1e-30))
    groups = np.zeros((len(x), budget), np.uint16)
    for t, tokens in enumerate(chosen):
        count = min(budget, (t + 1) // 4)
        groups[t, :count] = np.asarray(tokens[: 4 * count : 4], np.int64) // 4
    emit(f"groups_{l}.u16", groups)
    emit(f"groups_scores_{l}.f32", table)
    return mla_layer(x, weights, heads, dim, dim, chosen)[0], least


def experts(x, w, l, c, emit):
    """The routed experts and the shared one. Each expert runs on its own tokens only."""
    p, count = f"{P}layers.{l}.mlp.", c["num_experts_per_tok"]
    gate, bias = w.f(p + "gate.weight"), w.f(p + "gate.e_score_correction_bias")
    picks, share = router(x, gate, bias, count, c["routed_scaling_factor"])
    order = np.argsort(picks, axis=-1, kind="stable")
    picks = np.take_along_axis(picks, order, -1)
    share = np.take_along_axis(share, order, -1)
    choice = np.sort(sigmoid(f32(x) @ f32(gate).T) + bias, -1)
    margin = choice[:, -count] - choice[:, -count - 1]
    emit(f"picks_{l}.u16", picks.astype(np.uint16))
    emit(f"routed_{l}.bf16", g53bin.bf16_bits(x))
    rows = np.zeros((*picks.shape, x.shape[1]))
    for e in np.unique(picks):
        t, slot = np.nonzero(picks == e)
        rows[t, slot] = swiglu_nvfp4(x[t], w, f"{p}experts.{e}")
    out = np.zeros_like(x)
    for slot in range(count):
        out = bf16(out + bf16(rows[:, slot] * share[:, slot, None]))
    s = p + "shared_experts."
    shared = [w.f(s + k + "_proj.weight") for k in ("gate", "up", "down")]
    return bf16(out + clamped_swiglu(x, *shared)), margin.min()


def half(x, w, layers, c, emit):
    """Run the layers; `emit` takes each checked array. Returns the last rows and the smallest margin of a choice."""
    least = np.inf
    for l in layers:
        prefix = f"{P}layers.{l}."
        post, comb, col = mhc_pre(x, *hc(w, l, "attn"))
        h = block_norm(col, w.f(prefix + "input_layernorm.weight"))
        if prefix + "self_attn.A_log" in w.where:
            weights = kda_weights(w, l)
            if l < 3:
                emit(f"q_{l}.bf16", g53bin.bf16_bits(h @ weights["q_proj"].T))
            y, _ = kda_layer(h, weights, len(weights["A_log"]))
            del weights
        else:
            y, margin = attend(h, w, l, c, emit)
            least = min(least, margin)
        x = mhc_post_f32(y, post, comb, x)
        post, comb, col = mhc_pre(x, *hc(w, l, "ffn"))
        h = block_norm(col, w.f(prefix + "post_attention_layernorm.weight"))
        if l < 3:
            y = swiglu_nvfp4(h, w, prefix + "mlp")
        else:
            y, margin = experts(h, w, l, c, emit)
            least = min(least, margin)
        x = mhc_post_f32(y, post, comb, x)
        emit(f"layer_{l}.bf16", g53bin.bf16_bits(x))
        print(f"layer {l}", flush=True)
    return x, least


def write(pack, output, stage, tokens, pin, captured=None, nudge=False):
    """Write the reference (or add the placebo to it); return the smallest margin of any choice."""
    verify(pack, stage, pin)
    if not 2 <= len(tokens) <= 4096 or min(tokens) < 0:
        raise ValueError("expected 2-4096 nonnegative token IDs")
    if nudge and captured:
        raise ValueError("the nudge repeats the recorded input and takes no other")
    c = json.loads((pack / "config.json").read_bytes())
    c = c.get("text_config", c)
    output.mkdir(parents=True, exist_ok=True)
    record, plain_record = output / "reference.json", output / "reference-plain.json"
    if not nudge and any(output.iterdir()):
        raise ValueError(f"the reference needs a new directory: {output}")
    metadata = {"tokens": tokens, "pack": pin, "arrays": {}}
    if nudge:
        plain_data = record.read_bytes()
        metadata = json.loads(plain_data)
        if metadata["pack"] != pin or metadata["tokens"] != tokens:
            raise ValueError("the nudge repeats another run")

    def emit(name, values):
        raw = values.astype(values.dtype.newbyteorder("<")).tobytes()
        with (output / name).open("xb") as file:
            file.write(raw)
        metadata["arrays"][name] = hashlib.sha256(raw).hexdigest()

    def recorded(name):
        raw = (output / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != metadata["arrays"][name]:
            raise ValueError(f"changed since the run the nudge repeats: {name}")
        return np.frombuffer(raw, "<u2")

    w = PackedWeights(pack)
    layers = sorted(
        int(n.split(".")[3]) for n in w.where if n.endswith(".input_layernorm.weight")
    )
    if stage:
        bits = recorded("input.bf16") if nudge else np.fromfile(captured, "<u2")
        bits = bits.reshape(len(tokens), 4, -1)
        x = widen(bits)
    else:
        n = P + "embed_tokens.weight"
        scale = w.raw(n + ".ragon_row_scale")[0][tokens, None]
        x = bf16(w.raw(n)[0][tokens].astype(np.float64) * scale)
        x = np.repeat(x[:, None, :], 4, axis=1)
    if nudge:
        placebos = {}

        def moves(name, values):
            if name.startswith(("routed_", "q_")):
                key = f"placebo_{name.removesuffix('.bf16')}.f32"
                placebos[key] = moved_by(widen(values), widen(recorded(name)))

        bits = g53bin.bf16_bits(x)
        step = np.random.default_rng(206).choice([-1, 1], bits.shape)
        moved, _ = half(
            widen(np.where(bits & 0x7FFF, bits + step, bits).astype(np.uint16)),
            w,
            layers,
            c,
            moves,
        )
        last = recorded(f"layer_{layers[-1]}.bf16")
        placebos["placebo.f32"] = moved_by(moved, widen(last))
        # Written together, so that a run that was stopped leaves none.
        for name, error in placebos.items():
            emit(name, error)
        least = None
    else:
        if stage:
            emit("input.bf16", bits)
        x, least = half(x, w, layers, c, emit)
        if stage:
            last = x[-8:].astype(np.float32).sum(1) / 4
            h = block_norm(bf16(last), w.f(P + "norm.weight"))
            emit("normed.bf16", g53bin.bf16_bits(h))
            emit("logits.f32", (h @ w.f("lm_head.weight").T).astype(np.float32))
    data = json.dumps(metadata, sort_keys=True).encode()
    if nudge:
        # The record of the plain run stays, because results name its digest.
        with plain_record.open("xb") as file:
            file.write(plain_data)
        if record.read_bytes() != plain_data:
            raise ValueError(
                "another run wrote the record of the run the nudge repeats"
            )
        record.write_bytes(data)
    else:
        # Created now or not at all, because the calculation leaves time for another file of this name.
        with record.open("xb") as file:
            file.write(data)
    print("reference", hashlib.sha256(data).hexdigest())
    return least


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("pack", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--stage", type=int, choices=(0, 1), required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--input", type=Path)
    p.add_argument("--nudge", action="store_true")
    args = p.parse_args()
    if (args.input is not None) != (args.stage == 1 and not args.nudge):
        p.error("--input goes with --stage 1, except with --nudge")
    text = args.tokens
    if not text[0].isdigit():
        text = Path(text).read_text()
    write(
        args.pack,
        args.output,
        args.stage,
        [int(t) for t in text.split(",")],
        args.manifest_sha256,
        args.input,
        args.nudge,
    )
