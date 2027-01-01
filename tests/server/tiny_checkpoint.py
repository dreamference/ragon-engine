"""Generate a one-layer checkpoint with a deterministic greedy continuation."""

import json
import math
import struct
from pathlib import Path


TOOL_CALL = ["<tool_call>\n", "<function=lookup>\n<parameter=key>\n",
             "sample\n</parameter>\n</function>\n</tool_call>"]


def metal_tensor_names(header):
    return {("model.language_model." + name[6:] if name.startswith("model.") else name): info
            for name, info in header.items()}


def write_checkpoint(directory: Path, *, tool_call: bool = False, recall: bool = False,
                     context: int | None = None, pieces: list[str] = TOOL_CALL, metal: bool = False) -> None:
    """The greedy reply is "OK"; with `tool_call` one call of `lookup`, a token for each of `pieces`; with `recall` the letter, A or B, that the
    whole prompt holds more of, so a reply read from the wrong or a shortened history differs. `context` is the
    model's context length (256, or 2048 with `tool_call`)."""
    # Fused prefill RMSNorm requires widths divisible by 1024.
    hidden, intermediate, vocab = 1024, 1024, 384
    # The attention kernel groups six query heads per key/value head.
    head_dim, query_heads, kv_heads = 256, 6, 1
    query_width, kv_width = query_heads * head_dim, kv_heads * head_dim
    special = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|image_pad|>", "<|endoftext|>"]
    end = 257
    config = {
        "hidden_size": hidden, "intermediate_size": intermediate, "num_hidden_layers": 1,
        "vocab_size": vocab, "num_attention_heads": query_heads, "num_key_value_heads": kv_heads,
        "head_dim": head_dim, "linear_num_key_heads": 1, "linear_num_value_heads": 1,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
        "layer_types": ["full_attention"], "eos_token_id": end,
        "max_position_embeddings": context or (2048 if tool_call else 256),
    }
    if metal:
        config.update(rms_norm_eps=1e-6, rope_parameters={"rope_theta": 10000.0})
    (directory / "config.json").write_text(json.dumps(config))
    # GPT-2 byte alphabet; keep byte values as IDs so ASCII O and K have known rows.
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    remap = {byte: 256 + i for i, byte in enumerate(sorted(set(range(256)) - direct))}
    tokens = {chr(remap.get(byte, byte)): byte for byte in range(256)}
    tokenizer = {
        "model": {"type": "BPE", "vocab": tokens, "merges": []},
        "added_tokens": [{"id": 256 + i, "content": token, "special": True}
                         for i, token in enumerate(special)],
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "(?s).+"}},
    }
    continuation = [ord("O"), ord("K")]
    if tool_call:
        first = 256 + len(special)
        continuation = list(range(first, first + len(pieces)))
        tokenizer["added_tokens"].extend({"id": i, "content": piece, "special": False}
                                         for i, piece in zip(continuation, pieces))
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer))

    header, data = {}, bytearray()

    def tensor(name, dtype, shape, contents):
        start = len(data)
        data.extend(contents)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(data)]}

    def bf16(name, shape, ones=(), strong=()):
        contents = bytearray(2 * math.prod(shape))
        for indices, value in ((ones, 0x3F80), (strong, 0x4280)):  # 1.0 and 64.0
            for index in indices:
                struct.pack_into("<H", contents, index * 2, value)
        tensor(name, "BF16", shape, contents)

    # The zero attention and MLP projections preserve each embedding on the residual path (`recall` fills V and O).
    # Each generated token selects the next state through its residual embedding.
    states = {token: i for i, token in enumerate(continuation, start=1)}
    embedding = [row * hidden + states.get(row, 0) for row in range(vocab)]
    head = [token * hidden + i for i, token in enumerate([*continuation, end])]
    strong_head, values, outputs = [], [], []
    if recall:
        # Queries and keys stay zero, so attention is the mean of the values over every position of the history.
        # A letter's embedding is (seen, stop): the values carry `seen` to the letter's `reply` direction, which
        # its lm_head row reads; `stop` on the last token ends the reply after one letter.
        letters, seen, reply, stop = [ord("A"), ord("B")], [10, 11], [20, 21], 30
        embedding = [row * hidden for row in range(vocab) if row not in letters]
        embedding += [token * hidden + i for token, own in zip(letters, seen) for i in (own, stop)]
        head = [token * hidden + i for token, i in zip(letters, reply)]
        strong_head = [end * hidden + stop]
        values = [row * hidden + i for row, i in enumerate(seen)]
        outputs = [i * query_width + column for column, i in enumerate(reply)]
    bf16("model.embed_tokens.weight", [vocab, hidden], embedding)
    bf16("model.norm.weight", [hidden], range(hidden))
    bf16("lm_head.weight", [vocab, hidden], head, strong_head)
    layer = "model.layers.0."
    for name, width in (("input_layernorm", hidden), ("post_attention_layernorm", hidden),
                        ("self_attn.q_norm", head_dim), ("self_attn.k_norm", head_dim)):
        bf16(layer + name + ".weight", [width], range(width))
    for name, rows, cols in (("gate_proj", intermediate, hidden), ("up_proj", intermediate, hidden),
                             ("down_proj", hidden, intermediate)):
        bf16(layer + "mlp." + name + ".weight", [rows, cols])
    for name, rows, cols, ones in (("q_proj", 2 * query_width, hidden, ()), ("k_proj", kv_width, hidden, ()),
                                   ("v_proj", kv_width, hidden, values), ("o_proj", hidden, query_width, outputs)):
        prefix = layer + "self_attn." + name
        contents = bytearray(rows * cols)
        for index in ones:
            contents[index] = 0x38  # 1.0 in F8_E4M3
        tensor(prefix + ".weight", "F8_E4M3", [rows, cols], contents)
        for suffix in (".weight_scale", ".input_scale"):
            tensor(prefix + suffix, "F32", [1], struct.pack("<f", 1.0))
    encoded = json.dumps(metal_tensor_names(header) if metal else header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with (directory / "model.safetensors").open("wb") as stream:
        stream.write(struct.pack("<Q", len(encoded)))
        stream.write(encoded)
        stream.write(data)
