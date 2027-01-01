"""Generate a small target whose greedy answer is known and is read from the cached prompt, and a drafter for it.

A prompt holds records such as "<A:B>", one token each, scattered through filler. The answer walks them from A: the
attention layer of the target looks up the record whose key is the last symbol and writes that record's value, so every
answer token needs a key and a value from the page of the KV cache that holds its record.

Of two records for one key the target takes the one that does not lead back to the symbol it came from. Only the state
of a Gated DeltaNet layer knows that symbol, so one step missing from the recurrent state turns the walk around. `walk`
gives the text in both cases.

The drafter proposes from a table of two guesses per symbol, whatever the prompt says, so a prompt decides how often it
is right.
"""

import itertools
import json
import math
import random
import struct
from pathlib import Path

SYMBOLS = "ABCDEFGHIJKLMNOP"
END = "."  # a record's value that ends the answer
SPECIAL = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|image_pad|>", "<|endoftext|>", "<|draft|>"]
EOS, THINK_END, DRAFT = 257, 259, 262
STOP_LINE = ".\n"  # one token more in a model with a tag (write_target): what an answer's end writes there
RECORDS = [f"<{key}:{value}>" for key in SYMBOLS for value in SYMBOLS + END]
VOCAB = 640
LINE = 256 + len(SPECIAL) + len(RECORDS)  # the id of STOP_LINE
HIDDEN, INTERMEDIATE = 1024, 1024  # the RMSNorm kernels take widths divisible by 1024
HEAD_DIM, QUERY_HEADS = 256, 6  # the attention kernel groups six query heads per key/value head
LINEAR_HEADS, LINEAR_DIM = 48, 128  # the kernel of the DeltaNet gates takes 48 heads
# Where the residual stream keeps the symbol to look up, a record's key and value, the answer, the drafter's flag, and
# the mark of a symbol.
QUERY, KEY, VALUE, ANSWER, FLAG, WRITTEN = 0, 16, 32, 64, 96, 97
TAG = 113  # set by what "</think>" follows (write_target)
TRAP = 112  # set by the trap symbol alone (write_target); the last norm makes it about 1e38, so four times it overflows
MATCH = 128  # the head dimension the lookup compares; past the rotary ones, so position does not matter
ONE, MINUS_ONE = 0x38, 0xB8  # in FP8 E4M3


def prompt(records, length: int, seed: int, before: str = "") -> str:
    """The records in a random order, spread evenly over `length` tokens of filler. `before`: see walk."""
    rng = random.Random(seed)
    records = list(records)
    rng.shuffle(records)
    text, step = [], length // len(records)
    for key, value in records:
        text.append(f"<{key}:{value}>" + "".join(rng.choices("abcdefgh ", k=step - 1)))
    return "".join(text) + before + "\n"


def walk(records, tokens: int, before: str = "") -> str:
    """The answer: at most `tokens` symbols from A on, as if the walk had come to A from the symbol `before`."""
    path = [before, SYMBOLS[0]]
    while len(path) < tokens + 2:
        choices = [value for key, value in records if key == path[-1]]
        if len(choices) > 1:
            choices.remove(path[-2])
        choice, = choices
        if choice == END:
            break
        path.append(choice)
    return "".join(path[2:])


def cycle(seed: int) -> list:
    """Records that lead through all the symbols and back to A."""
    order = list(SYMBOLS[1:])
    random.Random(seed).shuffle(order)
    order = [SYMBOLS[0], *order]
    return list(zip(order, order[1:] + order[:1]))


def guesses(symbol: str, step: int = 1) -> tuple:
    """The drafter's first and second guess after `symbol`."""
    at = SYMBOLS.index(symbol)
    return SYMBOLS[(at + step) % 16], SYMBOLS[(at - step) % 16]


class Tensors:
    def __init__(self):
        self.header, self.data = {}, bytearray()

    def add(self, name, dtype, shape, contents):
        start = len(self.data)
        self.data += contents
        self.header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(self.data)]}

    def bf16(self, name, shape, values=None):
        """Zeros, but for `values`: flat index to value."""
        contents = bytearray(2 * math.prod(shape))
        for index, value in (values or {}).items():
            contents[2 * index:2 * index + 2] = struct.pack("<f", value)[2:]
        self.add(name, "BF16", shape, contents)

    def fp8(self, name, shape, scale, codes):
        """An FP8 projection, its codes times `scale`: a dict of flat index to code (else zero), or all the bytes."""
        if isinstance(codes, dict):
            sparse, codes = codes, bytearray(math.prod(shape))
            for index, code in sparse.items():
                codes[index] = code
        self.add(name + ".weight", "F8_E4M3", shape, codes)
        self.add(name + ".weight_scale", "F32", [1], struct.pack("<f", scale))
        self.add(name + ".input_scale", "F32", [1], struct.pack("<f", 1.0))

    def zero_nvfp4(self, name, rows, cols):
        self.add(name + ".weight", "U8", [rows, cols // 2], bytes(rows * cols // 2))
        self.add(name + ".weight_scale", "F8_E4M3", [rows, cols // 16], bytes([ONE]) * (rows * cols // 16))
        for suffix in (".weight_scale_2", ".input_scale"):
            self.add(name + suffix, "F32", [1], struct.pack("<f", 1.0))

    def write(self, directory: Path, holes: dict = {}):
        """`holes`: name to shape of BF16 tensors of zeros that take no space in memory or on disk."""
        end = len(self.data)
        for name, shape in holes.items():
            self.header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [end, end + 2 * math.prod(shape)]}
            end += 2 * math.prod(shape)
        encoded = json.dumps(self.header).encode()
        encoded += b" " * ((8 - len(encoded)) % 16)  # the tensors start on 16 bytes: a Mac reads them in place
        with (directory / "model.safetensors").open("wb") as stream:
            stream.write(struct.pack("<Q", len(encoded)))
            stream.write(encoded)
            stream.write(self.data)
            stream.truncate(8 + len(encoded) + end)


def write_tokenizer(directory: Path, more: tuple = ()) -> None:
    # GPT-2's byte alphabet without merges: a byte is its own token, so ord() is a symbol's id.
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    remap = {byte: 256 + i for i, byte in enumerate(sorted(set(range(256)) - direct))}
    # Text in `more` is an added token; bytes, which may end inside a character, are one of the model's own.
    added = [(token, True) for token in SPECIAL] + [(token, False) for token in (*RECORDS, *more)]
    vocab = {bytes([byte]): byte for byte in range(256)} | {token: 256 + i for i, (token, _) in enumerate(added) if isinstance(token, bytes)}
    (directory / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": {"".join(chr(remap.get(byte, byte)) for byte in token): i for token, i in vocab.items()}, "merges": []},
        "added_tokens": [{"id": 256 + i, "content": token, "special": special}
                         for i, (token, special) in enumerate(added) if isinstance(token, str)],
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "(?s).+"}},
    }))


def write_config(directory: Path, max_context: int, vocab: int, eos: int, layers: list) -> None:
    (directory / "config.json").write_text(json.dumps({
        "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE, "num_hidden_layers": len(layers), "vocab_size": vocab,
        "num_attention_heads": QUERY_HEADS, "num_key_value_heads": 1, "head_dim": HEAD_DIM,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
        "linear_num_key_heads": LINEAR_HEADS, "linear_num_value_heads": LINEAR_HEADS, "linear_key_head_dim": LINEAR_DIM,
        "linear_value_head_dim": LINEAR_DIM, "linear_conv_kernel_dim": 4,
        "layer_types": layers, "eos_token_id": eos,
        "max_position_embeddings": max_context,
    }))


def add_block(t: Tensors, layer: str) -> None:
    """A layer's norms, which only normalize, and an MLP that adds nothing."""
    for name in ("input_layernorm", "post_attention_layernorm"):
        t.bf16(layer + name + ".weight", [HIDDEN])
    for name, rows, cols in (("gate_proj", INTERMEDIATE, HIDDEN), ("up_proj", INTERMEDIATE, HIDDEN),
                             ("down_proj", HIDDEN, INTERMEDIATE)):
        t.bf16(layer + "mlp." + name + ".weight", [rows, cols])


def add_blank_attention(t: Tensors, layer: str) -> None:
    """A full-attention layer that adds nothing."""
    width = QUERY_HEADS * HEAD_DIM
    for name in ("q_norm", "k_norm"):
        t.bf16(layer + "self_attn." + name + ".weight", [HEAD_DIM])
    for name, rows, cols in (("q_proj", 2 * width, HIDDEN), ("k_proj", HEAD_DIM, HIDDEN), ("v_proj", HEAD_DIM, HIDDEN),
                             ("o_proj", HIDDEN, width)):
        t.fp8(layer + "self_attn." + name, [rows, cols], 1.0, {})


def write_blank(directory: Path, max_context: int, vocab: int, eos: int) -> None:
    """A target of zeros with one full-attention layer, for tests that look only at the prompt; without a tokenizer."""
    write_config(directory, max_context, vocab, eos, ["full_attention"])
    t = Tensors()
    t.bf16("model.norm.weight", [HIDDEN])
    layer = "model.layers.0."
    add_block(t, layer)
    add_blank_attention(t, layer)
    t.write(directory, holes={"model.embed_tokens.weight": [vocab, HIDDEN], "lm_head.weight": [vocab, HIDDEN]})


def word_ids(words: dict) -> dict:
    """The ids of write_target's `words`, by symbol: they follow STOP_LINE's."""
    ids = itertools.count(LINE + 1)
    return {symbol: EOS if text is None else next(ids) for symbol, text in words.items()}


def write_target(directory: Path, max_context: int, twins: str = "", trap: str = "", tag: tuple = (), then: str = "A",
                 words: dict | None = None, blank_around: bool = False, metal: bool = False,
                 lighter_twins: str = "") -> None:
    """`twins`: another spelling of each symbol with the same embedding and output weight. `lighter_twins`: spellings
    whose output weight is 7/8 of the original. `trap`: the symbol after which "!" scores minus infinity. `tag`: the
    tokens that "</think>" follows. The walk then goes on as from `then`, and an answer's end is a token of its own that
    ends the line, STOP_LINE, in place of the end of the turn. `words`: for a symbol the text of the token that is
    written for it, or None for the end of the turn. `blank_around`: the attention layer stands between two others that
    add nothing."""
    ids = word_ids(words or {})
    directory.mkdir(parents=True, exist_ok=True)
    write_tokenizer(directory, (STOP_LINE, *filter(None, (words or {}).values())) if tag else ())
    write_config(directory, max_context, VOCAB, EOS, ["linear_attention", *["full_attention"] * (3 if blank_around else 1)])
    t = Tensors()
    answers = [ids.get(symbol, ord(symbol)) for symbol in SYMBOLS] + [LINE if tag else EOS]

    pairs = [(ord(twin), i) for i, twin in enumerate(twins)]
    embedding = {}
    for token, i in [*((token, i) for i, token in enumerate(answers[:-1])), *pairs, (ord("\n"), 0), *([(THINK_END, SYMBOLS.index(then))] if tag else [])]:  # "\n" stands for A
        embedding[token * HIDDEN + QUERY + i] = embedding[token * HIDDEN + WRITTEN] = 1.0
    for i in range(len(RECORDS)):
        key, value = divmod(i, len(answers))
        row = (256 + len(SPECIAL) + i) * HIDDEN
        embedding[row + KEY + key] = embedding[row + VALUE + value] = 1.0
    # The drafter sees only this row for each position it drafts: all sixteen symbols alike, and its flag.
    embedding.update({DRAFT * HIDDEN + at: 1.0 for at in [*range(ANSWER, ANSWER + 16), FLAG]})
    embedding.update({token * HIDDEN + TAG: 1.0 for token in tag})
    if trap:
        embedding[ord(trap) * HIDDEN + TRAP] = 1.0
    t.bf16("model.embed_tokens.weight", [VOCAB, HIDDEN], embedding)
    t.bf16("model.norm.weight", [HIDDEN], {TRAP: 1e37} if trap else {})
    t.bf16("lm_head.weight", [VOCAB, HIDDEN], {token * HIDDEN + ANSWER + i: 1.0 for i, token in enumerate(answers)}
           | {token * HIDDEN + ANSWER + i: (0.875 if chr(token) in lighter_twins else 1.0) for token, i in pairs}
           | ({ord("!") * HIDDEN + TRAP: -4.0} if trap else {})
           # The drafter shares this head: its flag gives the tag and the line's end the score of a symbol.
           | ({THINK_END * HIDDEN + TAG: 8.0, THINK_END * HIDDEN + FLAG: 1.0, LINE * HIDDEN + FLAG: 1.0} if tag else {}))
    for layer in range(4 if blank_around else 2):
        add_block(t, f"model.layers.{layer}.")
    for layer in (1, 3) if blank_around else ():
        add_blank_attention(t, f"model.layers.{layer}.")

    # Where the walk came from, in the first DeltaNet head. Every symbol has the same key and query, so its value takes
    # nine tenths of the state from the ones before it. The output gate is shut for the last symbol itself.
    linear, width = "model.layers.0.linear_attn.", LINEAR_HEADS * LINEAR_DIM
    query, key, value = 0, width, 2 * width
    t.fp8(linear + "in_proj_qkv", [3 * width, HIDDEN], 1.0,
          {query * HIDDEN + WRITTEN: ONE, key * HIDDEN + WRITTEN: ONE}
          | {(value + i) * HIDDEN + QUERY + i: ONE for i in range(16)})
    t.fp8(linear + "in_proj_z", [width, HIDDEN], 1.0,
          {i * HIDDEN + WRITTEN: ONE for i in range(16)} | {i * HIDDEN + QUERY + i: MINUS_ONE for i in range(16)})
    # About 0.4 off the answer that leads back, of the 0.5 that each of two records adds.
    t.fp8(linear + "out_proj", [HIDDEN, width], 1 / 64, {(ANSWER + i) * width + i: MINUS_ONE for i in range(16)})
    t.bf16(linear + "in_proj_a.weight", [LINEAR_HEADS, HIDDEN])
    t.bf16(linear + "in_proj_b.weight", [LINEAR_HEADS, HIDDEN], {WRITTEN: 0.1})
    t.bf16(linear + "conv1d.weight", [3 * width, 1, 4], {4 * row + 3: 1.0 for row in range(3 * width)})
    t.bf16(linear + "A_log", [LINEAR_HEADS], dict.fromkeys(range(LINEAR_HEADS), -20.0))  # no decay
    t.bf16(linear + "dt_bias", [LINEAR_HEADS])
    t.bf16(linear + "norm.weight", [LINEAR_DIM], dict.fromkeys(range(LINEAR_DIM), 1.0))

    # The lookup, the same in all six heads. A match scores 16 after the norms, anything else 0.
    attention, width = f"model.layers.{2 if blank_around else 1}.self_attn.", QUERY_HEADS * HEAD_DIM
    t.bf16(attention + "q_norm.weight", [HEAD_DIM])
    t.bf16(attention + "k_norm.weight", [HEAD_DIM])
    t.fp8(attention + "q_proj", [2 * width, HIDDEN], 1.0,  # each head's query, then its gate (zero: a half)
          {(head * 2 * HEAD_DIM + MATCH + i) * HIDDEN + QUERY + i: ONE
           for head in range(QUERY_HEADS) for i in range(16)})
    t.fp8(attention + "k_proj", [HEAD_DIM, HIDDEN], 1.0, {(MATCH + i) * HIDDEN + KEY + i: ONE for i in range(16)})
    t.fp8(attention + "v_proj", [HEAD_DIM, HIDDEN], 1.0, {i * HIDDEN + VALUE + i: ONE for i in range(17)})
    t.fp8(attention + "o_proj", [HIDDEN, width], 1 / 64,
          {(ANSWER + i) * width + head * HEAD_DIM + i: ONE for head in range(QUERY_HEADS) for i in range(17)})
    if metal:
        from tiny_checkpoint import metal_tensor_names
        t.header = metal_tensor_names(t.header)
    t.write(directory)


def write_drafter(directory: Path, twins: str = "", tag: str = "", then: str = "A",
                  words: dict | None = None, step: int = 1) -> None:
    """One layer of zeros: what it proposes is the two guesses in the selector's codebooks. `twins`: see write_target.
    `tag`: a symbol after which it proposes the end of the line, then "</think>", then the walk from `then`.
    `words`: see write_target. `step`: see guesses."""
    ids = {symbol: ord(symbol) for symbol in SYMBOLS} | word_ids(words or {})
    directory.mkdir(parents=True, exist_ok=True)
    head_dim, heads, rank, groups = 128, 4, 256, HIDDEN // 16
    (directory / "config.json").write_text(json.dumps({
        "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE, "num_hidden_layers": 1, "num_attention_heads": heads,
        "num_key_value_heads": 1, "head_dim": head_dim, "sliding_window": 2048, "is_causal": False,
        "layer_types": ["sliding_attention"],
        "dflash_config": {"block_size": 8, "mask_token_id": DRAFT, "conv_kernel_size": 2, "conv_group_size": 16,
                          "selector_rank": rank, "selector_top_k": 16, "target_layer_ids": [1]},
    }))
    t = Tensors()
    ones = dict.fromkeys(range(HIDDEN), 1.0)
    t.bf16("fc.weight", [HIDDEN, HIDDEN])
    t.bf16("hidden_norm.weight", [HIDDEN], ones)
    t.bf16("norm.weight", [HIDDEN], ones)
    layer = "layers.0."
    t.bf16(layer + "input_layernorm.weight", [HIDDEN], ones)
    t.bf16(layer + "post_attention_layernorm.weight", [HIDDEN], ones)
    t.bf16(layer + "self_attn.q_norm.weight", [head_dim])
    t.bf16(layer + "self_attn.k_norm.weight", [head_dim])
    for name, rows, cols in (("self_attn.q_proj", heads * head_dim, HIDDEN), ("self_attn.k_proj", head_dim, HIDDEN),
                             ("self_attn.v_proj", head_dim, HIDDEN), ("self_attn.o_proj", HIDDEN, heads * head_dim),
                             ("mlp.gate_proj", INTERMEDIATE, HIDDEN), ("mlp.up_proj", INTERMEDIATE, HIDDEN),
                             ("mlp.down_proj", HIDDEN, INTERMEDIATE)):
        t.zero_nvfp4(layer + name, rows, cols)
    for name in ("attention_conv", "mlp_conv"):
        t.bf16(layer + name + ".kernel_projection.weight", [4 * groups, HIDDEN])
        t.bf16(layer + name + ".base_kernel", [2, 2, HIDDEN])
    # A candidate's score after a symbol: its column for that symbol, times the flag (about 8 after the norm).
    before, after = {ord("\n") * rank: 1.0}, {}
    for i, symbol in enumerate(SYMBOLS):
        before[ids[symbol] * rank + i] = 1.0
        for guess, score in zip(guesses(symbol, step), (1.0, 0.9)):
            after[ids[guess] * rank + i] = score
    if tag:
        after[LINE * rank + SYMBOLS.index(tag)] = 1.1
        before[LINE * rank + 16] = after[THINK_END * rank + 16] = 2.0
        before[THINK_END * rank + SYMBOLS.index(then)] = 1.0
    before.update({ord(twin) * rank + i: 1.0 for i, twin in enumerate(twins)})
    t.bf16("candidate_selector.hidden_projection.weight", [rank, HIDDEN],
           {row * HIDDEN + FLAG: 1.0 for row in range(rank)})
    t.bf16("candidate_selector.predecessor_codebook", [VOCAB, rank], before)
    t.bf16("candidate_selector.successor_codebook", [VOCAB, rank], after)
    t.write(directory)


def write_metal_models(root, context, *, tag, draft_tag="", words=None):
    """The target and its drafter with the tensor names and numerical settings the Metal loader reads."""
    write_target(root, context, tag=tag, words=words, metal=True)
    write_drafter(root / "drafter", tag=draft_tag, words=words)
    for directory in (root, root / "drafter"):
        file = directory / "config.json"
        config = {"rope_parameters": {"rope_theta": 10000.0}, **json.loads(file.read_text()), "rms_norm_eps": 1e-6}
        file.write_text(json.dumps(config))
    return root
