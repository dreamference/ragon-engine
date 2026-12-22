#!/usr/bin/env python3
"""Writes tokenizer.json and cases.json here: prompts and token ids of Qwen3.8-27B from the reference implementations.

    make.py MODEL_FILES_DIR   (needs: pip install tokenizers==0.23.1 jinja2==3.1.6)

MODEL_FILES_DIR holds the checkpoint's own files, which are under the Apache License 2.0:
    tokenizer.json       sha256 0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3
    chat_template.jinja  sha256 c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041

The ids come from the Hugging Face `tokenizers` library on the whole tokenizer.json, once with its own pre-tokenizer
pattern and once with the one Qwen's servers use, which ragon-serve takes by default. The prompts come from jinja2 on
the template, set up as transformers does, after the two changes in PATCHES.

The tokenizer.json written here is the part of the model's file that this corpus can reach: the merges whose result
occurs in a piece of the corpus, in their order, and the tokens under their own ids. One kind is left out: a merge that
the reference never applies here and whose result is four or more letters and nothing else, with the merges that need
that result. Such a fragment can read as somebody's name, and no piece is made of it. A piece therefore gets the tokens
that the whole file gives it, and this script checks that.

The cost: the merges left out compete with the right ones, so the test sees fewer mistakes in the order of merges than
the whole file would show. 371 of 2,296 are left out; taking the first possible merge instead of the best ranked one
then gets 263 of the corpus's 445 pieces wrong, where it would get 265 wrong with all of them.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Regex, Tokenizer, normalizers, pre_tokenizers

SHA256 = {"tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
          "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"}
SERVED_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
                  r"\s*[\r\n]+|\s+(?!\S)|\s+")
# The server's reasoning efforts besides the template's three, and a system message after the first message.
PATCHES = [
    ("    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}\n",
     "    {%- set resolved_reasoning_effort = reasoning_effort|default('medium') %}\n"
     "    {%- if resolved_reasoning_effort in ('max', 'high') %}\n"
     "        {%- set resolved_reasoning_effort = 'xhigh' %}\n"
     "    {%- elif resolved_reasoning_effort == 'minimal' %}\n"
     "        {%- set resolved_reasoning_effort = 'low' %}\n"
     "    {%- endif %}\n"),
    ("            {{- raise_exception('System message must be at the beginning.') }}\n",
     "            {{- '<|im_start|>user\\n<system-reminder>\\n' + content + '\\n</system-reminder><|im_end|>\\n' }}\n"),
]

TEXTS = [
    "Hello, world!", "  leading spaces", "trailing spaces   ", "tabs\tand\nnewlines\r\n\r\nend", "   \n\n   \t\t \n",
    "I'm sure it's fine, they've said we'll go and you'd agree. DON'T SHOUT", "1234567890 3.14159 1e-9 0x1F",
    "def f(x):\n    return x ** 2  # square\n\n\nprint(f(3))\n",
    "fn main() { let s = String::from(\"héllo\"); println!(\"{s}\"); }",
    "SELECT name, COUNT(*) FROM users WHERE age > 30 GROUP BY name;",
    "这是一个测试句子，包含中文标点。", "日本語のテキストとカタカナ、ひらがな。", "한국어 문장입니다.",
    "مرحبا بالعالم، هذا اختبار.", "Привет, мир! Ёлка и щука.", "mixed中文English123数字",
    "नमस्ते दुनिया, यह एक परीक्षण है।", "สวัสดีครับ ที่นี่",  # combining marks: the two patterns differ
    "Emoji: 😀👍🏽👨‍👩‍👧‍👦 🇺🇸 ✅", "Café naïve résumé — “quotes” ‘single’ …",
    "e\u0301 and A\u030a (decomposed), \u00e9 and \u00c5 (composed), \u212b (a singleton)",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n", "text<|endoftext|>more<think>inner</think>",
    "<tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/x\n</parameter>\n</function>\n</tool_call>",
    "almost <|im_start| > and <think", "a" * 40, "ab " * 20, "!!!???...,,,;;;:::",
    "URL https://example.com/path?q=1&r=two#frag and email a.b@c.org", "\u200b zero width \ufeff bom",
    "internationalization unbelievably misunderstanding antidisestablishmentarianism",
]


def tool(name, description, properties, required=None):
    """A tool as the server hands it to the template, whatever the request left out."""
    parameters = {"type": "object", "properties": properties} | ({"required": required} if required else {})
    function = {"description": description, "name": name, "parameters": parameters, "strict": False}
    return {"type": "function", "function": function, "defer_loading": None}


def call(number, name, **arguments):
    return {"id": f"call_{number}", "type": "function", "function": {"name": name, "arguments": arguments}}


def user(text):
    return {"role": "user", "content": text}


def system(text):
    return {"role": "system", "content": text}


TOOLS = [tool("shell", "Run a command", {"command": {"type": "array", "items": {"type": "string"}},
                                         "workdir": {"type": "string"}}, ["command"]),
         tool("apply_patch", "Edit files — UTF-8 ✓ <now>", {"input": {"type": "string"}})]
AGENT = [system("  You are a coding agent.  "), user("run ls"),
         {"role": "assistant", "content": "", "reasoning_content": "I will run ls.",
          "tool_calls": [call(1, "shell", command=["ls", "-la"], workdir="/tmp")]},
         {"role": "tool", "tool_call_id": "call_1", "content": "a.txt\nb.txt"},
         {"role": "assistant", "content": "Two files.", "reasoning_content": "Done."}, user("thanks")]
PARALLEL = [user("do two things"),
            {"role": "assistant", "content": "Doing both.", "tool_calls": [
                call(1, "shell", command=["pwd"]), call(2, "apply_patch", input="*** Begin Patch\n*** End Patch")]},
            {"role": "tool", "tool_call_id": "call_1", "content": "/w"},
            {"role": "tool", "tool_call_id": "call_2", "content": "ok"}]
# name: messages, tools, template arguments
CHATS = {
    "one message": ([user("Hello")], None, {}),
    "system message": ([system("  You are a coding agent.  "), user("List files")], None, {}),
    "text parts": ([{"role": "user", "content": [{"type": "text", "text": "part one, "},
                                                 {"type": "text", "text": "第二部分"}]}], None, {}),
    "every text": ([user("\n".join(TEXTS)), {"role": "assistant", "content": "Yes."}, user(TEXTS[5])], None, {}),
    "later system message": ([system("first"), user("q"), system("later"), user("q2")], None, {}),
    "tools": ([user("List files")], TOOLS, {}),
    "tool call and result": (AGENT, TOOLS, {}),
    "parallel tool calls": (PARALLEL, TOOLS, {}),
    "calls without tools": (PARALLEL, None, {}),
    "earlier thinking dropped": (AGENT, None, {"preserve_thinking": False}),
    "thinking off": (AGENT, TOOLS, {"enable_thinking": False}),
    **{f"effort {effort}": ([system("sys"), user("Hello")], None, {"reasoning_effort": effort})
       for effort in ("minimal", "low", "medium", "high", "xhigh", "max")},
}


def reference_template(source: str):
    """The template in the environment transformers renders it in."""
    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    for old, new in PATCHES:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    return env.from_string(source)


def split(pattern: str):
    return pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pattern), "isolated"),
                                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])


def applied(pieces, merges: list) -> set:
    """The merges that byte-pair encoding applies to `pieces`: at each step the best ranked one, leftmost first."""
    rank, used = {merge: i for i, merge in enumerate(merges)}, set()
    for piece in pieces:
        symbols = list(piece)
        while possible := [(rank[pair], i) for i in range(len(symbols) - 1)
                           if (pair := " ".join(symbols[i:i + 2])) in rank]:
            best, i = min(possible)
            used.add(merges[best])
            symbols[i:i + 2] = ["".join(symbols[i:i + 2])]
    return used


def reachable(full: dict, texts, splits) -> dict:
    """The tokenizer.json with the merges that `texts` can reach, without those the docstring above leaves out."""
    nfc, pieces, inside = normalizers.NFC(), set(), set()
    added = "|".join(re.escape(token["content"]) for token in full["added_tokens"])
    for part in {part for text in texts for part in re.split(added, text)}:
        for pre in splits:
            for piece, _ in pre.pre_tokenize_str(nfc.normalize_str(part)):
                pieces.add(piece)
                inside.update(piece[i:j] for i in range(len(piece)) for j in range(i + 1, len(piece) + 1))
    model = full["model"]
    used, merges = applied(pieces, model["merges"]), []
    tokens = {token for token in model["vocab"] if len(token) == 1}
    for merge in model["merges"]:
        result = merge.replace(" ", "")
        fragment = len(result) >= 4 and result.isascii() and result.isalpha() and merge not in used
        if result in inside and not fragment and tokens.issuperset(merge.split(" ")):
            merges.append(merge)
            tokens.add(result)
    vocab = {token: i for token, i in model["vocab"].items() if token in tokens}
    return full | {"model": model | {"vocab": vocab, "merges": merges}}


def main():
    files, here = Path(sys.argv[1]), Path(__file__).parent
    for name, digest in SHA256.items():
        assert hashlib.sha256((files / name).read_bytes()).hexdigest() == digest, f"another {name}"
    full = json.loads((files / "tokenizer.json").read_text())
    own_pattern = full["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    template = reference_template((files / "chat_template.jinja").read_text())
    chats = [{"name": name, "messages": messages, "tools": tools, "kwargs": kwargs,
              "prompt": template.render(messages=messages, tools=tools, add_generation_prompt=True, **kwargs)}
             for name, (messages, tools, kwargs) in CHATS.items()]
    splits = {"served": split(SERVED_PATTERN), "own": split(own_pattern)}
    everything = TEXTS + [chat["prompt"] for chat in chats]
    small = reachable(full, everything, splits.values())
    out = here / "tokenizer.json"
    out.write_text(json.dumps(small, ensure_ascii=False, separators=(",", ":")) + "\n")
    ids = {}
    for name, pre in splits.items():
        ids[name] = []
        whole, part = Tokenizer.from_file(str(files / "tokenizer.json")), Tokenizer.from_file(str(out))
        whole.pre_tokenizer = part.pre_tokenizer = pre
        for text in everything:
            reference = whole.encode(text, add_special_tokens=False)
            ids[name].append(reference.ids)
            # By their text: `tokenizers` renumbers the added tokens of a file whose vocabulary has gaps.
            assert part.encode(text, add_special_tokens=False).tokens == reference.tokens, text
    texts = [{"text": text, "ids": served, "own_pattern_ids": own}
             for text, served, own in zip(TEXTS, ids["served"], ids["own"])]
    assert any(case["ids"] != case["own_pattern_ids"] for case in texts)
    for chat, served in zip(chats, ids["served"][len(TEXTS):]):
        chat["ids"] = served
    lines = lambda cases: ",\n".join(json.dumps(case, ensure_ascii=False) for case in cases)
    (here / "cases.json").write_text(f'{{"texts": [\n{lines(texts)}\n],\n"chats": [\n{lines(chats)}\n]}}\n')
    print(len(small["model"]["vocab"]), "tokens,", len(small["model"]["merges"]), "merges")


if __name__ == "__main__":
    main()
