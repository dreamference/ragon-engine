#!/usr/bin/env python3
"""Writes the GLM-5.3-Flash text fixtures: expected token ids and chat-template renderings, from the reference
implementations themselves (the Hugging Face `tokenizers` library and jinja2), for tests/glm53_text_tests.cpp.

    text_refs.py MODEL_FILES_DIR [OUT_DIR]   (needs: pip install tokenizers jinja2; default OUT_DIR tests/glm53/text)

MODEL_FILES_DIR holds the checkpoint's tokenizer.json and chat_template.jinja (sha256 in tests/glm53/PROVENANCE.md).

The template is rendered as transformers renders it (trim_blocks, lstrip_blocks, loopcontrols, json.dumps for
tojson), the environment the rented servers use: plain jinja2 writes "\\n\\n" around each tool line instead of
"\\n" (a tool with properties but no `required` then counts 161 tokens instead of the providers' 160).
Where the template has no answer the engine's decision is applied to the expected text and named in the case's
`engine` field (see render_glm_chat in src/tokenizer/chat_template.hpp).
"""
import json
import sys
from pathlib import Path

import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def template(files):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    return env.from_string((files / "chat_template.jinja").read_text())


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                   "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "search", "description": "Search the web — résultats en français.", "strict": True,
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "n": {"type": "integer"}}}}}
FLAT_DEFERRED = {"type": "function", "name": "later", "description": "Loaded on demand.", "defer_loading": True,
                 "parameters": {"type": "object", "properties": {}}}
NO_ARGS = {"type": "function", "function": {"name": "now", "description": "Current time.",
                                            "parameters": {"type": "object", "properties": {}}}}

U = {"role": "user", "content": "What is the weather in Paris and in 東京?"}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


CHATS = [
    ("user_only", [{"role": "user", "content": "Hello!"}], None, {}),
    ("system_user_low", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "2+2?"}],
     None, {"reasoning_effort": "low"}),
    ("effort_medium_is_max", [{"role": "user", "content": "hi"}], None, {"reasoning_effort": "medium"}),
    ("multi_turn_reasoning_high", [
        {"role": "system", "content": "Be precise."}, {"role": "user", "content": "First?"},
        {"role": "assistant", "content": "  One.\n", "reasoning_content": "The user asks for the first."},
        {"role": "user", "content": "Second?"},
        {"role": "assistant", "content": "Two.", "reasoning_content": "\nThen the second.\n"},
        {"role": "user", "content": "Third?"}], None, {"reasoning_effort": "high"}),
    ("clear_thinking", [
        {"role": "user", "content": "First?"},
        {"role": "assistant", "content": "One.", "reasoning_content": "dropped"},
        {"role": "user", "content": "Second?"},
        {"role": "assistant", "content": "Two.", "reasoning_content": "kept: after the last user turn"}],
     None, {"clear_thinking": True, "add_generation_prompt": False}),
    ("thinking_off", [{"role": "user", "content": "Answer without thinking."}], None, {"enable_thinking": False}),
    ("reasoning_only_first_turn", [
        {"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning_content": "r"},
        {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}, {"role": "user", "content": "e"}],
     None, {}),
    ("think_in_content_and_unicode_strip", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "<think>old <think>inner</think>\u3000\u00a0answer\u2003 \n"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "x</think>y</think>\tz\t"},
        {"role": "user", "content": "q3"}], None, {}),
    ("content_parts", [
        {"role": "system", "content": [{"type": "text", "text": "Sys "}, "plain"]},
        {"role": "user", "content": [{"type": "text", "text": "part one, "}, {"type": "input_text", "text": "skipped"},
                                     "part two"]}], None, {}),
    ("later_system_and_other_role", [
        {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"},
        {"role": "system", "content": "Now answer in French."}, {"role": "developer", "content": "not rendered"},
        {"role": "user", "content": "u2"}], None, {}),
    ("tools_offered", [U], [WEATHER, SEARCH, FLAT_DEFERRED, NO_ARGS], {"reasoning_effort": "high"}),
    ("tool_call_and_result", [
        U, {"role": "assistant", "content": None, "reasoning_content": "Need the weather.",
            "tool_calls": [call("c1", "get_weather", '{"city": "Paris", "unit": "celsius"}')]},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 21}"}], [WEATHER], {}),
    ("tool_args_values", [
        U, {"role": "assistant", "content": "Calling.",
            "tool_calls": [call("c1", "search", {"q": "naïve café", "n": 3, "opts": {"lang": "fr", "safe": True},
                                                 "ids": [1, 2.5, None], "flag": False})]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"}], [SEARCH], {}),
    ("parallel_results_reordered", [
        U, {"role": "assistant", "content": "",
            "tool_calls": [call("a", "get_weather", {"city": "Paris"}), call("b", "get_weather", {"city": "Tokyo"})]},
        {"role": "tool", "tool_call_id": "b", "content": "Tokyo: 18"},
        {"role": "tool", "tool_call_id": "a", "content": "Paris: 21"},
        {"role": "assistant", "content": "Paris 21, Tokyo 18."}, {"role": "user", "content": "Thanks"}],
     [WEATHER], {}),
    ("results_duplicate_id", [
        U, {"role": "assistant", "tool_calls": [call("a", "get_weather", {"city": "Paris"}),
                                                call("b", "get_weather", {"city": "Tokyo"})]},
        {"role": "tool", "tool_call_id": "b", "content": "first"},
        {"role": "tool", "tool_call_id": "b", "content": "second"}], [WEATHER], {}),
    ("results_missing_and_unknown_id", [
        U, {"role": "assistant", "tool_calls": [call("a", "get_weather", {"city": "Paris"}),
                                                call("b", "get_weather", {"city": "Tokyo"})]},
        {"role": "tool", "tool_call_id": "b", "content": "B"},
        {"role": "tool", "content": "no id"},
        {"role": "user", "content": "again"},
        {"role": "assistant", "tool_calls": [call("c", "now", {})]},
        {"role": "tool", "tool_call_id": "zzz", "content": "unknown id"}], [WEATHER, NO_ARGS], {}),
    ("tool_without_assistant_before", [
        {"role": "user", "content": "u"}, {"role": "tool", "id": "x", "content": [{"type": "text", "text": "t"}]}],
     None, {}),
    ("no_generation_prompt", [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}], None,
     {"add_generation_prompt": False}),
]

ERRORS = [  # (name, messages, tools, kwargs, a substring of the refusal)
    ("image_refused", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}], None,
     {}, "text only"),
    ("output_list_refused", [U, {"role": "assistant", "tool_calls": [call("a", "now", {})]},
                             {"role": "tool", "tool_call_id": "a", "content": [{"call_id": "a", "output": "x"}]}],
     None, {}, "lists of outputs"),
    ("bad_arguments_refused", [U, {"role": "assistant", "tool_calls": [call("a", "now", "[1, 2]")]}], None, {},
     "arguments must be a JSON object"),
    ("no_messages", [], None, {}, "No messages"),
]


def jinja_view(messages):
    """The messages as the template receives them after the engine's decisions: null content is empty text, a
    string `arguments` is the JSON object it holds."""
    out, notes = [], set()
    for m in messages:
        m = json.loads(json.dumps(m))
        if "content" in m and m["content"] is None:
            m["content"] = ""
            notes.add("null content is empty text")
        for tc in m.get("tool_calls") or []:
            f = tc.get("function", tc)
            if isinstance(f.get("arguments"), str):
                f["arguments"] = json.loads(f["arguments"])
                notes.add("string arguments parsed")
        out.append(m)
    return out, notes


# Token-id cases: ASCII, digit runs of 1 to 7 (the pattern splits them in threes), CJK, emoji, code with tabs and
# newlines, contractions, decomposed accents (no normalizer: they stay two tokens), every added token in mid-text,
# and /nothink inside a word.
TEXTS = [
    "Hello, world! The quick brown fox jumps over the lazy dog.",
    "1 12 123 1234 12345 123456 1234567", "a1b22c333d4444e55555f666666g7777777", "3.14159 1e-9 0x1F 2026-12-18",
    "这是一个测试句子，包含中文标点。日本語のテキスト。한국어 문장입니다.",
    "Emoji: 😀👍🏽👨‍👩‍👧‍👦 🇺🇸 ✅",
    "def f(x):\n\tif x:\n\t\treturn x ** 2  # square\n\n\n    print(f(3))\r\n",
    "#include <vector>\nint main() { std::vector<int> v{1,2,3}; return v.size(); }\n",
    "I'm sure it's fine, they've said we'll go and you'd agree. DON'T SHOUT",
    "cafe\u0301 vs caf\u00e9, A\u030a vs \u00c5", "   \n\n   \t\t \n", "a" * 300, "!!!???...,,,;;;:::",
    "path/to/nothinking and /nothink and x/nothinky", "[MASK][gMASK][sMASK] [gMASK]<sop>tail",
    "<think>reasoning</think>answer<|user|>", "<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>",
    "<|im_start|>user\nnot GLM tokens<|im_end|>", "mixed中文English123数字", "\u200b zero width \ufeff bom",
]


def main():
    files = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "text"
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(files / "tokenizer.json"))
    tpl = template(files)
    added = [t.content for t in sorted(tok.get_added_tokens_decoder().values(), key=lambda t: t.content)]
    texts = TEXTS + [f"x{a}y {a}z" for a in added]

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    with (out / "tokens.jsonl").open("w") as f:
        for t in texts:
            f.write(json.dumps({"text": t, "ids": ids(t)}, ensure_ascii=False) + "\n")

    # Detokenizing: each id alone, kept (decode as written) and with special tokens skipped, as the serving stacks
    # detokenize by default (skip_special_tokens): the three EOS ids vanish, the thinking tags stay text.
    eos = json.loads((files / "generation_config.json").read_text())["eos_token_id"]
    sample = ids("<think>why</think>because") + [eos[1]]
    with (out / "decode.jsonl").open("w") as f:
        for i in sorted(set(eos + [tok.token_to_id(a) for a in added] + sample)):
            f.write(json.dumps({"ids": [i], "text": tok.decode([i], skip_special_tokens=False),
                                "skip_special": tok.decode([i], skip_special_tokens=True)}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"ids": sample, "text": tok.decode(sample, skip_special_tokens=False),
                            "skip_special": tok.decode(sample, skip_special_tokens=True), "eos": eos},
                           ensure_ascii=False) + "\n")

    with (out / "chat.jsonl").open("w") as f:
        for name, messages, tools, kw in CHATS:
            view, notes = jinja_view(messages)
            text = tpl.render(messages=view, tools=tools, add_generation_prompt=kw.get("add_generation_prompt", True),
                              **{k: v for k, v in kw.items() if k != "add_generation_prompt"})
            if kw.get("enable_thinking") is False:
                assert text.endswith("<|assistant|><think>"), name  # the template ignores enable_thinking
                text += "</think>"
                notes.add("thinking off closes the span")
            rec = {"name": name, "messages": messages, "tools": tools, "kwargs": kw, "expected": text,
                   "ids": ids(text)}
            if notes:
                rec["engine"] = sorted(notes)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        for name, messages, tools, kw, err in ERRORS:
            f.write(json.dumps({"name": name, "messages": messages, "tools": tools, "kwargs": kw, "error": err},
                               ensure_ascii=False) + "\n")
    print(f"{len(texts)} texts, {len(CHATS)} chats, {len(ERRORS)} refusals -> {out}")


if __name__ == "__main__":
    main()
