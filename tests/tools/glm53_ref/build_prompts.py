#!/usr/bin/env python3
"""Build the fixed 60-prompt reference set for GLM-5.3-Flash.

20 short, 20 code, 10 long-context (3K..32K tokens: public-domain books from Project Gutenberg with the
Gutenberg header/footer removed, and the public engine source at commit fd37dc3), 10 tool prompts with a
forced (named) tool call. Every prompt is rendered with the model's published chat template
(chat_template.jinja) for each reasoning effort in the environment transformers renders it in (trim_blocks,
lstrip_blocks), as both rented providers do, and tokenized with the published tokenizer.json.

usage: build_prompts.py <adv-ref dir> <gutenberg dir> <engine clone> <out.jsonl>
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import render_jinja_template

EFFORTS = ("low", "high")

SHORT = [
    "What is 17 * 23? Answer with the number only.",
    "Name the capital of Australia in one word.",
    "Give three prime numbers between 50 and 70, separated by commas.",
    "What is the boiling point of water at sea level in degrees Fahrenheit?",
    "Translate 'good morning' into French.",
    "Spell the word 'necessary' backwards.",
    "If a train travels 120 km in 1.5 hours, what is its average speed in km/h?",
    "Which planet in our solar system has the most moons known as of 2020? One word.",
    "Convert the binary number 101101 to decimal.",
    "What is the chemical symbol for tungsten?",
    "Sort these words alphabetically: pear, apple, mango, banana.",
    "How many sides does a dodecagon have?",
    "Write the next number in the sequence 2, 6, 12, 20, 30, ...",
    "What is the square root of 1764?",
    "Name the author of 'Pride and Prejudice'.",
    "Give a synonym of 'rapid' that starts with the letter s.",
    "What is 15% of 260?",
    "In which year did the first human land on the Moon?",
    "Is 221 a prime number? Answer yes or no and give one factor if not.",
    "Write a haiku about autumn rain.",
]

CODE = [
    "Write a Python function `is_palindrome(s: str) -> bool` that ignores case and non-alphanumeric characters.",
    "Write a C function that reverses a null-terminated string in place.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Explain what this Python code prints and why:\n\n```python\nx = [1, 2, 3]\ny = x\ny.append(4)\nprint(x)\n```",
    "Write a Rust function `fn gcd(a: u64, b: u64) -> u64` using the Euclidean algorithm.",
    "Write a SQL query that returns the five customers with the highest total order amount from tables "
    "customers(id, name) and orders(id, customer_id, amount).",
    "Write a Python function that merges two sorted lists into one sorted list without using sort().",
    "Find the bug in this function and fix it:\n\n```python\ndef mean(xs):\n    total = 0\n    for x in xs:\n"
    "        total += x\n    return total / len(xs) - 1\n```",
    "Write a bash one-liner that counts the lines of all .py files under the current directory.",
    "Write a JavaScript function that debounces another function by a given number of milliseconds.",
    "Write a Python class `Stack` with push, pop and peek methods that raise IndexError when empty.",
    "Write a C++ function template `clamp_value` that clamps a value between a lower and an upper bound.",
    "Write a Python generator that yields the prime numbers below a given limit using a sieve.",
    "What is the time complexity of binary search, and why? Answer in two sentences.",
    "Write a Go function that reads a file and returns the number of words in it.",
    "Write a regular expression that matches an ISO 8601 date like 2024-03-15, and explain each part.",
    "Write a Python function `flatten(nested)` that flattens arbitrarily nested lists.",
    "Rewrite this loop as a list comprehension:\n\n```python\nresult = []\nfor i in range(10):\n"
    "    if i % 3 == 0:\n        result.append(i * i)\n```",
    "Write a Python function that checks whether a string of brackets ()[]{} is balanced.",
    "Write a minimal Makefile that builds `app` from main.c and util.c with gcc and has a clean target.",
]

TOOLS = {
    "get_weather": {"name": "get_weather", "description": "Get the current weather for a city.",
                    "parameters": {"type": "object", "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                        "required": ["city"]}},
    "search_files": {"name": "search_files", "description": "Search the repository for a regular expression.",
                     "parameters": {"type": "object", "properties": {
                         "pattern": {"type": "string"}, "path": {"type": "string"},
                         "max_results": {"type": "integer"}}, "required": ["pattern"]}},
    # run_tests's "test" is required only because the captures were made with this definition
    "run_tests": {"name": "run_tests", "description": "Run the test suite or a named test.",
                  "parameters": {"type": "object", "properties": {
                      "test": {"type": "string", "description": "Test name; empty for all"},
                      "verbose": {"type": "boolean"}}, "required": ["test"]}},
    "read_file": {"name": "read_file", "description": "Read a file from the repository.",
                  "parameters": {"type": "object", "properties": {
                      "path": {"type": "string"}, "start_line": {"type": "integer"},
                      "end_line": {"type": "integer"}}, "required": ["path"]}},
    "convert_currency": {"name": "convert_currency", "description": "Convert an amount between currencies.",
                         "parameters": {"type": "object", "properties": {
                             "amount": {"type": "number"}, "from": {"type": "string"},
                             "to": {"type": "string"}}, "required": ["amount", "from", "to"]}},
}

TOOL_PROMPTS = [  # (user message, tools offered, forced tool)
    ("What is the weather in Paris right now?", ["get_weather"], "get_weather"),
    ("Is it colder in Oslo or in Helsinki today? Use Fahrenheit.", ["get_weather", "convert_currency"], "get_weather"),
    ("Find where the function parse_header is defined in the repository.", ["search_files", "read_file"],
     "search_files"),
    ("Show me lines 10 to 40 of src/main.c.", ["read_file", "search_files"], "read_file"),
    ("Run only the test named test_round_trip, with verbose output.", ["run_tests", "read_file"], "run_tests"),
    ("How much is 250 euros in Japanese yen?", ["convert_currency", "get_weather"], "convert_currency"),
    ("Search the docs folder for the word 'deprecated' and give at most 5 hits.", ["search_files"], "search_files"),
    ("The build fails in the tokenizer tests. Run the whole test suite.", ["run_tests", "search_files", "read_file"],
     "run_tests"),
    ("Open the README file at the repository root.", ["read_file"], "read_file"),
    ("Convert 1,000 US dollars to British pounds, then tell me if that is more than 700 pounds.",
     ["convert_currency"], "convert_currency"),
]

# (source, target prompt tokens, question). Books: Gutenberg ebook numbers; code: engine paths at ENGINE_REF.
ENGINE_REF = "fd37dc3"
LONG = [
    ("pg11", 3000, "Who does Alice meet first in the text above, and what is he worried about? Answer in two sentences."),
    ("src/serve/session_store.cpp", 4000, "What does the code above do when a stored session is not found? Answer briefly."),
    ("pg84", 6000, "Summarise the letters at the start of the text above in three sentences."),
    ("src/grammar/lark.cpp", 8000, "List the names of the first five functions defined in the code above."),
    ("pg1661", 12000, "Who is the client in the first story of the text above, and what does he want? Answer briefly."),
    ("src/core/kernels.cu", 16000, "Name three CUDA kernels defined in the code above and say in one line what each does."),
    ("pg1342", 20000, "How does Mr. Darcy first offend Elizabeth in the text above? Answer in two sentences."),
    ("src/serve/main.cpp", 24000, "Name five command-line options that the code above parses."),
    ("pg2701", 28000, "What is the name of the inn where Ishmael stays in the text above, and who is the landlord?"),
    ("src/core/speculate.cpp", 32000, "In two sentences, what is the purpose of the code above?"),
]


class template:
    """The published chat template, rendered by transformers: its jinja environment strips block whitespace
    (trim_blocks, lstrip_blocks), and a plain jinja2 environment gives a different text for the tool block."""

    def __init__(self, adv_ref):
        self.src = (adv_ref / "chat_template.jinja").read_text()

    def render(self, messages, tools, add_generation_prompt, reasoning_effort):
        out, _ = render_jinja_template([messages], tools=tools, chat_template=self.src,
                                       add_generation_prompt=add_generation_prompt, reasoning_effort=reasoning_effort)
        return out[0]


def gutenberg_body(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    a = next(i for i, l in enumerate(lines) if l.startswith("*** START OF THE PROJECT GUTENBERG"))
    b = next(i for i, l in enumerate(lines) if l.startswith("*** END OF THE PROJECT GUTENBERG"))
    return "\n".join(lines[a + 1:b]).strip() + "\n"


def cut_to_tokens(tok, text, budget):
    """Longest prefix of whole lines whose token count stays within budget."""
    lines = text.splitlines(keepends=True)
    lo, hi = 0, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tok.encode("".join(lines[:mid]), add_special_tokens=False).ids) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return "".join(lines[:lo])


def main():
    adv_ref, gut, engine, out = map(Path, sys.argv[1:5])
    tok = Tokenizer.from_file(str(adv_ref / "tokenizer.json"))
    tpl = template(adv_ref)
    prompts = []
    for i, q in enumerate(SHORT):
        prompts.append({"id": f"short-{i:02d}", "class": "short", "messages": [{"role": "user", "content": q}]})
    for i, q in enumerate(CODE):
        prompts.append({"id": f"code-{i:02d}", "class": "code", "messages": [{"role": "user", "content": q}]})
    for i, (src, budget, q) in enumerate(LONG):
        if src.startswith("pg"):
            body, origin = gutenberg_body(gut / f"{src}.txt"), f"Project Gutenberg ebook {src[2:]} (public domain)"
        else:
            body = subprocess.run(["git", "-C", str(engine), "show", f"{ENGINE_REF}:{src}"], check=True,
                                  capture_output=True, text=True).stdout
            origin = f"dreamference/ragon-engine {ENGINE_REF}:{src} (public, AGPL-3.0)"
        head = "Read the following text and answer the question after it.\n\n"
        tail = f"\n\nQuestion: {q}"
        overhead = len(tok.encode(head + tail, add_special_tokens=False).ids) + 40
        text = cut_to_tokens(tok, body, budget - overhead)
        prompts.append({"id": f"long-{i:02d}", "class": "long", "source": origin,
                        "messages": [{"role": "user", "content": head + text + tail}]})
    for i, (q, offered, forced) in enumerate(TOOL_PROMPTS):
        prompts.append({"id": f"tool-{i:02d}", "class": "tool", "messages": [{"role": "user", "content": q}],
                        "tools": [{"type": "function", "function": TOOLS[n]} for n in offered],
                        "tool_choice": {"type": "function", "function": {"name": forced}}})
    with out.open("w") as f:
        for p in prompts:
            p["render"] = {}
            for eff in EFFORTS:
                text = tpl.render(messages=p["messages"], tools=p.get("tools"), add_generation_prompt=True,
                                  reasoning_effort=eff)
                ids = tok.encode(text, add_special_tokens=False).ids
                p["render"][eff] = {"n_tokens": len(ids), "ids_sha256": hashlib.sha256(
                    json.dumps(ids).encode()).hexdigest(), "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(prompts)} prompts -> {out}")
    for p in prompts:
        if p["class"] == "long":
            print(p["id"], p["render"]["high"]["n_tokens"])


if __name__ == "__main__":
    main()
