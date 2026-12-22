"""Token ids and rendered prompts against the reference implementations' (qwen38_text/make.py).

Run with RAGON_SERVE_BIN, RAGON_TOKENIZE_BIN and RAGON_TEMPLATE_BIN naming the built programs.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tiny_recall import write_blank
from tiny_serve import serve

TEXT = Path(__file__).parent / "qwen38_text"
CASES = json.loads((TEXT / "cases.json").read_text())
VOCAB = 248320  # Qwen3.8-27B's, so that the reference ids are valid prompts


def run(program: str, *args, lines) -> list:
    """The program's answer to each line, all in JSON."""
    out = subprocess.run([Path(os.environ[program]).resolve(strict=True), *args], text=True, capture_output=True,
                         input="".join(json.dumps(line) + "\n" for line in lines), timeout=30)
    assert out.returncode == 0, out.stderr
    return [json.loads(line) for line in out.stdout.splitlines()]


def chat_body(case) -> dict:
    """The conversation as a client sends it to /v1/chat/completions."""
    messages = json.loads(json.dumps(case["messages"]))
    for call in (call for message in messages for call in message.get("tool_calls", [])):
        call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
    return {"messages": messages, "tools": case["tools"], "chat_template_kwargs": case["kwargs"]}


@pytest.mark.parametrize("flags, ids", [(["--production"], "ids"), ([], "own_pattern_ids")], ids=["served", "own"])
def test_token_ids(flags, ids):
    got = run("RAGON_TOKENIZE_BIN", TEXT / "tokenizer.json", *flags, lines=[case["text"] for case in CASES["texts"]])
    assert got == [case[ids] for case in CASES["texts"]]


def test_rendered_prompts():
    got = run("RAGON_TEMPLATE_BIN", lines=[{key: case[key] for key in ("messages", "tools", "kwargs")}
                                           for case in CASES["chats"]])
    assert got == [case["prompt"] for case in CASES["chats"]]


def test_chat_ids():
    """Every id of every conversation, from the server's own request parser and tokenizer without its engine."""
    got = run("RAGON_TEMPLATE_BIN", "--vision-ids", TEXT / "tokenizer.json", lines=map(chat_body, CASES["chats"]))
    assert got == [{"ids": case["ids"], "grids": []} for case in CASES["chats"]]


def test_served_prompts(tmp_path):
    """The live server's prompts: their number of ids from the usage, and the ids in steps of 32 from the prefix cache.

    The reference ids sent as a prompt resume from the chat's session: at its last multiple of 32 tokens if all the ids
    up to there are the same, and earlier or not at all if one is not.
    """
    write_blank(tmp_path, 2048, VOCAB, CASES["chats"][0]["ids"][0])
    shutil.copy(TEXT / "tokenizer.json", tmp_path)
    with serve(tmp_path, "--sessions", 1, "--batch", 1, "--max-context", 2048, "--prefix-kv-mb", 0) as client:
        body = {"model": client.model, "max_tokens": 1, "temperature": 0}
        for case in CASES["chats"]:
            chat = client.post("/v1/chat/completions", body | chat_body(case))
            assert chat["usage"]["prompt_tokens"] == len(case["ids"]), case["name"]
            reference = client.post("/v1/completions", body | {"prompt": case["ids"]})
            same = reference["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert len(case["ids"]) - same <= 32, \
                f"{case['name']}: {same} of {len(case['ids'])} ids reused, so the server's are not the reference's"
