#!/usr/bin/env python3
"""The chat fields a client adapter needs, on the real Metal server with a generated model whose answer is known
(tests/server/tiny_recall.py), without a drafter and with one: the prompt's token count, a thinking budget, the stop string
that matched, and a tool call's arguments while they are written. metal_chat_fields_standin has the same fields without a
Mac; what only this test shows is that a drafted block keeps to them.

    python3 tests/metal_chat_fields_test.py SERVER [--grammar]      (ctest: metal_chat_fields)
"""
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
sys.dont_write_bytecode = True

import tiny_recall as tiny  # noqa: E402

CHAT, CONTEXT, NAME = "/v1/chat/completions", 4096, "tiny"
NO_THINKING = {"enable_thinking": False}
# Runs of the alphabet: the drafter is right inside a run and wrong at its end; from the second lap on the answer repeats
# itself, so the context lookup proposes it.
ORDER = "ABCDIJKLEFGHMNOP"
LOOP = list(zip(ORDER, ORDER[1:] + ORDER[:1]))
CALL = ["<tool_call>\n", "<function=lookup>\n", "<parameter=key>\n", "first ", "\"second\"\n", "third", "\n</parameter>\n",
        "</function>\n</tool_call>"]
ARGUMENTS = '{"key":"first \\"second\\"\\nthird"}'
WORDS = dict(zip(tiny.SYMBOLS[1:], [*CALL, None]))  # what the walk from A writes for each symbol; None ends the turn
WRITES_CALL = list(zip(tiny.SYMBOLS, tiny.SYMBOLS[1:len(WORDS) + 1]))
TOOLS = [{"type": "function", "function": {"name": "lookup", "description": "Finds a key.", "parameters": {
    "type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}}]
JSON_ONE = {"type": "json_schema", "json_schema": {"name": "one", "schema": {
    "type": "object", "additionalProperties": False, "required": ["a"], "properties": {"a": {"const": 1}}}}}


def write_models(root, words=None):
    """The target and its drafter as the Metal loader reads them: the target's names under model.language_model."""
    add = tiny.Tensors.add
    tiny.Tensors.add = lambda self, name, *rest: add(self, re.sub(r"^model\.", "model.language_model.", name), *rest)
    try:
        # "</think>", which only a budget writes here, is followed by the walk from A. "~" stands in no prompt.
        tiny.write_target(root, CONTEXT, tag=(ord("~"),), words=words)
    finally:
        tiny.Tensors.add = add
    tiny.write_drafter(root / "drafter", words=words)
    for directory in (root, root / "drafter"):
        file = directory / "config.json"
        config = {"rope_parameters": {"rope_theta": 10000.0}, **json.loads(file.read_text()), "rms_norm_eps": 1e-6}
        file.write_text(json.dumps(config))
    return root


class Client:
    def __init__(self, port, log):
        self.port, self.log = port, log

    def post(self, path, body):
        status, text = self.reply(path, body)
        assert status == 200, f"{path}: {status} {text[:300]}"
        return text

    def reply(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        reply = c.getresponse()
        text = reply.read().decode()
        c.close()
        return reply.status, text

    def ask(self, records, **fields):
        return json.loads(self.post(CHAT, body(records, **fields)))

    def stream(self, records, **fields):
        """The choices of the answer's chunks."""
        text = self.post(CHAT, body(records, stream=True, **fields))
        lines = [line[6:] for line in text.split("\n") if line.startswith("data: ")]
        assert lines[-1] == "[DONE]", lines[-1]
        return [json.loads(line)["choices"][0] for line in lines[:-1]]


def body(records, **fields):
    return {"messages": [{"role": "user", "content": tiny.prompt(records, 256, 0)}], "max_tokens": 60, "temperature": 0,
            "repetition_detection": False, **fields}


@contextmanager
def serve(model, *flags, **more_env):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = model / "serve.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAGON_")}
    env.update(RAGON_METAL_PROJ="fp8", RAGON_DRAFT_HEAD="full", RAGON_STRUCTURED="0")  # the model's weights
    env.update(more_env)
    with open(log, "w") as out:
        proc = subprocess.Popen([sys.argv[1], "--model", model, "--port", str(port), "--sessions", "2", "--max-context", str(CONTEXT),
                                 "--served-model-name", NAME, "--host-reserve-mb", "0", "--admit-reserve-mb", "0", *flags],
                                stdout=out, stderr=out, env=env)
    try:
        end = time.monotonic() + 60
        while "listening on" not in log.read_text():
            assert proc.poll() is None and time.monotonic() < end, "no server: " + log.read_text()[-2000:]
            time.sleep(0.05)
        yield Client(port, log)
    finally:
        proc.kill()
        proc.wait()


def equal(got, want, what):
    assert got == want, f"{what}: {got!r}, not {want!r}"


def the_token_count(client):
    for fields in ({}, {"tools": TOOLS}, {"chat_template_kwargs": NO_THINKING}):
        counted = json.loads(client.post("/tokenize", body(LOOP, **fields)))
        equal(counted["count"], client.ask(LOOP, **{**fields, "max_tokens": 1})["usage"]["prompt_tokens"], f"count with {fields}")
        equal((len(counted["tokens"]), counted["max_model_len"]), (counted["count"], CONTEXT), "tokens")


def a_thinking_budget(client):
    """The answer's walk starts at A again, so both texts show where the thinking ended."""
    for more in ({}, {"temperature": 0.01, "top_k": 2, "seed": 3}, {"n": 2}):
        for budget in (None, 0, 1, 3, 6, 20, 27):
            result = client.ask(LOOP, thinking_token_budget=budget, **more)
            thought = 60 if budget is None else budget
            want = tiny.walk(LOOP, thought), "" if budget is None else tiny.walk(LOOP, 60 - budget - 1)
            for choice in result["choices"]:
                message = choice["message"]
                equal((message.get("reasoning_content", ""), message["content"]), want, f"budget {budget} {more}")
            equal(result["usage"]["completion_tokens_details"]["reasoning_tokens"],
                  more.get("n", 1) * (thought if budget is None else budget + 1), f"reasoning tokens, budget {budget} {more}")


def budgets_at_once(client):
    """Each request keeps to its own budget while the others wait or run."""
    budgets = [0, 20, None, 3, 27, 1]
    with ThreadPoolExecutor(len(budgets)) as pool:
        results = list(pool.map(lambda budget: client.ask(LOOP, thinking_token_budget=budget), budgets))
    for budget, result in zip(budgets, results):
        equal(result["choices"][0]["message"].get("reasoning_content", ""), tiny.walk(LOOP, 60 if budget is None else budget),
              f"budget {budget} among {budgets}")


def refused(client, path, status, code, words, **fields):
    got, text = client.reply(path, body(LOOP, **fields))
    error = json.loads(text).get("error", {})
    equal((got, error.get("code")), (status, code), f"{path} with {fields}")
    assert words in error["message"], f"{path} with {fields}: {error}"


def adapter_names(client):
    """The Metal model loads no adapter: one on this model is a 400, one on another model an unknown model."""
    for path in (CHAT, "/tokenize"):
        refused(client, path, 404, "model_not_found", "other+notes", model="other+notes")
        refused(client, path, 400, None, "adapters are not supported", model=NAME + "+notes")


def a_budget_it_cannot_keep(client):
    """Refused, and only while the model thinks: without thinking the field changes nothing."""
    why = "RAGON_METAL_IGNORE_EOS" if "END TOKENS BANNED" in client.log.read_text() else "no </think> token"
    refused(client, CHAT, 400, None, why, thinking_token_budget=3)
    client.ask(LOOP, thinking_token_budget=3, chat_template_kwargs=NO_THINKING)
    client.ask(LOOP)


def the_matched_stop(client):
    text = tiny.walk(LOOP, 60)
    for stop, matched in ((["never", "K"], "K"), ("GHM", "GHM"), ("never", None)):
        fields = {"stop": stop, "return_matched_stop": True, "chat_template_kwargs": NO_THINKING}
        choice, = client.ask(LOOP, **fields)["choices"]
        *_, end = chunks = client.stream(LOOP, **fields)
        written = "".join(c["delta"].get("content", "") for c in chunks)
        for got, last in ((choice["message"]["content"], choice), (written, end)):
            equal(got, text[:text.index(matched)] if matched else text, f"text, stop {stop}")
            equal((last["finish_reason"], last.get("matched_stop")), ("stop" if matched else "length", matched), f"stop {stop}")


def tool_arguments_in_pieces(client):
    fields = {"tools": TOOLS, "chat_template_kwargs": NO_THINKING}
    call, = client.ask(WRITES_CALL, **fields)["choices"][0]["message"]["tool_calls"]
    equal((call["function"]["name"], call["function"]["arguments"]), ("lookup", ARGUMENTS), "the whole call")
    for asked, count in ((True, 7), (False, 1)):
        chunks = client.stream(WRITES_CALL, tool_stream=asked, **fields)
        calls = [call for chunk in chunks for call in chunk["delta"].get("tool_calls", [])]
        equal((len(calls), chunks[-1]["finish_reason"]), (count, "tool_calls"), f"pieces, tool_stream {asked}")
        equal("".join(c["function"]["arguments"] for c in calls), ARGUMENTS, f"arguments, tool_stream {asked}")
        equal([bool(c.get("id")) for c in calls], [True] + [False] * (count - 1), "ids")


def a_budget_then_a_grammar(client):
    assert "structured output on" in client.log.read_text(), "no grammar in this build"
    for budget in (0, 1, 6, 20):
        message = client.ask(LOOP, thinking_token_budget=budget, response_format=JSON_ONE, max_tokens=200)["choices"][0]["message"]
        equal(message.get("reasoning_content", ""), tiny.walk(LOOP, budget), f"thinking, budget {budget}")
        equal(json.loads(message["content"]), {"a": 1}, f"answer, budget {budget}")


def drafts_were_taken(client):
    """Only with a drafter: else the cases above say nothing about a drafted block."""
    steps = [float(n) for n in re.findall(r"\(speculative: ([\d.]+) tokens a step", client.log.read_text())]
    assert any(n > 1.2 for n in steps), f"tokens a step: {steps}"


def main():
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        loop, call, no_tag = write_models(Path(d) / "loop"), write_models(Path(d) / "call", WORDS), write_models(Path(d) / "no_tag")
        file = no_tag / "tokenizer.json"  # a model whose tokenizer has no "</think>"
        file.write_text(file.read_text().replace('"</think>"', '"<not a tag>"'))
        both = [], ["--draft"]
        runs = [(loop, both, {}, [the_token_count, a_thinking_budget, budgets_at_once, the_matched_stop, adapter_names]),
                (call, both, {}, [tool_arguments_in_pieces]),
                (no_tag, [[]], {}, [a_budget_it_cannot_keep]),
                (loop, [[]], {"RAGON_METAL_IGNORE_EOS": "1"}, [a_budget_it_cannot_keep])]
        if "--grammar" in sys.argv[2:]:
            runs.append((loop, both, {"RAGON_STRUCTURED": "1"}, [a_budget_then_a_grammar]))
        for model, drafting, env, cases in runs:
            for flags in drafting:
                with serve(model, *flags, *[str(model / "drafter")] * bool(flags), **env) as client:
                    for case in cases + [drafts_were_taken] * bool(flags):
                        name = f"{case.__name__} ({', '.join(['drafter' if flags else 'plain', *env])})"
                        try:
                            case(client)
                            print(f"ok      {name}")
                        except (AssertionError, KeyError, ValueError) as e:
                            failed += 1
                            print(f"FAILED  {name}: {type(e).__name__} {str(e)[:300]}")
    print(f"metal chat fields: {failed} failed" if failed else "metal chat fields: ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
