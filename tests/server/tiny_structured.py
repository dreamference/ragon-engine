"""Structured output from a real server: the checkpoint's own greedy reply is "OK", so JSON can only come from the
grammar. A server built without RAGON_GRAMMAR fails here. Run explicitly with RAGON_SERVE_BIN."""

import json
from decimal import Decimal

import pytest

from conftest import stream_chat_parts
from tiny_checkpoint import write_checkpoint
from tiny_server import running_server

CHAT = {"messages": [{"role": "user", "content": "Reply."}], "max_tokens": 1000, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}}
RESPONSES = {"input": "Reply.", "reasoning": {"effort": "none"}, "max_output_tokens": 1000, "temperature": 0}
# Every value is one of a few and the grammar bounds the blanks between them, so a model without a preference still ends
# the object (about 500 tokens, most of them blanks).
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ready", "color", "sizes", "nested"],
          "properties": {
              "ready": {"type": "boolean"},
              "color": {"enum": ["red", "green"]},
              "sizes": {"type": "array", "items": {"enum": [1, 2, 3]}, "minItems": 2, "maxItems": 2},
              "nested": {"type": "object", "additionalProperties": False, "required": ["kind"],
                         "properties": {"kind": {"const": "leaf"}}}}}


def chat_format(schema):
    return {"type": "json_schema", "json_schema": {"name": "sample", "strict": True, "schema": schema}}


def text_format(schema):
    return {"format": {"type": "json_schema", "name": "sample", "strict": True, "schema": schema}}


def unique_keys(pairs):
    assert len(dict(pairs)) == len(pairs), f"repeated key in {pairs}"
    return dict(pairs)


def check(text):
    """Refuses a text that is not JSON or breaks SCHEMA. A float would round 1.0000000000000001 to 1, and Python counts
    True as 1, so numbers are decoded exactly and checked by type too. json.loads alone also keeps only the last of a
    repeated key. It decodes NaN to a float, which no field takes."""
    value = json.loads(text, parse_float=Decimal, object_pairs_hook=unique_keys)
    assert isinstance(value, dict) and set(value) == {"ready", "color", "sizes", "nested"}, value
    assert isinstance(value["ready"], bool) and value["color"] in ("red", "green")
    assert isinstance(value["sizes"], list) and len(value["sizes"]) == 2
    assert all(type(size) in (int, Decimal) and size in (1, 2, 3) for size in value["sizes"]), value["sizes"]
    assert value["nested"] == {"kind": "leaf"}


REPLY = '{"ready":true,"color":"red","sizes":[1,2],"nested":{"kind":"leaf"}}'


@pytest.mark.parametrize("sizes", ["[1,2]", "[3,1.0]", "[3,1e0]"])
def test_check_accepts(sizes):
    check(REPLY.replace("[1,2]", sizes))


@pytest.mark.parametrize("old, new", [
    ("[1,2]", "[true,2]"), ("[1,2]", "[1,true]"), ("[1,2]", "[3,1.0000000000000001]"), ("[1,2]", "[3,NaN]"),
    ('"ready":true', '"ready":1'), ('"ready":true', '"ready":1,"ready":true'), ("}}", "}} OK")])
def test_check_refuses(old, new):
    with pytest.raises((AssertionError, json.JSONDecodeError)):
        check(REPLY.replace(old, new))


@pytest.fixture(scope="module", params=[None, "1"], ids=["default", "on"])
def server(tmp_path_factory, request):
    path = tmp_path_factory.mktemp("tiny-structured")
    write_checkpoint(path, context=2048)
    with running_server(path, "--sessions", "1", "--max-context", "2048", "--no-kv-pages", "--prefix-kv-mb", "0",
                        env={"RAGON_STRUCTURED": request.param} if request.param else None) as client:
        yield client


def test_chat_schema(server):
    free, = server.post("/v1/chat/completions", CHAT)["choices"]
    assert free["message"]["content"] == "OK"
    body = {**CHAT, "response_format": chat_format(SCHEMA)}
    full, = server.post("/v1/chat/completions", body)["choices"]
    assert full["finish_reason"] == "stop", full
    check(full["message"]["content"])

    status, events = server.stream("/v1/chat/completions", {**body, "stream": True})
    assert status == 200, events
    content, _, calls, finishes, _, done = stream_chat_parts(events)
    assert content == full["message"]["content"] and not calls and finishes == ["stop"] and done


def test_responses_schema(server):
    body = {**RESPONSES, "text": text_format(SCHEMA)}
    full = server.post("/v1/responses", body)
    assert full["status"] == "completed", full
    item, = full["output"]
    part, = item["content"]
    check(part["text"])

    status, events = server.stream("/v1/responses", {**body, "stream": True})
    assert status == 200, events
    assert events[-1]["event"] == "response.completed"
    deltas = [e["data"]["delta"] for e in events if e["event"] == "response.output_text.delta"]
    assert "".join(deltas) == part["text"]


def test_unsupported_schema_is_refused(server):
    schema = {"type": "string", "pattern": "^a$"}
    for path, body in (("/v1/chat/completions", {**CHAT, "response_format": chat_format(schema)}),
                       ("/v1/responses", {**RESPONSES, "text": text_format(schema)})):
        status, out = server.request(path, body)
        assert status == 400 and out["error"]["code"] == "unsupported_json_schema", (path, status, out)
        assert "pattern" in out["error"]["message"]


# A grammar refuses this tool's name, so the status says whether the request built one.
BAD_NAME = {**CHAT, "max_tokens": 8, "tools": [{"type": "function", "function": {"name": "a<b", "parameters": {
    "type": "object", "properties": {"x": {"type": "string"}}}}}]}
OFF_LINE = "ordinary tool requests: no grammar (--auto-tool-grammar off, the default)"
ON_LINE = "ordinary tool requests: a grammar from <tool_call> on (--auto-tool-grammar on)"
NO_EFFECT_LINE = ("ordinary tool requests: no grammar, structured output is off "
                  "(--auto-tool-grammar on has no effect)")


@pytest.mark.parametrize("flags, env, line, ordinary, single", [
    ([], {}, OFF_LINE, 200, 400),
    (["--auto-tool-grammar", "on"], {}, ON_LINE, 400, 400),
    (["--auto-tool-grammar", "names"], {},
     "ordinary tool requests: offered names, free function bodies (--auto-tool-grammar names)", 400, 400),
    (["--auto-tool-grammar", "names"], {"RAGON_AUTO_TOOL_GRAMMAR": "custom"},
     "ordinary tool requests: custom grammar inputs only (--auto-tool-grammar custom)", 200, 400),
    ([], {"RAGON_AUTO_TOOL_GRAMMAR": "1"}, ON_LINE, 400, 400),
    (["--auto-tool-grammar", "on"], {"RAGON_AUTO_TOOL_GRAMMAR": "0"}, OFF_LINE, 200, 400),
    (["--auto-tool-grammar", "on"], {"RAGON_STRUCTURED": "0"}, NO_EFFECT_LINE, 200, 200),
], ids=["default", "option", "names", "custom", "environment", "environment-wins", "structured-off"])
def test_ordinary_tools_request(tmp_path, pytestconfig, settings_server, flags, env, line, ordinary, single):
    """An ordinary tools request takes a grammar with --auto-tool-grammar on or names, one that asks for a single call takes
    it whatever the setting, and RAGON_STRUCTURED=0 takes both away."""
    metal = pytestconfig.getoption("--metal")
    write_checkpoint(tmp_path, context=2048, metal=metal)
    if metal:
        env = {"RAGON_STRUCTURED": "1", **env}
    with settings_server(tmp_path, 2048, *flags, env=env, cuda=["--no-kv-pages", "--prefix-kv-mb", 0]) as client:
        assert line in client.log().splitlines()
        for body, want in ((BAD_NAME, ordinary), ({**BAD_NAME, "parallel_tool_calls": False}, single)):
            status, out = client.request("/v1/chat/completions", body)
            assert status == want, (status, out)
            if want == 400:
                assert out["error"]["code"] == "invalid_tools", out
