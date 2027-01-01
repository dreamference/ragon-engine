"""Run explicitly with RAGON_SERVE_BIN pointing to the built CUDA server."""

import json
import os
import subprocess

import pytest

from tiny_checkpoint import write_checkpoint
from tiny_server import running_server


@pytest.fixture(scope="module")
def tiny_server(tmp_path_factory, request):
    path = tmp_path_factory.mktemp("tiny-chat")
    tool_call = getattr(request, "param", None) == "tool-call"
    write_checkpoint(path, tool_call=tool_call)
    with running_server(path, "--sessions", "1", "--batch", "1", "--max-context", "2048" if tool_call else "256",
                        "--no-kv-pages", "--prefix-kv-mb", "0") as client:
        yield client


def test_greedy_chat(tiny_server):
    body = {"model": tiny_server.model, "messages": [{"role": "user", "content": "Reply."}],
            "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    result = tiny_server.post("/v1/chat/completions", body)
    choice, = result["choices"]
    assert result["object"] == "chat.completion" and result["model"] == tiny_server.model
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"] == "OK"
    assert choice["finish_reason"] == "stop"
    assert result["usage"]["prompt_tokens"] > 0


def test_responses_stream(tiny_server):
    body = {
        "model": tiny_server.model,
        "instructions": "Reply briefly.",
        "input": [{"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "Reply."}]}],
        "tools": [], "tool_choice": "auto", "parallel_tool_calls": True,
        "reasoning": {"effort": "none"}, "store": False, "stream": True,
        "temperature": 0, "max_output_tokens": 8,
    }
    status, events = tiny_server.stream("/v1/responses", body)
    assert status == 200, events
    names = [e["event"] for e in events]
    payloads = [e["data"] for e in events]
    assert names == [p["type"] for p in payloads]
    assert [p["sequence_number"] for p in payloads] == list(range(len(events)))
    assert names[0] == "response.created" and names[-1] == "response.completed"
    created = payloads[0]["response"]
    completed = payloads[-1]["response"]
    assert created["id"] and completed["id"] == created["id"]
    assert completed["model"] == tiny_server.model and completed["status"] == "completed"

    added = names.index("response.output_item.added")
    assert all(name == "response.in_progress" for name in names[1:added])
    assert names[-2] == "response.output_item.done"
    deltas = payloads[added + 1:-2]
    assert all(p["type"] == "response.output_text.delta" for p in deltas)
    assert "".join(p["delta"] for p in deltas) == "OK"
    item = payloads[added]["item"]
    assert item["type"] == "message" and item["role"] == "assistant"
    assert all(p["item_id"] == item["id"] and p["output_index"] == 0 for p in deltas)
    done = payloads[-2]["item"]
    assert completed["output"] == [done] and done["id"] == item["id"]
    part, = done["content"]
    assert part["type"] == "output_text" and part["text"] == "OK"


def test_chat_stream_matches_completion(tiny_server):
    body = {"model": tiny_server.model, "messages": [{"role": "user", "content": "Reply."}],
            "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    path = "/v1/chat/completions"
    full, = tiny_server.post(path, body)["choices"]
    status, events = tiny_server.stream(path, dict(body, stream=True))
    assert status == 200, events
    assert events[-1] == {"event": None, "data": "[DONE]"}
    text, finishes, ids, roles = [], [], set(), []
    for event in events[:-1]:
        chunk = event["data"]
        assert event["event"] is None and chunk["object"] == "chat.completion.chunk"
        assert chunk["model"] == tiny_server.model
        ids.add(chunk["id"])
        choice, = chunk["choices"]
        assert choice["index"] == 0 and not finishes
        delta = choice["delta"]
        if "role" in delta:
            roles.append(delta["role"])
        if delta.get("content") is not None:
            text.append(delta["content"])
        if choice["finish_reason"] is not None:
            finishes.append(choice["finish_reason"])
    assert len(ids) == 1 and all(ids) and roles == ["assistant"]
    assert "".join(text) == full["message"]["content"] == "OK"
    assert finishes == [full["finish_reason"]] == ["stop"]


@pytest.mark.parametrize("tiny_server", ["tool-call"], indirect=True)
def test_tool_call_over_http(tiny_server):
    function = {"name": "lookup", "parameters": {"type": "object",
                "properties": {"key": {"type": "string"}}, "required": ["key"]}}
    message = {"role": "user", "content": "Look up the sample."}
    body = {"model": tiny_server.model, "temperature": 0}
    chat = tiny_server.post("/v1/chat/completions", {
        **body, "messages": [message], "tools": [{"type": "function", "function": function}],
        "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False},
    })
    choice, = chat["choices"]
    assert choice["finish_reason"] == "tool_calls" and not choice["message"].get("content")
    call, = choice["message"]["tool_calls"]
    assert call["id"] and call["type"] == "function" and call["function"]["name"] == "lookup"
    assert json.loads(call["function"]["arguments"]) == {"key": "sample"}

    response = tiny_server.post("/v1/responses", {
        **body, "input": [{"type": "message", **message}], "stream": False,
        "tools": [{"type": "function", **function}], "reasoning": {"effort": "none"},
        "max_output_tokens": 16,
    })
    item, = response["output"]
    assert response["status"] == "completed" and item["status"] == "completed"
    assert item["type"] == "function_call" and item["call_id"] and item["name"] == "lookup"
    assert json.loads(item["arguments"]) == {"key": "sample"}


@pytest.mark.parametrize("flags, env, on", [
    ((), {}, False), (("--late-reminders", "on"), {}, True), ((), {"RAGON_LATE_REMINDERS": "1"}, True),
    (("--late-reminders", "on"), {"RAGON_LATE_REMINDERS": "0"}, False)],
    ids=["default", "option", "environment", "environment over option"])
def test_the_late_reminders_setting(tmp_path, pytestconfig, settings_server, flags, env, on):
    """By default a prompt with a developer message after the user's is the one with that message in front; with the
    setting on the message stays there as a reminder, which costs its own turn."""
    write_checkpoint(tmp_path, metal=pytestconfig.getoption("--metal"))

    def message(role, text):
        return {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}

    def prompt_tokens(client, *messages):
        body = {"model": client.model, "instructions": "Reply.", "input": list(messages), "max_output_tokens": 1,
                "reasoning": {"effort": "none"}, "store": False}
        return client.post("/v1/responses", body)["usage"]["input_tokens"]

    user, late = message("user", "Go."), message("developer", "Briefly.")
    with settings_server(tmp_path, 256, *flags, env=env, cuda=["--batch", 1, "--no-kv-pages", "--prefix-kv-mb", 0]) as client:
        first, last = prompt_tokens(client, late, user), prompt_tokens(client, user, late)
        log = client.log().splitlines()
    assert last > first if on else last == first
    assert ("late instructions: a reminder in their place (--late-reminders on)" if on else
            "late instructions: moved to the leading system message (--late-reminders off, the default)") in log


def test_the_usage_names_the_default_of_late_reminders():
    """Without a model the server says what it takes, and what holds when the option is not given."""
    said = subprocess.run([os.environ["RAGON_SERVE_BIN"]], capture_output=True, text=True, timeout=60)
    assert said.returncode == 2 and "[--late-reminders on|off (default off)]" in said.stderr
