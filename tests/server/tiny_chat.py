"""Run explicitly with RAGON_SERVE_BIN pointing to the built CUDA server."""

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from conftest import Server
from tiny_checkpoint import write_checkpoint


@pytest.fixture(scope="module")
def tiny_server(tmp_path_factory, request):
    path = tmp_path_factory.mktemp("tiny-chat")
    tool_call = getattr(request, "param", None) == "tool-call"
    write_checkpoint(path, tool_call=tool_call)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    model = f"tiny-chat-{port}"
    log = path / "server.log"
    argv = [str(Path(os.environ["RAGON_SERVE_BIN"]).resolve(strict=True)),
            "--model", str(path), "--served-model-name", model, "--host", "127.0.0.1", "--port", str(port),
            "--vision", "off", "--sessions", "1", "--batch", "1", "--max-context", "2048" if tool_call else "256",
            "--no-kv-pages", "--prefix-kv-mb", "0"]
    with log.open("w") as output:
        proc = subprocess.Popen(argv, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 45
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.1)
            else:
                pytest.fail(f"server failed to start (exit {proc.poll()})\n{log.read_text()[-4000:]}")
            client = Server(url)
            status, models = client.request("/v1/models")
            assert status == 200
            assert any(row["id"] == model and row["owned_by"] == "ragon-engine" for row in models["data"])
            client.model = model
            yield client
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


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
