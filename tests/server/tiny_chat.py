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
