"""The context limit error from a real server, in the shape each client reads: HTTP 400, or response.failed inside a
Responses stream, both with code context_length_exceeded. Run explicitly with RAGON_SERVE_BIN."""

import pytest

from tiny_checkpoint import write_checkpoint
from tiny_server import running_server

LIMIT = 256
CODE = "context_length_exceeded"
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-context-limit")
    write_checkpoint(path, context=LIMIT)
    with running_server(path, "--sessions", "1", "--max-context", str(LIMIT), "--no-kv-pages",
                        "--prefix-kv-mb", "0") as client:
        yield client


def chat_body(length):
    return {"messages": [{"role": "user", "content": "x" * length}], "max_tokens": 4, "temperature": 0, **NO_THINK}


def responses_body(length):
    return {"input": "x" * length, "reasoning": {"effort": "none"}, "max_output_tokens": 4, "temperature": 0}


def check_error(error, tokens):
    assert error["code"] == CODE, error
    assert f"maximum context length is {LIMIT} tokens" in error["message"], error
    assert f"{tokens} input tokens" in error["message"], error


def test_exact_limit(server):
    """A prompt of LIMIT - 1 tokens runs; one of LIMIT leaves no room for a reply and is refused."""
    path = "/v1/completions"
    fits = server.post(path, {"prompt": [120] * (LIMIT - 1), "max_tokens": 4, "temperature": 0})
    assert fits["usage"]["prompt_tokens"] == LIMIT - 1 and fits["usage"]["completion_tokens"] == 1
    for tokens in (LIMIT, 2 * LIMIT):
        status, out = server.request(path, {"prompt": [120] * tokens, "max_tokens": 4})
        assert status == 400, out
        check_error(out["error"], tokens)


def test_chat(server):
    path = "/v1/chat/completions"
    template = server.post(path, chat_body(1))["usage"]["prompt_tokens"] - 1  # one token a character
    choice, = server.post(path, chat_body(LIMIT - 1 - template))["choices"]
    assert choice["message"]["content"] == "O" and choice["finish_reason"] == "length"
    body = chat_body(LIMIT - template)
    status, out = server.request(path, body)
    assert status == 400, out
    check_error(out["error"], LIMIT)
    assert out["error"]["type"] == "invalid_request_error"
    status, events = server.stream(path, {**body, "stream": True})
    assert status == 400 and CODE in events[0]["data"], events


def test_responses(server):
    path = "/v1/responses"
    template = server.post(path, responses_body(1))["usage"]["input_tokens"] - 1
    body = responses_body(LIMIT - template)
    status, out = server.request(path, body)
    assert status == 400, out
    check_error(out["error"], LIMIT)

    status, events = server.stream(path, {**body, "stream": True})
    assert status == 200, events
    names = [e["event"] for e in events]
    assert names[0] == "response.created" and names[-1] == "response.failed", names
    assert names.count("response.failed") == 1 and "response.completed" not in names
    failed = events[-1]["data"]["response"]
    assert failed["status"] == "failed" and failed["id"] == events[0]["data"]["response"]["id"]
    check_error(failed["error"], LIMIT)

    # The refusals leave the server serving.
    again = server.post(path, responses_body(1))
    assert again["status"] == "completed" and again["output"][0]["content"][0]["text"] == "OK"
