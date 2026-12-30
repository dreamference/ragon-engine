"""`ignore_eos` (API §3) against a running ragon-serve: the output runs to its cap with the end-of-sequence token and
<|im_end|> never chosen, on the drafter path and the plain one, while requests without it stop as before.

The prompt asks for one word, so a default greedy request ends after a few tokens; with `ignore_eos` the same request
must report exactly `max_tokens` completion tokens, finish with `length`, and begin with the default answer (the ban
changes a choice only where a stop would have been chosen). Sampling with `top_k` 0 decodes plainly (API §3), at a
temperature near 0 with the same choices, which is the plain path here. Fit's card sends the shape of FIT below.

    RAGON_SERVE_URL=http://<addr>:<port> python3 -m pytest tests/server/test_ignore_eos.py -q
"""
import concurrent.futures

import pytest

from conftest import stream_chat_parts

SHORT = [{"role": "user", "content": "Answer with one word only: what colour is the sky on a clear day?"}]
FIT = {"temperature": 0, "stream": True, "stream_options": {"include_usage": True},
       "chat_template_kwargs": {"enable_thinking": False}, "repetition_detection": False}
PLAIN = {"temperature": 0.001, "top_k": 0, "seed": 1}  # decodes without the drafter
LONG = [{"role": "user", "content": "Write a long, detailed essay on the history of bridges, from stepping stones to "
                                    "suspension bridges. Do not stop early."}]


def run(server, messages, max_tokens, ignore_eos=None, extra=None):
    body = dict(FIT, model=server.model, messages=messages, max_tokens=max_tokens, **(extra or {}))
    if ignore_eos is not None:
        body["ignore_eos"] = ignore_eos
    status, events = server.stream("/v1/chat/completions", body)
    assert status == 200, events
    content, reasoning, _, finishes, usage, done = stream_chat_parts(events)
    assert done and usage and len(finishes) == 1, (finishes, usage)
    # The usage chunk comes last, after the finish and before [DONE].
    assert events[-1]["data"] == "[DONE]" and events[-2]["data"].get("usage")
    return content + reasoning, finishes[0], usage[-1]["completion_tokens"]


@pytest.mark.parametrize("path", [{}, PLAIN], ids=["drafter", "plain"])
def test_ignore_eos_runs_to_the_cap(server, path):
    text, finish, n = run(server, SHORT, 64, extra=path)
    assert finish == "stop" and n < 64, (finish, n, text)  # the default stops at the end of its answer
    banned, finish_b, n_b = run(server, SHORT, 64, ignore_eos=True, extra=path)
    assert finish_b == "length" and n_b == 64, (finish_b, n_b, banned)
    assert banned.startswith(text), (text, banned)
    # The ban ends with its request: the same session's next default request stops as the first did.
    again = run(server, SHORT, 64, extra=path)
    assert again == (text, finish, n)


def test_ignore_eos_false_is_the_default(server):
    assert run(server, SHORT, 64, ignore_eos=False) == run(server, SHORT, 64)


def test_ignore_eos_four_streams_beside_default_requests(server):
    """Fit's step 4: four distinct prompts at once, 128 tokens each, and two ordinary requests beside them: one that
    stops early and one that runs to its cap, so its rows share the banned streams' verifies all the way."""
    prompts = [[{"role": "user", "content": f"Answer with one word only: what is {a} plus {a}?"}] for a in (1, 2, 3, 4)]
    solo_short = run(server, SHORT, 64)
    solo_long = run(server, LONG, 160)
    assert solo_long[1] == "length" and solo_long[2] == 160, solo_long
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        banned = [pool.submit(run, server, p, 128, True) for p in prompts]
        beside_short = pool.submit(run, server, SHORT, 64)
        beside_long = pool.submit(run, server, LONG, 160)
        results = [f.result() for f in banned]
        assert beside_short.result() == solo_short
        assert beside_long.result() == solo_long
    for text, finish, n in results:
        assert finish == "length" and n == 128, (finish, n, text)


def test_ignore_eos_with_several_choices(server):
    """`n` choices: each its own ban, each to the cap (non-streamed; usage counts every choice's tokens)."""
    body = {"model": server.model, "messages": SHORT, "max_tokens": 32, "temperature": 0, "n": 2, "ignore_eos": True,
            "repetition_detection": False, "chat_template_kwargs": {"enable_thinking": False}}
    out = server.post("/v1/chat/completions", body)
    assert [c["finish_reason"] for c in out["choices"]] == ["length", "length"], out
    assert out["usage"]["completion_tokens"] == 64, out["usage"]


def test_ignore_eos_on_completions(server):
    body = {"model": server.model, "prompt": "The capital of France is", "max_tokens": 40, "temperature": 0,
            "ignore_eos": True, "repetition_detection": False}
    out = server.post("/v1/completions", body)
    assert out["usage"]["completion_tokens"] == 40 and out["choices"][0]["finish_reason"] == "length"


TOOL = {"type": "function", "function": {"name": "lookup", "description": "Look a word up.", "parameters": {
    "type": "object", "properties": {"word": {"type": "string"}}}}}


def test_auto_function_is_accepted(server):
    """An ordinary tools request takes no grammar (--auto-tool-grammar off, the default), so the ban can hold."""
    body = {"model": server.model, "messages": SHORT, "tools": [TOOL], "ignore_eos": True, "max_tokens": 8,
            "temperature": 0, "repetition_detection": False}
    status, out = server.request("/v1/chat/completions", body)
    assert status == 200, (status, out)
    assert out["choices"][0]["finish_reason"] == "length" and out["usage"]["completion_tokens"] == 8, out


@pytest.mark.parametrize("extra", [
    {"ignore_eos": True},  # no cap
    {"ignore_eos": "yes", "max_tokens": 8},
    {"ignore_eos": True, "max_tokens": 8, "response_format": {"type": "json_object"}},
    {"ignore_eos": True, "max_tokens": 8, "tools": [TOOL], "tool_choice": "required"},
    {"ignore_eos": True, "max_tokens": 8, "tools": [TOOL],
     "tool_choice": {"type": "function", "function": {"name": "lookup"}}},
    {"ignore_eos": True, "max_tokens": 8, "tools": [TOOL], "parallel_tool_calls": False},
], ids=["no-cap", "not-boolean", "structured", "required", "named", "one-call"])
def test_ignore_eos_refusals(server, extra):
    status, out = server.request("/v1/chat/completions", dict(model=server.model, messages=SHORT, **extra))
    assert status == 400 and "ignore_eos" in out["error"]["message"], (status, out)
