"""Two alternating conversations on a real server stay warm, and each answers as it does alone. The checkpoint replies
with the letter, A or B, its whole history holds more of; each conversation's second question holds only the other
letter, so a history that is lost, shortened or the other conversation's changes the reply. Run explicitly with
RAGON_SERVE_BIN."""

import pytest

from tiny_checkpoint import write_checkpoint
from tiny_server import running_server

CONTEXT = 1024


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-sessions")
    write_checkpoint(path, recall=True, context=CONTEXT)
    return path


def serve(checkpoint):
    # No prefix store: the reused tokens can only come from the resident sessions.
    return running_server(checkpoint, "--sessions", "2", "--batch", "1", "--max-context", str(CONTEXT),
                          "--kv-pool-mb", "64", "--prefix-kv-mb", "0")


def ask(server, messages):
    out = server.post("/v1/chat/completions", {
        "messages": messages, "max_tokens": 4, "temperature": 0, "logprobs": True, "top_logprobs": 5,
        "chat_template_kwargs": {"enable_thinking": False}})
    choice, = out["choices"]
    assert choice["finish_reason"] == "stop", choice
    return choice, out["usage"]["prompt_tokens"], out["usage"]["prompt_tokens_details"]["cached_tokens"]


def test_alternating_conversations(checkpoint):
    letters = {"A": "B", "B": "A"}
    turns = {own: [{"role": "user", "content": own * 300}] for own in letters}
    first, second = {}, {}
    with serve(checkpoint) as server:
        for own in letters:
            choice, first[own], cached = ask(server, turns[own])
            assert choice["message"]["content"] == own
            assert cached < 32, f"{own}'s first turn reused {cached} tokens"  # at most the template's opening
        for own, other in letters.items():
            turns[own] += [{"role": "assistant", "content": own}, {"role": "user", "content": other * 8}]
            choice, prompt, cached = ask(server, turns[own])
            assert choice["message"]["content"] == own
            assert 0.9 * first[own] <= cached < prompt, f"{own}'s second turn reused {cached} of {first[own]} tokens"
            second[own] = choice
    for own in letters:
        with serve(checkpoint) as server:
            alone, _, cached = ask(server, turns[own])
        assert cached == 0
        assert second[own] == alone, f"{own}'s warm answer differs from the same request alone"
