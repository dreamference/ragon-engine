"""What the HTTP routes of a real ragon-serve answer. Run with RAGON_SERVE_BIN naming the CUDA server."""

import pytest

from tiny_recall import RECORDS, SPECIAL, VOCAB, cycle, prompt, walk, write_target
from tiny_server import running_server

CONTEXT, SESSIONS, LENGTH, TOKENS = 1024, 8, 512, 60
FLAGS = ["--sessions", str(SESSIONS), "--batch", str(SESSIONS), "--max-context", str(CONTEXT), "--prefix-kv-mb", "0"]


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    path = tmp_path_factory.mktemp("target")
    write_target(path, CONTEXT)
    return path


@pytest.fixture(scope="module")
def plain(target):
    with running_server(target, *FLAGS) as client:
        yield client


def complete(client, text, tokens=TOKENS, **more) -> dict:
    return client.post("/v1/completions", {"model": client.model, "prompt": text, "max_tokens": tokens,
                                           "temperature": 0, "repetition_detection": False, **more})


def ids_of(text: str) -> list:
    """The prompt's token ids by the vocabulary of write_tokenizer: a record is one token, any other byte its own."""
    records = {record: 256 + len(SPECIAL) + i for i, record in enumerate(RECORDS)}
    ids = []
    while text:
        size = 5 if text[:5] in records else 1
        ids.append(records.get(text[:5], ord(text[0])))
        text = text[size:]
    return ids


@pytest.mark.parametrize("kind", ["text", "ids"])
def test_completion_returns_text_usage_and_finish_reason(plain, kind):
    ring = cycle(1)
    ends = [(key, "." if value == "A" else value) for key, value in ring]
    for seed, (records, reason) in enumerate([(ring, "length"), (ends, "stop")]):
        text = prompt(records, LENGTH, seed)
        ids, answer = ids_of(text), walk(records, TOKENS)
        result = complete(plain, text if kind == "text" else ids)
        assert (result["object"], result["model"]) == ("text_completion", plain.model)
        choice, = result["choices"]
        assert (choice["index"], choice["text"], choice["finish_reason"]) == (0, answer, reason)
        usage = result["usage"]
        assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (
            len(ids), len(answer), len(ids) + len(answer))


def test_completion_refuses_an_id_outside_the_vocabulary(plain):
    status, answer = plain.request("/v1/completions", {"prompt": [ord("A"), VOCAB], "max_tokens": 1})
    assert status == 400 and str(VOCAB) in answer["error"]["message"], answer
