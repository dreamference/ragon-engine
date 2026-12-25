"""The prefix KV store and its checkpoints on a real server with one session: a conversation that another one has pushed
out of the session is read from the store, up to the end of its first message, and answers as from a cold start. With
either flag at 0, or the checkpoints' limit below that message's end, nothing is reused. The answer walks records that
lie all over the prompt, so a wrong page or state changes it (tiny_recall.py). Run with RAGON_SERVE_BIN."""

import pytest

from tiny_recall import cycle, prompt, walk, write_target
from tiny_serve import serve

LENGTH, TOKENS = 640, 60
END = "<|im_end|>"  # one token: the server keeps a prompt's state where its first messages end
STORE = ["--prefix-kv-mb", 1024]  # it is off below 512 MB
# On a busy box the store must not shrink to nothing: by default it leaves 16 GB free.
ENV = {"RAGON_PREFIX_KV_RESERVE_MB": "1024"}


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    path = tmp_path_factory.mktemp("prefix")
    write_target(path, 2048)
    return path


@pytest.mark.parametrize("flags, reused", [
    (STORE, LENGTH),
    (["--prefix-kv-mb", 0], 0),
    ([*STORE, "--prefix-checkpoints", 0], 0),
    ([*STORE, "--checkpoint-limit", LENGTH // 2], 0),
], ids=["store", "no-store", "no-checkpoints", "short-limit"])
def test_a_conversation_that_lost_its_session(target, flags, reused):
    cases = [cycle(seed) for seed in range(2)]

    def ask(client, seed, more=""):
        """The answer and the reused tokens. The first message holds the records and is `LENGTH` tokens and its end."""
        text = prompt(cases[seed], LENGTH, seed).removesuffix("\n") + END + more + "\n"
        out = client.post("/v1/completions", {"model": client.model, "prompt": text, "max_tokens": TOKENS,
                                              "temperature": 0, "repetition_detection": False})
        return out["choices"][0]["text"], out["usage"]["prompt_tokens_details"]["cached_tokens"]

    with serve(target, "--sessions", 1, "--batch", 1, "--max-context", 2048, "--kv-pool-mb", 64, *flags,
               env=ENV) as client:
        for seed in range(2):  # the second takes the only session from the first
            assert ask(client, seed) == (walk(cases[seed], TOKENS), 0)
        assert ask(client, 0, "abcdefgh " * 8) == (walk(cases[0], TOKENS), reused)
        assert (", from the prefix KV store" in client.log()) == (reused > 0)
