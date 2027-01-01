"""ragon-run writes the tokens the server writes. Run with RAGON_SERVE_BIN and RAGON_RUN_BIN naming
the built programs."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tiny_http import ids_of
from tiny_recall import EOS, cycle, prompt, walk, write_drafter, write_target
from tiny_serve import serve
from tiny_server import CLEAN_ENV

TOKENS = 60
RING = cycle(1)
CASES = {"length": RING, "stop": [(key, "." if value == RING[9][0] else value) for key, value in RING]}


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    path = tmp_path_factory.mktemp("target")
    write_target(path, 1024)
    write_drafter(path / "drafter")
    return path


@pytest.fixture(scope="module")
def served(target):
    """By finish reason: the prompt's ids and the ids of the server's greedy answer, read from its log probabilities."""
    added = json.loads((target / "tokenizer.json").read_text())["added_tokens"]
    token_ids = {chr(i): i for i in range(128)} | {row["content"]: row["id"] for row in added}
    out = {}
    with serve(target, "--sessions", 1, "--batch", 1, "--max-context", 1024, "--prefix-kv-mb", 0) as client:
        for seed, (reason, records) in enumerate(CASES.items()):
            ids = ids_of(prompt(records, 512, seed))
            choice, = client.post("/v1/completions", {
                "model": client.model, "prompt": ids, "max_tokens": TOKENS, "temperature": 0, "logprobs": 1,
                "repetition_detection": False})["choices"]
            assert (choice["text"], choice["finish_reason"]) == (walk(records, TOKENS), reason)
            out[reason] = ids, [token_ids[token] for token in choice["logprobs"]["tokens"]]
    return out


@pytest.mark.parametrize("drafts", [False, True], ids=["plain", "drafter"])
@pytest.mark.parametrize("reason", CASES)
def test_ragon_run_writes_the_servers_tokens(target, served, reason, drafts):
    ids, answer = served[reason]
    draft = ["--draft", target / "drafter", "--draft-head", "full", "--spec"] if drafts else []
    done = subprocess.run([Path(os.environ["RAGON_RUN_BIN"]).resolve(strict=True), "--model", target, "--max-context",
                           "1024", "--ids", ",".join(map(str, ids)), "--max-tokens", str(TOKENS), "--ids-out", *draft],
                          env=CLEAN_ENV, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    end = [EOS] if reason == "stop" else []  # ragon-run also writes the token that ended the answer
    assert [int(token) for token in done.stdout.split(",")] == answer + end
    assert ("spec: " in done.stderr) == drafts, done.stderr[-2000:]
