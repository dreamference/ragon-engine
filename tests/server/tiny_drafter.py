"""Greedy answers with the block drafter and without it. Run with RAGON_SERVE_BIN naming the CUDA server."""

import random

import pytest

from tiny_recall import END, SYMBOLS, cycle, prompt, walk, write_drafter, write_target
from tiny_serve import complete, serve

LENGTH, TOKENS = 512, 150
FLAGS = ["--sessions", 1, "--batch", 1, "--max-context", 1024, "--prefix-kv-mb", 0]
# Every step drafts (the server stops drafting for an answer whose drafts are rarely right).
DRAFT = ["--draft-head", "full", "--draft-off-below", 0]


def blocks(seed: int) -> list:
    """A cycle that keeps runs of the alphabet: the drafter is right inside a run and wrong at its end."""
    order = [SYMBOLS[i:i + 4] for i in range(0, 16, 4)]
    rest = order[1:]
    random.Random(seed).shuffle(rest)
    text = order[0] + "".join(run[1:] + run[:1] if seed % 2 else run for run in rest)
    return list(zip(text, text[1:] + text[:1]))


def cases() -> dict:
    """Name to prompt and answer."""
    once = {f"runs-{seed}": blocks(seed) for seed in range(3)} | {"shuffled": cycle(7)}
    once["ends"] = [(key, END if key == "K" else value) for key, value in blocks(2)]
    out = {name: (records, "") for name, records in once.items()}
    # Every symbol names both its neighbours: the recurrent state alone tells which way the walk goes.
    for seed in range(4):
        ring = blocks(seed) if seed < 3 else cycle(8)
        both = ring + [(value, key) for key, value in ring]
        out[f"forward-{seed}"] = both, dict(map(reversed, ring))["A"]
        out[f"back-{seed}"] = both, dict(ring)["A"]
    return {name: (prompt(records, LENGTH, seed, before), walk(records, TOKENS, before))
            for seed, (name, (records, before)) in enumerate(out.items())}


def answers(client) -> dict:
    return {name: complete(client, text, TOKENS) for name, (text, _) in cases().items()}


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    path = tmp_path_factory.mktemp("target")
    write_target(path, 1024)
    write_drafter(path / "drafter")
    return path


@pytest.fixture(scope="module")
def plain(target):
    """The answers without a drafter, checked against the prompts."""
    with serve(target, *FLAGS) as client:
        got = answers(client)
        assert client.request("/spec_stats")[1]["steps"] == 0
    assert {name: answer[:2] for name, answer in got.items()} == {
        name: (text, "length" if len(text) == TOKENS else "stop") for name, (_, text) in cases().items()}
    return got


@pytest.mark.parametrize("flags, used", [([], "tree_steps"), (["--tree", 0], None),
                                         (["--lookup", 2], "lookup_steps")],
                         ids=["tree", "chain", "lookup"])
def test_drafter_does_not_change_greedy_output(target, plain, flags, used):
    with serve(target, *FLAGS, "--draft", target / "drafter", *DRAFT, *flags) as client:
        got = answers(client)
        stats = client.request("/spec_stats")[1]
    assert got == plain
    # Drafts were taken, and drafts were refused at once: both ways to a wrong token were tried.
    assert stats["steps"] > 0 and stats["drafter_off_steps"] == 0, stats
    assert stats["accepted"] > 0 and stats["accept_histogram"][0] > 0, stats
    assert (stats["tree_steps"] > 0) == (flags != ["--tree", 0]), stats
    assert used is None or stats[used] > 0, stats
