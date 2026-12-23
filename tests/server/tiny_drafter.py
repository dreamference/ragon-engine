"""Greedy answers with the block drafter and without it. Run with RAGON_SERVE_BIN naming the CUDA server."""

import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor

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


# The longest prompt of the generated model whose DeltaNet rows (18,432 values each) fit 2,048 rows of its FFN's 1,024.
FITS = 2048 * 1024 // 18432


@pytest.fixture(scope="module")
def long_target(tmp_path_factory):
    path = tmp_path_factory.mktemp("long")
    write_target(path, 8192)
    write_drafter(path / "drafter")
    return path


@pytest.mark.parametrize("flags", [[], ["--tree", 0]], ids=["tree", "chain"])
def test_cold_prompts_beside_a_decoding_request(long_target, flags):
    lengths = [FITS - 1, FITS, FITS + 1, 148, 256, 1000, 2048]

    def cold(length: int):
        """A prompt of exactly `length` tokens, unlike the others from its first token on, and its answer."""
        records = cycle(length)
        text = prompt(records, length - 17, length)
        size = (length - 17) // 16 * 16 + 1  # a record is one token, as is each character of the filler
        return "abcdefgh"[lengths.index(length) % 8] * (length - size) + text, walk(records, 20)

    def side_chunks() -> float:
        rows = [row for row in client.request("/metrics")[1].splitlines()
                if row.startswith("ragon:prefill_chunks_interleaved_total")]
        return float(rows[0].split()[-1])

    def decode() -> str:
        """The answer of the request the prompts run beside; `started` is set at its first token."""
        body = {"model": client.model, "prompt": prompt(cycle(1), 100, 1), "max_tokens": 7000, "temperature": 0,
                "repetition_detection": False, "stream": True}
        text = ""
        with client.open_stream("/v1/completions", body) as lines:
            for line in lines:
                if line.startswith(b"data: {"):
                    text += "".join(choice["text"] for choice in json.loads(line[6:])["choices"])
                    started.set()
        return text

    started = threading.Event()
    with serve(long_target, "--sessions", 2, "--batch", 2, "--max-context", 8192, "--prefix-kv-mb", 0,
               "--draft", long_target / "drafter", *DRAFT, *flags) as client, ThreadPoolExecutor(1) as pool:
        assert "prefill beside a decode" in client.log()
        prompts = {length: cold(length) for length in lengths}
        other = pool.submit(decode)
        assert started.wait(20)
        for length, (text, answer) in prompts.items():
            before = side_chunks()
            result = client.post("/v1/completions", {"model": client.model, "prompt": text, "max_tokens": 20,
                                                     "temperature": 0, "repetition_detection": False})
            assert (result["usage"]["prompt_tokens"], result["choices"][0]["text"]) == (length, answer)
            assert side_chunks() > before and not other.done(), length  # it ran beside the decoding request
        assert other.result() == walk(cycle(1), 7000)
