"""The decode floor and fair pairing on a real server: a stream keeps its steps beside a long prompt, and streams that
do not fit one step get the same number of them. Both policies are off or on by a flag, and each test runs both ways.
What is compared is the order of events and the server's own counts, never a speed. Run with RAGON_SERVE_BIN."""

import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

from tiny_recall import cycle, prompt, walk, write_drafter, write_target
from tiny_serve import complete, serve

# Every step drafts, on the server's own defaults for the side stream (as in tiny_drafter.py).
DRAFT = ["--draft-head", "full", "--draft-off-below", 0]
SIDE = {"RAGON_SIDE_PREFILL": "40", "RAGON_PREFILL_CHUNK": "2048"}
STREAM_TOKENS, LONG = 12000, 8192  # the long prompt is held only while more than 2,048 of its tokens are left
UNREACHABLE = 10_000_000  # tokens/s: every decoding request is below this floor


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    path = tmp_path_factory.mktemp("fairness")
    write_target(path, 32768)
    write_drafter(path / "drafter")
    return path


# (flags, whether the long prompt waits for the end of the stream, whether its chunks went by the hold's limit)
@pytest.mark.parametrize("flags, waits, capped", [
    (["--decode-floor", UNREACHABLE, "--prefill-max-hold", 60], True, False),
    (["--decode-floor", UNREACHABLE, "--prefill-max-hold", 0.05], False, True),
    (["--decode-floor", 0], False, False),
], ids=["held", "hold-limit", "off"])
def test_a_long_prompt_beside_a_stream(target, flags, waits, capped):
    """Below its floor the stream takes every step alone until it ends; the hold's limit still lets the prompt through."""
    stream, long = cycle(1), cycle(2)
    streaming = threading.Event()

    def decode():
        body = {"model": client.model, "prompt": prompt(stream, 640, 1), "max_tokens": STREAM_TOKENS, "temperature": 0,
                "repetition_detection": False, "stream": True}
        text = ""
        with client.open_stream("/v1/completions", body) as lines:
            for line in lines:
                if line.startswith(b"data: {"):
                    text += "".join(choice["text"] for choice in json.loads(line[6:])["choices"])
                    if len(text) > 500:  # many steps, so the server knows the stream's rate
                        streaming.set()
        return text, time.monotonic()

    with serve(target, "--sessions", 2, "--batch", 2, "--max-context", 32768, "--prefix-kv-mb", 0,
               "--draft", target / "drafter", *DRAFT, *flags, env=SIDE) as client, ThreadPoolExecutor(1) as pool:
        decoding = pool.submit(decode)
        assert streaming.wait(30), "the stream did not start"
        answer = complete(client, prompt(long, LONG, 2), 20)
        answered = time.monotonic()
        text, ended = decoding.result()
        log = client.log()
    assert answer == (walk(long, 20), "length", 20) and text == walk(stream, STREAM_TOKENS)
    assert (ended < answered) == waits, f"the stream ended {answered - ended:.2f} s before the long prompt's answer"
    # The server's own counts, from its line for each request. The prompt's line has the floor's part only when a chunk
    # ran beside the stream, so a prompt that waited to the end shows as the stream's steps "beside a held prefill".
    prompt_line, stream_line = (next(row for row in log.splitlines() if f", {tokens + 1} prompt tokens " in row)
                                for tokens in (LONG, 640))
    beside = int(re.search(r"(\d+) beside a decode", prompt_line)[1])
    floor = re.search(r"floor: held (\d+) times, \S+ s; side chunks \d+ by rate, (\d+) by the hold cap", prompt_line)
    if waits:
        held_steps = re.search(r"beside a held prefill \S+ ms mean over (\d+)", stream_line)
        assert beside == 0 and held_steps and int(held_steps[1]) > 100, prompt_line + stream_line
    elif capped:
        assert beside > 0 and floor and int(floor[1]) > 0 and int(floor[2]) > 0, prompt_line
    else:
        assert beside > 0 and floor is None, prompt_line


@pytest.mark.parametrize("fair", [1, 0])
def test_the_steps_of_four_streams(target, tmp_path, fair):
    """Two of four streams fit one step. With fair pairing all four take the same number of steps, and in running order,
    the control, the first takes at least twice as many as the last."""
    cases = [cycle(seed) for seed in range(4)]
    trace = tmp_path / "steps.jsonl"
    with serve(target, "--sessions", 4, "--batch", 4, "--max-context", 4096, "--prefix-kv-mb", 0,
               "--draft", target / "drafter", *DRAFT, "--draft-block", 24, "--tree", 0, "--fanout-default", "off",
               "--fanout-plain-above", 0, "--fair-pairing", fair,
               env={"RAGON_STEP_TRACE": str(trace)}) as client, ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda case: complete(client, prompt(case[1], 640, case[0]), 2000), enumerate(cases)))
    assert answers == [(walk(records, 2000), "length", 2000) for records in cases]
    steps = [row for row in map(json.loads, trace.read_text().splitlines())
             if row["kind"] == "decode" and [state for _, _, state, _, _ in row["cand"]] == [1] * 4]
    assert len(steps) > 100 and {len(row["sessions"]) for row in steps} == {2}, "not two of four streams in each step"
    taken = Counter(session for row in steps for session in row["sessions"])
    most, least = max(taken.values()), min(taken.values()) if len(taken) == 4 else 0
    assert most <= 1.1 * least if fair else most >= 2 * least, taken
