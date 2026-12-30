"""Concurrent long requests on a KV page pool too small for them. Run with RAGON_SERVE_BIN naming the CUDA server."""

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from tiny_http import ids_of
from tiny_recall import SYMBOLS, cycle, prompt, walk, write_drafter, write_target
from tiny_serve import complete, serve

REQUESTS, LENGTH, TOKENS = 8, 640, 120
# A page holds 64 positions in 64 KiB. A request takes its prompt's pages and two more: 13 of the pool's 32, so two
# run at once although the server may run four.
POOL_MB, POOL_PAGES, REQUEST_PAGES, BATCH = 2, 32, 13, 4


def gauges(client) -> dict:
    text = client.request("/metrics")[1]
    return {name: float(value) for name, value in re.findall(r"^(?:sglang|ragon):(\w+)\{[^}]*\} (\S+)$", text, re.M)}


def test_small_pool_queues_and_answers_correctly(tmp_path):
    write_target(tmp_path, 1024)
    cases = [cycle(seed) for seed in range(REQUESTS)]
    prompts = [prompt(records, LENGTH, seed) for seed, records in enumerate(cases)]
    expected = [(walk(records, TOKENS), "length", TOKENS) for records in cases]
    assert len({text for text, _, _ in expected}) == REQUESTS
    with serve(tmp_path, "--sessions", BATCH, "--batch", BATCH, "--max-context", 1024, "--kv-pool-mb", POOL_MB,
               "--prefix-kv-mb", 0) as client:
        assert gauges(client)["kv_pages_total"] == POOL_PAGES
        samples, done = [], threading.Event()

        def sample():
            while not done.is_set():
                samples.append(gauges(client))

        with ThreadPoolExecutor(REQUESTS + 1) as pool:
            sampling = pool.submit(sample)
            try:
                answers = list(pool.map(lambda text: complete(client, text, TOKENS), prompts))
            finally:
                done.set()
            sampling.result()
        assert answers == expected
        # The pool, not the batch or the slots, made requests wait.
        waited = [s for s in samples if s["num_queue_reqs"] and 0 < s["num_running_reqs"] < BATCH
                  and s["kv_pages_free"] < REQUEST_PAGES]
        assert waited, f"no request waited for pages in {len(samples)} samples"
        assert max(s["num_running_reqs"] for s in samples) == POOL_PAGES // REQUEST_PAGES
        after = gauges(client)
        assert after["kv_pool_exhausted_total"] == 0 and after["num_queue_reqs"] == 0


def exact_prompt(records, size, seed):
    ids = ids_of(prompt(records, size - 1, seed))
    assert len(ids) <= size and ids[-1] == ord("\n")
    return [ord("z")] * (size - len(ids)) + ids


def request_body(client, ids, tokens, **fields):
    return {"model": client.model, "prompt": ids, "temperature": 0, "max_tokens": tokens,
            "seed": 17, "repetition_detection": False, **fields}


def check_completion(result, records, tokens):
    choice, = result["choices"]
    assert choice["text"] == walk(records, tokens)
    assert choice["finish_reason"] == "length"
    assert result["usage"]["completion_tokens"] == tokens


# The drafter guesses the adjacent symbols. Moving five places each time rejects even its second guess.
REJECTED = [(symbol, SYMBOLS[(i + 5) % len(SYMBOLS)]) for i, symbol in enumerate(SYMBOLS)]


@pytest.fixture(scope="module")
def guarded_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("guarded")
    write_target(path, 4096)
    write_drafter(path / "drafter")
    return path


def guarding_server(path, threshold):
    return serve(path, "--sessions", 1, "--batch", 1, "--max-context", 4096, "--kv-pool-mb", 1,
                 "--prefix-kv-mb", 0, "--draft", path / "drafter", "--draft-head", "full",
                 "--lookup", 0, "--draft-block", 12, "--tree", 7, "--draft-off-below", threshold,
                 env={"RAGON_TREE_W": "2"})


@pytest.mark.parametrize(("threshold", "temperature", "off"), [(0, 0, False), (20, 1, False), (20, 0, True)])
def test_guard_and_sampling_controls(guarded_model, threshold, temperature, off):
    with guarding_server(guarded_model, threshold) as client:
        body = request_body(client, exact_prompt(REJECTED, 128, 1), 64, temperature=temperature, top_k=1)
        check_completion(client.post("/v1/completions", body), REJECTED, 64)
        stats = client.get("/spec_stats")
        assert stats["steps"] > 0 and stats["accepted"] == 0, stats
        assert (stats["drafter_off_steps"] > 0) == off, stats


def test_a_plain_step_needs_only_its_own_page(guarded_model):
    with guarding_server(guarded_model, 20) as client:
        pages = int(gauges(client)["kv_pages_total"])
        assert pages > 2
        # The prompt plus its two growth pages fill the pool. Token 115 needs a plain write
        # at offset 49 of the last page, where a 16-row verify would cross into a new page.
        ids = exact_prompt(REJECTED, 64 * (pages - 2), 1)
        result = client.post("/v1/completions", request_body(client, ids, 115))
        assert result["usage"]["prompt_tokens"] == len(ids)
        stats = client.get("/spec_stats")
        assert stats["steps"] > 0 and stats["accepted"] == 0 and stats["drafter_off_steps"] > 0, stats
        check_completion(result, REJECTED, 115)
        assert gauges(client)["kv_pool_exhausted_total"] == 0


def stream_choices(lines):
    for line in lines:
        if line.startswith(b"data: {"):
            event = json.loads(line[6:])
            assert "error" not in event, event
            yield from event.get("choices", [])


def test_a_queued_fork_leaves_the_running_reserve(tmp_path):
    write_target(tmp_path, 2048)
    parent, runner = cycle(1), cycle(2)
    parent_ids = exact_prompt(parent, 636, 1)
    runner_ids = exact_prompt(runner, 828, 2)
    tokens = 480
    trace = tmp_path / "fork.steps"
    with serve(tmp_path, "--sessions", 3, "--batch", 2, "--max-context", 2048, "--kv-pool-mb", 2,
               "--prefix-kv-mb", 0, "--session-protect-seconds", 0, env={"RAGON_STEP_TRACE": str(trace)}) as client:
        assert gauges(client)["kv_pages_total"] == 32
        result = client.post("/v1/completions", request_body(client, parent_ids, 1), headers={"thread-id": "parent"})
        check_completion(result, parent, 1)
        assert gauges(client)["kv_pages_free"] == 20

        body = request_body(client, runner_ids, tokens, stream=True, prompt_cache_key="runner")
        with client.open_stream("/v1/completions", body) as stream:
            choices = stream_choices(stream)
            first = next(c for c in choices if c["text"])
            # The runner has emitted a token. The child needs three of five free
            # pages, while the runner still needs six. Losing the donor costs twelve.
            before = gauges(client)
            assert before["num_running_reqs"] == 1 and before["kv_pages_free"] == 5, before
            child = request_body(client, parent_ids + [ord("x"), ord("\n")], tokens)
            result = client.post("/v1/completions", child, headers={"thread-id": "child"})
            check_completion(result, parent, tokens)
            chunks = [first, *choices]
        assert "".join(c["text"] for c in chunks) == walk(runner, tokens)
        assert chunks[-1]["finish_reason"] == "length"
        after = gauges(client)
        assert after["kv_pool_exhausted_total"] == 0
        assert after["kv_session_evictions_total"] > before["kv_session_evictions_total"]
    # Even if the machine can finish both replies, early admission must not pass.
    passes = [json.loads(line) for line in trace.read_text().splitlines()]
    candidates = [p["cand"] for p in passes if p.get("cand")]
    assert candidates and max(map(len, candidates)) == 1
