"""Concurrent long requests on a KV page pool too small for them. Run with RAGON_SERVE_BIN naming the CUDA server."""

import re
import threading
from concurrent.futures import ThreadPoolExecutor

from tiny_recall import cycle, prompt, walk, write_target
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
