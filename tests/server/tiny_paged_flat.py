"""Whole-server greedy token parity on four forks of a shared, page-spanning prompt."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest

import pytest

from tiny_kv_pool import exact_prompt, gauges, request_body
from tiny_recall import SYMBOLS, cycle, write_drafter, write_target
from tiny_serve import serve


def run_arm(path, paged, cases):
    # Five slots keep the idle parent available to all four children.
    trace = path / ("paged.steps" if paged else "flat.steps")
    flags = ["--sessions", 5, "--batch", 4, "--max-context", 4608, "--prefix-kv-mb", 0,
             "--session-protect-seconds", 0, "--draft", path / "drafter", "--draft-head", "full",
             "--draft-block", 12, "--draft-off-below", 0, "--lookup", 0]
    if not paged:
        flags.append("--no-kv-pages")
    with serve(path, *flags, env={"RAGON_STEP_TRACE": str(trace)}) as client:
        before = gauges(client)
        assert (before.get("kv_pages_total", 0) > 0) == paged

        def ask(case):
            thread, ids, tokens, seed = case
            body = request_body(client, ids, tokens, seed=seed, logprobs=1)
            return client.post("/v1/completions", body, headers={"thread-id": thread})

        parent = ask(cases[0])
        ready = threading.Barrier(4)

        def child(case):
            ready.wait(timeout=20)
            return ask(case)

        with ThreadPoolExecutor(4) as pool:
            children = list(pool.map(child, cases[1:]))
        after = gauges(client)
        assert after["session_forks_total"] - before["session_forks_total"] == 4, after
        assert after.get("kv_pool_exhausted_total", 0) == after.get("kv_session_evictions_total", 0) == 0
        for result in children:
            assert result["usage"]["prompt_tokens_details"]["cached_tokens"] >= 4096
    passes = (json.loads(line) for line in trace.read_text().splitlines())
    assert any(p["kind"] == "decode" and len(set(p["sessions"])) == 4 for p in passes), trace
    return [parent, *children]


def token_rows(choice, token_ids):
    # Read the emitted token boundaries. An unexpected spelling survives in the mismatch diagnostic.
    probs = choice["logprobs"]
    return [(token_ids.get(text, text), score)
            for text, score in zip(probs["tokens"], probs["token_logprobs"], strict=True)]


def compare(case, paged, flat, token_ids, following):
    name, prompt_ids, size, _ = case
    left, right = paged["choices"][0], flat["choices"][0]
    a, b = token_rows(left, token_ids), token_rows(right, token_ids)
    for pos, (p, f) in enumerate(zip_longest(a, b)):
        if p is None or f is None or p[0] != f[0]:
            pytest.fail(f"{name} first differs at token {pos} (zero-based, ID and log probability): "
                        f"paged {p or '<end>'}, flat {f or '<end>'}")
    assert left["finish_reason"] == right["finish_reason"] == "length", name
    assert paged["usage"]["completion_tokens"] == flat["usage"]["completion_tokens"] == size, name
    symbol = "A" if prompt_ids[-1] == ord("\n") else chr(prompt_ids[-1])
    expected = []
    for _ in range(size):
        symbol = following[symbol]
        expected.append(ord(symbol))
    assert [token for token, _ in a] == expected, name


def test_paged_and_flat_write_the_same_tokens(tmp_path):
    records = cycle(29)
    following = dict(records)
    write_target(tmp_path, 4608)
    write_drafter(tmp_path / "drafter")
    prefix = exact_prompt(records, 4097, 37)
    cases = [("parent", prefix, 1, 41)]
    for i, symbol in enumerate(SYMBOLS[:4]):
        # Preserve the parent's entire history. Each suffix crosses a page boundary
        # and ends on a different lookup key in the shared pages.
        ids = prefix + [ord(following["A"])] + [ord("x")] * (64 + i) + [ord(symbol)]
        cases.append((f"child-{i}", ids, 256, 42 + i))
    paged = run_arm(tmp_path, True, cases)
    flat = run_arm(tmp_path, False, cases)
    # This tokenizer gives each ASCII byte its value as ID and each added record its own ID.
    added = json.loads((tmp_path / "tokenizer.json").read_text())["added_tokens"]
    token_ids = {chr(i): i for i in range(128)} | {row["content"]: row["id"] for row in added}
    for case, a, b in zip(cases, paged, flat, strict=True):
        compare(case, a, b, token_ids, following)
