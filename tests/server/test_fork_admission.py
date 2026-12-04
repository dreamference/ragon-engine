"""Fork admission (TRUE_FORK) at the edges of the session table and the KV page pool.

These tests need a server with two sessions, one request at a time, no protection window, a small page pool and no
prefix KV store, for example:
  ragon-serve ... --sessions 2 --batch 1 --session-protect-seconds 0 --kv-pool-mb 160 --prefix-kv-mb 0
They skip on any other server (two sessions and at most 400 pages, read from /metrics).
"""
import random
import threading
import time

import pytest

from test_sessions import metrics


def two_slot_small_pool(server):
    m = metrics(server)
    if m.get("ragon:sessions") != 2 or not 0 < m.get("ragon:kv_pages_total", 0) <= 400:
        pytest.skip("needs --sessions 2 and a page pool of at most 400 pages")
    if "ragon:session_forks_total" not in m:
        pytest.skip("fork admission is off")
    return m


def text(tag, n):
    """A completions prompt of about n tokens that shares nothing with another tag's beyond its first word."""
    return f"{tag}:" + "".join(f" {tag}{i}" for i in range(n // 3))


def complete(server, prompt, thread, max_tokens):
    body = {"prompt": prompt, "temperature": 0, "max_tokens": max_tokens}
    return server.post("/v1/completions", body, headers={"thread-id": thread})


def test_crossed_forks_do_not_leave_the_engine_idle(server):
    """Two parents fill the two slots; another thread extends each while the second parent's turn still runs. Each
    child's only destination is the other's parent. Both are answered (before the fix both waited until the client
    gave up)."""
    two_slot_small_pool(server)
    tag = f"x{random.randrange(10**6)}"
    p, q = text(f"{tag}p", 300), text(f"{tag}q", 300)
    complete(server, p, f"{tag}-a", 4)
    out, errors = {}, []

    def run(name, prompt, thread, max_tokens):
        try:
            out[name] = complete(server, prompt, thread, max_tokens)
        except Exception as e:  # reported below, on the test's thread
            errors.append(f"{name}: {e}")

    parent = threading.Thread(target=run, args=("q", q, f"{tag}-b", 160), daemon=True)
    parent.start()
    time.sleep(1.0)  # q's prompt is prefilled and decoding: the children queue behind it
    kids = [threading.Thread(target=run, args=(n, pr + " and then", th, 8), daemon=True)
            for n, pr, th in (("a", p, f"{tag}-c"), ("b", q, f"{tag}-d"))]
    for t in kids:
        t.start()
    deadline = time.time() + 180
    for t in [parent] + kids:
        t.join(max(0.0, deadline - time.time()))
    assert not errors, errors
    assert all(not t.is_alive() for t in [parent] + kids), \
        f"children still queued after 180 s with nothing running: answered {sorted(out)}"


def test_fork_whose_source_is_evicted_is_not_counted(server):
    """A parent holds all but one page of the pool and the other slot is empty. A child on another thread
    extends it: its fork does not fit beside the parent, so the pool evicts the parent and the child prefills from
    scratch. It must not be counted (or bound) as a fork of the emptied session."""
    m = two_slot_small_pool(server)
    total = int(m["ragon:kv_pages_total"])
    tag = f"y{random.randrange(10**6)}"
    # The parent's prompt maps its pages and two of growth: aim at leaving one page free, then correct by the gauge.
    target = (total - 1) * 64 - 2 * 64 - 40
    n = target
    for attempt in range(8):
        parent = text(f"{tag}{attempt}", n)
        got = complete(server, parent, f"{tag}-p{attempt}", 1)["usage"]["prompt_tokens"]
        time.sleep(1.5)  # the gauges are current once nothing runs
        free = int(metrics(server)["ragon:kv_pages_free"])
        if free == 1:
            break
        target += (free - 1) * 64
        n = max(64, int(n * target / max(got, 1)))
    else:
        pytest.fail(f"could not size the parent to leave one free page (pool {total}, last free {free})")
    before = metrics(server)
    child = complete(server, parent + " and then", f"{tag}-child", 4)
    after = metrics(server)
    cached = child["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    evictions = after["ragon:kv_session_evictions_total"] - before["ragon:kv_session_evictions_total"]
    assert evictions >= 1 and cached == 0, f"the case was not reached: evictions {evictions}, cached {cached}"
    forks = after["ragon:session_forks_total"] - before["ragon:session_forks_total"]
    assert forks == 0, f"an evicted parent counted as a fork ({forks})"
