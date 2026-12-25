"""GET /histories on a real server (serve/history_journal.hpp): the keys whose conversations it no longer holds, for the
node's primary. Each test takes one of the ways a conversation leaves its session: another one takes the session, a
request fails on it, another choice of a request is forked into it, the page pool takes the pages of an idle session or
of a running one. Run explicitly with RAGON_SERVE_BIN (class gpu)."""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

from tiny_checkpoint import write_checkpoint
from tiny_recall import cycle, prompt, write_target
from tiny_serve import serve
from tiny_server import samples

CONTEXT = 1024
PRIMARY = {"X-Ragon-Link": "primary"}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-histories")
    write_checkpoint(path, recall=True, context=CONTEXT)
    return path


@pytest.fixture(scope="module")
def walker(tmp_path_factory):
    """A target that answers on and on: its walk leads through all the symbols and back."""
    path = tmp_path_factory.mktemp("tiny-histories-walk")
    write_target(path, 2048)
    return path


def start(path, sessions, *flags, batch=1, context=CONTEXT, pool_mb=64):
    # No protection window (a new keyed session would wait 30 s for a slot) and no prefix store.
    return serve(path, "--sessions", sessions, "--batch", batch, "--session-protect-seconds", 0,
                 "--max-context", context, "--kv-pool-mb", pool_mb, "--prefix-kv-mb", 0, *flags)


def key(i):
    return f"{i + 1:064x}"


def ask(server, i, length=200, headers=PRIMARY):
    # Each session has its own prompt: a prompt that a slot already holds would be forked from it, and the fork keeps
    # that slot and takes the other one, not the least recently used.
    server.post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": "ABCDEFGH"[i] * length}], "max_tokens": 2, "temperature": 0,
        "prompt_cache_key": key(i), "chat_template_kwargs": {"enable_thinking": False}}, headers=headers)


def text(prompt, **fields):
    return {"prompt": prompt, "max_tokens": 2, "temperature": 0, "repetition_detection": False, **fields}


def journal(server):
    status, out = server.request("/histories", headers=PRIMARY)
    assert status == 200, out
    return out


def dropped(server):
    return [k for _, k in journal(server)["dropped"]]


def test_histories(checkpoint):
    with start(checkpoint, 2) as server:
        begin = journal(server)
        assert (begin["first"], begin["last"], begin["dropped"]) == (1, 0, [])
        assert server.request("/histories")[0] == 404  # not on the primary's way: as an engine without it
        ask(server, 0)
        ask(server, 1)
        assert dropped(server) == []
        ask(server, 2)  # takes the least recently used slot, key 0's
        listed = journal(server)
        assert listed["dropped"] == [[1, key(0)]] and listed["last"] == 1
        ask(server, 0)  # key 0 again: off the list; it takes key 1's slot
        assert dropped(server) == [key(1)]
        ask(server, 3, headers={})  # a local client: its key looks like the primary's; it takes key 2's slot
        ask(server, 4)  # takes key 0's slot
        assert dropped(server) == [key(1), key(2), key(0)]
        ask(server, 5)  # takes the local client's slot: nothing is added to the list
        assert dropped(server) == [key(1), key(2), key(0)] and journal(server)["last"] == 4
        boot = journal(server)["boot"]
        status, _ = server.request("/histories", {}, method="POST", headers=PRIMARY)
        assert status == 404
    with start(checkpoint, 2) as server:
        again = journal(server)
        assert again["boot"] != boot and (again["first"], again["last"], again["dropped"]) == (1, 0, [])


def test_a_keyless_primary_request_does_not_name_a_local_client(checkpoint):
    with start(checkpoint, 1) as server:
        server.post("/v1/completions", text("A" * 200, prompt_cache_key=key(0)))  # a local client
        more = server.post("/v1/completions", text("A" * 300), headers=PRIMARY)
        assert more["usage"]["prompt_tokens_details"]["cached_tokens"] > 0  # it continues the client's session
        ask(server, 1)  # takes the slot
        assert journal(server)["dropped"] == [] and journal(server)["last"] == 0


def test_a_request_that_fails(checkpoint):
    with start(checkpoint, 1) as server:
        ask(server, 0)
        # Refused before it has a session: key 0's conversation is still there.
        too_long = text("B" * (CONTEXT + 1), prompt_cache_key=key(1))
        assert server.request("/v1/completions", too_long, headers=PRIMARY)[0] == 400
        assert journal(server)["dropped"] == [] and journal(server)["last"] == 0
        # Refused on the session it was given: the engine gave up what was there, and the refused key never was.
        status, _ = server.request("/v1/completions", text("", prompt_cache_key=key(1)), headers=PRIMARY)
        assert status >= 400
        assert journal(server)["dropped"] == [[1, key(0)]]


def test_a_fork_takes_a_session(walker):
    """The other choices of a request are forked into sessions of their own; what was there is listed while they run."""
    with start(walker, 2, batch=2, context=2048) as server:
        records = cycle(1)
        server.post("/v1/completions", text(prompt(cycle(2), 320, 2), prompt_cache_key=key(0)), headers=PRIMARY)
        body = text(prompt(records, 640, 1), prompt_cache_key=key(1), n=2, stream=True, max_tokens=1200)
        request = urllib.request.Request(server.url + "/v1/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", **PRIMARY})
        with urllib.request.urlopen(request, timeout=30) as stream:
            seen = set()
            while seen != {0, 1}:
                line = stream.readline()
                assert line and b"[DONE]" not in line, "the choices ended before both had begun"
                if line.startswith(b"data: "):
                    seen |= {choice["index"] for choice in json.loads(line[6:])["choices"]}
            listed = journal(server)["dropped"]
            running, = [value for name, _, value in samples(server) if name == "sglang:num_running_reqs"]
            assert running == 2, "the choices ended before the list was read"
        assert listed == [[1, key(0)]]


def test_the_page_pool_takes_an_idle_session(checkpoint):
    """Four slots, but pages for two conversations: the third costs the least recently used one its pages."""
    with start(checkpoint, 4, pool_mb=2) as server:
        ask(server, 0, 650)
        ask(server, 1, 650)
        assert dropped(server) == []
        ask(server, 2, 650)
        assert "evicted" in server.log()
        assert journal(server)["dropped"] == [[1, key(0)]]


def test_the_page_pool_takes_a_running_session(walker):
    """Two answers grow until every page is taken and both wait for one: the server stops one of them."""
    with start(walker, 2, batch=2, context=2048, pool_mb=2) as server:
        def answer(i):
            body = text(prompt(cycle(i), 640, i), prompt_cache_key=key(i), max_tokens=1200)
            return server.request("/v1/completions", body, headers=PRIMARY)[0]

        with ThreadPoolExecutor(2) as pool:
            statuses = list(pool.map(answer, range(2)))
        assert sorted(status == 200 for status in statuses) == [False, True], statuses
        stopped = next(i for i in range(2) if statuses[i] != 200)
        assert "KV pool exhausted" in server.log()
        assert journal(server)["dropped"] == [[1, key(stopped)]]
