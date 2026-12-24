"""GET /histories on a real server (serve/history_journal.hpp): two slots hold keyed sessions of the primary, a third
evicts the least recently used one, whose key is then listed once; used again, it leaves the list; a local client's key
of 64 hex digits is never listed, also when its session is dropped; a restart has a new boot; only a request marked as
the primary's gets the answer. Run explicitly with RAGON_SERVE_BIN (class gpu)."""

import pytest

from tiny_checkpoint import write_checkpoint
from tiny_server import running_server

CONTEXT = 1024
PRIMARY = {"X-Ragon-Link": "primary"}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-histories")
    write_checkpoint(path, recall=True, context=CONTEXT)
    return path


def serve(checkpoint):
    # Two slots, no protection window (a third keyed session would wait 30 s for one), no prefix store.
    return running_server(checkpoint, "--sessions", "2", "--batch", "1", "--session-protect-seconds", "0",
                          "--max-context", str(CONTEXT), "--kv-pool-mb", "64", "--prefix-kv-mb", "0")


def key(i):
    return f"{i + 1:064x}"


def ask(server, i, headers=PRIMARY):
    # Each session has its own prompt: a prompt that a slot already holds would be forked from it, and the fork keeps
    # that slot and takes the other one (session 1 forked from session 0 at 226 tokens), not the least recently used.
    server.post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": "ABCDEF"[i] * 200}], "max_tokens": 2, "temperature": 0,
        "prompt_cache_key": key(i), "chat_template_kwargs": {"enable_thinking": False}}, headers=headers)


def journal(server):
    status, out = server.request("/histories", headers=PRIMARY)
    assert status == 200, out
    return out


def dropped(server):
    return [k for _, k in journal(server)["dropped"]]


def test_histories(checkpoint):
    with serve(checkpoint) as server:
        start = journal(server)
        assert (start["first"], start["last"], start["dropped"]) == (1, 0, [])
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
        assert dropped(server) == [key(1), key(2), key(0)]
        boot = journal(server)["boot"]
        status, _ = server.request("/histories", {}, method="POST", headers=PRIMARY)
        assert status == 404
    with serve(checkpoint) as server:
        again = journal(server)
        assert again["boot"] != boot and (again["first"], again["last"], again["dropped"]) == (1, 0, [])
