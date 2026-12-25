"""One turn of the real `ragon app-server` on a real ragon-serve: its own request, and its own parser for the answer.

Run with RAGON_SERVE_BIN naming the built server and RAGON_BIN the `ragon` program of the same release. Without RAGON_BIN
no case runs, and CTest reports the contract as skipped, not as passed.
"""

import contextlib
import json
import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from relay import relay
from tiny_checkpoint import write_checkpoint
from tiny_server import running_server

# The tiny tokenizer has a token for each byte, and the program's prompt has 50,000 of them. In half this context the
# program would compact the conversation at the end of the turn, with a second request.
CONTEXT = 262144
TURN_SECONDS = 20
# One attempt for each request: a second one would hide a stream the program refused. And no memories: their
# background request would take the server's only session and be counted with the turn's.
SETTINGS = ["model_providers.ragon.stream_max_retries=0", "features.memories=false"]
# What the program tells its client about a turn.
TOLD = {"item/started", "item/agentMessage/delta", "item/completed", "thread/tokenUsage/updated", "error",
        "turn/completed"}


@pytest.fixture(scope="module")
def program():
    if not (named := os.environ.get("RAGON_BIN")):
        pytest.skip("not run: RAGON_BIN names no ragon program")
    return Path(named).resolve(strict=True)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-app-server")
    write_checkpoint(path, context=CONTEXT)
    return path


@pytest.fixture
def tiny_server(program, checkpoint):
    # A server for each turn: the engine keeps the only session for its thread for 30 seconds.
    with running_server(checkpoint, "--sessions", "1", "--batch", "1", "--max-context", str(CONTEXT), "--no-kv-pages",
                        "--prefix-kv-mb", "0") as client:
        yield client


def counted(server):
    """The tokens the server has counted itself, over all its requests, in the program's words."""
    status, text = server.request("/metrics")
    assert status == 200
    prompt, generated, cached = (int(float(re.search(rf"^sglang:{name}_tokens_total\S* (\S+)$", text, re.M)[1]))
                                 for name in ("prompt", "generation", "cached"))
    output = generated - 1  # /metrics counts the stop token, a response's usage does not
    return {"inputTokens": prompt, "cachedInputTokens": cached, "outputTokens": output, "totalTokens": prompt + output}


@contextlib.contextmanager
def app_server(program, home, url):
    """A client of `ragon app-server` in an empty home, whose only model server is `url`: call(method, params) gives the
    result, and `notes` gets every notification."""
    (home / ".ragon").mkdir(parents=True)
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "CODEX_HOME": str(home / ".ragon"),
           "DREAMFERENCE_VLLM_HOST": url}
    log = home / "stderr.log"
    argv = [program, *(word for setting in SETTINGS for word in ("-c", setting)), "app-server"]
    with log.open("w") as errors:
        proc = subprocess.Popen(argv, cwd=home, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                text=True)
    notes, replies = queue.Queue(), queue.Queue()

    def read():
        for line in proc.stdout:
            message = json.loads(line)
            (notes if "method" in message else replies).put(message)

    threading.Thread(target=read, daemon=True).start()

    def send(message):
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()

    def call(method, params):
        send({"id": method, "method": method, "params": params})
        try:
            reply = replies.get(timeout=TURN_SECONDS)
        except queue.Empty:
            pytest.fail(f"no answer to {method} (exit {proc.poll()})\n{log.read_text()[-4000:]}")
        assert reply["id"] == method and "result" in reply, reply
        return reply["result"]

    try:
        call("initialize", {"clientInfo": {"name": "tiny", "version": "0"}})
        send({"method": "initialized"})
        yield call, notes
    finally:
        proc.kill()
        proc.wait()


def turn(program, server, home, change_request=None, change_events=None, source=None, first_words=None):
    """What the server got and the program told its client in one turn. The usage told is replaced by whether it is what
    the server counted. The answers come from `source`, if it is not the server itself; `first_words` is set when the
    client gets the first text."""
    with relay(source or server, change_request, change_events) as (url, requests):
        with app_server(program, home, url) as (call, notes):
            thread = call("thread/start", {"cwd": str(home)})["thread"]["id"]
            call("turn/start", {"threadId": thread, "input": [{"type": "text", "text": "Reply."}]})
            told, deadline = [], time.monotonic() + TURN_SECONDS
            while not told or told[-1]["method"] != "turn/completed":
                try:
                    told.append(notes.get(timeout=max(0, deadline - time.monotonic())))
                except queue.Empty:
                    pytest.fail(f"the turn did not end: {told}")
                if first_words and told[-1]["method"] == "item/agentMessage/delta":
                    first_words.set()
    request, = requests
    client = []
    for note in told:
        kind, params = note["method"], note["params"]
        if kind not in TOLD or params["threadId"] != thread or params.get("item", {}).get("type") == "userMessage":
            continue
        if kind == "item/agentMessage/delta" and client[-1][0] == kind:
            client[-1] = (kind, client[-1][1] + params["delta"])
        elif kind == "item/agentMessage/delta":
            client.append((kind, params["delta"]))
        elif kind == "thread/tokenUsage/updated":
            last, counts = params["tokenUsage"]["last"], counted(server)
            client.append((kind, counts["inputTokens"] > 0 and {name: last[name] for name in counts} == counts))
        elif kind == "turn/completed":
            client.append((kind, params["turn"]["status"]))
        elif kind == "error":
            client.append((kind, params["error"]["message"]))
        else:
            client.append((kind, params["item"]["type"], params["item"].get("text")))
    return {"tools": bool(request["tools"]), "own cache key": request["prompt_cache_key"] == thread, "client": client}


STARTED = ("item/started", "agentMessage", "")
DELTAS = ("item/agentMessage/delta", "OK")
DONE = ("item/completed", "agentMessage", "OK")
USAGE = ("thread/tokenUsage/updated", True)
END = ("turn/completed", "completed")
GOOD = {"tools": True, "own cache key": True, "client": [STARTED, DELTAS, DONE, USAGE, END]}


def test_turn(program, tiny_server, tmp_path):
    assert turn(program, tiny_server, tmp_path / "home") == GOOD


def test_the_first_words_come_before_the_end(program, tiny_server, tmp_path):
    """Behind the clean relay stands one that keeps back what follows the first text until the client has that text."""
    first_words, in_time = threading.Event(), []

    def hold(events):
        for event in events:
            yield event
            if name_of(event) == "output_text.delta" and not in_time:
                in_time.append(first_words.wait(TURN_SECONDS / 2))

    with relay(tiny_server, change_events=hold) as (url, _):
        seen = turn(program, tiny_server, tmp_path / "home", source=SimpleNamespace(url=url), first_words=first_words)
    assert (seen, in_time) == (GOOD, [True])


def name_of(event):
    return event.partition("\n")[0].removeprefix("event: response.")


def drop(name):
    return lambda events: (event for event in events if name_of(event) != name)


def swap(one, other):
    """`one` comes only when `other` has, and what stood between them stays there."""
    def change(events):
        for event in events:
            if name_of(event) == one:
                held = [event]
                while name_of(event := next(events)) != other:
                    held.append(event)
                yield from (event, *held[1:], held[0])
            else:
                yield event
    return change


def usage(edit):
    def change(events):
        for event in events:
            if name_of(event) == "completed":
                name, data = event.split("\ndata: ")
                payload = json.loads(data)
                edit(payload["response"])
                event = f"{name}\ndata: {json.dumps(payload)}"
            yield event
    return change


def one_token_more(response):
    response["usage"]["input_tokens"] += 1
    response["usage"]["total_tokens"] += 1


CLOSED = "stream disconnected before completion: stream closed before response.completed"


# The program needs no response.created: without it a turn is the same to its client.
@pytest.mark.parametrize("change, client", [
    pytest.param(drop("output_item.added"), [("item/started", "agentMessage", "OK"), DONE, USAGE, END], id="no-added"),
    pytest.param(drop("output_item.done"), [STARTED, DELTAS, USAGE, END], id="no-done"),
    pytest.param(drop("completed"), [STARTED, DELTAS, DONE, ("error", CLOSED), ("turn/completed", "failed")],
                 id="no-completed"),
    pytest.param(swap("output_item.added", "output_text.delta"),
                 [STARTED, ("item/agentMessage/delta", "K"), DONE, USAGE, END], id="delta-before-added"),
    pytest.param(swap("output_item.done", "completed"), [STARTED, DELTAS, USAGE, END], id="completed-before-done"),
    pytest.param(usage(lambda response: response.pop("usage")), [STARTED, DELTAS, DONE, END], id="no-usage"),
    pytest.param(usage(one_token_more), [STARTED, DELTAS, DONE, ("thread/tokenUsage/updated", False), END],
                 id="wrong-usage"),
])
def test_a_changed_answer_shows(program, tiny_server, tmp_path, change, client):
    """Each fault between server and program changes what test_turn compares, in the way named here."""
    assert client != GOOD["client"]
    assert turn(program, tiny_server, tmp_path / "home", change_events=change) == {**GOOD, "client": client}


def test_missing_tools_show(program, tiny_server, tmp_path):
    seen = turn(program, tiny_server, tmp_path / "home", change_request=lambda body: {**body, "tools": []})
    assert seen == {**GOOD, "tools": False}
