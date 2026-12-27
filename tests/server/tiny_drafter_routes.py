"""Which resident drafter serves a request (--drafter, --drafter-routes), and when a session stops drafting
(--draft-off-below), as a client and /metrics see it. Run with RAGON_SERVE_BIN naming the CUDA server."""

import contextlib
import json
import subprocess

import pytest

from tiny_recall import SYMBOLS, prompt, walk, write_drafter, write_target
from tiny_serve import serve
from tiny_server import CLEAN_ENV, UNTAKEN_PORT, samples, server_argv

# Each drafter always guesses the symbol this many places on, so what is accepted tells whose weights drafted.
STEPS = {"general": 1, "work": 3, "ask": 5}
ROUTES = {"work": "work", "swe-bench": "work", "ask": "ask", "night": "general", "*": "ask"}
FLAGS = ["--sessions", 1, "--batch", 1, "--max-context", 4096, "--prefix-kv-mb", 0, "--draft-head", "full", "--tree", 0]
TOKENS = 60


def ring(step: int) -> list:
    """Records whose walk goes `step` places on each time: one drafter's first guess, and never another's."""
    return [(symbol, SYMBOLS[(i + step) % 16]) for i, symbol in enumerate(SYMBOLS)]


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    path = tmp_path_factory.mktemp("routes")
    write_target(path, 4096)
    for name, step in STEPS.items():
        write_drafter(path / name, step=step)
    (path / "routes.json").write_text(json.dumps(ROUTES))
    return path


def drafters(models) -> list:
    return ["--draft", models / "general", "--drafter", f"work={models / 'work'}", "--drafter", f"ask={models / 'ask'}"]


@pytest.fixture(scope="module")
def routed(models):
    with serve(models, *FLAGS, *drafters(models), "--drafter-routes", models / "routes.json") as client:
        yield client


@pytest.fixture(scope="module")
def unrouted(models):
    """The same drafters without the table; the guard is off, so that only the drafts are counted."""
    with serve(models, *FLAGS, *drafters(models), "--draft-off-below", 0) as client:
        yield client


@pytest.fixture(scope="module")
def unguarded(models):
    """The server of `routed` but for the guard, which is off."""
    with serve(models, *FLAGS, *drafters(models), "--drafter-routes", models / "routes.json",
               "--draft-off-below", 0) as client:
        yield client


def counts(client) -> dict:
    """The counters of /metrics that this file is about: a name, or (name, drafter), to its value."""
    found = [(name.removeprefix("ragon:"), labels.get("drafter"), value) for name, labels, value in samples(client)
             if name.startswith(("ragon:spec_", "ragon:drafter_"))]
    return {(name, drafter) if drafter else name: value for name, drafter, value in found}


@contextlib.contextmanager
def counted(client):
    """What the counters, and /spec_stats' reasons for a choice, grew by; nothing that did not grow."""
    def read():
        return counts(client) | client.get("/spec_stats")["drafter_chosen"]
    grown, before = {}, read()
    yield grown
    grown.update({name: value - before[name] for name, value in read().items() if value != before[name]})


def served_by(client, path: str, body: dict) -> str:
    """The drafter the response names."""
    body = {"model": client.model, "temperature": 0, "repetition_detection": False, **body}
    with client.open_stream(path, body) as reply:
        assert reply.read()
        return reply.headers["x-ragon-drafter"]


def user(step: int) -> dict:
    return {"role": "user", "content": prompt(ring(step), 256, step)}


def tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}


def result(name: str) -> list:
    """A call of the tool and what it returned."""
    call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": "{}"}}
    return [{"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "found"}]


def turn_metadata(workload: str) -> dict:
    return {"client_metadata": {"x-codex-turn-metadata": json.dumps({"turn_id": "t", "ragon_workload": workload})}}


COMPLETIONS, CHAT, RESPONSES = "/v1/completions", "/v1/chat/completions", "/v1/responses"
REQUESTS = {  # what a request says of itself, the drafter it gets, and why
    "work": (COMPLETIONS, {"ragon": {"workload": "work"}}, "work", "declared"),
    "work-streamed": (COMPLETIONS, {"ragon": {"workload": "work"}, "stream": True}, "work", "declared"),
    "ask": (COMPLETIONS, {"ragon": {"workload": "ask"}}, "ask", "declared"),
    "swe-bench": (COMPLETIONS, {"ragon": {"workload": "swe-bench"}}, "work", "declared"),
    "night": (COMPLETIONS, {"ragon": {"workload": "night"}}, "general", "declared"),
    "star": (COMPLETIONS, {"ragon": {"workload": "phone"}}, "ask", "declared"),
    "turn-metadata": (RESPONSES, turn_metadata("work"), "work", "declared"),
    "turn-metadata-streamed": (RESPONSES, {**turn_metadata("work"), "stream": True}, "work", "declared"),
    "hint-before-tools": (CHAT, {"ragon": {"workload": "ask"}, "tools": [tool("shell")]}, "ask", "declared"),
    "shell-tool": (CHAT, {"tools": [tool("shell")]}, "work", "inferred"),
    "tool-result": (CHAT, {"tools": [tool("lookup")], "messages": result("lookup")}, "work", "inferred"),
    "no-tools": (CHAT, {}, "ask", "inferred"),
    "other-tool": (CHAT, {"tools": [tool("lookup")]}, "ask", "default"),
}


@pytest.mark.parametrize("name", REQUESTS)
def test_a_request_is_drafted_by_the_drafter_its_route_names(routed, name):
    path, fields, drafter, how = REQUESTS[name]
    step = STEPS[drafter]
    asks = {COMPLETIONS: {"prompt": prompt(ring(step), 256, step), "max_tokens": TOKENS},
            CHAT: {"max_tokens": TOKENS}, RESPONSES: {"input": [user(step)], "max_output_tokens": TOKENS}}[path]
    if path == CHAT:
        fields = {**fields, "messages": [user(step), *fields.get("messages", [])]}
    with counted(routed) as grown:
        assert served_by(routed, path, {**asks, **fields}) == drafter
    # Every guess of this drafter is right, so nearly all the answer is its drafts; no other drafter drafted.
    assert grown.pop(("spec_accepted_tokens_total", drafter)) > 0.8 * TOKENS
    assert grown.pop(("spec_drafted_tokens_total", drafter)) > 0.8 * TOKENS
    assert grown == {how: 1}


def test_without_routes_every_request_is_drafted_by_general(unrouted):
    text = prompt(ring(STEPS["work"]), 256, 0)
    with counted(unrouted) as grown:
        assert served_by(unrouted, COMPLETIONS, {"prompt": text, "max_tokens": TOKENS,
                                                 "ragon": {"workload": "work"}}) == "general"
    assert set(grown) == {("spec_drafted_tokens_total", "general"), "default"}  # and none of its drafts was accepted


def test_a_conversation_can_change_its_drafter(routed):
    """The next turn of a resident session under another hint: /metrics counts the change, the answer is the same."""
    records = ring(STEPS["work"])
    text = prompt(records, 256, 1)

    def ask(text: str, workload: str) -> str:
        out = routed.post(COMPLETIONS, {"model": routed.model, "prompt": text, "max_tokens": TOKENS,
                                        "temperature": 0, "repetition_detection": False,
                                        "ragon": {"workload": workload}})
        return out["choices"][0]["text"]

    assert ask(text, "ask") == walk(records, TOKENS)
    for workload, changes in (("ask", 0), ("work", 1), ("work", 0), ("night", 1)):
        text += walk(records, TOKENS) + "\n"
        with counted(routed) as grown:
            assert ask(text, workload) == walk(records, TOKENS)
        assert grown.get("drafter_changes_total", 0) == changes, workload
        accepted = {name[1] for name in grown if name[0] == "spec_accepted_tokens_total"}
        assert accepted == ({"work"} if workload == "work" else set())


def test_a_session_stops_drafting_while_its_drafts_are_wrong(routed, unguarded):
    """Every symbol names both its neighbours, so the symbol before the walk tells which way it goes: down, where
    general is never right, or up, where it always is."""
    both = ring(1) + [(value, key) for key, value in ring(1)]
    down, up = walk(both, 100, "B"), walk(both, 100, "P")
    text = prompt(both, 512, 0, "B")
    hint = {"ragon": {"workload": "night"}}  # general's route

    def turns(client) -> list:
        out = []
        for ask, answer in ((text, down), (text + down + "P\n", up)):
            with counted(client) as grown:
                got = client.post(COMPLETIONS, {"model": client.model, "prompt": ask, "max_tokens": 100,
                                                "temperature": 0, "repetition_detection": False, **hint})
            assert got["choices"][0]["text"] == answer
            stats = client.get("/spec_stats")
            now = counts(client)
            assert now["drafter_switches_total"] == stats["drafter_switches"]
            assert now["drafter_off_steps_total"] == stats["drafter_off_steps"]
            out.append((grown.get("drafter_switches_total", 0), grown.get("drafter_off_steps_total", 0)))
        return out

    # Off after 16 steps of one token, then a probe after every 16 plain steps; on again once probes are right.
    (off, plain), (on, last) = turns(routed)
    assert (off, plain) == (1, 79)
    assert on == 1 and 0 < last < 50
    assert turns(unguarded) == [(0, 0), (0, 0)]


@pytest.mark.parametrize("routes, extra, error", [
    ({"work": "missing"}, [], "the drafter routes name the drafter missing, which is not loaded"),
    ({"wrok": "work"}, [], "the drafter routes name an unknown workload 'wrok'"),
    (None, ["--drafter", "work"], "--drafter wants ID=DIR, got 'work'"),
], ids=["not-loaded", "unknown-workload", "no-directory"])
def test_a_wrong_table_stops_the_start(models, tmp_path, routes, extra, error):
    flags = [*FLAGS, *drafters(models), *extra]
    if routes is not None:
        (tmp_path / "routes.json").write_text(json.dumps(routes))
        flags += ["--drafter-routes", tmp_path / "routes.json"]
    done = subprocess.run(server_argv(models, "--port", UNTAKEN_PORT, *map(str, flags)), env=CLEAN_ENV,
                          capture_output=True, text=True, timeout=30)
    assert (done.returncode, error in done.stderr) == (2, True), done.stderr[-2000:]
