"""The repetition stop rule: an answer that loops is cut where the server's flags or the request say, and not when they
switch it off. Run with RAGON_SERVE_BIN naming the CUDA server."""

import contextlib
import subprocess

import pytest

from tiny_recall import SYMBOLS, prompt, walk, write_drafter, write_target
from tiny_serve import serve
from tiny_server import CLEAN_ENV, UNTAKEN_PORT, samples, server_argv

TOKENS = 250
# The walk over all the symbols is the drafter's first guess each time, so its steps end past the token that is cut at.
FLAGS = ["--sessions", 1, "--batch", 1, "--max-context", 1024, "--prefix-kv-mb", 0, "--draft-head", "full",
         "--draft-off-below", 0]
LOOPS = {size: [(SYMBOLS[i], SYMBOLS[(i + 1) % size]) for i in range(size)] for size in (1, 3, 16)}
SERVERS = {"default": [], "off": ["--repetition-detection", "off"],
           "custom": ["--repetition-detection", "8,2,5,20", "--repetition-report", "completed"]}


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("repetition")
    write_target(path, 1024)
    write_drafter(path / "drafter")
    return path


@pytest.fixture(scope="module")
def servers(model):
    with contextlib.ExitStack() as stack:
        yield {name: stack.enter_context(serve(model, *FLAGS, "--draft", model / "drafter", *flags))
               for name, flags in SERVERS.items()}


def stops(client) -> float:
    value, = [value for name, _, value in samples(client) if name == "ragon:repetition_stops_total"]
    return value


CASES = [  # the server, the request's own rule, the loop's length, the tokens after which it is cut (None: it is not)
    ("default", None, 16, 192), ("default", None, 3, 36), ("default", None, 1, 64),
    ("default", True, 3, 36),
    ("default", False, 16, None), ("default", False, 3, None), ("default", False, 1, None),
    ("default", {"min_count": 2}, 16, 32), ("default", {"min_count": 3}, 16, 48),
    ("default", {"max_pattern_size": 15}, 16, None), ("default", {"min_pattern_size": 4}, 3, 72),
    ("default", {"max_run": 5}, 1, 5),
    ("off", None, 16, None), ("off", None, 3, None), ("off", None, 1, None),
    ("off", {"max_pattern_size": 8, "min_pattern_size": 2, "min_count": 4}, 3, 12), ("off", {"max_run": 7}, 1, 7),
    ("custom", None, 16, None), ("custom", None, 3, 15), ("custom", None, 1, 20),
]


def body(client, rule, size: int, tokens: int = TOKENS) -> dict:
    own = {} if rule is None else {"repetition_detection": rule}
    return {"model": client.model, "prompt": prompt(LOOPS[size], 128, size), "max_tokens": tokens, "temperature": 0,
            **own}


@pytest.mark.parametrize("name, rule, size, cut", CASES, ids=lambda value: str(value).replace(" ", ""))
def test_a_loop_is_cut_where_the_rule_says(servers, name, rule, size, cut):
    client = servers[name]
    before = stops(client)
    result = client.post("/v1/completions", body(client, rule, size))
    choice, = result["choices"]
    assert (choice["text"], choice["finish_reason"], result["usage"]["completion_tokens"]) == (
        walk(LOOPS[size], cut or TOKENS), "repetition" if cut else "length", cut or TOKENS)
    assert stops(client) - before == (cut is not None)


@pytest.mark.parametrize("size, cut", [(16, 192), (1, 64)])
def test_an_answer_one_token_short_of_the_rule_is_whole(servers, size, cut):
    choice, = servers["default"].post("/v1/completions", body(servers["default"], None, size, cut - 1))["choices"]
    assert (choice["text"], choice["finish_reason"]) == (walk(LOOPS[size], cut - 1), "length")


def test_nothing_is_streamed_past_the_cut(servers):
    client = servers["default"]
    accepted = client.get("/spec_stats")["accepted"]
    status, events = client.stream("/v1/completions", {**body(client, None, 16), "stream": True})
    choices = [choice for event in events if event["data"] != "[DONE]" for choice in event["data"]["choices"]]
    assert status == 200 and "".join(choice["text"] for choice in choices) == walk(LOOPS[16], 192)
    assert [choice["finish_reason"] for choice in choices if choice["finish_reason"]] == ["repetition"]
    assert client.get("/spec_stats")["accepted"] > accepted + 100  # several tokens a step


@pytest.mark.parametrize("name, cut, status, details", [("default", 36, "incomplete", {"reason": "repetition"}),
                                                        ("custom", 15, "completed", None)])
def test_how_a_response_reports_the_cut(servers, name, cut, status, details):
    client = servers[name]
    ask = {"model": client.model, "input": prompt(LOOPS[3], 128, 3), "max_output_tokens": TOKENS, "temperature": 0}
    code, events = client.stream("/v1/responses", {**ask, "stream": True})
    end = events[-1]
    assert (code, end["event"], end["data"]["type"]) == (200, f"response.{status}", f"response.{status}")
    for response in (client.post("/v1/responses", ask), end["data"]["response"]):
        assert (response["status"], response.get("incomplete_details")) == (status, details)
        assert (response["stop_reason"], response["usage"]["output_tokens"]) == ("repetition", cut)


@pytest.mark.parametrize("flags", [["--repetition-detection", "8,2,5"], ["--repetition-detection", "8,2,1,20"],
                                   ["--repetition-report", "failed"]], ids=["three-numbers", "one-repeat", "report"])
def test_a_wrong_flag_stops_the_start(model, flags):
    done = subprocess.run(server_argv(model, "--port", UNTAKEN_PORT, *flags), env=CLEAN_ENV, capture_output=True,
                          text=True, timeout=30)
    assert done.returncode == 2 and flags[0] in done.stderr, done.stderr[-2000:]
