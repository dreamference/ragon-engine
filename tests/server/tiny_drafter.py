"""Greedy answers with the block drafter and without it. Run with RAGON_SERVE_BIN naming the CUDA server."""

import itertools
import json
import os
import random
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import stream_chat_parts
from tiny_recall import END, LINE, STOP_LINE, SYMBOLS, THINK_END, cycle, prompt, walk, write_drafter, write_target
from tiny_serve import complete, serve

LENGTH, TOKENS = 512, 150
FLAGS = ["--sessions", 1, "--batch", 1, "--max-context", 1024, "--prefix-kv-mb", 0]
# Every step drafts (the server stops drafting for an answer whose drafts are rarely right).
DRAFT = ["--draft-head", "full", "--draft-off-below", 0]
OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def blocks(seed: int) -> list:
    """A cycle that keeps runs of the alphabet: the drafter is right inside a run and wrong at its end."""
    order = [SYMBOLS[i:i + 4] for i in range(0, 16, 4)]
    rest = order[1:]
    random.Random(seed).shuffle(rest)
    text = order[0] + "".join(run[1:] + run[:1] if seed % 2 else run for run in rest)
    return list(zip(text, text[1:] + text[:1]))


def cases() -> dict:
    """Name to prompt and answer."""
    once = {f"runs-{seed}": blocks(seed) for seed in range(3)} | {"shuffled": cycle(7)}
    once["ends"] = [(key, END if key == "K" else value) for key, value in blocks(2)]
    out = {name: (records, "") for name, records in once.items()}
    # Every symbol names both its neighbours: the recurrent state alone tells which way the walk goes.
    for seed in range(4):
        ring = blocks(seed) if seed < 3 else cycle(8)
        both = ring + [(value, key) for key, value in ring]
        out[f"forward-{seed}"] = both, dict(map(reversed, ring))["A"]
        out[f"back-{seed}"] = both, dict(ring)["A"]
    return {name: (prompt(records, LENGTH, seed, before), walk(records, TOKENS, before))
            for seed, (name, (records, before)) in enumerate(out.items())}


def answers(client) -> dict:
    return {name: complete(client, text, TOKENS) for name, (text, _) in cases().items()}


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    path = tmp_path_factory.mktemp("target")
    write_target(path, 1024)
    write_drafter(path / "drafter")
    return path


@pytest.fixture(scope="module")
def plain(target):
    """The answers without a drafter, checked against the prompts."""
    with serve(target, *FLAGS) as client:
        got = answers(client)
        assert client.request("/spec_stats")[1]["steps"] == 0
    assert {name: answer[:2] for name, answer in got.items()} == {
        name: (text, "length" if len(text) == TOKENS else "stop") for name, (_, text) in cases().items()}
    return got


@pytest.mark.parametrize("flags, used", [([], "tree_steps"), (["--tree", 0], None),
                                         (["--lookup", 2], "lookup_steps")],
                         ids=["tree", "chain", "lookup"])
def test_drafter_does_not_change_greedy_output(target, plain, flags, used):
    with serve(target, *FLAGS, "--draft", target / "drafter", *DRAFT, *flags) as client:
        got = answers(client)
        stats = client.request("/spec_stats")[1]
    assert got == plain
    # Drafts were taken, and drafts were refused at once: both ways to a wrong token were tried.
    assert stats["steps"] > 0 and stats["drafter_off_steps"] == 0, stats
    assert stats["accepted"] > 0 and stats["accept_histogram"][0] > 0, stats
    assert (stats["tree_steps"] > 0) == (flags != ["--tree", 0]), stats
    assert used is None or stats[used] > 0, stats


# This model's best token leads by about 19 and its next one by about 10, hence the large values.
PENALTIES = [{"presence_penalty": 20}, {"presence_penalty": -20}, {"repetition_penalty": 0.25},
             {"presence_penalty": 6, "repetition_penalty": 4}, {}]
SCHEMA = {"response_format": {"type": "json_schema", "json_schema": {"name": "one", "schema": {
    "type": "object", "additionalProperties": False, "required": ["a"],
    "properties": {"a": {"type": "string"}}}}}}


def penalised(client, at_once: int, penalties=PENALTIES, schema=SCHEMA) -> list:
    """The greedy answer to every prompt and penalty, `at_once` requests at a time, `schema` on every other prompt."""
    def ask(case):
        (text, _), penalty, more = case
        result = client.post("/v1/chat/completions", {
            "model": client.model, "messages": [{"role": "user", "content": text}], "max_tokens": 24, "temperature": 0,
            "repetition_detection": False, **OFF, **penalty, **more})
        return result["choices"][0]["message"]["content"], result["usage"]["completion_tokens"]

    asked = [(case, penalty, schema if i % 2 else {}) for i, case in enumerate(list(cases().values())[4:10])
             for penalty in penalties]
    with ThreadPoolExecutor(at_once) as pool:
        return list(pool.map(ask, asked))


@pytest.fixture(scope="module")
def penalised_plain(target):
    with serve(target, *FLAGS) as client:
        got = penalised(client, 1)
    # Every penalty changes some answer, so a drafter that dropped one would show.
    for i in range(len(PENALTIES) - 1):
        assert any(got[at + i] != got[at + len(PENALTIES) - 1] for at in range(0, len(got), len(PENALTIES))), PENALTIES[i]
    return got


@pytest.mark.parametrize("at_once", [1, 2])
@pytest.mark.parametrize("flags", [[], ["--tree", 0], ["--lookup", 2], ["--draft-off-below", 20]],
                         ids=["tree", "chain", "lookup", "guard"])
def test_a_penalised_answer_is_the_one_without_a_drafter(target, penalised_plain, flags, at_once):
    with serve(target, "--sessions", at_once, "--batch", at_once, *FLAGS[4:], "--draft", target / "drafter", *DRAFT,
               *flags) as client:
        assert penalised(client, at_once) == penalised_plain
        stats = client.request("/spec_stats")[1]
    assert stats["drafted"] > stats["accepted"] > 0, stats
    assert (stats["batched_steps"] > 0) == (at_once > 1), stats
    rows = stats["plain_rows"]
    assert (rows["guard_off"] > 0) == ("--draft-off-below" in flags), stats
    assert (stats["ride_steps"] > 0) == ("--draft-off-below" in flags and at_once > 1), stats
    assert rows["sampling"] == rows["fanout"] == 0, stats


def test_a_penalised_request_rides_along(target):
    """After this penalty every draft is wrong, which switches drafting off after 16 steps. The request then takes one row
    in the batches of the three beside it, which draft on, and draws from all of that row."""
    beside = [{"presence_penalty": -20}, {}, {}, {}]
    with serve(target, *FLAGS) as client:
        alone = penalised(client, 1, beside, {})
    with serve(target, "--sessions", 4, "--batch", 4, *FLAGS[4:], "--draft", target / "drafter", "--draft-head", "full",
               "--draft-off-below", 20) as client:
        assert penalised(client, 4, beside, {}) == alone
        assert client.request("/spec_stats")[1]["ride_steps"] > 5


def test_every_penalty_drafts(target):
    with serve(target, *FLAGS, "--draft", target / "drafter", *DRAFT) as client:
        for penalty in PENALTIES[:-1]:
            before = client.request("/spec_stats")[1]["drafted"]
            client.post("/v1/completions", {"model": client.model, "prompt": cases()["runs-0"][0], "max_tokens": 40,
                                            "repetition_detection": False, "seed": 1, **penalty})
            assert client.request("/spec_stats")[1]["drafted"] > before, penalty


@pytest.fixture(scope="module")
def unwritable(tmp_path_factory):
    """The target with a tokenizer that has no token for "Z", so a grammar that asks for one allows no token there."""
    path = tmp_path_factory.mktemp("unwritable")
    write_target(path, 4096)
    write_drafter(path / "drafter")
    tokenizer = json.loads((path / "tokenizer.json").read_text())
    del tokenizer["model"]["vocab"]["Z"]
    (path / "tokenizer.json").write_text(json.dumps(tokenizer))
    return path


def dead_end(client, value: str, beside: bool, penalty: float) -> dict:
    """What a request leaves behind whose grammar ends in a value that cannot be written, and what a request
    decoded beside it writes."""
    # Long enough to outlast the request on every drafter: 400 tokens took 32 ms, and the request 37 ms.
    long = {"model": client.model, "prompt": cases()["runs-0"][0], "max_tokens": 3000, "temperature": 0,
            "repetition_detection": False, "ignore_eos": True}
    text = cases()["runs-1"][0]
    schema = {"type": "object", "additionalProperties": False, "required": ["a"], "properties": {"a": {"const": value}}}
    ask = {"model": client.model, "prompt": text, "max_tokens": 200, "temperature": 0, "repetition_detection": False,
           "presence_penalty": penalty,
           "response_format": {"type": "json_schema", "json_schema": {"name": "one", "schema": schema}}}
    alone = None if beside else client.post("/v1/completions", long)
    status, answer = client.request("/v1/completions", ask)
    with ThreadPoolExecutor(1) as pool:
        neighbour = pool.submit(client.post, "/v1/completions", long) if beside else None
        _, events = client.stream("/v1/completions", {**ask, "stream": True})
        during = neighbour is None or not neighbour.done()
        events = [event["data"] for event in events if event["data"] != "[DONE]"]
        written = "".join(choice.get("text") or "" for event in events for choice in event.get("choices", []))
        errors = [event["error"]["message"] for event in events if "error" in event]
        other = (neighbour.result() if beside else alone)["choices"][0]["text"]
    # The conversation goes on in the same session, from the end of its last prompt; a session that was reset has nothing.
    after = client.post("/v1/completions", {"model": client.model, "prompt": text + written + "x\n", "max_tokens": 20,
                                            "temperature": 0, "repetition_detection": False})
    nonfinite, = re.findall(r"ragon:nonfinite_logits_total\{[^}]*\} (\S+)", client.get("/metrics"))
    assert during, "the request beside it had ended"
    return {"written": written, "errors": errors, "whole": (status, answer["error"]["message"]),
            "after": after["choices"][0]["text"], "cached": after["usage"]["prompt_tokens_details"]["cached_tokens"],
            "beside": other, "nonfinite": float(nonfinite)}


@pytest.mark.parametrize("penalty", [20, 0])
@pytest.mark.parametrize("value", ["Z", "ABCZ"])  # the drafter proposes the A, B and C, so the dead end follows a draft
@pytest.mark.parametrize("at_once", [1, 2])
@pytest.mark.parametrize("flags", [[], ["--tree", 0], ["--lookup", 2]], ids=["tree", "chain", "lookup"])
def test_a_grammar_that_allows_no_token_ends_as_without_a_drafter(unwritable, flags, at_once, value, penalty):
    context = ["--max-context", 4096, "--prefix-kv-mb", 0]
    with serve(unwritable, *FLAGS[:4], *context) as client:
        plain = dead_end(client, value, False, penalty)
    assert plain["written"].endswith('"' + value[:-1]) and plain["nonfinite"] == 0, plain
    assert len(plain["errors"]) == 1 and "allows no token" in plain["errors"][0], plain
    assert plain["cached"] >= LENGTH, plain
    with serve(unwritable, "--sessions", 2, "--batch", at_once, *context, "--draft", unwritable / "drafter", *DRAFT,
               *flags) as client:
        assert dead_end(client, value, at_once > 1, penalty) == plain
        stats = client.request("/spec_stats")[1]
    assert stats["drafted"] > stats["accepted"] > 0 and (stats["batched_steps"] > 0) == (at_once > 1), stats


def test_plain_rows_are_counted_by_reason(target):
    text = cases()["runs-0"][0]
    flags = ["--sessions", 2, "--batch", 2, *FLAGS[4:], "--fanout-plain-above", 1, "--draft", target / "drafter", *DRAFT]
    with serve(target, *flags) as client:
        def rows():
            return client.request("/spec_stats")[1]["plain_rows"]

        def ask(tokens, **fields):
            client.post("/v1/completions", {"model": client.model, "prompt": text, "max_tokens": tokens, "temperature": 0,
                                            "repetition_detection": False, **fields})

        ask(30, presence_penalty=1.5)
        assert rows() == {"sampling": 0, "guard_off": 0, "fanout": 0}
        ask(30, temperature=1, top_k=0, ignore_eos=True)
        assert rows() == {"sampling": 29, "guard_off": 0, "fanout": 0}
        ask(2000, ignore_eos=True)  # to the context's end, drafting all the way
        assert rows() == {"sampling": 29, "guard_off": 0, "fanout": 0}
        ask(200, ignore_eos=True, n=2)
        now = rows()
        assert now["fanout"] > 0 and now["sampling"] == 29, now
        metrics = client.request("/metrics")[1]
        for reason, count in now.items():
            assert re.search(rf'ragon:plain_rows_total{{model_name="[^"]*",reason="{reason}"}} {count}\n', metrics), reason


@pytest.mark.parametrize("flags", [None, [], ["--tree", 0], ["--lookup", 2]], ids=["plain", "tree", "chain", "lookup"])
def test_thinking_budget_holds_on_every_decode_path(target, flags):
    """The answer's walk is this model's thinking, so where the span ends shows whether a draft went past the budget."""
    records = blocks(0)
    ask = {"messages": [{"role": "user", "content": prompt(records, LENGTH, 0)}], "max_tokens": 60, "temperature": 0,
           "repetition_detection": False}
    draft = [] if flags is None else ["--draft", target / "drafter", *DRAFT, *flags]
    with serve(target, *FLAGS, *draft) as client:
        for budget in (None, 0, 1, 20, 21, 27):
            body = {**ask, "model": client.model, "thinking_token_budget": budget}
            result = client.post("/v1/chat/completions", body)
            message = result["choices"][0]["message"]
            thought = message.get("reasoning_content", "")
            assert thought == walk(records, 60 if budget is None else budget), budget
            used = result["usage"]["completion_tokens_details"]["reasoning_tokens"]
            assert used == 60 if budget is None else budget < used <= budget + 3, used
        if flags is not None:
            assert client.request("/spec_stats")[1]["accepted"] > 0


def test_responses_thinking_budget(target):
    records = blocks(0)
    with serve(target, *FLAGS) as client:
        body = {"input": prompt(records, LENGTH, 0), "model": client.model, "max_output_tokens": 60,
                "temperature": 0, "repetition_detection": False}
        for budget in (0, 7):
            reply = client.post("/v1/responses", {**body, "thinking_token_budget": budget})
            thought = "".join(part["text"] for item in reply["output"] if item["type"] == "reasoning"
                              for part in item["content"])
            assert thought == walk(records, budget)
        body["reasoning"] = {"effort": "none"}

        def answer(fields):
            reply = client.post("/v1/responses", {**body, **fields})
            assert not any(item["type"] == "reasoning" for item in reply["output"])
            return [item["content"] for item in reply["output"]]

        assert answer({}) == answer({"thinking_token_budget": 0})


@pytest.mark.parametrize("flags", [None, [], ["--tree", 0], ["--lookup", 2]], ids=["plain", "tree", "chain", "lookup"])
def test_thinking_budgets_in_one_batch(target, flags):
    """Requests decoded together, each with its own budget or none, answer as each does alone."""
    records = blocks(0)
    draft = [] if flags is None else ["--draft", target / "drafter", *DRAFT, *flags]
    with serve(target, "--sessions", 4, "--batch", 4, "--max-context", 1024, "--prefix-kv-mb", 0, *draft) as client:
        def ask(budget):
            result = client.post("/v1/chat/completions", {
                "model": client.model, "messages": [{"role": "user", "content": prompt(records, LENGTH, 0)}],
                "max_tokens": 300, "temperature": 0, "repetition_detection": False, "thinking_token_budget": budget})
            return result["choices"][0]["message"], result["usage"]["completion_tokens_details"]

        budgets = [None, 21, 90, 150]
        alone = [ask(budget) for budget in budgets]
        for budget, (message, _) in zip(budgets, alone):
            assert message["reasoning_content"] == walk(records, budget or 300)
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(ask, budgets)) == alone
        assert sum(map(int, re.findall(r"passes \((\d+) batched\)", client.log()))) > 0


def test_thinking_budgets_ride_along(target):
    """With drafting switched off for poor drafts, a request whose next token is free steps inside another's draft batch,
    budget or grammar or not, and answers as it does alone; its budget still counts every token."""
    records = blocks(0)
    flags = ["--sessions", 4, "--batch", 4, "--max-context", 1024, "--prefix-kv-mb", 0, "--draft", target / "drafter",
             "--draft-head", "full", "--draft-off-below", 20]
    schema = {"type": "json_schema", "json_schema": {"name": "one", "schema": {
        "type": "object", "additionalProperties": False, "required": ["a"], "properties": {"a": {"const": 1}}}}}
    with serve(target, *flags) as client:
        def ask(fields):
            result = client.post("/v1/chat/completions", {
                "model": client.model, "messages": [{"role": "user", "content": prompt(records, LENGTH, 0)}],
                "max_tokens": 300, "temperature": 0, "repetition_detection": False, **fields})
            return result["choices"][0]["message"], result["usage"]["completion_tokens_details"]

        def rides():
            return client.request("/spec_stats")[1]["ride_steps"]

        for arms in ([{"thinking_token_budget": n} for n in (90, 150, 210, 270)],
                     [{"thinking_token_budget": 200, "response_format": schema}, {"response_format": schema},
                      {"thinking_token_budget": 120}, {"thinking_token_budget": 250}]):
            alone = [ask(fields) for fields in arms]
            for fields, (message, _) in zip(arms, alone):
                assert message["reasoning_content"] == walk(records, fields.get("thinking_token_budget", 300))
            before = rides()
            with ThreadPoolExecutor(4) as pool:
                assert list(pool.map(ask, arms)) == alone
            assert rides() > before + 10  # 48 to 82 by how the four fall together


def write_tagged(path, *after, context=4096, **more):
    write_target(path, context, tag=after, **more)
    write_drafter(path / "drafter", tag="K", **more)
    return path


@pytest.fixture(scope="module")
def tagged(tmp_path_factory, pytestconfig):
    """Ends its answer with a line's end, writes "</think>" and answers again, without end."""
    path = tmp_path_factory.mktemp("tagged")
    if pytestconfig.getoption("--metal"):
        from tiny_recall import write_metal_models
        return write_metal_models(path, 4096, tag=(LINE,), draft_tag="K")
    return write_tagged(path, LINE)


TOOLS = {"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]}
# Each is chosen in another place: on the device, from its best few (the most it lists is 64), or from the whole row.
CHOICES = [{"temperature": 0}, {"temperature": 0.01, "seed": 1}, {"temperature": 0.01, "seed": 1, "top_k": 64},
           {"temperature": 0.01, "seed": 1, "top_k": 0}, {"temperature": 0, "presence_penalty": 0.01}]
TAG_ENDS = ["--stray-think-end", "on"]
ENDS = [(key, END if key == "K" else value) for key, value in blocks(2)]
ONCE = walk(ENDS, 60) + STOP_LINE  # the answer
AGAIN = f"{ONCE}</think>" * 400  # what the model writes when nothing stops it


def ask_tagged(client, records, tokens, **fields):
    result = client.post("/v1/chat/completions", {
        "model": client.model, "messages": [{"role": "user", "content": prompt(records, LENGTH, 0)}],
        "max_tokens": tokens, "repetition_detection": False, **fields})
    choice, = result["choices"]
    message = choice["message"]
    return (message.get("reasoning_content") or "", message["content"], choice["finish_reason"],
            result["usage"]["completion_tokens"])


def logged(client, **fields):
    """The chat answer to ENDS with logprobs, whole and streamed: its text, the tokens of its entries, its usage, its finish reason."""
    body = {"model": client.model, "messages": [{"role": "user", "content": prompt(ENDS, LENGTH, 0)}], "max_tokens": 60,
            "temperature": 0, "repetition_detection": False, "logprobs": True, "top_logprobs": 1, **fields}
    whole = client.post("/v1/chat/completions", body)
    choice, = whole["choices"]
    _, events = client.stream("/v1/chat/completions", {**body, "stream": True, "stream_options": {"include_usage": True}})
    chunks = [event["data"] for event in events if event["data"] != "[DONE]"]
    parts = [choice for chunk in chunks for choice in chunk["choices"]]
    text = "".join(part["delta"].get("content") or "" for part in parts)
    entries = [entry for part in parts for entry in (part.get("logprobs") or {}).get("content") or []]
    usage = [chunk["usage"] for chunk in chunks if chunk.get("usage")][-1]
    finish, = [part["finish_reason"] for part in parts if part.get("finish_reason")]
    return [(content, [entry["token"] for entry in log], used["completion_tokens"], end) for content, log, used, end in (
        (choice["message"]["content"], choice["logprobs"]["content"], whole["usage"], choice["finish_reason"]),
        (text, entries, usage, finish))]


def cut(tokens: int) -> str:
    """The first `tokens` tokens of AGAIN."""
    return "".join(re.findall(r"</think>|\.\n|.", AGAIN)[:tokens])


@pytest.mark.parametrize("flags", [None, [], ["--tree", 0], ["--lookup", 2]], ids=["plain", "tree", "chain", "lookup"])
def test_a_stray_think_end_ends_the_answer(tagged, flags):
    """With thinking off the tag ends the answer as the end of the turn does, on every decode path. With thinking on, in
    raw text and with ignore_eos every token is as the model wrote it, in the same slot between two such answers."""
    draft = TAG_ENDS + ([] if flags is None else ["--draft", tagged / "drafter", *DRAFT, *flags])
    with serve(tagged, *FLAGS[:4], "--max-context", 4096, "--prefix-kv-mb", 0, *draft) as client:
        for choice, tools in itertools.product(CHOICES, ({}, TOOLS)):
            for _ in range(2):  # the second one takes up the first one's session
                assert ask_tagged(client, ENDS, 60, **OFF, **choice, **tools) == ("", ONCE, "stop", len(ONCE) - 1), choice
        text = prompt(ENDS, LENGTH, 0)
        for _ in range(2):
            # Thinking on: the first tag ends the thinking, the later ones are text.
            assert ask_tagged(client, ENDS, 60, temperature=0) == (ONCE, cut(60)[len(ONCE + "</think>"):], "length", 60)
            assert complete(client, text, 60)[:2] == (cut(60), "length")
            assert ask_tagged(client, ENDS, 60, temperature=0, ignore_eos=True, **OFF) == ("", cut(60), "length", 60)
            assert ask_tagged(client, ENDS, 60, temperature=0, **OFF) == ("", ONCE, "stop", len(ONCE) - 1)
        # The conversation goes on from the answer that the tag ended, as from the same answer never decoded here.
        talk = {"model": client.model, "max_tokens": 60, "temperature": 0, "repetition_detection": False, **OFF, "messages": [
            {"role": "user", "content": text}, {"role": "assistant", "content": ONCE}, {"role": "user", "content": "x\n"}]}
        after = client.post("/v1/chat/completions", talk)
        if flags is not None:
            stats = client.request("/spec_stats")[1]
            assert stats["drafted"] > stats["accepted"] > 0, stats
    with serve(tagged, *FLAGS[:4], "--max-context", 4096, "--prefix-kv-mb", 0, *draft) as client:
        fresh = client.post("/v1/chat/completions", talk)
    assert [r["choices"][0]["message"]["content"] for r in (after, fresh)] == [ONCE, ONCE]


@pytest.mark.parametrize("draft", [False, True], ids=["plain", "tree"])
@pytest.mark.parametrize("flags, env, line, answer", [
    ([], {}, "text (--stray-think-end off, the default)", (cut(60), "length", 60)),
    (TAG_ENDS, {}, "ends the answer (--stray-think-end on)", (ONCE, "stop", len(ONCE) - 1)),
    ([], {"RAGON_STRAY_THINK_END": "1"}, "ends the answer (--stray-think-end on)", (ONCE, "stop", len(ONCE) - 1)),
    (TAG_ENDS, {"RAGON_STRAY_THINK_END": "0"}, "text (--stray-think-end off, the default)", (cut(60), "length", 60)),
], ids=["default", "option", "environment", "environment over option"])
def test_the_stray_think_end_setting(tagged, settings_server, draft, flags, env, line, answer):
    """By default the tag is text and the answer goes on to its token cap; on, the tag ends it. The start log says which it is."""
    cuda = ["--batch", 1, "--prefix-kv-mb", 0, *(DRAFT if draft else [])]
    with settings_server(tagged, 4096, *flags, env=env, cuda=cuda, draft=tagged / "drafter" if draft else None) as client:
        assert f"stray </think> with thinking off: {line}" in client.log().splitlines()
        assert ask_tagged(client, ENDS, 60, temperature=0, **OFF) == ("", *answer)


@pytest.mark.parametrize("draft", [False, True], ids=["plain", "tree"])
def test_think_end_elsewhere(tmp_path, draft):
    """In the middle of a line the tag is text. So it is before any visible text, and the next one after some ends the answer."""
    def answer(name, *after):
        path = write_tagged(tmp_path / name, *after)
        flags = TAG_ENDS + (["--draft", path / "drafter", *DRAFT] if draft else [])
        with serve(path, *FLAGS[:4], "--max-context", 4096, "--prefix-kv-mb", 0, *flags) as client:
            text, tokens, finish = written[name]
            assert logged(client, **OFF) == [(text, tokens, len(tokens), finish)] * 2
            return ask_tagged(client, ENDS, 60, temperature=0, **OFF)

    letters = re.findall(r"\.\n|.", ONCE)
    inline = "".join(["B", "</think>"] * 30)  # the tag stands for A, whose record names B
    written = {"inline": (inline, ["B", "</think>"] * 30, "length"),
               "first": ("</think>" + ONCE, ["</think>", *letters], "stop"), "only": ("</think>" * 60, ["</think>"] * 60, "length")}
    assert answer("inline", ord("B")) == ("", inline, "length", 60)
    assert answer("first", ord("\n"), LINE) == ("", "</think>" + ONCE, "stop", len(ONCE))
    assert answer("only", ord("\n"), THINK_END) == ("", "</think>" * 60, "length", 60)


# After its answer to HELD a model with these words writes "</think>", whitespace, and then a call, text, the end of the
# turn, or whitespace for ever.
HELD = [(key, END if key == "P" else value) for key, value in ENDS]
AFTER = {"call": {"N": " \n", "O": "<tool", "P": "_call>\n<function=f>\n</function>\n</tool_call>"}, "text": {"N": " \n"},
         "eos": {"N": " \n", "O": None}, "blank": {"N": " \n", "O": "  "}}


def with_calls(tokens: int) -> tuple:
    """What the "call" fixture answers in `tokens` tokens: its content, calls, finish reason, raw text and usage. The end
    of the line after a call brings the tag and the call again."""
    call = AFTER["call"]["O"] + AFTER["call"]["P"]
    again = ["</think>", *AFTER["call"].values(), STOP_LINE]
    raw = "".join([*walk(ENDS, 60), STOP_LINE, *again * tokens][:tokens])
    return raw.replace(call, ""), [{"name": "f", "arguments": "{}"}] * raw.count(call), "length", raw, tokens


def check_calls(got: tuple, unguarded: tuple, tokens: int):
    """`unguarded`: the same request where the rule is off and no call is read."""
    assert got[2:] == unguarded[2:], tokens
    assert got == with_calls(tokens), tokens


@pytest.mark.parametrize("tokens", [11, 12, 20, 60])
def test_a_corrupt_call_answer_is_rejected(tokens):
    """Without a server: the check of the next test takes the whole answer, and none with lost text or another list of calls."""
    good = with_calls(tokens)
    content, calls, *rest = good
    check_calls(good, good, tokens)
    for bad in ((content[:len(ONCE + "</think>")], calls), (content + "x", calls), (content, calls + calls[:1]), (content, calls[:-1])):
        with pytest.raises(AssertionError):
            check_calls((*bad, *rest), good, tokens)


@pytest.mark.parametrize("draft", [False, True], ids=["plain", "tree"])
@pytest.mark.parametrize("after", AFTER)
def test_a_tag_waits_for_what_follows(tmp_path, after, draft):
    """A call right after the tag is delivered with the tag, as with ignore_eos, where the rule is off: the logprobs and
    the usage, whole and streamed. Anything else, or no room for the call, ends the answer at the tag."""
    path = write_tagged(tmp_path / after, LINE, then="M", words=AFTER[after])
    flags = TAG_ENDS + (["--draft", path / "drafter", *DRAFT] if draft else [])
    records = [(key, "N" if (key, after) == ("O", "blank") else value) for key, value in HELD]
    with serve(path, *FLAGS[:4], "--max-context", 4096, "--prefix-kv-mb", 0, *flags) as client:
        def ask(tokens, stream, **fields):
            body = {"model": client.model, "messages": [{"role": "user", "content": prompt(records, LENGTH, 0)}], "temperature": 0,
                    "max_tokens": tokens, "repetition_detection": False, "logprobs": True, "top_logprobs": 1, **OFF, **TOOLS, **fields}
            if not stream:
                result = client.post("/v1/chat/completions", body)
                choice, = result["choices"]
                calls = [call["function"] for call in choice["message"].get("tool_calls") or []]
                entries, content = choice["logprobs"]["content"], choice["message"]["content"] or ""
                finish, usage = choice["finish_reason"], result["usage"]
            else:
                _, events = client.stream("/v1/chat/completions", {**body, "stream": True, "stream_options": {"include_usage": True}})
                content, _, deltas, (finish,), (usage,), done = stream_chat_parts(events)
                calls = []
                for delta in deltas:
                    if delta["index"] == len(calls):
                        calls.append({"name": delta["function"]["name"], "arguments": ""})
                    calls[delta["index"]]["arguments"] += delta["function"].get("arguments") or ""
                entries = [entry for event in events if event["data"] != "[DONE]" for choice in event["data"]["choices"]
                           for entry in (choice.get("logprobs") or {}).get("content") or []]
                assert done
            assert len(entries) == usage["completion_tokens"]
            return content, calls, finish, "".join(entry["token"] for entry in entries), usage["completion_tokens"]

        alone = (ONCE, [], "stop", ONCE, len(ONCE) - 1)
        for stream in (False, True):
            for tokens in (8, 9, 10, 11, 12, 20, 60):  # the tag is the eighth token, the call is whole with the eleventh
                got = ask(tokens, stream)
                if after != "call" or tokens < 11:
                    assert got == alone, (tokens, stream)
                    continue
                check_calls(got, ask(tokens, stream, ignore_eos=True, tools=[]), tokens)
        if draft:
            stats = client.request("/spec_stats")[1]
            assert stats["drafted"] > stats["accepted"] > 0, stats


def test_the_wait_is_short(tmp_path):
    """Whitespace without end after the tag ends the answer at the 16th token held, not at the token cap: nothing is sent
    while the tag waits, so a client that has left could keep the only session until then."""
    path = write_tagged(tmp_path / "blank", LINE, context=32768, then="M", words=AFTER["blank"])
    records = [(key, "N" if key == "O" else value) for key, value in HELD]
    with serve(path, *FLAGS[:4], "--max-context", 32768, "--prefix-kv-mb", 0, *TAG_ENDS) as client:
        assert ask_tagged(client, records, 30000, temperature=0, **OFF) == ("", ONCE, "stop", len(ONCE) - 1)
        passes = re.search(r"(?:; |\) steps )(\d+)(?= passes| in )", client.log())  # the CUDA server's line, or Metal's
        assert int(passes[1]) < len(ONCE) + 16


def test_a_stop_among_the_released_tokens(tmp_path):
    """The repetition rule stops the answer at the second blank after the tag. The token that made the wait end, the rest of
    a call's mark and the first byte of a character, was read by then; none of it is in the text."""
    path = write_tagged(tmp_path / "half", LINE, then="M", words={"M": b"<tool_call>\xc3", "N": " \n"})
    # The tag stands for M. From M the walk goes to N, from there not back but to N again, and only then to M.
    records = [("M", "N"), ("N", "N"), ("N", "M"), *(pair for pair in HELD if pair[0] not in "MN")]
    with serve(path, *FLAGS[:4], "--max-context", 4096, "--prefix-kv-mb", 0, *TAG_ENDS) as client:
        body = {"messages": [{"role": "user", "content": prompt(records, LENGTH, 0)}], "max_tokens": 60, "temperature": 0,
                "repetition_detection": {"max_pattern_size": 0, "max_run": 2}, "model": client.model, **OFF}
        for fields in ({"ignore_eos": True}, {}):
            choice, = client.post("/v1/chat/completions", {**body, **fields})["choices"]
            assert (choice["message"]["content"], choice["finish_reason"]) == (f"{ONCE}</think> \n \n", "repetition"), fields


@pytest.mark.parametrize("below, tokens", [(0, 200), (20, 2000)], ids=["drafting", "riding"])
def test_a_stray_think_end_in_a_batch(tagged, below, tokens):
    """Requests with thinking on and off decoded together: each answers as it does alone. Riding: the walks that the
    drafter never guesses step inside the draft batch of one that it does."""
    flags = ["--sessions", 4, "--batch", 4, "--max-context", 4096, "--prefix-kv-mb", 0, "--draft", tagged / "drafter",
             "--draft-head", "full", "--draft-off-below", below, *TAG_ENDS]
    walks = [(ENDS, OFF), (ENDS, {}), (cycle(7), OFF), (cycle(8), {**OFF, **TOOLS})]
    with serve(tagged, *flags) as client:
        def ask(case):
            return ask_tagged(client, case[0], tokens, temperature=0, **case[1])

        alone = [ask(case) for case in walks]
        assert alone[0] == ("", ONCE, "stop", len(ONCE) - 1)
        assert alone[1] == (ONCE, cut(tokens)[len(ONCE + "</think>"):], "length", tokens)
        assert [a[1] for a in alone[2:]] == [walk(records, tokens) for records, _ in walks[2:]]
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(ask, walks + walks[:1] * 4)) == alone + alone[:1] * 4
        assert batched(client) > 0
        assert not below or client.request("/spec_stats")[1]["ride_steps"] > 0


TWINS = "qrstuvwxyz{|}~[]"  # each after its symbol in the vocabulary, none in a prompt's filler
# The peer's walk is the drafter's first guess but for one step in 15, so it always drafts. The riders' walk never is a
# guess, so after 16 steps of one token each they take plain steps, a probe between every 16.
PEER = list(zip(SYMBOLS[:15], SYMBOLS[1:15] + "A"))
RIDER = [(SYMBOLS[i], SYMBOLS[(i + 4) % 15]) for i in range(15)]
TRAPPED = [(SYMBOLS[i], SYMBOLS[(i + 5) % 16]) for i in range(16)]  # comes by P, which PEER and RIDER leave out


@pytest.fixture(scope="module")
def own_draw(tmp_path_factory):
    """ask(client, records, tokens, fields): status and answer. The server's sampled requests stop drafting as greedy ones.
    Every prompt starts with another of its records: none resumes a session, so each counts its probes from its start."""
    turns = itertools.count()
    path = tmp_path_factory.mktemp("twins")
    write_target(path, 4096, TWINS, "P")
    write_drafter(path / "drafter", TWINS)

    def ask(client, records, tokens, **fields):
        first = next(turns) % len(records)
        text = prompt(records[first:] + records[:first], 128, 0)
        status, body = client.request("/v1/chat/completions", {
            "model": client.model, "messages": [{"role": "user", "content": text}], "temperature": 0,
            "max_tokens": tokens, "repetition_detection": False, **fields})
        return status, body["choices"][0]["message"]["reasoning_content"] if status == 200 else body["error"]["message"]

    with serve(path, "--sessions", 4, "--batch", 4, "--max-context", 4096, "--prefix-kv-mb", 0, "--draft",
               path / "drafter", "--draft-head", "full", "--tree", 0, env={"RAGON_DRAFT_OFF_SAMPLED": "1"}) as client:
        yield client, ask


BUDGET = {"thinking_token_budget": 3000}
DRAWN = {**BUDGET, "temperature": 1, "top_k": 2, "top_p": 0.45, "seed": 3}  # top-p keeps one of two equal scores


def batched(client) -> int:
    return sum(map(int, re.findall(r"passes \((\d+) batched\)", client.log())))


@pytest.mark.parametrize("peer", ["drafting", "plain"])
def test_a_budgeted_draw_is_the_same_in_a_batch(own_draw, peer):
    """Which of two equal scores top-p keeps is the plain step's choice, in a draft batch and in a batch of plain rows."""
    client, ask = own_draw
    status, alone = ask(client, RIDER, 100, **DRAWN)
    assert status == 200 and alone.translate(str.maketrans(TWINS, SYMBOLS)) == walk(RIDER, 100)
    assert set(alone) & set(TWINS) and set(alone) & set(SYMBOLS)  # the plain draw keeps the twin, the device's the symbol
    rides, before = client.request("/spec_stats")[1]["ride_steps"], batched(client)
    with ThreadPoolExecutor(2) as pool:
        other = pool.submit(ask, client, PEER, 3000) if peer == "drafting" else pool.submit(ask, client, RIDER, 100, **DRAWN)
        assert ask(client, RIDER, 100, **DRAWN) == (200, alone)
        assert other.result() == (200, walk(PEER, 3000) if peer == "drafting" else alone)
    if peer == "drafting":
        assert client.request("/spec_stats")[1]["ride_steps"] > rides + 40
    assert batched(client) > before + 60


@pytest.mark.parametrize("peer", ["drafting", "plain"])
def test_a_bad_score_ends_a_budgeted_request_in_a_batch(own_draw, peer):
    """A plain step refuses a row with a score that is not finite anywhere, not only among the best; its peer goes on."""
    client, ask = own_draw
    alone = ask(client, TRAPPED, 100, **BUDGET)
    assert alone[0] == 500 and "non-finite" in alone[1], alone
    peers = {"drafting": (PEER, 3000), "plain": (RIDER, 100)}[peer]
    with ThreadPoolExecutor(2) as pool:
        other = pool.submit(ask, client, *peers, **BUDGET)
        for _ in range(3):  # its session serves the next request
            assert ask(client, TRAPPED, 100, **BUDGET) == alone
        assert other.result() == (200, walk(*peers))
    assert ask(client, RIDER, 100, **BUDGET) == (200, walk(RIDER, 100))


# The longest prompt of the generated model whose DeltaNet rows (18,432 values each) fit 2,048 rows of its FFN's 1,024.
FITS = 2048 * 1024 // 18432
# The server's defaults, named here because the cases need them: a side stream on 40 SMs, and chunks of 2,048 rows.
SIDE = {"RAGON_SIDE_PREFILL": "40", "RAGON_PREFILL_CHUNK": "2048"}


@pytest.fixture(scope="module")
def long_target(tmp_path_factory):
    path = tmp_path_factory.mktemp("long")
    write_target(path, 8192)
    write_drafter(path / "drafter")
    return path


@pytest.mark.parametrize("flags", [[], ["--tree", 0]], ids=["tree", "chain"])
def test_cold_prompts_beside_a_decoding_request(long_target, flags):
    lengths = [FITS - 1, FITS, FITS + 1, 148, 256, 1000, 2048]

    def cold(length: int):
        """A prompt of exactly `length` tokens, unlike the others from its first token on, and its answer."""
        records = cycle(length)
        text = prompt(records, length - 17, length)
        size = (length - 17) // 16 * 16 + 1  # a record is one token, as is each character of the filler
        return "abcdefgh"[lengths.index(length) % 8] * (length - size) + text, walk(records, 20)

    def side_chunks() -> float:
        rows = [row for row in client.request("/metrics")[1].splitlines()
                if row.startswith("ragon:prefill_chunks_interleaved_total")]
        return float(rows[0].split()[-1])

    def decode() -> str:
        """The answer of the request the prompts run beside; `started` is set at its first token."""
        body = {"model": client.model, "prompt": prompt(cycle(1), 100, 1), "max_tokens": 7000, "temperature": 0,
                "repetition_detection": False, "stream": True}
        text = ""
        with client.open_stream("/v1/completions", body) as lines:
            for line in lines:
                if line.startswith(b"data: {"):
                    text += "".join(choice["text"] for choice in json.loads(line[6:])["choices"])
                    started.set()
        return text

    started = threading.Event()
    with serve(long_target, "--sessions", 2, "--batch", 2, "--max-context", 8192, "--prefix-kv-mb", 0,
               "--draft", long_target / "drafter", *DRAFT, *flags, env=SIDE) as client, ThreadPoolExecutor(1) as pool:
        assert "prefill beside a decode" in client.log()
        prompts = {length: cold(length) for length in lengths}
        other = pool.submit(decode)
        assert started.wait(20)
        for length, (text, answer) in prompts.items():
            before = side_chunks()
            result = client.post("/v1/completions", {"model": client.model, "prompt": text, "max_tokens": 20,
                                                     "temperature": 0, "repetition_detection": False})
            assert (result["usage"]["prompt_tokens"], result["choices"][0]["text"]) == (length, answer)
            assert side_chunks() > before and not other.done(), length  # it ran beside the decoding request
        assert other.result() == walk(cycle(1), 7000)


def test_the_usage_names_the_default_of_stray_think_end():
    """Without a model the server says what it takes, and what holds when the option is not given."""
    said = subprocess.run([os.environ["RAGON_SERVE_BIN"]], capture_output=True, text=True, timeout=60)
    assert said.returncode == 2 and "[--stray-think-end on|off (default off)]" in said.stderr
