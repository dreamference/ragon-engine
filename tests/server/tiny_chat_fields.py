"""The chat fields a client adapter needs, on a real server: the prompt's token count, the stop string that matched, a
continued last turn, a thinking budget, tool-call arguments while they are written, and the cached prompt tokens. Run
explicitly with RAGON_SERVE_BIN."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import stream_chat_parts
from tiny_checkpoint import write_checkpoint
from tiny_server import running_server

CHAT, TOKENIZE = "/v1/chat/completions", "/tokenize"
FLAGS = ["--sessions", "1", "--batch", "1", "--max-context", "2048", "--no-kv-pages", "--prefix-kv-mb", "0"]
USER = {"role": "user", "content": "Reply."}
NO_THINKING = {"enable_thinking": False}
FUNCTION = {"name": "lookup", "description": "Finds a key.",
            "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}
OTHER = {"name": "other", "parameters": {"type": "object", "properties": {}}}
TOOLS = [{"type": "function", "function": function} for function in (FUNCTION, OTHER)]
CALL = ["<tool_call>\n", "<function=lookup>\n", "<parameter=key>\n", "first ", "\"second\"\n", "third",
        "\n</parameter>\n", "</function>\n</tool_call>"]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    """Its greedy reply is "OK"; it never ends its thinking by itself, so with thinking on that is its thinking."""
    path = tmp_path_factory.mktemp("tiny-fields")
    write_checkpoint(path, context=2048)
    with running_server(path, *FLAGS) as client:
        yield client


@pytest.fixture(scope="module")
def caller(tmp_path_factory):
    """Its greedy reply is one call of `lookup`, CALL's tokens."""
    path = tmp_path_factory.mktemp("tiny-caller")
    write_checkpoint(path, tool_call=True, pieces=CALL)
    with running_server(path, *FLAGS) as client:
        yield client


def ask(client, **fields):
    return {"model": client.model, "messages": [USER], "max_tokens": 32, "temperature": 0, **fields}


def finish_chunk(events):
    chunk, = (e["data"]["choices"][0] for e in events
              if e["data"] != "[DONE]" and e["data"]["choices"] and e["data"]["choices"][0]["finish_reason"])
    return chunk


HISTORY = [{"role": "system", "content": "Be brief."}, USER,
           {"role": "assistant", "content": "", "tool_calls": [
               {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"key": "é"}'}}]},
           {"role": "tool", "tool_call_id": "c1", "content": "found"}]


@pytest.mark.parametrize("fields", [
    {}, NO_THINKING, {"reasoning_effort": "high"}, {"tools": TOOLS}, {"tools": TOOLS, "tool_choice": "none"},
    {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "other"}}},
    {"messages": HISTORY, "tools": TOOLS},
    {"messages": [USER, {"role": "assistant", "content": "Well, "}], "continue_final_message": True},
], ids=["plain", "no-thinking", "effort", "tools", "tools-none", "tools-named", "history", "continued"])
def test_tokenize_counts_the_prompt_the_model_reads(server, fields):
    body = ask(server, **fields)
    counted = server.post(TOKENIZE, body)
    assert set(counted) == {"tokens", "count", "max_model_len"} and counted["max_model_len"] == 2048
    assert counted["count"] == len(counted["tokens"]) > 0
    assert server.post(CHAT, {**body, "max_tokens": 1})["usage"]["prompt_tokens"] == counted["count"]


def test_tokenize_sees_the_tools(server):
    without, with_tools = (server.post(TOKENIZE, ask(server, **more))["count"] for more in ({}, {"tools": TOOLS}))
    assert with_tools > without + len(json.dumps(FUNCTION))


def test_tokenize_answers_without_running(server):
    # A prompt over the context is counted; max_tokens is not needed; a raw prompt is a completions body's.
    long = {"messages": [{"role": "user", "content": "x" * 5000}]}
    assert server.post(TOKENIZE, long)["count"] > 5000
    assert server.request(CHAT, {**long, "max_tokens": 1})[0] == 400
    assert server.post(TOKENIZE, {"prompt": "OK"}) == {"tokens": [79, 75], "count": 2, "max_model_len": 2048}
    for body, status in (({}, 400), ({"messages": []}, 400), ({"messages": [USER], "model": "other+x"}, 404)):
        assert server.request(TOKENIZE, body)[0] == status


def models_named(value):
    """Every `model` in an answer's body or in one event's data."""
    if isinstance(value, list):
        return [name for item in value for name in models_named(item)]
    if not isinstance(value, dict):
        return []
    return ([value["model"]] if "model" in value else []) + models_named(list(value.values()))


@pytest.mark.parametrize("asked", ["omitted", "empty", "served", "unknown", "other case"])
@pytest.mark.parametrize("path, body", [
    (CHAT, {"messages": [USER], "max_tokens": 4}),
    (CHAT, {"messages": [USER], "max_tokens": 4, "n": 2}),
    ("/v1/completions", {"prompt": "OK", "max_tokens": 4}),
    ("/v1/completions", {"prompt": "OK", "max_tokens": 4, "n": 2}),
    ("/v1/responses", {"input": "Reply.", "max_output_tokens": 4}),
], ids=["chat", "chat-n2", "completions", "completions-n2", "responses"])
def test_every_answer_names_the_served_model(server, path, body, asked):
    """A plain name is not refused, and the answer names the model that ran, not the request's text."""
    name = {"empty": "", "served": server.model, "unknown": "made-up-model", "other case": server.model.upper()}
    body = body if asked == "omitted" else {**body, "model": name[asked]}
    assert models_named(server.post(path, body)) == [server.model]
    usage = {} if path == "/v1/responses" else {"stream_options": {"include_usage": True}}
    status, events = server.stream(path, {**body, **usage, "stream": True})
    assert status == 200
    data = [event["data"] for event in events if event["data"] != "[DONE]"]
    if path == "/v1/responses":  # its first and last events hold the response object
        ends = [event["type"] for event in data if models_named(event)]
        assert ends[0] == "response.created" and ends[-1] in ("response.completed", "response.incomplete"), ends
    else:
        assert all("model" in event for event in data)
    names = models_named(data)
    assert len(names) >= 2 and set(names) == {server.model}


@pytest.mark.parametrize("prompt, expected", [("Reply.", "incomplete"), ("x" * 4096, "failed")])
def test_terminal_response_names_the_served_model(server, prompt, expected):
    body = {"input": prompt, "model": "client-alias", "stream": True,
            "max_output_tokens": 1, "temperature": 0, "reasoning": {"effort": "none"}}
    status, events = server.stream("/v1/responses", body)
    assert status == 200
    terminal = events[-1]["data"]["response"]
    assert terminal["status"] == expected
    assert terminal["model"] == server.model


@pytest.mark.parametrize("stop, text, matched", [("K", "O", "K"), (["never", "K"], "O", "K"), (["OK", "O"], "", "O"),
                                                 (["never"], "OK", None), (None, "OK", None)])
def test_matched_stop(server, stop, text, matched):
    body = ask(server, stop=stop, return_matched_stop=True, **NO_THINKING)
    choice, = server.post(CHAT, body)["choices"]
    assert (choice["message"]["content"], choice["finish_reason"]) == (text, "stop")
    assert choice.get("matched_stop") == matched and ("matched_stop" in choice) == (matched is not None)
    status, events = server.stream(CHAT, {**body, "stream": True})
    assert status == 200 and stream_chat_parts(events)[0] == text
    end = finish_chunk(events)
    assert end["finish_reason"] == "stop" and end.get("matched_stop") == matched
    assert ("matched_stop" in end) == (matched is not None)
    assert server.request(CHAT, {**body, "return_matched_stop": "yes"})[0] == 400


@pytest.mark.parametrize("asked", [None, False, True])
def test_matched_stop_is_named_only_when_asked(server, asked):
    chat = ask(server, stop="K", return_matched_stop=asked, **NO_THINKING)
    raw = ask(server, prompt=server.post(TOKENIZE, chat)["tokens"], stop="K", return_matched_stop=asked)
    del raw["messages"]
    if asked is None:
        del chat["return_matched_stop"], raw["return_matched_stop"]
    for path, body in ((CHAT, chat), ("/v1/completions", raw)):
        choice, = server.post(path, body)["choices"]
        end = finish_chunk(server.stream(path, {**body, "stream": True})[1])
        assert choice["finish_reason"] == end["finish_reason"] == "stop"
        assert (choice.get("text") or choice["message"]["content"]) == "O"
        assert [c.get("matched_stop") for c in (choice, end)] == ["K" if asked else None] * 2
        assert ("matched_stop" in choice, "matched_stop" in end) == (bool(asked),) * 2


def test_last_turn_is_continued(server):
    turn = [USER, {"role": "assistant", "content": "I say O"}]
    body = ask(server, messages=turn, continue_final_message=True)
    message = server.post(CHAT, body)["choices"][0]["message"]
    assert message["content"] == "K" and "reasoning_content" not in message  # thinking is on, and is over
    content, reasoning, *_ = stream_chat_parts(server.stream(CHAT, {**body, "stream": True})[1])
    assert (content, reasoning) == ("K", "")
    # Without the field the turn is a user message, answered from the start.
    answered = server.post(CHAT, ask(server, messages=turn, **NO_THINKING))["choices"][0]["message"]
    assert answered["content"] == "OK"
    assert server.request(CHAT, ask(server, continue_final_message=True))[0] == 400


@pytest.mark.parametrize("budget, thought, answer", [(None, "OK", ""), (0, "", "OK"), (1, "O", "OK"), (2, "OK", "OK"),
                                                     (3, "OK", "")])
def test_thinking_budget(server, budget, thought, answer):
    # Budget 3: this model ends its turn after two tokens, inside its thinking, which a budget does not change.
    body = ask(server, thinking_token_budget=budget)
    result = server.post(CHAT, body)
    message = result["choices"][0]["message"]
    assert (message.get("reasoning_content", ""), message["content"]) == (thought, answer)
    assert result["usage"]["completion_tokens_details"]["reasoning_tokens"] == len(thought) + bool(answer)
    content, reasoning, *_ = stream_chat_parts(server.stream(CHAT, {**body, "stream": True})[1])
    assert (reasoning, content) == (thought, answer)


@pytest.mark.parametrize("effort,budget,thought,answer", [
    ("medium", None, "OK", ""), ("medium", 0, "", "OK"), ("medium", 1, "O", "OK"),
    ("none", None, "", "OK"), ("none", 0, "", "OK"),
])
def test_responses_thinking_budget(server, effort, budget, thought, answer):
    result = server.post("/v1/responses", {"model": server.model, "input": USER["content"], "temperature": 0,
                         "max_output_tokens": 32, "reasoning": {"effort": effort}, "thinking_token_budget": budget})
    parts = [part for item in result["output"] for part in item["content"]]
    assert "".join(p["text"] for p in parts if p["type"] == "reasoning_text") == thought
    assert "".join(p["text"] for p in parts if p["type"] == "output_text") == answer


def test_a_budget_ends_with_its_request(tmp_path):
    # A second choice that ends on its first token leaves its session at once; the requests that take the sessions next
    # have no budget. Without structured output nothing else replaces a constraint left on a session.
    write_checkpoint(tmp_path, context=2048)
    flags = ["--sessions", "4", "--batch", "4", "--max-context", "2048", "--no-kv-pages", "--prefix-kv-mb", "0"]
    with running_server(tmp_path, *flags, env={"RAGON_STRUCTURED": "0"}) as client, ThreadPoolExecutor(4) as pool:
        for _ in range(3):
            short = client.post(CHAT, ask(client, n=2, max_tokens=1, thinking_token_budget=1))
            assert [c["message"]["reasoning_content"] for c in short["choices"]] == ["O", "O"]
            after = list(pool.map(lambda _: client.post(CHAT, ask(client)), range(4)))
            assert [a["choices"][0]["message"].get("reasoning_content") for a in after] == ["OK"] * 4


def test_thinking_budget_then_a_grammar(server):
    body = ask(server, thinking_token_budget=1, response_format={"type": "json_schema", "json_schema": {
        "name": "sample", "schema": {"type": "object", "additionalProperties": False, "required": ["a"],
                                     "properties": {"a": {"const": 1}}}}}, max_tokens=1000)
    message = server.post(CHAT, body)["choices"][0]["message"]
    assert message["reasoning_content"] == "O" and json.loads(message["content"]) == {"a": 1}


def test_thinking_budget_without_thinking(server):
    choice, = server.post(CHAT, ask(server, thinking_token_budget=1, **NO_THINKING))["choices"]
    assert choice["message"]["content"] == "OK"
    assert server.request(CHAT, ask(server, thinking_token_budget=-1))[0] == 400
    assert server.request(CHAT, ask(server, thinking_token_budget=1, ignore_eos=True))[0] == 400


def test_tool_arguments_are_streamed(caller):
    body = ask(caller, tools=TOOLS, **NO_THINKING)
    whole, = caller.post(CHAT, {**body, "tool_stream": True})["choices"][0]["message"]["tool_calls"]
    arguments = whole["function"]["arguments"]
    assert json.loads(arguments) == {"key": 'first "second"\nthird'}

    status, events = caller.stream(CHAT, {**body, "stream": True, "tool_stream": True})
    assert status == 200, events
    content, _, calls, finishes, _, done = stream_chat_parts(events)
    assert not content and finishes == ["tool_calls"] and done
    first, *rest = calls
    assert first["id"] and first["type"] == "function" and first["function"]["name"] == "lookup"
    assert all(set(call) == {"index", "function"} and set(call["function"]) == {"arguments"} for call in rest)
    pieces = [call["function"]["arguments"] for call in calls]
    assert "".join(pieces) == arguments and {call["index"] for call in calls} == {0}
    assert pieces == ["{", '"key":"', "first ", '\\"second\\"', "\\nthird", '"', "}"]

    # Without the field the call comes at once, at its end.
    call, = stream_chat_parts(caller.stream(CHAT, {**body, "stream": True})[1])[2]
    assert call["id"] and call["function"] == {"name": "lookup", "arguments": arguments}


@pytest.mark.parametrize("tokens, written", [(2, "{"), (3, '{"key":"'), (5, '{"key":"first \\"second\\"')])
def test_a_cut_call_is_left_unfinished(caller, tokens, written):
    body = ask(caller, tools=TOOLS, stream=True, tool_stream=True, max_tokens=tokens, **NO_THINKING)
    content, _, calls, finishes, _, _ = stream_chat_parts(caller.stream(CHAT, body)[1])
    assert not content and finishes == ["length"]
    assert calls[0]["function"]["name"] == "lookup"
    assert "".join(call["function"]["arguments"] for call in calls) == written
    with pytest.raises(json.JSONDecodeError):
        json.loads("".join(call["function"]["arguments"] for call in calls))


@pytest.mark.parametrize("tokens", [1, 2, 3, 5])
def test_an_answer_cut_inside_a_call_says_so_and_shows_nothing_of_it(caller, tokens):
    body = {"model": caller.model, "input": "Reply.", "tools": [{"type": "function", **FUNCTION}],
            "reasoning": {"effort": "none"}, "max_output_tokens": tokens, "temperature": 0}
    status, events = caller.stream("/v1/responses", {**body, "stream": True})
    names = [e["event"] for e in events]
    assert status == 200 and names[-1] == "response.incomplete" and "response.completed" not in names, names
    for cut in (events[-1]["data"]["response"], caller.post("/v1/responses", body)):
        assert (cut["status"], cut["incomplete_details"]) == ("incomplete", {"reason": "max_output_tokens"})
        assert cut["output"] == [] and cut["usage"]["output_tokens"] == tokens
    assert not [name for name in names if name.endswith(".delta")]
    choice, = caller.post(CHAT, ask(caller, tools=TOOLS, max_tokens=tokens, **NO_THINKING))["choices"]
    assert choice["finish_reason"] == "length"
    assert not choice["message"]["content"] and not choice["message"].get("tool_calls")

    events = caller.stream("/v1/responses", {**body, "stream": True, "max_output_tokens": 32})[1]
    assert events[-1]["event"] == "response.completed"
    call, = events[-1]["data"]["response"]["output"]
    assert call["type"] == "function_call" and json.loads(call["arguments"]) == {"key": 'first "second"\nthird'}


@pytest.mark.parametrize("quoted", [["</tool_call>"], ["</function>", "</tool_call>"],
                                    ["</function></tool_call>", "\n<tool_call><function=lookup>", "</function></tool_call>\n"]],
                         ids=["call", "both", "calls"])
def test_tags_inside_an_argument_do_not_end_the_call(tmp_path, quoted):
    """Cut after each token, the answer has no call until the call has ended, and then the whole argument."""
    value = ["left ", *quoted, " right"]
    pieces = [*CALL[:3], *value, *CALL[-2:]]
    write_checkpoint(tmp_path, tool_call=True, pieces=pieces)
    with running_server(tmp_path, *FLAGS, env={"RAGON_STRUCTURED": "0"}) as client:
        for tokens in range(1, len(pieces) + 1):
            body = {"model": client.model, "input": "Reply.", "tools": [{"type": "function", **FUNCTION}],
                    "reasoning": {"effort": "none"}, "max_output_tokens": tokens, "temperature": 0}
            events = client.stream("/v1/responses", {**body, "stream": True})[1]
            choice, = client.post(CHAT, ask(client, tools=TOOLS, max_tokens=tokens, **NO_THINKING))["choices"]
            calls = [call["function"] for call in choice["message"].get("tool_calls") or []]
            for answer in (events[-1]["data"]["response"], client.post("/v1/responses", body)):
                assert [{k: item[k] for k in ("name", "arguments")} for item in answer["output"]] == calls, answer
            ended = tokens == len(pieces)
            assert [json.loads(call["arguments"]) for call in calls] == [{"key": "".join(value)}] * ended
            assert not choice["message"]["content"]


@pytest.mark.parametrize("pieces, written", [
    (CALL[:2], "{"), ([*CALL[:3], "cat </function>", " and more"], '{"key":"cat </function> and more'),
    ([*CALL[:3], "echo '", "</tool_call>", "' > f"], '{"key":"echo \'</tool_call>\' > f'),
    ([*CALL[:3], "echo '", CALL[-1], "' > f"], '{"key":"echo \'</function>\\n</tool_call>\' > f'),
    ([*CALL[:2], CALL[-1]], "{}")], ids=["name", "function-quoted", "call-quoted", "both-quoted", "no-arguments"])
def test_only_a_finished_call_is_a_call(tmp_path, pieces, written):
    """The model ends its turn by itself after `pieces`; the grammar, which forbids that inside a call, is off."""
    write_checkpoint(tmp_path, tool_call=True, pieces=pieces)
    with running_server(tmp_path, *FLAGS, env={"RAGON_STRUCTURED": "0"}) as client:
        body = ask(client, tools=TOOLS, stream=True, tool_stream=True, **NO_THINKING)
        _, _, calls, finishes, _, _ = stream_chat_parts(client.stream(CHAT, body)[1])
        whole, = client.post(CHAT, ask(client, tools=TOOLS, **NO_THINKING))["choices"]
    assert not whole["message"]["content"] and whole["finish_reason"] == finishes[0]
    assert bool(whole["message"].get("tool_calls")) == (written == "{}")
    arguments = "".join(call["function"]["arguments"] for call in calls)
    assert calls[0]["function"]["name"] == "lookup"
    if written == "{}":
        assert (arguments, finishes) == (written, ["tool_calls"])
        return
    assert finishes == ["malformed_tool_call"] and arguments and written.startswith(arguments)
    with pytest.raises(json.JSONDecodeError):
        json.loads(arguments)


def ended(path, pieces, **fields):
    """The answer of `pieces`, which the model ends by itself, on every route: the Responses object and its last event's
    name, whole and streamed, then the chat choice's content, calls (name and arguments) and finish, whole, streamed
    and in pieces."""
    write_checkpoint(path, tool_call=True, pieces=pieces)
    with running_server(path, *FLAGS, env={"RAGON_STRUCTURED": "0"}) as client:
        body = {"model": client.model, "input": "Reply.", "tools": [{"type": "function", **FUNCTION}],
                "reasoning": {"effort": "none"}, "temperature": 0, **fields}
        last = client.stream("/v1/responses", {**body, "stream": True})[1][-1]
        responses = [(last["event"], last["data"]["response"]), (None, client.post("/v1/responses", body))]
        chat = ask(client, tools=TOOLS, **NO_THINKING)
        choice, = client.post(CHAT, chat)["choices"]
        chats = [(choice["message"]["content"] or "", [c["function"] for c in choice["message"].get("tool_calls") or []],
                  [choice["finish_reason"]])]
        for tool_stream in (False, True):
            events = client.stream(CHAT, {**chat, "stream": True, "tool_stream": tool_stream})[1]
            content, _, pieces_, finishes, _, _ = stream_chat_parts(events)
            calls = {}
            for piece in pieces_:
                call = calls.setdefault(piece["index"], {"name": piece["function"].get("name"), "arguments": ""})
                call["arguments"] += piece["function"]["arguments"]
            chats.append((content, list(calls.values()), finishes))
    return responses, chats


@pytest.mark.parametrize("pieces", [["The marker is ", "<tool_call>"], ["The marker is ", "<tool_call>", "\n<func"]],
                         ids=["marker", "marker-and-more"])
def test_a_marker_at_the_end_of_an_answer_is_text(tmp_path, pieces):
    responses, chats = ended(tmp_path, pieces)
    for event, answer in responses:
        assert event in (None, "response.completed") and answer["status"] == "completed", answer
        assert [item["content"][0]["text"] for item in answer["output"]] == ["".join(pieces)]
    assert chats == [("".join(pieces), [], ["stop"])] * 3


def test_an_answer_that_stops_inside_a_call_is_not_finished(tmp_path):
    responses, chats = ended(tmp_path, ["Now.\n", *CALL[:4]])
    for event, answer in responses:
        assert event in (None, "response.incomplete") and answer["status"] == "incomplete", answer
        assert answer["incomplete_details"] == {"reason": "malformed_tool_call"}
        assert [item["type"] for item in answer["output"]] == ["message"]
    assert [chat[2] for chat in chats] == [["malformed_tool_call"]] * 3
    assert chats[0] == chats[1] == ("Now.\n", [], ["malformed_tool_call"])


def test_an_unfinished_call_after_a_whole_one_decides_the_finish(tmp_path):
    partial = ["<tool_call>", "<function=other>", "<parameter=key>", "half"]
    responses, chats = ended(tmp_path, ["before\n", *CALL, *partial])
    whole = {"name": "lookup", "arguments": '{"key":"first \\"second\\"\\nthird"}'}
    for event, answer in responses:
        assert event in (None, "response.incomplete") and answer["incomplete_details"] == {"reason": "malformed_tool_call"}
        text, call = answer["output"]
        assert text["content"][0]["text"] == "before\n" and {k: call[k] for k in whole} == whole
    for content, calls, finishes in chats:
        assert content == "before\n" and calls[0] == whole and finishes == ["malformed_tool_call"]
    assert [len(calls) for _, calls, _ in chats] == [1, 1, 2]
    with pytest.raises(json.JSONDecodeError):
        json.loads(chats[2][1][1]["arguments"])


def test_cached_tokens(server):
    body = ask(server, messages=[{"role": "user", "content": "Cache this. " * 20}], **NO_THINKING)
    first = server.post(CHAT, body)["usage"]
    events = server.stream(CHAT, {**body, "stream": True, "stream_options": {"include_usage": True}})[1]
    usage, = stream_chat_parts(events)[4]
    assert first["prompt_tokens"] == usage["prompt_tokens"]
    cached = [u["prompt_tokens_details"]["cached_tokens"] for u in (first, usage)]
    assert cached[0] < cached[1] <= usage["prompt_tokens"] and cached[1] > usage["prompt_tokens"] // 2, cached
