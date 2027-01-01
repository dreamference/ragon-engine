"""A tool the model is not offered is named in the server's log, once for each route and type. Run explicitly with
RAGON_SERVE_BIN (a Metal server with --metal)."""

import pytest

from tiny_checkpoint import write_checkpoint

RESPONSES, CHAT, TOKENIZE = "/v1/responses", "/v1/chat/completions", "/tokenize"
CUDA = ["--batch", 1, "--no-kv-pages", "--prefix-kv-mb", 0]
FUNCTION = {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}
GROUP = {"type": "namespace", "name": "multi_agent", "description": "Agents.", "tools": [
    {"type": "function", "name": "spawn_agent", "parameters": {"type": "object", "properties": {}}}]}
WEB_SEARCH = {"type": "web_search"}

BUG = pytest.mark.xfail(strict=True, reason="bug #5308: a tool that is left out is not logged")


@pytest.fixture
def server(tmp_path, pytestconfig, settings_server):
    write_checkpoint(tmp_path, metal=pytestconfig.getoption("--metal"), context=2048)
    with settings_server(tmp_path, 2048, env={}, cuda=CUDA) as client:
        yield client


def respond(client, *tools, **fields):
    """The prompt's token count of one Responses request."""
    body = {"model": client.model, "input": "Go.", "max_output_tokens": 1, "reasoning": {"effort": "none"},
            "store": False, "tools": list(tools), **fields}
    return client.post(RESPONSES, body)["usage"]["input_tokens"]


def chat(client, *tools, path=CHAT, **fields):
    body = {"model": client.model, "messages": [{"role": "user", "content": "Go."}], "max_tokens": 1,
            "tools": list(tools), **fields}
    return client.post(path, body)


def dropped(client):
    return [line for line in client.log().splitlines() if "not offered to the model" in line]


@pytest.mark.xfail("not config.getoption('--metal')", strict=True, reason="bug #5308: the group is left out and not logged")
def test_a_tool_group_is_offered_or_named_in_the_log(server):
    plain = respond(server, FUNCTION)
    assert not dropped(server)
    offered = respond(server, FUNCTION, GROUP) > plain
    assert len(dropped(server)) == (not offered)
    assert offered or '"namespace"' in dropped(server)[0]


@BUG
def test_each_route_names_a_type_once(server):
    for _ in range(3):
        respond(server, FUNCTION, WEB_SEARCH)
        chat(server, WEB_SEARCH)
    lines = dropped(server)
    assert [line.split(":")[0] for line in lines] == ["responses", "chat"]
    assert all('"web_search"' in line for line in lines)


@BUG
def test_only_what_a_prompt_for_the_model_leaves_out_is_named(server):
    chat(server, WEB_SEARCH, path=TOKENIZE)  # counted and not run
    chat(server, WEB_SEARCH, tool_choice="none")  # the client wants no tools
    respond(server, WEB_SEARCH, tool_choice="none")
    assert not dropped(server)
    chat(server, WEB_SEARCH)
    assert len(dropped(server)) == 1


@BUG
def test_a_client_cannot_fill_or_forge_the_log(server):
    chat(server, {"type": "a\nforged line: " + "x" * 5000})
    line, = dropped(server)
    assert len(line) < 200 and not any(row.startswith("forged") for row in server.log().splitlines())
    for i in range(100):
        chat(server, {"type": f"kind-{i}"})
    assert 1 < len(dropped(server)) <= 32
