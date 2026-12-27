"""What the HTTP routes of a real ragon-serve answer. Run with RAGON_SERVE_BIN naming the CUDA server."""

import importlib.util
import json
import re
import signal
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

from tiny_recall import (HEAD_DIM, HIDDEN, QUERY_HEADS, RECORDS, SPECIAL, SYMBOLS, VOCAB, Tensors, cycle, prompt,
                         walk, write_drafter, write_target)
from tiny_server import CLEAN_ENV, UNTAKEN_PORT, first_data, running_server, samples, server_argv

CONTEXT, SESSIONS, LENGTH, TOKENS = 1024, 8, 512, 60
FLAGS = ["--sessions", str(SESSIONS), "--batch", str(SESSIONS), "--max-context", str(CONTEXT), "--prefix-kv-mb", "0"]
KEY = "tiny-key-5f1d"


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    path = tmp_path_factory.mktemp("target")
    write_target(path, CONTEXT)
    write_drafter(path / "drafter")
    return path


def write_adapter(directory) -> None:
    """A LoRA adapter of zeros on the target's attention output."""
    directory.mkdir(parents=True)
    (directory / "adapter_config.json").write_text('{"peft_type": "LORA", "r": 2, "lora_alpha": 2}')
    t = Tensors()
    t.bf16("model.layers.1.self_attn.o_proj.lora_A.weight", [2, QUERY_HEADS * HEAD_DIM])
    t.bf16("model.layers.1.self_attn.o_proj.lora_B.weight", [HIDDEN, 2])
    t.write(directory)
    (directory / "model.safetensors").rename(directory / "adapter_model.safetensors")


@pytest.fixture(scope="module")
def plain(target):
    """No drafter; an API key from a file, and a library of two adapters with one of them loaded."""
    for name in ("first", "second"):
        write_adapter(target / "library" / name)
    (target / "key").write_text(f"{KEY}\nnot the key\n")
    with running_server(target, *FLAGS, "--api-key-file", str(target / "key"), "--lora-library",
                        str(target / "library"), "--lora-paths", "first") as client:
        yield client


@pytest.fixture(scope="module")
def drafting(target):
    """A drafter, and no API key."""
    with running_server(target, *FLAGS, "--draft", str(target / "drafter"), "--draft-head", "full") as client:
        yield client


def complete(client, text, tokens=TOKENS, **more) -> dict:
    return client.post("/v1/completions", {"model": client.model, "prompt": text, "max_tokens": tokens,
                                           "temperature": 0, "repetition_detection": False, **more})


def ids_of(text: str) -> list:
    """The prompt's token ids by the vocabulary of write_tokenizer: a record is one token, any other byte its own."""
    records = {record: 256 + len(SPECIAL) + i for i, record in enumerate(RECORDS)}
    ids = []
    while text:
        size = 5 if text[:5] in records else 1
        ids.append(records.get(text[:5], ord(text[0])))
        text = text[size:]
    return ids


@pytest.mark.parametrize("kind", ["text", "ids"])
def test_completion_returns_text_usage_and_finish_reason(plain, kind):
    ring = cycle(1)
    ends = [(key, "." if value == "A" else value) for key, value in ring]
    for seed, (records, reason) in enumerate([(ring, "length"), (ends, "stop")]):
        text = prompt(records, LENGTH, seed)
        ids, answer = ids_of(text), walk(records, TOKENS)
        result = complete(plain, text if kind == "text" else ids)
        assert (result["object"], result["model"]) == ("text_completion", plain.model)
        choice, = result["choices"]
        assert (choice["index"], choice["text"], choice["finish_reason"]) == (0, answer, reason)
        usage = result["usage"]
        assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (
            len(ids), len(answer), len(ids) + len(answer))


def test_completion_refuses_an_id_outside_the_vocabulary(plain):
    status, answer = plain.request("/v1/completions", {"prompt": [ord("A"), VOCAB], "max_tokens": 1})
    assert status == 400 and str(VOCAB) in answer["error"]["message"], answer


@contextmanager
def deadline(seconds, rule):
    """Fails with `rule` once the block has taken `seconds`, whichever call waits then: for a header, a chunk's length
    or its bytes. The time limit of a socket starts again with each byte."""
    def fail(*_):
        pytest.fail(f"not within {seconds} s: {rule}")
    before = signal.signal(signal.SIGALRM, fail)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


def read_more(stream, raw, size=1 << 20) -> bytes:
    """`raw` and the next bytes of the stream: `raw` alone at its end. Fails past `size` bytes."""
    raw += stream.read1(65536)
    assert len(raw) < size, f"the stream does not end: {raw[-200:]}"
    return raw


def read_events(stream, raw=b"") -> list:
    """Each server-sent event of `raw` and the rest of the stream, as a list of (field, value); a comment's field is
    empty."""
    while len(more := read_more(stream, raw)) > len(raw):
        raw = more
    *events, rest = raw.decode().split("\n\n")
    assert events and rest == "", f"the last event has no blank line after it: {rest!r}"
    fields = [[line.partition(":") for line in event.split("\n")] for event in events]
    return [[(field, value.removeprefix(" ")) for field, _, value in event] for event in fields]


def test_a_slow_prefill_sends_keep_alives_and_then_the_answer(tmp_path):
    """The client ends the slow part, so its own speed does not matter. While a first request decodes, under a floor
    that no decoder reaches, the second one's prompt is read 32 tokens each half second: minutes for all of it. The
    server sends at most one keep-alive a second. So once the client sees that the prompt's first tokens were read, no
    more than the whole seconds since its request can have been sent before, however late they arrive. It stops the
    first request only when it has two more than that: these were sent while the prompt was read."""
    write_target(tmp_path, 32768)
    records = cycle(1)
    body = {"temperature": 0, "stream": True, "repetition_detection": False}
    with deadline(75, "a start, two keep-alives sent while the prompt is read, then the answer and its end"), \
            running_server(tmp_path, "--sessions", "2", "--batch", "2", "--max-context", "32768", "--prefix-kv-mb", "0",
                           "--decode-floor", "1000000", "--prefill-max-hold", "0.5", "--floor-side-chunk", "32",
                           "--keepalive-seconds", "1", env={"RAGON_STEP_TRACE": str(tmp_path / "steps")}) as client:
        with client.open_stream("/v1/completions", {**body, "prompt": prompt(records, LENGTH, 1),
                                                    "max_tokens": 32000}) as decoding:
            first_data(decoding)
            start = time.monotonic()
            slow = client.open_stream("/v1/completions", {**body, "prompt": prompt(records, 16384, 2),
                                                          "max_tokens": TOKENS})
            raw, earlier = b"", None
            while earlier is None or raw.count(b"\n\n") < earlier + 2:
                more = read_more(slow, raw)
                *comments, rest = more.split(b"\n\n")
                only = set(comments) <= {b": keep-alive"} and b": keep-alive".startswith(rest.rstrip(b"\n"))
                assert only and len(more) > len(raw), (
                    f"no two keep-alives sent while the prompt is read ({earlier} may be older): {more[:300]}")
                raw = more
                if earlier is None and "side_launch" in (tmp_path / "steps").read_text():
                    earlier = int(time.monotonic() - start)
        with slow:
            events = read_events(slow, raw)
        first, second = re.findall("^request: .*", client.log(), re.M)
    # The first request was still decoding when its client left, and parts of the second one's prompt had been read.
    assert ", cancelled;" in first, first
    assert int(re.search(r"(\d+) by the hold cap", second)[1]) > 0, second
    # Marks may follow the first token too (serve/marks.hpp): each is a whole event of its own, anywhere.
    chunks = [event for event in events if event != [("", "keep-alive")]]
    assert all([field for field, _ in event] == ["data"] for event in chunks), chunks[:5]
    *chunks, done = [event[0][1] for event in chunks]
    assert done == "[DONE]"
    assert "".join(json.loads(chunk)["choices"][0]["text"] for chunk in chunks) == walk(records, TOKENS)


def test_a_client_that_leaves_while_its_prompt_is_read_ends_there(tmp_path):
    """As above the second prompt takes minutes to read, and no keep-alive is due before 15 s. Its client has read the
    response's headers and closes the connection the ordinary way: the server sees it without a write."""
    write_target(tmp_path, 32768)
    records = cycle(1)
    body = {"temperature": 0, "stream": True, "repetition_detection": False}
    with deadline(45, "a start, and the end of a request whose client left"), \
            running_server(tmp_path, "--sessions", "2", "--batch", "2", "--max-context", "32768", "--prefix-kv-mb", "0",
                           "--decode-floor", "1000000", "--prefill-max-hold", "0.5", "--floor-side-chunk", "32",
                           env={"RAGON_STEP_TRACE": str(tmp_path / "steps")}) as client:
        with client.open_stream("/v1/completions", {**body, "prompt": prompt(records, LENGTH, 1),
                                                    "max_tokens": 32000}) as decoding:
            first_data(decoding)
            with client.open_stream("/v1/completions", {**body, "prompt": prompt(records, 16384, 2), "max_tokens": 4}):
                while "side_launch" not in (tmp_path / "steps").read_text():
                    time.sleep(0.05)
            left = time.monotonic()
            while not (seen := re.search(r"^cancelled while its prompt was read: (\d+) of (\d+)", client.log(), re.M)):
                assert time.monotonic() - left < 5, "not seen within 5 s that the client left"
                time.sleep(0.05)
            assert int(seen[1]) < 4096, seen[0]


@pytest.mark.parametrize("who", ["the same conversation again", "another conversation"])
def test_a_seat_left_while_its_prompt_was_read_is_free_at_once(tmp_path, who):
    """Both seats belong to conversations with a prompt_cache_key, under the default protection of 30 s. The first
    one's client was answered and stays protected. The second one's client left while its prompt was read, as above: its
    seat protects nothing, so the next request starts at once, the same prompt again or another conversation, and
    its answer is the one a fresh server gives."""
    write_target(tmp_path, 32768)
    records = cycle(1)
    body = {"temperature": 0, "stream": True, "repetition_detection": False}
    long = prompt(records, 16384, 2)
    with deadline(60, "a start, a client that leaves, and the next request's answer"), \
            running_server(tmp_path, "--sessions", "2", "--batch", "2", "--max-context", "32768", "--prefix-kv-mb", "0",
                           "--decode-floor", "1000000", "--prefill-max-hold", "0.5", "--floor-side-chunk", "32",
                           env={"RAGON_STEP_TRACE": str(tmp_path / "steps")}) as client:
        assert metrics(client)["ragon:session_protect_seconds"] == 30
        with client.open_stream("/v1/completions", {**body, "prompt": prompt(records, LENGTH, 1), "max_tokens": 32000,
                                                    "prompt_cache_key": "tiny-first"}) as decoding:
            first_data(decoding)
            with client.open_stream("/v1/completions", {**body, "prompt": long, "max_tokens": 4,
                                                        "prompt_cache_key": "tiny-second"}):
                while "side_launch" not in (tmp_path / "steps").read_text():
                    time.sleep(0.05)
            left = time.monotonic()
            while not re.search(r"^cancelled while its prompt was read: \d+ of \d+", client.log(), re.M):
                assert time.monotonic() - left < 5, "not seen within 5 s that the client left"
                time.sleep(0.05)
        asked = time.monotonic()
        if who == "the same conversation again":
            answer = complete(client, long, prompt_cache_key="tiny-second")
        else:
            answer = complete(client, prompt(records, LENGTH, 3), prompt_cache_key="tiny-third")
        waited = time.monotonic() - asked
        lifts = metrics(client)["ragon:session_protect_lifts_total"]
    assert answer["choices"][0]["text"] == walk(records, TOKENS)
    assert waited < 15 and lifts == 0, f"{who} waited {waited:.1f} s for a seat nobody protects ({lifts} lifts)"


def test_the_pages_of_a_prompt_whose_client_left_count_as_free_with_nothing_else_running(tmp_path):
    """A long prompt's pages are all taken before it is read. Its client leaves, no other request runs and none
    comes: ragon:kv_pages_free then gives back every page but those of the part that was read, which stays with its
    session. The prompt is long enough that the GPU still works on it when the server lets the pages go."""
    write_target(tmp_path, 131072)
    long = prompt(cycle(1), 129000, 2)
    with deadline(45, "a start, and the free pages after a client left"), \
            running_server(tmp_path, "--sessions", "2", "--batch", "2", "--max-context", "131072", "--prefix-kv-mb",
                           "0") as client:
        before = metrics(client)["ragon:kv_pages_free"]
        with client.open_stream("/v1/completions", {"temperature": 0, "stream": True, "prompt": long, "max_tokens": 4}):
            pass
        left = time.monotonic()
        while not (seen := re.search(r"^cancelled while its prompt was read: (\d+) of (\d+)", client.log(), re.M)):
            assert time.monotonic() - left < 5, "not seen within 5 s that the client left"
            time.sleep(0.05)
        read, asked = int(seen[1]), int(seen[2])
        assert read < asked // 2, seen[0]
        kept = read // 64 + 2  # a page holds 64 tokens; the last one may be part full, and one more is slack
        left = time.monotonic()
        while (free := metrics(client)["ragon:kv_pages_free"]) < before - kept:
            assert time.monotonic() - left < 5, f"{before - free:.0f} pages still taken, {kept} may be: {seen[0]}"
            time.sleep(0.05)


def metrics(client) -> dict:
    """Each sample of /metrics by its name, summed over its labels."""
    out = {}
    for name, _, value in samples(client):
        out[name] = out.get(name, 0) + value
    return out


def test_eight_choices_equal_the_single_answer_and_share_the_prompt(plain):
    # Every symbol names both its neighbours: a choice also needs the prompt's recurrent state to go the right way.
    ring = cycle(3)
    both, before = ring + [(value, key) for key, value in ring], dict(ring)["A"]
    text, answer = prompt(both, LENGTH, 3, before), walk(both, TOKENS, before)
    length, start = len(ids_of(text)), metrics(plain)
    result = complete(plain, text, n=8)
    end = metrics(plain)
    assert [choice["index"] for choice in result["choices"]] == list(range(8))
    assert [choice["text"] for choice in result["choices"]] == [answer] * 8
    assert complete(plain, text)["choices"][0]["text"] == answer
    usage = result["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (length, 8 * TOKENS)
    # The first choice reads the prompt, the other seven take all of it from the first.
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0
    name = "sglang:%s_tokens_total"
    assert end[name % "prompt"] - start[name % "prompt"] == 8 * length
    assert end[name % "cached"] - start[name % "cached"] == 7 * length


def runs() -> list:
    """A cycle through the alphabet in order, which the drafter guesses right."""
    return list(zip(SYMBOLS, SYMBOLS[1:] + SYMBOLS[:1]))


def replay_metrics(client) -> dict:
    """What bench/replay/replay.py itself reads of /metrics."""
    spec = importlib.util.spec_from_file_location("replay", Path(__file__).parents[2] / "bench/replay/replay.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    return replay.metrics(client.url)


def test_metrics_count_each_request(drafting):
    """The names are those that bench/replay/replay.py and the node's monitor and profiler read."""
    text = prompt(runs(), LENGTH, 4)
    length, states, cached = len(ids_of(text)), [metrics(drafting)], []
    for _ in range(2):
        usage = complete(drafting, text)["usage"]
        cached.append(usage["prompt_tokens_details"]["cached_tokens"])
        states.append(metrics(drafting))
    assert cached[0] == 0 < cached[1]
    for before, after, reused in zip(states, states[1:], cached):
        moved = {name: after[name] - before[name] for name in after}
        assert moved["sglang:prompt_tokens_total"] == length
        assert moved["sglang:cached_tokens_total"] == reused
        assert moved["sglang:generation_tokens_total"] == TOKENS
        assert moved["sglang:e2e_request_latency_seconds_count"] == 1
        assert moved["sglang:time_to_first_token_seconds_count"] == 1
        assert 0 < moved["sglang:time_to_first_token_seconds_sum"] < moved["sglang:e2e_request_latency_seconds_sum"]
        assert 0 < moved["sglang:spec_verify_calls_total"] < TOKENS  # a pass that takes a draft gives several tokens
        assert 0 < moved["ragon:spec_accepted_tokens_total"] <= moved["ragon:spec_drafted_tokens_total"]
    read = replay_metrics(drafting)
    assert len(read) == 7 and read == {name: states[-1][name] for name in read}
    assert states[-1]["sglang:max_total_num_tokens"] == SESSIONS * CONTEXT
    assert states[-1]["ragon:sessions"] == SESSIONS and 1 <= states[-1]["ragon:sessions_resident"] <= SESSIONS


def test_spec_stats_have_the_fields_the_profiler_reads(drafting):
    """The profiler takes each number at the top, and each drafter's under `drafters`."""
    def read():
        stats = drafting.get("/spec_stats")
        assert list(stats["drafters"]) == ["general"]
        return stats, stats["drafters"]["general"], metrics(drafting)

    top0, drafter0, metrics0 = read()
    complete(drafting, prompt(runs(), LENGTH, 5))
    top1, drafter1, metrics1 = read()
    moved = {name: drafter1[name] - drafter0[name] for name in drafter1}
    assert moved["requests"] == 1
    assert 0 < moved["steps"] < TOKENS and moved["draft_seconds"] > 0 and moved["commit_seconds"] > 0
    for name in ("drafted", "accepted"):
        total = f"ragon:spec_{name}_tokens_total"
        assert moved[name] == metrics1[total] - metrics0[total] > 0
    for name in ("steps", "drafted", "accepted"):
        assert top1[name] - top0[name] == moved[name]
    for name in ("draft_seconds", "verify_seconds", "commit_seconds"):
        assert moved[name] == pytest.approx(top1[name] - top0[name]) and moved[name] > 0, name


def test_spec_stats_give_each_drafters_verify_time(drafting):
    """The profiler's verify time per step comes from the drafters' entries, as its draft time does."""
    complete(drafting, prompt(runs(), LENGTH, 6))
    assert drafting.get("/spec_stats")["drafters"]["general"].get("verify_seconds", 0) > 0


def models(client) -> dict:
    return {row["id"]: row for row in client.get("/v1/models")["data"]}


def test_health_models_and_model_info(plain):
    for path in ("/health", "/healthz"):
        assert plain.request(path) == (200, "ok")
    status, answer = plain.request("/v1/models")
    assert (status, answer["object"]) == (200, "list")
    # The base first; an adapter names it as its parent.
    assert [(row["id"], row.get("parent")) for row in answer["data"]] == [
        (plain.model, None), (plain.model + "+first", plain.model)]
    for row in answer["data"]:
        assert (row["object"], row.get("owned_by"), row.get("max_model_len")) == ("model", "ragon-engine", CONTEXT)
        assert row.get("marks_every_s") == 15  # --keepalive-seconds' default: the longest a stream is silent
    for path in ("/model_info", "/get_model_info"):
        status, info = plain.request(path)
        assert status == 200, path
        assert (info["model_path"], info["has_image_understanding"]) == (plain.model, False)


VERSION_PATH = "/ragon/v1/version"


def version_answer(client) -> tuple:
    """The status, type, length header and body of the version route, asked without the server's key."""
    with urllib.request.urlopen(client.url + VERSION_PATH, timeout=5) as reply:
        body, headers = reply.read(), reply.headers
        return reply.status, headers["Content-Type"], headers["Content-Length"] == str(len(body)), json.loads(body)


def test_the_version_is_the_release_that_started_the_server(target):
    """Ragon's desktop asks this of a node that shows its engine on the model port, and refuses an answer without a
    length. A server with a key answers it to anyone, as the gate in front of the other nodes does."""
    release = "0.9.12.1-rc.2"
    with running_server(target, *FLAGS, "--api-key", KEY, env={"RAGON_RELEASE": release}) as client:
        assert version_answer(client) == (200, "application/json", True, {"version": release})
        assert client.request(VERSION_PATH + "?x=1") == (200, {"version": release})


def test_the_version_is_null_for_a_server_that_was_told_none(plain, target):
    assert version_answer(plain) == (200, "application/json", True, {"version": None})
    with running_server(target, *FLAGS, env={"RAGON_RELEASE": ""}) as client:
        assert client.get(VERSION_PATH) == {"version": None}


@pytest.mark.parametrize("method, path", [("GET", "/v1/no-such-route"), ("POST", "/v1/no-such-route"), ("GET", "/"),
                                          ("GET", "/v1/completions"), ("POST", "/v1/models")])
def test_an_unknown_route_is_404(plain, method, path):
    status, answer = plain.request(path, {} if method == "POST" else None, method=method)
    assert (status, answer["error"]["type"]) == (404, "not_found")
    assert f"{method} {path}" in answer["error"]["message"]


ADAPTER_ROUTES = ["/load_lora_adapter", "/v1/load_lora_adapter", "/unload_lora_adapter", "/v1/unload_lora_adapter"]


@pytest.mark.parametrize("prefix", ["", "/v1"])
def test_adapter_routes_take_only_the_key(plain, prefix):
    """The key is the first line of the server's key file."""
    def ask(route, name, authorization):
        headers = {} if authorization is None else {"Authorization": authorization}
        return plain.request(f"{prefix}/{route}_lora_adapter", {"lora_name": name}, headers=headers)

    first, second = plain.model + "+first", plain.model + "+second"
    for authorization in (None, "Bearer ", "Bearer wrong", f"Bearer {KEY[:-1]}", f"Bearer {KEY}x", KEY,
                          "Bearer not the key"):
        for route, name in (("load", "second"), ("unload", "first")):
            status, answer = ask(route, name, authorization)
            assert status == 401 and answer["error"]["code"] == "invalid_api_key", (authorization, answer)
    assert set(models(plain)) == {plain.model, first}
    assert ask("load", "second", f"Bearer {KEY}")[0] == 200
    assert set(models(plain)) == {plain.model, first, second}
    assert ask("unload", "second", f"Bearer {KEY}")[0] == 200
    assert set(models(plain)) == {plain.model, first}


def test_adapter_routes_are_off_without_a_key(drafting):
    for path in ADAPTER_ROUTES:
        for headers in ({}, {"Authorization": "Bearer "}, {"Authorization": f"Bearer {KEY}"}):
            status, answer = drafting.request(path, {"lora_name": "first"}, headers=headers)
            assert status == 403 and answer["error"]["code"] == "forbidden", answer


@pytest.mark.parametrize("contents", [None, "", "\nsecond line\n"], ids=["missing", "empty", "blank"])
def test_a_key_file_without_a_key_stops_the_start(target, tmp_path, contents):
    path = tmp_path / "key"
    if contents is not None:
        path.write_text(contents)
    done = subprocess.run([*server_argv(target, "--port", UNTAKEN_PORT), "--api-key-file", str(path)], env=CLEAN_ENV,
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 2 and "no key in it" in done.stderr, done.stderr[-500:]
