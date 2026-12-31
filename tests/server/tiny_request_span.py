"""The request span (--telemetry) of a real ragon-serve: one record for each way a request ends, nothing of the request
in it, and no difference to a client, /metrics or the log with the switch on or off. Run with RAGON_SERVE_BIN."""

import contextlib
import json
import re
import shutil
import socket
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tiny_checkpoint import write_checkpoint
from tiny_recall import SYMBOLS, cycle, prompt, write_target
from tiny_server import first_data, running_server

SENTINELS = [case["input"] for case in json.loads(
    (Path(__file__).parents[1] / "telemetry" / "telemetry-v1.json").read_text())["content"]]
KEY = "sentinel-key-5f1d"
FLAGS = ["--sessions", "1", "--max-context", "256", "--prefix-kv-mb", "0", "--host-reserve-mb", "0"]
FIELDS = {"schema_version": int, "ts": int, "component": str, "operation": str, "trace_id": str, "span_id": str,
          "parent_span_id": str, "outcome": str, "error_kind": str, "duration_ns": int, "count": int}
TRACE, PARENT = "1234567890abcdef1234567890abcdef", "1234567890abcdef"


class Writer:
    """The telemetry writer's end of the endpoint."""

    def __init__(self, path):
        self.raw, self.connections, self.path = b"", 0, str(path)
        self.listener = socket.socket(socket.AF_UNIX)
        self.listener.bind(self.path)
        self.listener.listen()
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        with contextlib.suppress(OSError):
            while True:
                peer = self.listener.accept()[0]
                self.connections += 1
                while data := peer.recv(65536):
                    self.raw += data

    def frames(self):
        raw, out = self.raw, []
        while len(raw) >= 4 and len(raw) >= 4 + (size := int.from_bytes(raw[:4], "big")):
            out.append(json.loads(raw[4:4 + size]))
            raw = raw[4 + size:]
        return out

    def spans(self, count, or_dropped=False):
        """The spans of exactly `count` requests, each in the schema: waits for them, then for one too many. A drop-count
        frame fails, but with `or_dropped`: then a request it counts is one of the `count`, and has no span here."""
        def requests():
            return sum(sum(frame["dropped"].values()) if or_dropped and "dropped" in frame else 1 for frame in self.frames())

        deadline = time.monotonic() + 10
        while requests() < count and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.3)
        assert requests() == count, self.frames()
        spans = [frame for frame in self.frames() if not (or_dropped and "dropped" in frame)]
        for span in spans:
            assert "dropped" not in span and all(type(value) is FIELDS[name] for name, value in span.items()), span
            assert (span["schema_version"], span["component"], span["operation"]) == (1, "engine", "engine.request")
            assert re.fullmatch("[0-9a-f]{32}", span["trace_id"]) and re.fullmatch("[0-9a-f]{16}", span["span_id"])
            assert abs(time.time_ns() - span["ts"]) < 300e9 and 0 < span["duration_ns"] < 300e9
        assert len({span["span_id"] for span in spans}) == len(spans)
        return spans


def ends(spans):
    return [(span["outcome"], span.get("error_kind")) for span in spans]


@pytest.fixture
def writer():
    directory = tempfile.mkdtemp(prefix="ragon-span-")  # a socket's path has at most 107 bytes
    writer = Writer(Path(directory) / "engine.sock")
    yield writer
    writer.listener.close()
    shutil.rmtree(directory)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-request-span")
    write_checkpoint(path)
    return path


def chat(text, **more):
    return {"messages": [{"role": "user", "content": text}], "max_tokens": 8, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, **more}


# Every way a request on the small model ends without help: (route, body, status, how its span ends).
REFUSED = ("refused", "invalid_request")
CASES = [
    ("/v1/chat/completions", chat(SENTINELS[0], stream=True), 200, ("ok", None)),
    ("/v1/chat/completions", chat(SENTINELS[1]), 200, ("ok", None)),
    ("/v1/chat/completions", chat(SENTINELS[1], n=2, stream=True), 200, ("ok", None)),
    ("/v1/completions", {"prompt": SENTINELS[2], "max_tokens": 4, "temperature": 0}, 200, ("ok", None)),
    ("/v1/responses", {"input": SENTINELS[0], "max_output_tokens": 8, "stream": True}, 200, ("ok", None)),
    ("/v1/responses", {"input": SENTINELS[0], "max_output_tokens": 8}, 200, ("ok", None)),
    ("/v1/chat/completions", {"messages": SENTINELS[0]}, 400, REFUSED),
    ("/v1/chat/completions", chat("x", model=f"tiny+{'a' * 20}"), 404, REFUSED),
    ("/v1/chat/completions", chat("x" * 400, stream=True), 400, REFUSED),
    ("/v1/responses", {"input": SENTINELS[2] * 20}, 400, REFUSED),
    ("/v1/responses", {"input": SENTINELS[2] * 20, "stream": True}, 200, REFUSED),  # response.failed
]


def transcript(checkpoint, *flags):
    """What a client, /metrics and the log say of CASES, without the times and the random parts."""
    with running_server(checkpoint, *FLAGS, *flags) as server:
        out = []
        for path, body, status, _ in CASES:
            body = json.loads(json.dumps(body).replace("tiny+", server.model + "+"))
            answer = server.request(path, body, headers={"thread-id": SENTINELS[1][:12]})
            assert answer[0] == status, answer
            out.append(json.dumps(answer))
        time.sleep(0.2)
        metrics = server.get("/metrics")
        assert re.search(r"^sglang:prompt_tokens_total\S* [1-9]", metrics, re.M)
        metrics = re.sub(r"(\w*(seconds|throughput|memory_available)\w*\{[^}]*\}) \S+", r"\1 T", metrics)
        log = server.log().partition("serving ")[2]
        status, unknown = server.request("/v1/no-such-route")
        assert status == 404, unknown
        out += [metrics, unknown["error"]["message"],
                re.sub(r"\d+\.\d+|\d+ tok/s", "N", log)]  # its decimals are times and rates
        text = "\n".join(out).replace(server.model, "MODEL").replace(server.url.rpartition(":")[2], "PORT")
    text = re.sub(r"(chatcmpl-|cmpl-|resp_|msg_|rs_|call_)[0-9a-f]+", r"\1ID", text)
    return re.sub(r'(created(_at)?\\*": ?)\d+', r"\1T", text)


def test_same_answers_metrics_and_log_with_the_span_on_and_off(checkpoint, writer):
    off = transcript(checkpoint)
    assert writer.connections == 0
    on = transcript(checkpoint, "--telemetry", writer.path)
    assert on == off
    spans = writer.spans(len(CASES))
    assert writer.connections == 1
    assert ends(spans) == [how for *_, how in CASES]
    assert all(("count" in span) == (span["outcome"] == "ok") for span in spans), spans
    # "OK" and the end of the turn, whichever route; n=2 counts both choices.
    assert spans[1]["count"] * 2 == spans[2]["count"], spans
    assert not any("parent_span_id" in span for span in spans) and len({s["trace_id"] for s in spans}) == len(CASES)


# The only parts of the log that may differ from tests/telemetry/request-log.txt, in this order: ids, times and rates,
# how far an answer had come when the server saw that its client had left, and the size of the GPU. The server looks for
# a client that left after a decode pass and before it counts the pass's token, and the prefill gave the first token. So
# with one session and no speculation the tokens, passes and step periods of that answer are one number, and only then
# is it masked.
MASKS = [
    (r"\btiny-[0-9a-f]{8} on 127\.0\.0\.1:\d+", "ID on ADDRESS"),
    (r"\d+\.\d+|\d+(?= tok/s)", "N"),
    (r"\b(\d+)( tokens in N s \(N tok/s\), cancelled; )\1( passes .* max over )\1(; beside)", r"M\2M\3M\4"),
    (r"on \d+ blocks \(\d+ resident\)", "on N blocks (N resident)"),
]


def masked_log(raw):
    """The log from the line that begins with "ragon-serve: serving", that whole line included, with MASKS applied."""
    start = re.search(r"^ragon-serve: serving ", raw, re.MULTILINE)
    assert start, raw
    log = raw[start.start():]
    for pattern, name in MASKS:
        log = re.sub(pattern, name, log)
    return log.encode()


@pytest.mark.parametrize("span", ["off", "on"])
def test_the_log_is_the_stored_one(tmp_path, writer, span):
    """Two answers, an error in a stream and a client that leaves: the log up to the server's end, byte for byte."""
    write_target(tmp_path, 32768, trap="P")
    safe, trapped = (list(zip(SYMBOLS[:n], SYMBOLS[step:n] + SYMBOLS[:step])) for n, step in ((15, 1), (16, 5)))

    def body(records, tokens, **more):
        return {"prompt": prompt(records, 640, 1), "max_tokens": tokens, "temperature": 0,
                "repetition_detection": False, **more}

    with running_server(tmp_path, "--sessions", "1", "--batch", "1", "--max-context", "32768", "--prefix-kv-mb", "0",
                        *(["--telemetry", writer.path] if span == "on" else [])) as server:
        path = tmp_path / f"server-{server.url.rpartition(':')[2]}.log"
        assert server.post("/v1/completions", body(safe, 24))["choices"][0]["finish_reason"] == "length"
        status, events = server.stream("/v1/completions", body(trapped, 24, stream=True))
        assert status == 200 and len(events) > 1 and "non-finite" in str(events), events
        with server.open_stream("/v1/completions", body(safe, 30000, stream=True)) as running:
            first_data(running)
        deadline = time.monotonic() + 10
        while b", cancelled; " not in path.read_bytes() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.post("/v1/completions", body(safe, 8))["choices"][0]["finish_reason"] == "length"
        if span == "on":
            assert ends(writer.spans(4)) == [("ok", None), ("error", "internal"), ("cancelled", None), ("ok", None)]
    stored = Path(__file__).parents[1] / "telemetry" / "request-log.txt"
    assert masked_log(path.read_bytes().decode()) == stored.read_bytes()


@pytest.mark.parametrize("old, new, same", [
    ("", "", True),
    ("3 tokens in 0.1 s (0.1 tok/s), cancelled; 3 passes (0 batched); step period 0.1 ms mean, 0.1 max over 3;",
     "15 tokens in 0.1 s (0.1 tok/s), cancelled; 15 passes (0 batched); step period 0.1 ms mean, 0.1 max over 15;",
     True),
    ("3 tokens in 0.1 s (0.1 tok/s), cancelled", "13 tokens in 0.1 s (0.1 tok/s), cancelled", False),
    ("cancelled; 3 passes", "cancelled; 99999 passes", False),
    ("max over 3;", "max over 99999;", False),
    ("ragon-serve: serving", "telemetry: ragon-serve: serving", False),
    ("(608 reused)", "(608 cached)", False),
    ("topk batch", "telemetry: request\ntopk batch", False),
], ids=["same", "cancelled later", "tokens", "passes", "step periods", "first line", "word", "line"])
def test_the_stored_log_refuses_every_other_change(old, new, same):
    """Without a server: the stored log with numbers in it again, and one change."""
    stored = (Path(__file__).parents[1] / "telemetry" / "request-log.txt").read_text()
    log = stored.replace("ID on ADDRESS", "tiny-0123abcd on 127.0.0.1:8000")
    log = log.replace("N blocks (N resident)", "96 blocks (96 resident)")
    log = "an earlier line\n" + re.sub(r"\bM\b", "3", re.sub(r"\bN\b", "0.1", log))
    assert log.count(old) == 1 or not old
    try:
        found = masked_log(log.replace(old, new))
    except AssertionError:  # no line begins with the serving line's words
        found = b""
    assert (found == stored.encode()) == same


def test_nothing_of_a_request_is_in_a_record(checkpoint, writer):
    name = "sentinel-model"
    with running_server(checkpoint, *FLAGS, "--api-key", KEY, "--telemetry", writer.path) as server:
        for path, body, status, _ in CASES:
            headers = {"thread-id": name, "Authorization": f"Bearer {KEY}", "tracestate": f"a={name}"}
            answer = server.request(path, {"model": name, "user": name, **body}, headers=headers)
            assert answer[0] == status, answer
        writer.spans(len(CASES))
        words = [KEY, name, server.model, "marigold", "maple", "sequoia", "synthetic", "xxxx", "OK"]
        words += SENTINELS + [json.dumps(text)[1:-1] for text in SENTINELS]
        for word in words:
            assert word.encode() not in writer.raw, word
        for path in ("/metrics", "/health", "/v1/models"):
            server.get(path)
        writer.spans(len(CASES))


def test_a_trace_is_continued_only_for_the_holder_of_the_key(checkpoint, writer):
    with running_server(checkpoint, *FLAGS, "--api-key", KEY, "--telemetry", writer.path) as server:
        def ask(key, *traceparents):
            with socket.create_connection(("127.0.0.1", int(server.url.rsplit(":", 1)[1])), timeout=30) as sock:
                body = json.dumps(chat("x"))
                lines = ["POST /v1/chat/completions HTTP/1.1", "Host: a", "Connection: close",
                         "Content-Type: application/json", f"Content-Length: {len(body)}",
                         *([f"Authorization: Bearer {key}"] if key else []),
                         *(f"traceparent: {value}" for value in traceparents)]
                sock.sendall(("\r\n".join(lines) + "\r\n\r\n" + body).encode())
                assert sock.recv(12) == b"HTTP/1.1 200"
                while sock.recv(4096):
                    pass

        good = f"00-{TRACE}-{PARENT}-01"
        ask(KEY, good)
        ask(None, good)
        ask("wrong", good)
        ask(KEY, good + "-extra")
        ask(KEY, good, good)
        ask(KEY, f"00-{TRACE}-{PARENT}-00")  # its caller does not record the trace: no record
        first, *others = writer.spans(5)
        assert (first["trace_id"], first["parent_span_id"]) == (TRACE, PARENT) and first["span_id"] != PARENT
        for span in others:
            assert span["trace_id"] != TRACE and "parent_span_id" not in span, span


def test_low_host_memory_is_a_refusal(checkpoint, writer):
    with running_server(checkpoint, *FLAGS, "--admit-reserve-mb", "1000000000", "--telemetry", writer.path) as server:
        for path, body, *_ in CASES[:6]:
            assert server.request(path, body)[0] == 503
    # Refusals follow each other closely: one may find the queue in use, and is counted as dropped. Read once the server has
    # stopped: a count goes out with the next span, and that of the last request only at the stop.
    spans = writer.spans(6, or_dropped=True)
    assert spans and ends(spans) == [("refused", "resource_exhausted")] * len(spans)


def test_a_client_that_leaves_cancels(tmp_path, writer):
    write_target(tmp_path, 32768)
    body = {"prompt": prompt(cycle(1), 640, 1), "max_tokens": 30000, "temperature": 0, "stream": True,
            "repetition_detection": False}
    with running_server(tmp_path, "--sessions", "1", "--batch", "1", "--max-context", "32768", "--prefix-kv-mb", "0",
                        "--telemetry", writer.path) as server:
        with server.open_stream("/v1/completions", body) as running:
            first_data(running)
            with server.open_stream("/v1/completions", body):  # still in the queue when its client leaves
                time.sleep(0.2)
            assert ends(writer.spans(1)) == [("cancelled", None)]
        # The next request goes out at once. The bounds are on the server's own times, so a slow client changes nothing.
        left = time.time_ns()
        assert server.post("/v1/completions", {**body, "max_tokens": 4, "stream": False})["choices"]
        spans = writer.spans(3)
        assert ends(spans) == [("cancelled", None)] * 2 + [("ok", None)]
        noticed, answered = (spans[1]["ts"] + spans[1]["duration_ns"] - left) / 1e9, spans[2]["duration_ns"] / 1e9
        assert noticed < 2, f"the server took {noticed:.1f} s to see that the client had left"
        assert answered < 2, f"the next request took {answered:.1f} s behind an answer nobody reads"


def test_a_stop_ends_every_open_request_once(tmp_path, writer):
    write_target(tmp_path, 32768)
    body = {"prompt": prompt(cycle(1), 640, 1), "max_tokens": 30000, "temperature": 0, "stream": True,
            "repetition_detection": False}
    with running_server(tmp_path, "--sessions", "1", "--batch", "1", "--max-context", "32768", "--prefix-kv-mb", "0",
                        "--telemetry", writer.path) as server:
        with server.open_stream("/v1/completions", body) as running:
            first_data(running)
            with server.open_stream("/v1/completions", body):  # in the queue; both clients stay connected
                time.sleep(0.3)
                assert not writer.frames()
                server.proc.terminate()
                assert server.proc.wait(timeout=5) == 0
                # Both end at once: one may find the queue in use, and is counted as dropped.
                spans = writer.spans(2, or_dropped=True)
                assert spans and ends(spans) == [("cancelled", None)] * len(spans)


def test_an_error_in_the_stream(tmp_path, writer):
    # Two requests that each grow to 31 pages in a pool of 32: both wait, and the one admitted last is stopped.
    write_target(tmp_path, 2048)
    bodies = [{"prompt": prompt(cycle(seed), 384, seed), "max_tokens": 1600, "temperature": 0, "stream": True,
               "repetition_detection": False} for seed in range(2)]
    with running_server(tmp_path, "--sessions", "2", "--batch", "2", "--max-context", "2048", "--kv-pool-mb", "2",
                        "--prefix-kv-mb", "0", "--telemetry", writer.path) as server:
        with ThreadPoolExecutor(2) as pool:
            answers = list(pool.map(lambda body: server.stream("/v1/completions", body), bodies))
        assert [status for status, _ in answers] == [200, 200]
        streams = [events for _, events in answers]
        failed = [events for events in streams if any("kv_pool_exhausted" in str(event["data"]) for event in events)]
        assert len(failed) == 1 and len(failed[0]) > 3, "one stream ends in an error after its first text"
        spans = writer.spans(2)
        assert sorted(ends(spans), key=str) == [("error", "resource_exhausted"), ("ok", None)]
        assert [span.get("count") for span in spans if span["outcome"] == "ok"] == [1600]
