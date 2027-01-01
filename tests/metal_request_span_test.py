#!/usr/bin/env python3
"""The request spans of the Metal server (--telemetry), on the stand-in model of tests/metal_standin: one record for each
way a request ends, the caller's trace continued only with the server's key, and the same answers, /metrics and log with
the switch on and off.

    python3 tests/metal_request_span_test.py SERVER      (ctest: metal_request_span)
"""
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
sys.dont_write_bytecode = True

from tiny_checkpoint import write_checkpoint  # noqa: E402
from tiny_request_span import CASES as WAYS, KEY, PARENT, REFUSED, SENTINELS, TRACE, Writer, chat, ends  # noqa: E402

SLOW = "\x02"  # each forward of a conversation that holds it takes the stand-in a second
FAILS = "<|endoftext|>"  # the stand-in fails the forward that holds it
OK, CANCELLED, INTERNAL = ("ok", None), ("cancelled", None), ("error", "internal")
CHAT, COMPLETIONS, RESPONSES = "/v1/chat/completions", "/v1/completions", "/v1/responses"
GOOD = f"00-{TRACE}-{PARENT}-01"
# The CUDA server's, always greedy: the stand-in's sampled answers differ. An adapter is a 400: Metal has none.
CASES = [(path, {"temperature": 0, **body}, 400 if code == 404 else code, how) for path, body, code, how in WAYS]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Run:
    """One run of the server on the model of `root`."""

    def __init__(self, root, *flags):
        self.log = root / "serve.log"
        self.port = free_port()
        env = {name: value for name, value in os.environ.items() if not name.startswith("RAGON_")}
        with open(self.log, "w") as out:
            self.proc = subprocess.Popen(
                [sys.argv[1], "--model", root / "model", "--served-model-name", "tiny", "--port", str(self.port),
                 "--host-reserve-mb", "0", "--sessions", "1", "--max-context", "256", "--admit-reserve-mb", "0", *flags],
                stdout=out, stderr=out, env={**env, "RAGON_METAL_SERVE_HOST_LOOP": "1"})
        end = time.monotonic() + 30
        while "listening on" not in self.log.read_text():
            assert self.proc.poll() is None and time.monotonic() < end, "no server: " + self.log.read_text()[-2000:]
            time.sleep(0.05)

    def open(self, path, body=None, headers=(), method="POST"):
        """Sends a request; its connection. `body`: JSON, or bytes as they are."""
        time.sleep(0.02)  # a record that finds the sender at work on the last one is dropped, as the API says
        body = body if isinstance(body, bytes) else b"" if body is None else json.dumps(body).encode()
        lines = [f"{method} {path} HTTP/1.1", "Host: a", *(f"{name}: {value}" for name, value in headers)]
        if not any(name.lower() == "content-length" for name, _ in headers):
            lines.append(f"Content-Length: {len(body)}")
        s = socket.create_connection(("127.0.0.1", self.port), timeout=30)
        s.sendall(("\r\n".join(lines) + "\r\n\r\n").encode() + body)
        return s

    def ask(self, *request, **more):
        """The whole answer as it came, its head included."""
        with self.open(*request, **more) as s:
            return b"".join(iter(lambda: s.recv(65536), b"")).decode()


@contextmanager
def run(root, *flags):
    r = Run(root, *flags)
    try:
        yield r
    finally:
        r.proc.kill()
        r.proc.wait()


def status(answer):
    return int(answer.split(" ", 2)[1])


def completion(text, **more):
    return {"prompt": text, "max_tokens": 4, "temperature": 0, **more}


def transcript(root, *flags):
    """What a client, /metrics and the log say of CASES, without the times and the random parts, and the tokens of each
    answer's usage."""
    with run(root, *flags) as r:
        answers = [r.ask(path, body) for path, body, *_ in CASES]
        for answer, (_, _, code, _) in zip(answers, CASES):
            assert status(answer) == code, answer
        metrics, unknown = r.ask("/metrics", method="GET"), r.ask("/v1/no-such-route", {})
        time.sleep(0.2)
        text = "\n".join([*answers, metrics, unknown, r.log.read_text().partition("listening on")[2]])
    return normalize_transcript(text, r.port), [re.findall(r'"(?:completion|output)_tokens": ?(\d+)', answer) for answer in answers]


def normalize_transcript(text, port):
    text = re.sub(r"\d+\.\d+(?= s\b| ms\b| tok/s)|\d+(?= tok/s)", "N", text)
    text = re.sub(r"(chatcmpl-|cmpl-|resp_|msg_|rs_|call_)[0-9a-f]+", r"\1ID", text)
    text = re.sub(r'(created(_at)?": ?)\d+', r"\1T", text)
    # Last: the port's digits may also stand in an id or a time.
    text = text.replace(str(port), "PORT")
    return text


def the_same_answers_metrics_and_log_with_and_without(root, writer):
    off, _ = transcript(root)
    assert writer.connections == 0
    on, tokens = transcript(root, "--telemetry", writer.path)
    assert on == off, next((a, b) for a, b in zip(on.splitlines(), off.splitlines()) if a != b)
    spans = writer.spans(len(CASES))
    assert ends(spans) == [how for *_, how in CASES], ends(spans)
    assert writer.connections == 1 and not any("parent_span_id" in span for span in spans)
    assert all(("count" in span) == (span["outcome"] == "ok") for span in spans), spans
    assert spans[1]["count"] == 2 and spans[2]["count"] == 4, "OK, and OK of both choices"
    for span, used in zip(spans, tokens):
        assert not used or "count" not in span or span["count"] == int(used[-1]), (span, used)


def nothing_of_a_request_is_in_a_record(root, writer):
    name = "sentinel-model"
    with run(root, "--api-key", KEY, "--telemetry", writer.path) as r:
        headers = [("thread-id", name), ("Authorization", f"Bearer {KEY}"), ("tracestate", f"a={name}")]
        for path, body, *_ in CASES:
            r.ask(path, {"model": name, "user": name, **body}, headers)
        writer.spans(len(CASES))
        for word in [KEY, name, "tiny", "xxxx", "OK", *SENTINELS, *(json.dumps(text)[1:-1] for text in SENTINELS)]:
            assert word.encode() not in writer.raw, word


def a_trace_is_continued_only_for_the_holder_of_the_key(root, writer):
    def ask(r, key, *traces):
        headers = [("Authorization", f"Bearer {key}")] if key is not None else []
        return status(r.ask(CHAT, chat("x"), headers + [("Traceparent", trace) for trace in traces]))

    with run(root, "--api-key", KEY, "--telemetry", writer.path) as r:
        assert ask(r, KEY, GOOD) == 200
        assert ask(r, None, GOOD) == 401 and ask(r, "wrong", GOOD) == 401
        assert ask(r, KEY, GOOD + "-extra") == 200
        assert ask(r, KEY, GOOD, GOOD) == 200
        assert ask(r, KEY, GOOD[:-1] + "0") == 200  # its caller does not record the trace: no record
        first, *others = writer.spans(5)
        assert (first["trace_id"], first["parent_span_id"]) == (TRACE, PARENT) and first["span_id"] != PARENT
        assert ends([first, *others]) == [OK, REFUSED, REFUSED, OK, OK]
        assert all(span["trace_id"] != TRACE and "parent_span_id" not in span for span in others), others
    with run(root, "--telemetry", writer.path) as r:  # no key: nobody holds it
        assert ask(r, None, GOOD) == 200 and ask(r, "", GOOD) == 200
        assert not any(span["trace_id"] == TRACE for span in writer.spans(7)[5:])


def only_a_generation_request_has_a_span(root, writer):
    with run(root, "--telemetry", writer.path) as r:
        assert status(r.ask("/health", method="GET")) == 200 and status(r.ask("/v1/models", method="GET")) == 200
        assert status(r.ask(CHAT, method="GET")) == 404 and status(r.ask("/v1/embeddings", {})) == 404
        writer.spans(0)
        # Refused before the body is looked at; and one that never came whole is no request.
        assert status(r.ask(CHAT, b"", [("Content-Length", str(1 << 30))])) == 413
        assert status(r.ask(RESPONSES, b"{}", [("Content-Encoding", "zstd")])) == 415
        r.open(CHAT, b"{", [("Content-Length", "100")]).close()
        assert ends(writer.spans(2)) == [REFUSED] * 2


def low_host_memory_is_a_refusal(root, writer):
    with run(root, "--admit-reserve-mb", "1000000000", "--telemetry", writer.path) as r:
        for path, body, *_ in CASES[:6]:
            assert status(r.ask(path, body)) == 503
        assert ends(writer.spans(6)) == [("refused", "resource_exhausted")] * 6


def a_failure_of_the_server_is_an_error(root, writer):
    bodies = [(path, {**body, "stream": stream}) for stream in (False, True) for path, body in (
        (COMPLETIONS, completion("x" + FAILS)), (CHAT, chat("x" + FAILS, n=2)), (RESPONSES, {"input": "x" + FAILS}))]
    with run(root, "--telemetry", writer.path) as r:
        for path, body in bodies:
            answer = r.ask(path, body)
            assert status(answer) == (200 if body["stream"] else 500) and "a failed forward" in answer, answer
        assert ends(writer.spans(len(bodies))) == [INTERNAL] * len(bodies)


def a_client_that_leaves_while_its_prompt_is_read_cancels(root, writer):
    """The prompt is one forward of a second; the server sees the client leave in the middle of it."""
    leave = {"close": socket.socket.close, "half": lambda s: s.shutdown(socket.SHUT_WR)}
    with run(root, "--telemetry", writer.path) as r:
        count = 0
        for how in leave.values():
            for path, body in ((COMPLETIONS, completion(SLOW)), (COMPLETIONS, completion(SLOW, stream=True)),
                               (CHAT, chat(SLOW)), (RESPONSES, {"input": SLOW, "stream": True})):
                s = r.open(path, body)
                time.sleep(0.2)
                how(s)
                count += 1
                span = writer.spans(count)[-1]
                s.close()
                assert ends([span]) == [CANCELLED] and "count" not in span, span
                assert span["duration_ns"] < 0.8e9, f"seen only after {span['duration_ns'] / 1e9:.1f} s"
                assert status(r.ask(COMPLETIONS, completion("x"))) == 200  # the server goes on, and is idle again
                count += 1


def a_client_that_leaves_the_queue_or_an_answer_cancels(root, writer):
    with run(root, "--telemetry", writer.path) as r:
        running = r.open(COMPLETIONS, completion(SLOW, stream=True))
        got = b""
        while b"data: {" not in got:
            piece = running.recv(65536)
            assert piece, got
            got += piece
        r.open(COMPLETIONS, completion("x")).close()  # waits for the only seat
        assert ends(writer.spans(1)) == [CANCELLED]
        running.close()
        assert ends(writer.spans(2)) == [CANCELLED] * 2


def a_stop_ends_every_open_request_once(root, writer):
    """The process ends as it does without the switch: by the signal, or after the drive's save with exit 0."""
    for i, (code, flags) in enumerate(((signal.SIGTERM, ()), (0, ("--reopen", root / "store")))):
        with run(root, *flags) as plain:
            plain.proc.send_signal(signal.SIGTERM)
            assert plain.proc.wait(timeout=10) == -code
        with run(root, *flags, "--telemetry", writer.path) as r:
            asked = [r.open(COMPLETIONS, completion(SLOW, stream=stream)) for stream in (True, False)]  # one waits
            time.sleep(0.3)
            r.proc.send_signal(signal.SIGTERM)
            assert r.proc.wait(timeout=10) == -code, r.proc.returncode
            # Both end at once: one may find the queue in use, and is counted as dropped.
            spans = writer.spans(2 * (i + 1), or_dropped=True)[-2:]
            assert spans and ends(spans) == [CANCELLED] * len(spans), spans
            assert not flags or "saved at exit" in r.log.read_text()
            for s in asked:
                s.close()


def a_silent_stream_gets_its_keep_alives(root, writer):
    """The prompt is two forwards of a second, the last turn's header its own; no mark follows the first text."""
    with run(root, "--keepalive-seconds", "1") as r:
        responses = {"input": "b" + SLOW, "stream": True, "temperature": 0}
        for path, body, mark in ((CHAT, chat("a" + SLOW, stream=True), ": keep-alive\n\n"),
                                 (RESPONSES, responses, "event: response.in_progress\n")):
            before, text, after = r.ask(path, body).partition('"delta":')
            assert 1 <= before.count(mark) <= 2 and text and mark not in after, (path, before.count(mark))


def without_a_writer_the_answers_go_on(root, writer):
    with run(root, "--telemetry", root / "nobody.sock") as r:
        for path, body, *_ in CASES[:6]:
            assert status(r.ask(path, body)) == 200


def an_endpoint_no_socket_can_have_is_refused_at_start(root, writer):
    done = subprocess.run([sys.argv[1], "--model", root / "model", "--port", str(free_port()), "--host-reserve-mb", "0",
                           "--sessions", "1", "--max-context", "256", "--telemetry", "/" + "x" * 200],
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 2 and "ragon-serve: --telemetry takes" in done.stderr, (done.returncode, done.stderr[-300:])


TESTS = [the_same_answers_metrics_and_log_with_and_without, nothing_of_a_request_is_in_a_record,
         a_trace_is_continued_only_for_the_holder_of_the_key, only_a_generation_request_has_a_span,
         low_host_memory_is_a_refusal, a_failure_of_the_server_is_an_error,
         a_client_that_leaves_while_its_prompt_is_read_cancels, a_client_that_leaves_the_queue_or_an_answer_cancels,
         a_stop_ends_every_open_request_once, a_silent_stream_gets_its_keep_alives, without_a_writer_the_answers_go_on,
         an_endpoint_no_socket_can_have_is_refused_at_start]


def result(case):
    """Runs one case with its own model and writer; what went wrong, or nothing."""
    with tempfile.TemporaryDirectory(prefix="ragon-span-") as d:  # a socket's path has at most 103 bytes on a Mac
        root = Path(d)
        (root / "model").mkdir()
        write_checkpoint(root / "model")
        writer = Writer(root / "w.sock")
        try:
            case(root, writer)
        except (AssertionError, OSError, subprocess.TimeoutExpired) as e:
            return (str(e).splitlines() or [repr(e)])[0][:300]
        finally:
            writer.listener.close()


def main():
    failed = 0
    with ThreadPoolExecutor(4) as pool:  # they mostly wait
        for case, wrong in zip(TESTS, pool.map(result, TESTS)):
            failed += wrong is not None
            print(f"ok      {case.__name__}" if wrong is None else f"FAILED  {case.__name__}: {wrong}")
    print(f"metal request span: {failed} failed" if failed else "metal request span: ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
