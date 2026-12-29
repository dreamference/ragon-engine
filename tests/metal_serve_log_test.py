#!/usr/bin/env python3
"""tests/server/test_cache_break.py on the Metal server over a stand-in model (cmake/metal_serve_log_test.cmake), without a
Mac or a GPU, and what only this test can show: a prefill that fails counts the forwards it finished, and a header sent
twice is not taken.

    python3 tests/metal_serve_log_test.py SERVER      (ctest: metal_serve_log)
"""
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
sys.dont_write_bytecode = True

import test_cache_break as live  # noqa: E402
from conftest import Server  # noqa: E402
from tiny_checkpoint import write_checkpoint  # noqa: E402

CHUNK = 64
FAILS = "<|endoftext|>"  # the stand-in fails the forward that holds it


def fail(t, prompt):
    """One request of the conversation `t` whose prefill fails."""
    body = {"prompt": prompt, "max_tokens": 1, "client_metadata": {"thread_id": t.id, "ragon_surface": "test"}}
    status, reply = t.server.request("/v1/completions", body)
    assert status == 500 and "a failed forward" in str(reply), f"{status}: {reply}"


def complete(t, prompt):
    body = {"prompt": prompt, "max_tokens": 1, "client_metadata": {"thread_id": t.id, "ragon_surface": "test"}}
    usage = t.server.post("/v1/completions", body)["usage"]
    return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]


def a_new_prompt_that_fails_leaves_no_line(server, log):
    """Nothing of it was read, so the retry's own line is not held back."""
    t = live.Thread(server, log, "failed-new")
    before, _ = complete(t, f"#{t.id} one" + "a" * 1000)
    fail(t, f"!{t.id} two" + "a" * 1000 + FAILS)
    t.lines(0)
    now, reused = complete(t, f"!{t.id} two" + "a" * 1000)
    line, = t.lines(1)
    live.check(line, "WARN", "prompt_changed", before, now, reused, (0, 0, "other"))


def a_later_failure_counts_the_forwards_before_it(server, log):
    t = live.Thread(server, log, "failed-later")
    start = f"#{t.id}" + "s" * 200
    kept, _ = complete(t, start)
    before, reused = complete(t, start + "a" * 1000)
    assert reused == kept, f"{reused} of {kept} tokens reused"
    # Three forwards finish; the fourth holds the token that fails.
    fail(t, start + "b" * (3 * CHUNK + 5) + FAILS + "b" * 1000)
    line, = t.lines(1)
    assert (line["reason"], int(line["previous"]), int(line["read_again"]), int(line["differs_at"])) == (
        "prompt_changed", before, 3 * CHUNK, kept), line


def an_edit_at_the_end_is_no_eviction(server, log):
    """The only saved state is at the prompt's end and a slot still holds it: the edit before it cost the whole prompt."""
    t = live.Thread(server, log, "edited-end")
    before, _ = complete(t, f"#{t.id}" + "a" * 1000 + "one")
    now, reused = complete(t, f"#{t.id}" + "a" * 1000 + "two")
    line, = t.lines(1)
    live.check(line, "WARN", "prompt_changed", before, now, reused, (before - 3, 0, "other"))


def another_scopes_copy_of_the_prompt_is_not_this_ones(server, log):
    """Two clients (X-Ragon-Share-Scope) sent the same prompt. The slot of the first is taken: its prompt is evicted, though
    a slot still holds the second's."""
    t = live.Thread(server, log, "scoped")
    prompt = f"#{t.id}" + "a" * 1000
    one, two = ({"X-Ragon-Share-Scope": f"{t.id}-{client}"} for client in ("one", "two"))
    before, _, _ = t.complete(prompt, headers=one)
    server.post("/v1/completions", {"prompt": prompt, "max_tokens": 1}, headers=two)
    for n in range(3):  # of four slots: the two older conversations', then the first client's
        server.post("/v1/completions", {"prompt": f"{n}{t.id}" + "b" * 200, "max_tokens": 1})
    now, reused, _ = t.complete(prompt, headers=one)
    line, = t.lines(1)
    live.check(line, "WARN", "evicted", before, now, reused)


def a_header_sent_twice_names_nobody(server, log):
    """As on the CUDA server: neither value is taken, so the request in between is none of the conversation's."""
    t = live.Thread(server, log, "twice", in_body=False)
    path, headers = "/v1/completions", {"thread-id": t.id}
    before, _, _ = t.ask(path, "One.", "a" * 1000, headers)
    c = http.client.HTTPConnection(server.url.removeprefix("http://"), timeout=30)
    body = json.dumps({"prompt": "b" * 700, "max_tokens": 1})
    c.putrequest("POST", path)
    for name, value in (("Content-Length", str(len(body))), ("thread-id", "another"), ("Thread-Id", t.id)):
        c.putheader(name, value)
    c.endheaders(body.encode())
    assert c.getresponse().status == 200
    c.close()
    now, reused, _ = t.ask(path, "Changed.", "a" * 1000, headers)
    line, = t.lines(1)
    live.check(line, "WARN", "prompt_changed", before, now, reused, t.at(path))


CASES = [f for name, f in vars(live).items() if name.startswith("test_") and callable(f)] + [
    a_new_prompt_that_fails_leaves_no_line, a_later_failure_counts_the_forwards_before_it,
    an_edit_at_the_end_is_no_eviction, another_scopes_copy_of_the_prompt_is_not_this_ones, a_header_sent_twice_names_nobody]


def main():
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        write_checkpoint(Path(d), context=16384)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        log = os.path.join(d, "serve.log")
        with open(log, "w") as out:
            proc = subprocess.Popen(
                [sys.argv[1], "--model", d, "--port", str(port), "--sessions", "4", "--max-context", "16384", "--chunk", str(CHUNK),
                 "--host-reserve-mb", "0", "--admit-reserve-mb", "0", "--late-reminders", "on"],  # the notice case needs it
                stdout=out, stderr=out, env={**os.environ, "RAGON_METAL_SERVE_HOST_LOOP": "1"})
        try:
            server = Server(f"http://127.0.0.1:{port}")
            end = time.monotonic() + 30
            while "listening on" not in Path(log).read_text():
                assert proc.poll() is None and time.monotonic() < end, "no server: " + Path(log).read_text()[-2000:]
                time.sleep(0.05)
            for case in CASES:
                try:
                    case(server, log)
                    print(f"ok      {case.__name__}")
                except AssertionError as e:
                    failed += 1
                    print(f"FAILED  {case.__name__}: {str(e).splitlines()[0][:300]}")
            assert proc.poll() is None, "the server ended"
        finally:
            proc.kill()
            proc.wait()
    print(f"metal serve log: {failed} failed" if failed else "metal serve log: ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
