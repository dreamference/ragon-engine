#!/usr/bin/env python3
"""The Metal server's drive tier (--reopen DIR) over a stop and a new start, on the stand-in model of tests/metal_standin:
a conversation that is kept is saved at the stop, or left out with one line; one that cannot be saved costs only itself,
and the stop is an ordinary one (exit 0).

    python3 tests/metal_reopen_test.py SERVER      (ctest: metal_reopen)
"""
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
sys.dont_write_bytecode = True

from conftest import Server  # noqa: E402
from tiny_checkpoint import write_checkpoint  # noqa: E402

NO_LOGITS = "<|image_pad|>"  # the stand-in keeps no logits row of a prompt that holds it
NO_ROWS = "\x01"  # the stand-in cannot read the KV rows of a prompt that holds it


class Run:
    """One run of the server on the model and the store of `root`."""

    def __init__(self, root, sessions):
        self.log = root / "serve.log"
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with open(self.log, "w") as out:
            self.proc = subprocess.Popen(
                [sys.argv[1], "--model", root / "model", "--port", str(port), "--sessions", str(sessions), "--max-context", "16384",
                 "--chunk", "64", "--host-reserve-mb", "0", "--admit-reserve-mb", "0", "--reopen", root / "store"],
                stdout=out, stderr=out, env={**os.environ, "RAGON_METAL_SERVE_HOST_LOOP": "1"})
        self.server = Server(f"http://127.0.0.1:{port}")
        end = time.monotonic() + 30
        while "listening on" not in self.log.read_text():
            assert self.proc.poll() is None and time.monotonic() < end, "no server: " + self.log.read_text()[-2000:]
            time.sleep(0.05)

    def ask(self, prompt):
        """Returns (prompt tokens, tokens not read again)."""
        usage = self.server.post("/v1/completions", {"prompt": prompt, "max_tokens": 4})["usage"]
        return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]

    def stop(self):
        """An ordinary stop: exit 0. Returns how many conversations the server says it saved."""
        self.proc.send_signal(signal.SIGTERM)
        code = self.proc.wait(timeout=40)
        log = self.log.read_text()
        assert code == 0, f"exit {code}: {log.splitlines()[-1]}"
        return int(re.search(r"reopen: (\d+) conversations? saved at exit", log)[1])

    def left_out(self):
        """The (tokens, reason) of each line about a conversation that was not saved."""
        return [(int(n), why) for n, why in re.findall(r"reopen: (\d+) tokens not saved to the drive: (.+)", self.log.read_text())]


@contextmanager
def run(root, sessions=4):
    r = Run(root, sessions)
    try:
        yield r
    finally:
        r.proc.kill()
        r.proc.wait()


def text(name, length=3000):
    return name + "-" + "a" * (length - len(name) - 1)


def a_conversation_is_read_back_after_a_restart(root):
    first = text("one")
    with run(root) as r:
        assert r.ask(first) == (3000, 0)
        assert r.stop() == 1 and r.left_out() == []
    with run(root) as r:
        assert "reopen drive" in r.log.read_text() and ": 1 conversations" in r.log.read_text()
        assert r.ask(first) == (3000, 3000), "the same prompt again reads nothing"
        assert "reopen: 3000 tokens read from the drive" in r.log.read_text()
        assert r.stop() == 0, "it is on the drive already"
    with run(root) as r:
        assert r.ask(first + "OK and on") == (3009, 3000), "the next turn reads only what is new"
        assert r.stop() == 1 and r.left_out() == []


def one_without_its_logits_costs_only_itself(root, mark=NO_LOGITS, why="the snapshot kept no logits"):
    bad = text("bad") + mark
    with run(root) as r:
        for prompt in (text("one"), bad, text("two")):
            r.ask(prompt)
        assert r.stop() == 2
        assert r.left_out() == [(3001, why)]
    with run(root) as r:
        assert [r.ask(p)[1] for p in (text("one"), bad, text("two"))] == [3000, 0, 3000]


def one_whose_rows_cannot_be_read_costs_only_itself(root):
    one_without_its_logits_costs_only_itself(root, NO_ROWS, "stand-in: the KV rows cannot be read")


def an_eviction_that_cannot_be_saved_fails_no_request(root):
    with run(root, sessions=1) as r:
        r.ask(text("bad") + NO_LOGITS)
        r.ask(text("worse") + NO_ROWS)
        assert r.ask(text("one")) == (3000, 0)
        assert r.stop() == 1
        assert [n for n, _ in r.left_out()] == [3001, 3001]


def a_short_conversation_is_left_out_with_one_line(root):
    with run(root) as r:
        r.ask(text("short", 200))
        r.ask(text("one"))
        assert r.stop() == 1
        left = r.left_out()
        assert len(left) == 1, f"{len(left)} lines, not 1"
        (tokens, why), = left
        assert 200 <= tokens <= 204 and "1024" in why, (tokens, why)


def a_server_that_kept_nothing_stops_without_a_word(root):
    with run(root) as r:
        assert r.stop() == 0 and r.left_out() == []


CASES = [a_conversation_is_read_back_after_a_restart, one_without_its_logits_costs_only_itself,
         one_whose_rows_cannot_be_read_costs_only_itself, an_eviction_that_cannot_be_saved_fails_no_request,
         a_short_conversation_is_left_out_with_one_line, a_server_that_kept_nothing_stops_without_a_word]


def main():
    failed = 0
    for case in CASES:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "model").mkdir()
            write_checkpoint(root / "model", context=16384)
            try:
                case(root)
                print(f"ok      {case.__name__}")
            except (AssertionError, OSError) as e:
                failed += 1
                print(f"FAILED  {case.__name__}: {(str(e) or repr(e)).splitlines()[0][:300]}")
    print(f"metal reopen: {failed} failed" if failed else "metal reopen: ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
