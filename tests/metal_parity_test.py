#!/usr/bin/env python3
"""Exercise the Metal HTTP server with a generated tokenizer and its stand-in model."""
import json
import sys
import tempfile
import time
from pathlib import Path

from metal_request_span_test import COMPLETIONS, SLOW, completion, run, status, write_checkpoint


def reply(server, prompt, **options):
    answer = server.ask(COMPLETIONS, completion(prompt, **options))
    assert status(answer) == 200, answer
    return json.loads(answer.split("\r\n\r\n", 1)[1])


def abandoned_prefill(root):
    for warm in (False, True):
        with run(root, "--chunk", "32", "--max-context", "512") as server:
            prefix = "p" * 64 if warm else ""
            if warm:
                reply(server, prefix)
            with server.open(COMPLETIONS, completion(prefix + SLOW + "a" * 256, stream=True)):
                end = time.monotonic() + 5
                while "stand-in: slow forward" not in server.log.read_text():
                    assert time.monotonic() < end, "long prompt never started"
                    time.sleep(0.01)
            start = time.monotonic()
            reply(server, "next")
            elapsed = time.monotonic() - start
            assert elapsed < 2, f"next client waited {elapsed:.2f}s after disconnect (warm={warm})"


CASES = [abandoned_prefill]


if __name__ == "__main__":
    for case in CASES:
        if len(sys.argv) > 2 and case.__name__ not in sys.argv[2:]:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model").mkdir()
            write_checkpoint(root / "model")
            case(root)
            print("PASS", case.__name__)
