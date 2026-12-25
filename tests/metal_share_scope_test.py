#!/usr/bin/env python3
"""Requests of two X-Ragon-Share-Scope values on the Metal server never read each other's kept prompts, wherever the server
looks for one: the sequence of a session slot, a snapshot of it, a further choice's start, the drive tier (--reopen DIR),
before and after a restart. Within one scope each of them still answers. Over the stand-in model of tests/metal_standin.

    python3 tests/metal_share_scope_test.py SERVER      (ctest: metal_share_scope)
"""
import http.client
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
sys.dont_write_bytecode = True

from metal_reopen_test import run, text  # noqa: E402
from tiny_checkpoint import write_checkpoint  # noqa: E402

SCOPE = "X-Ragon-Share-Scope"


class Client:
    """The requests of one scope (None: without the header) to a running server."""

    def __init__(self, r, scope=None):
        self.r, self.headers = r, [(SCOPE, scope)] if scope else []

    def ask(self, prompt, **body):
        """Returns (tokens not read again, how the server says each choice started), the choices by name: they run at once
        and end in any order."""
        before = len(starts(self.r))
        c = http.client.HTTPConnection(self.r.server.url.removeprefix("http://"), timeout=30)
        data = json.dumps({"prompt": prompt, "max_tokens": 4, **body}).encode()
        c.putrequest("POST", "/v1/completions")
        for name, value in [("Content-Type", "application/json"), ("Content-Length", str(len(data))), *self.headers]:
            c.putheader(name, value)
        c.endheaders(data)
        reply = c.getresponse()
        answer = json.loads(reply.read())
        c.close()
        assert reply.status == 200, f"{reply.status}: {answer}"
        return answer["usage"]["prompt_tokens_details"]["cached_tokens"], *sorted(starts(self.r)[before:])


def starts(r):
    return re.findall(r"\| slot \d+ ([a-z ]+?)(?: \(.*)?$", r.log.read_text(), re.M)


def equal(got, want, what):
    assert got == want, f"{what}: {got}, not {want}"


def the_same_prompt_in_two_scopes(root):
    prompt = text("same", 500)
    with run(root, sessions=2) as r:
        one, two = Client(r, "client-one"), Client(r, "client-two")
        equal(one.ask(prompt), (0, "new"), "one")
        equal(two.ask(prompt), (0, "new"), "two, after one")
        equal(one.ask(prompt), (500, "reopen"), "one again")
        equal(two.ask(prompt), (500, "reopen"), "two again")


def a_request_without_the_header_is_in_no_clients_scope(root):
    prompt, other = text("named", 500), text("unnamed", 500)
    with run(root) as r:
        one, nobody = Client(r, "client-one"), Client(r)
        equal(one.ask(prompt), (0, "new"), "one")
        equal(nobody.ask(prompt), (0, "new"), "no header, after one")
        equal(nobody.ask(other), (0, "new"), "no header")
        equal(one.ask(other), (0, "new"), "one, after no header")
        equal(nobody.ask(other)[0], 500, "no header again")


def a_header_sent_twice_is_no_header(root):
    """As on the CUDA server: neither value is taken."""
    prompt = text("twice", 500)
    with run(root) as r:
        one, two, both, nobody = Client(r, "client-one"), Client(r, "client-two"), Client(r), Client(r)
        both.headers = one.headers + two.headers
        equal(one.ask(prompt), (0, "new"), "one")
        equal(two.ask(prompt), (0, "new"), "two")
        equal(both.ask(prompt), (0, "new"), "both values")
        equal(nobody.ask(prompt)[0], 500, "no header, after both values")


def the_next_turn_goes_on_only_in_its_own_scope(root):
    prompt = text("turn", 500)
    with run(root) as r:
        one, two = Client(r, "client-one"), Client(r, "client-two")
        one.ask(prompt, max_tokens=1)
        equal(two.ask(prompt + "O and on"), (0, "new"), "two goes on from one's prompt")
        equal(one.ask(prompt + "O and on"), (500, "extend"), "one goes on")


def a_shared_beginning_is_forked_only_in_its_own_scope(root):
    head = text("head", 400)  # the server keeps the state where the last turn's header starts
    with run(root) as r:
        one, two = Client(r, "client-one"), Client(r, "client-two")
        one.ask(head + "<|im_start|>first")
        equal(two.ask(head + "<|im_start|>second"), (0, "new"), "two, with one's beginning")
        equal(one.ask(head + "<|im_start|>second"), (400, "fork"), "one, with its own beginning")


def the_choices_of_a_request_start_from_its_own_prompt(root):
    prompt = text("choices", 500)
    with run(root) as r:
        for scope in ("client-one", "client-two"):
            equal(Client(r, scope).ask(prompt, n=2), (0, "new", "reopen fork"), scope)


def an_evicted_prompt_is_read_from_the_drive_only_in_its_own_scope(root):
    """One slot: each prompt of another conversation puts the last one on the drive, under the scope that read it."""
    prompt = text("evicted")
    with run(root, sessions=1) as r:
        one, two = Client(r, "client-one"), Client(r, "client-two")
        one.ask(prompt)
        equal(two.ask(text("other")), (0, "new"), "two evicts one")
        equal(two.ask(prompt), (0, "new"), "two, with the prompt one had")
        equal(one.ask(prompt), (3000, "drive"), "one again")
        equal(two.ask(prompt), (3000, "drive"), "two again")


def both_scopes_find_their_own_after_a_restart(root):
    prompt = text("restart")
    with run(root) as r:
        for scope in ("client-one", "client-two"):
            equal(Client(r, scope).ask(prompt), (0, "new"), scope)
        equal(r.stop(), 2, "conversations saved")
        assert "1 blocks shared" not in r.log.read_text(), "a block of one scope was taken for the other's"
    with run(root) as r:
        assert ": 2 conversations" in r.log.read_text(), "not 2 conversations on the drive"
        equal(Client(r, "client-three").ask(prompt), (0, "new"), "a third scope")
        equal(Client(r).ask(prompt), (0, "new"), "no header")
        for scope in ("client-two", "client-one"):
            equal(Client(r, scope).ask(prompt), (3000, "drive"), scope + " after the restart")
        equal(r.stop(), 2, "conversations saved by the second run")


CASES = [the_same_prompt_in_two_scopes, a_request_without_the_header_is_in_no_clients_scope, a_header_sent_twice_is_no_header,
         the_next_turn_goes_on_only_in_its_own_scope, a_shared_beginning_is_forked_only_in_its_own_scope,
         the_choices_of_a_request_start_from_its_own_prompt, an_evicted_prompt_is_read_from_the_drive_only_in_its_own_scope,
         both_scopes_find_their_own_after_a_restart]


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
    print(f"metal share scope: {failed} failed" if failed else "metal share scope: ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
