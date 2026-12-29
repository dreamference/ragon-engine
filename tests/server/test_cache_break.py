"""The log line of a lost prompt cache (API §4, src/serve/cache_break.hpp) on a running ragon-serve: which requests put
one in the server's log, and what it says.

These tests read the server's own log. RAGON_SERVE_LOG names the file its stderr goes to; without it they fail, not
skip: the token counts alone look right with the line missing, or with a wrong one for every request.

    ragon-serve ... --late-reminders on 2> serve.log
    RAGON_SERVE_URL=http://127.0.0.1:8300 RAGON_SERVE_LOG=serve.log python3 -m pytest tests/server/test_cache_break.py

Every case has a thread of its own (a conversation gets one warning a minute) and ends with a request that must put a
line there, so a case that expects silence before it also shows that the log is the server's.
tests/server_log_selftest.py runs the cases against a stand-in with the right log and with wrong ones.
"""
import json
import os
import re
import time
import uuid

import pytest

from test_regressions import NO_THINK, code_text, evict

# The whole line: names, counts and fixed words, so no text of a prompt fits in it.
LINE = re.compile(
    r"(?P<level>WARN|INFO) prompt cache: reason=(?P<reason>prompt_changed|evicted|not_resumed|compacted)"
    r" conversation=(?P<thread>[\w:.-]+) surface=(?P<surface>[\w:.-]+|\?) previous=(?P<previous>\d+)"
    r" read_again=(?P<read_again>\d+) share=(?P<share>[\d.]+)%"
    r"(?: differs_at=(?P<differs_at>\d+) turn=(?P<turn>\d+) role=(?P<role>system|user|assistant|tool|developer|other))?"
    r"(?: unlogged=(?P<unlogged>\d+))?")
WAIT = 5  # seconds for the last line to reach the file
ALIGN = 32  # a prompt's saved state sits at the last multiple of it (Engine::resume_align)


@pytest.fixture
def server_log(server):
    path = os.environ.get("RAGON_SERVE_LOG")
    if not path:
        pytest.fail("RAGON_SERVE_LOG is not set: name the file the server's stderr goes to")
    return path


class Thread:
    """One conversation: its requests' token counts, and its lines in the log."""

    def __init__(self, server, log, case, in_body=True):
        self.server, self.log = server, log
        self.id = f"cache-break-{case}-{uuid.uuid4().hex[:12]}"
        self.in_body = in_body  # whether the body's metadata names the thread

    def send(self, path, body, window=0, headers=None):
        """Returns (prompt tokens, reused tokens, the answer's text)."""
        meta = {"request_kind": "turn"}
        if self.in_body:
            meta.update(thread_id=self.id, window_id=f"{self.id}:{window}")
        out = self.server.post(path, {**body, "temperature": 0, "client_metadata": {
            "ragon_surface": "test", "x-codex-turn-metadata": json.dumps(meta)}}, headers=headers)
        usage = out["usage"]
        if path == "/v1/responses":
            text = "".join(c["text"] for o in out["output"] if o["type"] == "message" for c in o["content"])
            return usage["input_tokens"], usage["input_tokens_details"]["cached_tokens"], text
        choice = out["choices"][0]
        text = choice["message"].get("content") or "" if "message" in choice else choice["text"]
        return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"], text

    def respond(self, items, **kw):
        return self.send("/v1/responses", {"input": items, "reasoning": {"effort": "none"}, "max_output_tokens": 8}, **kw)

    def chat(self, messages, **kw):
        return self.send("/v1/chat/completions", {"messages": messages, "chat_template_kwargs": NO_THINK, "max_tokens": 8}, **kw)

    def complete(self, prompt, **kw):
        return self.send("/v1/completions", {"prompt": prompt, "max_tokens": 1}, **kw)

    def ask(self, path, start, text, headers, **body):
        """One prompt on any generation route: `start` opens its first line, and at() is where one with another differs.
        The thread's name follows, for a session may still hold another conversation's prompt of the same text."""
        start = f"{start} {self.id}"
        if path == "/v1/completions":
            return self.send(path, {"prompt": f"#\n{start}\n{text}", "max_tokens": 1, **body}, headers=headers)
        turns = [("system", start), ("user", text)]
        if path == "/v1/responses":
            return self.send(path, {"input": [message(*t) for t in turns], "reasoning": {"effort": "none"},
                                    "max_output_tokens": 8, **body}, headers=headers)
        return self.send(path, {"messages": [{"role": r, "content": c} for r, c in turns],
                                "chat_template_kwargs": NO_THINK, "max_tokens": 8, **body}, headers=headers)

    def at(self, path):
        head, role = ("#\n", "other") if path == "/v1/completions" else ("<|im_start|>system\n", "system")
        return self.count(head), 0, role

    def count(self, text):
        """The tokens of a prompt's first `text`, by the server's own count, outside the conversation. `text` ends where
        no token can reach past it: before a word or a special token, or in a letter before a line break."""
        return self.server.post("/v1/completions", {"prompt": text, "max_tokens": 1, "temperature": 0})["usage"]["prompt_tokens"]

    def lines(self, expected):
        """This conversation's lines, once `expected` are there (or WAIT has passed), each of the one form."""
        end = time.monotonic() + WAIT
        while True:
            with open(self.log, encoding="utf-8", errors="replace") as f:
                found = [line.rstrip("\n") for line in f if "prompt cache:" in line and self.id in line]
            if len(found) >= expected or time.monotonic() > end:
                break
            time.sleep(0.1)
        parsed = [LINE.fullmatch(line) for line in found]
        assert all(parsed), f"not the line's form: {found}"
        assert len(found) == expected, f"{len(found)} lines, not {expected}: {found}"
        return [m.groupdict() for m in parsed]


ROUTES = ("/v1/responses", "/v1/chat/completions", "/v1/completions")


def message(role, text):
    return {"type": "message", "role": role, "content": [{"type": "output_text" if role == "assistant" else "input_text", "text": text}]}


def check(line, level, reason, before, now, reused, at=None):
    """The line's level, reason and counts, for a request of `now` tokens after one of `before`, `reused` of them from a
    saved state. `at`: the first token that differs, its turn and that turn's role; None when the text is the same."""
    assert (line["level"], line["reason"], line["surface"], line["unlogged"]) == (level, reason, "test", None), line
    again = int(line["read_again"])
    assert int(line["previous"]) == before, line
    # Up to the last state it could have resumed at: the previous prompt's, and before its own last token.
    lost = min(before // ALIGN * ALIGN, (now - 1) // ALIGN * ALIGN) - reused
    assert again == lost, f"read_again={again}, not {lost}: {now} tokens after {before}, {reused} reused"
    assert again > 2000 or again > 0.05 * before, f"read_again={again} of {before} is under both thresholds"
    assert abs(float(line["share"]) - 100 * again / before) < 0.1, line
    where = None if line["differs_at"] is None else (int(line["differs_at"]), int(line["turn"]), line["role"])
    assert where == at, f"differs at {where}, not {at}"


@pytest.mark.slow
def test_an_added_notice_is_silent_and_a_moved_one_is_named(server, server_log):
    """With --late-reminders on a developer message added after the first turn stays in its place (API §4), so the second
    turn resumes at the end of the first prompt and nothing is logged; without it this case fails. The same message moved
    to the front changes the first turn."""
    t = Thread(server, server_log, "notice")
    rules, notice = message("developer", f"{t.id}. Be brief"), message("developer", "The user's time zone is UTC.")
    first = [rules, message("user", code_text(90) + "Which function returns the largest value for x = 3?")]
    before, _, reply = t.respond(first)
    turns = [message("assistant", reply), message("user", "And the next one?")]
    second, reused, _ = t.respond(first + [turns[0], notice, turns[1]])
    assert reused >= before - 32, f"the second turn reused {reused} of {before} tokens"
    third, reused, _ = t.respond([rules, notice, first[1]] + turns)
    line, = t.lines(1)
    # The first message goes on with the notice where it ended before.
    check(line, "WARN", "prompt_changed", second, third, reused, (t.count(f"<|im_start|>system\n{t.id}. Be brief"), 0, "system"))


@pytest.mark.slow
def test_an_evicted_conversation_is_named_on_the_chat_route(server, server_log):
    """The text is the same and no session holds it any more. The long text is in the third message: the prefix store
    may keep the first two."""
    t = Thread(server, server_log, "evicted")
    messages = [{"role": "system", "content": f"{t.id}. Be brief."}, {"role": "user", "content": "Ready?"},
                {"role": "assistant", "content": "Yes."}, {"role": "user", "content": code_text(90) + "How many functions?"}]
    before, _, reply = t.chat(messages)
    messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": "And the largest?"}]
    second, reused, reply = t.chat(messages)
    assert reused >= before - 32, f"the second turn reused {reused} of {before} tokens"
    evict(server)
    messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": "And the smallest?"}]
    third, reused, _ = t.chat(messages)
    line, = t.lines(1)
    check(line, "WARN", "evicted", second, third, reused)


@pytest.mark.slow
def test_a_compaction_is_information_only_when_it_costs_something(server, server_log):
    """A new context window is a new prompt by design: INFO for a long summary, nothing for one that is under 5 % of the
    prompt before it, and nothing for the turn that follows."""
    for case, summary, expected in (("compacted", code_text(40), 1), ("compacted-small", "Two files were read.", 0)):
        t = Thread(server, server_log, case)
        # Counted first: a request here could take the session the silent turn below resumes.
        system = "<|im_start|>system\n"
        first_word, second_turn = t.count(system), t.count(f"{system}{t.id}. Be brief.<|im_end|>\n<|im_start|>user\n")
        before, _, _ = t.respond([message("developer", f"{t.id}. Be brief."), message("user", code_text(90) + "How many functions?")])
        items = [message("developer", f"{t.id}. Be brief."), message("user", "Summary: " + summary)]
        now, reused, reply = t.respond(items, window=1)
        if expected:
            check(t.lines(1)[0], "INFO", "compacted", before, now, reused, (second_turn, 1, "user"))
        items += [message("assistant", reply), message("user", code_text(60))]
        now, _, reply = t.respond(items, window=1)
        # The line every case ends with: the first turn is another one.
        changed = [message("developer", f"Changed. {t.id}."), *items[1:]]
        third, reused, _ = t.respond(changed, window=1)
        check(t.lines(expected + 1)[-1], "WARN", "prompt_changed", now, third, reused, (first_word, 0, "system"))


@pytest.mark.slow
def test_a_short_prompt_is_silent_on_the_completions_route(server, server_log):
    """A request computes no more than its own tokens, so a short one after a long one loses nothing worth a line."""
    t = Thread(server, server_log, "short")
    text = code_text(90)
    t.complete(f"#\n{t.id} one\n{text}")
    short, _, _ = t.complete("One two three.")
    assert short <= 32, f"the short prompt has {short} tokens"
    before, _, _ = t.complete(f"#\n{t.id} two\n{text}")
    now, reused, _ = t.complete(f"#\nChanged {t.id}\n{text}")
    line, = t.lines(1)
    check(line, "WARN", "prompt_changed", before, now, reused, (t.count("#\n"), 0, "other"))


@pytest.mark.slow
def test_a_share_scope_has_its_own_conversations(server, server_log):
    """Two clients (X-Ragon-Share-Scope) that name their threads alike: the first request of one is no edit of the other's
    prompt and does not replace it, so each one's own edit is measured against its own prompt."""
    for path in ROUTES:
        t = Thread(server, server_log, "scope")
        at = t.at(path)
        one, two = ({"X-Ragon-Share-Scope": f"{t.id}-{client}"} for client in ("one", "two"))
        before_one, _, _ = t.ask(path, "One client.", code_text(90), one)
        before_two, _, _ = t.ask(path, "Two clients.", code_text(70), two)
        assert before_one != before_two
        for n, (start, scope, before, text) in enumerate((("Changed.", one, before_one, code_text(90)),
                                                          ("Edited.", two, before_two, code_text(70))), 1):
            now, reused, _ = t.ask(path, start, text, scope)
            check(t.lines(n)[-1], "WARN", "prompt_changed", before, now, reused, at)


@pytest.mark.slow
def test_a_thread_named_only_by_its_header_is_a_conversation(server, server_log):
    """The gate in front of the server takes prompt_cache_key out of the body: the thread-id header is what is left."""
    for path in ROUTES:
        t = Thread(server, server_log, "header", in_body=False)
        at, headers = t.at(path), {"thread-id": t.id}
        before, _, _ = t.ask(path, "One.", code_text(90), headers)
        now, reused, _ = t.ask(path, "Changed.", code_text(90), headers)
        line, = t.lines(1)
        check(line, "WARN", "prompt_changed", before, now, reused, at)


@pytest.mark.slow
def test_the_bodys_key_goes_before_the_threads_header(server, server_log):
    """Requests of one prompt_cache_key are one conversation whatever thread their headers name."""
    for path in ROUTES:
        t = Thread(server, server_log, "key", in_body=False)
        at = t.at(path)
        before, _, _ = t.ask(path, "One.", code_text(90), {"thread-id": "first"}, prompt_cache_key=t.id)
        now, reused, _ = t.ask(path, "Changed.", code_text(90), {"thread-id": "second"}, prompt_cache_key=t.id)
        line, = t.lines(1)
        check(line, "WARN", "prompt_changed", before, now, reused, at)
