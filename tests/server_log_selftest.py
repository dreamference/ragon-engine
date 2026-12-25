#!/usr/bin/env python3
"""tests/server/test_cache_break.py against a stand-in for ragon-serve, without a GPU or a model: every case passes when
the log is right, and the named cases fail when the server says nothing, says something for every request, counts what a
short prompt cannot have read, reports a count or a position that is wrong (far off, or by one step), does not know the
conversation on the chat and completions routes, does not read the share scope's or the thread's header, takes the header
before the body's key, or logs prompt text."""
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "server"))
sys.dont_write_bytecode = True

import test_cache_break as live  # noqa: E402

CASES = {name: f for name, f in vars(live).items() if name.startswith("test_") and callable(f)}
ALIGN = 32


class StandIn:
    """Two sessions, a prompt per session, one token a word; the log line as API §4 defines it, unless `fault` says how
    it goes wrong."""

    def __init__(self, log, fault):
        self.log, self.fault = log, fault
        self.sessions, self.seen = [], {}

    def request(self, path):
        assert path == "/metrics"
        return 200, "ragon:sessions{} 2\n"

    def render(self, path, body):
        if path == "/v1/completions":
            return body["prompt"]
        turns = []
        for m in body["input"] if path == "/v1/responses" else body["messages"]:
            text = m["content"] if isinstance(m["content"], str) else "".join(p["text"] for p in m["content"])
            role = m["role"].replace("developer", "system")
            if role == "system" and len(turns) == 1 and turns[0][0] == "system":
                turns[0] = (role, turns[0][1] + "\n\n" + text)
            elif role == "system" and turns:
                turns.append(("user", f"<system-reminder>\n{text}\n</system-reminder>"))
            else:
                turns.append((role, text))
        return "".join(f"<|im_start|>{r}\n{t}<|im_end|>\n" for r, t in turns) + "<|im_start|>assistant\n"

    def post(self, path, body, headers=None):
        prompt = re.findall(r"<\|im_end\|>|\w+|\W", self.render(path, body))
        saved = [len(p) // ALIGN * ALIGN for p in self.sessions]
        reused, slot = max(((n, i) for i, (n, p) in enumerate(zip(saved, self.sessions)) if n < len(prompt) and p[:n] == prompt[:n]),
                           default=(0, None))
        self.note(path, body, headers or {}, prompt, reused)
        if slot is not None and reused:
            self.sessions.pop(slot)
        self.sessions = [*self.sessions, prompt][-2:]
        if path == "/v1/responses":
            return {"output": [{"type": "message", "content": [{"text": "ok"}]}],
                    "usage": {"input_tokens": len(prompt), "input_tokens_details": {"cached_tokens": reused}}}
        choice = {"message": {"content": "ok"}} if path == "/v1/chat/completions" else {"text": "ok"}
        return {"choices": [choice], "usage": {"prompt_tokens": len(prompt), "prompt_tokens_details": {"cached_tokens": reused}}}

    def note(self, path, body, headers, prompt, reused):
        flat = body.get("client_metadata")
        if not flat or self.fault == "silent" or (self.fault == "responses only" and path != "/v1/responses"):
            return
        meta = json.loads(flat["x-codex-turn-metadata"])
        header = None if self.fault == "no thread header" else headers.get("thread-id")
        names = [meta.get("thread_id"), body.get("prompt_cache_key"), header]
        if self.fault == "header before key":
            names[1:] = names[:0:-1]
        thread, window = next(filter(None, names), None), meta.get("window_id")
        if thread is None:
            return
        key = (None if self.fault == "no share scope" else headers.get("X-Ragon-Share-Scope"), thread)
        before, before_window = self.seen.get(key, (None, None))
        self.seen[key] = (prompt, window)
        if before is None:
            return
        saved = len(before) // ALIGN * ALIGN
        end = saved if self.fault == "overcount" else min(saved, (len(prompt) - 1) // ALIGN * ALIGN)
        again = max(0, end - reused)
        if again <= 2000 and again <= 0.05 * len(before) and self.fault != "every request":
            return
        same = next((i for i, (a, b) in enumerate(zip(before, prompt)) if a != b), min(len(before), len(prompt)))
        compacted = window != before_window
        reason = "compacted" if compacted else "prompt_changed" if same < end else "evicted"
        again = {"count under the thresholds": 1, "count one state short": again - ALIGN}.get(self.fault, again)
        line = (f"{'INFO' if compacted else 'WARN'} prompt cache: reason={reason} conversation={thread} surface={flat['ragon_surface']}"
                f" previous={len(before)} read_again={again} share={100 * again / len(before):.1f}%")
        if same < min(len(before), len(prompt)):
            starts = [0] + [i + 1 for i in range(same) if prompt[i] == "<|im_end|>"]
            head = "".join(prompt[starts[-1]:starts[-1] + 12]).lstrip("\n")
            role = next((r for r in ("system", "user", "assistant") if head.startswith(f"<|im_start|>{r}\n")), "other")
            shown = {"position past the prompt": 99999999, "position one off": same + 1}.get(self.fault, same)
            line += f" differs_at={shown} turn={len(starts) - 1} role={role}"
        if self.fault == "text":
            line += " text=" + "".join(prompt[same:same + 3])
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def failing(fault):
    """The cases that fail against a server with this fault."""
    out = set()
    for name, case in CASES.items():
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "serve.log")
            open(log, "w").close()
            try:
                case(StandIn(log, fault), log)
            except AssertionError as e:
                out.add(name)
                print(f"  {fault or 'right log'}: {name}: {str(e).splitlines()[0][:150]}")
    return out


def main():
    live.WAIT = 0  # the stand-in has written its line when it answers
    notice, evicted, compaction, short = ("test_an_added_notice_is_silent_and_a_moved_one_is_named",
                                          "test_an_evicted_conversation_is_named_on_the_chat_route",
                                          "test_a_compaction_is_information_only_when_it_costs_something",
                                          "test_a_short_prompt_is_silent_on_the_completions_route")
    scope, thread, key = headers = ("test_a_share_scope_has_its_own_conversations",
                                    "test_a_thread_named_only_by_its_header_is_a_conversation",
                                    "test_the_bodys_key_goes_before_the_threads_header")
    assert set(CASES) == {notice, evicted, compaction, short, *headers}, CASES
    for fault, expected in ((None, set()), ("silent", set(CASES)), ("every request", {notice, evicted, compaction, short}),
                            ("text", set(CASES)), ("overcount", {notice, compaction, short}),
                            ("responses only", {evicted, short, *headers}),
                            ("count under the thresholds", set(CASES)), ("count one state short", set(CASES)),
                            ("position past the prompt", set(CASES) - {evicted}),
                            ("position one off", set(CASES) - {evicted}),
                            ("no share scope", {scope}), ("no thread header", {thread}), ("header before key", {key})):
        got = failing(fault)
        assert got == expected, f"{fault}: {sorted(got)} fail, not {sorted(expected)}"
    print("server log selftest: ok")


if __name__ == "__main__":
    main()
