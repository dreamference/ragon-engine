#!/usr/bin/env python3
"""Exercise the Metal HTTP server with a generated tokenizer and its stand-in model."""
import json
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from metal_admit_reserve_test import clean_env, request, wait_ready
from metal_request_span_test import (
    COMPLETIONS,
    SLOW,
    completion,
    free_port,
    run,
    status,
    write_checkpoint,
)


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


def resident_prompts(root):
    prompts = [c * 3000 for c in "abcd"]
    with run(root, "--sessions", "4", "--max-context", "4096") as server:
        for prompt in prompts:
            usage = reply(server, prompt)["usage"]
            assert usage["prompt_tokens_details"]["cached_tokens"] == 0, usage
        hits = [reply(server, prompt)["usage"]["prompt_tokens_details"]["cached_tokens"]
                for prompt in reversed(prompts)]
        assert hits == [3000] * 4, hits


def leave_during_forward(server, prompt):
    with server.open(COMPLETIONS, completion(prompt, stream=True)):
        end = time.monotonic() + 5
        while "stand-in: slow forward" not in server.log.read_text():
            assert time.monotonic() < end, "the next turn never started"
            time.sleep(0.01)


def abandoned_turn_keeps_the_conversation(root):
    turn = "p" * 2000
    left = turn + SLOW + "a" * 1000
    with run(root, "--chunk", "256", "--max-context", "4096") as server:
        reply(server, turn, max_tokens=1)
        leave_during_forward(server, left)
        usage = reply(server, left + "again")["usage"]
        assert usage["prompt_tokens_details"]["cached_tokens"] == len(turn) + 256, usage


def abandoned_cold_read(root):
    left = SLOW + "a" * 1000
    with run(root, "--chunk", "256", "--max-context", "4096") as server:
        leave_during_forward(server, left)
        usage = reply(server, left + "again")["usage"]
        assert usage["prompt_tokens_details"]["cached_tokens"] == 256, usage


def abandoned_turn_on_drive(root):
    turn = "p" * 2000
    left = turn + SLOW + "a" * 1000
    with run(root, "--chunk", "256", "--max-context", "4096", "--reopen", root / "store") as server:
        reply(server, turn, max_tokens=1)
        leave_during_forward(server, left)
        # Evict before retrying. Only the earlier whole prompt has a snapshot with logits.
        reply(server, "unrelated")
        usage = reply(server, left + "again")["usage"]
        assert usage["prompt_tokens_details"]["cached_tokens"] == len(turn), usage
        assert "2000 tokens read from the drive" in server.log.read_text()


def earlier_prompt_keeps_the_longer_turn(root):
    """The first prompt of a longer conversation, sent again with every slot full, leaves that conversation whole."""
    with run(root, "--sessions", "2", "--max-context", "8192") as server:
        longer = "a" * 3000 + "OK" + "z" * 3000
        for prompt in ("b" * 3000, "a" * 3000, longer, "a" * 3000):
            reply(server, prompt)
        usage = reply(server, longer + "next")["usage"]
        assert usage["prompt_tokens_details"]["cached_tokens"] >= 6000, usage


def earlier_prompt_keeps_the_stopped_turn(root):
    turn = "p" * 2000
    left = turn + SLOW + "a" * 1000
    with run(root, "--sessions", "2", "--chunk", "256", "--max-context", "4096") as server:
        reply(server, "unrelated")
        reply(server, turn, max_tokens=1)
        leave_during_forward(server, left)
        end = time.monotonic() + 5
        while not re.search(r"^sglang:num_running_reqs[^\n]* 0$", server.ask("/metrics", method="GET"), re.M):
            assert time.monotonic() < end, "stopped turn still running"
        # The stopped read has no snapshot at its last forward, but its live state goes past turn.
        reply(server, turn, max_tokens=1)
        usage = reply(server, left + "again")["usage"]
        assert usage["prompt_tokens_details"]["cached_tokens"] == len(turn) + 256, usage


def replay_beside_its_busy_slot(root):
    """With every slot full, a replay of the prompt that a slot is answering runs in the other one."""
    prompt = SLOW + "\x03"
    with run(root, "--sessions", "2") as server, ThreadPoolExecutor(1) as pool:
        reply(server, "k" * 100)
        reply(server, prompt, max_tokens=1)
        seen = server.log.read_text().count("stand-in: slow forward")
        first = pool.submit(reply, server, prompt, max_tokens=8)
        end = time.monotonic() + 5
        while server.log.read_text().count("stand-in: slow forward") == seen:
            assert time.monotonic() < end, "the first answer never started"
            time.sleep(0.01)
        assert reply(server, prompt, max_tokens=8)["choices"][0]["text"] == "OK123456"
        assert first.result()["choices"][0]["text"] == "OK123456"
        slots = re.findall(r"finish length \| slot (\d+)", server.log.read_text())[-2:]
        assert len(set(slots)) == 2, f"both answers ran in slot {slots}"


def equal_prompts_overlap(root):
    prompt = SLOW + "\x03"
    started = Event()

    def stream(server):
        output = ""
        with server.open(COMPLETIONS, completion(prompt, stream=True, max_tokens=8)) as sock, sock.makefile("rb") as lines:
            for line in lines:
                if line.strip() == b"data: [DONE]":
                    return output
                if line.startswith(b"data: {"):
                    for choice in json.loads(line[6:])["choices"]:
                        output += choice.get("text", "")
                    if output:
                        started.set()
        raise AssertionError("stream closed before its final event")

    with run(root, "--sessions", "2") as server, ThreadPoolExecutor(1) as pool:
        first = pool.submit(stream, server)
        assert started.wait(5), "first stream did not produce text"
        assert reply(server, prompt, max_tokens=1)["choices"][0]["text"] == "O"
        assert not first.done(), "second request waited for the whole first answer"
        assert first.result() == "OK123456"


def invalid_spec_blocks(root):
    for value in ("1", "-1", "16", "2x"):
        args = [sys.argv[1], "--model", str(root / "model"), "--port", str(free_port()),
                "--sessions", "1", "--host-reserve-mb", "0", "--max-context", "256", "--spec-block", value]
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            try:
                output, _ = proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                proc.terminate()
                output, _ = proc.communicate(timeout=5)
                raise AssertionError(f"server accepted --spec-block {value}: {output[-250:]}")
        assert proc.returncode == 2 and "--spec-block" in output and "listening on" not in output, output


def scheduler_metrics(root):
    def metrics(server):
        answer = server.ask("/metrics", method="GET")
        assert status(answer) == 200
        values = {line.split("{", 1)[0]: int(line.rsplit(" ", 1)[1])
                  for line in answer.splitlines() if line.startswith("sglang:")}
        return tuple(values["sglang:" + name] for name in
                     ("generation_tokens_total", "num_running_reqs", "num_queue_reqs", "max_total_num_tokens"))

    with run(root) as server, ThreadPoolExecutor(2) as pool:
        assert metrics(server) == (0, 0, 0, 256)
        first = pool.submit(reply, server, SLOW)
        end = time.monotonic() + 5
        while "stand-in: slow forward" not in server.log.read_text():
            assert time.monotonic() < end
            time.sleep(0.01)
        second = pool.submit(reply, server, "x", max_tokens=1)
        while True:
            _, active, queued, _ = metrics(server)
            if (active, queued) == (1, 1):
                break
            assert not second.done() and time.monotonic() < end, (active, queued)
        while metrics(server)[0] == 0:
            assert not first.done() and time.monotonic() < end, "no token progress during decode"
        assert first.result()["choices"][0]["text"] == "OK"
        assert second.result()["choices"][0]["text"] == "O"
        assert metrics(server) == (4, 0, 0, 256)  # O, K, EOS, then one length-limited token


def speculation_counters(root):
    def stats(server):
        answer = server.ask("/spec_stats", method="GET")
        assert status(answer) == 200, answer
        return json.loads(answer.split("\r\n\r\n", 1)[1])

    draft = root / "draft"
    (draft / "sparse-head").mkdir(parents=True)
    for flags in ([], ["--draft", str(draft), "--spec-block", "2"]):
        with run(root, *flags) as server:
            before = stats(server)
            assert before["steps"] == before["drafted"] == before["accepted"] == 0
            assert before["accept_histogram"] == [0] * 33
            assert reply(server, "\x03", max_tokens=8)["choices"][0]["text"] == "OK123456"
            after = stats(server)
            steps = 4 if flags else 0  # one anchor, then pairs of verified tokens
            assert (after["steps"], after["drafted"], after["accepted"]) == (steps, steps, steps), after
            assert sum(after["accept_histogram"]) == after["accept_histogram"][1] == steps
            assert after["ride_steps"] == after["batched_steps"] == after["lookup_accepted"] == 0
            assert after["plain_rows"] == {"sampling": 0, "fanout": 0, "guard_off": 0}
            assert all(after[k] >= 0 for k in ("draft_seconds", "verify_seconds", "commit_seconds"))
            assert after["shadow_steps"] == [0] * 5


def entry_mac_reserve(root):
    port = free_port()
    available = root / "available"
    available.write_text("22282")
    env = clean_env({"RAGON_STANDIN_HOST_MB": "22282 65536", "RAGON_STANDIN_AVAILABLE_MB": str(available),
                     "RAGON_METAL_SERVE_HOST_LOOP": "1"})
    log = root / "reserve.log"
    args = [sys.argv[1], "--model", str(root / "model"), "--port", str(port),
            "--max-context", "256", "--start-wait-seconds", "0"]
    with log.open("w") as out, subprocess.Popen(args, stdout=out, stderr=out, env=env) as proc:
        try:
            startup = wait_ready(proc, log)
            assert "kept free 16384 MB; requests refused below 16384 MB" in startup, startup
            code, _, info = request(port, "GET", "/model_info")
            assert code == 200 and json.loads(info)["sessions"] == 2, info
            for mb, expect in ((22282, 200), (16383, 503), (16384, 200)):
                available.write_text(str(mb))
                code, headers, body = request(port, "POST", COMPLETIONS, completion("x"))
                assert code == expect, (mb, code, body)
                if expect == 503:
                    assert int(headers["Retry-After"]) > 0 and json.loads(body)["error"]["code"] == "host_memory_low"
                print(f"64 GiB stand-in: {mb} MiB available, HTTP {code}")
        finally:
            proc.terminate()
            proc.wait(timeout=10)


CASES = [abandoned_prefill, abandoned_turn_keeps_the_conversation, abandoned_cold_read,
         abandoned_turn_on_drive, resident_prompts, earlier_prompt_keeps_the_stopped_turn,
         earlier_prompt_keeps_the_longer_turn, replay_beside_its_busy_slot, equal_prompts_overlap, invalid_spec_blocks,
         scheduler_metrics, speculation_counters, entry_mac_reserve]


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
