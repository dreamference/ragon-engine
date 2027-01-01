"""The host memory gate of a real server: a start that cannot keep its reserve is refused, and a running server answers
503 with Retry-After while host memory is below the admission reserve, then serves again. The memory is real: the test
holds a ballast and lets it go. Run explicitly with RAGON_SERVE_BIN."""

import json
import mmap
import subprocess
import time
import urllib.error
import urllib.request

import pytest

from tiny_checkpoint import write_checkpoint
from tiny_server import CLEAN_ENV, UNTAKEN_PORT, running_server, server_argv

# The reserve lies MARGIN_MB above what is available beside the ballast, so the start itself (about 0.5 GB on GB10) only
# deepens the shortage; letting go of the ballast leaves BALLAST_MB - MARGIN_MB for the start and other processes.
BALLAST_MB, MARGIN_MB = 6144, 2048
KEEP_FREE_MB = 10240  # the ballast never takes the host below this: other servers refuse requests at 8,192 MB
STEP_MB, STEPS = 256, 128  # a top-up reads the memory again after each step, and gives up after the last
CHAT = {"messages": [{"role": "user", "content": "Reply."}], "max_tokens": 8, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}}
ROUTES = [("/v1/chat/completions", CHAT), ("/v1/chat/completions", {**CHAT, "stream": True}),
          ("/v1/completions", {"prompt": "Reply.", "max_tokens": 8}),
          ("/v1/responses", {"input": "Reply.", "max_output_tokens": 8}),
          ("/v1/responses", {"input": "Reply.", "max_output_tokens": 8, "stream": True})]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-memory-gate")
    write_checkpoint(path)
    return path


def available_mb():
    with open("/proc/meminfo") as lines:
        return next(int(line.split()[1]) // 1024 for line in lines if line.startswith("MemAvailable:"))


def refusals(server):
    status, text = server.request("/metrics")
    assert status == 200
    return next(float(line.split()[-1]) for line in text.splitlines()
                if line.startswith("ragon:memory_refusals_total"))


def post(server, path, body):
    """(status, headers, parsed body) of a request the gate may refuse."""
    request = urllib.request.Request(server.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read()


def take(mb):
    """A mapping of `mb` MB that is in host memory."""
    ballast = mmap.mmap(-1, mb << 20)
    for offset in range(0, len(ballast), mmap.PAGESIZE):
        ballast[offset] = 1
    return ballast


def lost(readings, reserve):
    """The fixture failed and not the server: no AssertionError, which stands for a gate that does not work."""
    pytest.fail(f"memory pressure lost: {readings}, not below the reserve of {reserve} MB: another process let memory go, "
                "this says nothing about the server")


def press(ballast, reserve):
    """Adds ballast until MARGIN_MB below `reserve`, or KEEP_FREE_MB if that is more, is available. Returns the last
    reading, which is below `reserve`."""
    target = max(KEEP_FREE_MB, reserve - MARGIN_MB)
    for _ in range(STEPS):
        if (spare := available_mb() - target) <= 0:
            break
        ballast.append(take(min(spare, STEP_MB)))
    if (available := available_mb()) >= reserve:
        lost(f"{available} MB available beside a ballast that keeps {KEEP_FREE_MB} MB free", reserve)
    return available


def test_start_refused(checkpoint):
    argv = server_argv(checkpoint, "--port", UNTAKEN_PORT, "--sessions", "1", "--max-context", "256", "--no-kv-pages",
                       "--prefix-kv-mb", "0", "--host-reserve-mb", str(available_mb() + 1024))
    result = subprocess.run(argv, env=CLEAN_ENV, capture_output=True, text=True, timeout=45)
    assert result.returncode == 3, result.stderr[-2000:]
    assert "refused to start" in result.stderr and "loading" not in result.stderr, result.stderr[-2000:]


def test_requests_refused_then_served(checkpoint):
    before = available_mb()
    assert before >= BALLAST_MB + KEEP_FREE_MB, f"{before} MB available: too little to hold the ballast safely"
    ballast = [take(BALLAST_MB)]
    try:
        reserve = available_mb() + MARGIN_MB
        with running_server(checkpoint, "--sessions", "1", "--max-context", "256", "--no-kv-pages", "--prefix-kv-mb", "0",
                            "--host-reserve-mb", "0", "--admit-reserve-mb", str(reserve)) as server:
            for refused, (path, body) in enumerate(ROUTES, start=1):
                # Another process may have let memory go (#2595): the ballast takes it before the request.
                pressed = press(ballast, reserve)
                status, headers, raw = post(server, path, body)
                # It may also do so after that reading, and the server, which reads for itself, is then right to answer.
                if status == 200 and (available := available_mb()) >= reserve:
                    lost(f"{pressed} MB available before the request and {available} MB after its answer 200", reserve)
                assert status == 503, (path, status, raw[:500])
                assert int(headers["Retry-After"]) > 0
                error = json.loads(raw)["error"]
                assert error["code"] == "host_memory_low" and f"below the {reserve} MB" in error["message"], error
                assert refusals(server) == refused
            assert server.request("/health")[0] == 200
            assert server.post("/tokenize", CHAT)["count"] > 0  # counting takes no session
            assert refusals(server) == len(ROUTES)

            for held in ballast:
                held.close()
            deadline = time.monotonic() + 20
            while available_mb() < reserve and time.monotonic() < deadline:
                time.sleep(0.2)
            assert available_mb() >= reserve, "the freed ballast did not come back"
            for path, body in ROUTES:
                status, _, raw = post(server, path, body)
                assert status == 200, (path, status, raw[:500])
            choice, = server.post("/v1/chat/completions", CHAT)["choices"]
            assert choice["message"]["content"] == "OK"
            assert refusals(server) == len(ROUTES)
    finally:
        for held in ballast:
            held.close()
