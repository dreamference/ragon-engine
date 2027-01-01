"""Start a real ragon-serve on a generated checkpoint (tiny_checkpoint.py) for the tiny_*.py tests."""

import http.client
import json
import os
import re
import secrets
import socket
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

from conftest import Server

# A variable of the caller's shell must not change what a test starts; a test passes what it needs in `env`.
CLEAN_ENV = {name: value for name, value in os.environ.items()
             if not name.startswith("RAGON_") or name == "RAGON_SERVE_BIN"}

# The port of a start that is refused for another reason, before it takes any port. 0 would be refused itself.
UNTAKEN_PORT = "1"


def server_argv(directory: Path, *flags: str, metal: bool = False) -> list[str]:
    """RAGON_SERVE_BIN names the built server; a missing one is an error, never a skip."""
    return [str(Path(os.environ["RAGON_SERVE_BIN"]).resolve(strict=True)),
            "--model", str(directory), "--host", "127.0.0.1", *([] if metal else ["--vision", "off"]), *flags]


def is_up(client) -> bool:
    """Whether the server started as `client.model` answers. Another process on its port does not count."""
    try:
        with urllib.request.urlopen(client.url + "/health", timeout=5) as reply:
            if reply.status != 200:
                return False
        with urllib.request.urlopen(client.url + "/v1/models", timeout=5) as reply:
            models = [(row["id"], row["owned_by"]) for row in json.load(reply)["data"]]
            return reply.status == 200 and (client.model, "ragon-engine") in models
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return False


def has_started(client, seconds=45) -> bool:
    """Waits until the server answers. False: it stopped because its port was taken. Any other end fails."""
    deadline = time.monotonic() + seconds
    while client.proc.poll() is None and time.monotonic() < deadline:
        if is_up(client):
            return True
        time.sleep(0.1)
    code, log = client.proc.poll(), client.log()
    if code == 2 and f"ragon-serve: cannot listen on 127.0.0.1 port {client.url.rpartition(':')[2]}: " in log:
        return False
    pytest.fail(f"server failed to start (exit {code})\n{log[-4000:]}")


@contextmanager
def running_server(directory: Path, *flags: str, env: dict[str, str] | None = None, metal: bool = False,
                   start_seconds: int = 45):
    """Yields a client of a server on `directory`, which is stopped at the end: `client.proc` is its process and
    `client.log()` its output so far. The server sees the RAGON_ variables in `env` and none of the caller's.
    Another process can take the free port before the server binds it: then a new server gets another port."""
    for _ in range(5):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        client = Server(f"http://127.0.0.1:{port}")
        client.model = f"tiny-{secrets.token_hex(4)}"
        log = directory / f"server-{port}.log"
        client.log = log.read_text
        with log.open("w") as output:
            client.proc = subprocess.Popen(
                server_argv(directory, "--served-model-name", client.model, "--port", str(port), *flags, metal=metal),
                stdout=output, stderr=subprocess.STDOUT, env={**CLEAN_ENV, **(env or {})})
        try:
            if has_started(client, start_seconds):
                yield client
                return
        finally:
            try:
                client.proc.terminate()
                client.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            finally:  # a test's own deadline can end the wait too; for a stopped server this does nothing
                client.proc.kill()
                client.proc.wait()
    pytest.fail("the server's port was taken at each of five starts")


def first_data(stream, seconds=30):
    """Reads up to the stream's first data event. A server that is slow to start may send keep-alives before it."""
    deadline = time.monotonic() + seconds
    while not (line := stream.readline()).startswith(b"data: "):
        assert line and time.monotonic() < deadline, f"the stream has no data event: {line!r}"


def samples(client) -> list:
    """Each sample of /metrics as (name, labels, value). One without labels fails: bench/replay/replay.py skips it."""
    out = []
    for line in client.get("/metrics").splitlines():
        if not line.startswith("#"):
            sample = re.fullmatch(r'([\w:]+)\{(\w+="[^"]*"(?:,\w+="[^"]*")*)\} (\S+)', line)
            assert sample, line
            labels = dict(re.findall(r'(\w+)="([^"]*)"', sample[2]))
            assert labels["model_name"] == client.model, line
            out.append((sample[1], labels, float(sample[3])))
    return out
