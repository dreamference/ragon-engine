"""Start the ragon-serve that RAGON_SERVE_BIN names on a generated checkpoint."""

import contextlib
import os
import socket
import subprocess
import time
import urllib.error
from pathlib import Path

import pytest

from conftest import Server
from tiny_server import CLEAN_ENV


@contextlib.contextmanager
def serve(checkpoint: Path, *flags, env: dict[str, str] | None = None):
    """A client of a server on `checkpoint`, which is stopped at the end; `client.log()` is its output so far.
    The server sees the RAGON_ variables in `env` and none of the caller's."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    client = Server(f"http://127.0.0.1:{port}")
    client.model = f"tiny-{port}"
    log = checkpoint / f"server-{port}.log"
    client.log = log.read_text
    argv = [Path(os.environ["RAGON_SERVE_BIN"]).resolve(strict=True), "--model", checkpoint, "--served-model-name",
            client.model, "--host", "127.0.0.1", "--port", port, "--vision", "off", *flags]
    with log.open("w") as output:
        proc = subprocess.Popen([str(arg) for arg in argv], stdout=output, stderr=subprocess.STDOUT,
                                env={**CLEAN_ENV, **(env or {})})
    try:
        deadline = time.monotonic() + 45
        while True:
            with contextlib.suppress(OSError, urllib.error.URLError):
                if client.request("/health")[0] == 200:
                    break
            if proc.poll() is not None or time.monotonic() > deadline:
                pytest.fail(f"server failed to start (exit {proc.poll()})\n{log.read_text()[-4000:]}")
            time.sleep(0.1)
        models = client.request("/v1/models")[1]
        assert [(row["id"], row["owned_by"]) for row in models["data"]] == [(client.model, "ragon-engine")]
        yield client
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def complete(client, prompt, tokens: int):
    """The greedy completion of `prompt` as (text, finish reason, generated tokens)."""
    result = client.post("/v1/completions",
                         {"model": client.model, "prompt": prompt, "max_tokens": tokens, "temperature": 0,
                          "repetition_detection": False})
    choice, = result["choices"]
    return choice["text"], choice["finish_reason"], result["usage"]["completion_tokens"]
