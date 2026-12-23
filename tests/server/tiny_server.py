"""Start a real ragon-serve on a generated checkpoint (tiny_checkpoint.py) for the tiny_*.py tests."""

import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

from conftest import Server

# A variable of the caller's shell must not change what a test starts; a test passes what it needs in `env`.
CLEAN_ENV = {name: value for name, value in os.environ.items()
             if not name.startswith("RAGON_") or name == "RAGON_SERVE_BIN"}


def server_argv(directory: Path, *flags: str) -> list[str]:
    """RAGON_SERVE_BIN names the built server; a missing one is an error, never a skip."""
    return [str(Path(os.environ["RAGON_SERVE_BIN"]).resolve(strict=True)),
            "--model", str(directory), "--host", "127.0.0.1", "--vision", "off", *flags]


@contextmanager
def running_server(directory: Path, *flags: str, env: dict[str, str] | None = None):
    """Yields a client of a server that answers /health and names this start's own model."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    model = f"tiny-{port}"
    log = directory / f"server-{port}.log"
    argv = server_argv(directory, "--served-model-name", model, "--port", str(port), *flags)
    with log.open("w") as output:
        proc = subprocess.Popen(argv, stdout=output, stderr=subprocess.STDOUT, env={**CLEAN_ENV, **(env or {})})
        try:
            deadline = time.monotonic() + 45
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.1)
            else:
                pytest.fail(f"server failed to start (exit {proc.poll()})\n{log.read_text()[-4000:]}")
            client = Server(url)
            status, models = client.request("/v1/models")
            assert status == 200
            assert any(row["id"] == model and row["owned_by"] == "ragon-engine" for row in models["data"])
            client.model = model
            client.proc = proc
            yield client
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
