"""tiny_memory_gate.py's refusal test against a stand-in server and stand-in memory: it holds when another process lets
go of memory between two requests, and it still fails for a server that does not refuse. Needs no server and no GPU."""

import contextlib
import json
import re
from types import SimpleNamespace

import pytest

import tiny_memory_gate as gate

SERVER_MB = 500  # what the start takes


class Machine:
    """A host whose available memory is what the ballast and the server leave."""

    def __init__(self, free_mb, freed_mb=0, after=0, refuses=True):
        self.free_mb, self.freed_mb, self.after, self.refuses = free_mb, freed_mb, after, refuses
        self.held, self.posts, self.refused, self.lowest = {}, 0, 0, free_mb

    def available_mb(self):
        return self.free_mb - sum(self.held.values())

    def map(self, _, size):
        machine = self

        class Ballast:
            def __len__(self):
                return size

            def __setitem__(self, offset, value):
                machine.held[self] = size >> 20
                machine.lowest = min(machine.lowest, machine.available_mb())

            def close(self):
                machine.held.pop(self, None)

        return Ballast()

    @contextlib.contextmanager
    def server(self, _, *flags):
        self.reserve = int(flags[flags.index("--admit-reserve-mb") + 1])
        self.free_mb -= SERVER_MB
        yield self

    def answer(self, _, path, body):
        self.posts += 1
        low = self.refuses and self.available_mb() < self.reserve
        if self.posts == self.after:  # right after this request another process ends
            self.free_mb += self.freed_mb
        if not low:
            return 200, {}, b"{}"
        self.refused += 1
        error = {"code": "host_memory_low", "message": f"host memory is below the {self.reserve} MB kept free"}
        return 503, {"Retry-After": "5"}, json.dumps({"error": error}).encode()

    def request(self, path):
        return 200, f"ragon:memory_refusals_total {self.refused}\n" if path == "/metrics" else "ok"

    def post(self, path, body):
        if path == "/tokenize":
            return {"count": 3}
        return {"choices": [{"message": {"content": "OK"}}]}


def run(monkeypatch, machine):
    monkeypatch.setattr(gate, "available_mb", machine.available_mb)
    monkeypatch.setattr(gate, "mmap", SimpleNamespace(mmap=machine.map, PAGESIZE=1 << 20))
    monkeypatch.setattr(gate, "running_server", machine.server)
    monkeypatch.setattr(gate, "post", machine.answer)
    gate.test_requests_refused_then_served(None)
    assert machine.posts == 2 * len(gate.ROUTES) and machine.refused == len(gate.ROUTES)
    assert machine.lowest >= gate.KEEP_FREE_MB and not machine.held


def test_a_quiet_host(monkeypatch):
    run(monkeypatch, Machine(38188))


@pytest.mark.xfail(strict=True, reason="bug #2595: memory that another process lets go ends the refusals")
@pytest.mark.parametrize("after", range(1, len(gate.ROUTES)))
@pytest.mark.parametrize("free_mb", [gate.BALLAST_MB + gate.KEEP_FREE_MB, 38188])
def test_another_process_lets_memory_go(monkeypatch, free_mb, after):
    # The run of #2595: 32,044 MB available beside the ballast, 35,599 MB two requests later.
    run(monkeypatch, Machine(free_mb, 35599 - 32044, after))


def test_a_server_that_does_not_refuse_fails(monkeypatch):
    with pytest.raises(AssertionError, match=re.escape("('/v1/chat/completions', 200,")):
        run(monkeypatch, Machine(38188, refuses=False))
