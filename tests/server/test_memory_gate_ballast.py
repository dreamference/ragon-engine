"""tiny_memory_gate.py's refusal test against a stand-in server and stand-in memory: it holds when another process lets
go of memory between two requests, never takes the host below its floor, says so when it lost the memory pressure, and
still fails for a server that does not refuse. Needs no server and no GPU."""

import contextlib
import json
import re
from types import SimpleNamespace

import pytest

import tiny_memory_gate as gate

SERVER_MB = 500  # what the start takes


class Machine:
    """A host whose available memory is what the ballast and the server leave. Another process lets `freed_mb` go right
    after request `after` is decided or right before request `before` is. It takes `taken_mb` when the first ballast is in
    memory, and lets `freed_by_take[n]` go while the n-th ballast after the start is being touched (the last one repeats)."""

    def __init__(self, free_mb, freed_mb=0, after=0, before=0, taken_mb=0, freed_by_take=(0,), refuses=True):
        self.free_mb, self.freed_mb, self.after, self.before, self.refuses = free_mb, freed_mb, after, before, refuses
        self.taken_mb, self.freed_by_take = taken_mb, list(freed_by_take)
        self.held, self.posts, self.refused, self.lowest, self.started = {}, 0, 0, free_mb, False

    def available_mb(self):
        return self.free_mb - sum(self.held.values())

    def map(self, _, size):
        machine = self

        class Ballast:
            def __len__(self):
                return size

            def __setitem__(self, offset, value):
                machine.held[self] = (offset >> 20) + 1
                machine.lowest = min(machine.lowest, machine.available_mb())
                if machine.held[self] == size >> 20:
                    machine.touched()

            def close(self):
                machine.held.pop(self, None)

        return Ballast()

    def touched(self):
        """The last page of a ballast is in memory."""
        if self.started:
            self.free_mb += self.freed_by_take.pop(0) if len(self.freed_by_take) > 1 else self.freed_by_take[0]
        else:
            self.free_mb -= self.taken_mb

    @contextlib.contextmanager
    def server(self, _, *flags):
        self.reserve = int(flags[flags.index("--admit-reserve-mb") + 1])
        self.free_mb -= SERVER_MB
        self.started = True
        yield self

    def answer(self, _, path, body):
        self.posts += 1
        if self.posts == self.before:  # after the fixture's last reading, before the server's own
            self.free_mb += self.freed_mb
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


def play(monkeypatch, machine):
    monkeypatch.setattr(gate, "available_mb", machine.available_mb)
    monkeypatch.setattr(gate, "mmap", SimpleNamespace(mmap=machine.map, PAGESIZE=1 << 20))
    monkeypatch.setattr(gate, "running_server", machine.server)
    monkeypatch.setattr(gate, "post", machine.answer)
    try:
        gate.test_requests_refused_then_served(None)
    finally:
        assert not machine.held
    assert machine.posts == 2 * len(gate.ROUTES) and machine.refused == len(gate.ROUTES)


def run(monkeypatch, machine):
    play(monkeypatch, machine)
    assert machine.lowest >= gate.KEEP_FREE_MB


def loses_pressure(monkeypatch, machine, message):
    """The fixture reports itself, and not the server: pytest's own failure is no AssertionError."""
    with pytest.raises(pytest.fail.Exception, match=message):
        play(monkeypatch, machine)
    assert machine.lowest >= gate.KEEP_FREE_MB


def test_a_quiet_host(monkeypatch):
    run(monkeypatch, Machine(38188))


@pytest.mark.parametrize("after", range(1, len(gate.ROUTES)))
@pytest.mark.parametrize("free_mb", [gate.BALLAST_MB + gate.KEEP_FREE_MB, 38188])
def test_another_process_lets_memory_go(monkeypatch, free_mb, after):
    # The run of #2595: 32,044 MB available beside the ballast, 35,599 MB two requests later.
    run(monkeypatch, Machine(free_mb, 35599 - 32044, after))


def test_the_ballast_keeps_the_floor_when_the_reserve_was_read_low(monkeypatch):
    # 500 MB go between the ballast and the reading that sets the reserve, and come back with more after a request.
    run(monkeypatch, Machine(gate.BALLAST_MB + gate.KEEP_FREE_MB, 35599 - 32044, after=1, taken_mb=500))


def test_a_reserve_at_or_below_the_floor_cannot_be_held(monkeypatch):
    machine = Machine(gate.BALLAST_MB + gate.KEEP_FREE_MB, 35599 - 32044, after=1, taken_mb=gate.MARGIN_MB + 400)
    loses_pressure(monkeypatch, machine, f"memory pressure lost: 10240 MB .* reserve of {10240 - 400} MB")


def test_memory_let_go_while_the_ballast_is_taken(monkeypatch):
    run(monkeypatch, Machine(38188, 35599 - 32044, after=1, freed_by_take=(gate.MARGIN_MB + 1000, 0)))


def test_memory_let_go_faster_than_the_ballast_takes_it(monkeypatch):
    machine = Machine(38188, 35599 - 32044, after=1, freed_by_take=(4096,))
    loses_pressure(monkeypatch, machine, r"memory pressure lost: \d+ MB .* reserve of 34092 MB")
    assert machine.posts == 1  # no request is sent without the pressure


@pytest.mark.parametrize("before", range(1, len(gate.ROUTES) + 1))
def test_memory_let_go_before_the_server_reads_it(monkeypatch, before):
    machine = Machine(38188, 35599 - 32044, before=before)
    readings = f"{38188 - gate.BALLAST_MB - SERVER_MB} MB .* {35599 - SERVER_MB} MB .* reserve of 34092 MB"
    loses_pressure(monkeypatch, machine, f"memory pressure lost: {readings}")
    assert machine.posts == before


def test_a_server_that_does_not_refuse_fails(monkeypatch):
    with pytest.raises(AssertionError, match=re.escape("('/v1/chat/completions', 200,")):
        run(monkeypatch, Machine(38188, refuses=False))
