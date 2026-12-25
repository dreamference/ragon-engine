"""relay.py with nothing to change is a wire, and a changed answer waits for nothing but the event it changes. Needs no
server and no GPU: a socket of the test answers."""

import contextlib
import http.client
import io
import socket
import struct
from types import SimpleNamespace

import pytest

from relay import changed_answers, relay

BODY = b'{ "stream": true, "input": [] }\n'
REQUEST = b"POST /v1/responses HTTP/1.1\r\nhost: x\r\nX-Own:  kept \r\ncontent-length: %d\r\n\r\n%s" % (len(BODY), BODY)
HEAD = (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n")
FIRST = b'event: response.created\ndata: {"type":"response.created"}\n\n'
LAST = b'event: response.completed\ndata: {"type":"response.completed"}\n\n'
END = b"0\r\n\r\n"
WAIT = 5  # seconds for what a wire does at once


def chunk(data):
    return b"%x\r\n%s\r\n" % (len(data), data)


def read(sock, count):
    """The next `count` bytes; a relay that keeps them back runs into the timeout."""
    data = b""
    while len(data) < count:
        piece = sock.recv(count - len(data))
        assert piece, f"the connection ended after {data!r}"
        data += piece
    return data


@contextlib.contextmanager
def connected(relayed, **changes):
    """A client's socket, the server's end of that connection, and the requests the relay noted."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(WAIT)
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        way = relay(SimpleNamespace(url=url), **changes) if relayed else contextlib.nullcontext((url, []))
        with way as (address, requests):
            with socket.create_connection(("127.0.0.1", int(address.rpartition(":")[2])), WAIT) as client:
                with listener.accept()[0] as server:
                    server.settimeout(WAIT)
                    yield client, server, requests


@pytest.mark.parametrize("relayed", [False, True], ids=["direct", "relay"])
def test_every_piece_passes_unchanged_when_it_comes(relayed):
    with connected(relayed) as (client, server, requests):
        for _ in range(2):  # a kept connection
            client.sendall(REQUEST[:70])
            assert read(server, 70) == REQUEST[:70]
            client.sendall(REQUEST[70:])
            assert read(server, len(REQUEST) - 70) == REQUEST[70:]
            for piece in (HEAD, chunk(FIRST), chunk(LAST), b"0\r\n\r\n"):
                server.sendall(piece)
                assert read(client, len(piece)) == piece
    assert requests == ([{"stream": True, "input": []}] * 2 if relayed else [])


@pytest.mark.parametrize("relayed", [False, True], ids=["direct", "relay"])
def test_an_http_client_gets_the_first_event_and_the_headers_before_the_end(relayed):
    with connected(relayed) as (client, server, _):
        client.sendall(REQUEST)
        read(server, len(REQUEST))
        server.sendall(HEAD + chunk(FIRST))
        answer = http.client.HTTPResponse(client, method="POST")
        answer.begin()
        assert answer.read(len(FIRST)) == FIRST
        assert answer.getheaders() == [("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"),
                                       ("Transfer-Encoding", "chunked")]
        server.sendall(chunk(LAST) + b"0\r\n\r\n")
        assert answer.read() == LAST


@pytest.mark.parametrize("relayed", [False, True], ids=["direct", "relay"])
def test_the_servers_end_reaches_the_client(relayed):
    with connected(relayed) as (client, server, _):
        server.sendall(HEAD + chunk(FIRST)[:9])
        server.close()
        assert read(client, len(HEAD) + 9) == HEAD + chunk(FIRST)[:9]
        assert client.recv(1) == b""


@pytest.mark.parametrize("relayed", [False, True], ids=["direct", "relay"])
def test_the_clients_end_reaches_the_server(relayed):
    with connected(relayed) as (client, server, _):
        client.sendall(REQUEST)
        client.shutdown(socket.SHUT_WR)
        assert read(server, len(REQUEST)) == REQUEST
        assert server.recv(1) == b""
        server.sendall(HEAD)  # the other direction is still open
        assert read(client, len(HEAD)) == HEAD


@pytest.mark.parametrize("relayed", [False, True], ids=["direct", "relay"])
def test_a_server_that_still_writes_learns_that_the_client_has_gone(relayed):
    with connected(relayed) as (client, server, _):
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # as when a program is killed
        client.close()
        with pytest.raises(ConnectionError):
            for _ in range(10_000):
                server.sendall(chunk(FIRST * 100))


def test_a_changed_answer_still_comes_event_by_event():
    def rename(events):
        return (event.replace("created", "changed") for event in events)
    with connected(True, change_events=rename) as (client, server, _):
        client.sendall(REQUEST)
        server.sendall(HEAD + chunk(FIRST))
        expected = HEAD + chunk(FIRST.replace(b"created", b"changed"))
        assert read(client, len(expected)) == expected
        server.sendall(chunk(LAST) + b"0\r\n\r\n")
        assert read(client, len(chunk(LAST)) + 5) == chunk(LAST) + b"0\r\n\r\n"


def without_last(events):
    return (event for event in events if "response.completed" not in event)


@pytest.mark.parametrize("before, after", [
    pytest.param(chunk(FIRST)[:-2], b"\r\n" + chunk(LAST) + END, id="end-of-chunk-missing"),
    pytest.param(chunk(FIRST + LAST)[:-len(LAST) - 2], LAST + b"\r\n" + END, id="two-events-in-a-chunk"),
    pytest.param(chunk(FIRST[:20]) + chunk(FIRST[20:-1]) + chunk(FIRST[-1:])[:-2], b"\r\n" + chunk(LAST) + END,
                 id="an-event-in-three-chunks"),
])
@pytest.mark.parametrize("relayed, changes, rest", [
    pytest.param(False, {}, LAST, id="direct"),
    pytest.param(True, {}, LAST, id="relay"),
    pytest.param(True, {"change_events": without_last}, b"", id="last-dropped"),
])
def test_a_complete_event_does_not_wait_for_what_follows(relayed, changes, rest, before, after):
    with connected(relayed, **changes) as (client, server, _):
        client.sendall(REQUEST)
        read(server, len(REQUEST))
        server.sendall(HEAD + before)
        answer = http.client.HTTPResponse(client, method="POST")
        answer.begin()
        assert answer.read(len(FIRST)) == FIRST  # the server sends the rest only after this
        server.sendall(after)
        assert answer.read() == rest


class Parts(io.RawIOBase):
    """A connection that brings `parts` one by one. `asked` is called whenever the reader has to wait for the next."""

    def __init__(self, parts, asked):
        self.parts, self.part, self.asked = list(parts), b"", asked

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.part:
            self.asked()
            self.part = self.parts.pop(0) if self.parts else b""
        count = min(len(buffer), len(self.part))
        buffer[:count], self.part = self.part[:count], self.part[count:]
        return count


def framed(payloads):
    """A chunked body, and the place in it of each byte of the payload."""
    body, places = b"", []
    for payload in payloads:
        start = len(body) + len(b"%x\r\n" % len(payload))
        places += range(start, start + len(payload))
        body += chunk(payload)
    return body + END, places


@pytest.mark.parametrize("payloads", [
    pytest.param([FIRST, LAST], id="a-chunk-for-each"),
    pytest.param([FIRST + LAST], id="one-chunk"),
    pytest.param([FIRST[:20], FIRST[20:-1], FIRST[-1:] + LAST[:5], LAST[5:]], id="chunks-across-events"),
])
def test_wherever_an_answer_is_cut_its_events_come_with_their_last_byte(payloads):
    body, places = framed(payloads)
    changed = [chunk(FIRST), chunk(LAST.replace(b"completed", b"changed"))]
    ends = [len(HEAD) + places[len(FIRST) - 1], len(HEAD) + places[-1]]
    answer = HEAD + body

    def passed_on(parts):
        """What had been passed on each time the relay had to wait, and at the end."""
        out, waits = [], []
        stream = io.BufferedReader(Parts(parts, lambda: waits.append(b"".join(out))))
        for piece in changed_answers(stream, lambda events: (e.replace("completed", "changed") for e in events)):
            out.append(piece)
        return waits, b"".join(out)

    def due(count):
        """What the client has to have when the relay has the answer's first `count` bytes."""
        if count < len(HEAD):
            return b""
        end = END if count == len(answer) else b""
        return HEAD + b"".join(event for event, last in zip(changed, ends) if last < count) + end

    for cut in range(1, len(answer)):
        waits, whole = passed_on([answer[:cut], answer[cut:]])
        assert waits == [due(0), due(cut), due(len(answer))], f"cut after {answer[:cut][-30:]!r}"
        assert whole == due(len(answer))
    waits, _ = passed_on([answer[at:at + 1] for at in range(len(answer))])
    assert waits == [due(count) for count in range(len(answer) + 1)]


def test_a_changed_answer_that_breaks_off_does_not_look_complete():
    with connected(True, change_events=without_last) as (client, server, _):
        server.sendall(HEAD + chunk(FIRST) + chunk(LAST)[:-9])
        server.close()
        assert read(client, len(HEAD + chunk(FIRST))) == HEAD + chunk(FIRST)
        assert client.recv(1) == b""
