"""relay.py with nothing to change is a wire. Needs no server and no GPU: a socket of the test answers."""

import contextlib
import http.client
import socket
import struct
from types import SimpleNamespace

import pytest

from relay import relay

BODY = b'{ "stream": true, "input": [] }\n'
REQUEST = b"POST /v1/responses HTTP/1.1\r\nhost: x\r\nX-Own:  kept \r\ncontent-length: %d\r\n\r\n%s" % (len(BODY), BODY)
HEAD = (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n")
FIRST = b'event: response.created\ndata: {"type":"response.created"}\n\n'
LAST = b'event: response.completed\ndata: {"type":"response.completed"}\n\n'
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
