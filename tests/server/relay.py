"""An address in front of a server: a wire, unless a test asks it to change the requests or an answer's events."""

import contextlib
import io
import json
import re
import socket
import socketserver
import threading


def read_head(stream):
    """The next message's first line and headers, without the empty line; b"" at the end of the connection."""
    lines = []
    while (line := stream.readline()) not in (b"", b"\r\n"):
        lines.append(line)
    return b"".join(lines)


def read_body(stream, head):
    length = re.search(rb"(?im)^content-length: *(\d+)", head)
    return stream.read(int(length[1])) if length else b""


def read_payload(stream):
    """What a chunked body carries, in pieces as they come: none waits for the rest of its chunk or for the next one."""
    while line := stream.readline():
        left = int(line, 16)
        if not left:
            stream.readline()
            return
        while left and (piece := stream.read1(left)):
            left -= len(piece)
            yield piece
        stream.readline()
    raise ConnectionError("the connection ended within an answer")


def read_events(stream):
    """The server-sent events of a chunked body, each as soon as its last byte is there."""
    text = b""
    for piece in read_payload(stream):
        *events, text = (text + piece).split(b"\n\n")
        yield from (event.decode() for event in events)


def changed_requests(stream, change):
    while head := read_head(stream):
        body = read_body(stream, head)
        if head.startswith(b"POST /v1/responses "):
            body = json.dumps(change(json.loads(body))).encode()
            head = re.sub(rb"(?im)^(content-length: *)\d+", rb"\g<1>%d" % len(body), head)
        yield head + b"\r\n" + body


def changed_answers(stream, change):
    while head := read_head(stream):
        yield head + b"\r\n"
        if b"text/event-stream" not in head.lower():
            yield read_body(stream, head)
            continue
        for event in change(read_events(stream)):
            data = event.encode() + b"\n\n"
            yield b"%x\r\n%s\r\n" % (len(data), data)
        yield b"0\r\n\r\n"


def pump(source, sink, change, sent):
    """Pass on what `source` sends, as it comes, and then its end. If `sink` has gone, `source` is told too."""
    pieces = change(source.makefile("rb")) if change else iter(lambda: source.recv(65536), b"")
    try:
        for piece in pieces:
            sent.append(piece)
            sink.sendall(piece)
    except OSError:
        with contextlib.suppress(OSError):
            source.shutdown(socket.SHUT_RDWR)
    finally:
        with contextlib.suppress(OSError):
            sink.shutdown(socket.SHUT_WR)


@contextlib.contextmanager
def relay(server, change_request=None, change_events=None):
    """An address in front of `server`. It passes every byte on as it comes; `change_request` gets the body of each
    /v1/responses request, and `change_events` the iterator over an answer's events, to yield others from. The list
    has at the end of the block the /v1/responses requests as the server got them."""
    address = ("127.0.0.1", int(server.url.rpartition(":")[2]))
    requests, connections, sent = [], [], []
    up = change_request and (lambda stream: changed_requests(stream, change_request))
    down = change_events and (lambda stream: changed_answers(stream, change_events))

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            with socket.create_connection(address) as upstream:
                for side in (self.request, upstream):
                    side.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                connections.extend((self.request, upstream))
                sent.append(asked := [])
                asking = threading.Thread(target=pump, args=(self.request, upstream, up, asked))
                asking.start()
                pump(upstream, self.request, down, [])
                asking.join()

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as listener:  # its end waits for the handlers
        threading.Thread(target=listener.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{listener.server_address[1]}", requests
        finally:
            listener.shutdown()
            for connection in connections:
                with contextlib.suppress(OSError):
                    connection.shutdown(socket.SHUT_RDWR)
    for pieces in sent:
        stream = io.BytesIO(b"".join(pieces))
        while head := read_head(stream):
            body = read_body(stream, head)
            if head.startswith(b"POST /v1/responses "):
                requests.append(json.loads(body))
