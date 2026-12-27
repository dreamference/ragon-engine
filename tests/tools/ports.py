"""What the tests of a program's port share: a port that another program holds, a machine without a free one, and a run
of a program that must end by itself and leave nothing behind.

Run as a program (by one_port()): holds PORT, then runs COMMAND... and ends as it does.   ports.py PORT COMMAND...
"""

import os
import random
import re
import signal
import socket
import subprocess
import sys
import time
from collections import deque
from contextlib import contextmanager

ONLY = 40000  # the one port of one_port()'s machine
# A refusal says what to do: another port, the option that names it, or to end the program that holds it.
REMEDY = re.compile(r"\b(another|other|different|free) port\b|--(port|listen)\b|\b(stop|end|close)\b.*\b(it|program|process)\b", re.I)

_picked = deque(maxlen=64)


def free():
    """A port for a program that must be told its number. No program has it, and none gets it by asking for any port: it is
    below the ranges that systems give those from. Another test run picks another: this one keeps the UDP port of that
    number, which no program here uses, while its last 64 picks last."""
    while True:
        port, mine = random.randrange(20000, 32000), socket.socket(type=socket.SOCK_DGRAM)
        try:
            mine.bind(("127.0.0.1", port))
            with socket.socket() as tried:
                tried.bind(("", port))
        except OSError:
            mine.close()
            continue
        if len(_picked) == _picked.maxlen:
            _picked[0].close()
        _picked.append(mine)
        return port


@contextmanager
def held(host="127.0.0.1"):
    """A port that this test listens on, and still does when the program under test has ended."""
    with socket.create_server((host, 0)) as taken:
        port = taken.getsockname()[1]
        yield port
        with socket.create_connection((host, port), timeout=5):  # the program did not take it away
            taken.settimeout(5)
            while True:  # whoever dialled before is in the queue too
                near, _ = taken.accept()
                near.close()
                break


def holder_of(address):
    """Where a program holds the port of `address` so that a program told to listen there is refused. A port alone is every
    address, and macOS gives that beside a program that has the port on 127.0.0.1 only."""
    return "0.0.0.0" if sys.platform == "darwin" and ":" not in address else "127.0.0.1"


def assert_held(proc, port, loaded, go):
    """While `proc` loads (tests/load_gate.hpp, with these two files), a caller is refused at once, as on a port that nobody
    has, and no other program gets its port, except on macOS (src/link/port.hpp). Then the load goes on."""
    wait_loaded(proc, loaded)
    for reuse in () if sys.platform == "darwin" else (0, 1):  # 1: as every server sets it, to start again on its old port
        with socket.socket() as other:
            other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, reuse)
            try:
                other.bind(("127.0.0.1", port))
            except OSError:
                continue
            raise AssertionError(f"another program takes the port during the load (SO_REUSEADDR {reuse})")
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
    except ConnectionRefusedError:
        go.touch()
        return
    raise AssertionError("a caller gets through while nobody serves yet")


def wait_loaded(proc, loaded):
    end = time.monotonic() + 30
    while not loaded.exists():
        assert proc.poll() is None and time.monotonic() < end, f"it does not load; exit code {proc.poll()}"
        time.sleep(0.01)


def run(argv, env=None, limit=30, started=None, settle=0):
    """(exit code, seconds, what it said) of a program that ends by itself within `limit` seconds, with no process of its
    own left. If it says something that `started` matches, it did not refuse: it is ended `settle` seconds later, and the
    code is None if it was still there."""
    begin = time.monotonic()
    proc = subprocess.Popen(list(map(str, argv)), env=env, text=True, errors="replace", start_new_session=True,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    timer, said, serves = _end_at(proc, limit), "", False
    try:
        for line in proc.stdout:
            said += line
            if started and not serves and re.search(started, line):
                serves = True
                if not settle:
                    break
                timer.cancel()
                timer = _end_at(proc, settle)
    finally:
        if serves and not settle:
            _kill(proc)
        code = proc.wait()
        late = not timer.is_alive()
        timer.cancel()
        proc.stdout.close()
    if serves and (late or not settle):
        return None, time.monotonic() - begin, said
    assert not late, f"still there after {limit} s:\n{said}"
    if os.name == "nt":  # no process groups: what it started is not looked for
        return code, time.monotonic() - begin, said
    try:
        os.killpg(proc.pid, 0)
    except ProcessLookupError:
        return code, time.monotonic() - begin, said
    _kill(proc)
    raise AssertionError(f"it left a process behind:\n{said}")


def _kill(proc):
    if os.name == "nt":
        proc.kill()
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _end_at(proc, limit):
    import threading

    timer = threading.Timer(limit, _kill, [proc])
    timer.daemon = True
    timer.start()
    return timer


def one_port(argv):
    """`argv` on a machine whose only port for programs that ask for any is taken. None where the system lets no test make
    one: it is a network of its own, which Linux gives to a user where user namespaces are allowed."""
    alone = ["unshare", "-Urn", "sh", "-ec",
             f'ip link set lo up; echo "{ONLY} {ONLY}" > /proc/sys/net/ipv4/ip_local_port_range; exec "$@"', "sh"]
    try:
        if subprocess.run([*alone, "true"], capture_output=True, timeout=30).returncode:
            return None
    except OSError:
        return None
    return [*alone, sys.executable, __file__, str(ONLY), *map(str, argv)]


if __name__ == "__main__":
    with socket.create_server(("127.0.0.1", int(sys.argv[1]))):
        code = subprocess.run(sys.argv[2:]).returncode
    if code < 0:  # a signal ended it: end the same way, so that run() does not take it for an exit
        signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    sys.exit(code)
