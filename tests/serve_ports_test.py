#!/usr/bin/env python3
"""ragon-serve and its HTTP port: when it cannot have the port, it ends by itself, says why, and leaves nothing behind.

serve_ports_test.py metal SERVER                 the Metal server's source over tests/metal_standin (ctest: metal_ports)
serve_ports_test.py FRONT SERVER RUNTIME DRIVER  the CUDA server, built or shipped, over tests/cuda_standin.cpp (ctest:
                                                 serve_ports); FRONT is the HTTP front that it was built with, proxygen or mini

What is still wrong is expected to fail, with its bug's number, on the fronts that have it: #4953 it aborts or stays, #4956
the port is taken after the load and the refusal does not help, #4958 the number is not checked.
"""

import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "server"), str(HERE / "tools")]
sys.dont_write_bytecode = True
import ports  # noqa: E402
from tiny_checkpoint import write_checkpoint  # noqa: E402

FRONT, SERVER = sys.argv[1:3]
STANDINS = [str(Path(p).resolve()) for p in sys.argv[3:5]]
del sys.argv[1:5]
SERVES = r"^ragon-serve: serving |^metal serve: listening on "
LIMIT_S = 20
SETTLE_S = 5  # a server that says it serves, and has no port, may still end by itself


def known(bug, *fronts):
    """An expected failure of these fronts (all, if none is named) until dreamference/ragon-tracker's `bug` is fixed."""
    return unittest.expectedFailure if not fronts or FRONT in fronts else lambda test: test


class ServePort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.model = cls.root / "model"
        cls.model.mkdir()
        write_checkpoint(cls.model, context=2048)

    def setUp(self):
        self.loaded = self.root / f"{self.id()}.loaded"
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("RAGON_")}
        if FRONT == "metal":
            self.env["RAGON_METAL_SERVE_HOST_LOOP"] = "1"
        else:
            self.env |= {"LD_PRELOAD": ":".join(STANDINS), "RAGON_STANDIN_LOADED": str(self.loaded)}

    def argv(self, port, host="127.0.0.1"):
        """The start must not depend on what else runs on this machine: it keeps no memory free."""
        mine = [] if FRONT == "metal" else ["--vision", "off", "--prefix-kv-mb", "64"]
        return [SERVER, "--model", self.model, "--served-model-name", "tiny", "--sessions", "1", "--host", host,
                "--port", port, "--host-reserve-mb", "0", "--admit-reserve-mb", "0", *mine]

    def start(self, port, settle=0, **options):
        return ports.run(self.argv(port, **options), self.env, LIMIT_S, SERVES, settle)

    def assert_about_the_port(self, said):
        """A start that is refused for another reason, for memory say, shows nothing here."""
        self.assertRegex(said, r"(?i)in use|taken|\bbind\b|\bno( free)? port\b")

    def was_loaded(self, said):
        return " loaded in " in said if FRONT == "metal" else self.loaded.exists()

    def test_a_free_port_is_served(self):
        """The control: with these arguments and a free port the server loads, says its port, and has it."""
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        code, _, said = self.start(port)
        self.assertIsNone(code, said)
        self.assertIn(f"127.0.0.1:{port}", said)
        self.assertTrue(self.was_loaded(said), said)

    @known(4953, "proxygen", "metal")
    def test_a_taken_port_ends_the_server(self):
        for host in ("127.0.0.1", "0.0.0.0"):
            with self.subTest(host=host), ports.held() as port:
                code, seconds, said = self.start(port, settle=SETTLE_S, host=host)
                print(f"{FRONT}, {host}: exit {code} after {seconds:.1f} s: {said.splitlines()[-3:]}")
                self.assertIsNotNone(code, f"it says that it serves on a port that it does not have:\n{said}")
                self.assertGreater(code, 0, f"it was ended by a signal, not by itself:\n{said}")
                self.assert_about_the_port(said)
                self.assertNotRegex(said, f"(?m){SERVES}")

    @known(4956, "mini", "metal")
    def test_a_taken_port_is_named(self):
        with ports.held() as port:
            _, _, said = self.start(port, settle=SETTLE_S)
        self.assertIn(str(port), said)
        self.assertRegex(said, "(?i)in use|taken")

    @known(4956)
    def test_a_taken_port_is_refused_with_what_to_do(self):
        with ports.held() as port:
            _, _, said = self.start(port, settle=SETTLE_S)
        self.assertRegex(said, ports.REMEDY)

    @known(4956)
    def test_a_taken_port_is_refused_before_the_load(self):
        with ports.held() as port:
            _, _, said = self.start(port)
        self.assert_about_the_port(said)
        self.assertFalse(self.was_loaded(said), said)

    @known(4958)
    def test_a_number_that_is_no_port_is_refused(self):
        """65536 is no port, nor is 70000 the port 4464."""
        for port in ("65536", "70000", "-1", "80x", "x"):
            with self.subTest(port=port):
                code, _, said = self.start(port)
                self.assertIsNotNone(code, said)
                self.assertGreater(code, 0, said)
                self.assertIn("--port", said)
                self.assertFalse(self.was_loaded(said), said)

    @known(4958)
    def test_port_zero_is_not_handed_on(self):
        """Refused, or the free port it stands for is the one the server names."""
        code, _, said = self.start(0)
        if code is None:
            self.assertRegex(said.splitlines()[-1], r":[1-9]\d*$")
        else:
            self.assertGreater(code, 0, said)
            self.assertIn("--port", said)

    @known(4953, "proxygen", "metal")
    def test_no_free_port_ends_the_server(self):
        argv = ports.one_port(self.argv(0))
        if not argv:
            self.skipTest("this system gives a test no network of its own")
        code, _, said = ports.run(argv, self.env, LIMIT_S, SERVES, SETTLE_S)
        print(f"{FRONT}, no free port: exit {code}: {said.splitlines()[-3:]}")
        self.assertIsNotNone(code, said)
        self.assertGreater(code, 0, said)
        self.assert_about_the_port(said)


if __name__ == "__main__":
    unittest.main(verbosity=2)
