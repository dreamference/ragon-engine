#!/usr/bin/env python3
"""ragon-serve and its HTTP port: when it cannot have the port, it ends by itself, says why, and leaves nothing behind.

serve_ports_test.py metal SERVER                 the Metal server's source over tests/metal_standin (ctest: metal_ports)
serve_ports_test.py FRONT SERVER RUNTIME DRIVER  the CUDA server, built or shipped, over tests/cuda_standin.cpp (ctest:
                                                 serve_ports); FRONT is the HTTP front that it was built with, proxygen or mini
"""

import os
import re
import socket
import subprocess
import sys
import tempfile
import time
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
        self.env["RAGON_STANDIN_LOADED"] = str(self.loaded)
        if FRONT == "metal":
            self.env["RAGON_METAL_SERVE_HOST_LOOP"] = "1"
        else:
            self.env["LD_PRELOAD"] = ":".join(STANDINS)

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

    def test_a_free_port_is_served(self):
        """The control: with these arguments and a free port the server loads, says its port, and has it."""
        port = ports.free()
        code, _, said = self.start(port)
        self.assertIsNone(code, said)
        self.assertIn(f"127.0.0.1:{port}", said)
        self.assertTrue(self.loaded.exists(), said)

    def test_a_taken_port_ends_the_server(self):
        for host in ("127.0.0.1", "0.0.0.0"):
            with self.subTest(host=host), ports.held() as port:
                code, seconds, said = self.start(port, settle=SETTLE_S, host=host)
                print(f"{FRONT}, {host}: exit {code} after {seconds:.1f} s: {said.splitlines()[-3:]}")
                self.assertIsNotNone(code, f"it says that it serves on a port that it does not have:\n{said}")
                self.assertGreater(code, 0, f"it was ended by a signal, not by itself:\n{said}")
                self.assert_about_the_port(said)
                self.assertNotRegex(said, f"(?m){SERVES}")

    @unittest.skipIf(FRONT == "metal", "it takes an IPv4 address and no name")
    def test_the_other_address_of_a_name_may_be_taken(self):
        """A name is served on its first address; that another program has the port on the second is no matter."""
        found = socket.getaddrinfo("localhost", 0, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
        addresses = list(dict.fromkeys(entry[4][0] for entry in found))
        if len(addresses) < 2:
            self.skipTest("localhost has one address here")
        first, second = addresses[:2]
        family = socket.AF_INET6 if ":" in second else socket.AF_INET
        with socket.create_server((second, 0), family=family) as other:
            port = other.getsockname()[1]
            code, _, said = self.start(port, settle=1, host="localhost")
        print(f"{FRONT}, localhost is {first}, and {second} is taken: exit {code}")
        self.assertIsNone(code, said)
        self.assertIn(f"localhost:{port}", said)

    @unittest.skipUnless(FRONT == "metal", "the others take a name")
    def test_metal_takes_an_ipv4_address(self):
        for host in ("localhost", "::1", ""):
            with self.subTest(host=host):
                code, _, said = self.start(ports.free(), host=host)
                self.assertEqual(code, 2, said)
                self.assertIn(f"--host {host}: not an IPv4 address", said)
                self.assertFalse(self.loaded.exists(), said)

    def test_a_taken_port_is_named(self):
        with ports.held() as port:
            _, _, said = self.start(port, settle=SETTLE_S)
        self.assertIn(str(port), said)
        self.assertRegex(said, "(?i)in use|taken")

    def test_a_taken_port_is_refused_with_what_to_do(self):
        with ports.held() as port:
            _, _, said = self.start(port, settle=SETTLE_S)
        self.assertRegex(said, ports.REMEDY)

    def test_a_taken_port_is_refused_before_the_load(self):
        with ports.held() as port:
            _, _, said = self.start(port)
        self.assert_about_the_port(said)
        self.assertFalse(self.loaded.exists(), said)

    def test_the_port_is_held_while_the_model_loads(self):
        port, go = ports.free(), self.root / f"{self.id()}.go"
        env = {**self.env, "RAGON_STANDIN_GO": str(go)}
        log = self.root / f"{self.id()}.log"
        with log.open("w") as out:
            proc = subprocess.Popen(list(map(str, self.argv(port))), env=env, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT)
        try:
            ports.assert_held(proc, port, self.loaded, go)
            end = time.monotonic() + LIMIT_S
            while not re.search(f"(?m){SERVES}", log.read_text()):
                self.assertTrue(proc.poll() is None and time.monotonic() < end, log.read_text())
                time.sleep(0.02)
            socket.create_connection(("127.0.0.1", port), timeout=5).close()
        finally:
            proc.kill()
            proc.wait()

    @unittest.skipUnless(sys.platform == "linux", "tests/standin_listen.cpp is for Linux")
    def test_a_port_lost_at_the_last_moment_ends_the_server(self):
        """The system refuses to listen on the port that it gave: the model is loaded, and the server still ends."""
        port = ports.free()
        self.env["RAGON_STANDIN_NO_LISTEN"] = "1"
        code, _, said = self.start(port, settle=SETTLE_S)
        self.assertIsNotNone(code, said)
        self.assertGreater(code, 0, f"it was ended by a signal, not by itself:\n{said}")
        self.assertTrue(self.loaded.exists(), said)
        self.assertRegex(said, f"cannot listen on 127.0.0.1 port {port}: .*in use")
        self.assertRegex(said, ports.REMEDY)
        self.assertNotRegex(said, f"(?m){SERVES}")

    def test_a_number_that_is_no_port_is_refused(self):
        """65536 is no port, nor is 70000 the port 4464."""
        for port in ("65536", "70000", "-1", "80x", "x", ""):
            with self.subTest(port=port):
                code, _, said = self.start(port)
                self.assertIsNotNone(code, said)
                self.assertGreater(code, 0, said)
                self.assertIn("--port", said)
                self.assertFalse(self.loaded.exists(), said)

    def test_port_zero_is_not_handed_on(self):
        """The server would name port 0 as the one it serves on."""
        code, _, said = self.start(0)
        self.assertIsNotNone(code, said)
        self.assertGreater(code, 0, said)
        self.assertIn("--port", said)

    def test_no_free_port_ends_the_server(self):
        argv = ports.one_port(self.argv(ports.ONLY))
        if not argv:
            self.skipTest("this system gives a test no network of its own")
        code, _, said = ports.run(argv, self.env, LIMIT_S, SERVES, SETTLE_S)
        print(f"{FRONT}, no free port: exit {code}: {said.splitlines()[-3:]}")
        self.assertIsNotNone(code, said)
        self.assertGreater(code, 0, said)
        self.assert_about_the_port(said)


if __name__ == "__main__":
    unittest.main(verbosity=2)
