"""ragon-link-probe as setup runs it: `serve` on one side, `check` on the other, over the encrypted link.

PROBE KEYGEN
"""

import json
import socket
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ports

PROBE, KEYGEN = sys.argv[1:3]
del sys.argv[1:]


class LinkProbe(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.keys = [Path(folder.name) / f"key{i}" for i in range(2)]
        for key in self.keys:
            subprocess.run([KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", "fixture", "-f", key], check=True, timeout=5)

    def side(self, mine):
        return ["--key", str(self.keys[mine]), "--peers", f"{self.keys[1 - mine]}.pub"]

    def measured(self, serve=(), check=()):
        stage = subprocess.Popen(
            [PROBE, "serve", "--listen", "127.0.0.1:0", *self.side(1), *serve], stdout=subprocess.PIPE, text=True
        )
        try:
            port = stage.stdout.readline().split(" on port ")[1].split()[0]
            run = [PROBE, "check", "--to", f"127.0.0.1:{port}", *self.side(0), "--steps", "20", "--seconds", "1.2", "--json"]
            return subprocess.run([*run, *check], capture_output=True, text=True, timeout=40)
        finally:
            stage.terminate()
            stage.wait(timeout=10)
            stage.stdout.close()

    def test_a_chain_row_and_the_round_trip_of_each_phase(self):
        row = ["--row-bytes", "20480"]
        done = self.measured(row, [*row, "--idle", "1.2", "--reconnects", "5"])
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        got = json.loads(done.stdout)
        for name, rows in (("step_1row", 1), ("step_4rows", 4)):
            self.assertEqual(got[name]["n"], 20)
            self.assertGreater(got[name]["wire_bytes"], rows * 20480)
            self.assertLess(got[name]["wire_bytes"], rows * 20480 + 4096)  # frames, TLS records and the answer
        for phase in ("ping_idle", "ping_load"):
            self.assertGreaterEqual(got[phase]["n"], 1)
            self.assertGreater(got[phase]["p50_ms"], 0)
        self.assertEqual(got["reconnect"]["n"], 5)
        self.assertGreater(got["reconnect"]["p50_ms"], 0)
        self.assertIsNone(got["lost"])

    def test_the_pair_row_without_options(self):
        got = json.loads(self.measured().stdout)
        self.assertGreater(got["step_1row"]["wire_bytes"], 32768)
        self.assertNotIn("ping_idle", got)
        self.assertNotIn("reconnect", got)

    def test_a_cable_that_is_not_there_leaves_the_check_on_tls(self):
        cable = ["--cable", "192.0.2.1"]  # an address no machine has
        for serve, check in ((cable, cable), ([], cable), (cable, [])):
            with self.subTest(serve=serve, check=check):
                done = self.measured(serve, check)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                got = json.loads(done.stdout)
                self.assertGreater(got["step_1row"]["wire_bytes"], 32768)
                if check:
                    self.assertEqual((got["cable"]["in_use"], got["cable"]["bytes"]), (False, 0))
                    self.assertTrue(got["cable"]["why"])
                else:
                    self.assertNotIn("cable", got)

    def test_a_stage_that_ends_is_a_loss(self):
        stage = subprocess.Popen(
            [PROBE, "serve", "--listen", "127.0.0.1:0", *self.side(1)], stdout=subprocess.PIPE, text=True
        )
        port = stage.stdout.readline().split(" on port ")[1].split()[0]
        run = [PROBE, "check", "--to", f"127.0.0.1:{port}", *self.side(0), "--json"]
        with subprocess.Popen([*run, "--seconds", "20"], stdout=subprocess.PIPE, text=True) as check:
            with self.assertRaises(subprocess.TimeoutExpired):
                check.wait(timeout=3)
            stage.kill()
            stage.communicate()
            got = json.loads(check.communicate(timeout=40)[0])
        self.assertEqual((check.returncode, got["verdict"]), (4, "refused"))
        self.assertTrue(got["lost"])

    def test_two_row_sizes_do_not_connect(self):
        done = self.measured(["--row-bytes", "20480"])
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("pair_version_mismatch", done.stdout)

    def test_a_key_that_is_not_pinned_does_not_connect(self):
        stranger = self.keys[0].with_name("stranger")
        subprocess.run([KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", "fixture", "-f", stranger], check=True, timeout=5)
        own = ["--key", str(stranger)]
        with ThreadPoolExecutor() as pool:  # each waits its 10 s for a connection
            serve, check = pool.submit(self.measured, own), pool.submit(self.measured, (), own)
        for side, done in (("serve", serve.result()), ("check", check.result())):
            with self.subTest(stranger=side):
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertTrue(done.stdout.startswith("link: no connection: "), done.stdout)
        # The side that finds the stranger names it; the stranger's own side was hung up on instead of greeted. Its handshake
        # ends before the other side has refused its key, so the hang-up comes before or after it has sent its HELLO.
        self.assertIn("the peer's key is not pinned", serve.result().stdout)
        self.assertRegex(check.result().stdout, "(HELLO not sent|no HELLO answer): .")

    def test_no_row_of_such_a_size(self):
        for size in ("0", "20481", "262148", "524288", "4194308", "x", "-4"):
            done = subprocess.run([PROBE, "check", "--to", "127.0.0.1:1", *self.side(0), "--row-bytes", size], capture_output=True)
            self.assertEqual(done.returncode, 64, size)

    def test_no_time_of_such_a_length(self):
        def check(*times):
            run = [PROBE, "check", "--to", "127.0.0.1:1", *self.side(0), *times]
            done = subprocess.run(run, capture_output=True, text=True, timeout=40)
            return done.returncode, done.stdout, done.stderr

        for flag in ("--idle", "--seconds"):
            for time in ("inf", "nan", "-1", "1e400", "900.1", "", "1.2x"):
                with self.subTest(flag=flag, time=time):
                    code, out, err = check(flag, time)
                    self.assertEqual((code, out), (64, ""))
                    self.assertIn("a number from 0 to 900", err)
        code, out, _ = check("--idle", "900", "--seconds", "0")  # taken: it goes on to look for the other side
        self.assertEqual(code, 2)
        self.assertIn("link: no connection: ", out)

    def test_no_number_that_does_not_fit(self):
        """Port 70000 was dialled as 4464, and 5x were 5 steps: refused, and the refusal names the option."""
        steps, port = "a whole number from 0 to 2147483647", "a port from 0 to 65535"
        cases = [("--steps", text, steps, text) for text in ("5x", "x", "", "-1", "2147483648", "4294967297")]
        cases.extend(("--reconnects", text, steps, text) for text in ("1x", "-1", "2147483648"))
        for flag in ("--to", "--listen"):
            for text in ("70000", "65536", "-1", "80x", ""):
                cases += [(flag, f"127.0.0.1:{text}", port, text), (flag, text, port, text)]
        for flag, value, takes, text in cases:
            with self.subTest(flag=flag, value=value):
                ends = {"--listen": ["serve"], "--to": ["check"], "--steps": ["check", "--to", "127.0.0.1:1"]}
                run = [PROBE, *ends.get(flag, ends["--steps"]), *self.side(0), flag, value]
                done = subprocess.run(run, capture_output=True, text=True, timeout=40)
                self.assertEqual((done.returncode, done.stdout), (64, ""), done.stderr)
                self.assertEqual(done.stderr, f"ragon-link-probe: {flag} takes {takes}, not {text}\n")
        most = [PROBE, "check", *self.side(0), "--to", "127.0.0.1:65535", "--steps", "2147483647"]
        done = subprocess.run(most, capture_output=True, text=True, timeout=40)
        self.assertEqual(done.returncode, 2, done.stderr)  # taken: it goes on to look for the other side
        self.assertIn("no connection", done.stdout)

    def test_ordinary_wildcard_listener(self):
        with socket.socket() as holder:
            holder.bind(("", 0))
            holder.listen()
            port = holder.getsockname()[1]
            endpoint = f"{socket.gethostbyname('localhost')}:{port}"
            with subprocess.Popen([PROBE, "serve", "--listen", endpoint, *self.side(1)],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as stage:
                try:
                    first = stage.stdout.readline()
                    if not first:
                        _, why = stage.communicate(timeout=10)
                        self.assertEqual(stage.returncode, 2, why)
                        self.assertRegex(why, f"cannot listen on .* port {port}: .")
                    else:
                        self.assertIn(f" on port {port} ", first)
                        peer = subprocess.run([PROBE, "check", "--to", endpoint, *self.side(0),
                                               "--steps", "1", "--seconds", "0", "--json"],
                                              capture_output=True, text=True, timeout=40)
                        self.assertEqual(peer.returncode, 0, peer.stdout + peer.stderr)
                        self.assertIsNone(json.loads(peer.stdout)["lost"])
                finally:
                    if stage.poll() is None:
                        stage.terminate()

    def test_a_taken_port(self):
        """The probe has nothing to load: it ends at once, names the port, and the port's holder keeps it."""
        for address in ("127.0.0.1:{}", "{}"):
            with self.subTest(address=address), ports.held(ports.holder_of(address)) as port:
                serve = [PROBE, "serve", "--listen", address.format(port), *self.side(1)]
                code, _, said = ports.run(serve, None, 20, "^serving")
                self.assertEqual(code, 2, said)
                self.assertRegex(said, f"cannot listen on .* port {port}: .")

    def test_no_free_port(self):
        argv = ports.one_port([PROBE, "serve", "--listen", "127.0.0.1:0", *self.side(1)])
        if not argv:
            self.skipTest("this system gives a test no network of its own")
        code, _, said = ports.run(argv, None, 20, "^serving")
        self.assertEqual(code, 2, said)
        self.assertIn("cannot listen on 127.0.0.1 port 0: ", said)

    def test_a_refusal_says_what_to_do(self):
        with ports.held(ports.holder_of("{}")) as port:
            _, _, said = ports.run([PROBE, "serve", "--listen", str(port), *self.side(1)], None, 20, "^serving")
        self.assertRegex(said, ports.REMEDY)

    def test_a_closed_port(self):
        with socket.socket() as held:  # bound and not listening: no other program gets the port
            held.bind(("127.0.0.1", 0))
            # A bound port without a listener may discard the connection or refuse it immediately.
            with socket.socket() as client:
                client.settimeout(5)
                with self.assertRaises((TimeoutError, ConnectionRefusedError)) as failure:
                    client.connect(held.getsockname())
            run = [PROBE, "check", "--to", f"127.0.0.1:{held.getsockname()[1]}", *self.side(0)]
            done = subprocess.run(run, capture_output=True, text=True, timeout=40)
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        if isinstance(failure.exception, TimeoutError):
            self.assertEqual(done.stdout, "link: no connection: connect timed out\n")
        else:
            self.assertRegex(done.stdout, r"\Alink: no connection: connect: [^\r\n]+\n\Z")


if __name__ == "__main__":
    unittest.main(verbosity=2)
