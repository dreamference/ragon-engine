"""Join the three stages of the Mac chain as three processes over the encrypted link, and lose them.

FIXTURE KEYGEN FIXTURES [BUILT]: FIXTURE is ragon-mac-stage-chain-cli, whose stages compute on the CPU. With BUILT, a
Mac's own ragon-mac-stage, the stages compute on its GPU, and so does the answer they are compared with.
"""

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import suppress
from pathlib import Path

FIXTURE, KEYGEN, FIXTURES = sys.argv[1:4]
BUILT = sys.argv[4] if len(sys.argv) > 4 else None
del sys.argv[1:]

SWITCH = "RAGON_ADVISOR_MAC_CHAIN"
# 45 tokens: the sparse layers choose among their groups from token 36 on. 95 is the end of text.
PROMPTS = [[95 if i == 20 else (i * (37 + 6 * k) + i * i * 5 + 11 + 17 * k) % 95 for i in range(45)] for k in range(3)]
TOKENS = ";".join(",".join(map(str, p)) for p in PROMPTS)
MAX_NEW = 8
ROW = 512  # bytes of a position between two stages of the small checkpoint: 4 streams of 64 values in BF16
START_S = 300  # what a step may take: a busy machine needs minutes, and a hang still ends below the CTest's own limit


class Relay:
    """An address of the test's own in front of a stage: it can wait, stop passing bytes, or call back after some."""

    def __init__(self, delay=0.0):
        self.own = socket.create_server(("127.0.0.1", 0))
        self.port = None
        self.delay = delay
        self.stalled = threading.Event()
        self.forward = 0  # bytes passed on to the stage
        self.at = None  # (bytes, call): once that many were passed on
        threading.Thread(target=self._accept, daemon=True).start()

    @property
    def address(self):
        return f"127.0.0.1:{self.own.getsockname()[1]}"

    def after(self, count, call):
        self.at = (self.forward + count, call)

    def close(self):
        with suppress(OSError):
            self.own.shutdown(socket.SHUT_RDWR)
        self.own.close()

    def _accept(self):
        with suppress(OSError):  # closed
            while True:
                near = self.own.accept()[0]
                try:
                    far = socket.create_connection(("127.0.0.1", self.port or 1), timeout=5)
                    far.settimeout(None)
                except OSError:
                    near.close()
                    continue
                for a, b, down in ((near, far, True), (far, near, False)):
                    a.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    threading.Thread(target=self._pass, args=(a, b, down), daemon=True).start()

    def _pass(self, a, b, down):
        with suppress(OSError):
            while data := a.recv(1 << 16):
                if self.delay:
                    time.sleep(self.delay)
                if self.stalled.is_set():
                    continue  # the bytes are lost and the connection stays open: only silence tells
                b.sendall(data)
                if down:
                    self.forward += len(data)
                    if self.at and self.forward >= self.at[0]:
                        call, self.at = self.at[1], None
                        call()
        for sock in (a, b):
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        a.close()


class MacChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.root = Path(cls.folder.name)
        cls.ckpt = cls.root / "ckpt"
        cls.ckpt.mkdir()
        subprocess.run([FIXTURE, "--make", cls.ckpt, FIXTURES, TOKENS], check=True, timeout=START_S)
        cls.keys = [cls.root / f"key{i}" for i in range(4)]
        for key in cls.keys:
            subprocess.run([KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", "fixture", "-f", key], check=True, timeout=START_S)
        whole = subprocess.run(
            [FIXTURE, "--in-turn-metal" if BUILT else "--in-turn", cls.ckpt, TOKENS, str(MAX_NEW)],
            check=True, capture_output=True, text=True, timeout=START_S,
        )
        cls.whole = [cls.answer(line) for line in whole.stdout.splitlines()]

    def setUp(self):
        self.running = []
        self.addCleanup(self.end)
        self.relays = {1: Relay(), 2: Relay()}
        for relay in self.relays.values():
            self.addCleanup(relay.close)

    def end(self):
        for proc in self.running:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=START_S)
            proc.stdout.close()
            proc.stderr.close()
        self.running.clear()

    @staticmethod
    def answer(line):
        a = json.loads(line)
        return a["ids"], a["digests"], a["end"]

    def arguments(self, stage, /, **changes):
        o = {"--ckpt": self.ckpt, "--stage": stage, "--link-key": self.keys[stage], "--up-wait": 30}
        o["--link-peers"] = f"{self.keys[stage - 1 if stage else 1]}.pub"
        if stage:
            o["--listen"] = "127.0.0.1:0"
        else:
            o.update({"--tokens": TOKENS, "--max-new": MAX_NEW})
        if stage < 2:
            o["--peer"] = self.relays[stage + 1].address
        if stage == 1:
            o["--next-link-peers"] = f"{self.keys[2]}.pub"
        o.update({f"--{k.replace('_', '-')}": v for k, v in changes.items()})
        return [str(x) for k, v in o.items() if v is not None for x in (k, v)]

    def start(self, stage, /, switch="1", **changes):
        env = {k: v for k, v in os.environ.items() if k != SWITCH}
        proc = subprocess.Popen(
            [BUILT or FIXTURE, *self.arguments(stage, **changes)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={**env, SWITCH: switch} if switch else env,
        )
        self.running.append(proc)
        return proc

    def listening(self, stage, proc):
        """Wait until the stage listens or has ended, and lead its relay to it. Returns what it said."""
        said = ""
        limit = threading.Timer(START_S, proc.kill)
        limit.start()
        for line in proc.stderr:
            said += line
            if "listening on port" in line:
                self.relays[stage].port = int(line.split()[-1])
                break
        limit.cancel()
        return said

    def serve(self):
        """The receiving stages, the last one first. Returns them by number."""
        stages = {}
        self.said = {}
        for stage in (2, 1):
            stages[stage] = self.start(stage)
            self.said[stage] = self.listening(stage, stages[stage])
        return stages

    def ask(self, **changes):
        driver = self.start(0, **changes)
        out, err = driver.communicate(timeout=START_S)
        return driver.returncode, [self.answer(line) for line in out.splitlines()], err

    def refused(self, stage, code, message, /, **changes):
        proc = self.start(stage, **changes)
        out, err = proc.communicate(timeout=START_S)
        self.assertEqual(proc.returncode, code, err)
        self.assertIn(message, err)
        self.assertEqual(out, "")
        return err

    def test_three_stages_answer_as_one_process(self):
        self.serve()
        rc, answers, err = self.ask()
        self.assertEqual(rc, 0, err)
        self.assertEqual(answers, self.whole)
        for stage, layers, holds in ((0, "0-15", "embedding and n-gram table"), (1, "16-31", ""), (2, "32-47", "head")):
            said = err if stage == 0 else self.said[stage]
            self.assertIn(f"stage {stage}: layers {layers} of 48{', ' if holds else ''}{holds} loaded", said)
            self.assertIn(f"a row is {ROW} bytes", said)
        # Each hop carries every position: the prompts' and all but the last token of each answer.
        rows = sum(len(p) + len(ids) - 1 for p, (ids, _, _) in zip(PROMPTS, answers))
        for hop in self.relays.values():
            self.assertGreaterEqual(hop.forward, rows * ROW)
            self.assertLess(hop.forward, rows * ROW * 1.5 + 100_000)

    def test_delay_changes_no_token(self):
        for relay in self.relays.values():
            relay.delay = 0.02
        self.serve()
        rc, answers, err = self.ask()
        self.assertEqual(rc, 0, err)
        self.assertEqual(answers, self.whole)

    def test_a_middle_stage_waits_for_the_last_one(self):
        """It listens only once the last stage is there, so whoever reaches stage 1 reaches the whole chain."""
        middle = self.start(1, up_wait=1)
        said = self.listening(1, middle)
        self.assertEqual(middle.wait(timeout=START_S), 3, said)
        self.assertIn("stage 1: stage 2 is not there", said)
        self.assertNotIn("listening", said)

    def lose(self, hop, happens):
        """Ask, let `happens` run inside the second answer, and return the driver's end."""
        driver = self.start(0)
        first = driver.stdout.readline()
        self.assertEqual(self.answer(first), self.whole[0])
        # The second prompt's rows and two more steps: the loss falls between two tokens of its answer.
        self.relays[hop].after((len(PROMPTS[1]) + 2) * ROW, happens)
        out, err = driver.communicate(timeout=START_S)
        failures = [json.loads(line) for line in err.splitlines() if line.startswith('{"prompt_id"')]
        return driver.returncode, [self.answer(line) for line in out.splitlines()], failures

    def test_a_lost_middle_stage_ends_one_answer_and_comes_back(self):
        stages = self.serve()
        again = {}

        def kill():
            stages[1].send_signal(signal.SIGKILL)
            stages[1].wait(timeout=START_S)
            self.relays[1].port = None
            again[1] = self.start(1)
            threading.Thread(target=self.listening, args=(1, again[1]), daemon=True).start()

        rc, answers, failures = self.lose(1, kill)
        self.assertEqual(rc, 3)
        self.assertEqual([(f["prompt_id"], f["error"]) for f in failures], [("t1", "advisor_peer_lost")])
        self.assertLess(failures[0]["generated"], MAX_NEW)
        self.assertEqual(answers, [self.whole[2]])  # asked after the stage was back
        self.assertIsNone(stages[2].poll(), "the last stage outlives its neighbor")
        self.assertIsNone(again[1].poll())
        self.assertEqual(self.ask()[:2], (0, self.whole))  # a new driver finds the chain whole

    def test_silence_on_either_hop_ends_one_answer(self):
        for hop in (1, 2):
            with self.subTest(hop=hop):
                self.serve()
                relay = self.relays[hop]

                def stall(relay=relay):
                    relay.stalled.set()
                    threading.Timer(4, relay.stalled.clear).start()  # a link is dead after 3 s of silence

                rc, answers, failures = self.lose(hop, stall)
                self.assertEqual(rc, 3)
                self.assertEqual({f["error"] for f in failures}, {"advisor_peer_lost"})
                lost = [f["prompt_id"] for f in failures]
                if hop == 1:
                    self.assertEqual(lost, ["t1"])
                else:
                    # Stage 0 sees its own hop only: what it asks while the second is still away fails too, at once.
                    self.assertIn(lost, (["t1"], ["t1", "t2"]))
                self.assertEqual(answers, [] if "t2" in lost else [self.whole[2]])
                limit = time.monotonic() + START_S
                while (last := self.ask())[0] == 3 and time.monotonic() < limit:
                    self.assertIn("advisor_peer_lost", last[2])
                self.assertEqual(last[:2], (0, self.whole))  # the same stages answer again
                self.end()

    def test_a_stage_ends_clean(self):
        stages = self.serve()
        port = self.relays[1].port
        for stage in (1, 2):
            stages[stage].send_signal(signal.SIGTERM)
            self.assertEqual(stages[stage].wait(timeout=START_S), -signal.SIGTERM)
        again = self.start(2)
        self.listening(2, again)
        middle = self.start(1, listen=f"127.0.0.1:{port}")
        self.assertIn(f"stage 1 listening on port {port}", self.listening(1, middle))
        self.assertEqual(self.ask()[:2], (0, self.whole))

    def test_switched_off_nothing_is_opened(self):
        for switch in (None, "0", "true"):
            for stage in range(3):
                # Neither the keys nor the checkpoint are there: it stops before it looks.
                self.refused(stage, 75, "switched off", switch=switch, ckpt="/nonexistent", link_key="/nonexistent")

    def test_wrong_places_are_refused(self):
        cases = [
            (0, "takes no --listen", {"listen": "127.0.0.1:0"}),
            (0, "takes no --next-link-peers", {"next_link_peers": "x"}),
            (0, "needs --peer", {"peer": None, "listen": "127.0.0.1:0"}),
            (1, "needs --next-link-peers", {"next_link_peers": None}),
            (1, "needs --peer", {"peer": None}),
            (1, "takes no --tokens", {"tokens": "1"}),
            (2, "takes no --peer", {"peer": "127.0.0.1:1"}),
            (2, "needs --link-key", {"link_key": None}),
            (2, "takes no --run", {"run": "5"}),
            (0, "--stage is 0, 1 or 2", {"stage": 3}),
            (0, "--max-new takes a whole number above 0", {"max_new": 0}),
            (0, "--tokens takes IDS", {"tokens": "1,x"}),
            (0, "with commas between, not 4294967296", {"tokens": "4294967295,4294967296"}),
            (0, "with commas between, not 4294967297", {"tokens": "1;4294967297"}),
            (0, "with commas between, not 1" + "0" * 24, {"tokens": "1" + "0" * 24}),
            (0, "--tokens has a prompt without ids: ,", {"tokens": "1;,;2"}),
            (0, "--tokens names no prompt", {"tokens": ";"}),
            (0, "--peer takes HOST:PORT", {"peer": "7611"}),
            (1, "--listen takes an address with a port", {"listen": "127.0.0.1:70000"}),
        ]
        for stage, message, changes in cases:
            with self.subTest(message=message, stage=stage):
                self.refused(stage, 64, message, **changes)

    def test_a_stranger_and_another_model_are_not_let_in(self):
        self.serve()
        err = self.refused(0, 3, "stage 1 is not there", link_key=self.keys[3], up_wait=2)
        self.assertNotIn("Traceback", err)
        other = self.root / "other"
        if not other.exists():
            other.mkdir()
            for file in self.ckpt.iterdir():
                if file.name != "config.json":
                    (other / file.name).symlink_to(file)
            (other / "config.json").write_text((self.ckpt / "config.json").read_text() + "\n")
        self.refused(0, 3, "pair_version_mismatch", ckpt=other, up_wait=2)
        self.assertEqual(self.ask()[:2], (0, self.whole))


if __name__ == "__main__":
    unittest.main(verbosity=2)
