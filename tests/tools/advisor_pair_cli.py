"""Run the native CLI with CPU layers, real links and separate stage stores."""

import ctypes
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, suppress
from functools import partial
from pathlib import Path
from unittest import mock

BINARY, KEYGEN, WINDOWS_BINARY = sys.argv[1:4]
del sys.argv[1:4]

PAIR, CHAIN = "RAGON_ADVISOR_WINDOWS_PAIR", "RAGON_ADVISOR_MAC_CHAIN"
OFF, PAIR_ON, CHAIN_ON = {PAIR: "0"}, {PAIR: "1"}, {CHAIN: "1"}
BATCHING = "RAGON_ADVISOR_BATCHING"


def obey_file_modes(root):
    """In a child of root, before exec: give up reading files of any mode, on every system."""
    prctl = getattr(ctypes.CDLL(None), "prctl", None)
    # Linux: PR_CAPBSET_DROP of CAP_DAC_OVERRIDE and CAP_DAC_READ_SEARCH.
    if prctl and not any(prctl(24, right, 0, 0, 0) for right in (1, 2)):
        return
    try:
        for path in (root, *root.rglob("*")):
            os.chown(path, 65534, 65534)
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
    except PermissionError:
        pass  # This root has no such rights either; the test's own checks tell.


class Door:
    """A port the test owns, for a stage that others must name before it listens.

    Nobody else can bind it. Until it leads to a stage, a connection to it is refused or closed at once.
    """

    def __init__(self):
        self.own = socket.socket()
        self.own.bind(("127.0.0.1", 0))  # one address and not "localhost", which may be two; not shared
        self.port = None
        self.open = False

    @property
    def address(self):
        """The stage's own address once it listens, this door's before."""
        return f"127.0.0.1:{self.port or self.own.getsockname()[1]}"

    def lead_to(self, port):
        self.port = port
        if port and not self.open:
            self.open = True
            self.own.listen()
            threading.Thread(target=self._accept, daemon=True).start()

    def close(self):
        with suppress(OSError):
            self.own.shutdown(socket.SHUT_RDWR)
        self.own.close()

    def _accept(self):
        with suppress(OSError):  # closed
            while True:
                near = self.own.accept()[0]
                try:
                    far = socket.create_connection(("127.0.0.1", self.port or 0))
                except OSError:
                    near.close()
                    continue
                for a, b in ((near, far), (far, near)):
                    a.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    threading.Thread(target=self._pass, args=(a, b), daemon=True).start()

    @staticmethod
    def _pass(a, b):
        with suppress(OSError):
            while data := a.recv(1 << 16):
                b.sendall(data)
        for sock in (a, b):  # one end is gone: so is the other
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        a.close()


class StageCli(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stages = []  # every process started and not yet ended
        self.addCleanup(self.end_stages)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.keys = [self.root / f"key{i}" for i in range(4)]
        for key in self.keys:
            subprocess.run(
                [KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", "fixture", "-f", key],
                check=True,
                timeout=5,
            )

    def stores(self, count, layout):
        entries = []
        weight_map = {}
        # The three-stage topology owns [0], [1, 2], [3]. Two-stage stores own two layers each.
        bounds = {2: [0, 2, 4], 3: [0, 1, 3, 4], 4: [0, 1, 2, 3, 4]}[count]
        dirs = [self.root / f"stage{i}" for i in range(count)]
        for i, directory in enumerate(dirs):
            directory.mkdir()
            (directory / "config.json").write_text('{"num_hidden_layers":4}')
            name = (
                "model.safetensors"
                if layout == "full"
                else f"stage-{i}-00000.safetensors"
            )
            layers = range(4) if layout == "full" else range(bounds[i], bounds[i + 1])
            header = {}
            for offset, layer in enumerate(layers):
                tensor = f"model.language_model.layers.{layer}.fixture"
                header[tensor] = {
                    "dtype": "U8",
                    "shape": [1],
                    "data_offsets": [offset, offset + 1],
                }
                weight_map[tensor] = name
            encoded = json.dumps(header).encode()
            encoded += b" " * (-len(encoded) % 8)
            data = struct.pack("<Q", len(encoded)) + encoded + bytes(layers)
            (directory / name).write_bytes(data)
            entries.append(
                {"name": name, "half": i, "sha256": hashlib.sha256(data).hexdigest()}
            )
        for directory in dirs:
            if layout == "pack":
                (directory / "manifest.json").write_text(
                    json.dumps({"format": "ragon-advisor-i8-row-v1", "files": entries})
                )
            elif layout == "index":
                (directory / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": weight_map})
                )
        return dirs

    def launcher(
        self, dirs, cuts, *, external=False, up_wait=8, shared=True, max_new=2
    ):
        """Return a function that starts one stage of the chain.

        Each stage gets its port from the system as it starts to listen, and says which (listening()). So no other
        program can take it first, and no number is used twice while a stage of this or another test answers there.
        """
        doors = {i: Door() for i in range(1, len(dirs))}
        for door in doors.values():
            self.stack.callback(door.close)
        bounds = [0, *cuts, 4]

        def launch(i, *extra, switches=None, preexec_fn=None):
            args = [
                BINARY,
                "--ckpt",
                dirs[i],
                "--stage",
                str(i),
                "--layers",
                f"{bounds[i]}-{bounds[i + 1] - 1}",
                "--max-chunk",
                "2",
                "--link-key",
                self.keys[i],
                "--link-peers",
                str(self.keys[i - 1 if i else 1]) + ".pub",
                "--up-wait",
                str(up_wait),
            ]
            if shared:
                args.extend(["--stage-cuts", ",".join(map(str, cuts))])
            if external:
                args.extend(["--stage-manifest", self.root / "shared.json"])
            if i:
                doors[i].lead_to(None)
                args.extend(["--listen", "127.0.0.1:0"])
            else:
                args.extend(
                    [
                        "--tokens",
                        "1,2,3,4,5;1,2,3,4,5;1,2,3,4,5",
                        "--max-new",
                        str(max_new),
                    ]
                )
            if i < len(dirs) - 1:
                args.extend(["--peer", doors[i + 1].address])
                if i:
                    args.extend(["--next-link-peers", str(self.keys[i + 1]) + ".pub"])
            if switches is None:
                switches = PAIR_ON if shared else OFF
            env = {k: v for k, v in os.environ.items() if k not in (PAIR, CHAIN)}
            proc = subprocess.Popen(
                [*args, *extra],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**env, **switches},
                preexec_fn=preexec_fn,
            )

            proc.door = doors.get(i)
            self.stages.append(proc)
            return proc

        return launch

    def end_stages(self):
        """End every stage that still runs. Returns what the stages said, all but those whose words were read before."""
        for proc in self.stages:
            if proc.poll() is None:
                proc.kill()
        said = "".join(proc.stderr.read() for proc in self.stages if not proc.stderr.closed)
        for proc in self.stages:
            proc.wait(timeout=5)
            proc.stdout.close()
            proc.stderr.close()
        self.stages.clear()
        return said

    @staticmethod
    def listening(proc):
        """Wait until the stage listens, or has ended without. Returns what it said up to there.

        Whoever starts after this gets the stage's own address; who started before gets there through its door.
        """
        said = ""
        limit = threading.Timer(15, proc.kill)  # as long as a driver gets; a stage that is stuck ends and has said why
        limit.start()
        try:
            for line in proc.stderr:
                said += line
                if "listening on port" in line:
                    proc.door.lead_to(int(line.split()[-1]))
                    break
        finally:
            limit.cancel()
        return said

    def start_chain(
        self, dirs, cuts, *, stagger=False, switches=None, extra=None, **options
    ):
        """Run one chain to the driver's end. Its stages end with it: none is there when the next case starts."""
        start = self.launcher(dirs, cuts, **options)

        def launch(i):
            return start(i, *(extra or {}).get(i, []), switches=switches)

        if stagger:
            stages = [launch(1)]
            driver = launch(0)
            with self.assertRaises(
                subprocess.TimeoutExpired,
                msg="driver completed before the downstream stages started",
            ):
                driver.wait(timeout=1.5)
            stages.extend(launch(i) for i in range(2, len(dirs)))
            for stage in reversed(stages):
                self.listening(stage)
        else:
            for i in reversed(range(1, len(dirs))):
                self.listening(launch(i))
            driver = launch(0)
        stdout, stderr = driver.communicate(timeout=15)
        self.end_stages()
        return driver.returncode, stdout, stderr

    def check_answers(self, result):
        rc, stdout, stderr = result
        self.assertEqual(rc, 0, stderr)
        answers = [json.loads(line)["ids"] for line in stdout.splitlines()]
        self.assertEqual(answers, [self.expected(2)] * 3)

    @staticmethod
    def expected(count):
        # Each synthetic layer maps x to (x * (layer + 2) + layer + 1) modulo 257.
        tokens = []
        x = 5
        for _ in range(count):
            for layer in range(4):
                x = (x * (layer + 2) + layer + 1) % 257
            tokens.append(x)
        return tokens

    def test_a_stage_keeps_its_port_and_ends_with_its_case(self):
        """No other program gets a stage's port, and no stage of an earlier case is there to answer."""
        dirs = self.stores(2, "full")
        launch = self.launcher(dirs, [2], shared=False)

        def assert_owned(when, address):
            host, port = address.split(":")
            for reuse in (0, 1):  # 1: as a server does that starts again on its old port
                with self.subTest(when=when, reuse=reuse), socket.socket() as other, self.assertRaises(OSError):
                    other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, reuse)
                    other.bind((host, int(port)))
                    other.listen()

        stage = launch(1)
        door = stage.door.address
        assert_owned("before the stage listens", door)
        self.listening(stage)
        self.assertNotEqual(stage.door.address, door)
        assert_owned("while the stage listens", stage.door.address)
        assert_owned("while the stage listens, its door", door)
        self.end_stages()
        started = []
        real = subprocess.Popen

        def recorded(*args, **kwargs):
            started.append(real(*args, **kwargs))
            return started[-1]

        with mock.patch.object(subprocess, "Popen", recorded):
            self.check_answers(self.start_chain(dirs, [2], shared=False))
        self.assertEqual([proc.poll() is None for proc in started], [False, False], "a stage outlived its case")

    def test_preflight_only(self):
        dirs = self.stores(2, "pack")
        common = [BINARY, "--ckpt", dirs[1], "--stage", "1", "--layers", "2-3"]
        common += ["--listen", "localhost:0", "--link-key", self.keys[1]]
        common += ["--link-peers", f"{self.keys[0]}.pub", "--preflight-only"]
        env = {**os.environ, "RAGON_ADVISOR_WINDOWS_PAIR": "1"}
        # A stage that went on to load would listen until the timeout.
        # The fixture's 64 bytes, and on a box with free pages in lists per CPU the 1,214 MiB they grow by.
        for lists, plan in (({}, "0.00"), ({"FIXTURE_CPU_LISTS": "1"}, "1.19")):
            run = subprocess.run(
                [*common, "--stage-cuts", "2"], env={**env, **lists}, capture_output=True, text=True, timeout=10
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn(f"stage 1: plans {plan} GiB", run.stderr)
            self.assertNotIn("loaded", run.stderr)
        run = subprocess.run(common, env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertIn("--preflight-only needs shared stage cuts", run.stderr)

    def test_token_ids_are_whole_and_fit(self):
        """An id past 32 bits was answered as another one: refused by name, and so is a prompt without ids."""
        launch = self.launcher(self.stores(2, "index"), (2,))
        ids = "--tokens takes IDS[;IDS...], whole numbers up to 4294967295 with commas between, not "
        for tokens, code, says in (
            ("0,4294967295", 0, "stage 0: plans"),
            ("4294967295,4294967296", 64, ids + "4294967296"),
            ("1;4294967297", 64, ids + "4294967297"),
            ("1" + "0" * 24, 64, ids + "1" + "0" * 24),
            ("1,-1", 64, ids + "-1"),
            ("1x", 64, ids + "1x"),
            ("1;,;2", 64, "--tokens has a prompt without ids: ,"),
            (",", 64, "--tokens has a prompt without ids: ,"),
            (";", 64, "--tokens names no prompt"),
        ):
            with self.subTest(tokens=tokens):
                proc = launch(0, "--tokens", tokens, "--preflight-only")
                out, stderr = proc.communicate(timeout=10)
                self.assertEqual((proc.returncode, out), (code, ""), stderr)
                self.assertIn(says, stderr)

    def test_a_number_that_does_not_fit_is_refused(self):
        """--max-new 4294967297 answered with one token: refused before anything loads, and the option is named."""
        launch = self.launcher(self.stores(2, "index"), (2,))
        new, draft = "a whole number from 0 to 4294967295", "a whole number from 0 to 64"
        for stage, option, value, takes in (
            *((0, "--max-new", v, new) for v in ("4294967296", "4294967297", "-1", "5x", "x", "")),
            *((i, "--draft", v, draft) for i in (0, 1) for v in ("4294967297", "4294967296", "65", "-1", "3x", "")),
        ):
            with self.subTest(stage=stage, option=option, value=value):
                proc = launch(stage, option, value, "--preflight-only")
                out, stderr = proc.communicate(timeout=10)
                self.assertEqual((proc.returncode, out), (64, ""), stderr)
                self.assertEqual(stderr, f"ragon-glm53-pair: {option} takes {takes}, not {value}\n")
        proc = launch(0, "--max-new", "4294967295", "--draft", "0", "--preflight-only")
        out, stderr = proc.communicate(timeout=10)
        self.assertEqual((proc.returncode, out), (0, ""), stderr)

    def test_answer_file_is_read_before_the_load(self):
        """An --out this run cannot read may hold another run's answers: refused, as those answers are."""
        out = self.root / "answers.jsonl"
        row = '{"prompt_id":"0","effort":"max","run":{"build":"another"}}\n'
        launch = self.launcher(self.stores(2, "index"), (2,))

        def run(text, mode):
            if out.exists():
                out.chmod(0o600)
            out.write_text(text)
            out.chmod(mode)
            setup = partial(obey_file_modes, self.root) if os.geteuid() == 0 else None
            proc = launch(0, "--out", out, "--preflight-only", preexec_fn=setup)
            _, stderr = proc.communicate(timeout=5)
            out.chmod(0o600)
            self.assertEqual(out.read_text(), text)
            return proc.returncode, stderr

        code, stderr = run("", 0o600)
        self.assertEqual(code, 0, stderr)
        self.assertIn("stage 0: plans", stderr)
        code, stderr = run(row, 0o600)
        self.assertEqual(code, 5, stderr)
        self.assertIn("holds another run's answers", stderr)
        for text in (row, ""):
            code, stderr = run(text, 0o200)
            self.assertEqual(code, 2, stderr)
            self.assertIn(f"cannot open {out} to read and append", stderr)
            self.assertNotIn("stage 0: plans", stderr)

    def test_weight_form(self):
        """bf16 (the default) and w8 answer differently: neither resumes the other's file, a mixed pair never pairs."""
        dirs = self.stores(2, "full")
        out = self.root / "answers.jsonl"
        result = self.start_chain(dirs, [2], shared=False, extra={0: ["--out", out]})
        self.assertEqual(result[0], 0, result[2])
        text = out.read_text()
        self.assertEqual([json.loads(line)["run"]["weights"] for line in text.splitlines()], ["bf16"] * 3)
        launch = self.launcher(dirs, [2], shared=False, up_wait=1)
        forbid = {**OFF, "FIXTURE_FORBID_LOAD": "1"}
        # The same form passes the file and goes on to the load; the other one stops before the memory plan.
        for form, code, message in (("bf16", 2, "unexpected stage load"), ("w8", 5, "holds another run's answers")):
            with self.subTest(form=form):
                proc = launch(0, "--out", out, "--weights", form, switches=forbid)
                _, stderr = proc.communicate(timeout=5)
                self.assertEqual(proc.returncode, code, stderr)
                self.assertIn(message, stderr)
                self.assertEqual("stage 0: plans" in stderr, form == "bf16", stderr)
                self.assertEqual(out.read_text(), text)
        for shared in (False, True):
            for forms in (("w8", None), (None, "w8"), ("w8", "w8")):  # None: started without --weights
                with self.subTest(shared=shared, forms=forms):
                    extra = {i: ["--weights", form] for i, form in enumerate(forms) if form}
                    result = self.start_chain(dirs, [2], shared=shared, extra=extra, up_wait=1)
                    if forms[0] == forms[1]:
                        self.check_answers(result)
                        continue
                    self.assertEqual(result[0], 3, result[2])
                    self.assertFalse(result[1].strip())
                    self.assertIn("model manifest", result[2])

    def test_weight_form_chain(self):
        """Every stage of a chain holds one form: an odd one, wherever it stands, ends the run with no session open."""
        for cuts in ([1, 3], [1, 2, 3]):
            count = len(cuts) + 1
            self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
            dirs = self.stores(count, "full")
            opens, out = self.root / "opens", self.root / "answers.jsonl"
            on = {**CHAIN_ON, "FIXTURE_OPENS": str(opens)}
            w8 = {i: ["--weights", "w8"] for i in range(count)}
            with self.subTest(cuts=cuts, forms="all w8"):
                extra = {**w8, 0: [*w8[0], "--out", out]}
                result = self.start_chain(dirs, cuts, switches=on, extra=extra)
                self.assertEqual(result[0], 0, result[2])
                answers = [json.loads(line) for line in out.read_text().splitlines()]
                self.assertEqual([a["ids"] for a in answers], [self.expected(2)] * 3)
                self.assertEqual({(a["run"]["weights"], tuple(a["run"]["stage_cuts"])) for a in answers},
                                 {("w8", tuple(cuts))})
                self.assertEqual(len(opens.read_text().splitlines()), 3 * count)
            with self.subTest(cuts=cuts, resume="bf16"):
                proc = self.launcher(dirs, cuts, up_wait=1)(0, "--out", out, switches=on)
                _, stderr = proc.communicate(timeout=5)
                self.assertEqual(proc.returncode, 5, stderr)
                self.assertIn("holds another run's answers", stderr)
            opens.unlink(missing_ok=True)
            for odd in range(count):
                for others, form in (("bf16", "w8"), ("w8", "bf16")):
                    with self.subTest(cuts=cuts, odd=odd, form=form):
                        launch = self.launcher(dirs, cuts, up_wait=1)
                        said, there = "", True
                        for i in reversed(range(count)):  # each once the next one listens, until one was refused
                            stage = launch(i, "--weights", form if i == odd else others, switches=on)
                            if i and there:
                                words = self.listening(stage)
                                there = "listening on port" in words
                                said += words
                        stdout, driver = stage.communicate(timeout=15)
                        self.assertNotEqual(stage.returncode, 0, driver)
                        self.assertFalse(stdout.strip())
                        said += driver + self.end_stages()
                        self.assertIn("model manifest", said)
                        self.assertFalse(opens.exists(), "a session was opened")

    def test_the_memory_reading_is_the_tests_own(self):
        """What other programs hold on this machine decides no case here: the program reads what the test gives it."""
        dirs = self.stores(3, "full")
        pair, chain = self.launcher(dirs[:2], [2]), self.launcher(dirs, [1, 3])
        # A 64-byte plan rounds up to one MiB. The chain keeps 16 GiB free on a Mac; elsewhere a stage keeps 10 GiB.
        kept = 16384 if sys.platform == "darwin" else 10240
        for launch, last, switches, reserve in ((pair, 1, PAIR_ON, 10240), (chain, 2, CHAIN_ON, kept)):
            for free, code in ((reserve, 75), (reserve + 1, 0)):
                with self.subTest(switches=switches, free=free):
                    reading = {"FIXTURE_HOST_MIB": str(free)}
                    stage = launch(last, "--preflight-only", switches={**switches, **reading})
                    _, stderr = stage.communicate(timeout=10)
                    self.assertEqual(stage.returncode, code, stderr)
                    if code:
                        self.assertIn(f"must leave {reserve} MiB available, but only {free} MiB is available: "
                                      "short by 1 MiB", stderr)

    def test_windows_memory_preflight(self):
        dirs = self.stores(2, "pack")
        # A 64-byte plan rounds up to one MiB. The fake system reports 8 KiB pages.
        cases = [
            ({}, 0, "plans 0.00 GiB"),
            ({"FIXTURE_GPU_MIB": "98048"}, 0, "plans 0.00 GiB"),
            ({"FIXTURE_GPU_MIB": "98047"}, 75, "dedicated GPU memory: the adapter has 98047 MiB"),
            ({"FIXTURE_GPU_MIB": "-1"}, 75, "the GPU's dedicated memory and its use: not known"),
            ({"FIXTURE_HOST_ERROR": "1"}, 75, "available host memory: not known"),
            ({"FIXTURE_SYSTEM_ERROR": "1"}, 75, "available system commit: not known"),
            ({"FIXTURE_FREE_PAGES": str(10241 * 128 - 1)}, 75, "system commit:"),
            ({"FIXTURE_PROCESS_MIB": "10240"}, 75, "process commit:"),
        ]
        for stage, options in enumerate((
            ["--layers", "0-1", "--peer", "localhost:1", "--tokens", "1", "--max-new", "1"],
            ["--layers", "2-3", "--listen", "localhost:0"],
        )):
            cmd = [WINDOWS_BINARY, "--ckpt", dirs[stage], "--stage", str(stage), "--stage-cuts", "2",
                   "--link-key", self.keys[stage], "--link-peers", f"{self.keys[1-stage]}.pub", *options]
            for readings, code, reason in cases:
                env = {**os.environ, "RAGON_ADVISOR_WINDOWS_PAIR": "1", "FIXTURE_FORBID_LOAD": "1", **readings}
                for flags in ([["--preflight-only"], []] if code else [["--preflight-only"]]):
                    with self.subTest(stage=stage, readings=readings, flags=flags):
                        run = subprocess.run(
                            [*cmd, *flags], env=env,
                            capture_output=True, text=True, timeout=10,
                        )
                        self.assertEqual(run.returncode, code, run.stderr)
                        self.assertIn(reason, run.stderr)
                        if "the adapter has" in reason:
                            self.assertIn("Set the dedicated GPU memory to 96 GiB", run.stderr)
                        if reason in ("system commit:", "process commit:"):
                            self.assertIn("short by 1 MiB", run.stderr)
                            self.assertEqual("page file" in run.stderr, reason == "system commit:")
                        if reason == "system commit:":
                            # 30,720 MB now, 1 MiB short, 2,048 MiB to spare, in whole GiB.
                            self.assertIn("The page file is 30720 MB now", run.stderr)
                            self.assertIn("System, Advanced system settings, Performance, Settings, Advanced, "
                                          "Virtual memory, Change", run.stderr)
                            self.assertIn("does not grow in time for this load", run.stderr)
                            self.assertIn("enter 33792 MB as both the initial and the maximum size", run.stderr)

    def test_legacy_pair(self):
        result = self.start_chain(self.stores(2, "full"), [2], shared=False)
        self.check_answers(result)
        run = json.loads(result[1].splitlines()[0])["run"]
        self.assertNotIn("stage_cuts", run)
        self.assertEqual(set(run["ckpt"]), {"digest", "revision"})

    def test_conversations(self):
        # Three questions of 400 tokens: with two conversations the second starts before the first ends.
        count = 400
        result = self.start_chain(
            self.stores(2, "full"), [2], shared=False, max_new=count, extra={i: ["--conversations", "2"] for i in range(2)},
            switches={BATCHING: "1"},
        )
        self.assertEqual(result[0], 0, result[2])
        self.assertIn("(2 conversations", result[2])
        answers = {a["prompt_id"]: a for a in map(json.loads, result[1].splitlines())}
        self.assertEqual(sorted(answers), ["t0", "t1", "t2"])
        for answer in answers.values():
            self.assertEqual(answer["ids"], self.expected(count))
        ends = {i: a["start_ms"] + a["prefill_ms"] + a["decode_ms"] for i, a in answers.items()}
        self.assertLess(answers["t1"]["start_ms"], ends["t0"])
        self.assertLess(answers["t0"]["start_ms"], ends["t1"])
        self.assertGreaterEqual(answers["t2"]["start_ms"], min(ends["t0"], ends["t1"]) - 1)

    def test_conversations_refused(self):
        dirs = self.stores(2, "full")
        launch = self.launcher(dirs, [2])
        for stage, value, why in [
            (0, "0", "takes 1 to 4"),
            (0, "5", "takes 1 to 4"),
            (0, "2", "--conversations with --stage-cuts is refused"),
            (1, "5", "takes 1 to 4"),
            (1, "2", "--conversations with --stage-cuts is refused"),
        ]:
            with self.subTest(stage=stage, value=value):
                self.assertIn(why, self.refused(launch, stage, "--conversations", value))
        launch = self.launcher(dirs, [2], shared=False)
        for switches in ({}, {BATCHING: "0"}):
            with self.subTest(switches=switches):
                for stage in range(2):
                    self.assertIn(
                        "requires [features] advisor_batching = true",
                        self.refused(launch, stage, "--conversations", "2", switches=switches),
                    )

    def test_disjoint_pack(self):
        self.check_answers(self.start_chain(self.stores(2, "pack"), [2]))

    def test_external_pack(self):
        dirs = self.stores(3, "pack")
        (dirs[0] / "manifest.json").rename(self.root / "shared.json")
        for directory in dirs[1:]:
            (directory / "manifest.json").unlink()
        self.check_answers(self.start_chain(dirs, [1, 3], external=True))

    def test_disjoint_index(self):
        self.check_answers(self.start_chain(self.stores(3, "index"), [1, 3]))

    def test_staggered_start(self):
        self.check_answers(
            self.start_chain(self.stores(4, "full"), [1, 2, 3], stagger=True)
        )

    def test_middle_stage_restart(self):
        # The first middle stage stops for good in the middle of the second answer: it runs whenever the stage is killed.
        count = 40
        launch = self.launcher(self.stores(3, "full"), [1, 3], max_new=count, up_wait=20)
        last = launch(2, switches=CHAIN_ON)
        self.listening(last)
        driver = launch(0, switches=CHAIN_ON)  # before the middle stage: it finds both through the same door
        held = self.root / "held"
        middle = launch(1, switches={**CHAIN_ON, "FIXTURE_HOLD_SECOND": str(held)})
        self.listening(middle)
        first = json.loads(driver.stdout.readline())
        limit = time.monotonic() + 15
        while not held.exists():
            self.assertLess(time.monotonic(), limit, "the second answer did not start")
            time.sleep(0.005)
        middle.kill()
        middle.communicate(timeout=5)
        self.listening(launch(1, switches=CHAIN_ON))
        stdout, stderr = driver.communicate(timeout=45)
        self.assertEqual(driver.returncode, 3, stderr)
        failed = [
            json.loads(line) for line in stderr.splitlines() if line.startswith("{")
        ]
        self.assertEqual(
            [(f["prompt_id"], f["error"]) for f in failed],
            [("t1", "advisor_peer_lost")],
        )
        self.assertGreater(failed[0]["generated"], 0)
        self.assertLess(failed[0]["generated"], count)
        answers = [first, *map(json.loads, stdout.splitlines())]
        self.assertEqual([a["prompt_id"] for a in answers], ["t0", "t2"])
        for answer in answers:
            self.assertEqual(answer["ids"], self.expected(count))
        self.assertIsNone(last.poll(), "the last stage keeps running")

    def refused(self, launch, stage, *extra, **options):
        proc = launch(stage, *extra, **options)
        _, stderr = proc.communicate(timeout=10)
        self.assertEqual(proc.returncode, 2, stderr)
        return stderr

    def test_switches(self):
        dirs = self.stores(3, "full")
        for switches in ({}, OFF, {**OFF, CHAIN: "0"}):
            launch = self.launcher(dirs, [1, 3])
            for stage in range(3):
                with self.subTest(switches=switches, stage=stage):
                    self.assertIn(
                        "[features] advisor_windows_pair = true",
                        self.refused(launch, stage, switches=switches),
                    )
        for switches in ({**PAIR_ON, CHAIN: "0"}, CHAIN_ON, {**PAIR_ON, **CHAIN_ON}):
            with self.subTest(switches=switches):
                self.check_answers(self.start_chain(dirs, [1, 3], switches=switches))

    def test_split_refuses_drafts(self):
        launch = self.launcher(self.stores(2, "full"), [2])
        for stage in range(2):
            with self.subTest(stage=stage):
                self.assertIn("--draft with --stage-cuts is refused", self.refused(launch, stage, "--draft", "1"))

    def test_chain_switch_leaves_one_cut_alone(self):
        dirs = self.stores(2, "full")
        launch = self.launcher(dirs, [2])
        for stage in range(2):
            with self.subTest(stage=stage):
                self.assertIn(
                    "[features] advisor_windows_pair = true",
                    self.refused(launch, stage, switches=CHAIN_ON),
                )

    def direct_links(self, last):
        """Each option that names a direct link between the ends, as {stage: options}."""
        return (
            {last: ["--peer", "localhost:1"]},
            {last: ["--next-link-peers", str(self.keys[0]) + ".pub"]},
            {0: ["--listen", "localhost:0"]},
        )

    def test_mac_chain_has_no_direct_return_link(self):
        launch = self.launcher(self.stores(3, "full"), [1, 3])
        for switches in (CHAIN_ON, {**PAIR_ON, **CHAIN_ON}):
            for extra in self.direct_links(2):
                for stage, option in extra.items():
                    with self.subTest(switches=switches, stage=stage, option=option[0]):
                        self.assertIn(
                            "answers through its predecessor",
                            self.refused(launch, stage, *option, switches=switches),
                        )

    def test_other_splits_ignore_unused_endpoints(self):
        # One cut never is the Mac chain, whatever its switch says; more cuts are not while it is off.
        dirs = self.stores(3, "full")
        for cuts, switches in (
            ([2], PAIR_ON),
            ([2], {**PAIR_ON, **CHAIN_ON}),
            ([1, 3], PAIR_ON),
            ([1, 3], {**PAIR_ON, CHAIN: "0"}),
        ):
            stores = dirs[: len(cuts) + 1]
            for extra in self.direct_links(len(cuts)):
                with self.subTest(cuts=cuts, switches=switches, extra=extra):
                    self.check_answers(
                        self.start_chain(stores, cuts, switches=switches, extra=extra)
                    )

    def test_bad_local_shard(self):
        dirs = self.stores(2, "pack")
        next(dirs[0].glob("*.safetensors")).write_bytes(b"damaged")
        rc, _, stderr = self.start_chain(dirs, [2])
        self.assertEqual(rc, 2, stderr)
        self.assertIn("checkpoint hash mismatch", stderr)

    def test_different_whole_manifest(self):
        dirs = self.stores(2, "pack")
        path = dirs[1] / "manifest.json"
        data = json.loads(path.read_text())
        data["files"][0]["sha256"] = "0" * 64
        path.write_text(json.dumps(data))
        rc, stdout, stderr = self.start_chain(dirs, [2], up_wait=1)
        self.assertEqual(rc, 3, stderr)
        self.assertFalse(stdout.strip())
        self.assertIn("model manifest", stderr)


if __name__ == "__main__":
    unittest.main()
