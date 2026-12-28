"""Run the native CLI with CPU layers, real links and separate stage stores."""

import ctypes
import hashlib
import json
import os
import select
import shutil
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

if sys.version_info < (3, 11):
    sys.exit("advisor_pair_cli requires Python 3.11 or newer")

import ports

BINARY, KEYGEN, WINDOWS_BINARY = sys.argv[1:4]
del sys.argv[1:4]

TOKENIZER = Path(__file__).resolve().parent.parent / "server/qwen38_text/tokenizer.json"
STREAM = "RAGON_ADVISOR_STREAM_IDS"  # as dreamference/advisor/stage_generator.py sets it
PAIR, CHAIN = "RAGON_ADVISOR_WINDOWS_PAIR", "RAGON_ADVISOR_MAC_CHAIN"
OFF, PAIR_ON, CHAIN_ON = {PAIR: "0"}, {PAIR: "1"}, {CHAIN: "1"}
BATCHING = "RAGON_ADVISOR_BATCHING"
# One process, a two-stage split and a Mac chain: a split reads the checkpoint's config.json first.
SPLITS = ({}, {"--stage-cuts": "2"}, {"--stage-cuts": "2,3"})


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


class PairNumericOptions(unittest.TestCase):
    """A number is read in full before the checkpoint: the empty one here is what a good value gets to."""

    def run_option(self, option, value, **split):
        with tempfile.TemporaryDirectory() as checkpoint:
            options = {"--stage": "0", "--layers": "0-1", "--ckpt": checkpoint, **split, option: value}
            return subprocess.run(
                [BINARY, *(word for pair in options.items() for word in pair)],
                capture_output=True,
                text=True,
                timeout=5,
                env={**os.environ, **PAIR_ON, **CHAIN_ON},
            )

    def test_pair_rejects_malformed_max_seconds(self):
        for split in SPLITS:
            for value in ("0.25suffix", "1 ", "x", "", "nan", "inf", "-0.25", "1e999", "1e-999"):
                with self.subTest(split=split, value=value):
                    result = self.run_option("--max-seconds", value, **split)
                    self.assertEqual(
                        (result.returncode, result.stdout, result.stderr),
                        (64, "", f"ragon-glm53-pair: --max-seconds takes a finite number of seconds from 0, not {value}\n"),
                    )

    def test_pair_accepts_fractional_max_seconds(self):
        for split in SPLITS:
            for value in ("0.25", ".5", "0", "1e3", "1e300"):
                with self.subTest(split=split, value=value):
                    result = self.run_option("--max-seconds", value, **split)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("/config.json" if split else "no *.safetensors", result.stderr)

    def test_pair_rejects_malformed_whole_numbers(self):
        for option, value, code, says in (
            *(("--stage", v, 64, "--stage takes a whole number") for v in ("0x", "", "-1", "4294967296")),
            *(("--layers", v, 64, "--layers takes ") for v in ("0-1x", "0x-1", "0-", "0", "0-4294967297")),
            *(("--max-chunk", v, 64, "--max-chunk takes a whole number") for v in ("512x", "", "0", "-1", "4294967808")),
            *(("--max-context", v, 64, "--max-context takes a whole number") for v in ("2048x", "", "0", "4294969344")),
            *(("--up-wait", v, 64, "--up-wait takes a whole number") for v in ("8x", "0.5", "", "-1", "4294967304")),
            *(("--question-wait", v, 64, "--question-wait takes a whole number")
              for v in ("8x", "0.5", "", "-1", "4294967304")),
            *(("--stage-cuts", v, 2, "invalid stage cuts") for v in ("2x", "", "1,", "4294967298")),
        ):
            with self.subTest(option=option, value=value):
                result = self.run_option(option, value)
                self.assertEqual((result.returncode, result.stdout), (code, ""), result.stderr)
                self.assertIn(says, result.stderr)


class RunScript(unittest.TestCase):
    """runs/5559.sh in a small checkout, with stand-ins for git and ctest and the real CMake."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for name in ("checkout", "other"):
            (self.root / name / "runs").mkdir(parents=True)
            (self.root / name / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.22)\nproject(stand_in NONE)\nadd_custom_target(ragon-pair-cli-tests)\n"
            )
        shutil.copy(Path(__file__).resolve().parents[2] / "runs/5559.sh", self.root / "checkout/runs")
        (self.root / "bin").mkdir()
        for name, body in (("git", "echo 0123abc"), ("ctest", 'printf "%s\\n" "$SAID"; exit "$CODE"')):
            path = self.root / "bin" / name
            path.write_text(f"#!/bin/sh\n{body}\n")
            path.chmod(0o755)

    def prove(self, said="18: Ran 3 tests in 0.100s\n18: \n18: OK", code=0, build="build"):
        """Whether the script calls it a PASS, and all it wrote."""
        path = f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}"
        run = subprocess.run(
            ["bash", self.root / "checkout/runs/5559.sh", self.root / build],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
            env={**os.environ, "PATH": path, "SAID": said, "CODE": str(code), "CMAKE_ARGS": ""},
        )
        last = run.stdout.splitlines()[-1]
        self.assertRegex(last, r"^RUN-RESULT issue=5559 result=(PASS|FAIL) platform=\w+ head=0123abc needs=none$")
        self.assertEqual(run.returncode, int("result=FAIL" in last), run.stdout)
        return run.returncode == 0, run.stdout

    def test_passes_twice_in_its_own_build(self):
        for _ in range(2):
            passed, output = self.prove()
            self.assertTrue(passed, output)

    def test_exit_code_of_ctest_counts(self):
        passed, output = self.prove(code=8)
        self.assertFalse(passed, output)
        self.assertIn("18: Ran 3 tests in 0.100s\n18: \n18: OK\n", output)
        self.assertIn("ctest ended with exit code 8", output)

    def test_exactly_three_tests_pass(self):
        for ran, end in (("2 tests", "OK"), ("4 tests", "OK"), ("30 tests", "OK"), ("13 tests", "OK"),
                         ("3 tests", "OK (skipped=1)"), ("3 tests", "OK (expected failures=1)")):
            with self.subTest(ran=ran, end=end):
                passed, output = self.prove(f"18: Ran {ran} in 0.100s\n18: \n18: {end}")
                self.assertFalse(passed, output)
                self.assertIn("the three tests did not all pass", output)

    def test_build_of_another_checkout_is_refused(self):
        subprocess.run(
            ["cmake", "-S", self.root / "other", "-B", self.root / "foreign"],
            check=True, capture_output=True, timeout=60,
        )
        passed, output = self.prove(build="foreign")
        self.assertFalse(passed, output)
        self.assertIn("cannot configure", output)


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
        self, dirs, cuts, *, external=False, up_wait=8, shared=True, max_new=2, prompts=None
    ):
        """Return a function that starts one stage of the chain.

        Each start of a stage gets a port of its own (ports.free()), and the stage says when it listens there
        (listening()). So no number is used twice while a stage of this or another test answers there.
        """
        doors = {i: Door() for i in range(1, len(dirs))}
        for door in doors.values():
            self.stack.callback(door.close)
        bounds = [0, *cuts, 4]

        def launch(i, *extra, program=BINARY, switches=None, preexec_fn=None, stdout=subprocess.PIPE,
                   stderr=subprocess.PIPE):
            args = [
                program,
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
                args.extend(["--listen", f"127.0.0.1:{ports.free()}"])
            else:
                asked = ["--tokens", "1,2,3,4,5;1,2,3,4,5;1,2,3,4,5"]
                if prompts:
                    asked = ["--prompts", prompts, "--tokenizer", TOKENIZER, "--efforts", "low"]
                args.extend([*asked, "--max-new", str(max_new)])
            if i < len(dirs) - 1:
                args.extend(["--peer", doors[i + 1].address])
                if i:
                    args.extend(["--next-link-peers", str(self.keys[i + 1]) + ".pub"])
            if switches is None:
                switches = PAIR_ON if shared else OFF
            env = {k: v for k, v in os.environ.items() if k not in (PAIR, CHAIN, STREAM)}
            proc = subprocess.Popen(
                [*args, *extra],
                text=True,
                stdout=stdout,
                stderr=stderr,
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
        said = "".join(proc.stderr.read() for proc in self.stages if proc.stderr and not proc.stderr.closed)
        for proc in self.stages:
            proc.wait(timeout=5)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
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
        common += ["--listen", "localhost:1", "--link-key", self.keys[1]]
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

    def test_time_limit(self):
        """0 and a very large --max-seconds stop nothing; past the limit no answer starts, and the exit code is 4."""
        dirs = self.stores(2, "index")
        for value in ("0", "1e300"):
            with self.subTest(value=value):
                self.check_answers(self.start_chain(dirs, [2], extra={0: ["--max-seconds", value]}))
        rc, stdout, stderr = self.start_chain(dirs, [2], extra={0: ["--max-seconds", "1e-9"]})
        self.assertEqual((rc, stdout), (4, ""), stderr)
        self.assertIn("--max-seconds reached: 3 answers left", stderr)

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
            ({"FIXTURE_ADAPTER_ERROR": "usage"}, 75, "the GPU's dedicated memory and its use: not known"),
            ({"FIXTURE_HOST_ERROR": "1"}, 75, "available host memory: not known"),
            ({"FIXTURE_SYSTEM_ERROR": "1"}, 75, "available system commit: not known"),
            ({"FIXTURE_FREE_PAGES": str(10241 * 128 - 1)}, 75, "system commit:"),
            ({"FIXTURE_PROCESS_MIB": "10240"}, 75, "process commit:"),
        ]
        for stage, options in enumerate((
            ["--layers", "0-1", "--peer", "localhost:1", "--tokens", "1", "--max-new", "1"],
            ["--layers", "2-3", "--listen", "localhost:1"],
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

    def test_numeric_options_are_checked_before_load(self):
        launch = self.launcher(self.stores(2, "full"), [2], shared=False)
        cases = [(flag, value) for flag in ("--stage", "--max-chunk", "--max-context", "--up-wait")
                 for value in ("1x", "-1", "2147483648")]
        cases.extend([("--layers", "0x-1"), ("--layers", "0-1x"), ("--layers", "0-2147483648"),
                      ("--peer", "localhost:70000"), ("--listen", "localhost:5x")])
        for flag, value in cases:
            with self.subTest(flag=flag, value=value):
                proc = launch(int(flag == "--listen"), flag, value, switches={"FIXTURE_FORBID_LOAD": "1"})
                stdout, stderr = proc.communicate(timeout=10)
                self.assertEqual((proc.returncode, stdout), (64, ""), stderr)
                self.assertIn(flag, stderr)

    def test_bad_draft_without_batching(self):
        launch = self.launcher(self.stores(2, "full"), [2], shared=False)
        for value in ("bad", "99999999999999999999"):
            with self.subTest(value=value):
                proc = launch(0, "--draft", value, switches={BATCHING: "0"})
                stdout, stderr = proc.communicate(timeout=10)
                self.assertEqual((proc.returncode, stdout), (64, ""), stderr)
                self.assertEqual(stderr, f"ragon-glm53-pair: --draft takes a whole number from 0 to 64, not {value}\n")

    def test_conversations_needs_a_whole_count(self):
        launch = self.launcher(self.stores(2, "full"), [2], shared=False)
        for stage in range(2):
            for value in ("2x", "2.0", " 2", "+2", "-1", "", "0", "5", "99999999999999999999"):
                with self.subTest(stage=stage, value=value):
                    proc = launch(stage, "--conversations", value, switches={BATCHING: "1", "FIXTURE_FORBID_LOAD": "1"})
                    stdout, stderr = proc.communicate(timeout=10)
                    self.assertEqual((proc.returncode, stdout), (64, ""), stderr)
                    self.assertIn("--conversations", stderr)
                    self.assertIn(value, stderr)

    def test_conversations(self):
        # Three questions of 400 tokens: with two conversations the second starts before the first ends.
        count = 400
        opens = self.root / "driver-opens"
        result = self.start_chain(
            self.stores(2, "full"), [2], shared=False, max_new=count, extra={i: ["--conversations", "2"] for i in range(2)},
            switches={BATCHING: "1", "FIXTURE_DRIVER_PLACES": str(opens)},
        )
        self.assertEqual(result[0], 0, result[2])
        self.assertIn("(2 conversations", result[2])
        self.assertEqual(max(map(int, opens.read_text().splitlines())), 2, "simultaneously open on stage 0")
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
            (0, "0", "a whole number from 1 to 4"),
            (0, "5", "a whole number from 1 to 4"),
            (0, "2", "--conversations with --stage-cuts is refused"),
            (1, "5", "a whole number from 1 to 4"),
            (1, "2", "--conversations with --stage-cuts is refused"),
        ]:
            with self.subTest(stage=stage, value=value):
                self.assertIn(why, self.refused(launch, stage, "--conversations", value, code=64 if value in ("0", "5") else 2))
        launch = self.launcher(dirs, [2], shared=False)
        for switches in ({}, {BATCHING: "0"}):
            with self.subTest(switches=switches):
                for stage in range(2):
                    self.assertIn(
                        "requires [features] advisor_batching = true",
                        self.refused(launch, stage, "--conversations", "2", switches=switches),
                    )
        self.assertIn(
            "the ids of several answers would be mixed",
            self.refused(launch, 0, "--conversations", "2", switches={BATCHING: "1", STREAM: "1"}),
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
        self.check_stage_restart(3)

    def test_pair_accepts_its_restarted_half_within_the_wait(self):
        self.check_stage_restart(2)

    def check_stage_restart(self, stages):
        # The first middle stage stops for good in the middle of the second answer: it runs whenever the stage is killed.
        count = 40
        switches = CHAIN_ON if stages == 3 else OFF
        launch = self.launcher(self.stores(stages, "full"), [1, 3] if stages == 3 else [2],
                               shared=stages == 3, max_new=count, up_wait=20 if stages == 3 else 6)
        if stages == 3:
            last = launch(2, switches=switches)
            self.assertIn("stage 2 listening on port", self.listening(last))
        driver = launch(0, switches=switches)  # before the middle stage: it finds both through the same door
        held = self.root / "held"
        middle = launch(1, switches={**switches, "FIXTURE_HOLD_SECOND": str(held)})
        self.listening(middle)
        first = json.loads(driver.stdout.readline())
        limit = time.monotonic() + 15
        while not held.exists():
            self.assertLess(time.monotonic(), limit, "the second answer did not start")
            time.sleep(0.005)
        if stages == 2:
            # The first connection has already outlived its startup budget when this distinct outage begins.
            with self.assertRaises(subprocess.TimeoutExpired):
                driver.wait(timeout=6.2)
        middle.kill()
        middle.communicate(timeout=5)
        if stages == 2:
            with self.assertRaises(subprocess.TimeoutExpired, msg="the remaining question gave up during the restart"):
                driver.wait(timeout=1.5)
        self.assertIn("stage 1 listening on port", self.listening(launch(1, switches=switches)))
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
        if stages == 3:
            self.assertIsNone(last.poll(), "the last stage keeps running")

    def streaming_pair(self, max_new, **options):
        """Stage 1 of a pair, listening, and what starts any stage of it."""
        launch = self.launcher(self.stores(2, "full"), [2], shared=False, max_new=max_new, **options)
        self.opens, self.closes = self.root / "opens", self.root / "closes"
        last = launch(1, switches={**OFF, "FIXTURE_OPENS": str(self.opens), "FIXTURE_CLOSES": str(self.closes)})
        self.listening(last)
        return launch, last

    def check_free(self, more_than=0):
        """Wait until the last stage's model has closed every conversation it opened. Returns how many that were."""
        count = lambda log: len(log.read_text().splitlines()) if log.exists() else 0
        limit = time.monotonic() + 10
        while (opened := count(self.opens)) != (closed := count(self.closes)) and time.monotonic() < limit:
            time.sleep(0.01)
        self.assertEqual(closed, opened, "the last stage's model still holds a conversation")
        self.assertGreater(opened, more_than)
        return opened

    def full_pipe(self):
        """A pipe that takes no byte more until somebody reads: its ends, and how many bytes are in it."""
        reader, writer = os.pipe()
        self.stack.callback(os.close, reader)
        return reader, writer, self.fill(writer)

    @staticmethod
    def fill(writer):
        os.set_blocking(writer, False)
        size = 0
        for piece in (b"x" * 4096, b"x"):
            with suppress(BlockingIOError):
                while True:
                    size += os.write(writer, piece)
        os.set_blocking(writer, True)
        return size

    def ends(self, proc, limit=30):
        stdout, stderr = proc.communicate(timeout=limit)
        return proc.returncode, stdout.splitlines(), stderr

    def check_stream(self, lines, count, answers=3):
        """Each answer is its ids, one a line, and then its record, with exactly those ids."""
        self.assertEqual(len(lines), answers * (count + 1))
        for i in range(answers):
            *ids, record = map(json.loads, lines[i * (count + 1) : (i + 1) * (count + 1)])
            self.assertEqual(ids, self.expected(count))
            self.assertEqual((record["prompt_id"], record["ids"]), (f"t{i}", ids))

    def test_ids_are_out_while_the_answer_is_computed(self):
        """The second answer stops for good after its third token: those three are read by then, and the run ends there."""
        launch = self.launcher(self.stores(2, "full"), [2], shared=False, max_new=40)
        held = self.root / "held"
        last = launch(1, switches={**OFF, "FIXTURE_HOLD_SECOND": str(held)})
        self.listening(last)
        driver = launch(0, switches={STREAM: "1"})
        limit = threading.Timer(15, driver.kill)  # without them the read below would wait for the whole answer
        limit.start()
        lines = [driver.stdout.readline() for _ in range(40 + 1 + 3)]
        limit.cancel()
        self.assertEqual([json.loads(line or "null") for line in lines[41:]], self.expected(3))
        self.check_stream(lines[:41], 40, answers=1)
        self.assertIsNone(driver.poll(), "the answer is not complete")
        last.kill()
        rc, out, stderr = self.ends(driver)
        self.assertEqual((rc, out), (3, []), stderr)
        failed = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
        self.assertEqual([(f["prompt_id"], f["generated"]) for f in failed], [("t1", 3)], "no answer follows a failed one")

    def test_streamed_ids_are_the_records(self):
        launch, _ = self.streaming_pair(40)
        rc, lines, stderr = self.ends(launch(0, switches={STREAM: "1"}))
        self.assertEqual(rc, 0, stderr)
        self.check_stream(lines, 40)
        # Not asked for, or with a file for the whole answers: the records alone, as before.
        for switches in ({}, {STREAM: "0"}, {STREAM: ""}):
            with self.subTest(switches=switches):
                rc, lines, stderr = self.ends(launch(0, switches=switches))
                self.assertEqual((rc, [json.loads(line)["ids"] for line in lines]), (0, [self.expected(40)] * 3), stderr)
        file = self.root / "answers.jsonl"
        self.assertEqual(self.ends(launch(0, "--out", str(file), switches={STREAM: "1"}))[:2], (0, []))
        self.assertEqual([json.loads(line)["ids"] for line in file.read_text().splitlines()], [self.expected(40)] * 3)

    def test_a_split_streams_too(self):
        dirs = self.stores(3, "full")
        rc, stdout, stderr = self.start_chain(dirs, [1, 3], switches={**CHAIN_ON, STREAM: "1"})
        self.assertEqual(rc, 0, stderr)
        self.check_stream(stdout.splitlines(), 2)

    def test_a_slow_reader_holds_up_no_token(self):
        """Nobody reads until all three answers are computed: far more than a pipe holds."""
        count = 6000
        launch, _ = self.streaming_pair(count)
        driver = launch(0, switches={STREAM: "1"})
        limit = threading.Timer(60, driver.kill)
        limit.start()
        said = ""
        while "\nt2 " not in said and (line := driver.stderr.readline()):
            said += line
        limit.cancel()
        self.assertIn(f"5 prompt tokens, {count} generated", said.splitlines()[-1])
        rc, lines, stderr = self.ends(driver)
        self.assertEqual(rc, 0, said + stderr)
        self.check_stream(lines, count)

    def test_a_reader_that_is_gone_ends_the_answer(self):
        """The rest is not computed, and the last stage serves the next question at once."""
        count = 60000  # seconds of work
        launch, last = self.streaming_pair(count)
        driver = launch(0, switches={STREAM: "1"})
        self.assertEqual(json.loads(driver.stdout.readline()), self.expected(1)[0])
        driver.stdout.close()
        driver.wait(timeout=30)
        stderr = driver.stderr.read()
        self.assertEqual(driver.returncode, 3, stderr)
        [failure] = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
        self.assertEqual((failure["prompt_id"], failure["why"]), ("t0", "stage 0: nobody reads the answer any more"))
        self.assertLess(failure["generated"], count // 2)
        self.assertIsNone(last.poll())
        rc, lines, stderr = self.ends(launch(0, "--max-new", "4", switches={STREAM: "1"}))
        self.assertEqual(rc, 0, stderr)
        self.check_stream(lines, 4)

    def test_a_failed_close_is_said(self):
        """Either stage says that a closed conversation's memory may not be back: here the reader of its answer is gone."""
        launch = self.launcher(self.stores(2, "full"), [2], shared=False, max_new=60000)
        failing = {**OFF, "FIXTURE_FAILED_CLOSES": "1"}
        last = launch(1, switches=failing)
        self.listening(last)
        driver = launch(0, switches={**failing, STREAM: "1"})
        self.assertEqual(json.loads(driver.stdout.readline()), self.expected(1)[0])
        driver.stdout.close()
        driver.wait(timeout=30)
        line = "glm53 stage {}: conversation 1: its last work failed (no release)\n"
        self.assertIn(line.format(0), driver.stderr.read())
        limit = threading.Timer(15, last.kill)  # without the line the read below would wait for good
        limit.start()
        self.assertEqual(last.stderr.readline(), line.format(1))
        limit.cancel()

    def test_a_reader_that_is_gone_ends_every_conversation(self):
        """Two conversations and forty questions: the first answers find no reader, and the other questions are not asked."""
        launch, last = self.streaming_pair(400)
        questions = ";".join(["1,2,3,4,5"] * 40)
        driver = launch(0, "--tokens", questions, "--conversations", "2", switches={BATCHING: "1"})
        driver.stdout.close()
        driver.wait(timeout=30)
        stderr = driver.stderr.read()
        self.assertEqual(driver.returncode, 3, stderr)
        self.assertLess(stderr.count(" prompt tokens, "), 20, stderr)
        self.assertIsNone(last.poll())

    def test_reader_loss_cancels_the_long_sibling_and_queue(self):
        dirs = self.stores(2, "full")
        for directory in dirs:
            (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": 256}))
        launch = self.launcher(dirs, [2], shared=False, max_new=50000)
        last = launch(1, "--max-context", "2048")
        self.listening(last)
        # 256 ends immediately. A zero reaches the context limit unless the driver's cancellation reaches it first.
        opens = self.root / "opens"
        driver = launch(0, "--conversations", "2", "--tokens", "256;0;0;0;0;0", "--max-context", "2048",
                        switches={BATCHING: "1", "FIXTURE_OPENS": str(opens)})
        driver.stdout.close()
        driver.stdout = None
        _, stderr = driver.communicate(timeout=20)
        self.assertEqual(driver.returncode, 3, stderr)
        failures = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
        self.assertTrue(all(f["error"] == "cancelled" for f in failures), stderr)
        # The writer may discover EPIPE after the first worker has already taken its second question.
        self.assertLessEqual(len(opens.read_text().splitlines()), 3, stderr)
        self.assertIsNone(last.poll())

    def ends_by_itself(self, driver):
        try:
            driver.wait(timeout=25)
        except subprocess.TimeoutExpired:
            self.fail("stage 0 waits for its reader and keeps the model and the link")

    def computed(self, driver):
        """Wait until all three answers are computed. Returns what stage 0 said until then."""
        limit = threading.Timer(40, driver.kill)
        limit.start()
        said = ""
        while "\nt2 " not in said and (line := driver.stderr.readline()):
            said += line
        limit.cancel()
        return said

    def test_a_reader_that_reads_nothing_ends_the_run(self):
        """Its pipe stays open and full throughout: the program ends by itself, and the next caller is answered."""
        launch, last = self.streaming_pair(40)
        for stream in ("1", "0"):
            with self.subTest(stream=stream):
                reader, writer, _ = self.full_pipe()
                try:
                    driver = launch(0, switches={STREAM: stream, "FIXTURE_STREAM_STALL_S": "2"}, stdout=writer)
                finally:
                    os.close(writer)
                self.ends_by_itself(driver)
                stderr = driver.stderr.read()
                self.assertEqual(driver.returncode, 3, stderr)
                self.assertIn("ragon-glm53-pair: the caller read nothing for 2 s", stderr)
                self.assertEqual(stderr.count("5 prompt tokens, 40 generated"), 3, "every answer was computed")
                self.check_free()
                rc, lines, stderr = self.ends(launch(0, "--max-new", "4", switches={STREAM: "1"}))
                self.assertEqual(rc, 0, stderr)
                self.check_stream(lines, 4)
                self.assertIsNone(last.poll())
                os.fstat(reader)  # and the first reader is still there

    def test_a_late_reader_holds_no_model_and_no_link(self):
        """All is computed and nobody reads yet: the next caller has its answers first, then the late one all of its own."""
        launch, _ = self.streaming_pair(40)
        for stream in ("1", "0"):
            with self.subTest(stream=stream):
                freed = self.root / f"freed{stream}"
                reader, writer, junk = self.full_pipe()
                try:
                    driver = launch(0, switches={STREAM: stream, "FIXTURE_FREED": str(freed)}, stdout=writer)
                finally:
                    os.close(writer)
                said = self.computed(driver)
                self.assertIn("\nt2 ", said, "the last answer waits for the reader of the first")
                rc, lines, stderr = self.ends(launch(0, "--max-new", "4", switches={STREAM: "1"}))
                self.assertEqual(rc, 0, stderr)
                self.check_stream(lines, 4)
                self.assertTrue(freed.exists(), "stage 0 still holds its model")
                self.assertIsNone(driver.poll(), "stage 0 waits for its reader")
                data = b""
                while piece := os.read(reader, 1 << 16):
                    data += piece
                self.assertEqual(driver.wait(timeout=10), 0, driver.stderr.read())
                lines = data[junk:].decode().splitlines()
                if stream == "1":
                    self.check_stream(lines, 40)
                else:
                    self.assertEqual([json.loads(line)["ids"] for line in lines], [self.expected(40)] * 3)

    def test_boost_retry_with_unread_stderr(self):
        launch, _ = self.streaming_pair(2)
        reader, writer, filled = self.full_pipe()
        # A 64-byte plan needs one MiB, plus the 10,240 MiB reserve and 3,515 MiB cold.
        try:
            driver = launch(0, stderr=writer, switches={"FIXTURE_HOST_MIB": "13756", "FIXTURE_BOOST_CLEARS": "1"})
        finally:
            os.close(writer)
        ready, _, _ = select.select([driver.stdout], [], [], 8)
        self.assertTrue(ready, "stage never answered after the first memory retry with unread stderr")
        first = os.read(driver.stdout.fileno(), 1).decode()
        self.assertTrue(first, "stage stopped before answering")
        with os.fdopen(reader, "rb", closefd=False) as messages:
            self.assertEqual(messages.read(filled), b"x" * filled)
            rest, _ = driver.communicate(timeout=10)
            stderr = messages.read().decode()
        self.check_answers((driver.returncode, first + rest, stderr))
        notice = "memory guard: the kernel holds 8964 MiB back for now (a raised low watermark); the start waits up to 30 s for it"
        self.assertEqual(stderr.splitlines().count(notice), 1, stderr)

    # What gpu::own_memory says of each call that can fail (src/backend/hip/mem_info.cpp).
    ADAPTER_ERRORS = {
        "factory": "memory info: no DXGI factory",
        "adapter": "memory info: no DXGI adapter with the HIP device's LUID",
        "description": "memory info: the DXGI adapter description failed",
        "usage": "memory info: the adapter's dedicated usage is unreadable",
    }

    def windows_stage(self, dirs, stderr, **switches):
        """The last stage of a Windows pair, whose adapter answers as `switches` say."""
        return self.launcher(dirs, [2])(
            1, program=WINDOWS_BINARY, stderr=stderr, switches={**PAIR_ON, "FIXTURE_STREAM_STALL_S": "1", **switches})

    def assert_ends(self, stage, what):
        try:
            stage.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.fail(what)
        self.assertEqual(stage.returncode, 75)

    def test_an_adapter_that_cannot_be_read_refuses_the_stage(self):
        """The refusal and its cause come whole to a reader, and a stderr that nobody reads does not hold up the end."""
        dirs = self.stores(2, "pack")
        for call, cause in self.ADAPTER_ERRORS.items():
            with self.subTest(call=call, stderr="read"):
                stage = self.windows_stage(dirs, subprocess.PIPE, FIXTURE_ADAPTER_ERROR=call, FIXTURE_FORBID_LOAD="1")
                said = stage.communicate(timeout=15)[1]
                self.assertEqual(stage.returncode, 75, said)
                self.assertIn("refused: the GPU's dedicated memory and its use: not known", said)
                self.assertEqual(said.count(cause), 1, said)
            with self.subTest(call=call, stderr="full"):
                _, writer, _ = self.full_pipe()
                try:
                    stage = self.windows_stage(dirs, writer, FIXTURE_ADAPTER_ERROR=call, FIXTURE_FORBID_LOAD="1")
                finally:
                    os.close(writer)
                self.assert_ends(stage, "the start waits for somebody to read why the adapter cannot be read")

    def test_an_adapter_lost_while_the_stage_loads_ends_it(self):
        """The watchdog goes on whether or not anybody reads stderr, and says the cause to who does."""
        dirs = self.stores(2, "pack")
        for call, cause in self.ADAPTER_ERRORS.items():
            for full in (False, True):
                with self.subTest(call=call, stderr="full" if full else "read"):
                    loaded, lost = (self.root / f"{name}-{call}-{full}" for name in ("loaded", "lost"))
                    writer = self.full_pipe()[1] if full else subprocess.PIPE
                    try:
                        stage = self.windows_stage(
                            dirs, writer, FIXTURE_ADAPTER_ERROR=call, FIXTURE_ADAPTER_ERROR_FROM=str(lost),
                            RAGON_STANDIN_LOADED=str(loaded), RAGON_STANDIN_GO=str(self.root / "never"))
                    finally:
                        if full:
                            os.close(writer)
                    ports.wait_loaded(stage, loaded)
                    self.assertIsNone(stage.poll(), "the adapter was read at the start")
                    lost.touch()
                    self.assert_ends(stage, "the watchdog waits for somebody to read why the adapter cannot be read")
                    if not full:
                        said = stage.stderr.read()
                        self.assertIn("memory guard:", said)
                        self.assertEqual(said.count(cause), 1, said)

    def test_words_nobody_reads_hold_up_no_answer(self):
        """stderr is full from the start and never read: every answer arrives, and the run ends by itself."""
        launch, _ = self.streaming_pair(40)
        _, writer, _ = self.full_pipe()
        try:
            driver = launch(0, switches={STREAM: "1", "FIXTURE_STREAM_STALL_S": "2"}, stderr=writer)
        finally:
            os.close(writer)
        try:
            stdout, _ = driver.communicate(timeout=25)
        except subprocess.TimeoutExpired:
            self.fail("stage 0 waits for somebody to read its messages")
        self.assertEqual(driver.returncode, 0)
        self.check_stream(stdout.splitlines(), 40)

    def test_an_answer_that_fails_with_both_outputs_full_ends_the_run(self):
        """Nobody reads the answers or the messages any more when the last stage is lost."""
        launch, last = self.streaming_pair(60000)  # seconds of work, and far more than a pipe holds
        _, writer, _ = self.full_pipe()
        said, messages = os.pipe()
        self.stack.callback(os.close, said)
        try:
            driver = launch(0, switches={STREAM: "1", "FIXTURE_STREAM_STALL_S": "4"}, stdout=writer, stderr=messages)
            text = b""
            while b"stop set:" not in text or not text.endswith(b"\n"):
                self.assertTrue(piece := os.read(said, 4096), text)
                text += piece
            time.sleep(0.5)
            self.fill(messages)  # it writes no message while it computes
        finally:
            os.close(writer)
            os.close(messages)
        self.assertIsNone(driver.poll())
        last.kill()
        self.ends_by_itself(driver)
        self.assertEqual(driver.returncode, 3)

    def test_a_failed_answers_record_of_any_size_reaches_its_reader(self):
        """Its prompt id alone is larger than what may wait on stderr: 8 MiB."""
        names = [c * (9 << 20) for c in "abc"]
        prompts = self.root / "prompts.jsonl"
        question = [{"role": "user", "content": "hi"}]
        prompts.write_text("".join(json.dumps({"id": name, "messages": question}) + "\n" for name in names))
        launch, last = self.streaming_pair(60000, prompts=prompts, up_wait=1)

        def check(stderr, failed, left_out):
            records = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
            self.assertTrue([r["prompt_id"] for r in records] == failed, f"{len(records)} records, not {len(failed)}")
            told = [line for line in stderr.splitlines() if "messages left out" in line]
            text = "ragon-glm53-pair: messages left out because too many were unread or memory ran out: "
            self.assertEqual(told, [text + str(left_out)] if left_out else [])

        driver = launch(0, switches={STREAM: "1"})  # the last stage is lost inside the first answer
        self.assertTrue(driver.stdout.readline().strip().isdigit())
        last.kill()
        rc, _, stderr = self.ends(driver)
        self.assertEqual(rc, 3)
        check(stderr, names[:1], 0)
        freed = self.root / "freed"  # and it is away from the start, for three questions, and nobody reads yet
        driver = launch(0, switches={"FIXTURE_FREED": str(freed)})
        limit = time.monotonic() + 25
        while not freed.exists() and time.monotonic() < limit:
            time.sleep(0.05)
        self.assertTrue(freed.exists(), "stage 0 holds its model for the reader of its messages")
        self.assertIsNone(driver.poll(), "stage 0 waits for its reader")
        rc, out, stderr = self.ends(driver)
        self.assertEqual((rc, out), (3, []))
        check(stderr, names[:1], 2)  # two more records; "the link is still down" came once, before the first

    def test_a_reader_that_reads_a_little_gets_every_token(self):
        """Less than a page in all the time that ends the run of one that reads nothing, three times over."""
        count, stall = 600, 2
        launch, _ = self.streaming_pair(count)
        reader, writer, junk = self.full_pipe()
        try:
            driver = launch(0, switches={STREAM: "1", "FIXTURE_STREAM_STALL_S": str(stall)}, stdout=writer)
        finally:
            os.close(writer)
        start, data = time.monotonic(), b""
        while time.monotonic() < start + 3 * stall + 1:
            data += os.read(reader, 100)
            time.sleep(0.1)
        self.assertIsNone(driver.poll(), "a caller that reads is given up")
        while piece := os.read(reader, 1 << 16):
            data += piece
        self.assertEqual(driver.wait(timeout=10), 0, driver.stderr.read())
        self.check_stream(data[junk:].decode().splitlines(), count)

    def test_a_reader_that_reads_slowly_gets_every_token(self):
        """At most a page at a time, far longer than the program waits for one that reads nothing."""
        count, stall = 600, 3
        launch, _ = self.streaming_pair(count)
        reader, writer, junk = self.full_pipe()
        try:
            driver = launch(0, switches={STREAM: "1", "FIXTURE_STREAM_STALL_S": str(stall)}, stdout=writer)
        finally:
            os.close(writer)
        limit = threading.Timer(60, driver.kill)
        limit.start()
        data, start, running = bytearray(), time.monotonic(), None
        try:
            # Read at once, and slowly while the old bytes are in the way: the answers go in behind them, a page a read.
            while piece := os.read(reader, 4096):
                data.extend(piece)
                if time.monotonic() - start < 2 * stall:
                    time.sleep(0.375)
                if running is None and time.monotonic() - start > stall + 1:
                    running = driver.poll() is None
            driver.wait()
        finally:
            limit.cancel()
        self.assertEqual(driver.returncode, 0, driver.stderr.read())
        self.assertTrue(running, "the program did not have to wait for its reader past the stall limit")
        self.check_stream(data[junk:].decode().splitlines(), count)

    def test_a_stopped_stage_0_frees_the_last_stage(self):
        """Without the stream too: whoever stops a question ends stage 0, and the last stage's model closes it."""
        launch, last = self.streaming_pair(40)
        before = 0
        for switches in ({}, {STREAM: "1"}):
            with self.subTest(switches=switches):
                held = self.root / f"held{len(switches)}"
                driver = launch(0, switches={**switches, "FIXTURE_HOLD_SECOND": str(held)})
                limit = time.monotonic() + 15
                while not held.exists():
                    self.assertLess(time.monotonic(), limit, "the second answer did not start")
                    time.sleep(0.005)
                driver.kill()
                driver.wait(timeout=5)
                before = self.check_free(before + 1)
                rc, lines, stderr = self.ends(launch(0, "--max-new", "4"))
                self.assertEqual((rc, [json.loads(line)["ids"] for line in lines]), (0, [self.expected(4)] * 3), stderr)
                before = self.check_free(before)
                self.assertIsNone(last.poll())

    def taken(self, count, stage, address="127.0.0.1:{}", up_wait=8, before=(), **switches):
        """(launch, port, exit code, what it said) of a stage told to listen on a port that another program holds. The
        stages in `before` are started first."""
        cuts = {2: [2], 3: [1, 3]}[count]
        launch = self.launcher(self.stores(count, "full"), cuts, shared=count > 2, up_wait=up_wait)
        for other in before:
            self.listening(launch(other))
        with ports.held(ports.holder_of(address)) as port:
            env = {**(PAIR_ON if count > 2 else OFF), **switches}
            proc = launch(stage, "--listen", address.format(port), switches=env)
            _, stderr = proc.communicate(timeout=20)
        return launch, port, proc.returncode, stderr

    def test_a_taken_port_ends_the_stage(self):
        for name, count, stage, before in (("pair", 2, 1, ()), ("last", 3, 2, ()), ("middle", 3, 1, (2,))):
            for address in ("127.0.0.1:{}", "{}"):
                with self.subTest(stage=name, address=address):
                    freed = self.root / "freed"
                    _, port, code, said = self.taken(count, stage, address, before=before, FIXTURE_FREED=str(freed))
                    self.end_stages()
                    for directory in self.root.glob("stage*"):
                        shutil.rmtree(directory)
                    self.assertEqual(code, 2, said)
                    self.assertRegex(said, f"cannot listen on .* port {port}: .")
                    self.assertNotIn("listening on port", said)
                    self.assertFalse(freed.exists(), "a model was loaded")

    def test_a_taken_port_is_refused_with_what_to_do(self):
        _, _, _, said = self.taken(2, 1)
        self.assertRegex(said, ports.REMEDY)

    def test_a_taken_port_is_refused_before_the_load(self):
        _, port, _, said = self.taken(2, 1, FIXTURE_FORBID_LOAD="1")
        self.assertIn(f"port {port}", said)

    def test_the_port_is_held_while_the_model_loads(self):
        launch = self.launcher(self.stores(2, "full"), [2], shared=False)
        port, loaded, go = ports.free(), self.root / "loaded", self.root / "go"
        stage = launch(1, "--listen", f"127.0.0.1:{port}",
                       switches={**OFF, "RAGON_STANDIN_LOADED": str(loaded), "RAGON_STANDIN_GO": str(go)})
        ports.assert_held(stage, port, loaded, go)
        self.assertIn(f"listening on port {port}", self.listening(stage))
        self.assertEqual(launch(0).wait(timeout=15), 0)

    @unittest.skipUnless(sys.platform == "darwin", "elsewhere no other program gets the port during the load")
    def test_a_port_lost_during_the_load_ends_the_stage(self):
        launch = self.launcher(self.stores(2, "full"), [2], shared=False)
        port, loaded, go = ports.free(), self.root / "loaded", self.root / "go"
        stage = launch(1, "--listen", f"127.0.0.1:{port}",
                       switches={**OFF, "RAGON_STANDIN_LOADED": str(loaded), "RAGON_STANDIN_GO": str(go)})
        ports.wait_loaded(stage, loaded)
        with socket.create_server(("127.0.0.1", port)):
            go.touch()
            code, _, said = self.ended(stage)
        self.assertEqual(code, 2, said)
        self.assertRegex(said, f"cannot listen on 127.0.0.1 port {port}: .*in use")
        self.assertRegex(said, ports.REMEDY)

    def test_a_number_that_is_no_port_is_refused(self):
        """70000 is not the port 4464, for the stage that listens or for the one that dials."""
        launch = self.launcher(self.stores(2, "full"), [2], shared=False, up_wait=1)
        for stage, flag in ((1, "--listen"), (0, "--peer")):
            for port in ("65536", "70000", "-1", "80x", "0", ""):
                with self.subTest(flag=flag, port=port):
                    code, _, said = self.ended(launch(stage, flag, f"127.0.0.1:{port}"))
                    self.assertIsNotNone(code, said)
                    self.assertIn(code, (2, 64), said)
                    self.assertIn(flag, said)

    def ended(self, proc, limit=10):
        """(exit code, seconds, what it said); the code is None for a stage that listens, or is still there at the limit."""
        begin, said = time.monotonic(), ""
        timer = threading.Timer(limit, proc.kill)
        timer.start()
        for line in proc.stderr:
            said += line
            if "listening on port" in line:
                proc.kill()
        code = proc.wait()
        timer.cancel()
        return None if code == -9 else code, time.monotonic() - begin, said

    def test_no_free_port_ends_the_stage(self):
        launch = self.launcher(self.stores(2, "full"), [2], shared=False)
        with mock.patch.object(subprocess, "Popen", self.on_one_port):
            proc = launch(1, "--listen", f"127.0.0.1:{ports.ONLY}")
        code, _, said = self.ended(proc, 30)
        self.assertEqual(code, 2, said)
        self.assertIn(f"cannot listen on 127.0.0.1 port {ports.ONLY}: ", said)

    def on_one_port(self, argv, popen=subprocess.Popen, **options):
        with mock.patch.object(subprocess, "Popen", popen):
            argv = ports.one_port(argv)
        if not argv:
            self.skipTest("this system gives a test no network of its own")
        return popen(argv, **options)

    def test_the_other_half_ends_too(self):
        """Stage 1 cannot have its port: stage 0 says so and ends, whether the port's holder answers it or nobody does."""
        launch, _, code, said = self.taken(2, 1, up_wait=3)
        self.assertEqual(code, 2, said)
        with ports.held() as port:
            for peer in (f"127.0.0.1:{port}", launch(0).args[-1]):
                with self.subTest(peer=peer):
                    code, seconds, said = self.ended(launch(0, "--peer", peer, "--question-wait", "3"), 40)
                    self.assertEqual(code, 3, said)
                    self.assertIn("the link is still down after 3s: ", said)
                    print(f"stage 0 without its stage 1: exit {code} after {seconds:.1f} s of a wait of 3 s")

    def test_question_wait_is_independent_of_startup_wait(self):
        # The door stays reserved with no listener for the entire question.
        launch = self.launcher(self.stores(2, "full"), [2], shared=False, up_wait=90)
        driver = launch(0, "--tokens", "1,2,3", switches={**OFF, STREAM: "1"})
        try:
            code, answers, said = self.ends(driver, 40)
        except subprocess.TimeoutExpired as exc:
            self.assertIn(b"stop set:", exc.stderr or b"")
            self.fail("loaded stage held the question for more than 40 s without its peer")
        self.assertEqual((code, answers), (3, []), said)
        self.assertIn("the link is still down after 30s:", said)
        records = [json.loads(line) for line in said.splitlines() if line.startswith("{")]
        self.assertEqual(
            [(r["prompt_id"], r["error"], r["why"], r["generated"]) for r in records],
            [("t0", "advisor_peer_lost", "the pair is not connected", 0)],
        )

    def test_a_shorter_startup_wait_bounds_the_question_too(self):
        launch = self.launcher(self.stores(2, "full"), [2], shared=False, up_wait=2)
        code, seconds, said = self.ended(launch(0), 20)
        self.assertEqual(code, 3, said)
        self.assertIn("the link is still down after 2s: ", said)

    def check_outage(self, conversations):
        launch, port, code, said = self.taken(2, 1, up_wait=3)
        self.assertEqual(code, 2, said)
        self.assertIn(f"port {port}", said)
        begin = time.monotonic()
        driver = launch(0, "--question-wait", "3", "--conversations", str(conversations),
                        switches={**OFF, **({BATCHING: "1"} if conversations > 1 else {})})
        code, answers, said = self.ends(driver, 20)
        elapsed = time.monotonic() - begin
        self.assertEqual((code, answers), (3, []), said)
        records = [json.loads(line) for line in said.splitlines() if line.startswith("{")]
        self.assertCountEqual([(r["prompt_id"], r["error"], r["why"], r["generated"]) for r in records],
                              [(f"t{i}", "advisor_peer_lost", "the pair is not connected", 0) for i in range(3)])
        waits = [line for line in said.splitlines() if "the link is still down after 3s: " in line]
        self.assertEqual(len(waits), 1, f"one outage must be reported once, got {len(waits)} in {elapsed:.2f}s")
        self.assertGreaterEqual(elapsed, 2.8, "the driver gave up before its neighbour could return")
        self.assertLess(elapsed, 6, "three questions must share one 3s wait")

    def test_the_other_half_waits_once(self):
        self.check_outage(1)

    def test_concurrent_questions_share_the_outage(self):
        self.check_outage(2)

    def test_a_chain_without_its_middle_ends(self):
        """The last stage has loaded and listens when the middle one cannot have its port. Nobody will dial it."""
        launch = self.launcher(self.stores(3, "full"), [1, 3], up_wait=1)
        last = launch(2)
        self.assertIn("stage 2 listening on port", self.listening(last))
        deadline = time.monotonic() + 6
        with ports.held() as port:
            code, out, err = self.ends(launch(1, "--listen", f"127.0.0.1:{port}"))
        self.assertEqual((code, out), (2, []), err)
        self.assertIn(f"cannot listen on 127.0.0.1 port {port}", err)
        try:
            code = last.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            self.fail("the last stage is still there, with its model loaded, six times the start-up wait later")
        self.assertGreater(code, 0)

    def test_last_stage_accepts_a_slow_loading_middle(self):
        launch = self.launcher(self.stores(3, "full"), [1, 3])
        last = launch(2, "--up-wait", "1")
        self.assertIn("stage 2 listening on port", self.listening(last))
        loaded, go = self.root / "loading", self.root / "continue"
        middle = launch(1, switches={**PAIR_ON, "RAGON_STANDIN_LOADED": str(loaded), "RAGON_STANDIN_GO": str(go)})
        ports.wait_loaded(middle, loaded)
        with self.assertRaises(subprocess.TimeoutExpired, msg="the last stage ended during the middle stage's load"):
            last.wait(timeout=7)
        go.touch()
        self.assertIn("stage 1 listening on port", self.listening(middle))
        driver = launch(0)
        out, err = driver.communicate(timeout=15)
        self.check_answers((driver.returncode, out, err))

    def test_an_active_last_stage_outlives_the_startup_wait(self):
        launch = self.launcher(self.stores(3, "full"), [1, 3], max_new=40)
        last = launch(2, "--up-wait", "1", switches={**PAIR_ON, "FIXTURE_SLOW_STEPS": "1"})
        self.assertIn("stage 2 listening on port", self.listening(last))
        self.assertIn("stage 1 listening on port", self.listening(launch(1)))
        driver = launch(0, "--question-wait", "1", switches={**PAIR_ON, STREAM: "1"})
        first = driver.stdout.readline().strip()
        self.assertEqual(first, str(self.expected(1)[0]))
        with self.assertRaises(subprocess.TimeoutExpired, msg="the stage ended while generating"):
            last.wait(timeout=1.5)
        self.assertIsNone(driver.poll(), "the fixture must still be generating after the startup wait")
        code, lines, err = self.ends(driver)
        self.assertEqual(code, 0, err)
        self.check_stream([first, *lines], 40)
        self.assertIsNone(last.poll())

    def test_a_middle_stage_has_no_limit_of_its_own(self):
        """Stage 2 of four has stage 3 behind it: only the last one ends without the stage before it."""
        launch = self.launcher(self.stores(4, "full"), [1, 2, 3])
        last, middle = launch(3), launch(2, "--up-wait", "1")
        self.assertIn("stage 3 listening on port", self.listening(last))
        self.assertIn("stage 2 listening on port", self.listening(middle))
        with self.assertRaises(subprocess.TimeoutExpired, msg="a middle stage ended while stage 1 was away"):
            middle.wait(timeout=2.5)
        self.assertIn("stage 1 listening on port", self.listening(launch(1)))
        driver = launch(0)
        out, err = driver.communicate(timeout=15)
        self.check_answers((driver.returncode, out, err))

    def test_a_last_stage_takes_its_middle_again_after_any_time(self):
        launch = self.launcher(self.stores(3, "full"), [1, 3])
        last = launch(2, "--up-wait", "1")
        self.assertIn("stage 2 listening on port", self.listening(last))
        for restarted in (False, True):
            middle = launch(1)
            self.assertIn("stage 1 listening on port", self.listening(middle))
            driver = launch(0)
            out, err = driver.communicate(timeout=15)
            self.check_answers((driver.returncode, out, err))
            if not restarted:
                middle.kill()
                with self.assertRaises(subprocess.TimeoutExpired, msg="the last stage ended after it had served"):
                    last.wait(timeout=2.5)
        self.assertIsNone(last.poll())

    def test_another_row_width_than_the_loaded_one_is_refused(self):
        """The middle stage tells the next one its row's width before it loads."""
        launch = self.launcher(self.stores(3, "full"), [1, 3], up_wait=3)
        switches = {**PAIR_ON, "FIXTURE_ROW_BYTES": "8"}
        self.assertIn("stage 2 listening on port", self.listening(launch(2, switches=switches)))
        middle = launch(1, switches=switches)
        said = self.listening(middle)
        self.assertNotIn("listening on port", said, "it serves with another row width than it named")
        self.assertEqual(middle.wait(timeout=10), 2, said)
        self.assertIn("a row of the loaded model is 4 bytes, not the 8 ", said)

    def refused(self, launch, stage, *extra, code=2, **options):
        proc = launch(stage, *extra, **options)
        _, stderr = proc.communicate(timeout=10)
        self.assertEqual(proc.returncode, code, stderr)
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
