"""Run the packed advisor's box scripts with stand-ins for python and ctest.

    python3 test_advisor_packed_scripts.py STANDIN      (ctest: advisor_packed_scripts)

STANDIN is the built tests/program_standin.cpp, which says what a stand-in's lines mean. On Windows the scripts run in
Windows PowerShell, which every Windows has, and elsewhere in pwsh. Without one the test ends with 77: skipped.
"""

import hashlib
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
WINDOWS = os.name == "nt"
POWERSHELL = shutil.which("powershell" if WINDOWS else "pwsh")
STANDIN = Path(sys.argv.pop(1)).resolve()


class PackedScriptsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.calls = self.root / "calls"

    def powershell(self, script, *args, **programs):
        """A program is what its stand-in does, bytes that cannot start, or None when it is not installed."""
        bin_ = self.root / "bin"
        shutil.rmtree(bin_, ignore_errors=True)
        bin_.mkdir()
        for name, body in programs.items():
            if body is None:
                continue
            if isinstance(body, str):
                (self.root / f"{name}.does").write_bytes(body.encode())
                body = STANDIN.read_bytes()
            program = bin_ / (name + ".exe" * WINDOWS)
            program.write_bytes(body)
            program.chmod(0o700)
        run = [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
        return subprocess.run(
            [*run, SCRIPTS / script, *args],
            env={**os.environ, "PATH": str(bin_), "STANDIN": str(self.root)},
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def half(self, body, *args):
        pack, work = self.root / "pack", self.root / "work"
        pack.mkdir(exist_ok=True)
        work.mkdir(exist_ok=True)
        (pack / "manifest.json").write_text("{}")
        pin = hashlib.sha256(b"{}").hexdigest()
        settings = ["-Stage", "1", "-Build", self.root, "-Pin", pin, "-Work", work]
        settings += ["-Half", pack, "-Reference", "r", "-ReferencePin", "p"]
        return self.powershell("advisor_packed_half.ps1", *settings, *args, python=body)

    def pair(self, body, stage, port, *args, **files):
        """`body` is the pair program's; the inventory passes unless files name another exit code for it."""
        pack, work = self.root / files.pop("pack", "pack"), self.root / "a work"
        pack.mkdir(exist_ok=True)
        (pack / "manifest.json").write_text("{}")
        inventory, end = files.pop("inventory", 0), files.pop("end", "")
        pin = files.pop("pin", hashlib.sha256(b"{}").hexdigest())
        jobs = '{"id":1}\n{"id":2}\n'
        for name, text in {"key": "", "peers": "", "jobs": jobs, **files}.items():
            (self.root / name).write_text(text)
        (self.root / "ragon-advisor-packed.exe").touch()
        settings = ["-Stage", str(stage), "-Address", f"127.0.0.1:{port}"]
        settings += ["-Build", self.root, "-Work", work, "-Half", f"{pack}{end}"]
        settings += ["-Pin", pin]
        for name in ("Key", "Peers") if stage else ("Key", "Peers", "Jobs"):
            settings += [f"-{name}", self.root / name.lower()]
        body = f"when inventory out reading\nwhen inventory exit {inventory}\n{body}"
        return self.powershell("advisor_packed_pair.ps1", *settings, *args, python=body)

    def test_the_pair_runs_only_after_its_preflight(self):
        with socket.create_server(("127.0.0.1", 0)) as back:
            port = back.getsockname()[1]
            taken = self.pair("exit 0", 1, port, inventory=1)
            self.assertEqual(taken.returncode, 1)
            # Every reason at once, and the inventory is the only program that ran.
            self.assertEqual(taken.stdout.count("refused: "), 2, taken.stdout)
            self.assertIn(f"cannot listen on 127.0.0.1:{port}", taken.stdout)
            self.assertIn("this box: reading", taken.stdout)
            self.assertNotIn("--packed-check serve", self.calls.read_text())
            checked = self.pair("exit 0", 0, port, "-Check")
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            self.assertNotIn("--packed-check drive", self.calls.read_text())
            other = self.pair("exit 0", 0, port, "-Check", pin="0" * 64)
            self.assertIn(f"is not the pack {'0' * 64}", other.stdout)
            self.assertEqual(other.returncode, 1)
        gone = self.pair("exit 0", 0, port)
        self.assertEqual(gone.returncode, 1)
        self.assertIn("stage 1 is not loaded", gone.stdout)
        self.assertNotIn("--packed-check drive", self.calls.read_text())
        served = self.pair("err note\nexit 75", 1, port)
        self.assertEqual(served.returncode, 75, served.stdout + served.stderr)
        self.assertIn("note", served.stdout)
        self.assertIn(f"--listen 127.0.0.1:{port}", self.calls.read_text())

    def test_a_path_reaches_the_program_as_it_was_given(self):
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        # No path on Windows has a quote in it.
        for pack in ("pack", "a b c pack" if WINDOWS else 'a "b c" pack'):
            for end in ("", "\\", "\\\\"):
                self.pair("args", 1, port, pack=pack, end=end)
                given = f"<--ckpt>\n<{self.root / pack}{end}>\n<--link-key>\n"
                self.assertIn(given, self.calls.read_text())

    def test_the_front_passes_only_with_every_answer(self):
        with socket.create_server(("127.0.0.1", 0)) as back:
            port = back.getsockname()[1]
            up = 'out {"state":"up"}\n'
            answer = 'answer {"id":1,"ids":[5],"text":"\u00e9"}'
            lost = 'out {"id":1,"ids":[5]}\nout {"id":2,"error":"link","why":""}\nread'
            for body, code in (
                (answer, 0),
                (answer.replace("[5]", "[0]"), 0),
                (lost, 1),
                ("read\nexit 75", 75),
            ):
                run = self.pair(up + body, 0, port)
                self.assertEqual(run.returncode, code, run.stdout + run.stderr)

    def test_half_keeps_the_exit_code_and_every_line(self):
        for code in (0, 1, 75):
            run = self.half(f"out to-stdout\nerr to-stderr\nexit {code}")
            log = (self.root / "work/half.log").read_text()
            self.assertEqual(run.returncode, code, run.stdout + run.stderr)
            for line in ("to-stdout", "to-stderr", f"exit={code}"):
                self.assertIn(line, log)
        self.assertEqual(log.count("exit="), 3)
        self.assertEqual(len(self.calls.read_text().splitlines()), 3)
        self.assertIn("--packed-check half", self.calls.read_text())

    @unittest.skipUnless(os.path.exists("/dev/full"), "needs a full device")
    def test_a_lost_log_is_no_pass(self):
        (self.root / "work").mkdir()
        (self.root / "work/half.log").symlink_to("/dev/full")
        run = self.half("out checked")
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)

    def test_a_foreign_file_is_not_written_over(self):
        self.assertEqual(self.half("exit 0").returncode, 0)
        config = self.root / "work/packed-check.toml"
        self.assertIn("advisor_windows_pair = true", config.read_text())
        config.write_text("another")
        self.assertEqual(self.half("exit 0").returncode, 1)
        self.assertEqual(config.read_text(), "another")
        self.assertEqual(len(self.calls.read_text().splitlines()), 1)

    def test_minutes_fit_the_box_hold(self):
        run = self.half("exit 0", "-Minutes", "46")
        self.assertEqual(run.returncode, 1)
        self.assertFalse(self.calls.exists())

    def test_every_fixture_must_run_and_pass(self):
        def fixtures(python, ctest="exit 0"):
            args = ("-Build", self.root)
            script = "advisor_packed_fixtures.ps1"
            run = self.powershell(script, *args, python=python, ctest=ctest)
            return run.returncode

        self.assertEqual(fixtures("exit 0"), 0)
        self.assertEqual(self.calls.read_text().count("--no-tests=error"), 8)
        self.assertEqual(self.calls.read_text().count("--long"), 2)
        self.assertEqual(fixtures("exit 77"), 1, "a skipped long fixture passed")
        self.assertEqual(fixtures("exit 0", "exit 8"), 1)

    def shared(self, *args, start=7643136, window=64 << 20, blocks=(0, 0, 0), copy=0, body=None):
        """The measurement with a probe that reads these changes: of the start, of each window and of each device block."""
        lines, held = [], 0

        def step(what, name, change):
            nonlocal held
            held += change
            lines.append(f"when {what} out {name:<34} shared={held} change={change} adapter_used_mib=1 free_mib=2")

        for what in ("start", "load", "device"):
            held = 0
            step(what, "before", 0)
            step(what, "packed_start", start)
            if what != "device":
                for i in range(1, 5):
                    step(what, f"window {i}", window)
            sizes = {"start": blocks[:1], "load": blocks[-1:], "device": blocks}[what]
            for gib, change in zip({"start": (1,), "load": (83,), "device": (1, 4, 8)}[what], sizes, strict=True):
                step(what, f"{gib} GiB on the device", change)
                step(what, "1 GiB filled" if what != "device" else "1 GiB of it filled", 0)
            if what != "device":
                step(what, "64 MiB copied from a window", copy)
            step(what, "freed", 0)
        body = body or "\n".join([*lines, "out end"])
        program = {"ragon-shared-memory-probe": body}
        run = self.powershell("advisor_shared_memory.ps1", "-Build", self.root / "bin", *args, **program)
        return run.returncode, run.stdout.strip().splitlines()[-1], run.stdout + run.stderr

    def test_the_shared_memory_measurement_names_the_rule(self):
        # The last two: the largest block of `device` is also the one of `load`, and a cost that grows shows in both.
        for rule, readings in (
            ("A", {}),
            ("A", {"start": 8 << 20}),
            ("E", {"start": (8 << 20) + 1}),
            ("B", {"window": (64 << 20) + 1}),
            ("D", {"copy": 4096}),
            ("D", {"blocks": (1363968, 1363968, 1363968)}),
            ("C", {"blocks": (0, 0, 4096)}),
            ("C", {"blocks": (1363968, 5455872, 10911744)}),
        ):
            for args in ((), ("-Load", "83")):
                with self.subTest(rule=rule, readings=readings, args=args):
                    code, last, said = self.shared(*args, **readings)
                    self.assertEqual((code, last), (int(rule != "A"), f"rule={rule}"), said)
        self.assertIn("ragon-shared-memory-probe load 83", self.calls.read_text())

    def test_a_measurement_that_broke_off_names_no_rule(self):
        for body in ("out end\nexit 1", "out nothing", "out end"):
            code, last, said = self.shared(body=body)
            self.assertEqual(code, 1, said)
            self.assertFalse(last.startswith("rule=") and last != "rule=none", said)

    @unittest.skipIf(WINDOWS, "its probe is a shell script")
    def test_runs_that_differ_name_no_rule(self):
        # The third start reads 2 MiB more than the first two.
        script = f"""#!/bin/sh
echo "$1" >> {self.root}/calls
extra=0
[ "$1" = start ] && [ $(/usr/bin/grep -c '^start$' {self.root}/calls) = 3 ] && extra=2097152
echo "packed_start  shared=$((1048576 + extra)) change=$((1048576 + extra)) x"
echo "1 GiB on the device  shared=$((1048576 + extra)) change=0 x"
echo end
"""
        code, last, said = self.shared(body=script.encode())
        self.assertEqual((code, last), (1, "rule=E"), said)

    def test_a_program_that_does_not_start_is_no_pass(self):
        broken = b"\x7fELF"
        for python, ctest in (
            ("exit 0", None),
            (None, "exit 0"),
            ("exit 0", broken),
            (broken, "exit 0"),
        ):
            script, build = "advisor_packed_fixtures.ps1", ("-Build", self.root)
            run = self.powershell(script, *build, python=python, ctest=ctest)
            self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
            self.assertNotIn("every fixture passed", run.stdout)
        for python in (None, broken):
            for more in ((), ("-Inventory",)):
                run = self.half(python, *more)
                self.assertEqual(run.returncode, 1, run.stdout + run.stderr)


if __name__ == "__main__":
    if not POWERSHELL:
        print("skipped: no PowerShell on this machine")
        sys.exit(77)
    unittest.main()
