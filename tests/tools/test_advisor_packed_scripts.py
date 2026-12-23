"""Run the packed advisor's box scripts with stand-ins for python and ctest."""

import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@unittest.skipUnless(
    os.name == "posix" and shutil.which("pwsh"), "runs the scripts with pwsh"
)
class PackedScriptsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.calls = self.root / "calls"

    def pwsh(self, script, *args, **programs):
        bin_ = self.root / "bin"
        bin_.mkdir(exist_ok=True)
        for name, body in programs.items():
            path = bin_ / name
            path.write_text(f'#!/bin/sh\necho "{name} $*" >> "{self.calls}"\n{body}\n')
            path.chmod(0o700)
        return subprocess.run(
            [shutil.which("pwsh"), "-NoProfile", "-File", SCRIPTS / script, *args],
            env={**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}"},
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
        return self.pwsh("advisor_packed_half.ps1", *settings, *args, python=body)

    def test_half_keeps_the_exit_code_and_every_line(self):
        for code in (0, 1, 75):
            run = self.half(f"echo to-stdout; echo to-stderr >&2; exit {code}")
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
        run = self.half("echo checked; exit 0")
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)

    def test_minutes_fit_the_box_hold(self):
        run = self.half("exit 0", "-Minutes", "46")
        self.assertEqual(run.returncode, 1)
        self.assertFalse(self.calls.exists())

    def test_every_fixture_must_run_and_pass(self):
        def fixtures(python, ctest="exit 0"):
            args = ("-Build", self.root)
            script = "advisor_packed_fixtures.ps1"
            return self.pwsh(script, *args, python=python, ctest=ctest).returncode

        self.assertEqual(fixtures("exit 0"), 0)
        self.assertEqual(self.calls.read_text().count("--no-tests=error"), 6)
        self.assertEqual(self.calls.read_text().count("--long"), 2)
        self.assertEqual(fixtures("exit 77"), 1, "a skipped long fixture passed")
        self.assertEqual(fixtures("exit 0", "exit 8"), 1)


if __name__ == "__main__":
    unittest.main()
