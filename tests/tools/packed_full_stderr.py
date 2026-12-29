#!/usr/bin/env python3
"""packed_full_stderr.py PROGRAM: ragon-advisor-packed ends by itself and with its own exit code when it fails while its
stderr is a full pipe that nobody reads, and it says why when somebody does (dreamference/ragon-tracker#4621)."""

import os
import subprocess
import sys
import unittest

PROGRAM = ""
INVENTORY = ["--stage", "0", "--stage-cuts", "24", "--manifest-sha256", "0" * 64, "--mode", "inventory"]


def full_pipe():
    """A pipe that takes not one byte more until somebody reads: its ends. No write waits on it: on Windows even a
    question about the handle would wait behind that write, and the GPU runtime asks one when it is loaded."""
    reader, writer = os.pipe()
    os.set_blocking(writer, False)
    try:
        while os.write(writer, b"x"):
            pass
    except OSError:
        pass
    os.set_blocking(writer, True)
    return reader, writer


class PackedFullStderr(unittest.TestCase):
    def run_failing(self, why, **env):
        env = {**os.environ, "RAGON_ADVISOR_WINDOWS_PAIR": "1", **env}
        read = subprocess.run([PROGRAM, *INVENTORY], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual((read.returncode, read.stdout), (1, ""), read.stderr)
        self.assertIn(why, read.stderr)
        self.assertEqual(read.stderr.count("packed advisor: "), 1, read.stderr)
        reader, writer = full_pipe()
        blocked = subprocess.Popen([PROGRAM, *INVENTORY], env=env, stdout=subprocess.DEVNULL, stderr=writer)
        try:
            self.assertEqual(blocked.wait(20), 1)
        except subprocess.TimeoutExpired:
            self.fail("the program waits for a reader of its stderr")
        finally:
            blocked.kill()
            blocked.wait()
            os.close(reader)
            os.close(writer)

    def test_refused_start(self):
        self.run_failing("advisor_windows_pair", RAGON_ADVISOR_WINDOWS_PAIR="0")

    def test_adapter_that_cannot_be_read(self):
        """No GPU is visible to the runtime, so the first reading fails. Elsewhere than on Windows there is no reading."""
        self.run_failing("no ROCm-capable device" if os.name == "nt" else "Windows DXGI", HIP_VISIBLE_DEVICES="-1")


if __name__ == "__main__":
    PROGRAM = sys.argv.pop(1)
    unittest.main(verbosity=2)
