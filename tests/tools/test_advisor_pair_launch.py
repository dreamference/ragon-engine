"""Exercise the feature switch through its launcher, with a CPU-only stand-in executable."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

LAUNCH = Path(__file__).resolve().parents[2] / "scripts/advisor_pair_launch.py"


class PairLaunchTest(unittest.TestCase):
    def launch(self, config, *args):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            if config is not None:
                path.write_text(config)
            probe = Path(directory) / "probe.py"
            probe.write_text(
                "import os, sys\n"
                "print(os.getenv('RAGON_ADVISOR_WINDOWS_PAIR', 'off'), *sys.argv[1:])\n"
            )
            return subprocess.run(
                [sys.executable, str(LAUNCH), "--config", str(path), "--engine", sys.executable,
                 str(probe), "--stage", "0", *args],
                env={**os.environ, "RAGON_ADVISOR_WINDOWS_PAIR": "1"},
                capture_output=True, text=True, timeout=5,
            )

    def test_default_and_off(self):
        for config in (None, "[features]", "[features]\nadvisor_windows_pair = false",
                       '[features]\nadvisor_windows_pair = "true"'):
            with self.subTest(config=config):
                run = self.launch(config)
                self.assertEqual((run.returncode, run.stdout.strip()), (0, "off --stage 0"))

    def test_off_refuses_topology(self):
        for option in ("--cuts", "--stage-cuts"):
            run = self.launch(None, option, "12,24,36")
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, "")

    def test_on(self):
        for cuts in ("24", "12,24,36"):
            with self.subTest(cuts=cuts):
                run = self.launch("[features]\nadvisor_windows_pair = true", "--cuts", cuts)
                self.assertEqual((run.returncode, run.stdout.strip()), (0, f"1 --stage 0 --stage-cuts {cuts}"))


if __name__ == "__main__":
    unittest.main()
