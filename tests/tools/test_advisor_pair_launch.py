"""Exercise the feature switch through its launcher, with a CPU-only stand-in executable."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LAUNCH = Path(__file__).resolve().parents[2] / "scripts/advisor_pair_launch.py"
# Ends a hang and judges no speed: a Mac under a load of 45 took more than 10 s for a call that takes 0.1 s when idle.
LIMIT_S = 60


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
                [
                    sys.executable,
                    str(LAUNCH),
                    "--config",
                    str(path),
                    "--engine",
                    sys.executable,
                    str(probe),
                    "--stage",
                    "0",
                    *args,
                ],
                env={**os.environ, "RAGON_ADVISOR_WINDOWS_PAIR": "1"},
                check=False,
                capture_output=True,
                text=True,
                timeout=LIMIT_S,
            )

    def test_default_and_off(self):
        for config in (
            None,
            "[features]",
            "[features]\nadvisor_windows_pair = false",
            '[features]\nadvisor_windows_pair = "true"',
        ):
            with self.subTest(config=config):
                run = self.launch(config)
                self.assertEqual(
                    (run.returncode, run.stdout.strip()), (0, "off --stage 0")
                )

    def test_off_refuses_topology(self):
        for option in ("--cuts", "--stage-cuts"):
            run = self.launch(None, option, "12,24,36")
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, "")

    def test_packed_check_requires_enabled_fixed_cut(self):
        for config, cuts in (
            (None, ""),
            ("[features]\nadvisor_windows_pair = false", "24"),
            ("[features]\nadvisor_windows_pair = true", "12,24"),
        ):
            run = self.launch(config, "--packed-check", "inventory", "--cuts", cuts)
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, "")
        for mode in ("load", "half", "serve", "drive"):
            run = self.launch(
                "[features]\nadvisor_windows_pair = true",
                "--packed-check",
                mode,
                "--cuts",
                "24",
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn(f"--stage-cuts 24 --mode {mode}", run.stdout)

    @unittest.skipUnless(os.name == "posix", "uses executable scripts on PATH")
    def test_default_engine_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.toml"
            env = {**os.environ, "PATH": directory + os.pathsep + os.environ["PATH"]}
            for enabled, name in (
                (False, "ragon-glm53-pair"),
                (True, "ragon-advisor-packed"),
            ):
                with self.subTest(enabled=enabled):
                    program = root / name
                    program.write_text('#!/bin/sh\nprintf "%s\\n" "${0##*/}"\n')
                    program.chmod(0o700)
                    config.write_text(
                        f"[features]\nadvisor_windows_pair = {str(enabled).lower()}"
                    )
                    args = (
                        ["--packed-check", "inventory", "--cuts", "24"]
                        if enabled
                        else []
                    )
                    run = subprocess.run(
                        [sys.executable, LAUNCH, "--config", config, *args],
                        env=env,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=LIMIT_S,
                    )
                    self.assertEqual(
                        (run.returncode, run.stdout.strip()), (0, name), run.stderr
                    )

    def test_on(self):
        for cuts in ("24", "12,24", "12,24,36"):
            with self.subTest(cuts=cuts):
                run = self.launch(
                    "[features]\nadvisor_windows_pair = true", "--cuts", cuts
                )
                self.assertEqual(
                    (run.returncode, run.stdout.strip()),
                    (0, f"1 --stage 0 --stage-cuts {cuts}"),
                )

    @unittest.skipUnless(
        os.name == "posix" and shutil.which("bash"), "Spark runner uses bash"
    )
    def test_spark_stage_commands(self):
        runner = LAUNCH.with_name("glm53_pair_run.sh")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = root / "calls"
            config = root / "config.toml"
            (root / "python3").symlink_to(sys.executable)
            ssh = root / "ssh"
            ssh.write_text(
                '#!/bin/sh\nprintf "%s\\0" "$1" "$2" >> "$CALLS"\n'
                'case "$2" in *--preflight-only*) [ "$1" != "$REFUSE" ] || exit 75;; *num_hidden_layers*) echo 40;; *"setsid nohup"*) echo 123;; esac\n'
            )
            scp = root / "scp"
            scp.write_text("#!/bin/sh\nexit 0\n")
            for stub in (ssh, scp):
                stub.chmod(0o700)
            env = {
                "HOME": directory,
                "PATH": directory + os.pathsep + os.environ["PATH"],
                "CALLS": str(calls),
                "DREAMFERENCE_CONFIG_PATH": str(config),
            }
            command = [
                "bash",
                str(runner),
                "--box0",
                "driver",
                "--box1",
                "receiver",
                "--addr1",
                "receiver",
                "--dir",
                "stage",
                "--ckpt",
                "weights",
                "--out",
                str(root / "out"),
                "--cut",
                "13",
            ]
            for weights in ("w8", "bf16", "bf-16", "W8", "", "w8 bf16", "w8; id"):
                with self.subTest(weights=weights):
                    calls.write_bytes(b"")
                    result = subprocess.run(
                        [*command, "--weights", weights],
                        cwd=root,
                        env=env,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=LIMIT_S,
                    )
                    sent = calls.read_bytes().decode()
                    if weights in ("w8", "bf16"):
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(sent.count(f" --weights {weights} "), 2)
                    else:
                        self.assertEqual((result.returncode, sent), (64, ""))
                        self.assertIn("--weights must be bf16 or w8", result.stderr)
            calls.write_bytes(b"")
            shown = subprocess.run(
                ["bash", str(runner), "--help"],
                cwd=root,
                env=env,
                check=False,
                capture_output=True,
                text=True,
                timeout=LIMIT_S,
            )
            self.assertEqual((shown.returncode, calls.read_bytes()), (0, b""))
            self.assertIn("--weights goes to both stages: bf16 (the default)", shown.stdout)
            # Without --weights both stages get bf16.
            for switch, refuse in (
                (None, ""),
                (False, ""),
                (True, ""),
                (True, "driver"),
                (True, "receiver"),
            ):
                with self.subTest(switch=switch, refuse=refuse):
                    calls.write_bytes(b"")
                    if switch is not None:
                        config.write_text(
                            f"[features]\nadvisor_windows_pair = {str(switch).lower()}\n"
                        )
                    result = subprocess.run(
                        command,
                        cwd=root,
                        env={**env, "REFUSE": refuse},
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=LIMIT_S,
                    )
                    self.assertEqual(
                        result.returncode, 75 if refuse else 0, result.stderr
                    )
                    fields = calls.read_bytes().decode().split("\0")[:-1]
                    launches = [
                        (box, " ".join(cmd.split()))
                        for box, cmd in zip(fields[::2], fields[1::2])
                        if "./ragon-glm53-pair " in cmd
                    ]
                    binary = (
                        "env RAGON_ADVISOR_WINDOWS_PAIR=1 ./ragon-glm53-pair --stage-cuts 13"
                        if switch
                        else "./ragon-glm53-pair"
                    )
                    render = (
                        "driver",
                        (
                            "cd stage && ./ragon-glm53-pair --check-render --prompts prompts.jsonl "
                            "--tokenizer tokenizer.json --efforts low,high"
                        ),
                    )
                    driver = (
                        f"{binary} --ckpt weights --stage 0 --layers 0-12 --peer receiver:18210 "
                        "--link-key k0 --link-peers peers0 --prompts prompts.jsonl --tokenizer tokenizer.json "
                        "--efforts low,high --weights bf16 --question-wait 900 --max-seconds 0 --out pair.jsonl"
                    )
                    receiver = (
                        f"{binary} --ckpt weights --stage 1 --layers 13-39 --listen 18210 --weights bf16 "
                        "--link-key k1 --link-peers peers1"
                    )
                    expected = [render]
                    if switch:
                        expected.append(
                            ("driver", f"cd stage && {driver} --preflight-only")
                        )
                        if refuse != "driver":
                            expected.append(
                                ("receiver", f"cd stage && {receiver} --preflight-only")
                            )
                    if not refuse:
                        expected.extend(
                            [
                                (
                                    "receiver",
                                    (
                                        f"cd stage || exit 1; setsid nohup {receiver} "
                                        "> stage1.log 2>&1 < /dev/null & echo $!"
                                    ),
                                ),
                                ("driver", f"cd stage && {driver} 2>> stage0.log"),
                            ]
                        )
                    self.assertEqual(launches, expected)


class MacChainLaunchTest(unittest.TestCase):
    """The Mac chain preview has its own switch; the engine sees exactly one of the two."""

    def launch(self, features, *args):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text("[features]\n" + features)
            probe = Path(directory) / "probe.py"
            probe.write_text(
                "import os, sys\n"
                "names = 'RAGON_ADVISOR_WINDOWS_PAIR', 'RAGON_ADVISOR_MAC_CHAIN'\n"
                "print(*(os.getenv(name, 'off') for name in names), *sys.argv[1:])\n"
            )
            return subprocess.run(
                [
                    sys.executable,
                    str(LAUNCH),
                    "--config",
                    str(path),
                    "--engine",
                    sys.executable,
                    str(probe),
                    "--stage",
                    "0",
                    *args,
                ],
                env={
                    **os.environ,
                    "RAGON_ADVISOR_WINDOWS_PAIR": "1",
                    "RAGON_ADVISOR_MAC_CHAIN": "1",
                },
                check=False,
                capture_output=True,
                text=True,
                timeout=LIMIT_S,
            )

    def test_opened_cuts(self):
        pair, chain = "advisor_windows_pair = true\n", "advisor_mac_chain = true\n"
        for features, cuts, seen in (
            (pair, "24", "1 off"),
            (pair, "16,32", "1 off"),
            (pair + "advisor_mac_chain = false", "16,32", "1 off"),
            (pair + 'advisor_mac_chain = "true"', "12,24,36", "1 off"),
            (pair + chain, "24", "1 off"),
            (pair + chain, "16,32", "off 1"),
            (chain, "16,32", "off 1"),
            (chain, "12,24,36", "off 1"),
        ):
            with self.subTest(features=features, cuts=cuts):
                run = self.launch(features, "--cuts", cuts)
                self.assertEqual(
                    (run.returncode, run.stdout.strip()),
                    (0, f"{seen} --stage 0 --stage-cuts {cuts}"),
                )

    def test_refused_cuts(self):
        for features, cuts in (
            ("", "16,32"),
            ("advisor_mac_chain = false", "16,32"),
            ('advisor_mac_chain = "true"', "16,32"),
            ("advisor_mac_chain = true", "24"),
        ):
            with self.subTest(features=features, cuts=cuts):
                run = self.launch(features, "--cuts", cuts)
                self.assertEqual((run.returncode, run.stdout), (1, ""))
                self.assertIn("[features] advisor_windows_pair = true", run.stderr)

    def test_no_cuts(self):
        run = self.launch("advisor_mac_chain = true")
        self.assertEqual((run.returncode, run.stdout.strip()), (0, "off off --stage 0"))


if __name__ == "__main__":
    unittest.main()
