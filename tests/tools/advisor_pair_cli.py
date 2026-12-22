"""Run the native CLI with CPU layers, real links and separate stage stores."""

import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

BINARY, KEYGEN, WINDOWS_BINARY = sys.argv[1:4]
del sys.argv[1:4]


class StageCli(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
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

    def start_chain(
        self, dirs, cuts, *, stagger=False, external=False, up_wait=8, shared=True
    ):
        # Hold distinct ephemeral ports until each real listener is about to start.
        ports = {}
        for i in range(1, len(dirs)):
            sock = self.stack.enter_context(socket.socket())
            sock.bind(("localhost", 0))
            ports[i] = (sock, f"localhost:{sock.getsockname()[1]}")
        bounds = [0, *cuts, 4]

        def launch(i):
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
                ports[i][0].close()
                args.extend(["--listen", ports[i][1]])
            else:
                args.extend(
                    ["--tokens", "1,2,3,4,5;1,2,3,4,5;1,2,3,4,5", "--max-new", "2"]
                )
            if i < len(dirs) - 1:
                args.extend(["--peer", ports[i + 1][1]])
                if i:
                    args.extend(["--next-link-peers", str(self.keys[i + 1]) + ".pub"])
            proc = subprocess.Popen(
                args,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={
                    **os.environ,
                    "RAGON_ADVISOR_WINDOWS_PAIR": "1" if shared else "0",
                },
            )

            def cleanup():
                if proc.poll() is None:
                    proc.kill()
                proc.communicate(timeout=5)

            self.stack.callback(cleanup)
            return proc

        if stagger:
            launch(1)
            driver = launch(0)
            with self.assertRaises(
                subprocess.TimeoutExpired,
                msg="driver completed before the downstream stages started",
            ):
                driver.wait(timeout=1.5)
            for i in range(2, len(dirs)):
                launch(i)
        else:
            for i in reversed(range(1, len(dirs))):
                launch(i)
            driver = launch(0)
        stdout, stderr = driver.communicate(timeout=15)
        return driver.returncode, stdout, stderr

    def check_answers(self, result):
        rc, stdout, stderr = result
        self.assertEqual(rc, 0, stderr)
        # Each synthetic layer maps x to (x * (layer + 2) + layer + 1) modulo 257.
        expected = []
        x = 5
        for _ in range(2):
            for layer in range(4):
                x = (x * (layer + 2) + layer + 1) % 257
            expected.append(x)
        answers = [json.loads(line)["ids"] for line in stdout.splitlines()]
        self.assertEqual(answers, [expected] * 3)

    def test_preflight_only(self):
        dirs = self.stores(2, "pack")
        common = [BINARY, "--ckpt", dirs[1], "--stage", "1", "--layers", "2-3"]
        common += ["--listen", "localhost:0", "--link-key", self.keys[1]]
        common += ["--link-peers", f"{self.keys[0]}.pub", "--preflight-only"]
        env = {**os.environ, "RAGON_ADVISOR_WINDOWS_PAIR": "1"}
        # A stage that went on to load would listen until the timeout.
        run = subprocess.run(
            [*common, "--stage-cuts", "2"], env=env, capture_output=True, text=True, timeout=10
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("stage 1: plans", run.stderr)
        self.assertNotIn("loaded", run.stderr)
        run = subprocess.run(common, env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertIn("--preflight-only needs shared stage cuts", run.stderr)

    def test_windows_memory_preflight(self):
        dirs = self.stores(2, "pack")
        # A 64-byte plan rounds up to one MiB. The fake system reports 8 KiB pages.
        cases = [
            ({}, 0, "plans"),
            ({"FIXTURE_GPU_MIB": "98303"}, 75, "dedicated GPU memory: the adapter has 98303 MiB"),
            ({"FIXTURE_GPU_MIB": "-1"}, 75, "cannot read the GPU's dedicated memory"),
            ({"FIXTURE_HOST_ERROR": "1"}, 75, "cannot read available host memory"),
            ({"FIXTURE_SYSTEM_ERROR": "1"}, 75, "cannot read available system commit"),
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
                        if reason in ("system commit:", "process commit:"):
                            self.assertIn("short by 1 MiB", run.stderr)
                            self.assertEqual("page file" in run.stderr, reason == "system commit:")

    def test_legacy_pair(self):
        result = self.start_chain(self.stores(2, "full"), [2], shared=False)
        self.check_answers(result)
        run = json.loads(result[1].splitlines()[0])["run"]
        self.assertNotIn("stage_cuts", run)
        self.assertEqual(set(run["ckpt"]), {"digest", "revision"})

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
