"""ragon-tensor-hash on checkpoints written here byte by byte: its lines against hashlib's, and what it refuses.

PROG
"""

import hashlib
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROG = sys.argv[1]
del sys.argv[1:]

# Lengths on both sides of SHA-256's 64-byte block and of the 56 bytes that leave room for the length field.
LENGTHS = (0, 1, 55, 56, 57, 63, 64, 65, 119, 120, 128, 4099)


def payload(name, n):
    return random.Random(name).randbytes(n)


def shard(tensors):
    """A safetensors file: the header's length in 8 bytes, the JSON header, then the data."""
    header, data = {"__metadata__": {"format": "pt"}}, b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header).encode()
    return len(text).to_bytes(8, "little") + text + data


def lines(tensors):
    return [
        "\t".join((name, dtype, ",".join(map(str, shape)), str(len(raw)), hashlib.sha256(raw).hexdigest()))
        for name, (dtype, shape, raw) in sorted(tensors.items())
    ] + [f"tensors {len(tensors)}"]


class TensorHash(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def run_it(self, *args):
        done = subprocess.run([PROG, *map(str, args)], capture_output=True, text=True, timeout=30)
        return done.returncode, done.stdout, done.stderr

    def refused(self, why):
        code, out, err = self.run_it(self.dir)
        self.assertEqual((code, out), (1, ""), err)
        self.assertTrue(err.startswith("ragon-tensor-hash: "), err)
        self.assertIn(why, err)

    def test_one_file(self):
        tensors = {f"bytes.{n}": ("U8", [n], payload(str(n), n)) for n in reversed(LENGTHS)}
        tensors["z.weight"] = ("BF16", [3, 5, 2], payload("z", 60))
        tensors["a.scale"] = ("F32", [], payload("a", 4))  # no dimension: an empty shape column
        (self.dir / "model.safetensors").write_bytes(shard(tensors))
        code, out, err = self.run_it(self.dir)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines(), lines(tensors))

    def test_shards_of_an_index_in_one_list(self):
        first = {"b": ("F32", [2, 2], payload("b", 16)), "d": ("I8", [7], payload("d", 7))}
        second = {"a": ("F16", [4], payload("a", 8)), "c": ("U8", [64], payload("c", 64))}
        files = {"one.safetensors": first, "two.safetensors": second}
        for name, tensors in files.items():
            (self.dir / name).write_bytes(shard(tensors))
        # The index decides: a single-file checkpoint beside it is not read.
        (self.dir / "model.safetensors").write_bytes(shard({"stray": ("U8", [1], b"x")}))
        index = {"weight_map": {tensor: name for name, tensors in files.items() for tensor in tensors}}
        (self.dir / "model.safetensors.index.json").write_text(json.dumps(index))
        code, out, err = self.run_it(self.dir)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines(), lines({**first, **second}))

    def test_one_changed_byte_changes_that_tensor_only(self):
        tensors = {"a": ("U8", [100], payload("a", 100)), "b": ("U8", [100], payload("b", 100))}
        raw = shard(tensors)
        seen = []
        for data in (raw, raw[:-1] + bytes([raw[-1] ^ 1])):
            (self.dir / "model.safetensors").write_bytes(data)
            code, out, _ = self.run_it(self.dir)
            self.assertEqual(code, 0)
            seen.append(out.splitlines())
        self.assertEqual([x == y for x, y in zip(*seen, strict=True)], [True, False, True])

    def test_no_checkpoint(self):
        self.refused("no model.safetensors.index.json or model.safetensors in ")

    def test_a_shard_that_is_missing(self):
        (self.dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "gone.safetensors"}}))
        self.refused("cannot open ")

    def test_a_file_cut_short(self):
        raw = shard({"a": ("U8", [100], payload("a", 100))})
        for cut, why in ((raw[:-1], "bad offsets for a"), (raw[:40], "bad header in "), (raw[:7], "truncated shard ")):
            with self.subTest(bytes=len(cut)):
                (self.dir / "model.safetensors").write_bytes(cut)
                self.refused(why)

    def test_usage(self):
        for args in ((), (self.dir, self.dir)):
            code, out, err = self.run_it(*args)
            self.assertEqual((code, out), (2, ""))
            self.assertIn("usage: ragon-tensor-hash CHECKPOINT_DIR", err)


if __name__ == "__main__":
    unittest.main(verbosity=2)
