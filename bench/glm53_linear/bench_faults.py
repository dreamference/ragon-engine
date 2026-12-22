"""A failed device operation or either output mismatch must make the executable fail."""
import os
import subprocess
import sys


def expect(args, code, message, fault=""):
    result = subprocess.run(
        [sys.argv[1], *args], env={**os.environ, "GLM53_TEST_FAULT": fault},
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != code or message not in result.stderr + result.stdout:
        raise AssertionError((args, fault, result.returncode, result.stderr, result.stdout[-300:]))


for operation in ("allocate", "upload", "fill reference", "fill candidate", "launch", "synchronize",
                  "read reference", "read candidate", "both readbacks"):
    diagnostic = "read reference" if operation == "both readbacks" else operation
    expect(["--check"], 1, diagnostic + ": injected device failure", operation)
for dtype in ("bf16", "f32"):
    expect(["--check"], 1, "bits differ", dtype + " mismatch")
expect(["--reps", "1"], 1, "read reference: injected device failure", "both readbacks")
expect(["--reps", "1", "--trace-ms", "8", "3", "10", "5"], 1, "allocate: injected device failure", "allocate")
for times in (["0", "0", "2", "1"], ["2", "3", "2", "1"], ["2", "1", "nan", "0"],
              ["2", "1", "2", "-1"], ["2", "1", "2x", "1"]):
    expect(["--trace-ms", *times], 2, "expected finite stage times")
expect(["--trace-ms", "2", "1"], 2, "usage:")
