"""Exercise the benchmark executable with deterministic host kernels."""
import os
import subprocess
import sys


def expect(args, code, message, fault="", timeout=30):
    result = subprocess.run(
        [sys.argv[1], *args], env={**os.environ, "GLM53_TEST_FAULT": fault},
        capture_output=True, text=True, timeout=timeout,
    )
    if result.returncode != code or message not in result.stderr + result.stdout:
        raise AssertionError((args, fault, result.returncode, result.stderr, result.stdout[-300:]))
    return result.stdout


def replay_gate(shape):
    slow = "" if shape == "all_fast" else shape + " out"
    output = expect(["--reps", "1", "--trace-ms", "10", "6", "8", "5"],
                    3 if slow else 0, "stop: under 1.5x" if slow else "thresholds met", slow, timeout=90)
    # Verify the inputs to the verdict across all 15 projections.
    rows = output.split("row sweep", 1)[0].splitlines()[2:]
    ratios = {}
    for row in rows:
        if row.strip():
            name, *_numbers, gain = row.rsplit(None, 9)  # N, K, today and blocked with low and high, the gain
            ratios[name] = gain
    if len(ratios) != 15 or any(gain != ("0.75x" if name == slow else "3.00x") for name, gain in ratios.items()):
        raise AssertionError((shape, ratios))
    if slow and slow not in ratios:
        raise AssertionError((shape, ratios))


if len(sys.argv) == 3:
    replay_gate(sys.argv[2])
    sys.exit(0)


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
