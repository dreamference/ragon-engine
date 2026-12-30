#!/usr/bin/env python3
"""runs/5336.sh reports PASS only when ctest itself ended well and every named test passed.

    python3 tests/run_5336_test.py CTEST      (ctest: run_5336)

The script runs from a scratch checkout on a real ctest whose tests do nothing; git and cmake are stand-ins.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "runs/5336.sh"
NAMES = re.search(r"^tests=\((.*?)\)", SCRIPT.read_text(), re.M | re.S)[1].split()


def run(ctest: str, inventory: str, custom: str = "") -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch).resolve()
        for part in ("runs", "build", "bin"):
            (root / part).mkdir()
        shutil.copy(SCRIPT, root / "runs")
        (root / "bin/git").write_text("#!/bin/sh\n[ \"$1\" != rev-parse ] || echo 0123456789012345678901234567890123456789\n")
        (root / "bin/cmake").write_text("#!/bin/sh\n")
        for tool in ("git", "cmake"):
            (root / "bin" / tool).chmod(0o755)
        (root / "bin/ctest").symlink_to(ctest)
        (root / "build/CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={root}\n")
        (root / "build/CTestTestfile.cmake").write_text(inventory)
        (root / "build/CTestCustom.cmake").write_text(custom)
        done = subprocess.run(["bash", str(root / "runs/5336.sh"), str(root / "build")], capture_output=True, text=True,
                              env={**os.environ, "PATH": f"{root}/bin:{os.environ['PATH']}"})
        return done.returncode, done.stdout, done.stderr


def main() -> int:
    ctest = shutil.which(sys.argv[1])
    tests = "".join(f'add_test({name} "true")\n' for name in NAMES)
    cases = {
        "every test passes": ((tests, ""), "PASS"),
        "ctest fails after its tests": ((tests, 'set(CTEST_CUSTOM_POST_TEST "false")\n'), "FAIL"),
        "a test fails": ((tests.replace(f'{NAMES[0]} "true"', f'{NAMES[0]} "false"'), ""), "FAIL"),
        "a test is missing": ((tests.replace(f'add_test({NAMES[-1]} "true")\n', ""), ""), "FAIL"),
        "a test is skipped": ((tests.replace(f'{NAMES[-1]} "true"', f'{NAMES[-1]} "sh" "-c" "exit 4"')
                               + f"set_tests_properties({NAMES[-1]} PROPERTIES SKIP_RETURN_CODE 4)\n", ""), "FAIL"),
    }
    failed = 0
    for name, (inputs, want) in cases.items():
        code, output, errors = run(ctest, *inputs)
        good = f"result={want} " in output.splitlines()[-1] and (code == 0) == (want == "PASS")
        print(f"{name}: exit {code}, expected {want}: {'ok' if good else 'FAIL'}")
        if not good:
            print(output, errors)
            failed = 1
    return failed


if __name__ == "__main__":
    sys.exit(main())
