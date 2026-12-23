#!/usr/bin/env python3
"""The HIP and Metal builds register ctest_classes too, and it knows all their tests and refuses a new one.

    python3 tests/ctest_classes_backends.py SCRATCH      (ctest: ctest_classes_backends)

Both builds are configured with stand-in toolchains (ctest_classes_backends.cmake); nothing is compiled.
"""
import shutil
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent


def classes_test(build: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["ctest", "--test-dir", str(build), "--no-tests=error", "--output-on-failure",
                           "-R", "^ctest_classes$"], capture_output=True, text=True)


def main() -> int:
    scratch = Path(sys.argv[1])
    shutil.rmtree(scratch, ignore_errors=True)
    # Structured output registers its tests only when its library is there.
    library = scratch / "xgrammar/lib/libxgrammar.a"
    library.parent.mkdir(parents=True)
    (library.parent.parent / "include").mkdir()
    library.touch()
    for backend in ("hip", "metal"):
        build = scratch / backend
        configured = subprocess.run(
            ["cmake", "-S", str(TESTS.parent), "-B", str(build), f"-DRAGON_BACKEND={backend}", "-DRAGON_GRAMMAR=ON",
             f"-DRAGON_XGRAMMAR_PREFIX={library.parent.parent}",
             f"-DCMAKE_PROJECT_ragon_engine_INCLUDE={TESTS / 'ctest_classes_backends.cmake'}"],
            capture_output=True, text=True)
        if configured.returncode:
            print(f"{backend}: configure failed\n{configured.stdout[-2000:]}{configured.stderr[-4000:]}")
            return 1
        known = classes_test(build)
        if known.returncode:
            print(f"{backend}: {known.stdout}{known.stderr}")
            return 1
        with (build / "CTestTestfile.cmake").open("a") as inventory:
            inventory.write('add_test(nobody_classified_this "true")\n')
        unknown = classes_test(build)
        if unknown.returncode == 0 or "nobody_classified_this" not in unknown.stdout:
            print(f"{backend}: a test without a class was not refused\n{unknown.stdout}")
            return 1
        print(f"{backend}: every test has a class, and one without is refused")
    return 0


if __name__ == "__main__":
    sys.exit(main())
