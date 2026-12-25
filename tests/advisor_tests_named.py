#!/usr/bin/env python3
"""A build that leaves advisor tests out names each of them, and a build with the CUDA compiler does not configure then.

    python3 tests/advisor_tests_named.py SCRATCH      (ctest: advisor_tests_named)

Every backend is configured with everything there and again without one library (ctest_classes_backends.cmake; nothing is
compiled). The tests that are gone are the ones the configuration must name: cmake/advisor.cmake keeps the list by hand.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
NAMED = re.compile(r"Advisor tests left out of this build:((?:\s+[\w-]+)+)\s+They need")


def configure(build: Path, backend: str, *more: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["cmake", "-S", str(TESTS.parent), "-B", str(build), f"-DRAGON_BACKEND={backend}", "-DRAGON_GRAMMAR=OFF",
         f"-DCMAKE_PROJECT_ragon_engine_INCLUDE={TESTS / 'ctest_classes_backends.cmake'}", *more],
        capture_output=True, text=True)


def registered(build: Path) -> set[str]:
    shown = subprocess.check_output(["ctest", "--test-dir", str(build), "--show-only=json-v1"], text=True)
    return {test["name"] for test in json.loads(shown)["tests"]}


def named(run: subprocess.CompletedProcess) -> set[str]:
    found = NAMED.search(run.stderr)
    return set(found[1].split()) if found else set()


def main() -> int:
    scratch = Path(sys.argv[1])
    shutil.rmtree(scratch, ignore_errors=True)
    no_compiler = "-DCMAKE_CUDA_COMPILER="
    for backend, more in (("cuda", [no_compiler]), ("hip", []), ("metal", [])):
        whole = configure(scratch / backend, backend, *more)
        assert whole.returncode == 0, whole.stderr[-4000:]
        assert not named(whole), f"{backend}: nothing is missing, and these are named: {named(whole)}"
        everything = registered(scratch / backend)
        # PAIR_TEXT is PCRE2 and ICU for the two tests with a tokenizer. Metal has them from its own tokenizer.
        for absent in ("OpenSSL", "nlohmann_json", *(["PkgConfig::PAIR_TEXT"] if backend != "metal" else [])):
            build = scratch / f"{backend}-{absent.partition(':')[0]}"
            run = configure(build, backend, *more, f"-DABSENT={absent}")
            if run.returncode:  # another part of the build may need the library, and says so
                assert absent == "nlohmann_json" and f"{absent} is required and missing" in run.stderr, run.stderr[-4000:]
                print(f"{backend} without {absent}: does not configure")
                continue
            gone = everything - registered(build)
            assert gone and named(run) == gone, f"{backend} without {absent}: gone {gone}, named {named(run)}"
            print(f"{backend} without {absent}: {len(gone)} tests left out, each one named")
    for absent in ("OpenSSL", "nlohmann_json"):
        run = configure(scratch / f"compiler-{absent}", "cuda", "-DCMAKE_CUDA_COMPILER=nvcc", f"-DABSENT={absent}")
        where = run.stderr.find("cmake/advisor.cmake")
        assert run.returncode and where >= 0 and f"{absent} is required and missing" in run.stderr, run.stderr[-4000:]
        print(f"cuda with its compiler, without {absent}: does not configure")
    return 0


if __name__ == "__main__":
    sys.exit(main())
