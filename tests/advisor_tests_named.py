#!/usr/bin/env python3
"""CTest shows each advisor test that a build leaves out as Skipped. With the CUDA compiler such a build does not configure.

    python3 tests/advisor_tests_named.py SCRATCH      (ctest: advisor_tests_named)

Every backend is configured with everything there and again without one library (ctest_classes_backends.cmake; nothing is
compiled). Both builds must have the same tests, and the ones the configuration names must be Skipped when CTest runs them:
cmake/advisor.cmake keeps the list by hand.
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


def skipped(build: Path, names: set[str]) -> set[str]:
    """Those of the names that a run of the check tests shows as Skipped; the run is green."""
    run = subprocess.run(["ctest", "--test-dir", str(build), "--no-tests=error", "-L", "^check$",
                          "-R", f"^({'|'.join(sorted(names))})$"], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr
    return set(re.findall(r"Test +#\d+: ([\w-]+) \.*\*\*\*Skipped", run.stdout))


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
            gone, out = everything - registered(build), named(run)
            assert not gone, f"{backend} without {absent}: CTest does not show {gone}"
            assert out, f"{backend} without {absent}: the configuration names no test"
            shown = skipped(build, out)
            assert shown == out, f"{backend} without {absent}: not Skipped: {out - shown}"
            print(f"{backend} without {absent}: {len(out)} tests left out, each one named and Skipped")
    for absent in ("OpenSSL", "nlohmann_json"):
        run = configure(scratch / f"compiler-{absent}", "cuda", "-DCMAKE_CUDA_COMPILER=nvcc", f"-DABSENT={absent}")
        where = run.stderr.find("cmake/advisor.cmake")
        assert run.returncode and where >= 0 and f"{absent} is required and missing" in run.stderr, run.stderr[-4000:]
        print(f"cuda with its compiler, without {absent}: does not configure")
    return 0


if __name__ == "__main__":
    sys.exit(main())
