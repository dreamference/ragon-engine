#!/usr/bin/env python3
"""Every CTest of a build has its class in tests/ctest_classes.txt, so no test can be left out of a run unnoticed.

    python3 tests/check_ctest_classes.py BUILD BACKEND      (ctest: ctest_classes)
"""
import json
import subprocess
import sys
from pathlib import Path

CLASSES = Path(__file__).with_name("ctest_classes.txt")


def read_classes(text: str, backend: str) -> dict[str, str]:
    """{test name: class} for one backend's build; a malformed line or a name given twice is an error. A proxygen test
    has its class in every backend's build: whether it is registered depends on the HTTP library, not on the backend."""
    classes: dict[str, str] = {}
    names = set()
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        kind, name, *only = line.split(" ")
        if kind not in ("host", "gpu", "model") or only not in ([], ["hip"], ["metal"], ["proxygen"]) or name in names:
            raise ValueError(f"bad line: {line!r}")
        names.add(name)
        if only in ([], [backend], ["proxygen"]):
            classes[name] = kind
    return classes


def main() -> int:
    inventory = json.loads(subprocess.check_output(
        ["ctest", "--test-dir", sys.argv[1], "--show-only=json-v1"], text=True))
    registered = {test["name"] for test in inventory["tests"]}
    unknown = sorted(registered - read_classes(CLASSES.read_text(), sys.argv[2]).keys())
    if unknown:
        print("Unclassified CTests (add them to tests/ctest_classes.txt): " + ", ".join(unknown))
        return 1
    print(f"ctest_classes: {len(registered)} tests, each with a class")
    return 0


if __name__ == "__main__":
    sys.exit(main())
