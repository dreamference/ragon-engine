"""Check every case compiled for this platform against the commands CTest actually runs."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


def main(ctest, build, program):
    cases = subprocess.check_output([program, "--list"], text=True).splitlines()
    inventory = json.loads(subprocess.check_output([ctest, "--test-dir", build, "--show-only=json-v1"], text=True))
    expected = Counter(cases)
    registered = Counter()
    for test in inventory["tests"]:
        command = test.get("command", [])
        if not command or Path(command[0]).resolve() != Path(program).resolve():
            continue
        if len(command) != 2 or test["name"] != "advisor_pair_case_" + command[1]:
            print("Unexpected pair command:", test["name"], command)
            return 1
        registered[command[1]] += 1
    if not cases or len(expected) != len(cases) or registered != expected:
        print("Duplicate case names:", [name for name, count in expected.items() if count > 1])
        print("Missing entries:", list((expected - registered).elements()))
        print("Extra entries:", list((registered - expected).elements()))
        return 1
    print(f"{len(cases)} pair cases, each registered once")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
