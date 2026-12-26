#!/usr/bin/env python3
"""The target `check` builds every program that a test labelled `check` runs or is given, so it passes from a clean build.

    python3 tests/check_programs.py BUILD      (ctest: check_programs)

The targets and what they depend on are CMake's own answer for this build (its file API; cmake/ctest_classes.cmake asks).
"""
import json
import re
import subprocess
import sys
from pathlib import Path


def programs(build: Path) -> tuple[dict[str, str], set[str]]:
    """{path of a program: its target}, and the names of all targets that `check` builds."""
    reply = build / ".cmake/api/v1/reply"
    index = json.loads(max(reply.glob("index-*.json")).read_text())  # the last name is the newest
    model = json.loads((reply / index["reply"]["codemodel-v2"]["jsonFile"]).read_text())
    paths, built = {}, set()
    for configuration in model["configurations"]:
        targets = {t["id"]: json.loads((reply / t["jsonFile"]).read_text()) for t in configuration["targets"]}
        for target in targets.values():
            if target["type"] == "EXECUTABLE":
                paths.update({str(build / artifact["path"]): target["name"] for artifact in target["artifacts"]})
        left = [i for i, target in targets.items() if target["name"] == "check"]
        seen = set()
        while left:
            if (i := left.pop()) not in seen:
                seen.add(i)
                left += [d["id"] for d in targets[i].get("dependencies", [])]
        built |= {targets[i]["name"] for i in seen}
    return paths, built


def main() -> int:
    build = Path(sys.argv[1])
    paths, built = programs(build)
    shown = subprocess.check_output(["ctest", "--test-dir", str(build), "-L", "^check$", "--show-only=json-v1"], text=True)
    used, wrong = set(), []
    for test in json.loads(shown)["tests"]:
        if "command" not in test:  # CTest gives none when the program is not there
            wrong.append(f"{test['name']}: its program is not built")
            continue
        for path, target in paths.items():
            if any(re.search(re.escape(path) + r"(?![\w.-])", word) for word in test["command"]):
                used.add(target)
                if target not in built:
                    wrong.append(f"{test['name']}: the target check does not build {target}")
    if wrong or not used:
        print("\n".join(wrong) or "no test of this build has a program")
        return 1
    print(f"check_programs: {len(used)} programs of the check tests, each built by the target check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
