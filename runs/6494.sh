#!/usr/bin/env bash
# est_minutes=1
# runs/6494.sh: on an M3 or M4 the start's log and the status note give the reason the Neural Engine split is off and do not
# call the chip untested. The text is plain data: a C++20 compiler is enough (CXX names it), on Linux or macOS; no GPU and
# no model.
set -u
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
work=$(mktemp -d) || exit 1
trap 'rm -rf "$work"' EXIT
result=FAIL
if git diff --quiet HEAD && "${CXX:-c++}" -std=c++20 -Wall -Wextra -Isrc tests/metal_gpu_support_tests.cpp -o "$work/test" &&
    "$work/test"; then
    result=PASS
fi
printf 'RUN-RESULT issue=6494 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
