#!/usr/bin/env bash
# est_minutes=1
# runs/1092.sh: an M3 or M4 with the pair tile layout serves with the Neural Engine split off and is called untested; M1,
# unknown layouts and unknown families are refused; M2 and M5 keep their defaults. The rule is plain data: a C++20 compiler
# is enough (CXX names it), on Linux or macOS; no GPU and no model. It says nothing about the text an M3 or M4 writes.
set -u
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
work=$(mktemp -d) || exit 1
trap 'rm -rf "$work"' EXIT
result=FAIL
if "${CXX:-c++}" -std=c++20 -Wall -Wextra -Isrc tests/metal_gpu_support_tests.cpp -o "$work/test" && "$work/test"; then
    result=PASS
fi
printf 'RUN-RESULT issue=1092 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
