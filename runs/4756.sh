#!/usr/bin/env bash
# est_minutes=3
set -u
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
result=FAIL
build=$(mktemp -d) || exit 1
trap 'rm -rf -- "$build"' EXIT
if cmake -S . -B "$build" -DCMAKE_CUDA_COMPILER= -DCMAKE_BUILD_TYPE=Debug &&
   cmake --build "$build" --target ragon-request-span-tests -j2 &&
   "$build/ragon-request-span-tests" --picture-history; then
    result=PASS
fi
printf 'RUN-RESULT issue=4756 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
