#!/usr/bin/env bash
# est_minutes=3
# runs/4669.sh BUILD: the pair's tests end with exit 0, an answer's record among them. BUILD is a finished Linux or macOS
# build of this commit with the tests; no GPU is used. The fault was seen on Windows only: there runs/4669.ps1 judges it.
set -u
build=$(cd "${1:-build}" && pwd) || exit 1
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
result=FAIL
if "$build/ragon-pair-tests" answer-line && ctest --test-dir "$build" --no-tests=error --output-on-failure -j 8 -R '^advisor_pair_(case_|coverage$)'; then
    result=PASS
fi
printf 'RUN-RESULT issue=4669 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
