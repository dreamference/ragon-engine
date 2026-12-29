#!/usr/bin/env bash
# est_minutes=3
# runs/4621.sh BUILD: a Windows AMD stage whose adapter cannot be read ends by itself and says why, at its start and while
# it loads, whether or not anybody reads its stderr. BUILD is a finished Linux build of this commit with the tests; the
# reading is src/backend/hip/mem_info.cpp's own over stand-ins of the Windows calls, and no GPU is used.
set -u
build=$(cd "${1:-build}" && pwd) || exit 1
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
result=FAIL
if ctest --test-dir "$build" --no-tests=error --output-on-failure -R '^(advisor_pair_cli|memory_guard)$'; then
    result=PASS
fi
printf 'RUN-RESULT issue=4621 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
