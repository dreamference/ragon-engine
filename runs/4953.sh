#!/usr/bin/env bash
# est_minutes=1
# runs/4953.sh BUILD: ragon-serve without its port ends by itself, says why, and never says that it serves. BUILD is a
# finished Linux build of this commit with ragon-serve, ragon-metal-serve-standin and the two ragon-cuda*-standin
# libraries; no GPU is used. The HTTP front is the one that the build has.
set -u
build=$(cd "${1:-build}" && pwd) || exit 1
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
result=FAIL
if ctest --test-dir "$build" --no-tests=error --output-on-failure -R '^(serve_ports|metal_ports)$'; then
    result=PASS
fi
printf 'RUN-RESULT issue=4953 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
