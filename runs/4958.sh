#!/usr/bin/env bash
# est_minutes=2
# runs/4958.sh BUILD: ragon-serve and ragon-glm53-pair refuse a number that is no port, 0 included, by the option's name
# and before the load. BUILD is a finished Linux build of this commit with the tests; no GPU is used.
set -u
build=$(cd "${1:-build}" && pwd) || exit 1
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
result=FAIL
if ctest --test-dir "$build" --no-tests=error --output-on-failure -R '^(serve_ports|metal_ports|advisor_pair_cli)$'; then
    result=PASS
fi
printf 'RUN-RESULT issue=4958 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
