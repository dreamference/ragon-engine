#!/usr/bin/env bash
# est_minutes=6
# runs/4956.sh BUILD: every program of the engine takes its port before the model load, keeps it until it serves, and says
# what to do when it cannot have it; a stage of a pair or chain ends when its neighbour does not come. BUILD is a finished
# Linux build of this commit with the tests; no GPU is used.
set -u
build=$(cd "${1:-build}" && pwd) || exit 1
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
result=FAIL
if ctest --test-dir "$build" --no-tests=error --output-on-failure -R '^(serve_ports|metal_ports|advisor_pair_cli|mac_stage_chain_cli|link|link_probe_cli|ragon-packed-chain-tests|mini_http)$'; then
    result=PASS
fi
printf 'RUN-RESULT issue=4956 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
