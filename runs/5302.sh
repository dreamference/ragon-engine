#!/usr/bin/env bash
# est_minutes=3
# runs/5302.sh BUILD: an ordinary tools request takes no grammar by default, --auto-tool-grammar on gives it one, the
# requests that ask for a grammar keep theirs, and RAGON_STRUCTURED=0 stays off. BUILD is a finished CUDA or HIP build of
# this commit with its tests. The servers run on a generated checkpoint of a few megabytes: a GPU, no model.
set -u
build=$(cd "${1:-build}" && pwd) || exit 1
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
result=FAIL
if ctest --test-dir "$build" --no-tests=error --output-on-failure -R '^(api|structured|tiny_structured)$'; then
    result=PASS
fi
printf 'RUN-RESULT issue=5302 result=%s platform=%s head=%s needs=gpu\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
