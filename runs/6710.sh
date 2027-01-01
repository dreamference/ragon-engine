#!/usr/bin/env bash
# est_minutes=1
# Run against the packed CPU test binary from a build of this checkout.
set -u
root=$(cd "$(dirname "$0")/.." && pwd) || exit 1
build=${1:-"$root/build"}
head=${RUN_HEAD:-$(git -C "$root" rev-parse HEAD)} || exit 1
result=FAIL
if "$build/ragon-pair-tests" cancellable-prompt-overlap &&
    python3 "$root/tests/tools/packed_chain.py" "$build/ragon-packed-chain-tests" ssh-keygen \
    prompt decode queued malformed oversize eof finished integer burst pressure room linkwait link-prompt link-decode; then
    result=PASS
fi
printf 'RUN-RESULT issue=6710 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
