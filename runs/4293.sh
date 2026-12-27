#!/usr/bin/env bash
# est_minutes=6
# The advisor pair's cut nights give the same result on a slow host: they wait for what happens, not for a clock.
set -u
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
result=FAIL
if python3 tests/tools/test_advisor_pair_recovery.py SlowHost Cuts; then
    result=PASS
fi
printf 'RUN-RESULT issue=4293 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
