#!/usr/bin/env bash
# est_minutes=1
# needs=none
# Run the transcript regression with a literal response ID and port.
set -u
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
result=FAIL
if "${PYTHON:-python3}" -m pytest -q -p no:cacheprovider --runxfail tests/test_metal_request_span_normalization.py; then
    result=PASS
fi
printf 'RUN-RESULT issue=4450 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
