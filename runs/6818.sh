#!/usr/bin/env bash
# est_minutes=2 needs=none
# Configure the real CUDA build against synthetic proxygen dependencies on a CPU-only host.
set -u

result=FAIL
head=unknown
if cd "$(dirname "$0")/.." && head=$(git rev-parse HEAD) && git diff --quiet HEAD &&
    python3 tests/test_serve_configure.py; then
    result=PASS
fi

printf 'RUN-RESULT issue=6818 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s | tr '[:upper:]' '[:lower:]')" "$head"
[[ $result == PASS ]]
