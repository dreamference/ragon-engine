#!/usr/bin/env bash
# est_minutes=25
# Run from this checkout with RAGON_SERVE_BIN naming its CUDA server with XGrammar.
# --beside-full exercises every case. The default runs the five normal-suite cases.
set -u
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse --verify HEAD) || exit 1
result=FAIL
if [[ $# == 0 || ( $# == 1 && $1 == --beside-full ) ]] && "${PYTHON:-python3}" -m pytest -q -s tests/server/tiny_beside.py "$@"; then
    result=PASS
fi
printf 'RUN-RESULT issue=5424 result=%s platform=%s head=%s needs=gpu\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
