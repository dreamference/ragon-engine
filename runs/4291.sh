#!/usr/bin/env bash
# est_minutes=1
# After the restart both halves of the pair have to say that they are well; the back half alone being unwell fails the night.
set -u
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
result=FAIL
if python3 tests/tools/test_advisor_pair_night.py \
    JudgeTest.test_after_the_restart_both_halves_say_that_they_are_well; then
    result=PASS
fi
printf 'RUN-RESULT issue=4291 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
