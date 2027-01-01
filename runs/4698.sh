#!/usr/bin/env bash
# est_minutes=3
# needs=none
# Optional argument: an existing CPU build directory. Otherwise create a temporary build.
set -u

cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)
build=${1:-}
temporary=

proof() {
    [[ -n $head ]] && git diff --quiet HEAD || return 1
    if [[ -z $build ]]; then
        temporary=$(mktemp -d) || return 1
        build=$temporary
        cmake -S . -B "$build" -DCMAKE_CUDA_COMPILER= -DCMAKE_BUILD_TYPE=Release || return 1
    fi
    grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$(pwd -P)" "$build/CMakeCache.txt" || return 1
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-pair-cli-tests ragon-pair-cli-windows-tests || return 1
    local keygen python output status
    keygen=$(command -v ssh-keygen) || return 1
    python=$(sed -n 's/^_Python3_EXECUTABLE:INTERNAL=//p' "$build/CMakeCache.txt")
    output=$("${python:-python3}" tests/tools/advisor_pair_cli.py "$build/ragon-pair-cli-tests" "$keygen" \
        "$build/ragon-pair-cli-windows-tests" -- StageCli.test_question_wait_is_independent_of_startup_wait \
        StageCli.test_a_shorter_startup_wait_bounds_the_question_too \
        StageCli.test_concurrent_questions_share_the_outage StageCli.test_an_active_last_stage_outlives_the_startup_wait 2>&1)
    status=$?
    printf '%s\n' "$output"
    (( status == 0 )) && grep -Eq '^Ran 4 tests in ' <<<"$output" && [[ ${output##*$'\n'} == OK ]]
}

result=FAIL
proof && result=PASS
if [[ -n $temporary ]]; then rm -rf -- "$temporary"; fi
printf 'RUN-RESULT issue=4698 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
