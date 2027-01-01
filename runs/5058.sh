#!/usr/bin/env bash
# est_minutes=3
# runs/5058.sh BUILD exercises the pair and Mac chain with CPU layers and separate stage processes.
set -u
build=$(realpath "${1:-build}")
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)

# Each named unittest must run and pass. A missing test or fixture, skip or expected failure fails the proof.
suite() {
    local program=$1 output code
    shift
    local -a arguments=("$1" "$2" "$3")
    shift 3
    output=$("$python" "tests/tools/$program.py" "${arguments[@]}" -- "$@" 2>&1)
    code=$?
    printf '%s\n' "$output"
    (( code == 0 )) && grep -Eq "^Ran $# tests in " <<<"$output" && [[ ${output##*$'\n'} == OK ]]
}

proof() {
    [[ -n $head ]] && git diff --quiet HEAD || return 1
    grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$(pwd -P)" "$build/CMakeCache.txt" || return 1
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-pair-cli-tests ragon-pair-cli-windows-tests \
        ragon-mac-stage-chain-cli ragon-pair-tests || return 1
    local keygen python name failed=0
    keygen=$(command -v ssh-keygen) || return 1
    python=$(sed -n 's/^_Python3_EXECUTABLE:INTERNAL=//p' "$build/CMakeCache.txt")
    python=${python:-python3}
    for name in stage-wait stage-wait-oom outage-wait; do
        "$build/ragon-pair-tests" "$name" || failed=1
    done
    suite advisor_pair_cli "$build/ragon-pair-cli-tests" "$keygen" "$build/ragon-pair-cli-windows-tests" \
        StageCli.test_the_other_half_waits_once StageCli.test_concurrent_questions_share_the_outage \
        StageCli.test_a_chain_without_its_middle_ends StageCli.test_last_stage_accepts_a_slow_loading_middle \
        StageCli.test_pair_accepts_its_restarted_half_within_the_wait StageCli.test_middle_stage_restart \
        StageCli.test_an_active_last_stage_outlives_the_startup_wait \
        StageCli.test_a_middle_stage_has_no_limit_of_its_own \
        StageCli.test_a_last_stage_takes_its_middle_again_after_any_time \
        StageCli.test_another_row_width_than_the_loaded_one_is_refused || failed=1
    suite mac_stage_chain_cli "$build/ragon-mac-stage-chain-cli" "$keygen" tests/flash_next \
        MacChain.test_a_chain_without_its_middle_ends MacChain.test_last_stage_accepts_a_slow_loading_middle \
        MacChain.test_a_lost_middle_stage_ends_one_answer_and_comes_back \
        MacChain.test_an_active_last_stage_outlives_the_startup_wait \
        MacChain.test_a_middle_stage_lost_for_good_is_waited_for_once \
        MacChain.test_the_rows_width_is_read_from_its_own_tensor \
        MacChain.test_another_row_width_than_the_loaded_one_is_refused || failed=1
    return "$failed"
}
result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=5058 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
