#!/usr/bin/env bash
# est_minutes=15
# runs/5336.sh BUILD: a request with a presence or repetition penalty is drafted, and its answer is the one written without
# a drafter: alone, two at once, along a tree, a chain and a looked-up text, under a grammar. BUILD is a CUDA build
# directory of this checkout. The servers run on a generated checkpoint of a few megabytes: a GPU, no model. A missing or
# skipped test is a FAIL. The build is brought up to this commit first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)
tests=(sampling spec spec_neutral_sampling spec_penalty_sampling spec_penalty_rows spec_penalty_tree spec_penalty_one
       spec_penalty_two plan_accept plan_rider plan_costs run_5336 tiny_drafter)

proof() {
    local out code t
    [[ -n $head ]] && git diff --quiet HEAD || { echo "the checkout is not a clean commit" >&2; return 1; }
    [[ "$(sed -n 's/^CMAKE_HOME_DIRECTORY:[A-Z]*=//p' "$build/CMakeCache.txt")" == "$(pwd -P)" ]] ||
        { echo "$build is no build of this checkout" >&2; return 1; }
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-sampling-tests ragon-spec-tests ragon-plan-accept-tests \
        ragon-serve || return
    out=$(ctest --test-dir "$build" --no-tests=error --output-on-failure -R "^($(IFS='|'; echo "${tests[*]}"))\$" 2>&1)
    code=$?
    printf '%s\n' "$out"
    ((code == 0)) || { echo "ctest ended with status $code" >&2; return 1; }  # a step after the tests can fail too
    for t in "${tests[@]}"; do  # ctest calls a skipped test a success
        grep -Eq "Test +#[0-9]+: $t \.+ +Passed" <<<"$out" || { echo "the test $t did not pass" >&2; return 1; }
    done
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=5336 result=%s platform=%s head=%s needs=gpu\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
