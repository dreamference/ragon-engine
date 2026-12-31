#!/usr/bin/env bash
# est_minutes=5
# runs/6516.sh BUILD: a drafted request without a penalty whose grammar allows no token at a row ends with the grammar's
# error after the same tokens as without a drafter, and a row that is not finite still ends with its own. BUILD is any
# build directory of this checkout, a CPU-only one too: no GPU, no model. A missing or skipped test is a FAIL. The build
# is brought up to this commit first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)
tests=(plan_accept plan_empty_mask plan_bad_row plan_costs)

proof() {
    local out code t
    [[ -n $head ]] && git diff --quiet HEAD || { echo "the checkout is not a clean commit" >&2; return 1; }
    [[ "$(sed -n 's/^CMAKE_HOME_DIRECTORY:[A-Z]*=//p' "$build/CMakeCache.txt")" == "$(pwd -P)" ]] ||
        { echo "$build is no build of this checkout" >&2; return 1; }
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-plan-accept-tests || return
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
printf 'RUN-RESULT issue=6516 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
