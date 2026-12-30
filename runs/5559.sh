#!/usr/bin/env bash
# est_minutes=5
# runs/5559.sh [BUILD]: ragon-glm53-pair refuses a malformed number by the option's name before it reads the checkpoint.
# BUILD (default build-5559) is configured here each time, without a GPU compiler: CMake refuses the build directory of
# another checkout. CMAKE_ARGS adds to that, JOBS is the number of compilers (4). It needs OpenSSL's headers, ssh-keygen
# and Python: a missing part is a FAIL.
set -u
cd "$(dirname "$0")/.." || exit 1
build=${1:-build-5559}
head=$(git rev-parse HEAD)

fail() { echo "runs/5559.sh: $*" >&2; return 1; }

proof() {
    local out status
    [[ -n $head ]] || fail "not a git checkout" || return
    git diff --quiet HEAD || fail "the checkout has changes that $head does not have" || return
    # shellcheck disable=SC2086  # CMAKE_ARGS is a list of words
    cmake -S . -B "$build" -DCMAKE_CUDA_COMPILER= ${CMAKE_ARGS:-} || fail "cannot configure $build" || return
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-pair-cli-tests ||
        fail "the build has no pair tool test, or does not compile" || return
    out=$(ctest --test-dir "$build" --no-tests=error -V -R '^advisor_pair_numeric_options$' 2>&1)
    status=$?
    printf '%s\n' "$out"
    ((status == 0)) || fail "ctest ended with exit code $status" || return
    # "OK" and nothing after it: no skipped test and no expected failure.
    grep -Eq '^[0-9]+: Ran 3 tests in ' <<<"$out" && grep -Eq '^[0-9]+: OK$' <<<"$out" || fail "the three tests did not all pass"
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=5559 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
