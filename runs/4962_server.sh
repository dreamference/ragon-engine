#!/usr/bin/env bash
# est_minutes=5 needs=gpu
# runs/4962_server.sh BUILD: the flags and the key of a started ragon-serve (#3045, #3245), ragon-run against the server
# (#3289), and the admission test, which skips when the GPU has too little memory free (#2791: that skip is all it is
# changed by here) and fails when an OPEN gets none. BUILD is a CUDA build directory of this checkout whose Python has pytest; the checkpoints are generated. Run
# it while holding the GPU. A build that is behind this commit is brought up to it first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd -P)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)
tests=(glm53_admission glm53_admission_short glm53_admission_refused tiny_ragon_run tiny_flags)

fail() { echo "runs/4962_server.sh: $*" >&2; return 1; }

proof() {
    local out name
    git diff --quiet HEAD || fail "the checkout has changes that $head does not have" || return
    grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$(pwd -P)" "$build/CMakeCache.txt" ||
        fail "$build is no build of this checkout" || return
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-serve ragon-run ragon-cuda-watch \
        ragon-glm53-admission-tests ||
        fail "it does not compile" || return
    out=$(ctest --test-dir "$build" --no-tests=error --output-on-failure -R "^($(IFS='|'; echo "${tests[*]}"))\$" 2>&1)
    printf '%s\n' "$out"
    # By name: a run whose only test was skipped is a success for ctest, and proves nothing here.
    for name in "${tests[@]}"; do
        grep -Eq "Test +#[0-9]+: $name \.+ +Passed" <<<"$out" || fail "the test $name did not pass" || return
    done
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=4962 result=%s platform=%s head=%s needs=gpu\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
