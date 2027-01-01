#!/usr/bin/env bash
# est_minutes=10 needs=none
# runs/4962.sh BUILD: ragon-serve obeys the settings it reads from the environment (#3245, #3045), the refusal test
# holds when another process lets memory go between two requests and names the lost memory pressure, not the server, when
# that happens during one (#2595; against stand-in memory), and the build recipe names every library (#3836).
# BUILD is a CUDA build directory of this checkout whose Python has pytest; no GPU and no model is used. A build that is
# behind this commit is brought up to it first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd -P)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)

fail() { echo "runs/4962.sh: $*" >&2; return 1; }

proof() {
    local out name
    git diff --quiet HEAD || fail "the checkout has changes that $head does not have" || return
    grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$(pwd -P)" "$build/CMakeCache.txt" ||
        fail "$build is no build of this checkout" || return
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-start-memory-tests || fail "it does not compile" || return
    out=$(ctest --test-dir "$build" --no-tests=error --output-on-failure \
        -R '^(start_memory|memory_gate_ballast|build_packages)$' 2>&1)
    printf '%s\n' "$out"
    # By name: a run whose only test was skipped is a success for ctest.
    for name in start_memory memory_gate_ballast build_packages; do
        grep -Eq "Test +#[0-9]+: $name \.+ +Passed" <<<"$out" || fail "the test $name did not pass" || return
    done
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=4962 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
