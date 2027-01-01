#!/usr/bin/env bash
# est_minutes=3
# runs/7023.sh BUILD: on a Mac, a text server's charged memory after bodies of up to 64 MiB is back at about its level
# after the first answer, and the second start this takes keeps what the first was given. BUILD is a Metal build directory
# of this checkout; it is brought up to this commit first (JOBS compilers, 4 by default). The model is generated.
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd -P)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)

proof() {
    local out
    [[ $(uname -s) == Darwin ]] || { echo "this needs a Mac" >&2; return 1; }
    [[ -n $head ]] && git diff --quiet HEAD || { echo "the checkout is not a clean commit" >&2; return 1; }
    [[ "$(sed -n 's/^CMAKE_HOME_DIRECTORY:[A-Z]*=//p' "$build/CMakeCache.txt")" == "$(pwd -P)" ]] ||
        { echo "$build is no build of this checkout" >&2; return 1; }
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-serve || return
    out=$(ctest --test-dir "$build" --no-tests=error --verbose -R '^metal_freed_memory$' 2>&1) ||
        { printf '%s\n' "$out"; return 1; }
    printf '%s\n' "$out"
    grep -Eq 'Test +#[0-9]+: metal_freed_memory \.+ +Passed' <<<"$out"  # ctest calls a skipped test a success
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=7023 result=%s platform=%s head=%s needs=gpu\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
