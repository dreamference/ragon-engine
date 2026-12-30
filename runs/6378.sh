#!/usr/bin/env bash
# est_minutes=4
# runs/6378.sh [BUILD]: a streamed answer cut at its output limit ends with response.incomplete and its reason, and half
# a tool call is neither run nor shown, also when its argument quotes the closing tags; an answer that stops by itself
# inside a call says so; an ordinary stop still delivers its call and ends with response.completed. Both
# servers' own source: ragon-serve's Responses route, and the Metal server on a stand-in model.
# BUILD (default: a new directory, removed afterwards) is a CMake build directory of this checkout. No GPU, no model.
# The Python that CMake finds needs pytest. A missing test, a build of another checkout or a changed file is a FAIL.
# JOBS compilers, 4 by default.
set -u
build=${1:-}
[[ -n $build ]] || { build=$(mktemp -d) && trap 'rm -rf "$build"' EXIT; }
[[ -d $build ]] && build=$(cd "$build" && pwd)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)

fail() { echo "runs/6378.sh: $*" >&2; return 1; }

# One test of the build, by its exact name.
passes() {
    local out
    out=$(ctest --test-dir "$build" --no-tests=error --output-on-failure -R "^$1\$" 2>&1)
    printf '%s\n' "$out"
    grep -Eq "Test +#[0-9]+: $1 \.+ +Passed" <<<"$out" || fail "the test $1 did not pass"
}

proof() {
    [[ -n $head ]] || fail "not a git checkout" || return
    git diff --quiet HEAD || fail "the checkout has changes that $head does not have" || return
    if [[ ! -f $build/CMakeCache.txt ]]; then
        cmake -S . -B "$build" -DCMAKE_CUDA_COMPILER= || fail "cmake does not configure" || return
    fi
    grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$(pwd -P)" "$build/CMakeCache.txt" ||
        fail "$build was built from another checkout" || return
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-request-span-tests ragon-metal-serve-standin ||
        fail "the tests do not compile" || return
    passes responses_length_cut && passes responses_completed_call && passes responses_unfinished_call &&
        passes metal_chat_fields_standin
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=6378 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
