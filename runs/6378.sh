#!/usr/bin/env bash
# est_minutes=4
# runs/6378.sh [BUILD]: a streamed answer cut at its output limit ends with response.incomplete and its reason, and half
# a tool call is neither run nor shown, also when its argument quotes the closing tags; an answer that stops by itself
# inside a call says so; an ordinary stop still delivers its call and ends with response.completed. Both
# servers' own source: ragon-serve's Responses route, and the Metal server on a stand-in model.
# BUILD (default: a new directory, removed afterwards) is a CMake build directory of this checkout. No GPU, no model.
# The Python that CMake finds needs pytest. A missing test, a build of another checkout or a changed file is a FAIL, and
# so is a script outside its checkout. A tool that is not installed: the last line is TOOLS-MISSING and its name, exit 75.
# JOBS compilers, 4 by default.
set -u
build=${1:-} head=

fail() { echo "runs/6378.sh: $*" >&2; return 1; }

receipt() {
    printf 'RUN-RESULT issue=6378 result=%s platform=%s head=%s needs=none\n' "$1" "$(uname -s)" "${head:-unknown}"
    [[ $1 == PASS ]]
}

tools() {
    local tool python=python3 missing=
    [[ ! -f $build/CMakeCache.txt ]] || python=$(sed -n 's/^_\{0,1\}Python3_EXECUTABLE:[A-Z]*=//p' "$build/CMakeCache.txt" | head -1)
    for tool in git cmake ctest c++ "${python:=python3}"; do
        command -v "$tool" >/dev/null || missing+=" ${tool##*/}"
    done
    "$python" -c 'import pytest' 2>/dev/null || missing+=" pytest"
    [[ -z $missing ]] || { echo "TOOLS-MISSING$missing"; exit 75; }
}

tools
[[ -n $build ]] || { build=$(mktemp -d) && trap 'rm -rf "$build"' EXIT; } || { receipt FAIL; exit 1; }
[[ -d $build ]] && build=$(cd "$build" && pwd)
cd "$(dirname "$0")/.." && head=$(git rev-parse HEAD) || { receipt FAIL; exit 1; }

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
    passes replay_ends && passes responses_length_cut && passes responses_completed_call && passes responses_unfinished_call &&
        passes metal_chat_fields_standin
}

if proof; then receipt PASS; else receipt FAIL; fi
