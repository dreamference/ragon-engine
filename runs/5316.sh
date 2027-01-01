#!/usr/bin/env bash
# est_minutes=3
# runs/5316.sh BUILD: with thinking off, a "</think>" the model writes at the start of a line of its answer is text by
# default, --stray-think-end on (RAGON_STRAY_THINK_END=1) lets it end the answer, and the start log says which. BUILD is a
# CUDA, HIP or Metal build directory of this checkout. The servers run on a generated checkpoint of a few megabytes: a GPU, no
# model. All of it has to run: a missing part, a skipped test, a build of another checkout or a changed file is a FAIL.
# A build that is behind this commit is brought up to it first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)

fail() { echo "runs/5316.sh: $*" >&2; return 1; }
cached() { sed -n "s/^$1:[A-Z]*=//p" "$build/CMakeCache.txt" | head -n 1 | tr -d '\r'; }

# One test of the build, by its exact name: ctest calls a run whose only test was skipped a success.
passes() {
    local out
    out=$(ctest --test-dir "$build" --no-tests=error --output-on-failure -R "^$1\$" 2>&1)
    printf '%s\n' "$out"
    grep -Eq "Test +#[0-9]+: $1 \.+ +Passed" <<<"$out" || fail "the test $1 did not pass"
}

proof() {
    local serve python out
    local -a checks
    [[ -n $head ]] || fail "not a git checkout" || return
    git diff --quiet HEAD || fail "the checkout has changes that $head does not have" || return
    [[ -f $build/CMakeCache.txt ]] || fail "no build in $build" || return
    # pwd -W: the drive-letter form of Git's shell on Windows, which CMake writes.
    [[ $(cached CMAKE_HOME_DIRECTORY) == "$(pwd -W 2>/dev/null || pwd -P)" ]] ||
        fail "$build was built from $(cached CMAKE_HOME_DIRECTORY)" || return
    serve=$build/ragon-serve
    [[ -f $serve.exe ]] && serve=$serve.exe
    python=$(cached _Python3_EXECUTABLE)
    if [[ $(cached RAGON_BACKEND) == metal ]]; then
        cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-serve || return
        checks=(--metal
                tests/server/tiny_drafter.py::test_the_stray_think_end_setting
                tests/server/tiny_drafter.py::test_the_usage_names_the_default_of_stray_think_end
        )
    else
        cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-api-tests ragon-serve ||
            fail "the build has no server with its tests, or does not compile" || return
        passes api || return
        checks=(tests/server/tiny_drafter.py)
    fi
    out=$(RAGON_SERVE_BIN=$serve "${python:-python3}" -m pytest -q -p no:cacheprovider "${checks[@]}" 2>&1) ||
        { printf '%s\n' "$out"; fail "the server's test did not pass"; return; }
    printf '%s\n' "$out"
    # The last line is "N passed in S" and nothing else: no skipped, deselected or expected failure.
    grep -Eq '^[0-9]+ passed(, [0-9]+ warnings?)? in ' <<<"${out##*$'\n'}" || fail "a part of the server's test did not run"
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=5316 result=%s platform=%s head=%s needs=gpu\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
