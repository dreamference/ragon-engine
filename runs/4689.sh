#!/usr/bin/env bash
# est_minutes=6
# runs/4689.sh BUILD [CHECKPOINT]: a Mac's server reads pictures with --vision on, and without it refuses them as before. BUILD
# is a Metal build directory of this checkout. On made weights always: every route, the refusals, the starts that must be
# refused, conversations that go on behind a picture. With CHECKPOINT, the folder of the published Qwen3.8-27B (64 GB Mac or
# larger), its own answers too: a red, a blue and the red picture again, a resumed prompt, and a text that is answered the same
# with pictures off. All of it has to run: a missing part, a skipped test, a build of another checkout or a changed file is a
# FAIL. A build that is behind this commit is brought up to it first (JOBS compilers, 4 by default).
set -u
build=${1:-build} checkpoint=${2:-}
[[ -d $build ]] && build=$(cd "$build" && pwd)
[[ -n $checkpoint ]] && checkpoint=$(cd "$checkpoint" && pwd)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)

fail() { echo "runs/4689.sh: $*" >&2; return 1; }
cached() { sed -n "s/^$1:[A-Z]*=//p" "$build/CMakeCache.txt" | head -n 1; }

# One test of the build, by its exact name: ctest calls a run whose only test was skipped a success.
passes() {
    local out
    out=$(ctest --test-dir "$build" --no-tests=error --output-on-failure -R "^$1\$" 2>&1)
    printf '%s\n' "$out"
    grep -Eq "Test +#[0-9]+: $1 \.+ +Passed" <<<"$out" || fail "the test $1 did not pass"
}

proof() {
    local python test
    [[ -n $head ]] || fail "not a git checkout" || return
    git diff --quiet HEAD || fail "the checkout has changes that $head does not have" || return
    [[ -f $build/CMakeCache.txt ]] || fail "no build in $build" || return
    [[ $(cached CMAKE_HOME_DIRECTORY) == "$(pwd -P)" ]] || fail "$build was built from $(cached CMAKE_HOME_DIRECTORY)" || return
    [[ $(cached RAGON_BACKEND) == metal ]] || fail "$build is not a Metal build" || return
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-serve ragon-metal-serve-pictures-tests ragon-metal-plan-tests \
        ragon-vision-input-tests || fail "the build does not compile" || return
    for test in metal_pictures metal_serve_pictures metal_plan vision_input; do passes "$test" || return; done
    if [[ -z $checkpoint ]]; then
        echo "no checkpoint given: the answers of the published model were not asked for"
        return
    fi
    python=$(cached _Python3_EXECUTABLE)
    "${python:-python3}" tests/metal_pictures_test.py "$build/ragon-serve" --metal --checkpoint "$checkpoint" ||
        fail "the published model's answers are not right"
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=4689 result=%s platform=%s head=%s needs=%s\n' "$result" "$(uname -s)" "$head" "$([[ -n $checkpoint ]] && echo model || echo gpu)"
[[ $result == PASS ]]
