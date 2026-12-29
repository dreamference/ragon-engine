#!/usr/bin/env bash
# est_minutes=3
# runs/5300.sh BUILD: a tool whose schema has `additionalProperties` true, or a schema, can be called with a parameter
# it does not declare; a closed one keeps its declared names and its grammar's text. BUILD is any build directory of this
# checkout configured with RAGON_GRAMMAR=ON; the model's tokenizer.json is in the Hugging Face cache or named by
# RAGON_TOKENIZER_JSON. No GPU and no server. A skipped test, a build of another checkout or a changed file is a FAIL. A build that is
# behind this commit is brought up to it first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)

fail() { echo "runs/5300.sh: $*" >&2; return 1; }

proof() {
    local out
    [[ -n $head ]] || fail "not a git checkout" || return
    git diff --quiet HEAD || fail "the checkout has changes that $head does not have" || return
    [[ -f $build/CMakeCache.txt ]] || fail "no build in $build" || return
    # pwd -W: the drive-letter form of Git's shell on Windows, which CMake writes.
    grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$(pwd -W 2>/dev/null || pwd -P)" <(tr -d '\r' <"$build/CMakeCache.txt") ||
        fail "$build was built from another checkout" || return
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-structured-tests ||
        fail "the build has no grammar library, or does not compile" || return
    # -V: the program's own lines, of a test that passes too. ctest calls a run whose only test was skipped a success.
    out=$(ctest --test-dir "$build" --no-tests=error -V -R '^structured$' 2>&1)
    printf '%s\n' "$out"
    grep -Eq 'Test +#[0-9]+: structured \.+ +Passed' <<<"$out" || fail "the test structured did not pass" || return
    grep -Eq 'auto_open_tool_extra_key +ok' <<<"$out" || fail "the open tool's test did not run"
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=5300 result=%s platform=%s head=%s needs=model\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
