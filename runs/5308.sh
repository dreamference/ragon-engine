#!/usr/bin/env bash
# est_minutes=3
# runs/5308.sh BUILD: a tool that a request brings and the model is not offered (a tool group of Codex on the CUDA and HIP
# server, a hosted tool on all) is named in the server's log, once for each route and type. BUILD is a CUDA, HIP or
# Metal build directory of this checkout. The server runs on a generated checkpoint of a few megabytes: a GPU, no model.
# A missing part, a skipped test, a build of another checkout or a changed file is a FAIL. A build that is behind this
# commit is brought up to it first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)

fail() { echo "runs/5308.sh: $*" >&2; return 1; }
cached() { sed -n "s/^$1:[A-Z]*=//p" "$build/CMakeCache.txt" | head -n 1 | tr -d '\r'; }

proof() {
    local serve python out metal=
    [[ -n $head ]] || fail "not a git checkout" || return
    git diff --quiet HEAD || fail "the checkout has changes that $head does not have" || return
    [[ -f $build/CMakeCache.txt ]] || fail "no build in $build" || return
    # pwd -W: the drive-letter form of Git's shell on Windows, which CMake writes.
    [[ $(cached CMAKE_HOME_DIRECTORY) == "$(pwd -W 2>/dev/null || pwd -P)" ]] ||
        fail "$build was built from $(cached CMAKE_HOME_DIRECTORY)" || return
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-serve ||
        fail "the build has no server, or does not compile" || return
    serve=$build/ragon-serve
    [[ -f $serve.exe ]] && serve=$serve.exe
    python=$(cached _Python3_EXECUTABLE)
    [[ $(cached RAGON_BACKEND) == metal ]] && metal=--metal
    out=$(RAGON_SERVE_BIN=$serve "${python:-python3}" -m pytest -q -p no:cacheprovider $metal \
        tests/server/tiny_dropped_tools.py 2>&1) || { printf '%s\n' "$out"; fail "the server's test did not pass"; return; }
    printf '%s\n' "$out"
    # The last line is "4 passed in S" and nothing else: no skipped, deselected or expected failure.
    grep -Eq '^4 passed(, [0-9]+ warnings?)? in ' <<<"${out##*$'\n'}" || fail "a part of the server's test did not run"
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=5308 result=%s platform=%s head=%s needs=gpu\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
