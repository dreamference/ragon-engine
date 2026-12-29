#!/usr/bin/env bash
# est_minutes=3
# runs/5301.sh BUILD: a server with its defaults serves ignore_eos beside an automatic function to the cap, and refuses
# it with a response_format, a required or named choice, or one call at most. BUILD is a CUDA or HIP build directory of
# this checkout, configured with RAGON_GRAMMAR=ON. The server runs on a generated checkpoint of a few megabytes: a GPU,
# no model. A skipped test, a build of another checkout or a changed file is a FAIL. A build that is behind this commit
# is brought up to it first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)

fail() { echo "runs/5301.sh: $*" >&2; return 1; }
cached() { sed -n "s/^$1:[A-Z]*=//p" "$build/CMakeCache.txt" | head -n 1 | tr -d '\r'; }

proof() {
    local serve python out
    [[ -n $head ]] || fail "not a git checkout" || return
    git diff --quiet HEAD || fail "the checkout has changes that $head does not have" || return
    [[ -f $build/CMakeCache.txt ]] || fail "no build in $build" || return
    # pwd -W: the drive-letter form of Git's shell on Windows, which CMake writes.
    [[ $(cached CMAKE_HOME_DIRECTORY) == "$(pwd -W 2>/dev/null || pwd -P)" ]] ||
        fail "$build was built from $(cached CMAKE_HOME_DIRECTORY)" || return
    # Without the grammar library no request takes a grammar, and the test would pass for that reason.
    [[ $(cached RAGON_GRAMMAR) == ON ]] || fail "$build has no RAGON_GRAMMAR=ON" || return
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-serve || fail "the server does not compile" || return
    serve=$build/ragon-serve
    [[ -f $serve.exe ]] && serve=$serve.exe
    python=$(cached _Python3_EXECUTABLE)
    out=$(cd tests/server && RAGON_SERVE_BIN=$serve "${python:-python3}" -B - 2>&1 <<'PY'
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "")
from tiny_checkpoint import write_checkpoint
from tiny_server import running_server

with tempfile.TemporaryDirectory() as name:
    path = Path(name)
    write_checkpoint(path, context=2048)
    with running_server(path, "--sessions", "1", "--max-context", "2048", "--no-kv-pages",
                        "--prefix-kv-mb", "0") as client:
        sys.exit(subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_ignore_eos.py",
             "-k", "test_auto_function_is_accepted or test_ignore_eos_refusals"],
            env={**os.environ, "RAGON_SERVE_URL": client.url}).returncode)
PY
    ) || { printf '%s\n' "$out"; fail "the server's test did not pass"; return; }
    printf '%s\n' "$out"
    # One acceptance and six refusals, none skipped: a server that is not there skips them all.
    grep -Eq '^7 passed, [0-9]+ deselected in ' <<<"${out##*$'\n'}" || fail "a part of the server's test did not run"
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=5301 result=%s platform=%s head=%s needs=gpu\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
