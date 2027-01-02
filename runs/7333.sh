#!/usr/bin/env bash
# est_minutes=3
# needs=none
set -u
root=$(cd "$(dirname "$0")/.." && pwd -P) || exit 1
head=$(git -C "$root" rev-parse HEAD) || exit 1
platform=$(uname -s | tr '[:upper:]' '[:lower:]')
proof() {
    if [[ $# -eq 1 ]]; then
        build=$1
    else
        build=$(mktemp -d) || return 1
        trap 'rm -rf -- "$build"' EXIT
    fi
    cmake -S "$root" -B "$build" -DCMAKE_CUDA_COMPILER=NOTFOUND || return 1
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-api-tests || return 1
    ctest --test-dir "$build" --no-tests=error -R '^api$' --output-on-failure
}
result=FAIL
proof "$@" && result=PASS
echo "RUN-RESULT issue=7333 result=$result platform=$platform head=$head needs=none"
[[ $result == PASS ]]
