#!/usr/bin/env bash
# est_minutes=3
# needs=gpu
# Read the same generated prompt alone, then with four readers on the Metal device.
set -u
root=$(cd "$(dirname "$0")/.." && pwd -P) || exit 1
build=${1:-build-metal}
head=$(git -C "$root" rev-parse HEAD) || exit 1
platform=$(uname -s | tr '[:upper:]' '[:lower:]')
proof() {
    [[ $platform == darwin ]] || return 1
    [[ -f $build/CMakeCache.txt ]] || cmake -S "$root" -B "$build" -DRAGON_BACKEND=metal -DRAGON_GRAMMAR=OFF || return 1
    grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$root" "$build/CMakeCache.txt" || return 1
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-metal-serve-pictures-tests || return 1
    local exe="$build/ragon-metal-serve-pictures-tests" failed=0 pid
    local -a pids=()
    "$exe" --repeated-ring || failed=1
    for _ in 1 2 3 4; do "$exe" --repeated-ring & pids+=("$!"); done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    return "$failed"
}
result=FAIL
proof && result=PASS
echo "RUN-RESULT issue=7304 result=$result platform=$platform head=$head needs=gpu"
[[ $result == PASS ]]
