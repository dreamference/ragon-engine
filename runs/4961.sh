#!/usr/bin/env bash
# est_minutes=3
# needs=gpu (native Metal with generated weights)
# runs/4961.sh [Metal build] [stand-in build]. Missing build directories are configured from this checkout.
# The stand-in is built by the host-only CMake configuration (RAGON_BACKEND=cuda with no CUDA compiler).
set -u
root=$(cd "$(dirname "$0")/.." && pwd -P) || exit 1
metal=${1:-build-metal}
host=${2:-build-host}
head=$(git -C "$root" rev-parse HEAD) || exit 1
platform=$(uname -s | tr '[:upper:]' '[:lower:]')
passed() {
    local build=$1 name=$2 out
    out=$(ctest --test-dir "$build" --no-tests=error --output-on-failure -R "^$name\$" 2>&1) || {
        printf '%s\n' "$out" >&2
        return 1
    }
    printf '%s\n' "$out"
    grep -Eq "Test +#[0-9]+: $name \.+ +Passed" <<<"$out"
}
proof() {
    [[ $platform == darwin ]] || return 1
    git -C "$root" diff --quiet HEAD || return 1
    [[ -f $metal/CMakeCache.txt ]] || cmake -S "$root" -B "$metal" -DRAGON_BACKEND=metal -DRAGON_GRAMMAR=OFF || return 1
    [[ -f $host/CMakeCache.txt ]] || cmake -S "$root" -B "$host" -DRAGON_BACKEND=cuda -DCMAKE_CUDA_COMPILER= || return 1
    local build
    for build in "$metal" "$host"; do
        grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$root" "$build/CMakeCache.txt" || return 1
    done
    cmake --build "$host" --parallel "${JOBS:-4}" --target ragon-metal-serve-standin &&
    cmake --build "$metal" --parallel "${JOBS:-4}" --target ragon-serve ragon-metal-serve-pictures-tests &&
    passed "$host" layers &&
    passed "$host" layers_selftest &&
    passed "$host" metal_parity &&
    passed "$host" metal_spec_block &&
    passed "$metal" metal_serve_pictures &&
    passed "$metal" metal_pictures
}
result=FAIL
proof && result=PASS
echo "RUN-RESULT issue=4961 result=$result platform=$platform head=$head needs=gpu"
[[ $result == PASS ]]
