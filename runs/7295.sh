#!/usr/bin/env bash
# est_minutes=6
# Pass a configured host build of this checkout. Build and exercise every pair case and the link.
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
head=$(git -C "$root" rev-parse HEAD)
build=$(cd "${1:-build}" && pwd) || build=
proof() {
    [[ -n $build && -f $build/CMakeCache.txt ]] || return 1
    [[ "$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$build/CMakeCache.txt")" -ef $root ]] || return 1
    cmake -S "$root" -B "$build" &&
        cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-pair-tests ragon-link-tests &&
        ctest --test-dir "$build" -j 8 --no-tests=error --output-on-failure -R '^advisor_pair_(coverage$|case_)' &&
        ctest --test-dir "$build" --no-tests=error --output-on-failure -R '^link$'
}
result=FAIL
if proof; then result=PASS; fi
printf 'RUN-RESULT issue=7295 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
