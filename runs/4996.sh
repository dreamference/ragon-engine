#!/usr/bin/env bash
# est_minutes=1
# runs/4996.sh BUILD tests a refused head launch on the CPU, alongside a successful pick.
set -u
build=$(realpath "${1:-build}")
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)
proof() {
    [[ -n $head ]] && git diff --quiet HEAD || return 1
    grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$(pwd -P)" "$build/CMakeCache.txt" || return 1
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-glm53-picks-tests || return 1
    local output code name
    output=$(ctest --test-dir "$build" --output-on-failure --no-tests=error -R '^glm53_picks_(clean|refused)$')
    code=$?
    printf '%s\n' "$output"
    (( code == 0 )) || return 1
    for name in glm53_picks_clean glm53_picks_refused; do
        grep -Eq "Test +#[0-9]+: $name \\.+ +Passed" <<<"$output" || return 1
    done
}
result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=4996 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
