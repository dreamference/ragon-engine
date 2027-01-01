#!/usr/bin/env bash
# est_minutes=3
# runs/5303.sh BUILD checks a grammar-enabled CPU build with the test tokenizer (RAGON_TOKENIZER_JSON).
set -u
build=$(cd "${1:-build}" && pwd -P) || build=
cd "$(dirname "$0")/.." || exit 1
# git archive fills in the revision when the build host receives an export without a checkout.
head='$Format:%H$'

proof() {
    if [[ ! $head =~ ^[0-9a-f]{40}$ ]]; then
        head=$(git rev-parse --verify HEAD) && git diff --quiet HEAD || return 1
    fi
    [[ -n $build ]] && grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$(pwd -W 2>/dev/null || pwd -P)" "$build/CMakeCache.txt" || return 1
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-api-tests ragon-grammar-tests ragon-structured-tests || return 1
    local name out
    for name in api grammar structured; do
        out=$(ctest --test-dir "$build" --no-tests=error --output-on-failure -R "^${name}$") ||
            { printf '%s\n' "$out"; return 1; }
        printf '%s\n' "$out"
        grep -Eq "Test +#[0-9]+: ${name} \\.+ +Passed" <<<"$out" || return 1
    done
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=5303 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "${head:-unknown}"
[[ $result == PASS ]]
