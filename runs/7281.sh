#!/usr/bin/env bash
# est_minutes=4 needs=gpu
# runs/7281.sh BUILD: two sessions draft together and one graph capture of their first step fails, the draft's, the
# verify's or a commit's: both get their answers (#7281). BUILD is a CUDA build directory of this checkout whose Python
# has pytest; the checkpoints are generated. Run it while holding the GPU. A build that is behind this commit is brought
# up to it first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd -P)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)

fail() { echo "runs/7281.sh: $*" >&2; return 1; }

proof() {
    local out name
    git diff --quiet HEAD || fail "the checkout has changes that $head does not have" || return
    grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$(pwd -P)" "$build/CMakeCache.txt" ||
        fail "$build is no build of this checkout" || return
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-serve ragon-cuda-watch || fail "it does not compile" ||
        return
    out=$(PYTEST_ADDOPTS="${PYTEST_ADDOPTS:-} -rA -k failed_capture_of_a_batch" \
        ctest --test-dir "$build" --no-tests=error -V -R '^tiny_flags$' 2>&1)
    printf '%s\n' "$out"
    for name in "1-draft" "2-verify" "3-commit state" "4-commit"; do  # by name: a case that did not run proves nothing
        grep -qF "PASSED" <<<"$(grep -F "test_a_failed_capture_of_a_batch_leaves_its_answers[$name]" <<<"$out")" ||
            fail "the case $name did not pass" || return
    done
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=7281 result=%s platform=%s head=%s needs=gpu\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
