#!/usr/bin/env bash
# est_minutes=3
# runs/5113.sh BUILD: the DGX Spark advisor's prompt kernels, at 16 and 8 bits. The projections and the attention on the
# matrix units stay within their error bounds and refuse a wrong row, scale or slice; a token has the same bits in a
# piece of any size and when it is written; the other kernels give the bits of their references. BUILD is a finished
# CUDA build of this commit with the glm53 tests; it needs the GPU and about 4 GiB of its memory, no weights.
set -u
build=$(cd "${1:-build}" && pwd) || exit 1
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD) || exit 1
result=FAIL
tests='dsa dsa_matrix kda linear linear_launches_blocked linear_launches_row linear_matrix linear_order linear_wide moe pair_starts w8'
want=$(printf 'glm53_%s\n' $tests)
# The build must be this checkout's, clean and up to date: building it again changes nothing then.
if grep -Fqx "CMAKE_HOME_DIRECTORY:INTERNAL=$PWD" "$build/CMakeCache.txt" && [[ -z $(git status --porcelain -uno) ]] &&
    cmake --build "$build" -j 8 >/dev/null &&
    found=$(ctest --test-dir "$build" -N | sed -n 's/^ *Test *#[0-9]*: *//p' | grep -Fx "$want" | LC_ALL=C sort) &&
    [[ $found == "$want" ]] &&
    ctest --test-dir "$build" --no-tests=error --output-on-failure -R "^($(tr '\n' '|' <<<"$found" | sed 's/|$//'))$" &&
    "$build/ragon-pair-tests" together-shared-pieces && "$build/ragon-pair-tests" reuse-chunk; then
    result=PASS
fi
printf 'RUN-RESULT issue=5113 result=%s platform=%s head=%s needs=gpu\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
