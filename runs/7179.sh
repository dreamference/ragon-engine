#!/usr/bin/env bash
# est_minutes=6
# runs/7179.sh: on a Mac, equal prompts give equal logits and K/V rows in one model and from one load to the next, with the
# default Q4 projections, on made weights whose attention rows are wider than the gated-delta rows. Needs an Apple GPU,
# cmake and ninja on PATH (DEPS names a prefix with the libraries, as for any Metal build); no model file. The check has
# its own limit of 120 s: a stalled GPU wait counts as FAIL.
set -u
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD 2>/dev/null || echo unknown)
work=$(mktemp -d) || exit 1
trap 'rm -rf "$work"' EXIT
result=FAIL
if cmake -S . -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAGON_BACKEND=metal -DRAGON_GRAMMAR=OFF \
        ${DEPS:+-DCMAKE_PREFIX_PATH="$DEPS" -DOPENSSL_ROOT_DIR="$DEPS"} > "$work/configure.log" 2>&1 &&
    cmake --build "$work/build" --parallel 6 --target ragon-metal-equal-prompts-tests > "$work/build.log" 2>&1 &&
    ctest --test-dir "$work/build" -R '^metal_equal_prompts$' --no-tests=error --output-on-failure; then
    result=PASS
else
    tail -n 5 "$work/configure.log" "$work/build.log" 2>/dev/null
fi
printf 'RUN-RESULT issue=7179 result=%s platform=%s head=%s needs=gpu\n' "$result" "$(uname -sm | tr ' ' -)" "$head"
[[ $result == PASS ]]
