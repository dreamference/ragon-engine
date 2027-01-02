#!/usr/bin/env bash
# est_minutes=5
# runs/7242.sh BUILD: a paired neighbor that opens ever new sessions, or sends messages that nobody takes, costs this
# engine a bounded amount of memory and then its connection; four conversations at once, the most a driver has, never
# meet the limit, over TLS and over the cable's stand-in. Linux: the memory in use is glibc's figure.
# BUILD is any build directory of this checkout with OpenSSL 3 and nlohmann_json 3: no GPU, no model. The build is brought
# up to this commit first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)

proof() {
    local out t
    [[ -n $head ]] && git diff --quiet HEAD || { echo "the checkout is not a clean commit" >&2; return 1; }
    # By the file, not its name: a folder behind a link has two.
    [[ "$(sed -n 's/^CMAKE_HOME_DIRECTORY:[A-Z]*=//p' "$build/CMakeCache.txt")/runs/7242.sh" -ef runs/7242.sh ]] ||
        { echo "$build is no build of this checkout" >&2; return 1; }
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-link-tests ragon-link-cable-tests ragon-pair-tests || return
    for t in link:sessions_{begun,refused,credit,empty,honest,churn,ways_out} link:messages_{waiting,honest_large} link-cable:many_conversations; do
        out=$(cd "$build" && timeout 300 "./ragon-${t%%:*}-tests" "${t#*:}" 2>&1)
        printf '%s\n' "$out"
        grep -Eq "^${t#*:} +ok " <<<"$out" || { echo "the test ${t#*:} did not pass" >&2; return 1; }  # an unknown name runs nothing
    done
    out=$(cd "$build" && timeout 300 ./ragon-pair-tests rapid-cancel 2>&1)
    printf '%s\n' "$out"
    grep -Eq "^all ok$" <<<"$out" || { echo "the test rapid-cancel did not pass" >&2; return 1; }
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=7242 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
