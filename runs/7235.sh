#!/usr/bin/env bash
# est_minutes=5
# runs/7235.sh BUILD: a neighbor that sends PINGs and never reads costs this engine no memory, and one whose socket was
# full for a while keeps its connection and gets the answers to its own PINGs. Linux: the memory in use is glibc's figure.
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
    [[ "$(sed -n 's/^CMAKE_HOME_DIRECTORY:[A-Z]*=//p' "$build/CMakeCache.txt")/runs/7235.sh" -ef runs/7235.sh ]] ||
        { echo "$build is no build of this checkout" >&2; return 1; }
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-link-tests || return
    for t in pings_unread times_while_full; do
        out=$(cd "$build" && timeout 120 ./ragon-link-tests "$t" 2>&1)
        printf '%s\n' "$out"
        grep -Eq "^$t +ok " <<<"$out" || { echo "the test $t did not pass" >&2; return 1; }  # an unknown name runs nothing
    done
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=7235 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
