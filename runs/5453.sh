#!/usr/bin/env bash
# est_minutes=10
# runs/5453.sh BUILD: two stages agree over their encrypted link to move their rows by the direct cable, and go on over TLS
# when they cannot. A stand-in takes the card's place, so any machine can run it; the card itself is runs/5453_pair.sh's.
# With infiniband/verbs.h the calls into libibverbs are checked too, over a stand-in of that library.
# BUILD is any build directory of this checkout with OpenSSL 3, nlohmann_json 3, Python 3.11 and ssh-keygen: no GPU, no
# model. The build is brought up to this commit first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)
tests=(link_cable link link_probe_cli)
targets=(ragon-link-cable-tests ragon-link-tests ragon-link-probe)

proof() {
    local out t
    [[ -n $head ]] && git diff --quiet HEAD || { echo "the checkout is not a clean commit" >&2; return 1; }
    # By the file, not its name: a folder behind a link has two.
    [[ "$(sed -n 's/^CMAKE_HOME_DIRECTORY:[A-Z]*=//p' "$build/CMakeCache.txt")/runs/5453.sh" -ef runs/5453.sh ]] ||
        { echo "$build is no build of this checkout" >&2; return 1; }
    cmake "$build" >/dev/null || return
    if grep -q '^RAGON_LINK_VERBS:INTERNAL=1$' "$build/CMakeCache.txt"; then
        tests+=(link_cable_verbs) targets+=(ragon-link-cable-verbs-tests)
    else
        echo "link_cable_verbs is skipped: no infiniband/verbs.h here (libibverbs-dev)"
    fi
    cmake --build "$build" --parallel "${JOBS:-4}" --target "${targets[@]}" || return
    out=$(ctest --test-dir "$build" --no-tests=error --output-on-failure -R "^($(IFS='|'; echo "${tests[*]}"))\$" 2>&1)
    printf '%s\n' "$out"
    for t in "${tests[@]}"; do  # ctest calls a skipped test a success
        grep -Eq "Test +#[0-9]+: $t \.+ +Passed" <<<"$out" || { echo "the test $t did not pass" >&2; return 1; }
    done
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=5453 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
