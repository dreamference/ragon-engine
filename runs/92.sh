#!/usr/bin/env bash
# est_minutes=10
# runs/92.sh BUILD: a stage of the Mac chain answers "advisor-record" and "advisor-probe N" on its --listen port from before
# its load on, and the link it carries is the one of before. BUILD is any build directory of this checkout with OpenSSL 3,
# nlohmann_json 3, Python 3.11, ssh-keygen, PCRE2 and ICU: no GPU, no model. A test that is skipped or missing is a FAIL.
# The build is brought up to this commit first (JOBS compilers, 4 by default).
set -u
build=${1:-build}
[[ -d $build ]] && build=$(cd "$build" && pwd)
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)
tests=(stage_link_service mac_stage_link_startup mac_stage_chain_cli link link_certificate link_probe_cli)

proof() {
    local out t
    [[ -n $head ]] && git diff --quiet HEAD || { echo "the checkout is not a clean commit" >&2; return 1; }
    [[ "$(sed -n 's/^CMAKE_HOME_DIRECTORY:[A-Z]*=//p' "$build/CMakeCache.txt")" == "$(pwd -P)" ]] ||
        { echo "$build is no build of this checkout" >&2; return 1; }
    cmake --build "$build" --parallel "${JOBS:-4}" --target ragon-stage-link-service-tests ragon-mac-stage-chain-cli \
        ragon-link-tests ragon-link-certificate-tests ragon-link-probe || return
    out=$(ctest --test-dir "$build" -j "${JOBS:-4}" --no-tests=error --output-on-failure -R "^($(IFS='|'; echo "${tests[*]}"))\$" 2>&1)
    printf '%s\n' "$out"
    for t in "${tests[@]}"; do  # ctest calls a skipped test a success
        grep -Eq "Test +#[0-9]+: $t \.+ +Passed" <<<"$out" || { echo "the test $t did not pass" >&2; return 1; }
    done
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=92 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
[[ $result == PASS ]]
