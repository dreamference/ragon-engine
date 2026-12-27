#!/usr/bin/env bash
# est_minutes=5 needs=none platform=spark,linux kit=none
# Work package #4914, the part that needs no box: the rules of the shared memory (#4477), the Windows memory reading against
# stand-ins (#3326), the link certificate's 100 years (#347) and the refusals before a load (#546). Builds the tests without a GPU
# compiler in a folder of its own. The native part is runs/4914.ps1.
# Needs cmake, ninja or make, a C++20 compiler, OpenSSL 3, nlohmann_json 3 and Python 3.11.
set -u
cd "$(dirname "$0")/.." || exit 1
# The runner names the commit and the platform; by hand they are read here.
head=${RUN_HEAD:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}
platform=${RUN_PLATFORM:-$([[ $(uname -m) == aarch64 ]] && echo spark || echo linux)}
work=$(mktemp -d) || exit 1
trap 'rm -rf -- "$work"' EXIT
tests='advisor_packed_load|link_certificate|ragon-packed-half-tests|windows_memory'
result=FAIL
# --no-tests=error and the count: a test that is gone or left out of the build is no pass.
if cmake -S . -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER= -DRAGON_GRAMMAR=OFF >"$work/log" 2>&1 &&
    cmake --build "$work/build" -j "${JOBS:-4}" --target ragon-packed-load-tests ragon-link-certificate-tests \
        ragon-packed-half-tests ragon-windows-memory-tests >>"$work/log" 2>&1 &&
    ctest --test-dir "$work/build" --no-tests=error --output-on-failure -R "^($tests)\$" >"$work/tests" 2>&1 &&
    grep -q '100% tests passed.* out of 4$' "$work/tests" && ! grep -q 'Skipped' "$work/tests"; then
    result=PASS
fi
[[ -f $work/tests ]] && tail -n 30 "$work/tests" || tail -n 30 "$work/log"
printf 'RUN-RESULT issue=4914 result=%s platform=%s head=%s needs=none\n' "$result" "$platform" "$head"
[[ $result == PASS ]]
