#!/usr/bin/env bash
# Builds the host-only KV sharing tests (the page pool, the prefix KV store, and the R1a stress test
# tests/kv_share_stress_tests.cpp) with AddressSanitizer and UndefinedBehaviorSanitizer and runs them. No GPU and no
# CUDA toolkit beyond its headers: the sources are compiled directly with the host compiler.
#
#   scripts/host_sanitize_tests.sh
#
# CXX names the compiler (default g++); HOST_CXXFLAGS adds flags (an -I for nlohmann/json or CUDA's headers when they
# are elsewhere). RAGON_STRESS_SEED picks the stress test's extra seed (after its fixed list; a seed from the clock
# when unset, printed); RAGON_STRESS_OPS its operations per seed. UBSan halts on its first report
# (-fno-sanitize-recover), so any sanitizer report fails the run. The stress test's long run keeps ASan's
# stack-use-after-return detection off (it multiplies the run time by about 60, and the code under test keeps no
# pointers into stack frames); a short run with it on follows. Builds go to build/host-sanitize/.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=build/host-sanitize
mkdir -p "$OUT"
CXX=${CXX:-g++}
FLAGS=(-std=c++20 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined
       -Wall -Wextra -Isrc ${HOST_CXXFLAGS:-})
# The admission policy's header (kv_pool_tests) names CUDA's bf16 type: its headers only, nothing links against CUDA.
CUDA_INC=${CUDA_HOME:-/usr/local/cuda}/include
[ -f "$CUDA_INC/cuda_bf16.h" ] && FLAGS+=(-I"$CUDA_INC")
LIB=(src/core/kv_pool.cpp src/core/prefix_kv.cpp)
rm -f "$OUT/prefix_metrics" "$OUT/kv_pool" "$OUT/prefix_kv" "$OUT/kv_share_stress"
pids=()
for t in kv_pool prefix_kv kv_share_stress; do
  nice -n 10 "$CXX" "${FLAGS[@]}" "${LIB[@]}" "tests/${t}_tests.cpp" -o "$OUT/$t" &
  pids+=($!)
done
nice -n 10 "$CXX" "${FLAGS[@]}" tests/prefix_metrics_tests.cpp -o "$OUT/prefix_metrics" &  # header only
pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done  # a failed compile fails the run
export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
"$OUT/kv_pool"
"$OUT/prefix_kv"
"$OUT/prefix_metrics"
ASAN_OPTIONS=detect_stack_use_after_return=0 "$OUT/kv_share_stress"
RAGON_STRESS_OPS=150 ASAN_OPTIONS=detect_stack_use_after_return=1 "$OUT/kv_share_stress"
echo "host sanitize tests: all ok"
