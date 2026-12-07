#!/usr/bin/env bash
# The sanitizer target (docs/memory-tracking.md): configure and build the engine with ASan, LSan and UBSan
# (RAGON_SANITIZE=ON) and run the CPU-side unit tests, `ctest -L check`, with CUDA_VISIBLE_DEVICES empty so no GPU
# is touched.
#
#   scripts/asan_check.sh <build directory> [--cuda] [extra cmake arguments...]
#
# Without --cuda the build is host only (no CUDA compiler: the scheduler, HTTP, session and leak tests). With
# --cuda it uses nvcc and also builds the tests that link the CUDA engine's host code (api, admission, sampling,
# kv_pool, spec, grammar, structured, lora, safetensors, vision_input); pass the grammar and dependency prefixes as
# extra arguments, as for any CUDA build. A leak or an address error fails the test that hit it; tests/lsan.supp
# names the third-party leaks that are suppressed and why. The canary test (lsan_canary) leaks on purpose and is marked
# WILL_FAIL, so it passes only when LeakSanitizer catches the leak.
set -euo pipefail

build="$1"
shift
src="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cuda=(-DCMAKE_CUDA_COMPILER=)
if [[ "${1:-}" == --cuda ]]; then
  shift
  cuda=(-DCMAKE_CUDA_COMPILER="$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)")
fi

cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DRAGON_SANITIZE=ON "${cuda[@]}" "$@"
cmake --build "$build" -j "${JOBS:-8}"
# protect_shadow_gap=0: the CUDA driver maps memory inside ASan's shadow gap (CMakeLists.txt sets the same options on
# every check test, so a plain `ctest` in the build directory runs them the same way).
CUDA_VISIBLE_DEVICES= ctest --test-dir "$build" -L check -j "${JOBS:-8}" --output-on-failure
