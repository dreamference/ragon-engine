#!/usr/bin/env bash
# Compile check for the HIP backend on Linux x86-64: configure and build for gfx1151 (AMD Strix
# Halo) with the TheRock toolchain, and run nothing (no GPU). It is what the hip-linux-compile
# workflow runs, so it can be tried on any Ubuntu 24.04 box:
#
#   scripts/hip_linux_compile_check.sh <TheRock dist directory> <build directory>
#
# Ubuntu ships PCRE2 without its CMake package, so this exercises the pkg-config fallback; TheRock
# ships no clang-scan-deps, so C++ module scanning is off (a configure flag, not a source change).
set -euo pipefail

rocm="$(cd "$1" && pwd)"
build="$2"
src="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export PATH="$rocm/bin:$PATH"
cmake -S "$src" -B "$build" -G Ninja -DRAGON_BACKEND=hip -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="$rocm/llvm/bin/clang++" -DCMAKE_CXX_COMPILER="$rocm/llvm/bin/clang++" \
  -DCMAKE_C_COMPILER="$rocm/llvm/bin/clang" -DCMAKE_PREFIX_PATH="$rocm" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

# The checks that make a green build mean what it says.
grep -q 'PCRE2_PC' "$build/CMakeCache.txt" || { echo "the PCRE2 pkg-config fallback was not used" >&2; exit 1; }
grep -q -- '--offload-arch=gfx1151' "$build/compile_commands.json" || { echo "no compile line targets gfx1151" >&2; exit 1; }

cmake --build "$build" -j "$(nproc)"
test -x "$build/ragon-run" || { echo "ragon-run was not built" >&2; exit 1; }
echo "hip-linux-compile: gfx1151 build ok (TheRock $(cat "$rocm/.info/version" 2>/dev/null || echo unknown))"
