#!/usr/bin/env bash
# est_minutes=1
# Run with a matching ragon-vision-input-tests binary, or build the decoder subset on Linux with
# a C++20 compiler and development headers for HIP, nlohmann-json, libpng, libjpeg and libwebp.
# HIP_INCLUDE_DIR can point to unpacked headers. No HIP libraries, device or model are used.
set -euo pipefail

platform=$(uname -s)
cd "$(dirname "$0")/.."
head=$(git rev-parse HEAD)
build=
finish() {
  local status=$? result=FAIL
  if [[ -n $build ]]; then rm -rf -- "$build"; fi
  if [[ $status == 0 ]]; then result=PASS; fi
  printf 'RUN-RESULT issue=6834 result=%s platform=%s head=%s needs=none\n' "$result" "$platform" "$head"
  if [[ $status != 0 ]]; then exit 1; fi
}
trap finish EXIT

case $# in
  0)
    build=$(mktemp -d)
    flags=$(pkg-config --cflags --libs libpng libjpeg libwebp)
    read -r -a codec_flags <<< "$flags"
    # The unity build also supports older HIP headers that define host helpers out of line.
    cat > "$build/decoders.cpp" <<'CPP'
#include "serve/host_memory.cpp"
#include "serve/image_input.cpp"
#include "tests/vision_input_tests.cpp"
CPP
    "${CXX:-c++}" -std=c++20 -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
      -DRAGON_BACKEND_HIP -D__HIP_PLATFORM_AMD__ -DRAGON_VISION_DECODERS_ONLY \
      -isystem "${HIP_INCLUDE_DIR:-/opt/rocm/include}" -Isrc -I. "$build/decoders.cpp" \
      "${codec_flags[@]}" -pthread -o "$build/vision-decoders"
    binary=$build/vision-decoders
    ;;
  1) binary=$1 ;;
  *) echo "usage: runs/6834.sh [absolute-path-to-ragon-vision-input-tests]" >&2; exit 1 ;;
esac
"$binary" --decoders
