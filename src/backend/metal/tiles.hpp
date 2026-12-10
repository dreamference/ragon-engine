// Plane tiles: the one layout of NVFP4 and FP8 projection weights on the Metal backend.
// Adapted from Splash (github.com/incoai/splash) at 63603d4, Apache-2.0 (third_party/splash/LICENSE); changed: the
// 64-row plane tile [N/64][group][64][bytes] addressed our own way, packed on the host from the checkpoint's
// row-major tensors; no Splash code is copied. kernels.metal (tp_fp4, tp_fp4_scale, tp_fp8) reads the same layout.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ragon::metal::tiles {

// Rows are padded to a whole tile; the padding is zero.
inline size_t rows64(uint32_t N) { return (size_t(N) + 63) / 64 * 64; }

// NVFP4: codes (16 bytes = 32 values a group) and E4M3 scales (2 bytes a group), K a multiple of 32.
inline size_t fp4_bytes(uint32_t N, uint32_t K) { return rows64(N) * K / 2; }
inline size_t fp4_scale_bytes(uint32_t N, uint32_t K) { return rows64(N) * K / 16; }
// FP8: values (64 bytes = 64 values a group), K a multiple of 64.
inline size_t fp8_bytes(uint32_t N, uint32_t K) { return rows64(N) * K; }

// Tile t (rows 64t .. 64t+63) of a row-major NVFP4 tensor w [N][K/2], sc [N][K/16] into wp, sp (whole tensors);
// one tile at a time, so the caller can spread the tiles over threads. The output tile is written whole.
inline void pack_fp4_tile(const uint8_t* w, const uint8_t* sc, uint32_t N, uint32_t K, size_t t, uint8_t* wp,
                          uint8_t* sp) {
  const size_t G = K / 32;
  uint8_t* wt = wp + t * G * 1024;
  uint8_t* st = sp + t * G * 128;
  for (size_t r = 0; r < 64; ++r)  // row by row: the source is read in order (the first load pages it in)
    for (size_t g = 0; g < G; ++g) {
      const size_t n = t * 64 + r;
      uint8_t* wo = wt + g * 1024 + r * 16;
      uint8_t* so = st + g * 128 + r * 2;
      if (n < N) {
        std::memcpy(wo, w + n * (K / 2) + g * 16, 16);
        std::memcpy(so, sc + n * (K / 16) + g * 2, 2);
      } else {
        std::memset(wo, 0, 16);
        std::memset(so, 0, 2);
      }
    }
}

// Tile t of a row-major FP8 tensor w [N][K] into wp.
inline void pack_fp8_tile(const uint8_t* w, uint32_t N, uint32_t K, size_t t, uint8_t* wp) {
  const size_t G = K / 64;
  uint8_t* wt = wp + t * G * 4096;
  for (size_t r = 0; r < 64; ++r)
    for (size_t g = 0; g < G; ++g) {
      const size_t n = t * 64 + r;
      uint8_t* o = wt + g * 4096 + r * 64;
      if (n < N) std::memcpy(o, w + n * K + g * 64, 64);
      else std::memset(o, 0, 64);
    }
}

}  // namespace ragon::metal::tiles
