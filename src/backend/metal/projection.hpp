// The format of the Metal target's attention and DeltaNet projections, from RAGON_METAL_PROJ. Rule: Q4 (the
// Mac-native 4-bit, converted at load from the checkpoint's FP8) unless RAGON_METAL_PROJ=fp8 keeps the FP8 as
// shipped. Reason: Q4 holds quality (a paired 39-task coding night resolved 28 with Q4 against 26 with FP8) and
// writes faster: 103 against 78 tokens/s on a short prompt on an M5 Max.
#pragma once

#include <cstring>

namespace ragon::metal {

enum class Proj { kQ4, kFp8, kUnknown };

// env: the value of RAGON_METAL_PROJ, or null when it is not set.
inline Proj projection(const char* env) {
  if (!env || std::strcmp(env, "q4") == 0) return Proj::kQ4;
  if (std::strcmp(env, "fp8") == 0) return Proj::kFp8;
  return Proj::kUnknown;
}

inline const char* projection_name(Proj p) { return p == Proj::kQ4 ? "q4" : p == Proj::kFp8 ? "fp8" : "unknown"; }

}  // namespace ragon::metal
