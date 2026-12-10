// The Neural Engine feed-forward slice as plain data (no Objective-C, no device): how many channels it takes, the
// int8 weights and the MIL program text. ane_ffn.mm runs what this builds; tests/metal_ane_plan_tests.cpp checks it
// without an ANE or a model. Rule: int8 weights with one fp16 scale per output channel run the ANE at twice the
// fp16 rate (14.8 against 7.5 TOPS at 5120 x 17408); per-block scales do not compile.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ragon::metal::ane {

float half_to_float(uint16_t h);
uint16_t float_to_half(float f);

// Channels of the intermediate width the ANE takes: ne_req rounded down to a multiple of align, at most half of
// ffn, and the GPU's remainder must keep the matmul's 64-wide tiles (ffn - ne a multiple of 64).
int ane_channels(int ffn, int ne_req, int align = 64);

// The split's memory beside the start plan, in MB, for `channels` intermediate channels of the 64-layer target. macOS
// wires the slices' int8 weights (64 x 3 x 5120 x channels bytes) and surfaces while the ANE runs a short layer-major
// window (the first request, a long prompt's 2- or 3-chunk tail) and lets them go 15-20 s later; the start plan does
// not hold them. Measured on an M5 Pro 64 GB (12-10, 1 x 131,072 at share 5120): available memory fell 5,781 MB
// under the plan's loaded figure, never under it with the split off. This is that plus one macOS level (655 MB),
// scaled by the channels: 6,437 MB at 5120 (the M5 Pro's share), 4,506 MB at 3584 (the M5 Max's).
inline long working_set_mb(int channels) { return channels <= 0 ? 0 : (long(channels) * 6437 + 5119) / 5120; }

// rows x cols half values -> int8 + one fp16 scale per row (row max / 127).
void quantize_rows(const uint16_t* w, int rows, int cols, int8_t* q, uint16_t* scale);

// Multiplies the fp16 row scales by a global factor (the matmul's tensor scale).
void scale_rows(uint16_t* scale, int rows, float f);

// One layer's weights file: chunks [gate q, gate scale, up q, up scale, down q, down scale], each a 64-byte header
// plus its data padded to 64 bytes, after the 64-byte file header. off[i] is chunk i's header position.
struct Blob {
  std::vector<uint8_t> bytes;
  uint64_t off[6] = {};
};
Blob build_blob(int hidden, int ne, const int8_t* qg, const uint16_t* sg, const int8_t* qu, const uint16_t* su,
                const int8_t* qd, const uint16_t* sd);

// The fused slice: y = down(silu(gate(x)) * up(x)) over x [1, hidden, 1, rows] fp16, ne intermediate channels.
std::string fused_mil(int hidden, int ne, int rows, const Blob& blob);

}  // namespace ragon::metal::ane
