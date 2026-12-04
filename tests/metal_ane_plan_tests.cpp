// Quick check of the Neural Engine slice's plan: no ANE, no GPU, no model weights.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "backend/metal/ane_plan.hpp"

using namespace ragon::metal::ane;

static int fails = 0;
#define CHECK(c)                                          \
  do {                                                    \
    if (!(c)) {                                           \
      std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); \
      ++fails;                                            \
    }                                                     \
  } while (0)

int main() {
  // half conversion: exact values, rounding, subnormals, overflow
  CHECK(float_to_half(1.0f) == 0x3c00 && half_to_float(0x3c00) == 1.0f);
  CHECK(float_to_half(-2.0f) == 0xc000);
  CHECK(float_to_half(65504.0f) == 0x7bff && float_to_half(1.0e9f) == 0x7c00);
  CHECK(float_to_half(5.9604645e-8f) == 0x0001 && float_to_half(4.0e-8f) == 0x0001 && float_to_half(1.0e-8f) == 0);
  for (uint32_t h = 0; h < 0x7c00; h += 7) CHECK(float_to_half(half_to_float(uint16_t(h))) == h);

  // share: multiples of the alignment, at most half, the GPU's rest a multiple of 64
  CHECK(ane_channels(17408, 3840, 256) == 3840);
  CHECK(ane_channels(17408, 99999, 256) == 8704);
  CHECK((17408 - ane_channels(17408, 3900, 256)) % 64 == 0 && ane_channels(17408, 3900, 256) == 3840);
  CHECK(ane_channels(17408, 100, 256) == 0);

  // int8 rows: scale = max/127, round trip within half a step
  const int rows = 4, cols = 64;
  std::vector<uint16_t> w(rows * cols);
  for (int i = 0; i < rows * cols; ++i) w[i] = float_to_half(std::sin(float(i) * 0.37f) * (1 + i / cols));
  std::vector<int8_t> q(rows * cols);
  std::vector<uint16_t> sc(rows);
  quantize_rows(w.data(), rows, cols, q.data(), sc.data());
  double worst = 0;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      worst = std::fmax(worst, std::fabs(half_to_float(w[r * cols + c]) - q[r * cols + c] * half_to_float(sc[r])) / half_to_float(sc[r]));
  CHECK(worst <= 0.51);
  {  // the clip lowers the squared error of a row with one outlier against the plain max scale
    std::vector<uint16_t> r(256);
    for (int i = 0; i < 256; ++i) r[i] = float_to_half(i == 7 ? 8.0f : 0.5f * std::sin(float(i)));
    std::vector<int8_t> qq(256);
    uint16_t ss;
    quantize_rows(r.data(), 1, 256, qq.data(), &ss);
    double e = 0, e0 = 0;
    const float s0 = 8.0f / 127.0f;
    for (int i = 0; i < 256; ++i) {
      const float v = half_to_float(r[i]);
      e += std::pow(v - qq[i] * half_to_float(ss), 2);
      e0 += std::pow(v - std::nearbyint(v / s0) * s0, 2);
    }
    CHECK(e < e0);
  }
  uint16_t s2[4];
  std::memcpy(s2, sc.data(), 8);
  scale_rows(s2, 4, 2.0f);
  CHECK(std::fabs(half_to_float(s2[0]) / half_to_float(sc[0]) - 2.0f) < 2e-3f);

  // blob: header, chunk offsets 64-aligned, data where the chunk header says, tags
  const int H = 64, ne = 128;
  std::vector<int8_t> qg(ne * H, 1), qu(ne * H, 2), qd(H * ne, 3);
  std::vector<uint16_t> sg(ne, 0x3c00), su(ne, 0x3c00), sd(H, 0x3c00);
  const Blob b = build_blob(H, ne, qg.data(), sg.data(), qu.data(), su.data(), qd.data(), sd.data());
  uint32_t cnt, ver;
  std::memcpy(&cnt, b.bytes.data(), 4);
  std::memcpy(&ver, b.bytes.data() + 4, 4);
  CHECK(cnt == 6 && ver == 2 && b.off[0] == 64);
  for (int i = 0; i < 6; ++i) {
    CHECK(b.off[i] % 64 == 0);
    uint32_t magic, tag;
    uint64_t size, data;
    std::memcpy(&magic, b.bytes.data() + b.off[i], 4);
    std::memcpy(&tag, b.bytes.data() + b.off[i] + 4, 4);
    std::memcpy(&size, b.bytes.data() + b.off[i] + 8, 8);
    std::memcpy(&data, b.bytes.data() + b.off[i] + 16, 8);
    CHECK(magic == 0xDEADBEEF && tag == (i % 2 ? 1u : 4u) && data == b.off[i] + 64);
    CHECK(i + 1 == 6 || b.off[i + 1] >= data + size);
  }
  CHECK(b.bytes[b.off[2] + 64] == 2 && b.bytes[b.off[4] + 64] == 3 && b.bytes.size() % 64 == 0);

  // MIL: the dialect Apple's compiler accepts here, the three weights at their offsets, silu, the output
  const std::string m = fused_mil(H, ne, 256, b);
  CHECK(m.find("program(1.3)") == 0 && m.find("func main<ios18>(tensor<fp16, [1, 64, 1, 256]> x)") != std::string::npos);
  CHECK(m.find("constexpr_blockwise_shift_scale(data = tensor<int8, [128, 64, 1, 1]>") != std::string::npos);
  CHECK(m.find("constexpr_blockwise_shift_scale(data = tensor<int8, [64, 128, 1, 1]>") != std::string::npos);
  CHECK(m.find("offset = uint64(" + std::to_string(b.off[4]) + ")") != std::string::npos);
  CHECK(m.find("silu(x = g)") != std::string::npos && m.find("} -> (y);") != std::string::npos);
  std::printf(fails ? "metal_ane_plan_tests: %d FAILED\n" : "metal_ane_plan_tests: ok\n", fails);
  return fails != 0;
}
