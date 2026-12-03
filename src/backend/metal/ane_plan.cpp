#include "backend/metal/ane_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ragon::metal::ane {

float half_to_float(uint16_t h) {
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  float v;
  if (e == 0) v = std::ldexp(float(m), -24);
  else if (e == 31) v = m ? NAN : INFINITY;
  else v = std::ldexp(float(m | 1024), int(e) - 25);
  return s ? -v : v;
}

uint16_t float_to_half(float f) {
  if (std::isnan(f)) return 0x7e00;
  const uint16_t s = std::signbit(f) ? 0x8000 : 0;
  f = std::fabs(f);
  if (f >= 65520.0f) return s | 0x7c00;
  if (f < 2.9802322e-8f) return s;  // below half the smallest subnormal (2^-25)
  int ex;
  const float fr = std::frexp(f, &ex);  // f = fr * 2^ex, fr in [0.5, 1)
  if (ex < -13) {                       // subnormal: units of 2^-24
    return s | uint16_t(std::nearbyint(std::ldexp(f, 24)));
  }
  const uint32_t mant = uint32_t(std::nearbyint(std::ldexp(fr, 11)));  // 1024..2048
  return s | uint16_t(((ex + 14) << 10) + (mant - 1024));
}

int ane_channels(int ffn, int ne_req, int align) {
  int ne = std::min(ne_req, ffn / 2) / align * align;
  while (ne > 0 && (ffn - ne) % 64) ne -= align;
  return std::max(ne, 0);
}

void quantize_rows(const uint16_t* w, int rows, int cols, int8_t* q, uint16_t* scale) {
  // One scale a row: the clip that minimises the squared error. A row's largest weights set the step, and most
  // weights sit far below them; clipping the few outliers cut the next-token KL of a prompt from 4e-3 to (see report).
  static const float clips[] = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f};
  std::vector<float> f(cols);
  for (int r = 0; r < rows; ++r) {
    float m = 0;
    for (int c = 0; c < cols; ++c) {
      f[c] = half_to_float(w[size_t(r) * cols + c]);
      m = std::max(m, std::fabs(f[c]));
    }
    float best_s = 0, best_e = INFINITY;
    uint16_t best_h = 0;
    for (float k : clips) {
      const uint16_t sh = float_to_half(m * k / 127.0f);
      const float s = half_to_float(sh);
      if (s <= 0) continue;
      float e = 0;
      for (int c = 0; c < cols; ++c) {
        const float v = std::fmax(-127.0f, std::fmin(127.0f, std::nearbyint(f[c] / s)));
        const float d = f[c] - v * s;
        e += d * d;
      }
      if (e < best_e) {
        best_e = e;
        best_s = s;
        best_h = sh;
      }
    }
    scale[r] = best_h;
    for (int c = 0; c < cols; ++c)
      q[size_t(r) * cols + c] = best_s > 0 ? int8_t(std::fmax(-127.0f, std::fmin(127.0f, std::nearbyint(f[c] / best_s)))) : 0;
  }
}

void scale_rows(uint16_t* scale, int rows, float f) {
  for (int r = 0; r < rows; ++r) scale[r] = float_to_half(half_to_float(scale[r]) * f);
}

Blob build_blob(int hidden, int ne, const int8_t* qg, const uint16_t* sg, const int8_t* qu, const uint16_t* su,
                const int8_t* qd, const uint16_t* sd) {
  const void* ptr[6] = {qg, sg, qu, su, qd, sd};
  const size_t bytes[6] = {size_t(ne) * hidden, size_t(ne) * 2, size_t(ne) * hidden, size_t(ne) * 2,
                           size_t(hidden) * ne, size_t(hidden) * 2};
  const uint32_t tag[6] = {4, 1, 4, 1, 4, 1};  // int8 = 4, fp16 = 1 (as Apple's own compiler writes them)
  Blob b;
  size_t pos = 64;
  for (int i = 0; i < 6; ++i) {
    b.off[i] = pos;
    pos += 64 + (bytes[i] + 63) / 64 * 64;
  }
  b.bytes.assign(pos, 0);
  uint32_t* fh = reinterpret_cast<uint32_t*>(b.bytes.data());
  fh[0] = 6;
  fh[1] = 2;
  for (int i = 0; i < 6; ++i) {
    uint8_t* c = b.bytes.data() + b.off[i];
    const uint32_t magic = 0xDEADBEEF;
    const uint64_t sz = bytes[i], data = b.off[i] + 64;
    std::memcpy(c, &magic, 4);
    std::memcpy(c + 4, &tag[i], 4);
    std::memcpy(c + 8, &sz, 8);
    std::memcpy(c + 16, &data, 8);
    std::memcpy(c + 64, ptr[i], bytes[i]);
  }
  return b;
}

namespace {
std::string conv_weight(const char* name, int co, int ci, uint64_t ow, uint64_t os) {
  const std::string n = name, d = std::to_string(co), c = std::to_string(ci);
  return "        tensor<fp16, [" + d + ", " + c + ", 1, 1]> " + n + " = constexpr_blockwise_shift_scale(data = tensor<int8, [" + d +
         ", " + c + ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(" + std::to_string(ow) +
         "))), scale = tensor<fp16, [" + d + ", 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(" +
         std::to_string(os) + "))))[name = string(\"" + n + "\")];\n";
}
std::string conv(const char* out, const char* w, const char* x, int co, int rows) {
  return "        tensor<fp16, [1, " + std::to_string(co) + ", 1, " + std::to_string(rows) + "]> " + out +
         " = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = " + w + ", x = " + x +
         ")[name = string(\"" + out + "\")];\n";
}
}  // namespace

std::string fused_mil(int hidden, int ne, int rows, const Blob& b) {
  std::string m =
      "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", "
      "\"3505.4.1\"}})]\n{\n    func main<ios18>(tensor<fp16, [1, " + std::to_string(hidden) + ", 1, " + std::to_string(rows) + "]> x) {\n"
      "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
      "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
      "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
      "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
      "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n";
  m += conv_weight("gw", ne, hidden, b.off[0], b.off[1]);
  m += conv_weight("uw", ne, hidden, b.off[2], b.off[3]);
  m += conv_weight("dw", hidden, ne, b.off[4], b.off[5]);
  m += conv("g", "gw", "x", ne, rows);
  m += conv("u", "uw", "x", ne, rows);
  m += "        tensor<fp16, [1, " + std::to_string(ne) + ", 1, " + std::to_string(rows) + "]> sg = silu(x = g)[name = string(\"sg\")];\n";
  m += "        tensor<fp16, [1, " + std::to_string(ne) + ", 1, " + std::to_string(rows) + "]> m = mul(x = sg, y = u)[name = string(\"m\")];\n";
  m += conv("y", "dw", "m", hidden, rows);
  m += "    } -> (y);\n}\n";
  return m;
}

}  // namespace ragon::metal::ane
