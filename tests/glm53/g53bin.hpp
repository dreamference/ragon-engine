// Reader of the kernel fixtures (.g53, written by tests/glm53/g53bin.py): named arrays, BF16 widened to float.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace ragon::test {

inline float bf16_to_f(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct G53Array {
  int dtype = 0;  // 0 f32, 1 i32, 2 u8, 3 bf16
  std::vector<uint32_t> dims;
  std::vector<uint8_t> raw;  // the bytes as stored (BF16: its 16-bit patterns)
  size_t count() const {
    size_t n = 1;
    for (uint32_t d : dims) n *= d;
    return n;
  }
  // Every element as float (BF16 widened exactly, I32/U8 converted).
  std::vector<float> f32() const {
    std::vector<float> out(count());
    for (size_t i = 0; i < out.size(); ++i) {
      if (dtype == 0) std::memcpy(&out[i], raw.data() + 4 * i, 4);
      else if (dtype == 1) { int32_t v; std::memcpy(&v, raw.data() + 4 * i, 4); out[i] = static_cast<float>(v); }
      else if (dtype == 2) out[i] = raw[i];
      else { uint32_t u = static_cast<uint32_t>(raw[2 * i] | raw[2 * i + 1] << 8) << 16; std::memcpy(&out[i], &u, 4); }
    }
    return out;
  }
  std::vector<int32_t> i32() const {
    if (dtype != 1) throw std::runtime_error("g53: not an i32 array");
    std::vector<int32_t> out(count());
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
  }
};

using G53 = std::map<std::string, G53Array>;

inline G53 read_g53(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("g53: cannot open " + path);
  auto get = [&](void* p, size_t n) {
    if (std::fread(p, 1, n, f) != n) { std::fclose(f); throw std::runtime_error("g53: short read in " + path); }
  };
  char magic[4];
  get(magic, 4);
  if (std::memcmp(magic, "G53\0", 4) != 0) { std::fclose(f); throw std::runtime_error("g53: bad magic in " + path); }
  uint32_t n = 0;
  get(&n, 4);
  G53 out;
  static const size_t kSize[4] = {4, 4, 1, 2};
  for (uint32_t a = 0; a < n; ++a) {
    uint16_t ln = 0;
    get(&ln, 2);
    std::string name(ln, '\0');
    get(name.data(), ln);
    uint8_t code = 0, nd = 0;
    get(&code, 1);
    get(&nd, 1);
    if (code > 3) { std::fclose(f); throw std::runtime_error("g53: bad dtype for " + name); }
    G53Array arr;
    arr.dtype = code;
    arr.dims.resize(nd);
    if (nd) get(arr.dims.data(), 4 * nd);
    arr.raw.resize(arr.count() * kSize[code]);
    get(arr.raw.data(), arr.raw.size());
    out.emplace(name, std::move(arr));
  }
  std::fclose(f);
  return out;
}

inline const G53Array& need(const G53& g, const std::string& name) {
  auto it = g.find(name);
  if (it == g.end()) throw std::runtime_error("g53: no array " + name);
  return it->second;
}

}  // namespace ragon::test
