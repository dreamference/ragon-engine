// What the host test and the device test of the 2-bit head share: the fixture (fix_w2.py) and the comparison with it.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/glm53/w2.hpp"
#include "glm53/g53bin.hpp"

namespace ragon::test {

namespace w2 = ragon::kernels::glm53;

inline bool line(const char* what, bool ok) {
  std::printf("%-58s %s\n", what, ok ? "ok" : "FAIL");
  return ok;
}

struct Packed {
  std::vector<w2::W2Word> q;
  std::vector<uint8_t> s;
  float factor = 0.f;
  bool operator==(const Packed& o) const {
    return q.size() == o.q.size() && s == o.s && std::memcmp(q.data(), o.q.data(), q.size() * sizeof q[0]) == 0 &&
           std::memcmp(&factor, &o.factor, 4) == 0;
  }
};

inline Packed pack_host(const std::vector<uint16_t>& w, int N, int K) {
  Packed p{std::vector<w2::W2Word>(w.size() / 32), std::vector<uint8_t>(w.size() / 32)};
  p.factor = w2::w2_pack_host(w.data(), N, K, p.q.data(), p.s.data(), "head");
  return p;
}

template <typename T>
std::vector<T> raw_as(const G53Array& a) {
  std::vector<T> v(a.raw.size() / sizeof(T));
  std::memcpy(v.data(), a.raw.data(), a.raw.size());
  return v;
}

struct W2Case {
  int N = 0, K = 0, M = 0;
  std::vector<uint16_t> w, h;
  Packed want;
  std::vector<float> score, terms;  // [M][N]: the script's scores in F64, and the sums of their terms' magnitudes
};

inline W2Case w2_case(const std::string& dir, const char* name) {
  const auto f = read_g53(dir + "/" + name + ".g53");
  W2Case c;
  c.N = int(f.at("w").dims[0]), c.K = int(f.at("w").dims[1]), c.M = int(f.at("h").dims[0]);
  c.w = raw_as<uint16_t>(f.at("w")), c.h = raw_as<uint16_t>(f.at("h"));
  const auto big = raw_as<uint32_t>(f.at("big")), neg = raw_as<uint32_t>(f.at("neg"));
  for (size_t i = 0; i < big.size(); ++i) c.want.q.push_back({big[i], neg[i]});
  c.want.s = raw_as<uint8_t>(f.at("code"));
  c.want.factor = raw_as<float>(f.at("factor"))[0];
  c.score = raw_as<float>(f.at("score")), c.terms = raw_as<float>(f.at("terms"));
  return c;
}

// Scores [M][N] within F32 summation error of the script's: 32 products a group, the lane's groups, 5 lane sums, and
// the rounding of the script's own F64 result to F32.
inline bool near_script(const std::vector<float>& got, const W2Case& c) {
  const double unit = (32 + c.K / 1024 + 1 + 5 + 3) * std::ldexp(1.0, -24);
  bool ok = got.size() == c.score.size();
  for (size_t i = 0; ok && i < got.size(); ++i) ok = std::fabs(double(got[i]) - c.score[i]) <= unit * c.terms[i];
  return ok;
}

}  // namespace ragon::test
