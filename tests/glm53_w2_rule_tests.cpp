// The 2-bit head's rule on the host (glm53/w2.hpp), no GPU: the pack equals draft_head_k.py's bit for bit (factor,
// scales, levels) on random groups and on the groups that decide a rounding, the scores are the script's within F32
// summation error, and a head with a NaN or an infinity is refused. Usage: FIXTURE_DIR.
#include "glm53/w2_check.hpp"

#include <stdexcept>

using namespace ragon::test;

namespace {

template <typename E, typename Fn>
bool throws(Fn&& f) {
  try {
    f();
  } catch (const E&) { return true; }
  return false;
}

bool against_script(const std::string& dir, const char* name) {
  const W2Case c = w2_case(dir, name);
  const Packed p = pack_host(c.w, c.N, c.K);
  const std::string n = name;
  bool ok = line((n + ": factor").c_str(), std::memcmp(&p.factor, &c.want.factor, 4) == 0);
  ok &= line((n + ": scales").c_str(), p.s == c.want.s);
  ok &= line((n + ": pack == the script").c_str(), p == c.want);
  std::vector<float> got;
  for (int m = 0; m < c.M; ++m)
    for (int r = 0; r < c.N; ++r)
      got.push_back(w2::w2_score_host(c.h.data() + size_t(m) * c.K, p.q.data() + size_t(r) * c.K / 32,
                                      p.s.data() + size_t(r) * c.K / 32, p.factor, c.K));
  return ok & line((n + ": scores near the script").c_str(), near_script(got, c));
}

bool refusals() {
  bool ok = true;
  for (uint16_t bad : {0x7fc0, 0xffc1, 0x7f80, 0xff80}) {
    std::vector<uint16_t> w(4 * 64, 0x3f80);
    w[3 * 64 + 63] = bad;
    ok &= throws<std::runtime_error>([&] { pack_host(w, 4, 64); });
  }
  ok &= throws<std::invalid_argument>([] { pack_host(std::vector<uint16_t>(48), 1, 48); });
  const Packed zero = pack_host(std::vector<uint16_t>(64), 1, 64);
  return line("a non-finite head is refused, an empty one is not", ok && zero.factor == 1.f && zero.s[0] == 0);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  bool ok = against_script(argv[1], "w2_random");
  ok &= against_script(argv[1], "w2_rule");
  ok &= refusals();
  return ok ? 0 : 1;
}
