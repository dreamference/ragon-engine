// The stage check's judge (glm53/judge.hpp) without a device: the 8-bit embedding's rule takes the reference's own
// bytes and shape only, and no rule passes a tap whose reference holds other elements than the tap.
#include "glm53/judge.hpp"

using namespace ragon::test;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%-70s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  failures += !ok;
}

G53Array bf16(std::vector<uint32_t> dims, const std::vector<uint16_t>& bits) {
  G53Array a;
  a.dtype = 3;
  a.dims = std::move(dims);
  a.raw.resize(bits.size() * 2);
  if (!bits.empty()) std::memcpy(a.raw.data(), bits.data(), a.raw.size());
  return a;
}

}  // namespace

int main() {
  const std::vector<uint16_t> tap{0x3f80, 0x4000, 0x8000, 0x4040};  // 1, 2, -0, 3
  const std::vector<uint32_t> shape{1, 2, 2};
  const auto exact = [&](const G53Array& ref) { return judge("tap", tap, ref, shape, Rule::kExact); };
  expect(exact(bf16(shape, tap)), "exact: the same bytes and shape pass");
  expect(!exact(bf16(shape, {0x3f80, 0x4000, 0x8000, 0x4041})), "exact: one ulp is refused");
  expect(!exact(bf16(shape, {0x3f80, 0x4000, 0x0000, 0x4040})), "exact: a zero of the other sign is refused");
  expect(!exact(bf16({2, 2}, tap)), "exact: the same bytes in another shape are refused");
  G53Array f32 = bf16(shape, {});
  f32.dtype = 0;
  for (uint16_t b : tap) {
    const float v = bf16_to_f(b);
    f32.raw.insert(f32.raw.end(), reinterpret_cast<const uint8_t*>(&v), reinterpret_cast<const uint8_t*>(&v) + 4);
  }
  expect(!exact(f32), "exact: an F32 reference is refused");
  for (Rule r : {Rule::kExact, Rule::kTight, Rule::kBlock, Rule::kCosine, Rule::kAudited, Rule::kReport}) {
    const std::string rule = "rule " + std::to_string(int(r));
    expect(judge("tap", tap, bf16(shape, tap), shape, r), rule + ": the whole reference passes");
    expect(!judge("tap", tap, bf16({1, 1, 1}, {0x3f80}), shape, r), rule + ": a matching first element is refused");
    expect(!judge("tap", tap, bf16({0, 2, 2}, {}), shape, r), rule + ": an empty reference is refused");
    expect(!judge("tap", {0x3f80}, bf16(shape, tap), shape, r), rule + ": a tap shorter than the reference is refused");
  }
  std::printf("%s\n", failures ? "FAIL" : "ok");
  return failures ? 1 : 0;
}
