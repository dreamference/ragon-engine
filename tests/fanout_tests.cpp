// The wide regime's threshold and block (serve/fanout.hpp); host only.
#include <cstdio>

#include "serve/fanout.hpp"

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

}  // namespace

int main() {
  using ragon::serve::fanout_wide_above;
  using ragon::serve::fanout_wide_block;
  constexpr int kRows = 64;
  // At --draft-block 12, five drafting requests (60 rows) still fit one verify; six do not.
  expect(fanout_wide_above(12, kRows) == 5, "wide above 5 drafting at block 12");
  expect(fanout_wide_above(2, kRows) == 32, "wide above 32 at block 2: never needed below the row cap");
  // The block fills one verify: every drafting request in one pass, the most rows each.
  expect(fanout_wide_block(6, 12, kRows) == 10, "6 drafting: block 10");
  expect(fanout_wide_block(7, 12, kRows) == 9, "7 drafting: block 9 (was plain steps)");
  expect(fanout_wide_block(8, 12, kRows) == 8, "8 drafting: block 8 (was 2)");
  expect(fanout_wide_block(16, 12, kRows) == 4, "16 drafting: block 4");
  expect(fanout_wide_block(32, 12, kRows) == 2, "32 drafting: block 2, stage 11's measured block");
  expect(fanout_wide_block(40, 12, kRows) == 2, "never below 2");
  expect(fanout_wide_block(3, 12, kRows) == 12, "never above the startup block");
  for (int d = 1; d <= 32; ++d)
    if (d * fanout_wide_block(d, 12, kRows) > kRows) expect(false, "every drafting request fits one verify up to 32");
  if (failures) return 1;
  std::printf("fanout tests passed\n");
  return 0;
}
