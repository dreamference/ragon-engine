// The scheduler's page prices at the boundary of a decode step and at fork admission.
#include <cstdio>
#include <string_view>
#include <vector>

#include "core/kv_pool.hpp"
#include "serve/kv_policy.hpp"

using namespace ragon::serve;

namespace {

int checks = 0, failures = 0;

void expect(bool ok, const char* rule, int offset = -1) {
  ++checks;
  if (!ok) {
    if (offset >= 0) std::fprintf(stderr, "position %d: ", offset);
    std::fprintf(stderr, "%s\n", rule);
    ++failures;
  }
}

void step_prices() {
  ragon::KvPool pool(2);  // the sentinel and one usable page
  std::vector<int> page;
  const int width = ragon::KvPool::kPageTokens;
  expect(pool.ensure(page, 0, width, nullptr) && pool.free_pages() == 0, "mapped the only page");
  const auto need = [&](int pos, bool spec_turn, bool drafter_off) {
    const int rows = kv_step_drafts(spec_turn, drafter_off) ? 16 : 1;
    return pool.needed(page, pos, pos + rows);
  };
  for (int pos : {0, 48, 49, 63, 64}) {
    const int plain = pos == width ? 1 : 0;
    const int draft = pos + 16 > width ? 1 : 0;
    expect(need(pos, false, false) == plain, "a non-speculative turn writes one row", pos);
    expect(need(pos, false, true) == plain, "a plain turn stays plain when the guard is active", pos);
    expect(need(pos, true, false) == draft, "a drafting turn prices the verify", pos);
    expect(need(pos, true, true) == plain, "a guard-suppressed turn writes one row", pos);
  }

  const int guarded = need(63, true, true), drafting = need(63, true, false);
  expect(kv_last_resort({{1, true, guarded}}, {}) == -1, "a lone plain runner can finish");
  expect(kv_last_resort({{1, true, drafting}, {2, true, guarded}}, {}) == -1,
         "a plain runner can progress alongside a waiting draft");
  expect(kv_last_resort({{1, true, drafting}, {2, true, drafting}}, {}) == 1,
         "two drafts that really need another page stop the last admission");
  const KvPoolView idle{0, 0, 1};
  expect(kv_verdict(guarded, idle) == KvVerdict::Go, "a plain row leaves the idle conversation resident");
  expect(kv_verdict(drafting, idle) == KvVerdict::Reclaim, "a draft may reclaim the idle conversation");
}

void fork_prices() {
  const auto verdict = [](int fork_pages, int reserve, KvPoolView pool) {
    return kv_verdict(kv_admission_pages(fork_pages, reserve), pool);
  };
  expect(verdict(3, 0, {5, 0, 0}) == KvVerdict::Go, "a fork fits on its own");
  expect(verdict(3, 2, {5, 0, 0}) == KvVerdict::Go, "a fork may leave exactly the reserve");
  expect(verdict(3, 6, {5, 0, 0}) == KvVerdict::Wait, "a fork cannot take a runner's reserve");
  expect(verdict(3, 6, {5, 4, 0}) == KvVerdict::Retire, "released pages can cover the reserve");
  expect(verdict(3, 6, {5, 0, 4}) == KvVerdict::Reclaim, "four idle pages make the fork possible");
  expect(verdict(3, 6, {5, 0, 3}) == KvVerdict::Wait, "three idle pages cannot make the fork possible");
  expect(verdict(12, 6, {17, 0, 0}) == KvVerdict::Wait, "losing the donor reprices cold with the same reserve");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string_view which(argv[1]);
  if (which == "step") step_prices();
  else if (which == "fork") fork_prices();
  else return 2;
  std::printf("%s: %d passed, %d failed\n", argv[1], checks - failures, failures);
  return failures != 0;
}
