// Host tests of the automatic prefix sharing /metrics series (serve/prefix_metrics.hpp, the design's §2.9): every name
// is rendered with its HELP and TYPE lines, every source and tier label exists from zero, and a counter shows its value.
#include <cstdio>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "core/kv_pool.hpp"
#include "serve/prefix_metrics.hpp"

namespace {

int failures = 0;
#define EXPECT(c)                                                     \
  do {                                                                \
    if (!(c)) {                                                       \
      std::fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #c); \
      ++failures;                                                     \
    }                                                                 \
  } while (0)

bool has(const std::string& text, const std::string& needle) { return text.find(needle) != std::string::npos; }

std::vector<std::string> sample_lines(const std::string& text) {
  std::vector<std::string> out;
  std::istringstream in(text);
  for (std::string l; std::getline(in, l);)
    if (!l.empty() && l[0] != '#') out.push_back(l);
  return out;
}

// The names the design lists (§2.9), written out here so a rename in the header fails this test.
const std::vector<std::pair<std::string, std::string>> kExpected = {
    {"ragon:prefix_hit_tokens_total", "counter"},     {"ragon:prefix_hits_total", "counter"},
    {"ragon:kv_shared_pages", "gauge"},               {"ragon:kv_tree_pages", "gauge"},
    {"ragon:prefix_states", "gauge"},                 {"ragon:kv_tail_evictions_total", "counter"},
    {"ragon:kv_tail_evicted_tokens_total", "counter"}, {"ragon:session_parks_total", "counter"},
    {"ragon:session_reattaches_total", "counter"},    {"ragon:reattach_reprefill_tokens_total", "counter"},
    {"ragon:session_ring_reattaches_total", "counter"}, {"ragon:prefix_state_drops_total", "counter"},
    {"ragon:kv_audit_violations_total", "counter"},
};

void names_present_at_zero() {
  using namespace ragon::serve;
  std::string out;
  render_prefix_share(out, "m", PrefixShareCounters{});
  EXPECT(kPrefixShareMetricNames.size() == kExpected.size());
  for (size_t i = 0; i < kExpected.size() && i < kPrefixShareMetricNames.size(); ++i)
    EXPECT(kExpected[i].first == kPrefixShareMetricNames[i]);
  for (const auto& [name, type] : kExpected) {
    EXPECT(has(out, "# HELP " + name + " "));
    EXPECT(has(out, "# TYPE " + name + " " + type + "\n"));
  }
  for (const char* src : {"own", "fork", "donor", "tree"}) {
    EXPECT(has(out, std::string("ragon:prefix_hit_tokens_total{model_name=\"m\",source=\"") + src + "\"} 0.000000\n"));
    EXPECT(has(out, std::string("ragon:prefix_hits_total{model_name=\"m\",source=\"") + src + "\"} 0.000000\n"));
  }
  for (int t = 1; t <= 6; ++t)
    EXPECT(has(out, "ragon:prefix_state_drops_total{model_name=\"m\",tier=\"" + std::to_string(t) + "\"} 0.000000\n"));
  EXPECT(has(out, "ragon:kv_audit_violations_total{model_name=\"m\"} 0.000000\n"));
  // 4 + 4 sources, 6 tiers, 10 single series; every sample at zero, each series once.
  const auto lines = sample_lines(out);
  EXPECT(lines.size() == 24);
  std::set<std::string> seen;
  for (const auto& l : lines) {
    EXPECT(l.size() > 9 && l.substr(l.size() - 9) == " 0.000000");
    EXPECT(seen.insert(l.substr(0, l.rfind(' '))).second);
  }
}

void values_render() {
  using namespace ragon::serve;
  PrefixShareCounters c;
  c.hit_tokens[static_cast<int>(PrefixSource::Tree)] = 98304;
  c.hits[static_cast<int>(PrefixSource::Fork)] = 3;
  c.session_reattaches = 2;
  c.state_drops[5] = 7;
  std::string out = "before\n";
  render_prefix_share(out, "x", c);
  EXPECT(out.rfind("before\n", 0) == 0);  // appends
  EXPECT(has(out, "ragon:prefix_hit_tokens_total{model_name=\"x\",source=\"tree\"} 98304.000000\n"));
  EXPECT(has(out, "ragon:prefix_hit_tokens_total{model_name=\"x\",source=\"own\"} 0.000000\n"));
  EXPECT(has(out, "ragon:prefix_hits_total{model_name=\"x\",source=\"fork\"} 3.000000\n"));
  EXPECT(has(out, "ragon:session_reattaches_total{model_name=\"x\"} 2.000000\n"));
  EXPECT(has(out, "ragon:prefix_state_drops_total{model_name=\"x\",tier=\"6\"} 7.000000\n"));
}

// The audit feeds the counter: a pool audited with one holder left out (a real P1 violation) moves
// ragon:kv_audit_violations_total off 0 through the same call ragon-serve's --kv-audit tick makes, and a clean audit
// leaves it where it was. Without this the "violations stayed 0" check of bench/ident.py could pass by construction.
void audit_feeds_counter() {
  using namespace ragon::serve;
  ragon::KvPool pool(17);
  std::vector<int> a, b;
  std::vector<ragon::KvPool::Copy> copies;
  EXPECT(pool.ensure(a, 0, 130, &copies));
  pool.share(b, a, 100);
  PrefixShareCounters c;
  const ragon::KvAudit clean = pool.audit({&a, &b});
  EXPECT(clean.ok());
  count_kv_audit(c, clean.violations);
  EXPECT(c.audit_violations == 0);
  const ragon::KvAudit bad = pool.audit({&a});  // b's references are not listed: P1
  EXPECT(!bad.ok() && bad.violations > 0);
  count_kv_audit(c, bad.violations);
  EXPECT(c.audit_violations == bad.violations);
  std::string out;
  render_prefix_share(out, "m", c);
  EXPECT(has(out, "ragon:kv_audit_violations_total{model_name=\"m\"} " + std::to_string(double(bad.violations)) + "\n"));
  EXPECT(!has(out, "ragon:kv_audit_violations_total{model_name=\"m\"} 0.000000\n"));
}

}  // namespace

int main() {
  audit_feeds_counter();
  names_present_at_zero();
  values_render();
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("prefix_metrics: all passed\n");
  return 0;
}
