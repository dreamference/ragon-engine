// The /metrics series of automatic prefix sharing (paged KV, specs: the auto-prefix design §2.9): prompt tokens served
// from a shared prefix by source, the pages and states the sharing holds, tail-first trims, parked conversations and
// their returns, arena state drops by tier, and the page audit's violations. ragon-serve renders them beside the KV
// page pool's series (only with --kv-pages); every series exists from zero, so a scrape before the first hit already
// lists them. Header only, so tests/prefix_metrics_tests.cpp checks the names on the host.
#pragma once

#include <array>
#include <cstdio>
#include <string>

namespace ragon::serve {

// Where a hit's prompt tokens came from: the session's own snap, a true fork's parent, another resident session (a
// donor), or the prefix KV store's tree (a parked path or a shared beginning).
enum class PrefixSource { Own = 0, Fork, Donor, Tree };
inline constexpr std::array<const char*, 4> kPrefixSources = {"own", "fork", "donor", "tree"};
// The arena's state tiers (design §2.2), kept first to dropped first: 1 shared rungs, 2 window and end rungs, 3 waiting
// window candidates, 4 parked middle rungs, 5 resident middle rungs, 6 drafter rings.
inline constexpr int kArenaTiers = 6;

struct PrefixShareCounters {
  std::array<double, 4> hit_tokens{}, hits{};  // by PrefixSource
  double shared_pages = 0, tree_pages = 0, states = 0;  // gauges
  double tail_evictions = 0, tail_evicted_tokens = 0;
  double session_parks = 0, session_reattaches = 0, reattach_reprefill_tokens = 0;
  double ring_reattaches = 0;  // R6
  std::array<double, kArenaTiers> state_drops{};  // tier t at index t - 1
  double audit_violations = 0;
};

// The --kv-audit tick's feed (ragon-serve's kv_audit_tick): what one audit found goes to
// ragon:kv_audit_violations_total. A function of its own so the host test can check the counter moves on a real
// violation instead of staying 0 by construction.
inline void count_kv_audit(PrefixShareCounters& c, int violations) {
  if (violations > 0) c.audit_violations += violations;
}

// One finished request's reuse: `tokens` prompt tokens not computed, taken from `src` (nothing for 0).
inline void count_prefix_hit(PrefixShareCounters& c, PrefixSource src, int tokens) {
  if (tokens <= 0) return;
  c.hit_tokens[static_cast<int>(src)] += tokens;
  c.hits[static_cast<int>(src)] += 1;
}

// Every series name, in render order (a harness or test greps for these).
inline constexpr std::array<const char*, 13> kPrefixShareMetricNames = {
    "ragon:prefix_hit_tokens_total",     "ragon:prefix_hits_total",         "ragon:kv_shared_pages",
    "ragon:kv_tree_pages",               "ragon:prefix_states",             "ragon:kv_tail_evictions_total",
    "ragon:kv_tail_evicted_tokens_total", "ragon:session_parks_total",      "ragon:session_reattaches_total",
    "ragon:reattach_reprefill_tokens_total", "ragon:session_ring_reattaches_total", "ragon:prefix_state_drops_total",
    "ragon:kv_audit_violations_total"};

// Appends the series in Prometheus text format, each labelled model_name="<model>" (plus source or tier).
inline void render_prefix_share(std::string& out, const std::string& model, const PrefixShareCounters& c) {
  const std::string base = "model_name=\"" + model + "\"";
  auto head = [&](const char* name, const char* type, const char* help) {
    out += std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " " + type + "\n";
  };
  auto line = [&](const char* name, const std::string& extra, double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", v);
    out += std::string(name) + "{" + base + extra + "} " + buf + "\n";
  };
  auto one = [&](const char* name, const char* type, double v, const char* help) {
    head(name, type, help);
    line(name, "", v);
  };
  auto by_source = [&](const char* name, const std::array<double, 4>& v, const char* help) {
    head(name, "counter", help);
    for (size_t i = 0; i < kPrefixSources.size(); ++i)
      line(name, std::string(",source=\"") + kPrefixSources[i] + "\"", v[i]);
  };
  by_source("ragon:prefix_hit_tokens_total", c.hit_tokens,
            "Prompt tokens not computed because a shared prefix held them, by source (own, fork, donor, tree); "
            "sglang:cached_tokens_total is their sum.");
  by_source("ragon:prefix_hits_total", c.hits, "Requests that resumed from a shared prefix, by source.");
  one("ragon:kv_shared_pages", "gauge", c.shared_pages, "KV pool pages with two or more holders.");
  one("ragon:kv_tree_pages", "gauge", c.tree_pages, "KV pool pages the prefix store's tree holds a reference to.");
  one("ragon:prefix_states", "gauge", c.states, "Recurrent states (rungs) the prefix store's arena holds.");
  one("ragon:kv_tail_evictions_total", "counter", c.tail_evictions,
      "Segments trimmed from the tail of a stored path (tail-first eviction).");
  one("ragon:kv_tail_evicted_tokens_total", "counter", c.tail_evicted_tokens, "Positions those trims gave back.");
  one("ragon:session_parks_total", "counter", c.session_parks,
      "Sessions whose conversation moved to the prefix store instead of being dropped (slot reuse or pool reclaim).");
  one("ragon:session_reattaches_total", "counter", c.session_reattaches,
      "Requests that resumed from a parked conversation's path.");
  one("ragon:reattach_reprefill_tokens_total", "counter", c.reattach_reprefill_tokens,
      "Prompt tokens those reattaching requests computed again (from the resume rung to the prompt's end).");
  one("ragon:session_ring_reattaches_total", "counter", c.ring_reattaches,
      "Reattaches that resumed past the drafter window with the drafter ring kept at park.");
  head("ragon:prefix_state_drops_total", "counter",
       "Arena states dropped to make room, by tier (1 shared rungs .. 6 drafter rings; lowest tier first).");
  for (int t = 1; t <= kArenaTiers; ++t)
    line("ragon:prefix_state_drops_total", ",tier=\"" + std::to_string(t) + "\"", c.state_drops[t - 1]);
  one("ragon:kv_audit_violations_total", "counter", c.audit_violations,
      "Page and tree invariant violations the --kv-audit check found; must stay 0.");
}

}  // namespace ragon::serve
