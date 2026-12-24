#pragma once

// GET /histories (FrontDoor): the journal of the session histories this server no longer holds, by the requests'
// prompt_cache_key, so that a primary stops sending a session to a node that has dropped it. Before it, a primary
// noticed only an engine restart, and kept sending every other evicted session to a node that had nothing left of it.
//
// The answer is {"boot": B, "first": F, "last": L, "dropped": [[N, KEY], ...]}:
// - B is new at each start, so a reader that saw another B knows that everything is gone;
// - each drop gets the next number N (1, 2, ...); L is the last number given, 0 before the first drop;
// - every drop numbered F..L that still stands is listed, oldest first; numbers below F have left by the bound
//   (kBound entries). A key that is bound again leaves the list, and F stays: nothing the reader needs was lost, so a
//   reader that saw up to F - 1 or later reads only the new drops.
// - A slot's key leaves it when another key binds the slot, when the slot's history is evicted, and when a request that
//   failed or had to wait left no history of its key there (Scheduler::no_history). Sub-agents share their parent's key on
//   several slots: the key is dropped only when the last slot with it lets it go.
//
// Only keys that came over the primary's link are journaled (Request::linked, the gate's X-Ragon-Link header): a local
// client of the node may use a key of 64 hex digits too, and the primary must never learn its session. A linked
// slot stays linked while it keeps its key, whoever continues it; a local slot becomes linked when the primary itself
// binds the same key.
//
// No Engine here, so tests/history_journal_tests.cpp checks it without a GPU. The scheduler calls held() on the engine
// thread after each Engine::activate_session and Engine::kv_evict, and when a request leaves its slot without a history;
// render() runs on an HTTP thread. Both take `mu_` only for the update or the copy of at most kBound entries.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace ragon::serve {

class HistoryJournal {
 public:
  // 4096 entries: a primary asks every few seconds, and a node with 64 slots would have to drop each of its sessions
  // 64 times between two questions to push one out unread; at 64 hex digits a key the answer stays near 320 KB.
  static constexpr size_t kBound = 4096;

  explicit HistoryJournal(size_t bound = kBound) : bound_(bound < 1 ? 1 : bound), boot_(new_boot()) {}

  // Slot `slot` holds the history of `key` now (empty: of none): Engine::session_key(slot) after a bind.
  // `linked`: the request that bound it came over the primary's link. Called on the engine thread only.
  void held(int slot, const std::string& key, bool linked) {
    if (slot < 0) return;
    std::lock_guard<std::mutex> l(mu_);
    if (static_cast<size_t>(slot) >= slots_.size()) slots_.resize(static_cast<size_t>(slot) + 1);
    Slot& s = slots_[static_cast<size_t>(slot)];
    // The same key stays with its origin, except that the primary's bind of a local look-alike's key makes it linked:
    // the primary named it itself, and its earlier drop must leave the list.
    if (key == s.key && (s.linked || !linked || key.empty())) return;
    if (s.linked) release(s.key);
    s.key = key;
    s.linked = linked && !key.empty();
    if (!s.linked) return;
    ++holders_[key];
    unlist(key);  // bound again: the primary may send it here once more
  }

  // The answer of GET /histories.
  nlohmann::json render() const {
    std::vector<std::pair<uint64_t, std::string>> rows;
    std::string boot;
    uint64_t first, last;
    {
      std::lock_guard<std::mutex> l(mu_);
      boot = boot_;
      first = first_;
      last = last_;
      rows.assign(listed_.begin(), listed_.end());
    }
    nlohmann::json dropped = nlohmann::json::array();
    for (auto& [n, key] : rows) dropped.push_back(nlohmann::json::array({n, std::move(key)}));
    return {{"boot", std::move(boot)}, {"first", first}, {"last", last}, {"dropped", std::move(dropped)}};
  }

 private:
  struct Slot {
    std::string key;
    bool linked = false;
  };

  static std::string new_boot() {
    std::random_device rd;
    const uint64_t v = (static_cast<uint64_t>(rd()) << 32) ^ rd();
    char out[17];
    std::snprintf(out, sizeof out, "%016llx", static_cast<unsigned long long>(v));
    return out;
  }

  // One linked slot lets `key` go; the last one makes it a drop.
  void release(const std::string& key) {
    auto it = holders_.find(key);
    if (it == holders_.end() || --it->second > 0) return;
    holders_.erase(it);
    const uint64_t n = ++last_;
    listed_.emplace(n, key);
    number_[key] = n;
    while (listed_.size() > bound_) {
      auto oldest = listed_.begin();
      first_ = oldest->first + 1;
      number_.erase(oldest->second);
      listed_.erase(oldest);
    }
  }

  void unlist(const std::string& key) {
    auto it = number_.find(key);
    if (it == number_.end()) return;
    listed_.erase(it->second);
    number_.erase(it);
  }

  const size_t bound_;
  const std::string boot_;
  mutable std::mutex mu_;
  uint64_t first_ = 1, last_ = 0;
  std::vector<Slot> slots_;
  std::unordered_map<std::string, int> holders_;  // linked key -> the slots that hold it
  std::map<uint64_t, std::string> listed_;        // number -> key, the drops that stand
  std::unordered_map<std::string, uint64_t> number_;  // key -> its number in listed_
};

}  // namespace ragon::serve
