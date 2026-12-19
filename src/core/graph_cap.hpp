// A bound on the step graphs the engine keeps (host only, no GPU types, so tests/graph_cap_tests.cpp checks it).
// Every hipGraphInstantiate leaves host memory inside the HIP runtime (about 1 MB for a batch verify graph), and the
// batch path's keys are combinations (the order of the sessions in a batch, each sequence's top K, a slot's row
// split) that appear rarely and for ever, so an unbounded map keeps growing for as long as the server runs.
//   GraphLru<K, V>: the batch graphs by order of sessions; at the cap the least recently used entry goes.
//   slot_in_capped(): the small per-session maps; at the cap the whole map goes and refills from what is used.
// A destroyed graph is captured again on its next use, which replays the same kernels: outputs do not change.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>

namespace ragon::core {

// Entries kept per map; 0 = unbounded (the old behaviour, for a comparison: RAGON_BATCH_GRAPH_ORDERS=0).
inline constexpr size_t kBatchGraphOrders = 32;  // distinct session orders with graphs
inline constexpr size_t kVerifyGraphsPerOrder = 16;
inline constexpr size_t kDraftSparsePerOrder = 8;
inline constexpr size_t kBatchCommitPerSession = 64;
inline constexpr size_t kStateCommitPerSession = 32;

template <class K, class V>
class GraphLru {
 public:
  explicit GraphLru(size_t cap = kBatchGraphOrders) : cap_(cap) {}
  void set_cap(size_t cap) { cap_ = cap; }
  // The entry for `key`, made if absent; at the cap the least recently used other entry is handed to destroy(V&)
  // and dropped first. The reference stays valid until the entry is evicted or clear() runs.
  template <class Destroy>
  V& touch(const K& key, Destroy&& destroy) {
    auto it = map_.find(key);
    if (it == map_.end()) {
      while (cap_ != 0 && map_.size() >= cap_) {
        auto oldest = map_.begin();
        for (auto j = map_.begin(); j != map_.end(); ++j)
          if (j->second.stamp < oldest->second.stamp) oldest = j;
        destroy(oldest->second.value);
        map_.erase(oldest);
        ++evictions_;
      }
      it = map_.emplace(key, Entry{V{}, 0}).first;
    }
    it->second.stamp = ++clock_;
    return it->second.value;
  }
  template <class Destroy>
  void clear(Destroy&& destroy) {
    for (auto& [k, e] : map_) destroy(e.value);
    map_.clear();
  }
  size_t size() const { return map_.size(); }
  uint64_t evictions() const { return evictions_; }

 private:
  struct Entry {
    V value;
    uint64_t stamp;
  };
  std::map<K, Entry> map_;
  size_t cap_;
  uint64_t clock_ = 0;
  uint64_t evictions_ = 0;
};

// map[key], but a new key into a map already at `cap` entries first hands every entry to destroy(V&) and empties it.
template <class Map, class Key, class Destroy>
typename Map::mapped_type& slot_in_capped(Map& map, const Key& key, size_t cap, Destroy&& destroy) {
  if (cap != 0 && map.size() >= cap && map.find(key) == map.end()) {
    for (auto& [k, v] : map) destroy(v);
    map.clear();
  }
  return map[key];
}

}  // namespace ragon::core
