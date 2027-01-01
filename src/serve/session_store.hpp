// The drive tier of --reopen (eng-mac-session-reopen): a conversation's kept state saved as files, so a reopened
// conversation continues from it after its session slot was reused or the server restarted, instead of reading its
// prompt again (a 32K prompt is 35-75 s of reading on an M5; its state reads back from the drive in well under 1 s).
//
// What a saved conversation is: the KV rows of its prompt and the model's state after the prompt's last token (GDN
// layers, drafter ring, sparse-head mask and window, the logits row), exactly the bytes the session slot held. Nothing
// is recomputed, so the output after a load is the output after the in-memory reopen.
//
// Files, one directory a namespace (the model files, the build and the flags that change the bytes):
//   blocks  b<index>-<ids hash>-<crc>.blk  2048 KV rows each (128 MiB in bf16), named by the ids up to their end and
//           by their bytes: conversations with a common head share its blocks (a second turn writes only what is new),
//           and two forward paths that left different bits for the same ids never share a file.
//   records <ids hash>-<length>.rec        one saved conversation: its share scope, its ids, its block names, its KV rows
//           past the last whole block and its state, with a CRC32C a 64 MiB segment.
// Every ids hash starts from the share scope, and a record is found only for a request of its own scope: the same prompt
// in two scopes is two records and shares no block, which costs its bytes twice.
// A load proves the record matches before anything is used: the namespace, the record's scope, its ids equal to the prompt's
// head, each block's own ids and predecessor equal to the record's, every segment's CRC32C. A refused record is
// deleted and the prompt is read as without it; the reason is logged.
//
// Room: at most min(25 % of the free space and the store at start, 64 GiB). Over it, the record used longest ago goes first, then
// every block no record names (a shared head stays while any record names it). Files are written under a temporary
// name and renamed, so a crash leaves at most a .tmp file or an unnamed block, both removed at the next start.
//
// Not thread safe: the serve calls it while it holds the model (its own I/O runs on `threads` workers).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace ragon {

uint32_t crc32c(const void* p, size_t n, uint32_t crc = 0);
uint64_t ids_hash(const uint32_t* ids, size_t n, uint64_t h = 0x9e3779b97f4a7c15ull);

struct IoSpan {
  uint8_t* p = nullptr;
  size_t n = 0;
};

// Where a record's bytes live in memory: written from there, read back into the same places.
struct StoreIo {
  // the KV of rows [row0, row0 + rows): equal-length pieces in a fixed order (every layer's K, V, scales)
  std::function<std::vector<IoSpan>(size_t row0, size_t rows)> kv;
  std::vector<IoSpan> state;  // the state after the last token, in a fixed order
  std::array<int32_t, 8> scalars{};  // small host values of the state (read back on a load)
};

class SessionStore {
 public:
  struct Options {
    std::string dir;  // the store; this namespace's files go in dir/<ns as 16 hex digits>
    uint64_t ns = 0;
    size_t row_bytes = 0;  // KV bytes of one row, all layers
    size_t state_bytes = 0;
    size_t block_rows = 2048;
    uint64_t quota = 0;  // the room is min(25 % of the free space and the store at start, 64 GiB, quota if not 0)
    int threads = 4;
  };
  struct Found {
    std::string name;  // empty: none
    size_t pos = 0;
  };
  struct Stats {
    double seconds = 0;
    uint64_t bytes = 0;  // written or read
    int blocks_shared = 0;  // blocks already on the drive (save)
  };

  explicit SessionStore(const Options& o);
  // The longest record of the share scope whose ids are the head of ids, at least min_pos long.
  Found find(const std::vector<uint32_t>& ids, uint64_t scope, size_t min_pos) const;
  bool has(const uint32_t* ids, size_t n, uint64_t scope) const;
  // Saves ids[0, n) with the bytes io names; "" or why it was not saved (the store unchanged but for GC). Ids that hold a
  // picture (core/prompt_image.hpp) are refused before anything is written, and a record with one is removed at a start.
  std::string save(const uint32_t* ids, size_t n, uint64_t scope, const StoreIo& io, Stats* st = nullptr);
  // Reads record name into io after checking it against ids (the prompt, at least the record's length); "" or why
  // it was refused (then the record is deleted; io's bytes are undefined).
  std::string load(const std::string& name, const std::vector<uint32_t>& ids, StoreIo& io, Stats* st = nullptr);
  uint64_t bytes() const { return bytes_; }
  uint64_t quota() const { return quota_; }
  size_t records() const { return recs_.size(); }
  size_t blocks() const;
  const std::string& path() const { return path_; }
  std::string scan_note;  // what the start found and removed

 private:
  struct Rec {
    std::string name;
    uint64_t scope = 0;
    std::vector<uint32_t> ids;
    std::vector<std::string> blocks;
    uint64_t size = 0;
    long used = 0;
  };
  Options o_;
  std::string path_;
  uint64_t quota_ = 0, bytes_ = 0;
  long tick_ = 0;
  std::vector<Rec> recs_;
  std::vector<std::string> held_;
  void scan();
  void drop(size_t i, const std::set<std::string>& keep);
  void release_held();
  void gc(uint64_t need, const std::set<std::string>& keep);
  bool read_meta(const std::string& file, Rec& r, std::string& why) const;
};

}  // namespace ragon
