// The drive tier of --reopen: see session_store.hpp.
#include "serve/session_store.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "core/prompt_image.hpp"

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace ragon {

namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr size_t kHead = 4096;
constexpr size_t kAlign = 16384;  // data starts on a page of the largest page size (16 KiB on Apple silicon)
constexpr uint64_t kSegment = 64ull << 20;  // one CRC32C a 64 MiB of a record's data
constexpr uint64_t kQuotaCap = 64 * kGiB;
constexpr uint64_t kSpare = kGiB;  // never fill the drive past its last GiB
constexpr uint32_t kVersion = 2;  // 2: a record holds its share scope

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }
double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
std::string hex64(uint64_t v) {
  char b[24];
  std::snprintf(b, sizeof b, "%016llx", (unsigned long long)v);
  return b;
}
bool ends_with(const std::string& s, const char* e) {
  const size_t n = std::strlen(e);
  return s.size() >= n && s.compare(s.size() - n, n, e) == 0;
}
std::string sys_err(const char* what) { return std::string(what) + ": " + std::strerror(errno); }

#if !defined(__ARM_FEATURE_CRC32)
struct CrcTable {
  uint32_t t[256];
  CrcTable() {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = c & 1 ? (c >> 1) ^ 0x82F63B78u : c >> 1;
      t[i] = c;
    }
  }
};
#endif

// Reads or writes [ptr, ptr + n) at off in full.
bool pio(int fd, uint8_t* p, size_t n, uint64_t off, bool write) {
  while (n) {
    const size_t k = std::min<size_t>(n, size_t(1) << 26);
    const ssize_t r = write ? ::pwrite(fd, p, k, off_t(off)) : ::pread(fd, p, k, off_t(off));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    p += r, n -= size_t(r), off += uint64_t(r);
  }
  return true;
}

int open_file(const std::string& f, bool write) {
  const int fd = write ? ::open(f.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644)
                       : ::open(f.c_str(), O_RDONLY | O_CLOEXEC);
#ifdef __APPLE__
  // the state goes straight between the drive and the model's buffers: no second copy in the page cache
  if (fd >= 0) ::fcntl(fd, F_NOCACHE, 1);
#endif
  return fd;
}

// The pieces of spans covering [off, off + len) of their concatenation, in order.
template <class F>
bool for_range(const std::vector<IoSpan>& v, uint64_t off, uint64_t len, F f) {
  uint64_t base = 0;
  for (const IoSpan& s : v) {
    if (!len) break;
    if (off < base + s.n) {
      const uint64_t a = off - base, k = std::min<uint64_t>(s.n - a, len);
      if (!f(s.p + a, size_t(k))) return false;
      off += k, len -= k;
    }
    base += s.n;
  }
  return len == 0;
}
uint64_t total(const std::vector<IoSpan>& v) {
  uint64_t n = 0;
  for (const IoSpan& s : v) n += s.n;
  return n;
}

// Jobs 0..n-1 on up to `threads` threads; the first failure's reason, or "".
// A picture's id counts the pictures of one process: after a restart the same id may be another picture. The state after
// such an id, and every state after that one, is therefore never kept on the drive.
bool holds_picture(const uint32_t* ids, size_t n) {
  return std::any_of(ids, ids + n, [](uint32_t id) { return id >= uint32_t(kImageTokenBase); });
}

std::string run_jobs(int n, int threads, const std::function<std::string(int)>& job) {
  std::atomic<int> next{0};
  std::mutex mu;
  std::string err;
  auto work = [&] {
    for (int i; (i = next.fetch_add(1)) < n;) {
      {
        std::lock_guard<std::mutex> l(mu);
        if (!err.empty()) return;
      }
      std::string e = job(i);
      if (!e.empty()) {
        std::lock_guard<std::mutex> l(mu);
        if (err.empty()) err = std::move(e);
      }
    }
  };
  std::vector<std::thread> t;
  for (int k = 1; k < std::min(n, std::max(1, threads)); ++k) t.emplace_back(work);
  work();
  for (std::thread& x : t) x.join();
  return err;
}

#pragma pack(push, 1)
struct BlkHead {
  char magic[8];  // "RGNBLK1"
  uint32_t version;
  uint64_t ns;
  uint32_t idx, rows;
  uint64_t row_bytes;
  uint32_t data_crc, ids_crc;
  char prev[64];  // the block before it ("" for the first): the chain of ids up to this one
  uint32_t head_crc;
};
struct RecHead {
  char magic[8];  // "RGNREC1"
  uint32_t version;
  uint64_t ns;
  uint64_t scope;
  uint64_t pos;
  uint32_t nblocks, block_rows;
  uint64_t row_bytes, state_bytes;
  int32_t scalars[8];
  uint32_t nseg, meta_crc;
  uint64_t data_off;
  uint32_t head_crc;
};
#pragma pack(pop)
static_assert(sizeof(BlkHead) < kHead && sizeof(RecHead) < kHead);

template <class H>
void seal(H& h) {
  h.head_crc = 0;
  h.head_crc = crc32c(&h, sizeof h);
}
template <class H>
bool sealed(H h) {
  const uint32_t c = h.head_crc;
  h.head_crc = 0;
  return crc32c(&h, sizeof h) == c;
}

}  // namespace

uint32_t crc32c(const void* p, size_t n, uint32_t crc) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  crc = ~crc;
#if defined(__ARM_FEATURE_CRC32)
  while (n && (reinterpret_cast<uintptr_t>(b) & 7)) crc = __crc32cb(crc, *b++), --n;
  for (; n >= 8; b += 8, n -= 8) {
    uint64_t v;
    std::memcpy(&v, b, 8);
    crc = __crc32cd(crc, v);
  }
  while (n--) crc = __crc32cb(crc, *b++);
#else
  static const CrcTable T;
  while (n--) crc = T.t[(crc ^ *b++) & 0xff] ^ (crc >> 8);
#endif
  return ~crc;
}

uint64_t ids_hash(const uint32_t* ids, size_t n, uint64_t h) {
  for (size_t i = 0; i < n; ++i) {
    h ^= ids[i];
    h *= 0x100000001b3ull;
    h ^= h >> 29;
  }
  return h;
}

SessionStore::SessionStore(const Options& o) : o_(o) {
  ::mkdir(o_.dir.c_str(), 0755);
  path_ = o_.dir + "/" + hex64(o_.ns);
  // One namespace is kept: the files of another model, build or flag set are removed (they can never be loaded).
  int dropped = 0;
  if (DIR* d = ::opendir(o_.dir.c_str())) {
    while (dirent* e = ::readdir(d)) {
      const std::string n = e->d_name;
      if (n.size() != 16 || n == hex64(o_.ns) || n.find_first_not_of("0123456789abcdef") != std::string::npos) continue;
      const std::string sub = o_.dir + "/" + n;
      if (DIR* s = ::opendir(sub.c_str())) {
        while (dirent* f = ::readdir(s))
          if (f->d_name[0] != '.') ::unlink((sub + "/" + f->d_name).c_str()), ++dropped;
        ::closedir(s);
      }
      ::rmdir(sub.c_str());
    }
    ::closedir(d);
  }
  ::mkdir(path_.c_str(), 0755);
  quota_ = UINT64_MAX;
  scan();
  // the room: a quarter of the space the store may use (the free space and its own files), at most 64 GiB; a
  // smaller room when asked
  struct statvfs v{};
  const uint64_t free_b = ::statvfs(o_.dir.c_str(), &v) == 0 ? uint64_t(v.f_bavail) * v.f_frsize : 0;
  quota_ = std::min((free_b + bytes_) / 4, kQuotaCap);
  if (o_.quota) quota_ = std::min(quota_, o_.quota);
  const size_t before = recs_.size();
  gc(0, {});
  if (recs_.size() < before) scan_note += " " + std::to_string(before - recs_.size()) + " removed for room;";
  if (dropped) scan_note += " removed " + std::to_string(dropped) + " files of another namespace;";
}

size_t SessionStore::blocks() const {
  std::set<std::string> b;
  for (const Rec& r : recs_) b.insert(r.blocks.begin(), r.blocks.end());
  return b.size();
}

bool SessionStore::read_meta(const std::string& file, Rec& r, std::string& why) const {
  const int fd = open_file(file, false);
  if (fd < 0) return why = sys_err("open"), false;
  RecHead h{};
  bool ok = pio(fd, reinterpret_cast<uint8_t*>(&h), sizeof h, 0, false);
  struct stat sb{};
  ::fstat(fd, &sb);
  if (!ok || std::memcmp(h.magic, "RGNREC1", 8) || h.version != kVersion || !sealed(h)) why = "bad header";
  else if (h.ns != o_.ns || h.row_bytes != o_.row_bytes || h.state_bytes != o_.state_bytes ||
           h.block_rows != o_.block_rows || h.nblocks != h.pos / h.block_rows)
    why = "another model, build or layout";
  if (!why.empty()) return ::close(fd), false;
  const uint64_t meta = h.pos * 4 + uint64_t(h.nblocks) * 64 + uint64_t(h.nseg) * 16;
  std::vector<uint8_t> m(meta);
  ok = pio(fd, m.data(), m.size(), kHead, false);
  ::close(fd);
  if (!ok || crc32c(m.data(), m.size()) != h.meta_crc) return why = "bad ids or block list", false;
  const uint64_t data = (h.pos - uint64_t(h.nblocks) * h.block_rows) * h.row_bytes + h.state_bytes;
  if (uint64_t(sb.st_size) != h.data_off + data) return why = "truncated", false;
  r.scope = h.scope;
  r.ids.resize(h.pos);
  std::memcpy(r.ids.data(), m.data(), h.pos * 4);
  if (holds_picture(r.ids.data(), r.ids.size())) return why = "it holds a picture's id", false;
  r.blocks.clear();
  for (uint32_t b = 0; b < h.nblocks; ++b) {
    const char* p = reinterpret_cast<const char*>(m.data()) + h.pos * 4 + uint64_t(b) * 64;
    r.blocks.emplace_back(p, strnlen(p, 64));
  }
  r.size = uint64_t(sb.st_size);
  return true;
}

void SessionStore::scan() {
  recs_.clear();
  bytes_ = 0;
  std::map<std::string, uint64_t> blk;
  std::vector<std::pair<long, Rec>> found;
  int bad = 0, tmp = 0;
  if (DIR* d = ::opendir(path_.c_str())) {
    while (dirent* e = ::readdir(d)) {
      const std::string n = e->d_name, f = path_ + "/" + n;
      struct stat sb{};
      if (n[0] == '.' || ::stat(f.c_str(), &sb) != 0) continue;
      if (ends_with(n, ".tmp")) {
        ::unlink(f.c_str()), ++tmp;
      } else if (ends_with(n, ".blk")) {
        blk[n] = uint64_t(sb.st_size);
      } else if (ends_with(n, ".rec")) {
        Rec r;
        std::string why;
        if (!read_meta(f, r, why)) {
          ::unlink(f.c_str()), ++bad;
          continue;
        }
        r.name = n;
        found.emplace_back(long(sb.st_mtime), std::move(r));
      }
    }
    ::closedir(d);
  }
  std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  std::set<std::string> named;
  for (auto& [t, r] : found) {
    if (!std::all_of(r.blocks.begin(), r.blocks.end(), [&](const std::string& b) { return blk.count(b) > 0; })) {
      ::unlink((path_ + "/" + r.name).c_str()), ++bad;
      continue;
    }
    r.used = ++tick_;
    bytes_ += r.size;
    named.insert(r.blocks.begin(), r.blocks.end());
    recs_.push_back(std::move(r));
  }
  int orphans = 0;
  for (const auto& [n, sz] : blk) {
    if (named.count(n)) bytes_ += sz;
    else ::unlink((path_ + "/" + n).c_str()), ++orphans;
  }
  scan_note = std::to_string(recs_.size()) + " saved conversations, " + std::to_string(named.size()) + " blocks, " +
              std::to_string(bytes_ >> 20) + " MiB;";
  if (bad) scan_note += " removed " + std::to_string(bad) + " unreadable records;";
  if (tmp + orphans) scan_note += " removed " + std::to_string(tmp + orphans) + " unfinished files;";
  gc(0, {});
}

// Record i out; then every block no record names, but those in keep (a save under way shares them: they stay
// counted, in held_, until release_held()).
void SessionStore::drop(size_t i, const std::set<std::string>& keep) {
  ::unlink((path_ + "/" + recs_[i].name).c_str());
  bytes_ -= std::min(bytes_, recs_[i].size);
  std::vector<std::string> b = std::move(recs_[i].blocks);
  recs_.erase(recs_.begin() + std::ptrdiff_t(i));
  std::set<std::string> named;
  for (const Rec& r : recs_) named.insert(r.blocks.begin(), r.blocks.end());
  for (const std::string& n : std::set<std::string>(b.begin(), b.end())) {
    if (named.count(n)) continue;
    if (keep.count(n)) {
      held_.push_back(n);
      continue;
    }
    struct stat sb{};
    const std::string f = path_ + "/" + n;
    if (::stat(f.c_str(), &sb) == 0) bytes_ -= std::min(bytes_, uint64_t(sb.st_size));
    ::unlink(f.c_str());
  }
}

// The held blocks no record names now (the save that shared them failed) go.
void SessionStore::release_held() {
  std::set<std::string> named;
  for (const Rec& r : recs_) named.insert(r.blocks.begin(), r.blocks.end());
  for (const std::string& n : std::set<std::string>(held_.begin(), held_.end()))
    if (!named.count(n)) {
      struct stat sb{};
      const std::string f = path_ + "/" + n;
      if (::stat(f.c_str(), &sb) == 0) bytes_ -= std::min(bytes_, uint64_t(sb.st_size));
      ::unlink(f.c_str());
    }
  held_.clear();
}

// Room for need more bytes: the record used longest ago goes first.
void SessionStore::gc(uint64_t need, const std::set<std::string>& keep) {
  while (!recs_.empty() && bytes_ + need > quota_) {
    size_t v = 0;
    for (size_t i = 1; i < recs_.size(); ++i)
      if (recs_[i].used < recs_[v].used) v = i;
    drop(v, keep);
  }
}

SessionStore::Found SessionStore::find(const std::vector<uint32_t>& ids, uint64_t scope, size_t min_pos) const {
  Found f;
  for (const Rec& r : recs_) {
    const size_t n = r.ids.size();
    if (r.scope != scope || n < min_pos || n > ids.size() || n <= f.pos) continue;
    if (std::equal(r.ids.begin(), r.ids.end(), ids.begin())) f.name = r.name, f.pos = n;
  }
  return f;
}

bool SessionStore::has(const uint32_t* ids, size_t n, uint64_t scope) const {
  for (const Rec& r : recs_)
    if (r.scope == scope && r.ids.size() == n && std::equal(r.ids.begin(), r.ids.end(), ids)) return true;
  return false;
}

std::string SessionStore::save(const uint32_t* ids, size_t n, uint64_t scope, const StoreIo& io, Stats* st) {
  const double t0 = now_s();
  if (holds_picture(ids, n)) return "it holds a picture, whose id is only this run's";
  if (has(ids, n, scope)) return "";
  if (total(io.state) != o_.state_bytes) return "the state is not the store's size";
  const size_t BR = o_.block_rows, nb = n / BR, tail = n - nb * BR;
  const uint64_t blk_data = uint64_t(BR) * o_.row_bytes, blk_off = align_up(kHead + BR * 4, kAlign);
  const uint64_t blk_size = blk_off + blk_data;
  // the block names: the scope, the ids up to each block's end and its bytes
  std::vector<std::string> names(nb);
  std::vector<uint32_t> crcs(nb);
  std::vector<char> there(nb, 0);
  std::vector<uint64_t> h(nb);
  const uint32_t words[] = {uint32_t(scope), uint32_t(scope >> 32)};
  const uint64_t seed = ids_hash(words, 2);
  uint64_t hh = seed;
  for (size_t b = 0; b < nb; ++b) h[b] = hh = ids_hash(ids + b * BR, BR, hh);
  std::string err = run_jobs(int(nb), o_.threads, [&](int b) -> std::string {
    const std::vector<IoSpan> v = io.kv(size_t(b) * BR, BR);
    if (total(v) != blk_data) return "the KV pieces are not the store's row size";
    uint32_t c = 0;
    for (const IoSpan& s : v) c = crc32c(s.p, s.n, c);
    crcs[size_t(b)] = c;
    char nm[64];
    std::snprintf(nm, sizeof nm, "b%06d-%016llx-%08x.blk", b, (unsigned long long)h[size_t(b)], c);
    names[size_t(b)] = nm;
    struct stat sb{};
    there[size_t(b)] = ::stat((path_ + "/" + nm).c_str(), &sb) == 0 && uint64_t(sb.st_size) == blk_size;
    return "";
  });
  if (!err.empty()) return err;
  uint64_t fresh = 0;
  int shared = 0;
  for (size_t b = 0; b < nb; ++b) there[b] ? ++shared : (fresh += blk_size, 0);
  const uint64_t nseg = std::max<uint64_t>(1, (tail * o_.row_bytes + o_.state_bytes + kSegment - 1) / kSegment);
  const uint64_t meta = n * 4 + nb * 64 + nseg * 16, data_off = align_up(kHead + meta, kAlign);
  const uint64_t data = tail * o_.row_bytes + o_.state_bytes, rec_size = data_off + data;
  if (nb * blk_size + rec_size > quota_) return "larger than the store's room (" + std::to_string(quota_ >> 20) + " MiB)";
  gc(fresh + rec_size, std::set<std::string>(names.begin(), names.end()));
  {
    struct statvfs v{};
    const uint64_t free_b = ::statvfs(path_.c_str(), &v) == 0 ? uint64_t(v.f_bavail) * v.f_frsize : 0;
    if (free_b < fresh + rec_size + kSpare) return "the drive is full (" + std::to_string(free_b >> 20) + " MiB free)";
  }
  std::vector<std::string> written;
  std::mutex wmu;
  // the blocks the drive does not hold yet
  err = run_jobs(int(nb), o_.threads, [&](int b) -> std::string {
    if (there[size_t(b)]) return "";
    const std::string f = path_ + "/" + names[size_t(b)], t = f + ".tmp";
    const int fd = open_file(t, true);
    if (fd < 0) return sys_err("create a block");
    std::vector<uint8_t> head(blk_off, 0);
    BlkHead H{};
    std::memcpy(H.magic, "RGNBLK1", 8);
    H.version = kVersion, H.ns = o_.ns, H.idx = uint32_t(b), H.rows = uint32_t(BR), H.row_bytes = o_.row_bytes;
    H.data_crc = crcs[size_t(b)];
    H.ids_crc = crc32c(ids + size_t(b) * BR, BR * 4);
    if (b) std::snprintf(H.prev, sizeof H.prev, "%s", names[size_t(b) - 1].c_str());
    seal(H);
    std::memcpy(head.data(), &H, sizeof H);
    std::memcpy(head.data() + kHead, ids + size_t(b) * BR, BR * 4);
    bool ok = pio(fd, head.data(), head.size(), 0, true);
    uint64_t off = blk_off;
    for (const IoSpan& s : io.kv(size_t(b) * BR, BR)) {
      if (!ok) break;
      ok = pio(fd, s.p, s.n, off, true);
      off += s.n;
    }
    ok = ::close(fd) == 0 && ok;
    if (!ok || ::rename(t.c_str(), f.c_str()) != 0) {
      const std::string e = sys_err("write a block");
      ::unlink(t.c_str());
      return e;
    }
    std::lock_guard<std::mutex> l(wmu);
    written.push_back(names[size_t(b)]);
    return "";
  });
  auto undo = [&](const std::string& e) {
    for (const std::string& w : written) ::unlink((path_ + "/" + w).c_str());
    release_held();
    return e;
  };
  if (!err.empty()) return undo(err);
  // the record: its tail rows and state, a CRC a segment, then the head that names it all
  std::vector<IoSpan> stream = tail ? io.kv(nb * BR, tail) : std::vector<IoSpan>{};
  if (total(stream) != tail * o_.row_bytes) return undo("the KV pieces are not the store's row size");
  stream.insert(stream.end(), io.state.begin(), io.state.end());
  const std::string rn = hex64(ids_hash(ids, n, seed)) + "-" + std::to_string(n) + ".rec";
  const std::string f = path_ + "/" + rn, t = f + ".tmp";
  const int fd = open_file(t, true);
  if (fd < 0) return undo(sys_err("create a record"));
  std::vector<uint32_t> segc(nseg);
  err = run_jobs(int(nseg), o_.threads, [&](int s) -> std::string {
    const uint64_t a = uint64_t(s) * kSegment, len = std::min(kSegment, data - a);
    uint32_t c = 0;
    uint64_t off = data_off + a;
    const bool ok = for_range(stream, a, len, [&](uint8_t* p, size_t k) {
      c = crc32c(p, k, c);
      const bool w = pio(fd, p, k, off, true);
      off += k;
      return w;
    });
    segc[size_t(s)] = c;
    return ok ? "" : sys_err("write a record");
  });
  std::vector<uint8_t> head(data_off, 0);
  RecHead H{};
  std::memcpy(H.magic, "RGNREC1", 8);
  H.version = kVersion, H.ns = o_.ns, H.scope = scope, H.pos = n, H.nblocks = uint32_t(nb), H.block_rows = uint32_t(BR);
  H.row_bytes = o_.row_bytes, H.state_bytes = o_.state_bytes, H.nseg = uint32_t(nseg), H.data_off = data_off;
  std::memcpy(H.scalars, io.scalars.data(), sizeof H.scalars);
  uint8_t* m = head.data() + kHead;
  std::memcpy(m, ids, n * 4);
  for (size_t b = 0; b < nb; ++b) std::snprintf(reinterpret_cast<char*>(m + n * 4 + b * 64), 64, "%s", names[b].c_str());
  for (uint64_t s = 0; s < nseg; ++s) {
    const uint64_t len = std::min(kSegment, data - s * kSegment);
    std::memcpy(m + n * 4 + nb * 64 + s * 16, &len, 8);
    std::memcpy(m + n * 4 + nb * 64 + s * 16 + 8, &segc[s], 4);
  }
  H.meta_crc = crc32c(m, meta);
  seal(H);
  std::memcpy(head.data(), &H, sizeof H);
  bool ok = err.empty() && pio(fd, head.data(), head.size(), 0, true);
  ok = ::close(fd) == 0 && ok;
  if (!ok || ::rename(t.c_str(), f.c_str()) != 0) {
    const std::string e = err.empty() ? sys_err("write a record") : err;
    ::unlink(t.c_str());
    return undo(e);
  }
  Rec r;
  r.name = rn, r.scope = scope, r.ids.assign(ids, ids + n), r.blocks = names, r.size = rec_size, r.used = ++tick_;
  recs_.push_back(std::move(r));
  bytes_ += rec_size + written.size() * blk_size;
  release_held();
  if (st) st->seconds = now_s() - t0, st->bytes = rec_size + written.size() * blk_size, st->blocks_shared = shared;
  return "";
}

std::string SessionStore::load(const std::string& name, const std::vector<uint32_t>& ids, StoreIo& io, Stats* st) {
  const double t0 = now_s();
  size_t i = 0;
  while (i < recs_.size() && recs_[i].name != name) ++i;
  if (i == recs_.size()) return "no such record";
  auto refuse = [&](const std::string& why) {
    drop(i, {});
    return why;
  };
  Rec r;
  std::string why;
  const std::string f = path_ + "/" + name;
  if (!read_meta(f, r, why)) return refuse(why);
  const size_t n = r.ids.size(), BR = o_.block_rows, nb = n / BR, tail = n - nb * BR;
  if (r.scope != recs_[i].scope) return refuse("it is another scope's");
  if (n > ids.size() || !std::equal(r.ids.begin(), r.ids.end(), ids.begin()) || r.blocks != recs_[i].blocks)
    return refuse("its ids are not the prompt's");
  const uint64_t blk_data = uint64_t(BR) * o_.row_bytes, blk_off = align_up(kHead + BR * 4, kAlign);
  RecHead H{};
  std::vector<uint64_t> seglen;
  std::vector<uint32_t> segc;
  {
    const int fd = open_file(f, false);
    if (fd < 0) return refuse(sys_err("open"));
    bool ok = pio(fd, reinterpret_cast<uint8_t*>(&H), sizeof H, 0, false);
    std::vector<uint8_t> s(uint64_t(H.nseg) * 16);
    ok = ok && pio(fd, s.data(), s.size(), kHead + n * 4 + nb * 64, false);
    ::close(fd);
    if (!ok) return refuse("unreadable");
    for (uint32_t k = 0; k < H.nseg; ++k) {
      uint64_t len;
      uint32_t c;
      std::memcpy(&len, s.data() + k * 16, 8), std::memcpy(&c, s.data() + k * 16 + 8, 4);
      seglen.push_back(len), segc.push_back(c);
    }
  }
  std::vector<IoSpan> stream = tail ? io.kv(nb * BR, tail) : std::vector<IoSpan>{};
  stream.insert(stream.end(), io.state.begin(), io.state.end());
  const uint64_t data = tail * o_.row_bytes + o_.state_bytes;
  if (total(stream) != data) return "the memory pieces are not the record's size";
  std::vector<uint64_t> sego(seglen.size(), 0);
  for (size_t k = 1; k < seglen.size(); ++k) sego[k] = sego[k - 1] + seglen[k - 1];
  // jobs: every block, then every record segment
  const int fdr = open_file(f, false);
  if (fdr < 0) return refuse(sys_err("open"));
  std::string err = run_jobs(int(nb + seglen.size()), o_.threads, [&](int j) -> std::string {
    if (size_t(j) >= nb) {
      const size_t s = size_t(j) - nb;
      uint32_t c = 0;
      uint64_t off = H.data_off + sego[s];
      const bool ok = for_range(stream, sego[s], seglen[s], [&](uint8_t* p, size_t k) {
        const bool rd = pio(fdr, p, k, off, false);
        c = crc32c(p, k, c);
        off += k;
        return rd;
      });
      if (!ok) return "the record is unreadable";
      return c == segc[s] ? "" : "the record's state fails its check value";
    }
    const size_t b = size_t(j);
    const std::string bf = path_ + "/" + r.blocks[b];
    const int fd = open_file(bf, false);
    if (fd < 0) return "block " + std::to_string(b) + " is missing";
    std::vector<uint8_t> head(blk_off);
    BlkHead B{};
    bool ok = pio(fd, head.data(), head.size(), 0, false);
    std::memcpy(&B, head.data(), sizeof B);
    const std::string prev = b ? r.blocks[b - 1] : "";
    if (!ok || std::memcmp(B.magic, "RGNBLK1", 8) || !sealed(B) || B.ns != o_.ns || B.idx != b || B.rows != BR ||
        B.row_bytes != o_.row_bytes || prev != std::string(B.prev, strnlen(B.prev, 64)) ||
        std::memcmp(head.data() + kHead, ids.data() + b * BR, BR * 4)) {
      ::close(fd);
      return "block " + std::to_string(b) + " is not this conversation's";
    }
    const std::vector<IoSpan> v = io.kv(b * BR, BR);
    if (total(v) != blk_data) return ::close(fd), "the memory pieces are not the record's size";
    uint32_t c = 0;
    uint64_t off = blk_off;
    for (const IoSpan& s : v) {
      ok = ok && pio(fd, s.p, s.n, off, false);
      c = crc32c(s.p, s.n, c);
      off += s.n;
    }
    ::close(fd);
    if (!ok) return "block " + std::to_string(b) + " is unreadable";
    return c == B.data_crc ? "" : "block " + std::to_string(b) + " fails its check value";
  });
  ::close(fdr);
  if (!err.empty()) return refuse(err);
  std::memcpy(io.scalars.data(), H.scalars, sizeof H.scalars);
  recs_[i].used = ++tick_;
  ::utimes(f.c_str(), nullptr);  // the order of use survives a restart
  if (st) st->seconds = now_s() - t0, st->bytes = nb * blk_data + data, st->blocks_shared = 0;
  return "";
}

}  // namespace ragon
