// The drive tier of --reopen (serve/session_store.hpp): round trip across a restart, shared heads, the check values,
// the namespace, the room rule and a full drive, on fake KV and state bytes; host only.
#include <dirent.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "serve/session_store.hpp"
#include "temp_dir.hpp"

// The store's room is a part of the drive's free space, and it leaves the last GiB alone. The free space of this
// machine's /tmp is whatever its other programs leave, so the store asks this program instead.
static uint64_t g_free = uint64_t(64) << 30;
extern "C" int statvfs(const char*, struct statvfs* v) {
  *v = {};
  v->f_frsize = v->f_bsize = 4096;
  v->f_bavail = decltype(v->f_bavail)(g_free / 4096);
  return 0;
}

namespace {

using ragon::IoSpan;
using ragon::SessionStore;
using ragon::StoreIo;

int failures = 0;

void expect(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what.c_str());
    ++failures;
  }
}

constexpr size_t kRows = 64, kBR = 8, kL0 = 24, kL1 = 40, kState = 3000;  // two "layers" of 24 and 40 bytes a row

// A session slot's memory: two layers of KV rows and a state in two pieces.
struct Mem {
  std::vector<uint8_t> l0 = std::vector<uint8_t>(kRows * kL0), l1 = std::vector<uint8_t>(kRows * kL1);
  std::vector<uint8_t> s0 = std::vector<uint8_t>(1000), s1 = std::vector<uint8_t>(kState - 1000);
  StoreIo io(std::array<int32_t, 8> sc = {}) {
    StoreIo o;
    o.kv = [this](size_t r0, size_t n) {
      return std::vector<IoSpan>{{l0.data() + r0 * kL0, n * kL0}, {l1.data() + r0 * kL1, n * kL1}};
    };
    o.state = {{s0.data(), s0.size()}, {s1.data(), s1.size()}};
    o.scalars = sc;
    return o;
  }
  // row r's bytes depend on the ids up to r (as a model's do), the state on all of them
  void fill(const std::vector<uint32_t>& ids, uint32_t salt = 0) {
    uint32_t h = salt;
    for (size_t r = 0; r < ids.size(); ++r) {
      h = h * 31 + ids[r];
      for (size_t k = 0; k < kL0; ++k) l0[r * kL0 + k] = uint8_t(h + k);
      for (size_t k = 0; k < kL1; ++k) l1[r * kL1 + k] = uint8_t(h * 7 + k);
    }
    for (size_t k = 0; k < s0.size(); ++k) s0[k] = uint8_t(h + 3 * k);
    for (size_t k = 0; k < s1.size(); ++k) s1[k] = uint8_t(h ^ k);
  }
  bool same_rows(const Mem& o, size_t n) const {
    return !std::memcmp(l0.data(), o.l0.data(), n * kL0) && !std::memcmp(l1.data(), o.l1.data(), n * kL1);
  }
  bool same_state(const Mem& o) const { return s0 == o.s0 && s1 == o.s1; }
};

std::vector<uint32_t> seq(size_t n, uint32_t base) {
  std::vector<uint32_t> v;
  for (size_t i = 0; i < n; ++i) v.push_back(base + uint32_t(i));
  return v;
}

std::vector<std::string> files(const std::string& dir, const char* ext) {
  std::vector<std::string> v;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      const std::string n = e->d_name;
      if (n.size() > 4 && n.compare(n.size() - 4, 4, ext) == 0) v.push_back(dir + "/" + n);
    }
    closedir(d);
  }
  return v;
}

void flip(const std::string& f, long off_from_end) {
  std::fstream s(f, std::ios::in | std::ios::out | std::ios::binary);
  s.seekg(0, std::ios::end);
  const long at = long(s.tellg()) - off_from_end;
  s.seekg(at);
  char c;
  s.read(&c, 1);
  c ^= 0x10;
  s.seekp(at);
  s.write(&c, 1);
}

// A save that must work: its own reason when it did not.
void saved(const std::string& why, const std::string& what) { expect(why.empty(), what + ": " + why); }

SessionStore::Options opts(const std::string& dir, uint64_t ns = 7, uint64_t quota = 1 << 20) {
  SessionStore::Options o;
  o.dir = dir, o.ns = ns, o.row_bytes = kL0 + kL1, o.state_bytes = kState, o.block_rows = kBR, o.quota = quota;
  o.threads = 3;
  return o;
}

// The image registry assigns ids in process order. After restart the same id may denote another picture.
void test_reopen_before_picture(const std::string& dir, uint32_t image_id) {
  const auto options = opts(dir, image_id);
  const std::vector<uint32_t> text = seq(8, 100);
  auto prompt = text;
  prompt.insert(prompt.end(), 4, image_id);
  prompt.push_back(42);
  Mem text_state, picture_state;
  text_state.fill(text);
  picture_state.fill(prompt);
  {
    SessionStore store(options);
    saved(store.save(text.data(), text.size(), 0, text_state.io()), "save text before picture");
    const auto bytes = store.bytes();
    store.save(prompt.data(), prompt.size(), 0, picture_state.io());
    expect(store.records() == 1 && store.bytes() == bytes && !store.has(prompt.data(), prompt.size(), 0),
           "saving through a process-local picture id must leave only the text record");
  }
  {
    SessionStore restarted(options);
    const auto hit = restarted.find(prompt, 0, 0);
    expect(hit.pos == text.size(), "after restart the reusable prefix ends before the picture");
    Mem restored;
    auto io = restored.io();
    expect(restarted.load(hit.name, prompt, io).empty() && restored.same_rows(text_state, text.size()) &&
               restored.same_state(text_state),
           "the restored recurrent state belongs to the text before the picture");
  }
}

// A record that names a picture all the same (written by other code) is removed at the start, never offered.
void test_record_with_a_picture(const std::string& dir) {
  const auto options = opts(dir, 11);
  std::vector<uint32_t> ids = seq(5, 100);
  Mem m;
  m.fill(ids);
  std::string file;
  {
    SessionStore store(options);
    saved(store.save(ids.data(), ids.size(), 0, m.io()), "save a record to change");
    file = store.path() + "/" + store.find(ids, 0, 0).name;
  }
  // The head is 112 bytes, its own check value last and the one over the ids and the segment list at 96; the ids are at 4096.
  std::fstream s(file, std::ios::in | std::ios::out | std::ios::binary);
  std::vector<char> head(112), meta(ids.size() * 4 + 16);
  s.read(head.data(), long(head.size()));
  s.seekg(4096).read(meta.data(), long(meta.size()));
  ids[4] = 1000000;
  std::memcpy(meta.data() + 16, &ids[4], 4);
  const uint32_t none = 0, over_meta = ragon::crc32c(meta.data(), meta.size());
  std::memcpy(head.data() + 96, &over_meta, 4);
  std::memcpy(head.data() + 108, &none, 4);
  const uint32_t over_head = ragon::crc32c(head.data(), head.size());
  std::memcpy(head.data() + 108, &over_head, 4);
  s.seekp(0).write(head.data(), long(head.size()));
  s.seekp(4096).write(meta.data(), long(meta.size()));
  s.close();
  SessionStore store(options);
  expect(store.records() == 0 && store.find(ids, 0, 0).name.empty() && files(store.path(), ".rec").empty(),
         "a record with a picture's id is removed at the start: " + store.scan_note);
}

}  // namespace

int main() {
  const std::string dir = make_temp_dir("session-store-test");
  expect(ragon::crc32c("123456789", 9) == 0xE3069283u, "CRC32C of the standard check string");
  expect(ragon::crc32c("56789", 5, ragon::crc32c("1234", 4)) == 0xE3069283u, "CRC32C continued over two pieces");
  const std::array<int32_t, 8> sc{1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<uint32_t> a = seq(21, 100);  // two whole blocks and 5 rows
  Mem ma;
  ma.fill(a);
  // The first registry id and a later one (core/prompt_image.hpp) obey the same persistence rule.
  test_reopen_before_picture(dir, 1000000);
  test_reopen_before_picture(dir, 1000017);
  test_record_with_a_picture(dir);
  std::string nsdir;
  // a round trip across a restart: the same bytes, the same scalars
  {
    SessionStore s(opts(dir));
    SessionStore::Stats st;
    saved(s.save(a.data(), a.size(), 0, ma.io(sc), &st), "save");
    expect(s.records() == 1 && s.blocks() == 2 && st.blocks_shared == 0, "one record, two blocks");
    expect(s.save(a.data(), a.size(), 0, ma.io(sc)).empty() && s.records() == 1, "the same ids again: nothing written");
    nsdir = s.path();
  }
  {
    SessionStore s(opts(dir));
    expect(s.records() == 1, "the record survives a restart: " + s.scan_note);
    std::vector<uint32_t> longer = a;
    longer.push_back(5);
    expect(s.find(longer, 0, 0).pos == 21 && s.find(a, 0, 0).pos == 21, "found as the head of the prompt");
    expect(s.find(a, 0, 22).name.empty(), "not when shorter than min_pos");
    expect(s.find(seq(21, 101), 0, 0).name.empty(), "another prompt: none");
    Mem m;
    StoreIo io = m.io();
    expect(s.load(s.find(a, 0, 0).name, longer, io).empty(), "load");
    expect(m.same_rows(ma, 21) && m.same_state(ma) && io.scalars == sc, "the bytes and scalars read back");
  }
  // a second conversation with the first one's head shares its whole blocks
  std::vector<uint32_t> b(a.begin(), a.begin() + 16);
  for (uint32_t t : seq(14, 500)) b.push_back(t);  // 30 ids: blocks 0, 1 shared, block 2 new, 6 tail rows
  Mem mb;
  mb.fill(b);
  {
    SessionStore s(opts(dir));
    SessionStore::Stats st;
    saved(s.save(b.data(), b.size(), 0, mb.io(), &st), "save b");
    expect(st.blocks_shared == 2 && s.blocks() == 3, "b shares a's two blocks");
    // the same ids but other bytes (another forward path): not shared
    std::vector<uint32_t> c(a.begin(), a.begin() + 17);
    Mem mc;
    mc.fill(c, 99);
    expect(s.save(c.data(), c.size(), 0, mc.io(), &st).empty() && st.blocks_shared == 0, "other bytes: own blocks");
    expect(s.blocks() == 5, "five blocks");
    Mem m;
    StoreIo io = m.io();
    expect(s.load(s.find(c, 0, 0).name, c, io).empty() && m.same_rows(mc, 17) && m.same_state(mc), "c reads back");
  }
  // a flipped byte in a block: refused, the record deleted, the other conversation unharmed
  {
    SessionStore s(opts(dir));
    const std::string an = s.find(a, 0, 0).name;
    // a's last state byte (the record file's last byte)
    flip(nsdir + "/" + an, 1);
    Mem m;
    StoreIo io = m.io();
    const std::string why = s.load(an, a, io);
    expect(!why.empty(), "a flipped state byte is refused");
    expect(!s.has(a.data(), a.size(), 0) && s.records() == 2, "the refused record is deleted: " + why);
    Mem m2;
    StoreIo io2 = m2.io();
    expect(s.load(s.find(b, 0, 0).name, b, io2).empty() && m2.same_rows(mb, 30), "b still reads back");
  }
  {
    SessionStore s(opts(dir));
    expect(s.records() == 2 && s.blocks() == 5, "the shared blocks stay while b names them");
    // a flipped byte in b's middle block (rows 8..15): refused
    for (const std::string& f : files(nsdir, ".blk"))
      if (f.find("/b000001-") != std::string::npos) flip(f, 3);
    Mem m;
    StoreIo io = m.io();
    const std::string why = s.load(s.find(b, 0, 0).name, b, io);
    expect(!why.empty(), "a flipped block byte is refused");
    expect(s.find(b, 0, 0).name.empty(), "and the record deleted: " + why);
  }
  // ids that are not the record's are refused
  {
    SessionStore s(opts(dir));
    const std::vector<uint32_t> c(a.begin(), a.begin() + 17);
    std::vector<uint32_t> wrong = c;
    wrong[3] ^= 1;
    Mem m;
    StoreIo io = m.io();
    expect(!s.load(s.find(c, 0, 0).name, wrong, io).empty() && s.records() == 0, "other ids refused");
  }
  // a truncated record and a .tmp file are removed at the start
  {
    SessionStore s(opts(dir));
    saved(s.save(a.data(), a.size(), 0, ma.io(sc)), "save a again");
    const std::string f = nsdir + "/" + s.find(a, 0, 0).name;
    struct stat sb{};
    stat(f.c_str(), &sb);
    expect(truncate(f.c_str(), sb.st_size - 7) == 0, "truncate");
    std::ofstream(nsdir + "/x.rec.tmp") << "half";
  }
  {
    SessionStore s(opts(dir));
    expect(s.records() == 0 && s.blocks() == 0 && files(nsdir, ".blk").empty() && files(nsdir, ".tmp").empty(),
           "truncated record, its blocks and the .tmp file removed: " + s.scan_note);
    saved(s.save(a.data(), a.size(), 0, ma.io(sc)), "save a once more");
  }
  // another namespace (another model or build): the old files go, nothing is found
  {
    SessionStore s(opts(dir, 8));
    expect(s.records() == 0 && s.find(a, 0, 0).name.empty(), "another namespace finds nothing");
    struct stat sb{};
    expect(stat(nsdir.c_str(), &sb) != 0, "and the old namespace's directory is removed: " + s.scan_note);
  }
  // the room rule: the record used longest ago goes first; a head another record names stays
  {
    const uint64_t room = 130 * 1024;  // a + b = 90 KB; d needs 53 KB: a must go, b may stay
    SessionStore s(opts(dir, 9, room));
    saved(s.save(a.data(), a.size(), 0, ma.io()), "room: a");
    saved(s.save(b.data(), b.size(), 0, mb.io()), "room: b");
    const std::vector<uint32_t> d = seq(17, 9000);
    Mem md;
    md.fill(d);
    {
      Mem m;
      StoreIo io = m.io();
      expect(s.load(s.find(b, 0, 0).name, b, io).empty(), "use b: a is now the oldest");
    }
    saved(s.save(d.data(), d.size(), 0, md.io()), "room: d");
    expect(s.bytes() <= room, "within the room: " + std::to_string(s.bytes()));
    expect(s.find(a, 0, 0).name.empty() && !s.find(b, 0, 0).name.empty(), "a went first, b stays");
    Mem m;
    StoreIo io = m.io();
    expect(s.load(s.find(b, 0, 0).name, b, io).empty() && m.same_rows(mb, 30), "b's shared head is still on the drive");
    // one conversation larger than the room is refused, not written
    const std::vector<uint32_t> big = seq(kRows, 70000);
    Mem mg;
    mg.fill(big);
    SessionStore t(opts(dir, 9, 40 * 1024));
    expect(!t.save(big.data(), big.size(), 0, mg.io()).empty(), "larger than the room: refused");
  }
  // a drive that other programs have filled: the save is refused by name, what is stored stays; with space again it works
  {
    SessionStore s(opts(dir, 10));
    saved(s.save(a.data(), a.size(), 0, ma.io(sc)), "full drive: a, before");
    const uint64_t before = s.bytes(), free_b = std::exchange(g_free, uint64_t(1) << 30);
    const std::string why = s.save(b.data(), b.size(), 0, mb.io());
    expect(why == "the drive is full (1024 MiB free)", "full drive: b is refused: " + why);
    Mem m;
    StoreIo io = m.io();
    expect(s.records() == 1 && s.bytes() == before && s.load(s.find(a, 0, 0).name, a, io).empty() && m.same_rows(ma, 21),
           "full drive: a stays and reads back");
    g_free = free_b;
    saved(s.save(b.data(), b.size(), 0, mb.io()), "full drive: b, with space again");
  }
  // the same prompt in two share scopes: a record each with blocks of its own, each found in its own scope alone, also
  // after a restart, and one that is refused does not cost the other
  {
    const uint64_t high = uint64_t(1) << 32 | 1;  // scope 1 but for its high half
    Mem other;
    other.fill(a, 5);
    {
      SessionStore s(opts(dir, 12));
      SessionStore::Stats st;
      saved(s.save(a.data(), a.size(), 1, ma.io(sc)), "scope 1");
      expect(s.find(a, 2, 0).name.empty() && s.find(a, 0, 0).name.empty() && !s.has(a.data(), a.size(), 2),
             "another scope finds nothing");
      saved(s.save(a.data(), a.size(), 2, ma.io(sc), &st), "scope 2");
      expect(s.records() == 2 && s.blocks() == 4 && st.blocks_shared == 0, "the same bytes in scope 2: its own blocks");
      saved(s.save(a.data(), a.size(), high, other.io(sc)), "a scope that differs in its high half alone");
      expect(s.records() == 3 && s.blocks() == 6, "three scopes, three records");
      nsdir = s.path();
    }
    SessionStore s(opts(dir, 12));
    expect(s.records() == 3 && s.find(a, 0, 0).name.empty() && s.find(a, 3, 0).name.empty(), "after a restart: " + s.scan_note);
    const std::string one = s.find(a, 1, 0).name, two = s.find(a, 2, 0).name;
    expect(!one.empty() && !two.empty() && one != two, "each scope its own record");
    Mem mh;
    StoreIo ih = mh.io();
    expect(s.load(s.find(a, high, 0).name, a, ih).empty() && mh.same_rows(other, 21), "the third scope's bytes");
    // scope 2's file under the name of scope 1's
    expect(std::rename((nsdir + "/" + two).c_str(), (nsdir + "/" + one).c_str()) == 0, "rename");
    Mem m;
    StoreIo io = m.io();
    const std::string why = s.load(one, a, io);
    expect(why == "it is another scope's" && s.find(a, 1, 0).name.empty(), "a record of another scope is refused: " + why);
  }
  // the room of a small drive: a quarter of its free space and the store's own files
  {
    g_free = 400 * 1024;
    const SessionStore s(opts(dir, 11, 0));
    expect(s.quota() == 100 * 1024, "a drive with 400 KiB free gives " + std::to_string(s.quota()) + " bytes of room");
  }
  std::string rm = "rm -rf '" + dir + "'";
  if (std::system(rm.c_str()) != 0) std::printf("could not remove %s\n", dir.c_str());
  if (failures) return 1;
  std::printf("session_store: all passed\n");
  return 0;
}
