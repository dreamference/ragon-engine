#include "backend/metal/stage_ranges.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ragon::metal {
namespace {

[[noreturn]] void fail(const std::string& why) { throw std::runtime_error(why); }

constexpr std::string_view kWeight = ".weight", kScale = ".weight_scale", kGlobal = ".weight_scale_2",
                           kInput = ".input_scale";

// `name` without `suffix`; empty when it does not end in it.
std::string stem(const std::string& name, std::string_view suffix) {
  return name.ends_with(suffix) ? name.substr(0, name.size() - suffix.size()) : "";
}

class Fd {
 public:
  explicit Fd(const std::string& path) : path_(path), fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
    if (fd_ < 0) fail("cannot open " + path);
  }
  ~Fd() {
    if (fd_ >= 0) ::close(fd_);
  }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  int get() const { return fd_; }
  int release() { return std::exchange(fd_, -1); }
  uint64_t size() const {
    struct stat st {};
    if (::fstat(fd_, &st) != 0) fail("cannot stat " + path_);
    return uint64_t(st.st_size);
  }
  void read(uint64_t offset, uint64_t n, uint8_t* dst) const {
    while (n) {
      const ssize_t got = ::pread(fd_, dst, size_t(std::min<uint64_t>(n, 1u << 30)), off_t(offset));
      if (got <= 0) fail("cannot read " + path_);
      dst += got, offset += uint64_t(got), n -= uint64_t(got);
    }
  }

 private:
  std::string path_;
  int fd_;
};

// A read-only shared mapping of [offset, offset + bytes); throws when the system refuses.
void* map_pages(int fd, uint64_t offset, size_t bytes, const std::string& what) {
  void* p = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, off_t(offset));
  if (p == MAP_FAILED) fail("cannot map " + what);
  return p;
}

bool positive(float f) { return std::isfinite(f) && f > 0; }

}  // namespace

StagePlan plan_stage(const std::vector<StageTensor>& tensors, uint64_t page, uint64_t max_buffer) {
  if (!page || page % kStageAlign) fail("bad page size");
  std::vector<const StageTensor*> order;
  for (const auto& t : tensors) order.push_back(&t);
  std::sort(order.begin(), order.end(), [](const StageTensor* a, const StageTensor* b) {
    return a->shard != b->shard ? a->shard < b->shard : a->offset < b->offset;
  });
  StagePlan plan;
  const auto place = [&](const StageTensor& t, uint64_t offset) {
    if (!plan.tensors.emplace(t.name, StagePlan::Place{uint32_t(plan.buffers.size() - 1), offset, t}).second)
      fail("tensor " + t.name + " is there twice");
  };
  const auto too_large = [](const StageTensor& t) { fail("tensor " + t.name + " is larger than a Metal buffer may be"); };
  for (const StageTensor* t : order) {
    if (t->offset % kStageAlign) continue;
    const uint64_t lo = t->offset / page * page, hi = (t->offset + t->bytes + page - 1) / page * page;
    if (hi - lo > max_buffer) too_large(*t);
    StageBuffer* b = plan.buffers.empty() ? nullptr : &plan.buffers.back();
    if (!b || b->shard != t->shard || lo > b->offset + b->length || hi - b->offset > max_buffer) {
      plan.buffers.push_back({t->shard, lo, 0});
      b = &plan.buffers.back();
    }
    b->length = std::max(b->length, hi - b->offset);
    place(*t, t->offset - b->offset);
  }
  for (const auto& b : plan.buffers) plan.mapped += b.length;
  const size_t mapped = plan.buffers.size();
  for (const StageTensor* t : order) {
    if (t->offset % kStageAlign == 0) continue;
    const uint64_t bytes = (t->bytes + 15) / 16 * 16;
    if (bytes > max_buffer) too_large(*t);
    if (plan.buffers.size() == mapped || plan.buffers.back().length + bytes > max_buffer) plan.buffers.push_back({});
    place(*t, plan.buffers.back().length);
    plan.buffers.back().length += bytes;
    plan.copied += bytes;
  }
  return plan;
}

void check_scale_shapes(const std::vector<StageTensor>& tensors) {
  std::map<std::string, const StageTensor*> by_name;
  for (const auto& t : tensors) by_name[t.name] = &t;
  const auto find = [&](const std::string& name) {
    const auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : it->second;
  };
  size_t packed = 0, calibrated = 0;
  std::string bare;
  for (const auto& t : tensors) {
    for (const auto suffix : {kScale, kGlobal, kInput}) {
      const std::string of = stem(t.name, suffix);
      if (!of.empty() && !find(of + std::string(kWeight))) fail(t.name + " scales a matrix the stage does not hold");
    }
    const std::string of = stem(t.name, kWeight);
    if (of.empty() || (t.dtype != "U8" && t.dtype != "F8_E4M3")) continue;
    if (t.shape.size() != 2) fail(t.name + " is packed but not a matrix");
    const bool four = t.dtype == "U8";
    const uint64_t group = four ? 8 : 32;  // bytes of a row one scale covers: 16 values in NVFP4, 32 in MXFP8
    const auto* s = find(of + std::string(kScale));
    if (!s) fail(t.name + " has no weight_scale");
    if (s->dtype != (four ? "F8_E4M3" : "U8") || t.shape[1] % group ||
        s->shape != std::vector<uint64_t>{t.shape[0], t.shape[1] / group})
      fail(s->name + " does not fit its matrix");
    const auto* global = find(of + std::string(kGlobal));
    const auto* input = find(of + std::string(kInput));
    if (!four) {
      if (global || input) fail(t.name + " is MXFP8 and takes no global or input scale");
      continue;
    }
    if (!global) fail(t.name + " has no weight_scale_2");
    for (const auto* g : {global, input})
      if (g && (g->dtype != "F32" || g->bytes != 4)) fail(g->name + " is not one F32 value");
    ++packed;
    if (input) ++calibrated;
    else bare = t.name;
  }
  if (calibrated && calibrated != packed) fail(bare + " has no input_scale, but other matrices have one");
}

void StageWeights::Unmap::operator()(void* p) const { ::munmap(p, bytes); }

StageWeights::StageWeights(const std::string& dir, StagePlan plan, std::unique_ptr<StageBuffers> buffers)
    : plan_(std::move(plan)), buffers_(std::move(buffers)) {
  std::vector<std::vector<const StagePlan::Place*>> inside(plan_.buffers.size());
  for (const auto& [name, p] : plan_.tensors) inside[p.buffer].push_back(&p);
  const auto own = [&](uint64_t bytes) {
    auto* p = static_cast<uint8_t*>(buffers_->add(size_t(bytes)));
    if (!p) fail("no memory for a buffer of the stage's weights");
    bases_.push_back(p);
    return p;
  };
  for (size_t i = 0; i < plan_.buffers.size(); ++i) {
    const StageBuffer& b = plan_.buffers[i];
    if (b.shard.empty()) {
      uint8_t* to = own(b.length);
      for (const auto* p : inside[i]) Fd(dir + "/" + p->tensor.shard).read(p->tensor.offset, p->tensor.bytes, to + p->offset);
      continue;
    }
    const Fd file(dir + "/" + b.shard);
    std::unique_ptr<void, Unmap> map(map_pages(file.get(), b.offset, size_t(b.length), b.shard), Unmap{size_t(b.length)});
    if (buffers_->wrap(map.get(), size_t(b.length))) {
      bases_.push_back(static_cast<const uint8_t*>(map.get()));
      maps_.push_back(std::move(map));
      continue;
    }
    map.reset();
    file.read(b.offset, std::min(b.length, file.size() - b.offset), own(b.length));
    plan_.mapped -= b.length, plan_.copied += b.length;
  }
  check_scales();
}

const StagePlan::Place& StageWeights::at(const std::string& name) const {
  const auto it = plan_.tensors.find(name);
  if (it == plan_.tensors.end()) fail("the stage holds no tensor " + name);
  return it->second;
}

float StageWeights::scalar(const std::string& name) const {
  const auto& p = at(name);
  if (p.tensor.dtype != "F32" || p.tensor.bytes < 4) fail(name + " is not an F32 value");
  float f;
  std::memcpy(&f, host(p), 4);
  return f;
}

void StageWeights::check_scales() const {
  for (const auto& [name, p] : plan_.tensors) {
    if (!stem(name, kGlobal).empty() || !stem(name, kInput).empty()) {
      if (!positive(scalar(name))) fail(name + " is not a positive number");
    } else if (!stem(name, kScale).empty()) {
      // E4M3: the sign bit, or all seven others (NaN). A power-of-two byte: 255 is NaN.
      const uint8_t bad = p.tensor.dtype == "F8_E4M3" ? 0x7F : 0xFF;
      const uint8_t* s = host(p);
      uint8_t most = 0;
      for (uint64_t i = 0; i < p.tensor.bytes; ++i) most = std::max(most, s[i]);
      if (most >= bad) fail(name + " holds a scale that is negative or not a number");
    }
  }
}

TableWindows::TableWindows(const std::string& dir, const std::vector<StageTensor>& table, size_t windows)
    : max_windows_(windows) {
  if (windows < 1) fail("the n-gram table needs a window");
  std::map<std::string, int> file_of;
  const StageTensor* global = nullptr;
  std::vector<const StageTensor*> w(kShards), s(kShards);
  for (const auto& t : table) {
    if (t.name.ends_with(kGlobal)) {
      global = &t;
      continue;
    }
    const bool scale = t.name.ends_with(kScale);
    const std::string of = stem(t.name, scale ? kScale : kWeight);
    const size_t at = of.rfind("shard_");
    const int i = at == std::string::npos ? -1 : std::stoi(of.substr(at + 6));
    if (i < 0 || i >= kShards) fail("unexpected n-gram table tensor " + t.name);
    (scale ? s : w)[size_t(i)] = &t;
  }
  if (!global || global->dtype != "F32" || global->bytes != 4) fail("the n-gram table has no global scale");
  for (int i = 0; i < kShards; ++i) {
    const StageTensor *a = w[size_t(i)], *b = s[size_t(i)];
    const std::string who = "shard " + std::to_string(i) + " of the n-gram table";
    if (!a || !b) fail(who + " is missing");
    if (a->dtype != "U8" || b->dtype != "F8_E4M3" || a->shape.size() != 2 || a->shape != w[0]->shape ||
        a->shape[1] % 8 || !a->shape[0] || b->shape != std::vector<uint64_t>{a->shape[0], a->shape[1] / 8})
      fail(who + " does not have the table's shape");
  }
  rows_ = w[0]->shape[0], width_ = size_t(w[0]->shape[1]), scale_width_ = width_ / 8;
  // Everything is checked; from here only the system can refuse. Fds close on a throw as well.
  std::vector<std::unique_ptr<Fd>> opened;
  const auto span = [&](const StageTensor& t) {
    const auto [it, fresh] = file_of.emplace(t.shard, int(opened.size()));
    if (fresh) opened.push_back(std::make_unique<Fd>(dir + "/" + t.shard));
    return Span{it->second, t.offset};
  };
  for (int i = 0; i < kShards; ++i) weights_.push_back(span(*w[size_t(i)])), scales_.push_back(span(*s[size_t(i)]));
  const Span g = span(*global);
  opened[size_t(g.file)]->read(g.offset, 4, reinterpret_cast<uint8_t*>(&scale_));
  if (!positive(scale_)) fail(global->name + " is not a positive number");
  for (auto& f : opened) {
    const uint64_t size = f->size();
    files_.push_back({f->release(), size});
  }
}

TableWindows::~TableWindows() {
  while (!lru_.empty()) drop_last();
  for (const File& f : files_) ::close(f.fd);
}

void TableWindows::drop_last() {
  const Window& w = lru_.back();
  ::munmap(const_cast<uint8_t*>(w.base), w.bytes);
  mapped_ -= w.bytes;
  open_.erase(w.key);
  lru_.pop_back();
}

const uint8_t* TableWindows::window(int file, uint64_t number) {
  const uint64_t key = uint64_t(file) << 40 | number;
  if (const auto it = open_.find(key); it != open_.end()) {
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->base;
  }
  if (lru_.size() == max_windows_) drop_last();
  const File& f = files_[size_t(file)];
  const size_t bytes = size_t(std::min(kWindow, f.size - number * kWindow));
  void* p = map_pages(f.fd, number * kWindow, bytes, "a window of the n-gram table");
  // Rows are hashed all over the table: reading ahead would only fill memory.
  ::posix_madvise(p, bytes, POSIX_MADV_RANDOM);
  lru_.push_front({key, static_cast<const uint8_t*>(p), bytes});
  open_[key] = lru_.begin();
  mapped_ += bytes;
  peak_ = std::max(peak_, mapped_);
  return lru_.front().base;
}

void TableWindows::read(Span at, size_t n, uint8_t* dst) {
  while (n) {
    const uint64_t in = at.offset % kWindow;
    const size_t part = size_t(std::min<uint64_t>(n, kWindow - in));
    std::memcpy(dst, window(at.file, at.offset / kWindow) + in, part);
    dst += part, at.offset += part, n -= part;
  }
}

void TableWindows::gather(const uint64_t* ids, size_t n, uint8_t* weights, uint8_t* scales) {
  for (size_t i = 0; i < n; ++i)
    if (ids[i] >= rows()) throw std::out_of_range("n-gram row " + std::to_string(ids[i]) + " is past the table");
  for (size_t i = 0; i < n; ++i) {
    const size_t shard = size_t(ids[i] / rows_);
    const uint64_t row = ids[i] % rows_;
    read({weights_[shard].file, weights_[shard].offset + row * width_}, width_, weights + i * width_);
    read({scales_[shard].file, scales_[shard].offset + row * scale_width_}, scale_width_, scales + i * scale_width_);
  }
}

}  // namespace ragon::metal
