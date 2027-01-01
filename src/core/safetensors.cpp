#include "core/safetensors.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace ragon {

int64_t TensorView::numel() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

void TensorView::read(size_t from, size_t n, void* dst, int lane) const {
  if (from > bytes || n > bytes - from) throw std::runtime_error("read past the end of a tensor");
  if (file) file->read(offset + from, n, dst, lane);
  else std::memcpy(dst, data + from, n);
}

#ifdef _WIN32
// Windows: the whole file mapped read-only (MapViewOfFile), the same view mmap gives on Linux. The path is UTF-8.
MappedFile::MappedFile(const std::string& path) {
  const int wn = ::MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  std::wstring wpath(wn > 0 ? wn - 1 : 0, L'\0');
  if (wn <= 0 || ::MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wn) != wn)
    throw std::runtime_error("cannot open " + path);
  HANDLE f = ::CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
  if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
  file_ = f;
  wpath_ = std::move(wpath);
  LARGE_INTEGER sz{};
  if (!::GetFileSizeEx(f, &sz) || sz.QuadPart < 0) throw std::runtime_error("cannot stat " + path);
  size_ = static_cast<size_t>(sz.QuadPart);
  if (size_ == 0) return;  // nothing to map (CreateFileMapping refuses an empty file); the caller sees size 0
  mapping_ = ::CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mapping_) throw std::runtime_error("cannot map " + path);
  const void* p = ::MapViewOfFile(static_cast<HANDLE>(mapping_), FILE_MAP_READ, 0, 0, 0);
  if (!p) throw std::runtime_error("cannot map " + path);
  data_ = static_cast<const uint8_t*>(p);
}

MappedFile::~MappedFile() {
  for (void* h : lanes_)
    if (h) ::CloseHandle(static_cast<HANDLE>(h));
  if (data_) ::UnmapViewOfFile(data_);
  if (mapping_) ::CloseHandle(static_cast<HANDLE>(mapping_));
  if (file_) ::CloseHandle(static_cast<HANDLE>(file_));
}

void MappedFile::read(size_t offset, size_t n, void* dst, int lane) const {
  if (offset > size_ || n > size_ - offset) throw std::runtime_error("read past the end of a checkpoint file");
  if (lane < 0 || lane >= kLanes) throw std::runtime_error("bad read lane");
  HANDLE h;
  {
    std::lock_guard<std::mutex> lock(lanes_mu_);
    if (!lanes_[lane]) {
      HANDLE o = ::CreateFileW(wpath_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
      if (o == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open a checkpoint file for reading");
      lanes_[lane] = o;
    }
    h = static_cast<HANDLE>(lanes_[lane]);
  }
  uint8_t* d = static_cast<uint8_t*>(dst);
  while (n > 0) {
    const DWORD want = static_cast<DWORD>(std::min<size_t>(n, size_t(1) << 30));
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset & 0xffffffffu);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    DWORD got = 0;
    if (!::ReadFile(h, d, want, &got, &ov) || got == 0) throw std::runtime_error("checkpoint file read failed");
    d += got, offset += got, n -= got;
  }
}

void MappedFile::release_cache() const {}
#else
MappedFile::MappedFile(const std::string& path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) throw std::runtime_error("cannot open " + path);
  struct stat st {};
  if (::fstat(fd_, &st) != 0) throw std::runtime_error("cannot stat " + path);
  size_ = static_cast<size_t>(st.st_size);
#ifdef __APPLE__
  // Shared, as the Metal text model maps its files: while a private mapping of a file exists, macOS refuses to lock some of the
  // file's pages (EPERM), and a 64 GB Mac does not start with unlocked weights.
  const int sharing = MAP_SHARED;
#else
  const int sharing = MAP_PRIVATE;
#endif
  void* p = ::mmap(nullptr, size_, PROT_READ, sharing, fd_, 0);
  if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
  data_ = static_cast<const uint8_t*>(p);
}

MappedFile::~MappedFile() {
  if (data_) ::munmap(const_cast<uint8_t*>(data_), size_);
  if (fd_ >= 0) ::close(fd_);
}

void MappedFile::read(size_t offset, size_t n, void* dst, int lane) const {
  if (offset > size_ || n > size_ - offset) throw std::runtime_error("read past the end of a checkpoint file");
  if (lane < 0 || lane >= kLanes) throw std::runtime_error("bad read lane");
  uint8_t* d = static_cast<uint8_t*>(dst);
  while (n > 0) {
    const ssize_t got = ::pread(fd_, d, std::min<size_t>(n, size_t(1) << 30), static_cast<off_t>(offset));
    if (got <= 0) throw std::runtime_error("checkpoint file read failed");
    d += got, offset += size_t(got), n -= size_t(got);
  }
}

void MappedFile::release_cache() const {
#ifdef __linux__
  ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);  // advice: a file system that keeps the pages costs memory, no error
#endif
}
#endif

Checkpoint::Checkpoint(const std::string& dir, const std::vector<std::string>& local_shards) : dir_(dir) {
  if (!local_shards.empty()) {
    for (const auto& shard : local_shards) add_shard(shard);
    return;
  }
  // A sharded checkpoint has an index; a small one (the drafter) is a single model.safetensors.
  std::set<std::string> shards;
  std::ifstream index_file(dir + "/model.safetensors.index.json");
  if (index_file) {
    nlohmann::json index = nlohmann::json::parse(index_file);
    for (auto& [name, shard] : index["weight_map"].items()) shards.insert(shard.get<std::string>());
  } else if (std::ifstream(dir + "/model.safetensors")) {
    shards.insert("model.safetensors");
  } else {
    throw std::runtime_error("no model.safetensors.index.json or model.safetensors in " + dir);
  }

  for (const std::string& shard : shards) add_shard(shard);
}

Checkpoint::Checkpoint(const std::string& dir, const std::string& file) : dir_(dir) { add_shard(file); }

void Checkpoint::add_shard(const std::string& shard) {
  auto file = std::make_unique<MappedFile>(dir_ + "/" + shard);
  if (file->size() < 8) throw std::runtime_error("truncated shard " + shard);
  uint64_t header_len = 0;
  std::memcpy(&header_len, file->data(), 8);
  if (header_len > file->size() - 8) throw std::runtime_error("bad header in " + shard);
  nlohmann::json header = nlohmann::json::parse(
      std::string(reinterpret_cast<const char*>(file->data() + 8), header_len));
  const uint8_t* base = file->data() + 8 + header_len;
  for (auto& [name, info] : header.items()) {
    if (name == "__metadata__") continue;
    TensorView view;
    view.dtype = info["dtype"].get<std::string>();
    view.shape = info["shape"].get<std::vector<int64_t>>();
    auto offsets = info["data_offsets"].get<std::vector<size_t>>();
    if (offsets.size() != 2 || offsets[1] < offsets[0] ||
        offsets[1] > file->size() - 8 - header_len) {
      throw std::runtime_error("bad offsets for " + name);
    }
    view.data = base + offsets[0];
    view.bytes = offsets[1] - offsets[0];
    view.file = file.get();
    view.offset = 8 + header_len + offsets[0];
    tensors_[name] = view;
  }
  files_.push_back(std::move(file));
}

const TensorView& Checkpoint::get(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("tensor not in checkpoint: " + name);
  return it->second;
}

void Checkpoint::release_cache() const {
  for (const auto& file : files_) file->release_cache();
}

}  // namespace ragon
