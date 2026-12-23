// Reads a sharded safetensors checkpoint (model.safetensors.index.json plus its shards) by mapping each
// shard into memory; tensors are views into the mapping until they are copied to the GPU. The weight upload reads a
// tensor's bytes from its file instead (MappedFile::read): on Windows a read of the cached file runs at ~15 GB/s on
// four threads, a copy out of the mapped view at ~4.5 GB/s (page faults, then the unmap of every touched page).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ragon {

class MappedFile;

struct TensorView {
  std::string dtype;            // "BF16", "F32", "F8_E4M3", "U8", ...
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t bytes = 0;
  const MappedFile* file = nullptr;       // the shard that holds the bytes (null for a view of host memory)
  size_t offset = 0;                       // where data starts in that file

  // Copies [from, from + n) of the tensor's bytes to dst: from the file when the view has one (no page of the mapping
  // is touched), else from data. Thread-safe; `lane` (0-7) picks the file handle a calling thread reads through.
  void read(size_t from, size_t n, void* dst, int lane = 0) const;

  int64_t numel() const;
};

class MappedFile {
 public:
  explicit MappedFile(const std::string& path);
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }
  // Reads [offset, offset + n) of the file into dst (positional, thread-safe). On Windows each lane (0-7) has a handle
  // of its own: reads through one synchronous handle are serialised, so four threads on one handle read no faster
  // than one.
  void read(size_t offset, size_t n, void* dst, int lane) const;
  // Drops the file's pages from the system's file cache (Linux; elsewhere nothing). The file stays readable.
  void release_cache() const;

  static constexpr int kLanes = 8;

 private:
#ifdef _WIN32
  std::wstring wpath_;
  void* file_ = nullptr;     // the file's HANDLE (CreateFileW)
  void* mapping_ = nullptr;  // its read-only mapping (CreateFileMappingW), viewed whole by MapViewOfFile
  mutable void* lanes_[kLanes] = {};  // read handles, opened on first use
  mutable std::mutex lanes_mu_;
#else
  int fd_ = -1;
#endif
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
};

class Checkpoint {
 public:
  // `dir` holds config.json, model.safetensors.index.json and the shards.
  // An explicit stage shard list avoids opening siblings that live on other machines.
  explicit Checkpoint(const std::string& dir, const std::vector<std::string>& local_shards = {});
  // One named file of a directory (a LoRA adapter's adapter_model.safetensors), without an index.
  Checkpoint(const std::string& dir, const std::string& file);

  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  const TensorView& get(const std::string& name) const;
  const std::string& dir() const { return dir_; }
  size_t count() const { return tensors_.size(); }
  const std::map<std::string, TensorView>& tensors() const { return tensors_; }
  void release_cache() const;  // MappedFile::release_cache of every shard

 private:
  void add_shard(const std::string& shard);

  std::string dir_;
  std::vector<std::unique_ptr<MappedFile>> files_;
  std::map<std::string, TensorView> tensors_;
};

}  // namespace ragon
