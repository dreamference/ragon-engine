#include "core/model.hpp"

#include "core/kernels.cuh"

#include "backend/device.hpp"  // gpu::bf16, gpu::fp8_e4m3, e4m3_from_float and the runtime calls (BACKEND §5.2)
// (model.cu holds no kernels: its device allocations and copies are the runtime tier's)
#include "backend/error.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <thread>

#include <nlohmann/json.hpp>

#include "core/load_profile.hpp"
#include "core/safetensors.hpp"

namespace ragon {
namespace {

// LOWBIT §8 a1: the activations' global scale of an LM head the checkpoint leaves in BF16 (compressed-tensors'
// ignore list), which the engine rounds to NVFP4 at load: the served checkpoint's lm_head.input_scale, a calibration of
// the same final norm's activations. Only the prefill GEMM reads it (the row path takes FP16 activations), and the
// dynamic E4M3 block scales cover the range around it.
constexpr float kHeadInScale = 0.02167038805782795f;

float e4m3_value(uint8_t c) {
  gpu::fp8_e4m3 v;
  v.__x = c;
  return static_cast<float>(v);
}

void check(gpu::Error e, const std::string& what) {
  if (e != gpu::kSuccess) gpu::throw_error(e, what);
}

// A megakernel stage reads one kind of NVFP4 tiles (LOWBIT §8 a1): false when any of a group's NVFP4 projections has
// more distinct scales than the code table holds, so the whole group uploads raw tiles. FP8 projections do not count.
bool codable(const Checkpoint& ck, std::initializer_list<std::string> prefixes) {
  uint8_t table[kernels::kScaleCodes], code_of[256];
  for (const std::string& p : prefixes) {
    if (!ck.has(p + ".weight_packed") && ck.get(p + ".weight").dtype != "U8") continue;
    const TensorView& s = ck.get(p + ".weight_scale");
    if (!kernels::scale_code_table(s.data, s.bytes, table, code_of)) return false;
  }
  return true;
}

size_t env_size(const char* name, size_t def) {
  const char* e = std::getenv(name);
  return e && *e ? static_cast<size_t>(std::strtoull(e, nullptr, 10)) : def;
}
constexpr size_t kSliceAlign = 4096;
size_t align_up(size_t n, size_t a) { return (n + a - 1) / a * a; }
// The pinned staging ring: RAGON_LOAD_STAGING_N buffers of RAGON_LOAD_STAGING_MB (Uploader).
size_t staging_buffer_bytes() { return std::max<size_t>(env_size("RAGON_LOAD_STAGING_MB", 64), 1) << 20; }
size_t staging_buffers() { return std::clamp<size_t>(env_size("RAGON_LOAD_STAGING_N", 4), 1, 16); }
}  // namespace

ModelConfig ModelConfig::from_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  nlohmann::json root = nlohmann::json::parse(f);
  const nlohmann::json& t = root.contains("text_config") ? root["text_config"] : root;
  ModelConfig c;
  c.hidden = t["hidden_size"];
  c.intermediate = t["intermediate_size"];
  c.layers = t["num_hidden_layers"];
  c.vocab = t["vocab_size"];
  c.heads = t["num_attention_heads"];
  c.kv_heads = t["num_key_value_heads"];
  c.head_dim = t["head_dim"];
  double partial = t.value("partial_rotary_factor", 1.0);
  double theta = 10000.0;
  if (t.contains("rope_parameters")) {
    partial = t["rope_parameters"].value("partial_rotary_factor", partial);
    theta = t["rope_parameters"].value("rope_theta", theta);
  } else {
    theta = t.value("rope_theta", theta);
  }
  c.rotary_dim = static_cast<int>(c.head_dim * partial);
  c.rope_theta = static_cast<float>(theta);
  c.eps = t.value("rms_norm_eps", 1e-6);
  c.lin_k_heads = t["linear_num_key_heads"];
  c.lin_v_heads = t["linear_num_value_heads"];
  c.lin_k_dim = t["linear_key_head_dim"];
  c.lin_v_dim = t["linear_value_head_dim"];
  c.conv_kernel = t["linear_conv_kernel_dim"];
  for (const auto& lt : t["layer_types"]) c.full_attention.push_back(lt.get<std::string>() == "full_attention");
  c.eos_token = t.value("eos_token_id", 0);
  if (static_cast<int>(c.full_attention.size()) != c.layers) throw std::runtime_error("layer_types size mismatch");
  if (c.lin_k_dim != 128 || c.lin_v_dim != 128 || c.conv_kernel != 4 || c.head_dim != 256)
    throw std::runtime_error("v0 supports linear head dims 128, conv kernel 4 and attention head dim 256 only");
  return c;
}

namespace {
// The served checkpoint nests the text model under model.language_model.; a text-only one (the all-NVFP4 checkpoint
// of LOWBIT §8 a1) has it under model.
std::string text_prefix(const Checkpoint& ck) {
  return ck.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
}
}  // namespace

// The text model's bytes as the uploader slices them: what the blocks are sized by. The F32 scalars read on the host
// are counted too (a few MB of the block stay unused); the vision tower and the MTP head are not.
size_t Model::text_upload_bytes(const Checkpoint& ck) {
  const std::string prefix = text_prefix(ck);
  size_t n = 0;
  for (const auto& [name, t] : ck.tensors())
    if (name.rfind(prefix, 0) == 0 || name.rfind("lm_head.", 0) == 0) n += Uploader::slice(t.bytes);
  return n;
}

Model::Model(const std::string& dir, Uploader* shared) : dir_(dir) {
  loadprof::stamp("model start");
  cfg_ = ModelConfig::from_file(dir + "/config.json");
  const Checkpoint ck(dir);
  loadprof::stamp("checkpoint open");
  if (shared) {
    up_ = shared;
  } else {
    own_up_ = std::make_unique<Uploader>(allocations_);
    own_up_->expect(text_upload_bytes(ck));
    up_ = own_up_.get();
  }
  loadprof::stamp("uploader");
  prefix_ = text_prefix(ck);
  embed_ = static_cast<const gpu::bf16*>(upload(ck, prefix_ + "embed_tokens.weight", "BF16"));
  final_norm_ = static_cast<const gpu::bf16*>(upload(ck, prefix_ + "norm.weight", "BF16"));
  lm_head_ = fp4(ck, "lm_head");
  loadprof::stamp("embed, lm head");
  for (int i = 0; i < cfg_.layers; ++i) {
    const std::string p = prefix_ + "layers." + std::to_string(i) + ".";
    LayerWeights L;
    L.full = cfg_.full_attention[i];
    L.input_norm = static_cast<const gpu::bf16*>(upload(ck, p + "input_layernorm.weight", "BF16"));
    L.post_norm = static_cast<const gpu::bf16*>(upload(ck, p + "post_attention_layernorm.weight", "BF16"));
    L.gate = fp4(ck, p + "mlp.gate_proj");
    L.up = fp4(ck, p + "mlp.up_proj");
    L.down = fp4(ck, p + "mlp.down_proj");
    if (L.full) {
      const bool c = codable(ck, {p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj", p + "self_attn.o_proj"});
      L.q = fp8(ck, p + "self_attn.q_proj", c);
      L.k = fp8(ck, p + "self_attn.k_proj", c);
      L.v = fp8(ck, p + "self_attn.v_proj", c);
      L.o = fp8(ck, p + "self_attn.o_proj", c);
      L.q_norm = static_cast<const gpu::bf16*>(upload(ck, p + "self_attn.q_norm.weight", "BF16"));
      L.k_norm = static_cast<const gpu::bf16*>(upload(ck, p + "self_attn.k_norm.weight", "BF16"));
    } else {
      const std::string a = p + "linear_attn.";
      const bool c = codable(ck, {a + "in_proj_qkv", a + "in_proj_z", a + "out_proj"});
      L.in_qkv = fp8(ck, a + "in_proj_qkv", c);
      L.in_z = fp8(ck, a + "in_proj_z", c);
      L.out = fp8(ck, a + "out_proj", c);
      L.in_a = bf16_linear(ck, a + "in_proj_a");
      L.in_b = bf16_linear(ck, a + "in_proj_b");
      L.conv = static_cast<const gpu::bf16*>(upload(ck, a + "conv1d.weight", "BF16"));
      L.A_log = static_cast<const gpu::bf16*>(upload(ck, a + "A_log", "BF16"));
      L.dt_bias = static_cast<const gpu::bf16*>(upload(ck, a + "dt_bias", "BF16"));
      L.lin_norm = static_cast<const gpu::bf16*>(upload(ck, a + "norm.weight", "BF16"));
      if (L.in_qkv.N != cfg_.lin_conv_channels() || L.in_z.N != cfg_.lin_value_size())
        throw std::runtime_error("unexpected linear-attention projection shapes in layer " + std::to_string(i));
    }
    layers_.push_back(L);
    if (i % 16 == 15) loadprof::stamp("16 layers");
  }
  int nv = 0, np = 0, coded = 0;
  for (const LayerWeights& L : layers_)
    for (const Fp8Weight* w : {&L.q, &L.k, &L.v, &L.o, &L.in_qkv, &L.in_z, &L.out})
      if (w->w) ++np, nv += w->fp4, coded += w->fp4 && w->table;
  loadprof::stamp("layers rest");
  up_->done();  // waits for the last copies and repacks
  own_up_.reset();
  up_ = nullptr;
  loadprof::stamp("uploader end");
  loadprof::print_split("model");
  if (nv)
    std::fprintf(stderr, "checkpoint: %d of %d mixer projections in NVFP4 (%d scale-coded), %.2f GB on the device\n",
                 nv, np, coded, bytes_ / 1e9);
}

const void* Model::upload(const Checkpoint& ck, const std::string& name, const std::string& dtype) {
  const TensorView& t = ck.get(name);
  if (t.dtype != dtype) throw std::runtime_error(name + " is " + t.dtype + ", expected " + dtype);
  return put(name, t);
}

const void* Model::put_host(const std::string& label, const void* host, size_t bytes) {
  TensorView v;
  v.data = static_cast<const uint8_t*>(host);
  v.bytes = bytes;
  return put(label, v);
}

const void* Model::put(const std::string& label, const TensorView& src) {
  void* d = up_->alloc(src.bytes);
  up_->put(d, src);
  loadprof::record(label, d, src.bytes);
  bytes_ += src.bytes;
  return d;
}

float Model::scalar(const Checkpoint& ck, const std::string& name) {
  const TensorView& t = ck.get(name);
  if (t.dtype != "F32" || t.bytes != 4) throw std::runtime_error(name + " is not an F32 scalar");
  float v;
  std::memcpy(&v, t.data, 4);
  return v;
}


Uploader::Uploader(std::vector<void*>& owned) : owned_(owned) {
  block_ = load_block_cap();
  staging_ = staging_buffer_bytes();
  staging_n_ = staging_buffers();
  threads_ = static_cast<int>(std::clamp<size_t>(env_size("RAGON_LOAD_THREADS", 4), 1, MappedFile::kLanes));
  check(gpu::stream_create(&stream_, gpu::kStreamNonBlocking), "load stream");
}

Uploader::~Uploader() {
  // Copies may still run into the owner's blocks. What failed here is not reported: a load that ended well has had its
  // done(), any other is being given up. The runtime would keep the error for the next check of launches.
  if (stream_ && gpu::stream_sync(stream_) != gpu::kSuccess) (void)gpu::last_error();
  free_buffers();
  if (loadprof::on() && blocks_)
    std::fprintf(stderr, "load: blocks %d, %.4f GB held, %.4f GB handed out, %.4f GB expected\n", blocks_, held_ / 1e9,
                 handed_ / 1e9, expect_ / 1e9);
  if (stream_) gpu::stream_destroy(stream_);
}

void Uploader::done() {
  finish();
  free_buffers();
}

void Uploader::free_buffers() {
  for (size_t i = 0; i < 3; ++i) {
    if (scratch_[i]) gpu::device_free(scratch_[i]);
    scratch_[i] = nullptr, scratch_bytes_[i] = 0;
  }
  for (gpu::Event e : done_) gpu::event_destroy(e);
  for (void* p : pinned_) gpu::host_free(p);
  done_.clear(), pinned_.clear(), next_ = 0;
}

void Uploader::finish() {
  if (!stream_) return;
  loadprof::Timer tm(loadprof::split().h2d, "finish");
  check(gpu::stream_sync(stream_), "load stream sync");
}

size_t load_block_cap() {
  const char* e = std::getenv("RAGON_LOAD_BLOCK_MB");
  return e && *e ? env_size("RAGON_LOAD_BLOCK_MB", 0) << 20 : ~size_t(0);
}

size_t load_block_bytes(size_t need, size_t left, size_t max) {
  if (!max) return need;
  return std::max(need, std::min(max, left >= need ? left : size_t(64) << 20));
}

void* alloc_block(size_t& bytes, size_t need, const std::function<bool(void**, size_t)>& try_alloc) {
  for (size_t b = bytes;; b = std::max(need, align_up(b / 2, kSliceAlign))) {
    void* p = nullptr;
    if (try_alloc(&p, b)) return bytes = b, p;
    if (b == need) throw gpu::MemoryError("cudaMalloc load block: " + std::to_string(need) + " bytes not free");
  }
}

namespace {
void* device_block(size_t& bytes, size_t need) {
  return alloc_block(bytes, need, [](void** p, size_t b) {
    if (gpu::device_alloc(p, b) == gpu::kSuccess) return true;
    (void)gpu::last_error();  // a refused allocation leaves its error behind; the next check must not see it
    return false;
  });
}
}  // namespace

size_t Uploader::slice(size_t bytes) { return align_up(std::max<size_t>(bytes, 1), kSliceAlign); }

size_t Uploader::staging_bytes() { return staging_buffer_bytes() * staging_buffers(); }

size_t Uploader::scratch_slot_bytes(int slot, size_t bytes) {
  return std::max(bytes, slot == 2 ? size_t(4096) : size_t(64) << 20);
}

// A new current block for a slice of n bytes: what is still expected (this slice included), at most block_.
void Uploader::block(size_t n) {
  const size_t left = expect_ > handed_ ? expect_ - handed_ : 0;
  size_t cap = load_block_bytes(n, left, block_);
  void* p = nullptr;
  owned_.reserve(owned_.size() + 1);  // what can throw comes before the block: the owner has it at once
  {
    loadprof::Timer tm(loadprof::split().alloc, "alloc block", cap);
    p = device_block(cap, n);
  }
  owned_.push_back(p);
  ++blocks_, held_ += cap;
  cur_ = static_cast<uint8_t*>(p), used_ = 0, cap_ = cap;
}

void* Uploader::alloc(size_t bytes) {
  const size_t n = slice(bytes);
  if (!cur_ || used_ + n > cap_) block(n);
  void* d = cur_ + used_;
  used_ += n;
  handed_ += n;
  return d;
}

void* Uploader::alloc_back(size_t bytes) {
  const size_t n = slice(bytes);
  if (!cur_) block(n);
  if (used_ + n > cap_) return alloc(bytes);  // the block was cut down (memory pressure): a block of its own
  cap_ -= n;
  handed_ += n;
  return cur_ + cap_;
}

void Uploader::put(void* dst, const void* src, size_t bytes) {
  TensorView v;
  v.data = static_cast<const uint8_t*>(src);
  v.bytes = bytes;
  put(dst, v);
}

void Uploader::put(void* dst, const TensorView& src) {
  pinned_.reserve(staging_n_), done_.reserve(staging_n_);
  while (done_.size() < staging_n_) {  // the ring, made on first use (and again after done()); held piece by piece
    if (pinned_.size() == done_.size()) {
      void* p = nullptr;
      check(gpu::host_alloc(&p, staging_, gpu::kHostAllocDefault), "pinned staging");
      pinned_.push_back(p);
    }
    gpu::Event e = nullptr;
    check(gpu::event_create_flags(&e, gpu::kEventDisableTiming), "staging event");
    done_.push_back(e);
  }
  uint8_t* d = static_cast<uint8_t*>(dst);
  const size_t bytes = src.bytes;
  for (size_t off = 0; off < bytes; off += staging_) {
    const size_t n = std::min(staging_, bytes - off);
    const int i = next_;
    next_ = (next_ + 1) % static_cast<int>(pinned_.size());
    {
      loadprof::Timer tm(loadprof::split().h2d, "staging wait");
      check(gpu::event_sync(done_[i]), "staging event wait");
    }
    uint8_t* p = static_cast<uint8_t*>(pinned_[i]);
    {
      // The host side of the copy: a checkpoint tensor is read from its file straight into the pinned buffer, a part
      // per thread, each thread through a file handle of its own.
      loadprof::Timer tm(loadprof::split().read, "stage", n);
      const int t = n >= (size_t(4) << 20) ? threads_ : 1;
      if (t == 1) {
        src.read(off, n, p, 0);
      } else {
        std::vector<std::exception_ptr> err(t);
        std::vector<std::jthread> ts;  // joined before `err` goes, also when a later thread cannot be made
        const size_t part = align_up((n + t - 1) / t, 4096);
        for (int k = 1; k < t; ++k) {
          const size_t a = std::min(n, part * k), b = std::min(n, part * (k + 1));
          if (a < b)
            ts.emplace_back([=, &src, &err] {
              try {
                src.read(off + a, b - a, p + a, k);
              } catch (...) {
                err[k] = std::current_exception();
              }
            });
        }
        try {
          src.read(off, std::min(n, part), p, 0);
        } catch (...) {
          err[0] = std::current_exception();
        }
        for (std::jthread& th : ts) th.join();
        for (const std::exception_ptr& e : err)
          if (e) std::rethrow_exception(e);
      }
    }
    loadprof::Timer tm(loadprof::split().h2d, "h2d enqueue", n);
    check(gpu::memcpy_async(d + off, p, n, gpu::kH2D, stream_), "upload");
    check(gpu::event_record(done_[i], stream_), "staging event");
  }
}

uint8_t* Uploader::scratch(int slot, size_t bytes) {
  if (bytes > scratch_bytes_[slot]) {
    if (scratch_[slot]) {
      check(gpu::stream_sync(stream_), "load stream sync");  // the old scratch may still be read
      gpu::device_free(scratch_[slot]);
      scratch_[slot] = nullptr, scratch_bytes_[slot] = 0;  // the allocation below may be refused
    }
    const size_t n = scratch_slot_bytes(slot, bytes);
    loadprof::Timer tm(loadprof::split().alloc, "alloc scratch", n);
    check(gpu::device_alloc(&scratch_[slot], n), "cudaMalloc load scratch");
    scratch_bytes_[slot] = n;
  }
  return static_cast<uint8_t*>(scratch_[slot]);
}

const uint8_t* upload_tiled(Uploader& up, const TensorView& values, const TensorView* scales, int N, int K,
                            size_t* bytes) {
  const size_t tiled = scales ? kernels::tiled_bytes_nvfp4(N, K) : kernels::tiled_bytes_fp8(N, K);
  uint8_t* out = static_cast<uint8_t*>(up.alloc(tiled));
  uint8_t* v = up.scratch(0, values.bytes);
  up.put(v, values);
  uint8_t* sc = nullptr;
  if (scales) {
    sc = up.scratch(1, scales->bytes);
    up.put(sc, *scales);
  }
  {
    loadprof::Timer tm(loadprof::split().repack, "retile enqueue");
    if (scales) kernels::retile_nvfp4(v, sc, out, N, K, up.stream());
    else kernels::retile_fp8(v, out, N, K, up.stream());
    check(gpu::last_error(), "retile");
  }
  loadprof::record(scales ? "tiled nvfp4" : "tiled fp8", out, tiled);
  *bytes += tiled;
  return out;
}

Fp4Upload upload_nvfp4(Uploader& up, const TensorView& values, const TensorView& scales, int N, int K, size_t* bytes,
                       bool allow_codes) {
  static const bool codes = [] {
    const char* e = std::getenv("RAGON_SCALE_CODES");
    return !(e && std::atoi(e) == 0);
  }();
  uint8_t table[kernels::kScaleCodes], code_of[256];
  Fp4Upload u;
  bool coded = false;
  if (codes && allow_codes) {
    loadprof::Timer tm(loadprof::split().host, "scale codes", scales.bytes);
    coded = kernels::scale_code_table(scales.data, scales.bytes, table, code_of);
  }
  if (!coded) {
    u.w = upload_tiled(up, values, &scales, N, K, bytes);
    return u;
  }
  const size_t nblob = kernels::tiled_bytes_nvfp4_coded(N, K);
  uint8_t* v = up.scratch(0, values.bytes);
  uint8_t* sc = up.scratch(1, scales.bytes);
  uint8_t* map = up.scratch(2, 256);
  uint8_t* blob = static_cast<uint8_t*>(up.alloc(nblob));
  uint8_t* raw = static_cast<uint8_t*>(up.alloc(scales.bytes));
  uint8_t* tab = static_cast<uint8_t*>(up.alloc(kernels::kScaleCodes));
  up.put(v, values);
  up.put(sc, scales);
  up.put(map, code_of, 256);
  up.put(tab, table, kernels::kScaleCodes);
  {
    loadprof::Timer tm(loadprof::split().repack, "retile coded enqueue");
    kernels::retile_nvfp4_coded(v, sc, map, blob, raw, N, K, up.stream());
    check(gpu::last_error(), "retile coded");
  }
  loadprof::record("coded nvfp4", blob, nblob);
  loadprof::record("coded scales", raw, scales.bytes);
  loadprof::record("coded table", tab, kernels::kScaleCodes);
  *bytes += nblob + scales.bytes + kernels::kScaleCodes;
  u.w = blob;
  u.table = tab;
  u.scales = raw;
  return u;
}

Fp4Upload upload_nvfp4(const TensorView& values, const TensorView& scales, int N, int K, size_t* bytes,
                       std::vector<void*>& owned, bool allow_codes) {
  Uploader up(owned);
  const Fp4Upload u = upload_nvfp4(up, values, scales, N, K, bytes, allow_codes);
  up.done();
  return u;
}

Nvfp4Host quantize_nvfp4(const gpu::bf16* w, int N, int K) {
  if (N <= 0 || K <= 0 || K % 16) throw std::runtime_error("quantize_nvfp4: K must be a positive multiple of 16");
  static constexpr float kE2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  static constexpr float kBounds[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
  auto bf = [&](size_t i) { return __bfloat162float(w[i]); };
  auto e4m3 = [](uint8_t c) {
    gpu::fp8_e4m3 v;
    v.__x = c;
    return static_cast<float>(v);
  };
  const int nt = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 16);
  // Rows [r0, r1) of each thread's share; fn(t, r0, r1).
  auto parallel = [&](auto&& fn) {
    std::vector<std::jthread> ts;  // joined also when a later one cannot be made
    for (int t = 0; t < nt; ++t) {
      const int r0 = static_cast<int>(int64_t(N) * t / nt), r1 = static_cast<int>(int64_t(N) * (t + 1) / nt);
      ts.emplace_back([&fn, t, r0, r1] { fn(t, r0, r1); });
    }
    for (std::jthread& th : ts) th.join();
  };
  std::vector<float> amax(nt, 0.f);
  parallel([&](int t, int r0, int r1) {
    float m = 0.f;
    for (size_t i = size_t(r0) * K; i < size_t(r1) * K; ++i) m = std::max(m, std::fabs(bf(i)));
    amax[t] = m;
  });
  const float mx = *std::max_element(amax.begin(), amax.end());
  Nvfp4Host q;
  q.scale2 = mx > 0.f ? mx / (448.f * 6.f) : 1.f;
  q.values.assign(size_t(N) * K / 2, 0);
  q.scales.assign(size_t(N) * K / 16, 0);
  std::vector<double> err(nt, 0.0), ref(nt, 0.0);
  const float g = q.scale2;
  parallel([&](int t, int r0, int r1) {
    double e = 0, s2 = 0;
    for (int r = r0; r < r1; ++r)
      for (int b = 0; b < K / 16; ++b) {
        const size_t base = size_t(r) * K + size_t(b) * 16;
        float bm = 0.f;
        for (int j = 0; j < 16; ++j) bm = std::max(bm, std::fabs(bf(base + j)));
        const float sv = std::max(bm / 6.f / g, 0x1p-9f);
        const uint8_t sc = gpu::e4m3_from_float(sv);
        q.scales[size_t(r) * (K / 16) + b] = sc;
        const float s = e4m3(sc) * g;
        for (int j = 0; j < 16; ++j) {
          const float x = bf(base + j), y = x / s, a = std::fabs(y);
          uint8_t c = 0;
          while (c < 7 && kBounds[c] < a) ++c;
          const float dq = (x < 0.f ? -kE2M1[c] : kE2M1[c]) * s;
          if (x < 0.f && c > 0) c |= 8;
          q.values[(base + j) / 2] |= static_cast<uint8_t>(j % 2 ? c << 4 : c);
          e += double(dq - x) * double(dq - x);
          s2 += double(x) * double(x);
        }
      }
    err[t] = e, ref[t] = s2;
  });
  double e = 0, s2 = 0;
  for (int t = 0; t < nt; ++t) e += err[t], s2 += ref[t];
  q.rel_sq_error = s2 > 0 ? e / s2 : 0;
  return q;
}

// NVFP4 in either naming, the same value and scale layouts (the first value of a byte in its low nibble):
// modelopt's (.weight U8, .weight_scale, .weight_scale_2, .input_scale) and compressed-tensors' nvfp4-pack-quantized
// (.weight_packed, .weight_scale, .weight_global_scale = 1 / scale2, .input_global_scale = 1 / the input scale). A BF16
// .weight (an LM head left unquantized) is rounded to NVFP4 here (quantize_nvfp4).
Fp4Weight Model::fp4(const Checkpoint& ck, const std::string& prefix, bool codes) {
  Fp4Weight w;
  const bool ct = ck.has(prefix + ".weight_packed");
  const TensorView& t = ck.get(prefix + (ct ? ".weight_packed" : ".weight"));
  if (!ct && t.dtype == "BF16" && t.shape.size() == 2) {
    w.N = static_cast<int>(t.shape[0]);
    w.K = static_cast<int>(t.shape[1]);
    Nvfp4Host q;
    {
      loadprof::Timer tm(loadprof::split().host, "quantize");
      q = quantize_nvfp4(reinterpret_cast<const gpu::bf16*>(t.data), w.N, w.K);
    }
    TensorView v, s;
    v.dtype = "U8", v.shape = {w.N, w.K / 2}, v.data = q.values.data(), v.bytes = q.values.size();
    s.dtype = "F8_E4M3", s.shape = {w.N, w.K / 16}, s.data = q.scales.data(), s.bytes = q.scales.size();
    const Fp4Upload u = upload_nvfp4(*up_, v, s, w.N, w.K, &bytes_);
    w.w = u.w, w.table = u.table, w.scales = u.scales;
    w.scale2 = q.scale2;
    w.in_scale = kHeadInScale;
    std::fprintf(stderr, "checkpoint: %s in BF16, rounded to NVFP4 at load (relative squared error %.3g)\n",
                 prefix.c_str(), q.rel_sq_error);
    return w;
  }
  const TensorView& s = ck.get(prefix + ".weight_scale");
  if (t.dtype != "U8" || s.dtype != "F8_E4M3") throw std::runtime_error(prefix + ": not NVFP4");
  w.N = static_cast<int>(t.shape[0]);
  w.K = static_cast<int>(t.shape[1] * 2);
  const Fp4Upload u = upload_nvfp4(*up_, t, s, w.N, w.K, &bytes_, codes);
  w.w = u.w, w.table = u.table, w.scales = u.scales;
  if (ct) {
    w.scale2 = 1.f / scalar(ck, prefix + ".weight_global_scale");
    w.in_scale = 1.f / scalar(ck, prefix + ".input_global_scale");
  } else {
    w.scale2 = scalar(ck, prefix + ".weight_scale_2");
    w.in_scale = scalar(ck, prefix + ".input_scale");
  }
  return w;
}

// A mixer projection: FP8 (the served checkpoint), or NVFP4 when the checkpoint stores it so (LOWBIT §8 a1).
Fp8Weight Model::fp8(const Checkpoint& ck, const std::string& prefix, bool codes) {
  Fp8Weight w;
  if (ck.has(prefix + ".weight_packed") || ck.get(prefix + ".weight").dtype == "U8") {
    const Fp4Weight f = fp4(ck, prefix, codes);
    w.w = f.w, w.table = f.table, w.scales = f.scales;
    w.scale = f.scale2;
    w.in_scale = f.in_scale;
    w.N = f.N, w.K = f.K;
    w.fp4 = true;
    return w;
  }
  const TensorView& t = ck.get(prefix + ".weight");
  if (t.dtype != "F8_E4M3") throw std::runtime_error(prefix + ": not FP8");
  w.N = static_cast<int>(t.shape[0]);
  w.K = static_cast<int>(t.shape[1]);
  w.w = upload_tiled(*up_, t, nullptr, w.N, w.K, &bytes_);
  w.scale = scalar(ck, prefix + ".weight_scale");
  w.in_scale = scalar(ck, prefix + ".input_scale");
  return w;
}

// The DeltaNet's a and b projections ([48][5120]) run in BF16: a BF16 .weight as it is, an NVFP4 one
// (compressed-tensors) dequantized here, each value E2M1 x E4M3 scale / weight_global_scale rounded to BF16.
Bf16Weight Model::bf16_linear(const Checkpoint& ck, const std::string& prefix) {
  if (!ck.has(prefix + ".weight_packed")) return bf16(ck, prefix + ".weight");
  static constexpr float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                      -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  const TensorView& t = ck.get(prefix + ".weight_packed");
  const TensorView& s = ck.get(prefix + ".weight_scale");
  if (t.dtype != "U8" || s.dtype != "F8_E4M3" || t.shape.size() != 2) throw std::runtime_error(prefix + ": not NVFP4");
  Bf16Weight w;
  w.N = static_cast<int>(t.shape[0]);
  w.K = static_cast<int>(t.shape[1] * 2);
  if (s.bytes != size_t(w.N) * (w.K / 16)) throw std::runtime_error(prefix + ": unexpected scale shape");
  const float g = scalar(ck, prefix + ".weight_global_scale");
  std::vector<gpu::bf16> h(size_t(w.N) * w.K);
  {
    loadprof::Timer tm(loadprof::split().host, "dequant");
    for (size_t i = 0; i < h.size(); ++i) {
      const uint8_t b = t.data[i / 2];
      const float v = kE2M1[i % 2 ? b >> 4 : b & 15] * e4m3_value(s.data[i / 16]);
      h[i] = gpu::bf16_from_float(v / g);
    }
  }
  w.w = static_cast<const gpu::bf16*>(put_host(prefix, h.data(), h.size() * 2));
  return w;
}

Bf16Weight Model::bf16(const Checkpoint& ck, const std::string& name) {
  Bf16Weight w;
  const TensorView& t = ck.get(name);
  w.N = static_cast<int>(t.shape[0]);
  w.K = static_cast<int>(t.shape[1]);
  w.w = static_cast<const gpu::bf16*>(upload(ck, name, "BF16"));
  return w;
}

}  // namespace ragon
