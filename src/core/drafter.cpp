#include "core/drafter.hpp"

#include "backend/runtime.hpp"
#include "core/load_profile.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "core/kernels.cuh"
#include "core/safetensors.hpp"

namespace ragon {
namespace {

void check(gpu::Error e, const std::string& what) {
  if (e != gpu::kSuccess) throw std::runtime_error(what + ": " + gpu::error_string(e));
}

}  // namespace

DraftConfig DraftConfig::from_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  nlohmann::json t = nlohmann::json::parse(f);
  DraftConfig c;
  c.hidden = t["hidden_size"];
  c.intermediate = t["intermediate_size"];
  c.layers = t["num_hidden_layers"];
  c.heads = t["num_attention_heads"];
  c.kv_heads = t["num_key_value_heads"];
  c.head_dim = t["head_dim"];
  c.eps = t.value("rms_norm_eps", 1e-6);
  c.rope_theta = t.contains("rope_parameters") ? t["rope_parameters"].value("rope_theta", 1e6) : t.value("rope_theta", 1e6);
  c.sliding_window = t.value("sliding_window", 0);
  const nlohmann::json& d = t["dflash_config"];
  c.trained_block = d.value("block_size", 8);
  c.mask_token = d["mask_token_id"];
  c.conv_taps = d.value("conv_kernel_size", 0);
  c.conv_groups = c.hidden / d.value("conv_group_size", 16);
  c.selector_rank = d.value("selector_rank", 0);
  c.selector_top_k = d.value("selector_top_k", 0);
  c.target_layers = d["target_layer_ids"].get<std::vector<int>>();
  if (c.head_dim != 128 || c.conv_taps != 2 || c.selector_rank != 256 || c.selector_top_k != 16 || c.heads != 4 * c.kv_heads)
    throw std::runtime_error("unsupported drafter shape (expected head dim 128, 2 conv taps, selector rank 256, top-k 16, "
                             "4 query heads per KV head)");
  for (const auto& lt : t["layer_types"])
    if (lt.get<std::string>() != "sliding_attention") throw std::runtime_error("drafter layers must be sliding_attention");
  if (t.value("is_causal", true)) throw std::runtime_error("expected a non-causal (block diffusion) drafter");
  return c;
}

namespace {
// The BF16 matrices that get NVFP4 copies (BACKLOG 33): the fc and every layer's two conv kernel projections.
std::vector<std::string> rounded_names(const DraftConfig& cfg) {
  std::vector<std::string> names = {"fc.weight"};
  for (int i = 0; i < cfg.layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    names.push_back(p + "attention_conv.kernel_projection.weight");
    names.push_back(p + "mlp_conv.kernel_projection.weight");
  }
  return names;
}
}  // namespace

size_t draft_upload_bytes(const std::string& dir, bool nvfp4_copies) {
  const Checkpoint ck(dir);
  std::map<std::string, size_t> copies;  // name -> N * K, the matrix's elements
  if (nvfp4_copies)
    for (const std::string& name : rounded_names(DraftConfig::from_file(dir + "/config.json"))) {
      const TensorView& t = ck.get(name);
      if (t.shape.size() != 2) throw std::runtime_error(name + ": not a matrix");
      copies[name] = size_t(t.shape[0]) * size_t(t.shape[1]);
    }
  size_t n = 0;
  for (const auto& [name, t] : ck.tensors())
    if (name == "fc.weight" || !copies.count(name)) n += Uploader::slice(t.bytes);
  for (const auto& [name, nk] : copies)  // E2M1 values (K / 2 per row), E4M3 scales (K / 16), the scale code table
    n += Uploader::slice(nk / 2) + Uploader::slice(nk / 16) + Uploader::slice(kernels::kScaleCodes);
  return n;
}

DraftRoundings round_drafter(const std::string& dir, bool nvfp4_copies) {
  DraftRoundings out;
  if (!nvfp4_copies) return out;
  const DraftConfig cfg = DraftConfig::from_file(dir + "/config.json");
  const Checkpoint ck(dir);
  const std::vector<std::string> names = rounded_names(cfg);
  std::vector<uint8_t> host;
  for (const std::string& name : names) {
    const TensorView& t = ck.get(name);
    if (t.dtype != "BF16" || t.shape.size() != 2) throw std::runtime_error(name + ": not a BF16 matrix");
    host.resize(t.bytes);
    t.read(0, t.bytes, host.data());  // from the file, as the uploads read (no page of the mapping is touched)
    out[name] = quantize_nvfp4(reinterpret_cast<const gpu::bf16*>(host.data()), static_cast<int>(t.shape[0]),
                               static_cast<int>(t.shape[1]));
  }
  return out;
}

DraftModel::DraftModel(const std::string& dir, bool nvfp4_copies, DraftRoundings rounded, Uploader* shared) {
  cfg_ = DraftConfig::from_file(dir + "/config.json");
  Checkpoint ck(dir);
  std::unique_ptr<Uploader> own;
  if (!shared) {
    own = std::make_unique<Uploader>(allocations_);
    own->expect(draft_upload_bytes(dir, nvfp4_copies));
  }
  Uploader* const up = shared ? shared : own.get();
  auto upload = [&](const std::string& name, const std::string& dtype) -> const void* {
    const TensorView& t = ck.get(name);
    if (t.dtype != dtype) throw std::runtime_error(name + " is " + t.dtype + ", expected " + dtype);
    void* p = up->alloc(t.bytes);
    up->put(p, t);
    loadprof::record(name, p, t.bytes);
    bytes_ += t.bytes;
    return p;
  };
  auto bf = [&](const std::string& name) { return static_cast<const gpu::bf16*>(upload(name, "BF16")); };
  auto bf_w = [&](const std::string& name) {
    Bf16Weight w;
    const TensorView& t = ck.get(name);
    w.N = static_cast<int>(t.shape[0]);
    w.K = static_cast<int>(t.shape[1]);
    w.w = bf(name);
    return w;
  };
  auto fp4 = [&](const std::string& prefix) {
    Fp4Weight w;
    const TensorView& t = ck.get(prefix + ".weight");
    const TensorView& sc = ck.get(prefix + ".weight_scale");
    if (t.dtype != "U8" || sc.dtype != "F8_E4M3") throw std::runtime_error(prefix + ": not NVFP4");
    w.N = static_cast<int>(t.shape[0]);
    w.K = static_cast<int>(t.shape[1] * 2);
    const Fp4Upload u = upload_nvfp4(*up, t, sc, w.N, w.K, &bytes_);
    w.w = u.w, w.table = u.table, w.scales = u.scales;
    const TensorView& s2 = ck.get(prefix + ".weight_scale_2");
    if (s2.dtype != "F32" || s2.bytes != 4) throw std::runtime_error(prefix + ".weight_scale_2 is not an F32 scalar");
    std::memcpy(&w.scale2, s2.data, 4);
    const TensorView& is = ck.get(prefix + ".input_scale");
    if (is.dtype != "F32" || is.bytes != 4) throw std::runtime_error(prefix + ".input_scale is not an F32 scalar");
    std::memcpy(&w.in_scale, is.data, 4);
    return w;
  };
  // BACKLOG 33: a BF16 matrix's NVFP4 copy, rounded here (quantize_nvfp4) and tiled as a checkpoint's NVFP4 is.
  auto fp4_copy = [&](const std::string& name) {
    const TensorView& t = ck.get(name);
    if (t.dtype != "BF16" || t.shape.size() != 2) throw std::runtime_error(name + ": not a BF16 matrix");
    Fp4Weight w;
    w.N = static_cast<int>(t.shape[0]);
    w.K = static_cast<int>(t.shape[1]);
    const auto it = rounded.find(name);
    if (it == rounded.end()) throw std::runtime_error(name + ": no NVFP4 rounding (round_drafter)");
    const Nvfp4Host& q = it->second;
    TensorView v, sc;
    v.dtype = "U8", v.shape = {w.N, w.K / 2}, v.data = q.values.data(), v.bytes = q.values.size();
    sc.dtype = "F8_E4M3", sc.shape = {w.N, w.K / 16}, sc.data = q.scales.data(), sc.bytes = q.scales.size();
    const Fp4Upload u = upload_nvfp4(*up, v, sc, w.N, w.K, &bytes_);
    w.w = u.w, w.table = u.table, w.scales = u.scales;
    w.scale2 = q.scale2;  // in_scale stays 1: the copies only take the rows path
    rel_sq_error_ = std::max(rel_sq_error_, q.rel_sq_error);
    return w;
  };
  // A BF16 matrix's shape only (the NVFP4 copy replaces it): w stays null.
  auto shape_only = [&](const std::string& name) {
    Bf16Weight w;
    const TensorView& t = ck.get(name);
    w.N = static_cast<int>(t.shape[0]);
    w.K = static_cast<int>(t.shape[1]);
    return w;
  };
  fc_ = bf_w("fc.weight");
  if (nvfp4_copies) fc4_ = fp4_copy("fc.weight");
  hidden_norm_ = bf("hidden_norm.weight");
  norm_ = bf("norm.weight");
  sel_proj_ = bf_w("candidate_selector.hidden_projection.weight");
  pred_ = bf("candidate_selector.predecessor_codebook");
  succ_ = bf("candidate_selector.successor_codebook");
  if (fc_.K != cfg_.hidden * static_cast<int>(cfg_.target_layers.size()))
    throw std::runtime_error("drafter fc does not match its target layer count");
  for (int i = 0; i < cfg_.layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    DraftLayer L;
    L.input_norm = bf(p + "input_layernorm.weight");
    L.post_norm = bf(p + "post_attention_layernorm.weight");
    L.q = fp4(p + "self_attn.q_proj");
    L.k = fp4(p + "self_attn.k_proj");
    L.v = fp4(p + "self_attn.v_proj");
    L.o = fp4(p + "self_attn.o_proj");
    L.gate = fp4(p + "mlp.gate_proj");
    L.up = fp4(p + "mlp.up_proj");
    L.down = fp4(p + "mlp.down_proj");
    L.q_norm = bf(p + "self_attn.q_norm.weight");
    L.k_norm = bf(p + "self_attn.k_norm.weight");
    auto kproj = [&](const std::string& name, Bf16Weight& bw, Fp4Weight& w4) {
      if (!nvfp4_copies) {
        bw = bf_w(name);
        return;
      }
      w4 = fp4_copy(name);
      kernels::stream_gemm_split_k(w4.w, w4.N, w4.K);  // it runs alone with 80 tiles (HIP splits its K)
      bw = shape_only(name);
    };
    kproj(p + "attention_conv.kernel_projection.weight", L.attn_kproj, L.attn_kproj4);
    kproj(p + "mlp_conv.kernel_projection.weight", L.mlp_kproj, L.mlp_kproj4);
    L.attn_base = bf(p + "attention_conv.base_kernel");
    L.mlp_base = bf(p + "mlp_conv.base_kernel");
    if (L.attn_kproj.N != 2 * cfg_.conv_taps * cfg_.conv_groups) throw std::runtime_error("drafter conv projection shape");
    layers_.push_back(L);
  }
  up->done();  // waits for the last copies and repacks
  loadprof::print_split("drafter");
}

DraftModel::~DraftModel() {
  for (void* p : allocations_) gpu::device_free(p);
}

}  // namespace ragon
