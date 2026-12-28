// What the GLM-5.3 stage reserves and what it holds, without a checkpoint's tensors (the real config.json, a stage's
// kinds, headers-only checkpoints): the DSA scratch of a stage whose target layers are all KDA but which loads the
// draft layer, an OPEN that fails midway, the load plan's scratch slots, the head's logits, and what each box of the
// pair needs to start.
// Usage: ragon-glm53-admission-tests CONFIG_DIR [plan | free MIB [refuse]] (tests/glm53; plan: only the starts, no GPU
// needed; free: the memory to judge by in place of the reading; refuse: the first OPEN gets no memory). Exit 77, a skip:
// less memory is free than the test takes, and it says both amounts. A failure once it has begun is never a skip.
#include <algorithm>
#include <limits>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>

#include <nlohmann/json.hpp>

#include "advisor/glm53_stage.hpp"
#include "advisor/memory_guard.hpp"
#include "advisor/stage_start.hpp"
#include "backend/runtime.hpp"
#include "core/glm53/kda.cuh"
#include "core/glm53_config.hpp"
#include "core/glm53_model.hpp"
#include "core/glm53_weights.hpp"
#include "core/model.hpp"

using namespace ragon;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

constexpr int kChunk = 8, kContext = 4096;
constexpr size_t kBlock = size_t(4) << 30;  // runtime_term's
bool refuse_open = false;  // the command line's `refuse`

// Layer 44 (KDA, the last target layer) with the draft layer, and DSA layer 3 / KDA layer 44 alone, as stages.
Glm53Stage stage(int a, int b, bool draft) { return {1, a, b, false, b == 45, draft}; }

// A stage whose target layers are all KDA but which holds the draft layer plans and allocates the DSA scratch.
void draft_only_scratch(const Glm53Config& c) {
  const Glm53Stage kda_draft = stage(44, 45, true), kda = stage(44, 45, false), dsa = stage(3, 4, false);
  const size_t dsa_part = Glm53Model::scratch_plan(c, dsa, kChunk, kContext) -
                          Glm53Model::scratch_plan(c, kda, kChunk, kContext);
  const size_t draft_rows = 4 * size_t(kChunk) * c.hidden * 2;  // the draft layer's input [M][2D], residual, output
  check(Glm53Model::scratch_plan(c, kda_draft, kChunk, kContext) ==
            Glm53Model::scratch_plan(c, kda, kChunk, kContext) + dsa_part + draft_rows,
        "scratch_plan of a KDA stage with the draft layer = the KDA stage + the DSA scratch + the draft rows");
  const Glm53Weights w = Glm53Weights::shape_only(c, kda_draft);
  Glm53Model m(w, kChunk, kContext);
  const Glm53Taps t = m.taps();
  check(t.lat != nullptr && t.q_resid != nullptr, "the model of a KDA stage with the draft layer has the DSA scratch");
  check(m.scratch_bytes() == Glm53Model::scratch_plan(c, kda_draft, kChunk, kContext), "scratch == scratch_plan");
}

// The device with a count: the allocation number `fail_at` (0-based) fails as an out-of-memory error.
struct CountingMemory final : Glm53SessionMemory {
  std::map<void*, size_t> live;
  int count = 0, fail_at = -1;
  size_t bytes() const {
    size_t n = 0;
    for (const auto& [p, b] : live) n += b;
    return n;
  }
  gpu::Error alloc(void** p, size_t n) override {
    if (count++ == fail_at) return gpu::kOutOfMemory;
    const gpu::Error e = gpu::device_alloc(p, n);
    if (e == gpu::kSuccess) live[*p] = n;
    return e;
  }
  void free(void* p) override {
    if (live.erase(p)) gpu::device_free(p);
  }
};

// An OPEN that fails at any one of its allocations says that memory ran out and leaves the device as it was, and the
// session open before it works. With the draft layer it holds the replay's rows only on a stage with a reuse store.
void failed_open(const Glm53Config& c, bool reuse) {
  // A DSA layer, a KDA layer, the draft layer: every kind of allocation. The head, as every stage that drafts.
  const Glm53Stage st{1, 3, 5, false, true, true};
  const Glm53Weights w = Glm53Weights::shape_only(c, st);
  Glm53Model m(w, kChunk, kContext, 3, reuse);
  CountingMemory mem;
  m.set_session_memory(&mem);
  if (refuse_open) mem.fail_at = 0;
  check(m.scratch_bytes() == Glm53Model::scratch_plan(c, st, kChunk, kContext, 3) &&
            Glm53Model::scratch_plan(c, st, kChunk, kContext, 3) - Glm53Model::scratch_plan(c, st, kChunk, kContext) ==
                2 * kernels::glm53::kda_step_floats(c.kda_heads) * 4,
        "the stage with the head holds one set of the KDA layer's rollback states, whatever the sessions");
  {
    // A stage without the head: the states are each session's own, in the plan as they are in the session.
    const Glm53Stage front = stage(3, 5, false);
    const Glm53Weights front_w = Glm53Weights::shape_only(c, front);
    Glm53Model front_m(front_w, kChunk, kContext, 3, reuse);
    front_m.set_session_memory(&mem);
    Glm53Session a = front_m.open_session(), b = front_m.open_session();
    check(mem.bytes() == 2 * front_m.session_bytes() &&
              Glm53Model::scratch_plan(c, front, kChunk, kContext, 3) == Glm53Model::scratch_plan(c, front, kChunk, kContext) &&
              front_m.scratch_bytes() == Glm53Model::scratch_plan(c, front, kChunk, kContext, 3),
          "a stage without the head plans the rollback states with its sessions");
    check(a.kda_steps.size() == 1 && b.kda_steps.size() == 1 && a.kda_steps[0] && a.kda_steps[0] != b.kda_steps[0],
          "each session of a stage without the head has its own rollback states");
    front_m.close_session(a), front_m.close_session(b);
    mem.count = 0;
  }
  Glm53Session probe = m.open_session();
  const int n = mem.count;
  check(mem.bytes() == m.session_bytes(), "an OPEN holds session_bytes()");
  check((probe.draft_hidden != nullptr) == reuse && m.keeps_hidden() == reuse,
        std::string("the replay's rows are ") + (reuse ? "kept with" : "not there without") + " a reuse store");
  check(Glm53Model::session_plan(c, st, kContext, 3, reuse) ==
            Glm53Model::session_plan(c, st, kContext, 3) + (reuse ? size_t(c.index_kpool) * c.hidden * 2 : 0),
        "a reuse store adds exactly the replay's rows to a session");
  m.close_session(probe);
  check(mem.bytes() == 0, "close_session frees everything");
  Glm53Session first = m.open_session();
  const size_t base = mem.bytes();
  const std::string no_memory = std::string(": ") + gpu::error_string(gpu::kOutOfMemory);
  for (int i = 0; i < n; ++i) {
    mem.count = 0, mem.fail_at = i;
    std::string why = "no error";
    try {
      m.open_session();
    } catch (const std::bad_alloc& e) {
      why = e.what();
    }
    mem.fail_at = -1;
    check(why.rfind("glm53 model: session ", 0) == 0 && why.find(no_memory) != std::string::npos,
          "the OPEN says that memory ran out when its allocation " + std::to_string(i) + " fails (" + why + ")");
    check(mem.bytes() == base,
          "device bytes outstanding after a failure at allocation " + std::to_string(i) + " of " + std::to_string(n) +
              " == before it (" + std::to_string(mem.bytes()) + " v " + std::to_string(base) + ")");
  }
  // A session given to the next conversation: the same memory, every byte zero, at position 0.
  const int allocated = mem.count;
  const float* state = first.kda_state[0];
  check(gpu::memset_sync(first.kda_state[0], 0x3f, 64) == gpu::kSuccess &&
            gpu::memset_sync(first.dsa[1].tail, 0x3f, 64) == gpu::kSuccess,
        "the first session still works");
  first.pos = first.draft_pos = first.draft_done = 9, first.run_start = 5, first.run_rows = 4, first.draft_mark_pos = 8;
  m.reset_session(first);
  unsigned char left[128] = {1};
  check(gpu::memcpy_sync(left, first.kda_state[0], 64, gpu::kD2H) == gpu::kSuccess &&
            gpu::memcpy_sync(left + 64, first.dsa[1].tail, 64, gpu::kD2H) == gpu::kSuccess,
        "the reset session is read");
  check(std::count(left, left + 128, 0) == 128 && first.kda_state[0] == state && mem.count == allocated &&
            mem.bytes() == base && first.pos == 0 && first.run_start == -1 && first.run_rows == 0 &&
            first.draft_pos == 0 && first.draft_mark_pos == -1 && first.draft_done == 0,
        "reset_session leaves a new session in the memory it had");
  m.close_session(first);
  check(mem.bytes() == 0, "closing the first session leaves nothing");
}

// A checkpoint of headers only (a sparse file: the plan reads shapes and dtypes, never the bytes) holding what stage
// {44..44, head, draft} loads: layer 44 (KDA + MoE, NVFP4 experts), the head, the embedding and the draft layer
// (DSA + MoE, BF16 experts), and layer 42 (as 44) for a middle stage, at the sizes of `c`; into `dir`, which exists and
// is empty. `c` is config_dir's, but for the KDA heads.
std::string write_headers(const Glm53Config& c, const std::string& config_dir, const std::string& dir) {
  namespace fs = std::filesystem;
  nlohmann::json hdr, index;
  size_t off = 0;
  auto add = [&](const std::string& name, const char* dt, std::vector<int64_t> shape) {
    size_t n = std::string(dt) == "BF16" ? 2 : std::string(dt) == "F32" ? 4 : 1;
    for (int64_t d : shape) n *= size_t(d);
    hdr[name] = {{"dtype", dt}, {"shape", shape}, {"data_offsets", {off, off + n}}};
    index["weight_map"][name] = "shard.safetensors";
    off += n;
  };
  const std::string P = "model.language_model.";
  const int64_t D = c.hidden, V = c.vocab, E = c.experts, I = c.moe_intermediate, KD = c.kda_heads * c.kda_head_dim,
                R = c.kda_head_dim, QH = c.heads * c.qk_nope_dim, OH = c.heads * c.v_head_dim, QR = c.q_lora_rank,
                KR = c.kv_lora_rank, IX = c.index_heads * c.index_head_dim, ID = c.index_head_dim;
  add(P + "embed_tokens.weight", "BF16", {V, D});
  add(P + "norm.weight", "BF16", {D});
  add("lm_head.weight", "BF16", {V, D});
  auto layer = [&](int i, bool draft) {
    const std::string p = P + "layers." + std::to_string(i) + ".";
    if (!draft) {
      for (const char* w : {"attn", "ffn"}) {
        add(p + "hc_" + w + "_fn", "BF16", {24, 4 * D});
        add(p + "hc_" + w + "_base", "F32", {24});
        add(p + "hc_" + w + "_scale", "F32", {3});
      }
    }
    add(p + "input_layernorm.weight", "BF16", {D});
    add(p + "post_attention_layernorm.weight", "BF16", {D});
    const std::string a = p + "self_attn.";
    if (!draft) {
      for (const char* n : {"q", "k", "v"}) {
        add(a + n + "_proj.weight", "BF16", {KD, D});
        add(a + n + "_conv1d.weight", "F32", {KD, 1, c.conv_kernel});
      }
      for (const char* n : {"f", "g"}) {
        add(a + n + "_a_proj.weight", "BF16", {R, D});
        add(a + n + "_b_proj.weight", "BF16", {KD, R});
      }
      add(a + "b_proj.weight", "BF16", {c.kda_heads, D});
      add(a + "dt_bias", "F32", {KD});
      add(a + "A_log", "F32", {c.kda_heads});
      add(a + "o_norm.weight", "BF16", {R});
      add(a + "o_proj.weight", "BF16", {D, KD});
    } else {
      add(a + "q_a_proj.weight", "BF16", {QR, D});
      add(a + "q_a_layernorm.weight", "BF16", {QR});
      add(a + "q_b_proj.weight", "BF16", {QH, QR});
      add(a + "kv_a_proj_with_mqa.weight", "BF16", {KR, D});
      add(a + "kv_a_layernorm.weight", "BF16", {KR});
      add(a + "kv_b_proj.weight", "BF16", {QH + OH, KR});
      add(a + "o_proj.weight", "BF16", {D, OH});
      const std::string x = a + "indexer.";
      add(x + "wq_b.weight", "BF16", {IX, QR});
      add(x + "wk.weight", "BF16", {ID, D});
      add(x + "k_norm.weight", "BF16", {ID});
      add(x + "k_norm.bias", "BF16", {ID});
      add(x + "index_kpool_compress_gate", "BF16", {ID, D});
      add(x + "index_kpool_compress_ape", "BF16", {c.index_kpool, ID});
      add(x + "weights_proj.weight", "BF16", {c.index_heads, D});
    }
    const std::string m = p + "mlp.";
    add(m + "gate.weight", "BF16", {E, D});
    add(m + "gate.e_score_correction_bias", "F32", {E});
    for (int e = 0; e < E; ++e) {
      for (const char* n : {"gate_proj", "up_proj", "down_proj"}) {
        const std::string x = m + "experts." + std::to_string(e) + "." + n;
        const bool down = std::string(n) == "down_proj";
        const int64_t N = down ? D : I, K = down ? I : D;
        if (draft) {
          add(x + ".weight", "BF16", {N, K});
        } else {
          add(x + ".weight", "U8", {N, K / 2});
          add(x + ".weight_scale", "F8_E4M3", {N, K / 16});
          add(x + ".weight_scale_2", "F32", {});
          add(x + ".input_scale", "F32", {});
        }
      }
    }
    const int64_t SI = I * c.shared_experts;
    add(m + "shared_experts.gate_proj.weight", "BF16", {SI, D});
    add(m + "shared_experts.up_proj.weight", "BF16", {SI, D});
    add(m + "shared_experts.down_proj.weight", "BF16", {D, SI});
  };
  layer(c.layers - 3, false);
  layer(c.layers - 1, false);
  const std::string d = P + "layers." + std::to_string(c.layers) + ".";
  add(d + "eh_proj.weight", "BF16", {D, 2 * D});
  add(d + "enorm.weight", "BF16", {D});
  add(d + "hnorm.weight", "BF16", {D});
  add(d + "shared_head.norm.weight", "BF16", {D});
  layer(c.layers, true);
  const std::string h = hdr.dump();
  {
    std::ofstream f(dir + "/shard.safetensors", std::ios::binary);
    const uint64_t n = h.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(h.data(), std::streamsize(h.size()));
  }
  fs::resize_file(dir + "/shard.safetensors", 8 + h.size() + off);
  std::ofstream(dir + "/model.safetensors.index.json") << index.dump();
  nlohmann::json config = nlohmann::json::parse(std::ifstream(config_dir + "/config.json"));
  config["text_config"]["linear_num_heads"] = c.kda_heads;
  std::ofstream(dir + "/config.json") << config.dump();
  return dir;
}

// A directory of this run's own under the temporary directory (mkdtemp: created exclusively, so two runs never share
// one), removed with everything in it when this goes out of scope, also by an exception; nothing else is touched.
struct OwnDir {
  std::string path;
  OwnDir() {
    std::string t = (std::filesystem::temp_directory_path() / "glm53_admission_XXXXXX").string();
    if (!mkdtemp(t.data())) throw std::runtime_error("mkdtemp " + t + " failed");
    path = t;
  }
  ~OwnDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
  OwnDir(const OwnDir&) = delete;
  OwnDir& operator=(const OwnDir&) = delete;
};

// The load plan counts the three scratch slots the BF16 expert conversion uses, and the stage's plan counts the head's
// logits on the device and on the host.
void admission_plan(const Glm53Config& c, const std::string& config_dir) {
  namespace fs = std::filesystem;
  std::string used;
  {
    const OwnDir own;
    used = own.path;
    const std::string dir = write_headers(c, config_dir, own.path);
    const Glm53Stage st = stage(44, 45, true);
    for (Glm53WeightFormat f : {Glm53WeightFormat::kBf16, Glm53WeightFormat::kW8}) {
      const std::string form = glm53_weight_format_name(f);
      const Glm53LoadPlan lp = Glm53Weights::plan(dir, c, st, f);
      // Slots 0 and 1 hold the largest projection (16 MiB) up to their 64 MiB floor, in w8 slot 0 the head's BF16
      // bytes; slot 2 is the amax's 4,096 bytes.
      const size_t slot0 = f == Glm53WeightFormat::kW8 ? size_t(c.vocab) * c.hidden * 2 : size_t(64) << 20;
      check(lp.transient == Uploader::staging_bytes() + slot0 + (size_t(64) << 20) + 4096,
            form + ": the load plan's transient bytes = staging + slots 0, 1 and 2 (" + std::to_string(lp.transient) +
                ")");
      const int K = 3, sessions = 0;
      const size_t held = advisor::Glm53StageModel::plan_bytes(dir, 44, 44, kChunk, kContext, sessions, f, -1, {}, K);
      const size_t rest = lp.held + lp.transient + Glm53Model::scratch_plan(c, st, kChunk, kContext, K + 1) +
                          size_t(kChunk) * (c.hc_mult * c.hidden * 2 + 4) +
                          size_t(kChunk) * c.hidden * 2;  // rows, hidden
      const size_t logits = size_t(K + 1) * c.vocab * 4;
      check(held == rest + 2 * logits, form + ": plan_bytes counts the logits twice, device and host: " +
                                           std::to_string(held - rest) + " v " + std::to_string(2 * logits));
    }
  }
  check(!fs::exists(used), "the test's own checkpoint directory is gone after the test (" + used + ")");
}

// A middle stage's plan, in both forms: its weights in that form, its load's scratch, its sessions and no logits. The
// KDA heads are doubled, so its largest matrix (128 MiB) is past slot 0's 64 MiB: only w8 passes it through the slot.
void middle_plan(Glm53Config c, const std::string& config_dir) {
  c.kda_heads *= 2;
  const OwnDir own;
  const std::string dir = write_headers(c, config_dir, own.path);
  const int L = c.layers - 3, sessions = 2;
  const Glm53Stage st{1, L, L + 1, false, false, false};
  size_t planned[2] = {};
  for (Glm53WeightFormat f : {Glm53WeightFormat::kBf16, Glm53WeightFormat::kW8}) {
    const bool w8 = f == Glm53WeightFormat::kW8;
    const std::string form = std::string("a middle stage, ") + glm53_weight_format_name(f);
    const Glm53LoadPlan lp = Glm53Weights::plan(dir, c, st, f);
    const size_t matrix = size_t(c.kda_heads) * c.kda_head_dim * c.hidden * 2, slot = size_t(64) << 20;
    check(matrix == 2 * slot && lp.transient == Uploader::staging_bytes() + (w8 ? matrix : slot) + slot,
          form + ": the scratch of its load (" + std::to_string(lp.transient) + ")");
    planned[w8] = advisor::Glm53StageModel::plan_bytes(dir, L, L, kChunk, kContext, sessions, f, 1);
    const size_t want = lp.held + lp.transient + Glm53Model::scratch_plan(c, st, kChunk, kContext) +
                        sessions * Glm53Model::session_plan(c, st, kContext, 0) +
                        size_t(kChunk) * (c.hc_mult * c.hidden * 2 + 4);
    check(planned[w8] == want, form + ": plan_bytes is this form's (" + std::to_string(planned[w8]) + " v " +
                                   std::to_string(want) + ")");
  }
  // Four matrices of 128 MiB alone are 256 MiB smaller in w8; the slot they pass through takes 64 MiB of that.
  check(planned[0] > planned[1] + (size_t(192) << 20), "a middle stage plans less in w8");
}

// admission_plan touches nothing of the directory it runs in: run from a working directory of this run's own that
// holds a glm53_admission_ckpt directory (the name the test once wrote to), that directory is left as it was.
void leaves_working_directory(const Glm53Config& c, const std::string& config_dir) {
  namespace fs = std::filesystem;
  const fs::path back = fs::current_path();
  const OwnDir work;
  const fs::path other = fs::path(work.path) / "glm53_admission_ckpt";
  fs::create_directories(other);
  std::ofstream(other / "keep") << "not the test's";
  fs::current_path(work.path);
  try {
    admission_plan(c, config_dir);
  } catch (...) {
    fs::current_path(back);
    throw;
  }
  fs::current_path(back);
  check(fs::exists(other / "keep"), "a glm53_admission_ckpt directory in the working directory is left as it was");
}

// A headers-only checkpoint of the real model's layers [first, last] (45 is the draft layer) and what is no layer's, from
// the pinned manifest's names, types and shapes.
void write_real_headers(const std::string& config_dir, const std::string& dir, int first, int last) {
  namespace fs = std::filesystem;
  const nlohmann::json manifest = nlohmann::json::parse(std::ifstream(config_dir + "/manifest.json"));
  std::string h = "{";
  size_t off = 0;
  const auto put = [](std::string s, const std::string& what, const std::string& with) {
    const size_t at = s.find(what);
    return at == std::string::npos ? s : s.replace(at, what.size(), with);
  };
  for (const auto& row : manifest.at("patterns")) {
    const std::string pattern = row.at("pattern");
    if (pattern.rfind("model.visual.", 0) == 0) continue;
    const size_t count = row.at("count"), bytes = row.at("bytes").get<size_t>() / count;
    std::vector<int> layers = row.at("layers").get<std::vector<int>>();
    const size_t each = pattern.find(".E.") == std::string::npos ? 1 : count / layers.size();
    if (pattern.find(".L.") == std::string::npos) layers = {-1};
    for (const int layer : layers) {
      if (layer >= 0 && (layer < first || layer > last)) continue;
      const std::string name = put(pattern, ".L.", "." + std::to_string(layer) + ".");
      for (size_t e = 0; e < each; ++e) {
        h += (off ? ",\"" : "\"") + put(name, ".E.", "." + std::to_string(e) + ".") + "\":{\"dtype\":" +
             row.at("dtype").dump() + ",\"shape\":" + row.at("shape").dump() + ",\"data_offsets\":[" +
             std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += bytes;
      }
    }
  }
  h += "}";
  {
    std::ofstream f(dir + "/model.safetensors", std::ios::binary);
    const uint64_t n = h.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(h.data(), std::streamsize(h.size()));
  }
  fs::resize_file(dir + "/model.safetensors", 8 + h.size() + off);
  fs::copy_file(config_dir + "/config.json", dir + "/config.json");
}

// A box of the pair starts with its plan, its reuse store and the reserve available, and not with 1 MiB less. The plan is
// the tool's own (StageStart, which the tool fills from its options and starts from) on the pinned model's tensors: 0-23
// and 24-44, chunks of 2,048, plain or three drafts a step, 1,008 and 1,214 MiB for the lists per CPU; the table of docs/glm53-advisor-seq.md section 6. The bytes stand
// beside them because a start counts whole MiB, and a term smaller than the last one's rest does not move it.
void starts(const std::string& config_dir) {
  const OwnDir zero, one;
  write_real_headers(config_dir, zero.path, 0, 23);
  write_real_headers(config_dir, one.path, 24, 45);
  constexpr auto kBf16 = Glm53WeightFormat::kBf16, kW8 = Glm53WeightFormat::kW8;
  const struct {
    const char* what;
    int stage;
    Glm53WeightFormat form;
    int context, draft;
    size_t store_mb;
    long starts_mb;
    size_t plan;
    bool split = false;  // one conversation on every box
    int conversations = 1;
  } rows[] = {{"box 0, bf16, no drafts", 0, kBf16, 65536, 0, 0, 104782, 99134355720},
              {"box 0, bf16, drafts", 0, kBf16, 65536, 3, 0, 105016, 99379165560},
              {"box 0, bf16, drafts and a store", 0, kBf16, 65536, 3, 1040, 106066, 100480334200},
              {"box 1, bf16, no drafts", 1, kBf16, 65536, 0, 0, 105130, 99499057338},
              {"box 1, bf16, drafts", 1, kBf16, 65536, 3, 0, 111201, 105864356168},
              {"box 1, bf16, drafts and a store", 1, kBf16, 65536, 3, 704, 110949, 105600703746},
              {"box 0, w8, no drafts", 0, kW8, 65536, 0, 0, 101677, 95877888528},
              {"box 0, w8, drafts", 0, kW8, 65536, 3, 0, 101910, 96122698368},
              {"box 0, w8, drafts and a store", 0, kW8, 65536, 3, 1040, 102960, 97223867008},
              {"box 1, w8, no drafts", 1, kW8, 65536, 0, 0, 102412, 96648368970},
              {"box 1, w8, drafts", 1, kW8, 65536, 3, 0, 108337, 102861231384},
              {"box 1, w8, drafts and a store", 1, kW8, 65536, 3, 704, 108085, 102597578962},
              // A store without drafts keeps the four conversations, and a split holds one.
              {"box 1, bf16, a store", 1, kBf16, 65536, 0, 704, 105841, 100244463802},
              {"box 1, w8, a store", 1, kW8, 65536, 0, 704, 103122, 97393775434},
              {"box 1, bf16, one conversation", 1, kBf16, 65536, 0, 0, 103893, 98201443430, true},
              {"box 1, w8, one conversation", 1, kW8, 65536, 0, 0, 101174, 95350755062, true},
              {"box 1, bf16, one conversation and a store", 1, kBf16, 65536, 0, 704, 104604, 98946849894, true},
              // Drafts alone: four conversations and no replay rows, which are 128 KiB more. Here that is 1 MiB of start.
              {"box 1, bf16, drafts, 65,576 tokens", 1, kBf16, 65576, 3, 0, 111202, 105865493568},
              // Several questions at once, with drafts and a store: a conversation each on box 0; on box 1 the two it holds
              // by itself, and four when it is told so.
              {"box 0, bf16, two questions", 0, kBf16, 65536, 3, 1040, 106789, 101238749930, false, 2},
              {"box 1, bf16, two questions", 1, kBf16, 65536, 3, 704, 110949, 105600703746, false, 2},
              {"box 0, bf16, four questions", 0, kBf16, 65536, 3, 1040, 108236, 102755581400, false, 4},
              {"box 1, bf16, four questions", 1, kBf16, 65536, 3, 704, 111912, 106609894984, false, 4},
              {"box 0, w8, two questions", 0, kW8, 65536, 3, 1040, 103684, 97982282738, false, 2},
              {"box 0, w8, four questions", 0, kW8, 65536, 3, 1040, 105130, 99499114208, false, 4},
              {"box 1, w8, four questions", 1, kW8, 65536, 3, 704, 109048, 103606770200, false, 4}};
  for (const auto& r : rows) {
    advisor::StageStart s;
    s.dir = r.stage ? one.path : zero.path;
    s.stage = r.stage;
    s.first = r.stage ? 24 : 0, s.last = r.stage ? 44 : 23;
    s.max_context = r.context;
    s.weights = r.form;
    s.draft = r.draft;
    s.reuse_bytes = r.store_mb << 20;
    s.split = r.split;
    s.conversations = r.conversations;
    const size_t plan = s.plan();
    const std::string less = advisor::refuse_load(r.starts_mb - 1, plan);
    check(advisor::refuse_load(r.starts_mb, plan).empty() && less.find("short by 1 MiB") != std::string::npos,
          std::string(r.what) + " starts with " + std::to_string(r.starts_mb) + " MiB available and not with 1 less; it plans " +
              std::to_string(plan) + " bytes for " + std::to_string(s.sessions()) + " conversations: " + less);
    // The largest whole MiB of store that fits beside the plan without the runtime's part: adding that part wraps.
    advisor::StageStart most = s;
    most.reuse_bytes = 0;
    most.reuse_bytes = (std::numeric_limits<size_t>::max() - most.plan() - (size_t(1) << 20)) >> 20 << 20;
    bool over = false;
    try {
      std::printf("%s, %zu MiB of store: %zu bytes\n", r.what, most.reuse_bytes >> 20, most.plan());
    } catch (const std::overflow_error&) {
      over = true;
    }
    check(over, std::string(r.what) + ": a store that leaves no room for the runtime's memory in a size_t is refused");
    check(plan == r.plan, std::string(r.what) + " plans " + std::to_string(r.plan) + " bytes, not " + std::to_string(plan));
    std::printf("%s: %zu bytes, %d conversations, starts with %zu MiB\n", r.what, plan, s.sessions(),
                ((plan - 1) >> 20) + 1 + size_t(advisor::kStartReserveMb));
  }
}

long meminfo_kb(const std::string& name) {
  std::ifstream f("/proc/meminfo");
  std::string key, rest;
  for (long kb; f >> key >> kb; std::getline(f, rest))
    if (key == name + ":") return kb;
  return -1;
}

// What the driver keeps of its own for a block is what a start plans for it, on a GPU whose memory is the host's:
// VmallocUsed before and after 4 GiB. The least of three, because other processes share the counter.
void runtime_term() {
  size_t free = 0, total = 0;
  const char* why = nullptr;
  if (gpu::own_memory(&free, &total, &why) == gpu::kSuccess && total) return;
  const size_t block = kBlock, none = advisor::Glm53StageModel::runtime_bytes(0);
  const long planned = long((advisor::Glm53StageModel::runtime_bytes(block) - none) >> 20);
  void* first = nullptr;  // the context's own allocations come with it
  check(gpu::device_alloc(&first, 4096) == gpu::kSuccess, "a first allocation");
  long least = 1 << 20;
  for (int i = 0; i < 3; ++i) {
    const long before = meminfo_kb("VmallocUsed");
    void* p = nullptr;
    check(gpu::device_alloc(&p, block) == gpu::kSuccess, "a block of 4 GiB");
    least = std::min(least, (meminfo_kb("VmallocUsed") - before) / 1024);
    gpu::device_free(p);
  }
  gpu::device_free(first);
  check(least <= planned && least >= planned / 4, "the driver keeps " + std::to_string(least) +
                                                      " MiB for a block of 4 GiB, planned " + std::to_string(planned));
}

// The most the test holds at once, in MiB: the block above, or the two stages of failed_open with two sessions.
long needed_mb(const Glm53Config& c) {
  const Glm53Stage head{1, 3, 5, false, true, true}, front = stage(3, 5, false);
  const size_t stages = Glm53Model::scratch_plan(c, head, kChunk, kContext, 3) +
                        Glm53Model::scratch_plan(c, front, kChunk, kContext, 3) +
                        2 * std::max(Glm53Model::session_plan(c, head, kContext, 3, true),
                                     Glm53Model::session_plan(c, front, kContext, 3, true));
  const size_t most = std::max(kBlock, stages);
  return long((most + advisor::Glm53StageModel::runtime_bytes(most)) >> 20) + 1;
}

// The GPU's free memory in MiB: its own, or the host's where it has none. -1: not read, and the test then runs.
long free_mb() {
  size_t free = 0, total = 0;
  const char* why = nullptr;
  if (gpu::own_memory(&free, &total, &why) == gpu::kSuccess && total) return long(free >> 20);
  const long kb = meminfo_kb("MemAvailable");
  return kb < 0 ? -1 : kb / 1024;
}

}  // namespace

int main(int argc, char** argv) {
  const bool plan_only = argc == 3 && std::string(argv[2]) == "plan";
  const bool stand_in = argc >= 4 && std::string(argv[2]) == "free";
  refuse_open = stand_in && argc == 5 && std::string(argv[4]) == "refuse";
  if (argc != 2 && !plan_only && !(stand_in && (argc == 4 || refuse_open)))
    return std::printf("usage: %s CONFIG_DIR [plan | free MIB [refuse]]\n", argv[0]), 2;
  // A throw is caught here, so the directories the test made are removed on the way out (no unwinding past main).
  try {
    const std::string config_dir = std::filesystem::absolute(argv[1]).string();
    const Glm53Config c = Glm53Config::from_file(config_dir + "/config.json");
    if (plan_only) {
      starts(config_dir);
    } else {
      const long need = needed_mb(c), free = stand_in ? std::stol(argv[3]) : free_mb();
      if (free >= 0 && free < need) {
        std::printf("skipped: the test needs %ld MiB of free GPU memory and %ld MiB is free\n", need, free);
        return 77;
      }
      runtime_term();
      draft_only_scratch(c);
      for (const bool reuse : {false, true}) failed_open(c, reuse);
      leaves_working_directory(c, config_dir);
      middle_plan(c, config_dir);
    }
  } catch (const std::exception& e) {
    std::printf("FAILED: %s\n", e.what());
    return 1;
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
