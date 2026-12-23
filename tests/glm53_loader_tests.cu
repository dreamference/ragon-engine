// The stage loader (Glm53Weights) on tiny_ckpt.py's checkpoints, both ways of holding the BF16 matrices. Good: every
// matrix equals w8_pack.py's bytes and scales at 8 bits, or the checkpoint's own bytes in BF16. Damaged: a NaN or an
// infinity anywhere in a matrix is refused at 8 bits and named (BF16 stores what the file holds); a payload shorter
// than its shape and an expert's scalar of another shape or another value than its set's are refused in both forms, by
// the plan and by the load. A good load after a refusal still works. The first, middle and last stage of three load
// the same way, each taking what its plan says and no more. On Linux a load leaves none of the checkpoint in the file cache.
// Usage: CHECKPOINTS_DIR [plan]; `plan` runs what the plan decides only and needs no GPU.
#include "glm53/check.hpp"

#include <algorithm>
#include <fstream>
#include <functional>
#include <map>

#include "core/glm53/w2.hpp"
#include "core/glm53_config.hpp"
#include "core/glm53_weights.hpp"
#include "core/model.hpp"
#include "core/safetensors.hpp"
#include "file_cache.hpp"

using namespace ragon;
using namespace ragon::test;

#ifdef RAGON_COUNT_DEVICE_MEMORY  // the linker sends every cudaMalloc and cudaFree of this program here
namespace {
std::map<void*, size_t> live;
size_t live_bytes = 0, peak_bytes = 0;
std::function<void(size_t)> before_alloc;  // called with each allocation's size before it is made
}  // namespace
extern "C" {
cudaError_t __real_cudaMalloc(void** p, size_t n);
cudaError_t __real_cudaFree(void* p);
cudaError_t __wrap_cudaMalloc(void** p, size_t n) {
  if (before_alloc) before_alloc(n);
  const cudaError_t e = __real_cudaMalloc(p, n);
  if (e == cudaSuccess) live[*p] = n, live_bytes += n, peak_bytes = std::max(peak_bytes, live_bytes);
  return e;
}
cudaError_t __wrap_cudaFree(void* p) {
  if (const auto it = live.find(p); it != live.end()) live_bytes -= it->second, live.erase(it);
  return __real_cudaFree(p);
}
}
#endif

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  failures += !ok;
}

std::string error_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

const std::string kModel = "model.language_model.";

// Every matrix of the stage under the checkpoint's name(s) for it, in row order.
struct Named {
  std::vector<std::string> names;
  const Glm53Matrix* m;
};
std::vector<Named> matrices(const Glm53Weights& w) {
  std::vector<Named> v;
  if (w.stage().embed) v.push_back({{kModel + "embed_tokens.weight"}, &w.embed()});
  if (w.stage().head) v.push_back({{"lm_head.weight"}, &w.lm_head()});
  for (const Glm53Layer& l : w.layers()) {
    const std::string p = kModel + "layers." + std::to_string(l.index) + ".", a = p + "self_attn.", x = a + "indexer.";
    auto add = [&](const std::string& name, const Glm53Matrix& m) { v.push_back({{name}, &m}); };
    add(p + "hc_attn_fn", l.attn_hc.fn);
    add(p + "hc_ffn_fn", l.ffn_hc.fn);
    if (l.mixer == Glm53Mixer::kKda) {
      const Glm53Kda& k = l.kda;
      add(a + "q_proj.weight", k.q), add(a + "k_proj.weight", k.k), add(a + "v_proj.weight", k.v);
      add(a + "f_a_proj.weight", k.f_a), add(a + "f_b_proj.weight", k.f_b);
      add(a + "g_a_proj.weight", k.g_a), add(a + "g_b_proj.weight", k.g_b);
      add(a + "b_proj.weight", k.b), add(a + "o_proj.weight", k.o);
    } else {
      const Glm53Dsa& s = l.dsa;
      add(a + "q_a_proj.weight", s.q_a), add(a + "q_b_proj.weight", s.q_b);
      add(a + "kv_a_proj_with_mqa.weight", s.kv_a), add(a + "kv_b_proj.weight", s.kv_b), add(a + "o_proj.weight", s.o);
      add(x + "wq_b.weight", s.wq_b), add(x + "wk.weight", s.wk), add(x + "weights_proj.weight", s.weights_proj);
      add(x + "index_kpool_compress_gate", s.compress_gate), add(x + "index_kpool_compress_ape", s.ape);
    }
    if (l.mlp == Glm53Mlp::kMoe) {
      const std::string sh = p + "mlp.shared_experts.";
      add(p + "mlp.gate.weight", l.moe.gate), add(sh + "down_proj.weight", l.moe.shared_down);
      v.push_back({{sh + "gate_proj.weight", sh + "up_proj.weight"}, &l.moe.shared_gu});
    }
  }
  return v;
}

// The reference's matrices that belong to the stage, by the checkpoint's names.
std::vector<std::string> names_of(const G53& packed, const Glm53Stage& st) {
  std::vector<std::string> v;
  for (const auto& [key, a] : packed) {
    if (key.size() < 2 || key.substr(key.size() - 2) != ".q") continue;
    const std::string name = key.substr(0, key.size() - 2), layer = kModel + "layers.";
    const bool in = name == "lm_head.weight" ? st.head
                    : name.rfind(layer, 0) != 0 ? st.embed
                                                : std::stoi(name.substr(layer.size())) >= st.layer_begin &&
                                                      std::stoi(name.substr(layer.size())) < st.layer_end;
    if (in) v.push_back(name);
  }
  std::sort(v.begin(), v.end());
  return v;
}

// The stage's matrices, each held in `form`, against the reference's (kW8) or the file's (kBf16); names the first that
// is not. `want`: the names the stage has, sorted; a stage of the same shapes from other layers is not it.
std::string differs(const std::vector<Named>& all, Glm53WeightFormat form, const Checkpoint& ck, const G53& packed,
                    const std::vector<std::string>& want) {
  std::vector<std::string> seen;
  for (const Named& n : all) {
    if (std::holds_alternative<W8>(*n.m) != (form == Glm53WeightFormat::kW8))
      return n.names[0] + " is not held as " + glm53_weight_format_name(form);
    int64_t row = 0;
    for (const std::string& name : n.names) {
      const TensorView& t = ck.get(name);
      const int64_t rows = t.shape[0], K = t.shape[1];
      if (const W8* m = std::get_if<W8>(n.m)) {
        const G53Array &q = packed.at(name + ".q"), &s = packed.at(name + ".s");
        const auto gq = download(m->q + row * K, size_t(rows * K));
        const auto gs = download(m->s + row, size_t(rows));
        if (std::memcmp(gq.data(), q.raw.data(), q.raw.size()) || std::memcmp(gs.data(), s.raw.data(), s.raw.size()))
          return name;
      } else {
        const auto got = download(std::get<const gpu::bf16*>(*n.m) + row * K, size_t(rows * K));
        if (std::memcmp(got.data(), t.data, t.bytes)) return name;
      }
      row += rows;
      seen.push_back(name);
    }
  }
  std::sort(seen.begin(), seen.end());
  for (const std::string& name : want)
    if (!std::binary_search(seen.begin(), seen.end(), name)) return name + " is not in the stage";
  return seen == want ? "" : "the stage holds matrices of other layers too";
}

// Three stages of one checkpoint, each in both forms. The plan: the forms differ by exactly the stage's own matrices,
// the three stages hold what one stage of all layers holds, and the scratch is the two slots every layer's experts use
// (these matrices fit in slot 0's 64 MiB). The load: the stage's own matrices and no others, right to the byte, and
// at no moment more device memory than the plan's.
void three_stages(const std::string& dir, const Glm53Config& cfg, const G53& packed, bool plan_only) {
  const Checkpoint ck(dir);
  const auto stages = glm53_stages(cfg.layers, {2, 4});
  Glm53Stage whole;
  whole.layer_end = cfg.layers;
  whole.embed = whole.head = true;
  std::map<Glm53WeightFormat, size_t> sum;
  for (const Glm53Stage& st : stages) {
    const std::string label = "stage " + std::to_string(st.index) + " of 3";
    const std::vector<std::string> names = names_of(packed, st);
    int64_t saved = 0;  // below 0 where the scales' own slices outweigh these small matrices
    for (const std::string& name : names) {
      size_t q = packed.at(name + ".q").raw.size(), s = packed.at(name + ".s").raw.size();
      if (name.find("shared_experts.up_proj") != std::string::npos) continue;  // one slice with the gate's
      if (name.find("shared_experts.gate_proj") != std::string::npos) q *= 2, s *= 2;
      saved += int64_t(Uploader::slice(2 * q)) - int64_t(Uploader::slice(q) + Uploader::slice(s));
    }
    std::map<Glm53WeightFormat, Glm53LoadPlan> plans;
    for (Glm53WeightFormat f : {Glm53WeightFormat::kBf16, Glm53WeightFormat::kW8}) {
      const Glm53LoadPlan lp = plans[f] = Glm53Weights::plan(dir, cfg, st, f);
      const std::string form = label + ", " + glm53_weight_format_name(f);
      sum[f] += lp.held;
      expect(lp.transient == Uploader::staging_bytes() + 2 * (size_t(64) << 20), form + ": the plan's scratch");
      if (plan_only) continue;
      std::string bad;
#ifdef RAGON_COUNT_DEVICE_MEMORY
      const size_t before = peak_bytes = live_bytes;
#endif
      const std::string e = error_of([&] {
        const Glm53Weights w(dir, cfg, st, f);
#ifdef RAGON_COUNT_DEVICE_MEMORY
        const size_t most = lp.held + lp.transient - Uploader::staging_bytes();  // the ring is host memory
        const size_t peak = peak_bytes - before;
        expect(peak == most, form + ": the load's peak is the plan's (" + std::to_string(peak) + " v " +
                                 std::to_string(most) + ")");
        expect(live_bytes - before == lp.held, form + ": the loaded stage holds the plan's weights only");
#endif
        const auto& layers = w.layers();
        bool in_order = int(layers.size()) == st.layer_end - st.layer_begin;
        for (int i = 0; in_order && i < int(layers.size()); ++i) in_order = layers[i].index == st.layer_begin + i;
        expect(in_order, form + ": layers " + std::to_string(st.layer_begin) + " to " +
                             std::to_string(st.layer_end - 1) + ", in order");
        bad = differs(matrices(w), f, ck, packed, names);
      });
      expect(e.empty() && bad.empty() && !names.empty(), form + ": its " + std::to_string(names.size()) +
                                                             " matrices' bytes " + e + bad);
    }
    const int64_t less = int64_t(plans[Glm53WeightFormat::kBf16].held) - int64_t(plans[Glm53WeightFormat::kW8].held);
    expect(less == saved && saved, label + ": the plan counts the form's own bytes (w8 " + std::to_string(less) +
                                       " fewer, its matrices' " + std::to_string(saved) + ")");
  }
  for (const auto& [f, held] : sum)
    expect(held == Glm53Weights::plan(dir, cfg, whole, f).held,
           std::string("three stages, ") + glm53_weight_format_name(f) + ": hold what one stage of all layers holds");
}

// The head's 2-bit copy, held beside the head in either form: the host rule's bytes of the checkpoint's own BF16 head,
// planned and loaded alike. A stage without the head has nothing to copy and is refused.
void low_head(const std::string& dir, const Glm53Config& cfg, bool plan_only) {
  namespace k = kernels::glm53;
  Glm53Stage st;
  st.layer_end = cfg.layers;
  st.embed = st.head = true;
  Glm53Stage low = st, headless = st;
  low.low_head = headless.low_head = true;
  headless.head = false;
  const Checkpoint ck(dir);
  const TensorView& t = ck.get("lm_head.weight");
  const size_t words = size_t(t.shape[0]) * size_t(t.shape[1] / k::kW2Group);
  std::vector<k::W2Word> q(words);
  std::vector<uint8_t> s(words);
  const float factor = k::w2_pack_host(reinterpret_cast<const uint16_t*>(t.data), t.shape[0], t.shape[1], q.data(),
                                       s.data(), "lm_head.weight");
  for (Glm53WeightFormat f : {Glm53WeightFormat::kBf16, Glm53WeightFormat::kW8}) {
    const std::string form = std::string("2-bit head, ") + glm53_weight_format_name(f);
    const Glm53LoadPlan lp = Glm53Weights::plan(dir, cfg, low, f);
    expect(lp.held == Glm53Weights::plan(dir, cfg, st, f).held + Uploader::slice(words * sizeof(k::W2Word)) +
                          Uploader::slice(words),
           form + ": the plan counts its levels and scales");
    expect(!error_of([&] { Glm53Weights::plan(dir, cfg, headless, f); }).empty(), form + ": refused without the head");
    if (plan_only) continue;
    bool same = false;
#ifdef RAGON_COUNT_DEVICE_MEMORY
    const size_t before = peak_bytes = live_bytes;
#endif
    const std::string e = error_of([&] {
      const Glm53Weights w(dir, cfg, low, f);
#ifdef RAGON_COUNT_DEVICE_MEMORY
      expect(live_bytes - before == lp.held && peak_bytes - before <= lp.held + lp.transient - Uploader::staging_bytes(),
             form + ": holds the plan's bytes and never more than its peak");
#endif
      const k::W2* h = w.low_head();
      if (!h) return;
      const auto gq = download(h->q, words);
      const auto gs = download(h->s, words);
      same = h->factor == factor && !std::memcmp(gq.data(), q.data(), words * sizeof(k::W2Word)) &&
             !std::memcmp(gs.data(), s.data(), words);
    });
    expect(e.empty() && same, form + ": the host rule's bytes and factor " + e);
  }
}

#ifdef RAGON_COUNT_DEVICE_MEMORY
// A scratch slot that must grow gives its old buffer back first: 65 MiB at the peak, not 64 + 65.
void scratch_grows_alone() {
  std::vector<void*> owned;
  Uploader up(owned);
  const size_t before = live_bytes, large = size_t(65) << 20;
  up.scratch(0, 1);
  peak_bytes = live_bytes;
  up.scratch(0, large);
  expect(peak_bytes - before == large, "a scratch slot's old buffer is freed before the larger one is taken (" +
                                           std::to_string(peak_bytes - before) + " bytes)");
}
#endif

#ifdef __linux__
// What a load read is not left in the file cache, where the run buffers taken next would have to reclaim it. The pages
// around each mapped header stay. The weight block finds it released already.
void leaves_no_cache(const std::string& dir, const Glm53Config& cfg, const Glm53Stage& all) {
  const std::string shards[] = {dir + "/model-00001-of-00002.safetensors", dir + "/model-00002-of-00002.safetensors"};
  size_t before = 0, after = 0;
  for (const std::string& s : shards) {
    std::ifstream f(s, std::ios::binary);
    const std::string read((std::istreambuf_iterator<char>(f)), {});
    before += cached_bytes(s);
  }
  const auto cached = [&] {
    size_t n = 0;
    for (const std::string& s : shards) n += cached_bytes(s);
    return n;
  };
#ifdef RAGON_COUNT_DEVICE_MEMORY
  const size_t block = Glm53Weights::plan(dir, cfg, all, Glm53WeightFormat::kBf16).held;
  size_t blocks = 0, then = 0;
  before_alloc = [&](size_t n) {
    if (n == block) ++blocks, then = cached();
  };
#endif
  { const Glm53Weights w(dir, cfg, all, Glm53WeightFormat::kBf16); }
#ifdef RAGON_COUNT_DEVICE_MEMORY
  before_alloc = nullptr;
  expect(blocks == 1 && then <= before / 2, "the weight block (" + std::to_string(block >> 10) + " KiB) finds " +
                                            std::to_string(then >> 10) + " KiB of the checkpoint in the file cache");
#endif
  after = cached();
  expect(before && after <= before / 2, "a load leaves " + std::to_string(after >> 10) + " KiB of the checkpoint's " +
                                            std::to_string(before >> 10) + " KiB in the file cache");
}
#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s CHECKPOINTS_DIR [plan]\n", argv[0]); return 2; }
  const std::string root = std::string(argv[1]) + "/";
  const bool plan_only = argc > 2 && std::string(argv[2]) == "plan";
  const Glm53Config cfg = Glm53Config::from_file(root + "good/config.json");
  Glm53Stage all;
  all.layer_end = cfg.layers;
  all.embed = all.head = true;
  constexpr Glm53WeightFormat kForms[] = {Glm53WeightFormat::kW8, Glm53WeightFormat::kBf16};
  const G53 packed = read_g53(root + "w8.g53");
  auto good = [&](const std::string& when) {
    const Checkpoint ck(root + "good");
    for (Glm53WeightFormat f : kForms) {
      std::string bad;
      const std::string e = error_of([&] {
        const Glm53Weights w(root + "good", cfg, all, f);
        bad = differs(matrices(w), f, ck, packed, names_of(packed, all));
      });
      expect(e.empty() && bad.empty(), when + ", " + glm53_weight_format_name(f) + ": every matrix's bytes " + e + bad);
    }
  };
  if (!plan_only) {
    good("good");
    // One matrix in the other form, its own bytes right: each one is named.
    const Checkpoint ck(root + "good");
    const Glm53Weights w8(root + "good", cfg, all, kForms[0]), bf16(root + "good", cfg, all, kForms[1]);
    const std::vector<Named> held[] = {matrices(w8), matrices(bf16)};
    for (int f : {0, 1}) {
      size_t named = 0;
      for (size_t i = 0; i < held[f].size(); ++i) {
        std::vector<Named> mixed = held[f];
        mixed[i] = held[1 - f][i];
        named += differs(mixed, kForms[f], ck, packed, names_of(packed, all)) ==
                 mixed[i].names[0] + " is not held as " + glm53_weight_format_name(kForms[f]);
      }
      expect(named == held[f].size() && named, std::string(glm53_weight_format_name(kForms[f])) +
             ": one matrix in the other form is named, " + std::to_string(named) + " of " +
             std::to_string(held[f].size()));
    }
  }
  three_stages(root + "good", cfg, packed, plan_only);
  low_head(root + "good", cfg, plan_only);
#ifdef __linux__
  if (!plan_only) leaves_no_cache(root + "good", cfg, all);
#endif
#ifdef RAGON_COUNT_DEVICE_MEMORY
  if (!plan_only) scratch_grows_alone();
#endif
  std::ifstream cases(root + "cases.txt");
  int ran = 0;
  for (std::string name, kind, tensor; cases >> name >> kind >> tensor;) {
    const std::string want = kind == "short"     ? " holds "
                             : kind == "shape"   ? " is F32 ["
                             : kind == "dtype"   ? " is I32 ["
                             : kind == "differs" ? " differs from the set's"
                                                 : "";
    if (plan_only && kind == "nonfinite") continue;
    ++ran;
    for (Glm53WeightFormat f : kForms) {
      const std::string dir = root + name, label = name + ", " + glm53_weight_format_name(f) + ": ";
      const std::string plan = error_of([&] { Glm53Weights::plan(dir, cfg, all, f); });
      if (kind == "fine") expect(plan.empty(), label + "the plan takes it " + plan);
      if (plan_only && kind == "fine") continue;  // its load needs the device
      const std::string load = error_of([&] { Glm53Weights w(dir, cfg, all, f); });
      if (!want.empty()) {
        expect(plan.find(tensor + want) != std::string::npos, label + "the plan refuses it (" + plan + ")");
        expect(load == plan, label + "so does the load " + (load == plan ? "" : "(" + load + ")"));
      } else if (kind == "nonfinite" && f == Glm53WeightFormat::kW8) {
        expect(load.find(tensor + " row ") != std::string::npos, label + "refused (" + load + ")");
      } else {
        expect(load.empty(), label + "stored as the file holds it " + load);
      }
    }
  }
  expect(ran > 0, std::to_string(ran) + " damaged checkpoints");
  if (!plan_only) good("good after the refusals");
  std::printf("%s\n", failures ? "FAIL" : "ok");
  return failures ? 1 : 0;
}
