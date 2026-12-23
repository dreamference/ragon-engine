// The stage loader (Glm53Weights) on tiny_ckpt.py's checkpoints, both ways of holding the BF16 matrices. Good: every
// matrix equals w8_pack.py's bytes and scales at 8 bits, or the checkpoint's own bytes in BF16. Damaged: a NaN or an
// infinity anywhere in a matrix is refused at 8 bits and named (BF16 stores what the file holds); a payload shorter
// than its shape and an expert's scalar of another shape or another value than its set's are refused in both forms, by
// the plan and by the load. A good load after a refusal still works.
// Usage: CHECKPOINTS_DIR [plan]; `plan` runs what the plan decides only and needs no GPU.
#include "glm53/check.hpp"

#include <fstream>
#include <functional>

#include "core/glm53_config.hpp"
#include "core/glm53_weights.hpp"
#include "core/model.hpp"
#include "core/safetensors.hpp"

using namespace ragon;
using namespace ragon::test;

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
  std::vector<Named> v{{{kModel + "embed_tokens.weight"}, &w.embed()}, {{"lm_head.weight"}, &w.lm_head()}};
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

// The stage's matrices, each held in `form`, against the reference's (kW8) or the file's (kBf16); names the first that
// is not.
std::string differs(const std::vector<Named>& all, Glm53WeightFormat form, const Checkpoint& ck, const G53& packed) {
  size_t seen = 0;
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
      ++seen;
    }
  }
  return seen * 2 == packed.size() ? "" : "only " + std::to_string(seen) + " of the matrices were compared";
}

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
        bad = differs(matrices(w), f, ck, packed);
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
        named += differs(mixed, kForms[f], ck, packed) ==
                 mixed[i].names[0] + " is not held as " + glm53_weight_format_name(kForms[f]);
      }
      expect(named == held[f].size() && named, std::string(glm53_weight_format_name(kForms[f])) +
             ": one matrix in the other form is named, " + std::to_string(named) + " of " +
             std::to_string(held[f].size()));
    }
  }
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
