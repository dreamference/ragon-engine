// Rung c: one stage of the real checkpoint against tests/glm53/ref_real.py's per-layer dumps of the same prompt.
// Usage: ragon-glm53-stage-check CKPT_DIR REF_DIR FIRST LAST [bf16|w8]
//   loads layers FIRST..LAST (plus the embedding when FIRST is 0), reads the prompt's tokens from REF_DIR, and runs
//   each layer twice: teacher-forced (fed the reference's input streams, judged by the rule below) and free-running
//   (fed its own previous layer, reported, not judged). Prints the memory the stage holds. Refuses to load, and exits
//   while running, with code 75 when the box's memory is short (advisor/memory_guard.hpp).
// Pass rule (fixed before the first run on real weights; amended 2026-12-18 before that run, after the synthetic
// rehearsal showed the reference itself moving 6e-2 under one-ulp input noise, so a chained tap judges the model's
// conditioning, not the kernels). KDA and DSA mixers are also judged step by step from the kernel's own input by
// tests/glm53/audit_kda.py and audit_dsa.py (exit 3 lists the layers; section 7). Each block is judged on the
// reference's own input:
//   - attn_in (the layer's mhc + norm, teacher-forced): every element within 2 BF16 ulp, at least 95 % bit-exact;
//   - attn (the mixer fed the reference's attn_in, its own session) and mlp (the MLP / MoE fed the reference's
//     mlp_in): at least 99 % within one ulp and relative L2 error at most 5e-3 (KDA midpoint flips and MLA P
//     rounding flips, bounded in their unit tests, propagate);
//   - MoE layers, on the reference's mlp_in: the same expert set for at least 99 % of the tokens;
//   - the embedding: as attn_in; the head (last stage), fed the reference's final streams: the same argmax for
//     every token, logits relative L2 error at most 1e-2.
//   - the design's rung c rule (docs/glm53-advisor-seq.md section 7): the teacher-forced layer's output streams with
//     cosine similarity at least 0.9999 against the reference.
// The rules above judge the BF16 matrices the references were computed from (the default here). With w8 the stage holds
// them at 8 bits, whose values are others (at least 95 % bit-exact would fail on the embedding alone: 14 % are): then
// the embedding is judged against its own reference, REF_DIR/embed_w8.g53 (ref_real.py, packed by w8_pack.py), every
// element bit-exact, and the taps computed from BF16 matrices are reported, not judged.
// Reported, not judged: the other chained taps (attn, mlp_in, mlp) and the free-running run.
#include "glm53/check.hpp"
#include "advisor/memory_guard.hpp"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "core/glm53_config.hpp"
#include "core/glm53_model.hpp"
#include "core/glm53_weights.hpp"

using namespace ragon::test;
namespace gpu = ragon::gpu;
using ragon::Glm53Config;
using ragon::Glm53Model;
using ragon::Glm53Session;
using ragon::Glm53Stage;
using ragon::Glm53Taps;
using ragon::Glm53Weights;

namespace {

std::vector<uint16_t> u16(const void* d, size_t n) {
  std::vector<uint16_t> h(n);
  d2h(h.data(), d, n * 2);
  return h;
}

// kAudited: a DSA mixer (docs/glm53-advisor-seq.md section 7, change 3): relative L2 and cosine judged here; below
// 99 % within 1 ulp the layer goes to audit_dsa.py, which must explain every such element for rung c to pass.
// kExact: every element's bits.
enum class Rule { kExact, kTight, kBlock, kCosine, kAudited, kReport };

// One tap against the reference. The ulp is the reference element's, floored at 1e-3 of the tap's RMS so values
// that cancel to near zero do not print 1e30 ulp. Prints one line (and the worst element); returns pass.
bool judge(const std::string& what, const std::vector<uint16_t>& got, const std::vector<float>& want, Rule rule,
           double* within_one = nullptr) {
  double w2 = 0;
  for (float w : want) w2 += double(w) * w;
  const double n = double(want.size()), floor = 1e-3 * std::sqrt(w2 / std::max(n, 1.0));
  size_t exact = 0, one = 0, worst = 0;
  double maxu = 0, e2 = 0, gw = 0, g2 = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const float g = bf16_to_f(got[i]), w = want[i];
    const double ulp = std::ldexp(1.0, std::ilogb(std::fmax(std::fabs(w), std::fmax(floor, 1e-30))) - 7);
    const double u = std::fabs(double(g) - w) / ulp;
    exact += g == w;
    one += u <= 1.0;
    if (u > maxu) maxu = u, worst = i;
    e2 += (double(g) - w) * (double(g) - w);
    gw += double(g) * w;
    g2 += double(g) * g;
  }
  const double cosine = gw / std::sqrt(std::max(g2 * w2, 1e-300));
  const double rel = std::sqrt(e2 / std::max(w2, 1e-300));
  const bool ok = rule == Rule::kExact   ? exact == want.size()
                  : rule == Rule::kTight  ? maxu <= 2.0 && exact >= 0.95 * n
                  : rule == Rule::kBlock  ? rel <= 5e-3 && one >= 0.99 * n
                  : rule == Rule::kCosine ? cosine >= 0.9999
                  : rule == Rule::kAudited ? rel <= 5e-3 && cosine >= 0.9999
                                         : true;
  std::printf("  %-22s exact %.4f  <=1ulp %.4f  max %.1f ulp  relL2 %.2e  cos %.7f  %s", what.c_str(), exact / n,
              one / n, maxu, rel, cosine, rule == Rule::kReport ? "(reported)" : ok ? "ok" : "FAIL");
  if (maxu > 1.0) std::printf("  worst [%zu] %.6g vs %.6g", worst, bf16_to_f(got[worst]), want[worst]);
  std::printf("\n");
  if (within_one) *within_one = one / n;
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) { std::fprintf(stderr, "usage: %s CKPT_DIR REF_DIR FIRST LAST [bf16|w8]\n", argv[0]); return 2; }
  const std::string ckpt = argv[1], ref = argv[2];
  const int first = std::stoi(argv[3]), last = std::stoi(argv[4]);
  const ragon::Glm53WeightFormat format = ragon::glm53_weight_format(argc > 5 ? argv[5] : "bf16");
  const bool as_stored = format == ragon::Glm53WeightFormat::kBf16;
  // The rule of a tap whose reference was computed from the BF16 matrices.
  const auto rule = [&](Rule r) { return as_stored ? r : Rule::kReport; };
  const Glm53Config cfg = Glm53Config::from_file(ckpt + "/config.json");
  Glm53Stage st;
  st.index = first == 0 ? 0 : 1;
  st.layer_begin = first;
  st.layer_end = last + 1;
  st.embed = first == 0;
  st.head = last == cfg.layers - 1;
  const G53 r0 = read_g53(ref + "/layer_" + std::to_string(first) + ".g53");
  const std::vector<int32_t> tokens = need(r0, "tokens").i32();
  const int M = static_cast<int>(tokens.size()), D = cfg.hidden;
  const size_t SN = size_t(M) * 4 * D;

  // The plan the memory guard judges: the weights' blocks and the load's staging, the model's scratch, three
  // sessions, and the streams below (the mixer trace of RAGON_GLM53_DUMP runs is not counted).
  const ragon::Glm53LoadPlan lp = Glm53Weights::plan(ckpt, cfg, st, format);
  const size_t planned = lp.held + lp.transient + Glm53Model::scratch_plan(cfg, st, M, 4096) +
                         3 * Glm53Model::session_plan(cfg, st, 4096) + (2 * SN + size_t(M) * D) * 2;
  const long avail0 = ragon::mem_available_mb(ragon::advisor::kMeminfo);
  const std::string why = ragon::advisor::refuse_load(avail0, planned);
  if (!why.empty()) {
    std::fprintf(stderr, "ragon-glm53-stage-check: refused: %s\n", why.c_str());
    return ragon::advisor::kLowMemoryExit;
  }
  const ragon::advisor::MemoryWatchdog guard;
  const auto t0 = std::chrono::steady_clock::now();
  Glm53Weights w(ckpt, cfg, st, format);
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  Glm53Model model(w, M, 4096);
  Glm53Session forced = model.open_session(), iso = model.open_session(), free_run = model.open_session();
  const double gib = 1 << 30;
  std::printf("stage layers %d-%d: weights %.2f GB = %.2f GiB in %.2f GiB of blocks (load %.0f s), scratch %.3f GiB, "
              "session %.3f GiB x 3; planned %.2f GiB; MemAvailable %.1f -> %.1f GiB\n",
              first, last, w.device_bytes() / 1e9, w.device_bytes() / gib, w.held_bytes() / gib, load_s,
              model.scratch_bytes() / gib, model.session_bytes() / gib, planned / gib, avail0 / 1024.0,
              ragon::mem_available_mb(ragon::advisor::kMeminfo) / 1024.0);

  auto* tf = alloc<gpu::bf16>(SN);  // teacher-forced streams
  auto* fr = alloc<gpu::bf16>(SN);  // free-running streams
  auto* blk = alloc<gpu::bf16>(size_t(M) * D);  // a block's input from the reference
  bool ok = true;
  std::vector<int> audit;      // DSA layers whose attn needs audit_dsa.py
  std::vector<int> audit_kda;  // KDA layers with an attn element beyond 1 ulp: audit_kda.py
  const char* dump = std::getenv("RAGON_GLM53_DUMP");  // a directory: per-layer mixer internals (audit_*.py)
  // The mixer kernel's own internals for the audits (only with RAGON_GLM53_DUMP): KDA its conv outputs and o
  // [M][4][C], DSA its rounded softmax weights P [M][H][kDsaMaxAttend].
  const size_t ntr_kda = size_t(M) * 4 * cfg.kda_heads * cfg.kda_head_dim,
               ntr_dsa = size_t(M) * cfg.heads * ragon::kernels::glm53::kDsaMaxAttend;
  auto* trace = dump ? alloc<gpu::bf16>(std::max(ntr_kda, ntr_dsa)) : nullptr;
  // P entries past a row's selection stay at this NaN pattern, so the audit sees which ones the kernel wrote.
  const std::vector<uint16_t> unwritten(dump ? ntr_dsa : 0, 0xFFFF);
  if (first == 0) {
    int* tok = upload(tokens);
    model.embed(tok, M, fr, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
    const G53 e = read_g53(ref + (as_stored ? "/embed.g53" : "/embed_w8.g53"));
    ok &= judge("embed streams", u16(fr, SN), need(e, "streams").f32(), as_stored ? Rule::kTight : Rule::kExact);
  } else {
    const G53 p = read_g53(ref + "/layer_" + std::to_string(first - 1) + ".g53");
    h2d(fr, need(p, "streams").raw.data(), SN * 2);
  }
  for (int L = first; L <= last; ++L) {
    const G53 r = read_g53(ref + "/layer_" + std::to_string(L) + ".g53");
    const int i = L - first;
    // Teacher-forced input: the reference's streams before this layer (the embedding for layer 0).
    if (L == 0) h2d(tf, need(read_g53(ref + "/embed.g53"), "streams").raw.data(), SN * 2);
    else if (L == first) d2d(tf, fr, SN * 2);
    else h2d(tf, need(read_g53(ref + "/layer_" + std::to_string(L - 1) + ".g53"), "streams").raw.data(), SN * 2);
    const auto t1 = std::chrono::steady_clock::now();
    model.layer(i, tf, M, forced, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error at layer %d: %s\nFAIL\n", L, e); return 1; }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    std::printf("layer %d (%s, %s) %.1f ms\n", L, w.layers()[i].mixer == ragon::Glm53Mixer::kKda ? "KDA" : "DSA",
                w.layers()[i].mlp == ragon::Glm53Mlp::kDense ? "dense" : "MoE", ms);
    const size_t n = size_t(M) * D;
    {
      const Glm53Taps t = model.taps();
      ok &= judge("attn_in", u16(t.attn_in, n), need(r, "attn_in").f32(), rule(Rule::kTight));
      judge("attn (chained)", u16(t.attn, n), need(r, "attn").f32(), Rule::kReport);
      judge("mlp_in (chained)", u16(t.mlp_in, n), need(r, "mlp_in").f32(), Rule::kReport);
      judge("mlp (chained)", u16(t.mlp, n), need(r, "mlp").f32(), Rule::kReport);
      ok &= judge("streams (chained)", u16(tf, SN), need(r, "streams").f32(), rule(Rule::kCosine));
    }
    // Each block on the reference's own input.
    h2d(blk, need(r, "attn_in").raw.data(), n * 2);
    const bool is_kda = w.layers()[i].mixer == ragon::Glm53Mixer::kKda;
    if (dump && !is_kda) h2d(trace, unwritten.data(), ntr_dsa * 2);
    model.set_trace(trace);
    model.mixer_from(i, blk, M, iso, nullptr);
    model.set_trace(nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error at layer %d: %s\nFAIL\n", L, e); return 1; }
    if (w.layers()[i].mixer == ragon::Glm53Mixer::kDsa) {
      const auto got = u16(model.taps().attn, n);
      const auto want = need(r, "attn").f32();
      double one = 0;
      ok &= judge("attn", got, want, rule(Rule::kAudited), &one);
      if (as_stored && one < 0.99) {
        audit.push_back(L);
        std::printf("    below 99 %% within 1 ulp: audit_dsa.py must explain it\n");
      }
    } else {
      double one = 0;
      ok &= judge("attn", u16(model.taps().attn, n), need(r, "attn").f32(), rule(Rule::kBlock), &one);
      if (as_stored && one < 1.0) {  // section 7: every KDA element beyond 1 ulp is traced to a seed
        audit_kda.push_back(L);
        std::printf("    elements beyond 1 ulp: audit_kda.py must explain them\n");
      }
    }
    if (dump && w.layers()[i].mixer == ragon::Glm53Mixer::kKda) {  // diagnosis: the KDA projections and output
      const int C = cfg.kda_heads * cfg.kda_head_dim;
      const size_t np = size_t(M) * (5 * C + 2 * cfg.kda_head_dim + cfg.kda_heads), no = size_t(M) * C;
      const auto pr = u16(model.taps().proj, np), o = u16(model.taps().core, no);
      std::ofstream(std::string(dump) + "/kda_" + std::to_string(L) + ".bin", std::ios::binary)
          .write(reinterpret_cast<const char*>(pr.data()), np * 2)
          .write(reinterpret_cast<const char*>(o.data()), no * 2);
      int slot = 0;  // this layer's KDA slot in the session
      for (int j = 0; j < i; ++j) slot += w.layers()[j].mixer == ragon::Glm53Mixer::kKda;
      const size_t ns = size_t(cfg.kda_heads) * cfg.kda_head_dim * cfg.kda_head_dim;
      const auto st = download(iso.kda_state[slot], ns);
      std::ofstream(std::string(dump) + "/kda_" + std::to_string(L) + ".state", std::ios::binary)
          .write(reinterpret_cast<const char*>(st.data()), ns * 4);
      const auto tr = u16(trace, ntr_kda);
      std::ofstream(std::string(dump) + "/kda_" + std::to_string(L) + ".trace", std::ios::binary)
          .write(reinterpret_cast<const char*>(tr.data()), tr.size() * 2);
    }
    if (dump && w.layers()[i].mixer == ragon::Glm53Mixer::kDsa) {
      // diagnosis: q, q_abs, o_lat, core, attn, latents, q_resid, P
      const size_t nq = size_t(M) * cfg.heads * cfg.qk_nope_dim, nl = size_t(M) * cfg.heads * cfg.kv_lora_rank;
      int slot = 0;  // this layer's DSA slot in the session
      for (int j = 0; j < i; ++j) slot += w.layers()[j].mixer == ragon::Glm53Mixer::kDsa;
      const auto t = model.taps();
      std::ofstream f(std::string(dump) + "/dsa_" + std::to_string(L) + ".bin", std::ios::binary);
      for (const auto& v : {u16(t.proj, nq), u16(t.lat, 2 * nl), u16(t.core, nq), u16(t.attn, n),
                            u16(iso.dsa[slot].latent, size_t(M) * cfg.kv_lora_rank),
                            u16(t.q_resid, size_t(M) * cfg.q_lora_rank), u16(trace, ntr_dsa)})
        f.write(reinterpret_cast<const char*>(v.data()), v.size() * 2);
    }
    h2d(blk, need(r, "mlp_in").raw.data(), n * 2);
    model.mlp_from(i, blk, M, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error at layer %d: %s\nFAIL\n", L, e); return 1; }
    ok &= judge("mlp", u16(model.taps().mlp, n), need(r, "mlp").f32(), rule(Rule::kBlock));
    if (r.count("experts")) {
      const auto want = need(r, "experts").i32();
      std::vector<int> got;
      std::vector<float> got_w;
      model.last_experts(&got, &got_w);
      const int k = static_cast<int>(want.size()) / M;
      int same = 0;
      for (int t = 0; t < M; ++t) {
        std::vector<int> a(got.begin() + t * k, got.begin() + (t + 1) * k), b(want.begin() + t * k, want.begin() + (t + 1) * k);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        if (a == b) { ++same; continue; }
        std::printf("    token %d experts differ (reference's router gap, 8th minus 9th choice score: %.3g):", t,
                    r.count("router_gap") ? need(r, "router_gap").f32()[t] : -1.0);
        for (int e : a) std::printf(" %d", e);
        std::printf(" vs");
        for (int e : b) std::printf(" %d", e);
        std::printf("\n");
      }
      const bool eok = same >= 0.99 * M;
      std::printf("  %-22s %d/%d tokens the same set %s\n", "experts", same, M,
                  !as_stored ? "(reported)" : eok ? "ok" : "FAIL");
      ok &= eok || !as_stored;
    }
    model.layer(i, fr, M, free_run, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error at layer %d: %s\nFAIL\n", L, e); return 1; }
    judge("streams free-running", u16(fr, SN), need(r, "streams").f32(), Rule::kReport);
  }
  if (st.head) {
    const G53 hd = read_g53(ref + "/head.g53");
    h2d(tf, need(read_g53(ref + "/layer_" + std::to_string(last) + ".g53"), "streams").raw.data(), SN * 2);
    float* logits = alloc<float>(size_t(M) * cfg.vocab);
    model.head(tf, M, logits, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error in head: %s\nFAIL\n", e); return 1; }
    const auto got = download(logits, size_t(M) * cfg.vocab);
    const auto want = need(hd, "logits").f32();
    const auto am = need(hd, "argmax").i32();
    double e2 = 0, w2 = 0;
    int same = 0;
    for (int t = 0; t < M; ++t) {
      const auto* row = got.data() + size_t(t) * cfg.vocab;
      same += int(std::max_element(row, row + cfg.vocab) - row) == am[t];
    }
    for (size_t i = 0; i < want.size(); ++i) e2 += (got[i] - want[i]) * double(got[i] - want[i]), w2 += double(want[i]) * want[i];
    const double rel = std::sqrt(e2 / w2);
    const bool hok = same == M && rel <= 1e-2;
    std::printf("head: argmax %d/%d the same, logits relative L2 %.2e %s\n", same, M, rel,
                !as_stored ? "(reported)" : hok ? "ok" : "FAIL");
    ok &= hok || !as_stored;
  }
  model.close_session(forced);
  model.close_session(iso);
  model.close_session(free_run);
  if (ok && (!audit.empty() || !audit_kda.empty())) {  // the verdict waits for the audits (exit 3)
    if (!dump) {
      std::printf("FAIL: the audits need the mixer internals: rerun with RAGON_GLM53_DUMP=DIR\n");
      return 1;
    }
    const auto list = [](const std::vector<int>& v) {
      std::string s;
      for (int L : v) s += (s.empty() ? "" : ",") + std::to_string(L);
      return s;
    };
    std::printf("AUDIT: rung c passes only if each of these prints ok (exit 0):\n");
    if (!audit.empty())
      std::printf("  python3 tests/glm53/audit_dsa.py tests/glm53 %s %s %s %s\n", ckpt.c_str(), ref.c_str(), dump,
                  list(audit).c_str());
    if (!audit_kda.empty())
      std::printf("  python3 tests/glm53/audit_kda.py tests/glm53 %s %s %s %s\n", ckpt.c_str(), ref.c_str(), dump,
                  list(audit_kda).c_str());
    return 3;
  }
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
