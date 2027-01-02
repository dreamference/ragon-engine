// Speculative decoding with the DFlash2 drafter (specs/DREAMFERENCE_RAGON_ENGINE_SPECULATION.md §10, lever 2), as SGLang's DFLASH path runs it
// (models/dflash.py, speculative/dflash_worker_v2.py).
//
// One step from an anchor (the token chosen from the last logits, not yet processed by the target):
//   1. draft: the drafter denoises [anchor, mask x (B - 1)] at positions pos .. pos + B - 1, attending
//      bidirectionally within the block and to its context KV over the last 2048 positions; the target's
//      LM head gives each drafted position its top-16 candidates, and DFlash2's selector walks one path
//      through the 16 x 16 transition scores (greedy: argmax; sampling: a draw at the request's
//      temperature, whose 16-way distribution is the draft's q);
//   2. verify: one target pass over the B rows [anchor, d1 .. d(B-1)] on the rows path, which writes the
//      rows' KV but leaves the DeltaNet and conv state alone and keeps each layer's inputs;
//   3. accept: greedily (a draft survives while it equals the target's argmax) or by exact rejection
//      sampling, min(1, p/q) and a residual draw from max(0, p - q);
//   4. commit: the DeltaNet and conv states are advanced over the anchor and the accepted drafts by
//      replaying those rows' saved inputs through the same kernels, and their target features become
//      the drafter's context KV.
// The rows path is row-invariant, so greedy speculation reproduces plain greedy decoding token for token.
//
// CUDA graphs (M3, EngineOptions::step_graphs). Each of the three GPU parts of a step (draft, verify with
// its top-K, commit) is a fixed launch sequence with no host synchronization inside, captured once into a
// graph and replayed every step; the host keeps the two decisions between them (the lattice walk and the
// accept rule, exactly as without graphs), which cost a few microseconds each. What changes from step to step
// is handled so that a graph stays valid:
//   - the position: the kernels that depend on it read it from pos_dev_ (kernels::DevPos), which the host
//     writes before each step's graphs run;
//   - the anchor and the drafted tokens: page-locked host buffers (pin_) copied by the graphs' memcpy nodes;
//   - the accepted count, which only the commit depends on: one commit graph per count (at most 32);
//   - the attention's key ranges (its grid): the verify graph launches every range up to max_context, and a
//     range past the rows' last key exits at once with an empty partial the combine skips;
//   - sampling parameters: the verify graph is keyed by top-K, everything else is on the host.
// Every kernel computes exactly what its eager launch computes, so graphs change no output bit
// (--spec-check compares the tokens and the recurrent state with plain decoding).
//
// Batches (M4 stages 3 and 4, speculate_batch): several sessions' steps share one verify pass over their concatenated
// rows; the drafter runs over every sequence's block at once and the state kernels take all sequences in one launch
// (kernels::SeqBatch), each row computed as its sequence alone computes it (--batch-check). A batch's graphs are keyed
// by the order of its sessions (they bake each one's pointers and the row split) and read each sequence's position
// from pos_dev_[i]; each sequence's commit graph is its session's, keyed by its slot and accepted count.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

#include "backend/error.hpp"
#include "core/load_profile.hpp"
#include "backend/trace.hpp"

#include "core/engine.hpp"
#include "core/kernels.cuh"
#include "core/accept.hpp"
#include "core/penalty_rows.hpp"
#include "core/lookup.hpp"
#include "core/walk.hpp"
#include "core/safetensors.hpp"

namespace ragon {
namespace {

// A batch's graphs on a drafter other than the first end their key with this minus the drafter (MULTI_DRAFTER §2.3): below
// every session's entry in the key, -1 - a session's index at the lowest.
constexpr int kBatchOrderDrafter = -1000000;

struct NvtxRange {
  explicit NvtxRange(const char* name) { gpu::range_push(name); }
  ~NvtxRange() { gpu::range_pop(); }
};

void check(gpu::Error e, const char* what) {
  if (e != gpu::kSuccess) gpu::throw_error(e, what);
}

double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// RAGON_STEP_SPLIT (a measurement, off by default): the one-stream step's draft and commit phases by host clock (each
// mark adds the time since the previous mark to its slot; the first mark counts from the phase's own timer), printed at
// exit as ms per step (the slot's total over the steps), so a phase's slots sum to its line. =1 host marks only;
// =2 also the GPU span of the draft's and the commit's queued work from one event pair each (an event record forces
// a submission on some runtimes, which moves time between the marks: read the spans from =2, the marks from =1).
struct StepSplit {
  static constexpr int kSlots = 20;
  const char* name[kSlots] = {};
  double ms[kSlots] = {};
  long n[kSlots] = {};
  std::chrono::steady_clock::time_point last;
  gpu::Event ev[4] = {};
  bool on = false, events = false;
  long steps = 0;
  StepSplit() {
    const char* e = std::getenv("RAGON_STEP_SPLIT");
    on = e && std::atoi(e) != 0;
    events = on && std::atoi(e) >= 2;
    for (gpu::Event& x : ev)
      if (events && gpu::event_create(&x) != gpu::kSuccess) events = false, (void)gpu::last_error();
  }
  ~StepSplit() {
    if (!on) return;
    for (int i = 0; i < kSlots; ++i)
      if (name[i])
        std::fprintf(stderr, "step split: %-28s %8.3f ms/step  n %ld of %ld steps\n", name[i],
                     steps ? ms[i] / steps : 0., n[i], steps);
  }
  void add(int slot, const char* nm, double v) {
    name[slot] = nm;
    ms[slot] += v;
    ++n[slot];
  }
  void start(std::chrono::steady_clock::time_point t, bool step) {  // a phase's own timer start
    last = t;
    if (step) ++steps;
  }
  void mark(int slot, const char* nm) {
    if (!on) return;
    const auto t = std::chrono::steady_clock::now();
    add(slot, nm, std::chrono::duration<double, std::milli>(t - last).count());
    last = t;
  }
  void total(int slot, const char* nm, std::chrono::steady_clock::time_point a,
             std::chrono::steady_clock::time_point b) {  // a phase's own timer, beside its marks
    if (on) add(slot, nm, std::chrono::duration<double, std::milli>(b - a).count());
  }
  void record(int i, gpu::Stream s) {
    if (events) (void)gpu::event_record(ev[i], s);
  }
  void span(int slot, const char* nm, int a, int b) {  // after a sync that covers ev[b]
    float f = 0;
    if (events && gpu::event_elapsed(&f, ev[a], ev[b]) == gpu::kSuccess) add(slot, nm, f);
  }
};
StepSplit& step_split() {
  static StepSplit s;
  return s;
}

// RAGON_DUMP_STEPS=FILE (a measurement aid for tree verification, BACKLOG 26): every one-stream speculative step appended
// to FILE as int32 [magic 0x54524545, pos, anchor, E, K16, K, accepted, next, greedy], the drafter's candidates
// [E][K16] (int32) and lattice scores [E][K16][K16] (float32), the verified rows [E + 1] (int32), and the verify's
// top K per row, values [E + 1][K] (float32) and ids [E + 1][K] (int32). Host-side only: the step is unchanged.
std::FILE* dump_file() {
  static std::FILE* f = [] {
    const char* p = std::getenv("RAGON_DUMP_STEPS");
    return p && *p ? std::fopen(p, "ab") : nullptr;
  }();
  return f;
}

// RAGON_DUMP_HIDDEN=FILE (with RAGON_DUMP_STEPS; the acceptance probe of BACKLOG 26, follow-up 2b): for every step written to
// the step dump, in the same order, int32 [magic 0x48494444, pos, E, hidden, rank], the drafted positions' final normed
// hidden states [E][hidden] and their selector projections [E][rank] (float32). A copy to the host after the draft.
std::FILE* hidden_dump_file() {
  static std::FILE* f = [] {
    const char* p = std::getenv("RAGON_DUMP_HIDDEN");
    return p && *p ? std::fopen(p, "ab") : nullptr;
  }();
  return f;
}

// Whether the environment variable is set to a non-zero number (a switch for a comparison).
bool env_flag(const char* name) {
  const char* e = std::getenv(name);
  return e && std::atoi(e) != 0;
}

// The most sessions in a batch of cascade groups that still draft trees (BATCHING §5.8): at 4 forks of 32K a tree's
// acceptance is worth more than the shared reads it costs the verify (65 against 61 tok/s), at 27 it is not (one tree
// made a step 490 ms against about 210).
constexpr int kCascadeTreesUpTo = 4;

}  // namespace

// One sequence's part of a speculative step on the host: what speculate() kept in locals, so a batch can hold
// one per sequence.
struct Engine::StepPlan {
  Session* s = nullptr;
  const SamplingParams* p = nullptr;
  int anchor = 0;
  bool greedy = true, use_lookup = false;
  int E = 0, V = 0, K = 1, row0 = 0;
  LookupProposal lp;
  std::vector<int> rows;                // the anchor, then the drafted (or looked-up) tokens
  std::vector<std::vector<double>> q;   // the draft's distribution over its candidates, per drafted position
  std::vector<float> hidden, sel;       // RAGON_DUMP_HIDDEN: the drafted positions' hidden states and selector projections
  std::vector<int> cand;                // the drafter's candidates [E][K16] (pin_ holds one sequence's at a time)
  std::vector<int> picks;               // the chain's candidate index per drafted position
  bool tree = false;                    // a tree verify (BACKLOG 26): tr's rows, then path its accepted rows
  DraftTree tr;
  std::vector<int> path;
  int accepted = 0, next = 0;
  bool failed = false;
  bool ride = false;  // a drafter-off sequence's one plain row in the batch's verify (speculate_batch)
  // Structured output (plan_walk, plan_tree, plan_fixed): the verify reads the plan's mask rows (some row is
  // constrained), and the drafts that may be accepted, rows[1, cut]: the chain stops at the first row whose mask allows
  // none of its candidates, or after the token that ends the grammar. A tree marks its dead nodes instead (tr.dead).
  // mask: the plan's first row in mask_pin_ (a batch's sequence at its row0); chain_filled: the walk's own rows.
  bool masked = false;
  int cut = 0;
  int32_t* mask = nullptr;
  std::vector<char> chain_filled;
  std::optional<std::mt19937_64> undrawn;  // the session's random state before a sampled draft under an armed grammar
  size_t topk_at = 0;  // where its top K lands in vals_dev_ / pin_->topk_vals (verify_batch_launch)
  int topk_run = 1;    // the sequences from here on that share one top-K launch (0: inside another's run)
};

void Engine::alloc_drafter() {
  const ModelConfig& c = model_->config();
  const DraftConfig& d = draft_->config();
  if (d.hidden != c.hidden) throw std::runtime_error("drafter hidden size does not match the target");
  const int H = c.hidden, R = std::max(opts_.prefill_chunk, kernels::kMaxStreamRows), B = kernels::kMaxStreamRows;
  const int dq = d.heads * d.head_dim, dkv = d.kv_heads * d.head_dim, nfeat = static_cast<int>(d.target_layers.size());
  feature_layer_.assign(c.layers, -1);
  for (int i = 0; i < nfeat; ++i) {
    const int li = d.target_layers[i];
    if (li < 0 || li >= c.layers) throw std::runtime_error("drafter target layer out of range");
    feature_layer_[li] = i;
  }
  cap_stride_ = nfeat * H;
  cap_ = alloc<gpu::bf16>(size_t(R) * cap_stride_);
  if (const char* e = std::getenv("RAGON_COMMIT_DRAFT_BATCH")) commit_draft_batch_ = std::atoi(e);
  if (const char* e = std::getenv("RAGON_TOPK_BATCH")) topk_batch_ = std::atoi(e) != 0;
  if (commit_draft_batch_ && cap_gather_stride_ < cap_stride_) {  // draft_materialize_rows' gathered rows
    cap_gather_ = alloc<gpu::bf16>(size_t(kernels::kMaxStreamRows) * cap_stride_);
    cap_gather_stride_ = cap_stride_;
  }
  // Each session's context KV is a ring (M4 §1): the window, kRingSlack positions of slack, and a commit's rows.
  constexpr int kRingSlack = 6144;
  ring_ = d.sliding_window + kRingSlack + kernels::kMaxSeqRows;
  for (Session& s : sessions_)
    for (int l = 0; l < d.layers; ++l) {
      s.dkc.push_back(alloc<gpu::bf16>(size_t(ring_) * dkv));
      s.dvc.push_back(alloc<gpu::bf16>(size_t(ring_) * dkv));
    }
  dctx_ = alloc<float>(size_t(R) * H);
  if (draft_->nvfp4_copies()) xh_fc_ = alloc<gpu::half>(size_t(B) * draft_->fc4().K);
  dk_ = alloc<float>(size_t(R) * dkv);
  dv_ = alloc<float>(size_t(R) * dkv);
  dres_ = alloc<float>(size_t(B) * H);
  dh_ = alloc<float>(size_t(B) * H);
  dh2_ = alloc<float>(size_t(B) * H);
  dout_ = alloc<float>(size_t(B) * H);
  dcoef_ = alloc<float>(size_t(B) * 2 * d.conv_taps * d.conv_groups);
  dq_ = alloc<float>(size_t(B) * dq);
  dattn_ = alloc<float>(size_t(B) * dq);
  dg_ = alloc<float>(size_t(B) * d.intermediate);
  du_ = alloc<float>(size_t(B) * d.intermediate);
  dlogits_ = alloc<float>(size_t(B) * c.vocab);
  dunary_ = alloc<float>(size_t(B) * d.selector_top_k);
  dcand_ = alloc<int>(size_t(B) * d.selector_top_k);
  dhp_ = alloc<float>(size_t(B) * d.selector_rank);
  dscores_ = alloc<float>(size_t(B) * d.selector_top_k * d.selector_top_k);
  alloc_verify_rows();
  if (d.selector_top_k > 16) throw std::runtime_error("drafter selector_top_k > 16");
  const int C = c.lin_conv_channels();
  conv_tmp_ = alloc<float>(size_t(C) * (c.conv_kernel - 1));
  set_draft_block(opts_.draft_block);
  // Tree verification (BACKLOG 26).
  if (const char* e = std::getenv("RAGON_TREE")) opts_.tree_nodes = std::atoi(e);
  // The bulk-copy attention has no tree verify, and a step that asks it for one fails its request.
  if (opts_.attention_bulk) opts_.tree_nodes = 0;
  if (const char* e = std::getenv("RAGON_TREE_T")) opts_.tree_temp = std::atof(e);
  if (const char* e = std::getenv("RAGON_TREE_W")) opts_.tree_width = std::atoi(e);
  if (const char* e = std::getenv("RAGON_TREE_DEPTH")) opts_.tree_max_depth = std::atoi(e);
  if (const char* e = std::getenv("RAGON_TREE_CHAIN")) opts_.tree_chain = std::atoi(e);
  if (const char* e = std::getenv("RAGON_TREE_MIN")) opts_.tree_min_mass = std::atof(e);
  if (const char* e = std::getenv("RAGON_TREE_ROWS")) opts_.tree_rows = std::atoi(e);
  if (const char* e = std::getenv("RAGON_TREE_BATCH")) {
    const std::string v = e;
    if (v == "1") {
      opts_.tree_batch_rows[0] = 24, opts_.tree_batch_rows[1] = 16, opts_.tree_batch_rows[2] = 16;
    } else if (v != "0" && !v.empty()) {
      size_t at = 0;
      for (int i = 0; i < 3 && at <= v.size(); ++i) {
        const size_t c = v.find(',', at);
        opts_.tree_batch_rows[i] = std::atoi(v.substr(at, c == std::string::npos ? std::string::npos : c - at).c_str());
        if (c == std::string::npos) break;
        at = c + 1;
      }
    }
  }
  // The drafter-off guard (BACKLOG 10; core/draft_guard.hpp).
  if (const char* e = std::getenv("RAGON_DRAFT_OFF_BELOW")) opts_.draft_off_below = std::atof(e);
  if (const char* e = std::getenv("RAGON_DRAFT_ON_MARGIN")) opts_.draft_on_margin = std::atof(e);
  if (const char* e = std::getenv("RAGON_DRAFT_OFF_SAMPLED")) opts_.draft_off_sampled = std::atoi(e) != 0;
  if (const char* e = std::getenv("RAGON_DRAFT_OFF_WIDE")) opts_.draft_off_wide = std::atoi(e) != 0;
  if (const char* e = std::getenv("RAGON_SH_BATCH")) opts_.sparse_head_batch = std::atoi(e);
  set_draft_guard(opts_.draft_off_below, opts_.draft_on_margin);
  tree_dev_ = reinterpret_cast<kernels::TreeDesc*>(alloc<uint8_t>(kernels::kMaxSeqs * sizeof(kernels::TreeDesc)));
  gather_rows_dev_ = alloc<int>(kernels::kMaxStreamRows);
  {
    int most = opts_.tree_nodes;  // the widest tree any batch size takes (the gdn paths launched)
    for (int nd = 1; nd <= 4; ++nd) most = std::max(most, tree_nodes_for(nd, opts_.draft_block));
    tree_grid_ = std::min(kernels::kMaxTreeVariants, 1 + std::max(0, most));
  }
  // Each session's buffers a tree's accepted path is gathered in: every full-attention layer's K and V per KV head
  // (head-major, slot pos + row), and the verify's DeltaNet inputs and target features (row).
  const size_t D = c.head_dim;
  std::vector<kernels::GatherBuf> shared;
  for (size_t i = 0; i < v_pre_.size(); ++i) {
    shared.push_back({reinterpret_cast<char*>(v_pre_[i]), size_t(C) * 4, C * 4, 0});
    shared.push_back({reinterpret_cast<char*>(v_post_[i]), size_t(C) * 4, C * 4, 0});
    shared.push_back({reinterpret_cast<char*>(v_g_[i]), size_t(c.lin_v_heads) * 4, c.lin_v_heads * 4, 0});
    shared.push_back({reinterpret_cast<char*>(v_beta_[i]), size_t(c.lin_v_heads) * 4, c.lin_v_heads * 4, 0});
  }
  shared.push_back({reinterpret_cast<char*>(cap_), size_t(cap_stride_) * 2, cap_stride_ * 2, 0});
  for (Session& s : sessions_) {
    std::vector<kernels::GatherBuf> g = shared;
    for (size_t l = 0; l < s.kcache.size(); ++l)
      for (int h = 0; h < c.kv_heads; ++h) {
        // P4: a head's run inside each page, rows through the session's page table (in element units); kv_head_stride
        // is the head stride of either layout
        const size_t off = size_t(h) * kernels::kv_head_stride(D);
        const int unit = s.pages ? int(sizeof(gpu::bf16)) : 0;
        g.push_back({reinterpret_cast<char*>(s.kcache[l] + off), D * 2, int(D * 2), 1, s.pages, unit});
        g.push_back({reinterpret_cast<char*>(s.vcache[l] + off), D * 2, int(D * 2), 1, s.pages, unit});
      }
    for (const kernels::GatherBuf& b : g)
      if (b.row_bytes % 16 != 0) throw std::runtime_error("tree gather: a row is not a multiple of 16 bytes");
    s.gather = reinterpret_cast<kernels::GatherBuf*>(alloc<uint8_t>(g.size() * sizeof(kernels::GatherBuf)));
    s.ngather = static_cast<int>(g.size());
    check(gpu::memcpy_sync(s.gather, g.data(), g.size() * sizeof(kernels::GatherBuf), gpu::kH2D), "tree gather");
  }
  if (opts_.tree_nodes > 0)
    std::fprintf(stderr, "tree verification: %d nodes beyond the chain (chain %d), temperature %.2f, width %d, depth %d\n",
                 opts_.tree_nodes, opts_.tree_chain, opts_.tree_temp, opts_.tree_width, opts_.tree_max_depth);
  if (opts_.tree_nodes > 0 && opts_.tree_rows > 0)
    std::fprintf(stderr, "tree verification: one stream %d rows (RAGON_TREE_ROWS)\n",
                 std::min(opts_.draft_block, opts_.tree_chain + 1) + tree_nodes_for(1, opts_.draft_block));
  if (opts_.tree_nodes > 0 && (opts_.tree_batch_rows[0] > 0 || opts_.tree_batch_rows[1] > 0 || opts_.tree_batch_rows[2] > 0))
    std::fprintf(stderr, "tree verification: batch shares %d,%d,%d rows for 2,3,4 sequences (RAGON_TREE_BATCH)\n",
                 opts_.tree_batch_rows[0], opts_.tree_batch_rows[1], opts_.tree_batch_rows[2]);
}

void Engine::alloc_sparse_head() {
  // BACKLOG 19: the drafter's context-aware sparse head, on by default where its file is beside the drafter.
  if (const char* e = std::getenv("RAGON_DRAFT_HEAD")) opts_.draft_head = e;
  if (const char* e = std::getenv("RAGON_SPARSE_HEAD_DIR")) opts_.sparse_head_dir = e;
  if (opts_.draft_head == "full") return;
  if (opts_.draft_head != "sparse") throw std::runtime_error("the drafter's head is full or sparse, not " + opts_.draft_head);
  auto env_i = [](const char* n, int& v) { if (const char* e = std::getenv(n)) v = std::atoi(e); };
  auto env_d = [](const char* n, double& v) { if (const char* e = std::getenv(n)) v = std::atof(e); };
  env_i("RAGON_SH_DYNAMIC", opts_.sparse_head_dynamic);
  env_i("RAGON_SH_CONTEXT", opts_.sparse_head_context);
  env_i("RAGON_SH_WINDOW", opts_.sparse_head_window);
  env_d("RAGON_SH_HI", opts_.sparse_head_hi);
  env_d("RAGON_SH_LO", opts_.sparse_head_lo);
  env_d("RAGON_SH_ACCEPT_FLOOR", opts_.sparse_head_accept_floor);
  opts_.sparse_head_window = std::clamp(opts_.sparse_head_window, 1, 4096);
  opts_.sparse_head_context = std::max(0, opts_.sparse_head_context);
  opts_.sparse_head_dynamic = std::max(0, opts_.sparse_head_dynamic);
  const ModelConfig& c = model_->config();
  const int V = c.vocab, H = c.hidden;
  const std::string dir = opts_.sparse_head_dir.empty() ? opts_.draft_dir + "/sparse-head" : opts_.sparse_head_dir;
  // A missing or unusable file never stops the engine: the drafter then keeps the full head, said in one line.
  std::unique_ptr<ragon::Checkpoint> ck;
  const TensorView *usp = nullptr, *vtp = nullptr, *fixedp = nullptr;
  try {
    ck = std::make_unique<ragon::Checkpoint>(dir);
    usp = &ck->get("us"), vtp = &ck->get("vt"), fixedp = &ck->get("fixed");
    const TensorView &us = *usp, &vt = *vtp, &fixed = *fixedp;
    if (us.dtype != "BF16" || us.shape.size() != 2 || us.shape[0] != V || us.shape[1] != 256 || vt.dtype != "BF16" ||
        vt.shape.size() != 2 || vt.shape[1] != H || vt.shape[0] != us.shape[1] || fixed.dtype != "I32")
      throw std::runtime_error("unexpected tensors (us [vocab][256] and vt [256][hidden] BF16, fixed I32)");
    if (model_->lm_head().N != V || model_->lm_head().K != H) throw std::runtime_error("the LM head's shape");
    if (H % 1024 != 0) throw std::runtime_error("a hidden size that is not a multiple of 1,024 (bf16_rows)");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "drafter head: full (no sparse head from %s: %s)\n", dir.c_str(), e.what());
    return;
  }
  const TensorView &us = *usp, &vt = *vtp, &fixed = *fixedp;
  sh_rank_ = static_cast<int>(us.shape[1]);
  auto put = [&](const TensorView& t) {
    uint8_t* d = alloc<uint8_t>(t.bytes);
    check(gpu::memcpy_sync(d, t.data, t.bytes, gpu::kH2D), "sparse head upload");
    loadprof::record("sparse head", d, t.bytes);
    return d;
  };
  sh_us_ = reinterpret_cast<gpu::bf16*>(put(us));
#if defined(RAGON_BACKEND_HIP)
  // RAGON_SH_US8=1 (HIP, default off): an INT8 copy of US for the approximate scores, symmetric per row (scale =
  // max |u| / 127), so the selection streams half the bytes; the gathered rows' logits stay exact.
  if (const char* e = std::getenv("RAGON_SH_US8"); e && std::atoi(e) != 0) {
    const int R = sh_rank_;
    std::vector<int8_t> q(size_t(V) * R);
    std::vector<float> sc(V);
    for (int n = 0; n < V; ++n) {
      float u[256], mx = 0.f;
      for (int k = 0; k < R; ++k) {
        uint16_t b;
        std::memcpy(&b, us.data + (size_t(n) * R + k) * 2, 2);
        const uint32_t w = uint32_t(b) << 16;
        std::memcpy(&u[k], &w, 4);
        mx = std::max(mx, std::fabs(u[k]));
      }
      sc[n] = mx / 127.f;
      const float inv = mx > 0.f ? 127.f / mx : 0.f;
      for (int k = 0; k < R; ++k) q[size_t(n) * R + k] = static_cast<int8_t>(std::clamp(std::lrint(u[k] * inv), -127L, 127L));
    }
    sh_us8_ = reinterpret_cast<int8_t*>(alloc<uint8_t>(q.size()));
    sh_us8s_ = alloc<float>(sc.size());
    check(gpu::memcpy_sync(sh_us8_, q.data(), q.size(), gpu::kH2D), "sparse head us8 upload");
    check(gpu::memcpy_sync(sh_us8s_, sc.data(), sc.size() * 4, gpu::kH2D), "sparse head us8 upload");
    std::fprintf(stderr, "sparse head: INT8 US for the approximate scores (RAGON_SH_US8)\n");
  }
#endif
  sh_vt_ = reinterpret_cast<gpu::bf16*>(put(vt));
  sh_fixed_.assign(V, 0);
  const int nf = static_cast<int>(fixed.numel());
  for (int i = 0; i < nf; ++i) {
    int id;
    std::memcpy(&id, fixed.data + 4 * size_t(i), 4);
    if (id >= 0 && id < V && !sh_fixed_[id]) sh_fixed_[id] = 1, ++sh_nfixed_;
  }
  // The capacity: the fixed rows, the session's context rows (at most sparse_head_context), the chosen ones and their
  // ties, so the clamp (which drops the highest ids) never bites in practice. Columns past a step's count cost little:
  // their GEMM blocks leave at once and the top 16 reads them as -inf. A batched draft selects per sequence.
  const long cap = long(sh_nfixed_) + long(opts_.sparse_head_context) + opts_.sparse_head_dynamic + 256;
  sh_cap_ = static_cast<int>(std::min<long>((cap + 31) / 32 * 32, (V + 31) / 32 * 32));
  sh_p_ = alloc<float>(size_t(kernels::kMaxStreamRows) * sh_rank_);
  sh_scratch_ = alloc<uint8_t>(kernels::sparse_head_scratch_bytes(V));
  // Zeroed once: on HIP sparse_head_select relies on its histogram bins starting zero (find_kernel clears them).
  {
    const std::vector<uint8_t> zero(kernels::sparse_head_scratch_bytes(V), 0);
    check(gpu::memcpy_sync(sh_scratch_, zero.data(), zero.size(), gpu::kH2D), "sparse head scratch");
  }
  sh_rows_ = alloc<int>(V);
  sh_nrows_ = alloc<int>(1);
  sh_ids_dev_ = alloc<int>(kShMarkMax);
  sh_xtmp_ = alloc<float>(size_t(kernels::kMaxStreamRows) * H);
  for (Session& s : sessions_) {
    s.sh_mask = alloc<uint8_t>(V);
    s.sh_dirty = true;
  }
  sparse_head_ = true;
  std::fprintf(stderr,
               "drafter head: sparse, %d fixed + up to %d context + %d chosen rows per step (rank %d, at most %d); full "
               "head above %.3f of the last %d tokens outside them, sparse again below %.3f%s\n",
               sh_nfixed_, opts_.sparse_head_context, opts_.sparse_head_dynamic, sh_rank_, sh_cap_, opts_.sparse_head_hi,
               opts_.sparse_head_window, opts_.sparse_head_lo,
               opts_.sparse_head_accept_floor > 0
                   ? (", or below " + std::to_string(opts_.sparse_head_accept_floor) + " tokens per step").c_str()
                   : "");
}

bool Engine::sparse_head_sync(Session& s) {
  if (!sparse_head_) return false;
  const int V = model_->config().vocab, W = opts_.sparse_head_window;
  const std::vector<int>& h = s.history;
  bool upload = false;
  if (s.sh_dirty || h.size() < s.sh_synced) {  // a new history: the fixed list alone, the window empty
    s.sh_seen = sh_fixed_;
    s.sh_ctx = 0;
    s.sh_synced = 0;
    s.sh_win.assign(W, 0);
    s.sh_win_pos = s.sh_win_n = s.sh_novel = 0;
    s.sh_full = true;
    s.sh_cool_until = 0;
    s.sh_acc_ema = -1;
    s.sh_dirty = false;
    upload = true;
  } else if (s.sh_rewin) {  // a new turn: the window and the head decided again from the tokens that follow the cut
    s.sh_win.assign(W, 0);
    s.sh_win_pos = s.sh_win_n = s.sh_novel = 0;
    s.sh_full = true;
    s.sh_cool_until = 0;
    s.sh_acc_ema = -1;
  }
  s.sh_rewin = false;
  // The acceptance floor's input: the last step's tokens, if it drafted with the sparse head.
  if (s.sh_last_sparse && s.spec.steps == s.sh_last_steps + 1) {
    const double a = double(s.spec.accepted - s.sh_last_acc) + 1;
    s.sh_acc_ema = s.sh_acc_ema < 0 ? a : s.sh_acc_ema * (15.0 / 16) + a / 16;
  }
  s.sh_last_steps = s.spec.steps;
  s.sh_last_acc = s.spec.accepted;
  // The tokens since the last draft (the prompt's at the first): each new one joins the context (up to its cap) and
  // counts as outside the selection in the window.
  std::vector<int> fresh;
  for (size_t i = s.sh_synced; i < h.size(); ++i) {
    const int t = h[i];
    if (t < 0 || t >= V) continue;
    const uint8_t novel = s.sh_seen[t] ? 0 : 1;
    if (novel && s.sh_ctx < opts_.sparse_head_context) {
      s.sh_seen[t] = 1;
      ++s.sh_ctx;
      if (!upload) fresh.push_back(t);
    }
    s.sh_novel += novel - s.sh_win[s.sh_win_pos];
    s.sh_win[s.sh_win_pos] = novel;
    s.sh_win_pos = (s.sh_win_pos + 1) % W;
    s.sh_win_n = std::min(s.sh_win_n + 1, W);
  }
  s.sh_synced = h.size();
  if (upload || fresh.size() > size_t(kShMarkMax)) {
    check(gpu::memcpy_async(s.sh_mask, s.sh_seen.data(), V, gpu::kH2D, stream_), "sparse head mask");
  } else if (!fresh.empty()) {
    check(gpu::memcpy_async(sh_ids_dev_, fresh.data(), fresh.size() * sizeof(int), gpu::kH2D, stream_),
          "sparse head ids");
    kernels::sparse_head_mark(s.sh_mask, sh_ids_dev_, static_cast<int>(fresh.size()), stream_);
  }
  // The fallback, with hysteresis: the full head while the window holds too few tokens or too many new ones.
  const double share = s.sh_win_n ? double(s.sh_novel) / s.sh_win_n : 1.0;
  const bool was_full = s.sh_full;
  if (s.sh_win_n < std::min(W, 16)) s.sh_full = true;
  else if (!s.sh_full && share > opts_.sparse_head_hi) s.sh_full = true;
  else if (s.sh_full && share < opts_.sparse_head_lo && h.size() >= s.sh_cool_until) s.sh_full = false;
  if (!s.sh_full && opts_.sparse_head_accept_floor > 0 && s.sh_acc_ema >= 0 &&
      s.sh_acc_ema < opts_.sparse_head_accept_floor) {
    s.sh_full = true;
    s.sh_cool_until = h.size() + W;
    s.sh_acc_ema = -1;
  }
  if (s.sh_full && !was_full) ++s.spec.sparse_fallbacks;
  static const bool verbose = [] { const char* e = std::getenv("RAGON_SH_VERBOSE"); return e && std::atoi(e); }();
  if (verbose && s.sh_full != was_full)
    std::fprintf(stderr, "drafter head: %s at token %zu (%.3f of the last %d new, %d context rows, ema %.2f)\n",
                 s.sh_full ? "full" : "sparse", h.size(), share, s.sh_win_n, s.sh_ctx, s.sh_acc_ema);
  return !s.sh_full;
}

void Engine::draft_head(int n, int E, const uint8_t* const* masks) {
  const ModelConfig& c = model_->config();
  const DraftConfig& d = draft_->config();
  const int K16 = d.selector_top_k;
  const Fp4Weight& lm = model_->lm_head();
  bool any_sparse = false;
  for (int i = 0; i < n; ++i) any_sparse |= masks && masks[i];
  if (!any_sparse) {  // the full head over every row, as before the sparse head (BACKLOG 19)
    linear_fp4(lm, dh_, n * E, dlogits_);
    kernels::topk_rows(dlogits_, n * E, c.vocab, K16, topk_scratch_, dunary_, dcand_, stream_);
    return;
  }
  // Each sequence as it is drafted alone: its own selection, or the full head for a session in fallback.
  kernels::SparseHeadBufs b;
  b.w = lm.w, b.table = lm.table, b.raw = lm.scales, b.scale2 = lm.scale2, b.N = c.vocab, b.K = d.hidden;
  b.us8 = sh_us8_, b.us8s = sh_us8s_;
  b.us = sh_us_, b.vt = sh_vt_, b.R = sh_rank_, b.dynamic = opts_.sparse_head_dynamic, b.cap = sh_cap_;
  b.p = sh_p_, b.scratch = sh_scratch_, b.rows = sh_rows_, b.nrows = sh_nrows_, b.xtmp = sh_xtmp_;
  b.xh = xh_, b.xinv = xinv_, b.logits = dlogits_, b.topk_scratch = topk_scratch_;
  kernels::draft_head_rows(b, dh_, n, E, masks, K16, dunary_, dcand_, stream_);
}

int Engine::tree_nodes_for(int nd, int B) const {
  if (opts_.tree_nodes <= 0) return 0;  // the tree is off: the knobs below do not turn it on
  const int chain = std::min(B, opts_.tree_chain + 1);
  const int rows = nd <= 1 ? opts_.tree_rows : nd <= 4 ? opts_.tree_batch_rows[nd - 2] : 0;
  return rows > chain ? rows - chain : opts_.tree_nodes;
}

bool Engine::tree_step(const Session& s, bool use_lookup, bool want_logits, int B, int nodes) const {
  const int rows = std::min(B, opts_.tree_chain + 1) + nodes;
  // A constrained session (structured output) takes its tree too: walk_tree masks every node's row.
  return nodes > 0 && !use_lookup && !want_logits && B == opts_.draft_block &&
         rows <= kernels::kMaxSeqRows && s.pos + rows <= opts_.max_context;
}

bool Engine::can_speculate(const SamplingParams& p) const {
  // Sampling needs the target's whole truncated distribution from the top 64 logits.
  return draft_ && (p.temperature <= 0.f || (p.top_k > 0 && p.top_k <= 64));
}

void Engine::count_plain(int session, const SamplingParams& p) {
  if (!draft_) return;
  SpecStats& spec = sessions_.at(session).spec;
  ++(can_speculate(p) ? spec.plain_fanout : spec.plain_sampling);
}

void Engine::set_step_graphs(bool on) {
  settle_tail();  // RAGON_COMMIT_NOSYNC: the last speculate's commit, unsynced
  if (!on) clear_graphs();
  graphs_ = on && graphs_allowed_;
}

// A capture that failed leaves its slot empty. Destroying none is an error that stays the runtime's last one, and the next
// launch's check would end its request with it.
static void destroy_graph(gpu::GraphExec g) {
  if (g) gpu::graph_exec_destroy(g);
}

void Engine::clear_graphs() {
  // A replay may still run there. A failed wait is not reported here, and the next check must not see it.
  if (commit_stream_ && gpu::stream_sync(commit_stream_) != gpu::kSuccess) (void)gpu::last_error();
  for (Session& s : sessions_) clear_session_graphs(s);
  for (auto& [order, bg] : batch_graphs_) {
    destroy_graph(bg.draft);
    for (auto& [k, g] : bg.draft_sparse) destroy_graph(g);
    for (auto& [k, g] : bg.verify) destroy_graph(g);
  }
  batch_graphs_.clear();
}

void Engine::clear_session_graphs(Session& s) {
  // A replay may still run there. A failed wait is not reported here, and the next check must not see it.
  if (commit_stream_ && gpu::stream_sync(commit_stream_) != gpu::kSuccess) (void)gpu::last_error();
  destroy_graph(s.draft_graph);
  s.draft_graph = nullptr;
  destroy_graph(s.draft_graph_sparse);
  s.draft_graph_sparse = nullptr;
  for (auto& [k, g] : s.verify_graphs) destroy_graph(g);
  s.verify_graphs.clear();
  for (auto& [k, g] : s.tree_verify_graphs) destroy_graph(g);
  s.tree_verify_graphs.clear();
  for (auto& [k, g] : s.masked_verify_graphs) destroy_graph(g);
  s.masked_verify_graphs.clear();
  for (gpu::GraphExec g : s.commit_graphs) destroy_graph(g);
  s.commit_graphs.clear();
  for (auto& [k, g] : s.batch_commit_graphs) destroy_graph(g);
  s.batch_commit_graphs.clear();
  for (auto& [k, g] : s.state_commit_graphs) destroy_graph(g);
  s.state_commit_graphs.clear();
}

gpu::GraphExec Engine::capture(const std::function<void()>& body, gpu::Stream st) {
  gpu::Graph graph = nullptr;
  // Thread-local: ragon-serve's other threads may make CUDA calls while the worker captures.
  check(gpu::capture_begin(st, gpu::kCaptureThreadLocal), "begin capture");
  use_dev_pos_ = true;
  try {
    body();
  } catch (...) {
    use_dev_pos_ = false;
    gpu::capture_end(st, &graph);  // ends the invalidated capture
    if (graph) gpu::graph_destroy(graph);
    gpu::last_error();
    throw;
  }
  use_dev_pos_ = false;
  check(gpu::capture_end(st, &graph), "end capture");
  gpu::GraphExec exec = nullptr;
  const gpu::Error e = gpu::graph_instantiate(&exec, graph, fork_ >= 2 ? gpu::kGraphNodePriority : 0);
  gpu::graph_destroy(graph);
  check(e, "graph instantiate");
  return exec;
}

#if defined(RAGON_BACKEND_HIP)
namespace kernels {  // launch_log_hip.cu (RAGON_LAUNCH_LOG=1): a graph launch is timed as one launch under its name
bool launch_log_enabled();
void* launch_log_begin(gpu::Stream s);
void launch_log_end(void* h, const char* what, gpu::Stream s);
}  // namespace kernels
#endif

void Engine::run_graph(gpu::GraphExec& slot, const char* what, const std::function<void()>& body,
                       gpu::Stream st) {
  if (!st) st = stream_;
  if (graphs_ && !slot) {
    try {
      const auto t0 = std::chrono::steady_clock::now();
      slot = capture(body, st);
#if defined(RAGON_BACKEND_HIP)
      if (kernels::launch_log_enabled())
        std::fprintf(stderr, "launch log: captured the %s graph in %.3f s\n", what,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
#else
      (void)t0;
#endif
    } catch (const std::exception& e) {
      std::fprintf(stderr, "step graphs off: capturing the %s failed: %s\n", what, e.what());
      clear_graphs();
      graphs_ = false;
    }
  }
  if (graphs_ && slot) {
    NvtxRange range(what);  // the same names as the eager ranges, so a trace attributes graph kernels alike
#if defined(RAGON_BACKEND_HIP)
    void* h = kernels::launch_log_enabled() ? kernels::launch_log_begin(st) : nullptr;
    check(gpu::graph_launch(slot, st), what);
    if (h) kernels::launch_log_end(h, what, st);
#else
    check(gpu::graph_launch(slot, st), what);
#endif
    return;
  }
  body();
}

void Engine::commit(int row0, int n, gpu::Stream st, float* out) {
  const ModelConfig& c = model_->config();
  const size_t C = c.lin_conv_channels(), r0 = row0;
  for (int li = 0; li < c.layers; ++li) {
    const LayerWeights& L = model_->layers()[li];
    if (L.full) continue;  // the verify already wrote the KV; rows past pos + n are overwritten later
    const int slot = layer_slot_[li];
    // The conv window advances over the accepted rows' raw inputs, the recurrence over their conv outputs.
    // In a batch the sequence's rows start at row0; the conv runs in place over its own rows only.
    kernels::gdn_conv(v_pre_[slot] + r0 * C, s_->conv[slot], L.conv, n, c.lin_conv_channels(), st);
    kernels::gdn_recurrent(v_post_[slot] + r0 * C, v_g_[slot] + r0 * c.lin_v_heads, v_beta_[slot] + r0 * c.lin_v_heads,
                           s_->gdn[slot], s_->gdn[slot], out, n, c.lin_k_heads, c.lin_v_heads, st);
  }
}

void Engine::draft_context(int rows, int cap_row0, const gpu::bf16* src) {
  const DraftConfig& d = draft_->config();
  const gpu::bf16* x = src ? src : cap_ + size_t(cap_row0) * cap_stride_;  // src: rows gathered elsewhere
  // fc over the concatenated target features (already BF16), then the hidden norm. The context goes
  // straight to each layer's K and V: no input norm, no convolution (SGLang's prepare_context_hidden_for_kv).
  // A prefill's rows (quantized_) always take the BF16 GEMM, as the target's projections take the prefill path
  // whatever the chunk's size: a prompt's last few rows (a chunk of <= 32) must give the drafter the context a larger
  // chunk gives them, or the speculative continuation depends on the chunking (--chunk-check).
  const Fp4Weight& fc4 = draft_->fc4();
  if (!quantized(rows) && fc4.w) {  // BACKLOG 33: the NVFP4 copy on the rows path
    kernels::bf16_to_half_rows(x, rows, fc4.K, xh_fc_, xinv_, stream_);
    kernels::stream_gemm_nvfp4(xh_fc_, xinv_, rows, fc4.w, fc4.table, fc4.scale2, dctx_, fc4.N, fc4.K, stream_);
  } else if (!quantized(rows))
    kernels::bf16_rows_bf16in(x, rows, draft_->fc().w, dctx_, d.hidden, cap_stride_,
                              stream_);
  else
    kernels::gemm_bf16(x, rows, draft_->fc().w, dctx_, d.hidden, cap_stride_,
                       stream_);
  kernels::rmsnorm(dctx_, draft_->hidden_norm(), dctx_, rows, d.hidden, d.eps, false, stream_);
}

void Engine::draft_materialize(int rows, kernels::DevPos pos0, int cap_row0) {
  if (rows <= 0) return;
  const DraftConfig& d = draft_->config();
  const int dkv = d.kv_heads * d.head_dim;
  draft_context(rows, cap_row0);
  Session* const self[1] = {s_};
  const int nrows[1] = {rows};
  const kernels::LoraRows lrows = lora_draft_rows(self, nrows);  // LORA §3: the session's adapter on k and v
  kernels::LoraOuts kv;
  kv.y[1] = dk_;
  kv.y[2] = dv_;
  kv.ld[1] = kv.ld[2] = dkv;
  for (int l = 0; l < d.layers; ++l) {
    const DraftLayer& L = draft_->layers()[l];
    linear_fp4_multi({{&L.k, dk_}, {&L.v, dv_}}, dctx_, rows);
    lora_draft_site(lrows, l, LoraSite::Qkv, dctx_, d.hidden, rows, kv);
    kernels::draft_qk_rope(dk_, rows, d.kv_heads, dkv, L.k_norm, pos0, d.rope_theta, d.eps, stream_);
    kernels::draft_store_kv(dk_, dv_, rows, dkv, pos0, s_->dkc[l], s_->dvc[l], ring_, stream_);
  }
}

void Engine::draft_materialize_seqs(std::span<Session* const> seqs) {
  const int n = static_cast<int>(seqs.size());
  if (n == 0) return;
  if (n > kernels::kMaxSeqs || quantized(n)) throw std::runtime_error("draft_materialize_seqs: more rows than a pass");
  const DraftConfig& d = draft_->config();
  const int dkv = d.kv_heads * d.head_dim;
  // Every step of the rows path is row-invariant (the stream GEMMs, the norm, the per-row rope and store), so row i
  // here is bit-for-bit what draft_materialize(1, pos_i, i) computes alone (--batch-check compares the drafts after).
  draft_context(n, 0);
  kernels::SeqBatch sb;
  sb.n = n;
  std::vector<int> ones(static_cast<size_t>(n), 1);
  for (int i = 0; i < n; ++i) {
    sb.row0[i] = i;
    sb.pos[i] = seqs[static_cast<size_t>(i)]->pos;
  }
  sb.row0[n] = n;
  const kernels::LoraRows lrows = lora_draft_rows(seqs, ones);
  kernels::LoraOuts kv;
  kv.y[1] = dk_;
  kv.y[2] = dv_;
  kv.ld[1] = kv.ld[2] = dkv;
  for (int l = 0; l < d.layers; ++l) {
    const DraftLayer& L = draft_->layers()[l];
    linear_fp4_multi({{&L.k, dk_}, {&L.v, dv_}}, dctx_, n);
    lora_draft_site(lrows, l, LoraSite::Qkv, dctx_, d.hidden, n, kv);
    kernels::draft_qk_rope_seqs(dk_, d.kv_heads, dkv, L.k_norm, sb, d.rope_theta, d.eps, stream_);
    kernels::SeqPtrs<gpu::bf16> kc, vc;
    for (int i = 0; i < n; ++i) {
      kc.p[i] = seqs[static_cast<size_t>(i)]->dkc[l];
      vc.p[i] = seqs[static_cast<size_t>(i)]->dvc[l];
    }
    kernels::draft_store_kv_seqs(dk_, dv_, dkv, kc, vc, ring_, sb, stream_);
  }
}

bool Engine::draft_materialize_rows(std::span<Session* const> seqs, std::span<const int> row0,
                                    std::span<const int> rows) {
  const int n = static_cast<int>(seqs.size());
  if (n == 0 || n > kernels::kMaxSeqs || !cap_gather_) return false;
  int K = 0;
  for (int i = 0; i < n; ++i) {
    if (rows[i] < 1) return false;
    K += rows[i];
  }
  // One pass: the rows path (<= 64 rows, never quantized) and one drafter's rings (MULTI_DRAFTER §2.3).
  if (K > kernels::kMaxStreamRows) return false;
  for (const Session* s : seqs)
    if (s->drafter != seqs[0]->drafter) return false;
  bind_session(seqs[0]);
  if (cap_gather_stride_ < cap_stride_) return false;
  NvtxRange range("commit");
  quantized_ = false;
  const DraftConfig& d = draft_->config();
  const int dkv = d.kv_heads * d.head_dim;
  kernels::SeqBatch sb;
  sb.n = n;
  for (int i = 0, at = 0; i < n; at += rows[i], ++i) {
    sb.row0[i] = at;
    sb.pos[i] = seqs[static_cast<size_t>(i)]->pos;
    sb.rdelta[i] = seqs[static_cast<size_t>(i)]->rope_delta;
    sb.row0[i + 1] = at + rows[i];
  }
  // Sequence i's accepted rows (cap_ rows row0[i] ..) become the rows sb.row0[i] .. of one contiguous block; runs that
  // are already adjacent in cap_ go as one copy.
  for (int i = 0; i < n;) {
    int j = i + 1;
    while (j < n && row0[j] == row0[j - 1] + rows[j - 1]) ++j;
    check(gpu::memcpy_async(cap_gather_ + size_t(sb.row0[i]) * cap_stride_, cap_ + size_t(row0[i]) * cap_stride_,
                          size_t(sb.row0[j] - sb.row0[i]) * cap_stride_ * sizeof(gpu::bf16),
                          gpu::kD2D, stream_),
          "commit gather");
    i = j;
  }
  // Every step of the rows path is row-invariant (as in draft_materialize_seqs), so the ring slots come out as each
  // sequence's draft_materialize(rows[i], pos_i, row0[i]) leaves them (RAGON_COMMIT_DRAFT_BATCH=2 compares them).
  draft_context(K, 0, cap_gather_);
  const kernels::LoraRows lrows = lora_draft_rows(seqs, rows);
  kernels::LoraOuts kv;
  kv.y[1] = dk_;
  kv.y[2] = dv_;
  kv.ld[1] = kv.ld[2] = dkv;
  for (int l = 0; l < d.layers; ++l) {
    const DraftLayer& L = draft_->layers()[l];
    linear_fp4_multi({{&L.k, dk_}, {&L.v, dv_}}, dctx_, K);
    lora_draft_site(lrows, l, LoraSite::Qkv, dctx_, d.hidden, K, kv);
    kernels::draft_qk_rope_seqs(dk_, d.kv_heads, dkv, L.k_norm, sb, d.rope_theta, d.eps, stream_);
    kernels::SeqPtrs<gpu::bf16> kc, vc;
    for (int i = 0; i < n; ++i) {
      kc.p[i] = seqs[static_cast<size_t>(i)]->dkc[l];
      vc.p[i] = seqs[static_cast<size_t>(i)]->dvc[l];
    }
    kernels::draft_store_kv_seqs(dk_, dv_, dkv, kc, vc, ring_, sb, stream_);
  }
  commit_draft_passes_ += 1;
  commit_draft_rows_ += K;
  if (commit_draft_batch_ < 2) return true;
  // RAGON_COMMIT_DRAFT_BATCH=2: the ring slots just written, then each sequence's own commit over them; they must match
  // byte for byte.
  const size_t slot_bytes = size_t(dkv) * sizeof(gpu::bf16);
  auto ring_rows = [&](std::vector<unsigned char>& out) {
    out.resize(size_t(K) * d.layers * 2 * slot_bytes);
    size_t o = 0;
    for (int i = 0; i < n; ++i)
      for (int l = 0; l < d.layers; ++l)
        for (int r = 0; r < rows[i]; ++r) {
          const size_t slot = size_t((sb.pos[i] + r) % ring_) * dkv;
          check(gpu::memcpy_async(out.data() + o, seqs[static_cast<size_t>(i)]->dkc[l] + slot, slot_bytes,
                                gpu::kD2H, stream_), "commit check");
          check(gpu::memcpy_async(out.data() + o + slot_bytes, seqs[static_cast<size_t>(i)]->dvc[l] + slot, slot_bytes,
                                gpu::kD2H, stream_), "commit check");
          o += 2 * slot_bytes;
        }
    check(gpu::stream_sync(stream_), "commit check");
  };
  std::vector<unsigned char> batched, own;
  ring_rows(batched);
  for (int i = 0; i < n; ++i) {
    bind_session(seqs[static_cast<size_t>(i)]);
    quantized_ = false;
    draft_materialize(rows[i], kernels::DevPos(sb.pos[i]).with_rope(sb.rdelta[i], nullptr), row0[i]);
  }
  ring_rows(own);
  if (batched != own) {
    size_t at = 0;
    while (batched[at] == own[at]) ++at;
    throw std::runtime_error("RAGON_COMMIT_DRAFT_BATCH=2: the batched drafter commit differs from the per-sequence one "
                             "(" + std::to_string(n) + " sequences, " + std::to_string(K) + " rows, first byte " +
                             std::to_string(at) + ")");
  }
  commit_draft_checked_ += 1;
  bind_session(seqs[0]);
  return true;
}

void Engine::linear_draft_kproj(const Bf16Weight& w, const Fp4Weight& w4, const float* x, int M, float* y) {
  if (!w4.w) return linear_bf16_drafter(w, x, M, y);
  // Without the BF16 original only the rows path is there; a drafter pass never has more rows (pin_->draft_ids).
  if (M > kernels::kMaxStreamRows) throw std::runtime_error("the drafter's NVFP4 conv projection over > 64 rows");
  kernels::to_half_rows(x, M, w4.K, xh_, xinv_, stream_);
  kernels::stream_gemm_nvfp4(xh_, xinv_, M, w4.w, w4.table, w4.scale2, y, w4.N, w4.K, stream_);
}

void Engine::draft_launch(int B, bool sparse) {
  NvtxRange range("draft");
  // The drafter's block always takes the rows path. quantized_ is whatever the last forward() left: after a
  // prefill it is set, which made the first draft after each prompt take the quantized prefill path (and a
  // draft graph captured on that step would have kept it for every later step).
  quantized_ = false;
  const ModelConfig& c = model_->config();
  const DraftConfig& d = draft_->config();
  const int H = d.hidden, E = B - 1, dq = d.heads * d.head_dim, dkv = d.kv_heads * d.head_dim;
  const int K16 = d.selector_top_k;
  if (!gpu::hollow_io(1))
    check(gpu::memcpy_async(ids_dev_, pin_->draft_ids, B * sizeof(int), gpu::kH2D, stream_), "draft ids");
  kernels::embed(model_->embed(), ids_dev_, B, H, dres_, stream_);
  Session* const self[1] = {s_};
  const int nrows[1] = {B};
  const kernels::LoraRows lrows = lora_draft_rows(self, nrows);  // LORA §3: the session's adapter on q, k, v and o
  kernels::LoraOuts qkv, o;
  qkv.y[0] = dq_;
  qkv.y[1] = dk_;
  qkv.y[2] = dv_;
  qkv.ld[0] = dq;
  qkv.ld[1] = qkv.ld[2] = dkv;
  o.y[0] = dh2_;
  o.ld[0] = H;
  for (int l = 0; l < d.layers; ++l) {
    const DraftLayer& L = draft_->layers()[l];
    // Pre-norm with the residual added in (SGLang's fused add + RMSNorm); the drafter's norms are plain.
    if (l > 0) kernels::add_inplace(dres_, dout_, B * H, stream_);
    kernels::rmsnorm(dres_, L.input_norm, dh_, B, H, d.eps, false, stream_);
    // Attention wrapped in the grouped conv: input side 0, output side 1, one kernel projection.
    linear_draft_kproj(L.attn_kproj, L.attn_kproj4, dh_, B, dcoef_);
    kernels::grouped_conv(dh_, dcoef_, L.attn_base, 0, dh2_, B, H, d.conv_groups, B, stream_);
    linear_fp4_multi({{&L.q, dq_}, {&L.k, dk_}, {&L.v, dv_}}, dh2_, B);
    lora_draft_site(lrows, l, LoraSite::Qkv, dh2_, H, B, qkv);
    kernels::draft_qk_rope(dq_, B, d.heads, dq, L.q_norm, dpos(), d.rope_theta, d.eps, stream_);
    kernels::draft_qk_rope(dk_, B, d.kv_heads, dkv, L.k_norm, dpos(), d.rope_theta, d.eps, stream_);
    kernels::draft_attention(dq_, s_->dkc[l], s_->dvc[l], ring_, dk_, dv_, dpos(), B, d.sliding_window - 1, d.heads,
                             d.kv_heads, dattn_, stream_);
    linear_fp4(L.o, dattn_, B, dh2_);
    lora_draft_site(lrows, l, LoraSite::O, dattn_, dq, B, o);
    kernels::grouped_conv(dh2_, dcoef_, L.attn_base, 1, dout_, B, H, d.conv_groups, B, stream_);
    kernels::add_inplace(dres_, dout_, B * H, stream_);
    kernels::rmsnorm(dres_, L.post_norm, dh_, B, H, d.eps, false, stream_);
    // The MLP, wrapped the same way.
    linear_draft_kproj(L.mlp_kproj, L.mlp_kproj4, dh_, B, dcoef_);
    kernels::grouped_conv(dh_, dcoef_, L.mlp_base, 0, dh2_, B, H, d.conv_groups, B, stream_);
    linear_fp4_multi({{&L.gate, dg_}, {&L.up, du_}}, dh2_, B);
    kernels::silu_mul(dg_, du_, dg_, B * d.intermediate, stream_);
    linear_fp4(L.down, dg_, B, dh2_);
    kernels::grouped_conv(dh2_, dcoef_, L.mlp_base, 1, dout_, B, H, d.conv_groups, B, stream_);
  }
  kernels::add_inplace(dres_, dout_, B * H, stream_);
  // Drafted positions 1 .. B - 1: the final norm, the target's LM head (no target final norm), the top 16,
  // the selector's projection and lattice (its first predecessor, the anchor, read from ids_dev_[0]).
  kernels::rmsnorm(dres_ + H, draft_->norm(), dh_, E, H, d.eps, false, stream_);
  const uint8_t* mask = sparse ? s_->sh_mask : nullptr;
  draft_head(1, E, &mask);
  linear_bf16_drafter(draft_->selector_projection(), dh_, E, dhp_);
  kernels::selector_lattice(dhp_, dcand_, dunary_, draft_->predecessor_codebook(), draft_->successor_codebook(),
                            pin_->draft_ids[0], E, dscores_, stream_, ids_dev_);
  if (gpu::hollow_io(2)) return;
  check(gpu::memcpy_async(pin_->cand, dcand_, size_t(E) * K16 * sizeof(int), gpu::kD2H, stream_),
        "draft candidates");
  check(gpu::memcpy_async(pin_->scores, dscores_, size_t(E) * K16 * K16 * sizeof(float), gpu::kD2H,
                        stream_),
        "draft scores");
}

void Engine::draft_batch_launch(std::span<StepPlan> plans, int B, unsigned sparse) {
  NvtxRange range("draft");
  quantized_ = false;  // the rows path (see draft_launch)
  const ModelConfig& c = model_->config();
  const DraftConfig& d = draft_->config();
  const int n = static_cast<int>(plans.size()), R = n * B, H = d.hidden, E = B - 1, dq = d.heads * d.head_dim;
  const int dkv = d.kv_heads * d.head_dim, K16 = d.selector_top_k;
  // Every sequence's block of B rows, one after the other; sequence i at its own position (pos_dev_[i] in a graph).
  kernels::SeqBatch sb;
  sb.n = n;
  for (int i = 0; i < n; ++i) {
    sb.row0[i + 1] = (i + 1) * B;
    sb.pos[i] = plans[i].s->pos;
  }
  if (use_dev_pos_) sb.pos_dev = pos_dev_;
  check(gpu::memcpy_async(ids_dev_, pin_->draft_ids, R * sizeof(int), gpu::kH2D, stream_), "draft ids");
  kernels::embed(model_->embed(), ids_dev_, R, H, dres_, stream_);
  Session* seqs[kernels::kMaxSeqs] = {};
  int nrows[kernels::kMaxSeqs] = {};
  for (int i = 0; i < n; ++i) {
    seqs[i] = plans[i].s;
    nrows[i] = B;
  }
  // LORA §3: each sequence's adapter on its own block of rows (draft_launch's sites).
  const kernels::LoraRows lrows = lora_draft_rows(std::span(seqs, n), std::span(nrows, n));
  kernels::LoraOuts qkv, o;
  qkv.y[0] = dq_;
  qkv.y[1] = dk_;
  qkv.y[2] = dv_;
  qkv.ld[0] = dq;
  qkv.ld[1] = qkv.ld[2] = dkv;
  o.y[0] = dh2_;
  o.ld[0] = H;
  for (int l = 0; l < d.layers; ++l) {
    const DraftLayer& L = draft_->layers()[l];
    kernels::SeqPtrs<const gpu::bf16> kc, vc;
    for (int i = 0; i < n; ++i) {
      kc.p[i] = plans[i].s->dkc[l];
      vc.p[i] = plans[i].s->dvc[l];
    }
    // draft_launch's layer over R rows: the per-row kernels once, the grouped conv block-wise (its second tap
    // never crosses a block), RoPE and attention per sequence through sb.
    if (l > 0) kernels::add_inplace(dres_, dout_, R * H, stream_);
    kernels::rmsnorm(dres_, L.input_norm, dh_, R, H, d.eps, false, stream_);
    linear_draft_kproj(L.attn_kproj, L.attn_kproj4, dh_, R, dcoef_);
    kernels::grouped_conv(dh_, dcoef_, L.attn_base, 0, dh2_, R, H, d.conv_groups, B, stream_);
    linear_fp4_multi({{&L.q, dq_}, {&L.k, dk_}, {&L.v, dv_}}, dh2_, R);
    lora_draft_site(lrows, l, LoraSite::Qkv, dh2_, H, R, qkv);
    kernels::draft_qk_rope_seqs(dq_, d.heads, dq, L.q_norm, sb, d.rope_theta, d.eps, stream_);
    kernels::draft_qk_rope_seqs(dk_, d.kv_heads, dkv, L.k_norm, sb, d.rope_theta, d.eps, stream_);
    kernels::draft_attention_seqs(dq_, kc, vc, ring_, dk_, dv_, sb, d.sliding_window - 1, d.heads, d.kv_heads, dattn_,
                                  stream_);
    linear_fp4(L.o, dattn_, R, dh2_);
    lora_draft_site(lrows, l, LoraSite::O, dattn_, dq, R, o);
    kernels::grouped_conv(dh2_, dcoef_, L.attn_base, 1, dout_, R, H, d.conv_groups, B, stream_);
    kernels::add_inplace(dres_, dout_, R * H, stream_);
    kernels::rmsnorm(dres_, L.post_norm, dh_, R, H, d.eps, false, stream_);
    linear_draft_kproj(L.mlp_kproj, L.mlp_kproj4, dh_, R, dcoef_);
    kernels::grouped_conv(dh_, dcoef_, L.mlp_base, 0, dh2_, R, H, d.conv_groups, B, stream_);
    linear_fp4_multi({{&L.gate, dg_}, {&L.up, du_}}, dh2_, R);
    kernels::silu_mul(dg_, du_, dg_, R * d.intermediate, stream_);
    linear_fp4(L.down, dg_, R, dh2_);
    kernels::grouped_conv(dh2_, dcoef_, L.mlp_base, 1, dout_, R, H, d.conv_groups, B, stream_);
  }
  kernels::add_inplace(dres_, dout_, R * H, stream_);
  // Each sequence's drafted positions 1 .. B - 1, gathered to rows i * E .. of dh_ by its final norm; then the LM
  // head, the top 16 and the selector's projection over all n * E rows, and each sequence's lattice from its anchor.
  for (int i = 0; i < n; ++i)
    kernels::rmsnorm(dres_ + (size_t(i) * B + 1) * H, draft_->norm(), dh_ + size_t(i) * E * H, E, H, d.eps, false,
                     stream_);
  // BACKLOG 19: bit `i` of `sparse` set: sequence i drafts with the sparse head over its own session's mask, exactly
  // as it does alone; clear: the full head.
  const uint8_t* masks[kernels::kMaxSeqs] = {};
  for (int i = 0; i < n; ++i) masks[i] = (sparse >> i) & 1u ? plans[i].s->sh_mask : nullptr;
  draft_head(n, E, masks);
  linear_bf16_drafter(draft_->selector_projection(), dh_, n * E, dhp_);
  const int rank = d.selector_rank;
  for (int i = 0; i < n; ++i)
    kernels::selector_lattice(dhp_ + size_t(i) * E * rank, dcand_ + size_t(i) * E * K16, dunary_ + size_t(i) * E * K16,
                              draft_->predecessor_codebook(), draft_->successor_codebook(), pin_->draft_ids[i * B], E,
                              dscores_ + size_t(i) * E * K16 * K16, stream_, ids_dev_ + i * B);
  check(gpu::memcpy_async(pin_->cand, dcand_, size_t(n) * E * K16 * sizeof(int), gpu::kD2H, stream_),
        "draft candidates");
  check(gpu::memcpy_async(pin_->scores, dscores_, size_t(n) * E * K16 * K16 * sizeof(float), gpu::kD2H,
                        stream_),
        "draft scores");
}

void Engine::draft_propose(int anchor, int B, bool graph) {
  pin_->draft_ids[0] = anchor;
  for (int i = 1; i < B; ++i) pin_->draft_ids[i] = draft_->config().mask_token;
  StepSplit& ss = step_split();
  ss.mark(2, "draft: plan_fixed, pos");
  ss.record(0, stream_);
  const bool sparse = sparse_head_sync(*s_);  // BACKLOG 19: the head for this draft
  ss.mark(3, "draft: sparse_head_sync");
  if (graph) run_graph(sparse ? s_->draft_graph_sparse : s_->draft_graph, "draft", [&] { draft_launch(B, sparse); });
  else draft_launch(B, sparse);
  ss.record(1, stream_);
  ss.mark(4, "draft: launch issue");
  s_->sh_last_sparse = sparse;
  if (sparse) ++s_->spec.sparse_steps;
  check(gpu::stream_sync(stream_), "draft");
  tail_pending_ = false;  // the last step's unsynced commit ran before this draft on stream_
  ss.mark(5, "draft: sync wait");
  ss.span(6, "draft: GPU span (events)", 0, 1);
  // BACKLOG 19's offline input (bench/sparse_head): RAGON_DUMP_DRAFT_H=FILE appends each one-stream draft's rows' final
  // hidden states (E x hidden floats, the LM head's input) and their top-16 candidates (E x 16 ints).
  static FILE* dump = [] { const char* f = std::getenv("RAGON_DUMP_DRAFT_H"); return f ? std::fopen(f, "ab") : nullptr; }();
  static int64_t dump_left = [] { const char* n = std::getenv("RAGON_DUMP_DRAFT_H_STEPS"); return n ? int64_t(std::atol(n)) : int64_t{1} << 40; }();
  if (dump && dump_left-- > 0) {
    const int E = B - 1, H = draft_->config().hidden, K16 = draft_->config().selector_top_k;
    std::vector<float> h(size_t(E) * H);
    check(gpu::memcpy_sync(h.data(), dh_, h.size() * sizeof(float), gpu::kD2H), "dump");
    const int hdr[3] = {E, H, K16};
    std::fwrite(hdr, sizeof(int), 3, dump);
    std::fwrite(h.data(), sizeof(float), h.size(), dump);
    std::fwrite(pin_->cand, sizeof(int), size_t(E) * K16, dump);
    std::fflush(dump);
  }
}

void Engine::verify_launch(int V, int K, bool tree, bool masked) {
  const ModelConfig& c = model_->config();
  if (tree) {  // the tree's description (BACKLOG 26), read by the attention and DeltaNet kernels of this pass
    check(gpu::memcpy_async(tree_dev_, &pin_->tree[0], sizeof(kernels::TreeDesc), gpu::kH2D, stream_), "tree");
    tree_ = tree_dev_;
  }
  try {
    forward(pin_->rows, V, Pass::Verify);
  } catch (...) {
    tree_ = nullptr;
    throw;
  }
  tree_ = nullptr;
  if (masked) {  // structured output: each row's mask (plan_walk wrote mask_pin_'s first V rows), read in place
    kernels::topk_rows_masked(logits_dev_, V, c.vocab, K, mask_pin_, mask_words_, topk_scratch_, vals_dev_,
                              ids_out_dev_, stream_);
  } else {
    kernels::topk_rows(logits_dev_, V, c.vocab, K, topk_scratch_, vals_dev_, ids_out_dev_, stream_);
  }
  // The values too when greedy (V floats): the host checks them for NaN and inf after the step.
  check(gpu::memcpy_async(pin_->topk_vals, vals_dev_, size_t(V) * K * sizeof(float), gpu::kD2H, stream_),
        "topk");
  check(gpu::memcpy_async(pin_->topk_ids, ids_out_dev_, size_t(V) * K * sizeof(int), gpu::kD2H, stream_),
        "topk");
}

void Engine::commit_launch(int row0, int n) {
  NvtxRange range("commit");
  quantized_ = false;  // at most 32 rows: the rows path, whatever the last forward() left (see draft_launch)
  if (!commit_overlap_) commit(row0, n, stream_, core_);
  draft_materialize(n, dpos(), row0);  // the verify's target features of those rows
}

void Engine::commit_state_launch(int row0, int n, gpu::Stream st) {
  NvtxRange range("commit state");
  commit(row0, n, st, commit_core_);
}

// The DeltaNet replay of the active session's rows row0 .. row0 + n - 1 on commit_stream_ (graph or not), ordered
// after the verify that wrote their inputs (the host has synchronized stream_ since) and before the next pass.
void Engine::commit_state_async(int row0, int n, bool graph) {
  // Every replay queues on commit_stream_, so a batch's sequences replay in order and commit_done_ (recorded after
  // the last) covers them all.
  if (graph) run_graph(s_->state_commit_graphs[{row0, n}], "commit state", [&] { commit_state_launch(row0, n, commit_stream_); },
                       commit_stream_);
  else commit_state_launch(row0, n, commit_stream_);
  check(gpu::event_record(commit_done_, commit_stream_), "commit event");
  commit_pending_ = true;
}

void Engine::plan_begin(StepPlan& sp, int B) {
  Session& s = *sp.s;
  const SamplingParams& p = *sp.p;
  sp.greedy = p.temperature <= 0.f;
  sp.E = B - 1;
  if (p.seed != 0) s.rng.seed(p.seed + s.history.size());
  // 0. The context lookup: verified instead of the drafter's chain on a long verbatim match (auto), or
  // only recorded and scored later (shadow).
  if (opts_.lookup_mode > 0) {
    std::vector<int> seq(s.history);
    seq.push_back(sp.anchor);
    sp.lp = lookup_propose(seq, sp.E);
    // An image's ids (VISION §20.7) are never proposed: the proposal stops before the first.
    const int V = model_->config().vocab;
    auto bad = std::find_if(sp.lp.tokens.begin(), sp.lp.tokens.end(), [V](int t) { return t < 0 || t >= V; });
    sp.lp.tokens.erase(bad, sp.lp.tokens.end());
    if (sp.lp.tokens.empty()) sp.lp.match = 0;
  }
  // A constrained session's lookup chain is masked and cut at its first refused token (plan_fixed).
  sp.use_lookup = opts_.lookup_mode == 2 && !sp.lp.tokens.empty() && sp.lp.match >= opts_.lookup_min_match;
  sp.rows.assign(1, sp.anchor);
  if (sp.use_lookup) {
    sp.rows.insert(sp.rows.end(), sp.lp.tokens.begin(), sp.lp.tokens.end());
    sp.E = static_cast<int>(sp.lp.tokens.size());
  }
  sp.V = sp.E + 1;
  sp.K = sp.greedy ? 1 : p.top_k;
}

void Engine::plan_draft(StepPlan& sp, int B, bool graph) {
  // 1. Draft (the active session must be sp.s), and walk the selector's lattice (SGLang's sample_path).
  draft_propose(sp.anchor, B, graph);
  if (hidden_dump_file() && dump_file()) {  // RAGON_DUMP_HIDDEN: the drafted positions' normed hidden states and selector
    const auto& d = draft_->config();  // projections, for the acceptance probe (BACKLOG 26, follow-up 2b)
    const int E = B - 1;
    sp.hidden.resize(size_t(E) * d.hidden);
    sp.sel.resize(size_t(E) * d.selector_rank);
    check(gpu::memcpy_sync(sp.hidden.data(), dh_, sp.hidden.size() * sizeof(float), gpu::kD2H), "hidden dump");
    check(gpu::memcpy_sync(sp.sel.data(), dhp_, sp.sel.size() * sizeof(float), gpu::kD2H), "selector dump");
  }
  plan_walk(sp, B, pin_->cand, pin_->scores);
}

void Engine::plan_walk(StepPlan& sp, int B, const int* cand, const float* scores_host) {
  const SamplingParams& p = *sp.p;
  const int K16 = draft_->config().selector_top_k, E = sp.E;
  sp.cand.assign(cand, cand + size_t(E) * K16);
  sp.rows.resize(B);
  ChainWalk w;
  w.E = E;
  w.K = K16;
  w.cand = sp.cand.data();
  w.scores = scores_host;
  w.greedy = sp.greedy;
  w.temperature = p.temperature;
  if (sp.s->constraint) {  // structured output (core/walk.hpp)
    w.con = sp.s->constraint.get();
    w.armed = sp.s->armed;
    w.arm_token = sp.s->arm_token;
    w.masks = sp.mask ? sp.mask : mask_pin_;
    w.words = mask_words_;
  }
  if (w.armed && !sp.greedy) sp.undrawn = sp.s->rng;  // plan_accept puts it back when the first row allows no token
  walk_chain(w, sp.s->rng);
  sp.chain_filled = std::move(w.filled);
  for (int e = 0; e < E; ++e) sp.rows[e + 1] = w.drafts[e];
  sp.picks = std::move(w.picks);
  sp.q = std::move(w.q);
  sp.cut = w.cut;
  sp.masked = w.masked;
}

void Engine::plan_tree(StepPlan& sp, int B, int nodes, const float* scores, bool want_logits,
                       kernels::TreeDesc& desc) {
  if (!tree_step(*sp.s, sp.use_lookup, want_logits, B, nodes)) return;
  TreeShape shape;
  shape.nodes = nodes;
  shape.temp = opts_.tree_temp;
  shape.width = opts_.tree_width;
  shape.max_depth = opts_.tree_max_depth;
  shape.chain = opts_.tree_chain;
  sp.tr = build_tree(sp.anchor, sp.cand.data(), scores, sp.E, draft_->config().selector_top_k,
                     std::vector<int>(sp.rows.begin() + 1, sp.rows.end()), sp.picks, shape);
  if (sp.tr.rows() == std::min(B, opts_.tree_chain + 1) + nodes &&  // a full tree (the graph's shape),
      sp.tr.extra_mass >= opts_.tree_min_mass) {                              // worth its rows
    describe_tree(sp.tr, desc);
    sp.tree = true;
    sp.rows = sp.tr.token;
    sp.V = sp.tr.rows();
    if (sp.s->constraint) {  // structured output: every node's row under its path's mask, refused nodes dead
      TreeMaskWalk w;
      w.token = &sp.tr.token;
      w.children = &sp.tr.children;
      w.E = sp.tr.E;
      w.chain_filled = &sp.chain_filled;
      w.con = sp.s->constraint.get();
      w.armed = sp.s->armed;
      w.arm_token = sp.s->arm_token;
      w.masks = sp.mask ? sp.mask : mask_pin_;
      w.words = mask_words_;
      walk_tree(w);
      sp.tr.dead = std::move(w.dead);
      sp.masked = w.masked;
    }
  }
}

void Engine::plan_mask_rows(StepPlan& sp, int row0, int rows) {
  // A batch's constrained sequence writes its masks at its first row; the buffer holds kMaxStreamRows + kMaxSeqRows
  // rows, so a walk never writes past it even when the batch then turns out too large (the throw below the plans).
  if (!sp.s->constraint) return;
  if (row0 + rows > kernels::kMaxStreamRows + kernels::kMaxSeqRows)
    throw std::runtime_error("speculate_batch: more rows than kMaxStreamRows");
  if (!mask_pin_) throw std::logic_error("speculate_batch: a constrained session without its mask buffer");
  sp.mask = mask_pin_ + size_t(row0) * mask_words_;
}

void Engine::plan_fixed(StepPlan& sp) {
  if (!sp.s->constraint || !sp.use_lookup) return;
  FixedWalk w;
  w.tokens = sp.rows.data() + 1;
  w.E = sp.V - 1;
  w.con = sp.s->constraint.get();
  w.armed = sp.s->armed;
  w.arm_token = sp.s->arm_token;
  w.masks = sp.mask ? sp.mask : mask_pin_;
  w.words = mask_words_;
  walk_fixed(w);
  sp.cut = w.cut;
  sp.masked = w.masked;
}

void Engine::plan_gather(StepPlan& sp) {
  // The accepted path's rows to the sequence's first rows (KV slots, DeltaNet inputs, target features), so the commit
  // is the chain's; its tokens become the step's rows.
  const int n = static_cast<int>(sp.path.size());
  bool moved = false;
  for (int j = 0; j < n; ++j) moved = moved || sp.path[j] != j;
  if (moved) {
    std::copy(sp.path.begin(), sp.path.end(), pin_->gather_rows);
    check(gpu::memcpy_async(gather_rows_dev_, pin_->gather_rows, n * sizeof(int), gpu::kH2D, stream_),
          "tree path");
    kernels::tree_gather(sp.s->gather, sp.s->ngather, gather_rows_dev_, n, kernels::DevPos(sp.s->pos), stream_, sp.row0);
    check(gpu::stream_sync(stream_), "tree gather");
  }
  std::vector<int> toks(n);
  for (int j = 0; j < n; ++j) toks[j] = sp.tr.token[sp.path[j]];
  sp.rows = toks;
}

void Engine::plan_accept(StepPlan& sp, const float* vals, const int* ids) {
  // On the host, after the step (graph or not): no verified row may be NaN or inf (core/sampling.hpp).
  if (penalizes(*sp.p)) return plan_accept_penalized(sp);  // it checks each whole row it reaches, and no other
  const int V = sp.V, K = sp.K, E = sp.E;
  if (sp.masked) {  // structured output: a masked row may hold fewer than K valid entries; drafts past the cut never count
    // A row that allows no token lists only the filler, as a row does whose allowed values are all NaN: its mask tells
    // them apart. It then holds no entry (valid 0) and no draft equals its filler, so a step that reaches the row ends
    // there with kNoToken, nothing drawn for it, and a row not reached changes nothing.
    const int vocab = model_->config().vocab;
    const int32_t* masks = sp.mask ? sp.mask : mask_pin_;
    const auto allows_none = [vocab](const int32_t* mask) {
      for (int t = 0; t < vocab; ++t)
        if (mask_allows(mask, t)) return false;
      return true;
    };
    std::vector<int> valid(V);
    for (int i = 0; i < V; ++i)
      valid[i] = ids[size_t(i) * K] == kNoToken && allows_none(masks + size_t(i) * mask_words_)
                     ? 0
                     : require_finite_topk_masked({vals + size_t(i) * K, size_t(K)}, {ids + size_t(i) * K, size_t(K)}, vocab);
    const int K16 = draft_->config().selector_top_k;
    if (sp.tree) {  // the tree under its masks: the rules of the unmasked tree, dead nodes never entered
      if (sp.greedy) {
        sp.path = accept_tree_greedy(sp.tr, ids, sp.next);
      } else {
        auto q_of = [&](int e, int token) {
          double qt = 0;
          const int* cand = sp.cand.data() + size_t(e) * K16;
          for (int k = 0; k < K16; ++k)
            if (cand[k] == token) qt += sp.q[e][k];
          return qt;
        };
        std::vector<Dist> P(V);
        for (int i = 0; i < V; ++i)
          if (valid[i]) P[i] = target_dist(vals + size_t(i) * K, ids + size_t(i) * K, valid[i], *sp.p);
        sp.path = accept_tree_sampled(sp.tr, P, q_of, sp.s->rng, sp.next);
      }
      sp.accepted = static_cast<int>(sp.path.size()) - 1;
    } else if (sp.greedy) {
      int accepted = 0;
      while (accepted < sp.cut && sp.rows[accepted + 1] == ids[accepted]) ++accepted;
      sp.accepted = accepted;
      sp.next = ids[accepted];
    } else {
      auto q_of = [&](int e, int token) {
        if (sp.use_lookup) return token == sp.rows[e + 1] ? 1.0 : 0.0;  // a deterministic proposal
        double qt = 0;
        const int* cand = sp.cand.data() + size_t(e) * K16;
        for (int k = 0; k < K16; ++k)
          if (cand[k] == token) qt += sp.q[e][k];
        return qt;
      };
      std::vector<Dist> P(sp.cut + 1);
      for (int i = 0; i <= sp.cut; ++i)
        if (valid[i]) P[i] = target_dist(vals + size_t(i) * K, ids + size_t(i) * K, valid[i], *sp.p);
      const auto [acc, tok] =
          accept_sampled(P, std::vector<int>(sp.rows.begin() + 1, sp.rows.begin() + 1 + sp.cut), q_of, sp.s->rng);
      sp.accepted = acc;
      sp.next = tok;
    }
    if (sp.next != kNoToken) return;
    // The row reached allows no token. As with a penalty: after a draft the step ends with that draft as its next token,
    // and the next step meets the row as its first. There the plain sampler's own check of the whole row throws.
    const int reached = sp.tree ? sp.path.back() : sp.accepted;
    if (reached == 0) {
      if (sp.undrawn) sp.s->rng = *sp.undrawn;  // a plain step throws before its draw
      std::vector<float> row(vocab);
      check(gpu::memcpy_sync(row.data(), logits_dev_ + size_t(sp.row0) * vocab, vocab * sizeof(float), gpu::kD2H),
            "refused row");
      top_logits(row, *sp.p, {}, masks);
    }
    if (sp.tree) sp.path.pop_back();
    --sp.accepted;
    sp.next = sp.rows[reached];
    return;
  }
  require_finite_topk({vals, size_t(V) * K}, {ids, size_t(V) * K}, model_->config().vocab);
  if (sp.tree) {  // BACKLOG 26: the accepted path through the tree (core/tree.hpp)
    if (sp.greedy) {
      sp.path = accept_tree_greedy(sp.tr, ids, sp.next);
    } else {
      const int K16 = draft_->config().selector_top_k;
      auto q_of = [&](int e, int token) {  // the chain's draft probability of `token` at drafted position e
        double qt = 0;
        const int* cand = sp.cand.data() + size_t(e) * K16;
        for (int k = 0; k < K16; ++k)
          if (cand[k] == token) qt += sp.q[e][k];
        return qt;
      };
      std::vector<Dist> P(V);
      for (int i = 0; i < V; ++i) P[i] = target_dist(vals + size_t(i) * K, ids + size_t(i) * K, K, *sp.p);
      sp.path = accept_tree_sampled(sp.tr, P, q_of, sp.s->rng, sp.next);
    }
    sp.accepted = static_cast<int>(sp.path.size()) - 1;
    return;
  }
  // 3. Accept.
  if (sp.greedy) {  // K = 1: ids holds each row's argmax
    int accepted = 0;
    while (accepted < E && sp.rows[accepted + 1] == ids[accepted]) ++accepted;
    sp.accepted = accepted;
    sp.next = ids[accepted];
    return;
  }
  const int K16 = draft_->config().selector_top_k;
  auto q_of = [&](int e, int token) {  // the draft's probability of `token` at drafted position e
    if (sp.use_lookup) return token == sp.rows[e + 1] ? 1.0 : 0.0;  // a deterministic proposal
    double qt = 0;
    const int* cand = sp.cand.data() + size_t(e) * K16;
    for (int k = 0; k < K16; ++k)
      if (cand[k] == token) qt += sp.q[e][k];
    return qt;
  };
  std::vector<Dist> P(V);
  for (int i = 0; i < V; ++i) P[i] = target_dist(vals + size_t(i) * K, ids + size_t(i) * K, K, *sp.p);
  const auto [acc, tok] = accept_sampled(P, std::vector<int>(sp.rows.begin() + 1, sp.rows.end()), q_of, sp.s->rng);
  sp.accepted = acc;
  sp.next = tok;
}

void Engine::plan_accept_penalized(StepPlan& sp) {
  const size_t vocab = model_->config().vocab;
  const int K16 = draft_->config().selector_top_k;
  std::vector<float> row(vocab);
  PenaltyRows rows{.p = *sp.p, .output = output_with(*sp.s, sp.anchor), .token = sp.rows};
  rows.tree = sp.tree ? &sp.tr : nullptr;
  rows.cut = sp.masked ? sp.cut : sp.E;
  rows.masks = !sp.masked ? nullptr : sp.mask ? sp.mask : mask_pin_;
  rows.words = mask_words_;
  int reached = 0;
  rows.logits = [&](int r) -> std::span<const float> {
    reached = r;
    check(gpu::memcpy_sync(row.data(), logits_dev_ + size_t(sp.row0 + r) * vocab, vocab * sizeof(float), gpu::kD2H),
          "penalised row");
    return row;
  };
  const auto q_of = [&](int e, int token) {
    if (sp.use_lookup) return token == sp.rows[e + 1] ? 1.0 : 0.0;  // a deterministic proposal
    double qt = 0;
    const int* cand = sp.cand.data() + size_t(e) * K16;
    for (int k = 0; k < K16; ++k)
      if (cand[k] == token) qt += sp.q[e][k];
    return qt;
  };
  try {
    std::tie(sp.path, sp.next) = accept_penalized(rows, q_of, sp.s->rng);
  } catch (const ConstraintError&) {
    // The row reached allows no token. After a draft, the step ends with that draft as its next token, so it is sent, and
    // the next step meets the row as its first. There the request ends, its anchor kept as a plain step keeps it.
    sp.path.clear();
    for (int r = reached ? rows.parent(reached) : 0; r >= 0; r = rows.parent(r)) sp.path.push_back(r);
    std::reverse(sp.path.begin(), sp.path.end());
    sp.accepted = static_cast<int>(sp.path.size()) - 1;
    if (!reached) {
      if (sp.undrawn) sp.s->rng = *sp.undrawn;  // a plain step throws before its draw
      throw;
    }
    sp.next = sp.rows[reached];
  }
  sp.accepted = static_cast<int>(sp.path.size()) - 1;
}

std::vector<int> Engine::output_with(const Session& s, int anchor) const {
  std::vector<int> out(s.history.begin() + std::min(s.history.size(), s.prompt_len), s.history.end());
  out.push_back(anchor);
  return out;
}

void Engine::plan_count(StepPlan& sp) {
  Session& s = *sp.s;
  const int accepted = sp.accepted, n = accepted + 1;
  s.spec.steps += 1;
  s.spec.drafted += sp.V - 1;
  if (sp.tree) {
    int off = 0;
    for (size_t j = 0; j < sp.path.size(); ++j) off += sp.path[j] != static_cast<int>(j);
    s.spec.tree_steps += 1;
    s.spec.tree_branch_steps += off > 0;
    s.spec.tree_off_chain += off;
  }
  s.spec.accepted += accepted;
  s.spec.accept_hist[accepted] += 1;
  // The drafter-off guard (BACKLOG 10) sees every speculative step of the requests it applies to, alone or batched,
  // probes included: the step's tokens per target pass.
  if (guarded(*sp.p) && s.guard.observe(guard_cfg_, n, guard_hold_)) s.spec.drafter_switches += 1;
  if (sp.use_lookup) {
    s.spec.lookup_steps += 1;
    s.spec.lookup_accepted += accepted;
  } else if (opts_.lookup_mode == 1 && !sp.lp.tokens.empty()) {
    const int m = sp.lp.match;
    const int bucket = m >= 32 ? 4 : m >= 16 ? 3 : m >= 8 ? 2 : m >= 4 ? 1 : 0;
    s.shadow.push_back({s.pos - n, std::move(sp.lp.tokens), m, accepted, bucket});
  }
  if (!sp.use_lookup && opts_.lookup_mode == 1) {
    s.spec.shadow_total_steps += 1;
    s.spec.shadow_dflash_all += accepted;
    if (s.shadow.empty() || s.shadow.back().pos != s.pos - n) s.spec.shadow_best += accepted;  // no proposal
  }
  score_shadow(s, false);
}

std::vector<int> Engine::speculate(int anchor, const SamplingParams& p, std::vector<float>* row_logits) {
  if (!can_speculate(p)) throw std::runtime_error("speculate: unsupported sampling parameters or no drafter");
  const int room = opts_.max_context - s_->pos;
  if (room < 1) throw std::runtime_error("context is longer than max_context");
  const int B = std::min(opts_.draft_block, room);
  // The drafter-off guard (BACKLOG 10; core/draft_guard.hpp): while the session's recent steps produce too few tokens
  // to pay for the draft and the wider verify, its steps are plain one-row decodes, the path of a request that cannot
  // speculate, until a probe finds the drafter winning again. Why switching is free and exact:
  //   - the drafter's context stays what it would have been: Engine::step runs the target over the row (forward()
  //     writes the feature layers' rows into cap_ on every pass, decode included) and then draft_materialize(1, ...)
  //     turns them into the ring's entry for that position, as a commit does for its accepted rows, so the ring
  //     holds every position whichever path processed it and the next speculative step drafts from it unchanged
  //     (ragon-run --spec-check --draft-off-below compares the ring with a plain replay's, bit for bit);
  //   - the recurrent state: forward() joins an overlapped commit first, and the plain pass advances the DeltaNet and
  //     conv state over the row itself;
  //   - the tokens: the rows path is row-invariant, so a plain row's logits are bit for bit a verify row's, and a
  //     greedy request's tokens are plain decoding's on either path. A sampled request keeps its distribution (the
  //     verify's rejection rule against sample()'s single draw), not its tokens, as speculation already does.
  const bool off = guard_off(*s_, p);
  if (B < 2 || off) {  // no room to draft, or the guard off: one plain step
    step(anchor);
    if (off) {
      s_->guard.plain();
      s_->spec.drafter_off_steps += 1;
    }
    if (row_logits) *row_logits = logits_;
    return {sample(logits_, p, s_->history)};
  }
  // P4b: the KV pages of every row the verify may write, before anything of the step runs (all or nothing: a short
  // pool throws KvPoolExhausted with nothing drawn or changed), so a replayed verify graph finds them mapped.
  kv_ensure(*s_, s_->pos, s_->pos + kv_step_rows(*s_, true), stream_);
  // Graphs have the block's shape; a short block at the context's end runs eagerly. A lookup chain keeps the graphs:
  // it is padded below to the block's rows (the verify graph's shape), so the same graphs replay. Either way the
  // same kernels run, so the result is the same.
  const bool graph = graphs_ && B == opts_.draft_block;
  auto t0 = std::chrono::steady_clock::now();
  StepSplit& ss = step_split();
  ss.start(t0, true);
  StepPlan sp;
  sp.s = s_;
  sp.p = &p;
  sp.anchor = anchor;
  plan_begin(sp, B);
  if (sp.use_lookup) settle_tail();  // no draft sync on a lookup chain's path
  ss.mark(1, "draft: plan_begin (lookup)");
  if (graph && sp.use_lookup && sp.E < B - 1) {
    // Pad the chain to the block's rows with its last token: a pad row is verified like any proposal (accepted only
    // if it is what the model would write), so the output is unchanged and the graphs' shape holds.
    sp.rows.resize(B, sp.rows.back());
    sp.E = B - 1;
    sp.V = B;
  }
  plan_fixed(sp);  // structured output: the lookup chain's masks (pad rows included)
  if (graph) {  // the position every graph of this step reads
    pin_->pos = s_->pos;
    check(gpu::memcpy_async(pos_dev_, &pin_->pos, sizeof(int), gpu::kH2D, stream_), "position");
    pin_->rdelta = s_->rope_delta;  // the rope delta after the prompt's images (VISION §20.3 (b))
    check(gpu::memcpy_async(rdelta_dev_, &pin_->rdelta, sizeof(int), gpu::kH2D, stream_), "rope delta");
    if (lora_seq_dev_) {  // and its adapter's slot (LORA §3)
      pin_->lora_slot[0] = s_->lora_slot;
      check(gpu::memcpy_async(lora_seq_dev_, pin_->lora_slot, sizeof(int), gpu::kH2D, stream_), "lora slot");
    }
  }
  if (!sp.use_lookup) plan_draft(sp, B, graph);
  ss.mark(7, "draft: after sync (dumps)");
  plan_tree(sp, B, tree_nodes_for(1, B), pin_->scores, row_logits != nullptr, pin_->tree[0]);
  ss.mark(8, "draft: plan_tree");
  const int V = sp.V, K = sp.K;  // rows verified, top K per row
  kv_ensure(*s_, s_->pos, s_->pos + V, stream_);  // P4b: mapped above (kv_step_rows bounds V); a no-op check
  ss.mark(9, "draft: kv_ensure");
  auto t1 = std::chrono::steady_clock::now();
  s_->spec.draft_seconds += std::chrono::duration<double>(t1 - t0).count();
  ss.total(0, "draft: total (t0..t1)", t0, t1);
  ss.mark(15, "draft: mark to t1 (residual)");

  // 2. Verify, with each row's top K (the argmax when greedy) on the GPU.
  std::copy(sp.rows.begin(), sp.rows.end(), pin_->rows);
  join_commit();  // the previous step's DeltaNet replay, beside this step's draft until here
  if (graph) {
    gpu::GraphExec& g = sp.masked ? s_->masked_verify_graphs[2 * K + (sp.tree ? 1 : 0)]
                                   : (sp.tree ? s_->tree_verify_graphs : s_->verify_graphs)[K];
    run_graph(g, "verify", [&] { verify_launch(V, K, sp.tree, sp.masked); });
  } else {
    verify_launch(V, K, sp.tree, sp.masked);
  }
  check(gpu::stream_sync(stream_), "verify");
  std::exception_ptr refused;  // the anchor's row allows no token: the anchor is committed, then the request ends
  try {
    plan_accept(sp, pin_->topk_vals, pin_->topk_ids);  // 3. accept
  } catch (const ConstraintError&) {
    refused = std::current_exception();
  }
  if (sp.tree) plan_gather(sp);
  if (std::FILE* f = dump_file(); f && !sp.use_lookup && !sp.tree) {
    const int K16 = draft_->config().selector_top_k;
    const int hdr[9] = {0x54524545, s_->pos, anchor, sp.E, K16, K, sp.accepted, sp.next, sp.greedy ? 1 : 0};
    std::fwrite(hdr, sizeof(int), 9, f);
    std::fwrite(sp.cand.data(), sizeof(int), size_t(sp.E) * K16, f);
    std::fwrite(pin_->scores, sizeof(float), size_t(sp.E) * K16 * K16, f);
    std::fwrite(sp.rows.data(), sizeof(int), size_t(V), f);
    std::fwrite(pin_->topk_vals, sizeof(float), size_t(V) * K, f);
    std::fwrite(pin_->topk_ids, sizeof(int), size_t(V) * K, f);
    std::fflush(f);
    if (std::FILE* h = hidden_dump_file(); h && !sp.hidden.empty()) {
      const auto& d = draft_->config();
      const int hh[5] = {0x48494444, s_->pos, sp.E, d.hidden, d.selector_rank};
      std::fwrite(hh, sizeof(int), 5, h);
      std::fwrite(sp.hidden.data(), sizeof(float), sp.hidden.size(), h);
      std::fwrite(sp.sel.data(), sizeof(float), sp.sel.size(), h);
      std::fflush(h);
    }
  }
  auto t2 = std::chrono::steady_clock::now();
  s_->spec.verify_seconds += std::chrono::duration<double>(t2 - t1).count();

  // 4. Commit the anchor and the accepted drafts.
  const int n = sp.accepted + 1;
  if (row_logits) {  // the rows the returned tokens were chosen from: row i chose rows[i + 1], row accepted chose next
    const size_t vocab = model_->config().vocab;
    row_logits->resize(size_t(n) * vocab);
    check(gpu::memcpy_async(row_logits->data(), logits_dev_, size_t(n) * vocab * sizeof(float), gpu::kD2H,
                          stream_),
          "row logits");
    check(gpu::stream_sync(stream_), "row logits");
  }
  ss.start(t2, false);
  ss.mark(14, "commit: row logits");
  ss.record(2, stream_);
  if (commit_overlap_) commit_state_async(0, n, graph);
  ss.mark(10, "commit: state issue");
  if (graph) {
    if (s_->commit_graphs.size() < size_t(V) + 1) s_->commit_graphs.resize(size_t(V) + 1, nullptr);
    run_graph(s_->commit_graphs[n], "commit", [&] { commit_launch(0, n); });
  } else {
    commit_launch(0, n);
  }
  if (commit_kick_) {  // RAGON_COMMIT_KICK (HIP A/B)
    gpu::kick(commit_stream_);
    gpu::kick(stream_);
  }
  ss.record(3, stream_);
  ss.mark(11, "commit: launch issue");
  s_->history.insert(s_->history.end(), sp.rows.begin(), sp.rows.begin() + n);
  s_->pos += n;
  if (commit_nosync_) tail_pending_ = true;  // the next draft's sync (or settle_tail) waits for it
  else check(gpu::stream_sync(stream_), "commit");
  ss.mark(12, "commit: sync wait");
  ss.span(16, "commit: GPU span (events)", 2, 3);
  s_->spec.commit_seconds += seconds_since(t2);
  ss.total(13, "commit: total (t2..)", t2, std::chrono::steady_clock::now());
  if (refused) std::rethrow_exception(refused);
  plan_count(sp);

  std::vector<int> out(sp.rows.begin() + 1, sp.rows.begin() + n);
  out.push_back(sp.next);
  if (s_->constraint)  // structured output: the real constraint follows the committed tokens and the next one
    for (int t : out) constraint_advance(*s_, t);
  return out;
}

bool Engine::can_batch(int session, const SamplingParams& p) const {
  const Session& s = sessions_.at(session);
  // A session whose drafter-off guard has its next step plain is no drafting member of a batch: it takes that step
  // alone (speculate()), in step_batch, or as a rider marked drafter_off in speculate_batch. A probe is a speculative
  // step and may join.
  // A constrained session (structured output) joins too: its rows carry their masks (StepPlan::mask).
  return can_speculate(p) && opts_.max_context - s.pos >= opts_.draft_block && !drafter_off(session, p);
}

bool Engine::drafter_off(int session, const SamplingParams& p) const {
  const Session& s = sessions_.at(session);
  return draft_ && can_speculate(p) && guard_off(s, p);
}

void Engine::verify_batch_launch(std::span<StepPlan> plans, int V) {
  const ModelConfig& c = model_->config();
  std::vector<Seg> segs;
  for (size_t i = 0; i < plans.size(); ++i) {
    const StepPlan& sp = plans[i];
    if (sp.tree)  // read by the state kernels of this pass, as verify_launch's is
      check(gpu::memcpy_async(tree_dev_ + i, &pin_->tree[i], sizeof(kernels::TreeDesc), gpu::kH2D, stream_),
            "tree");
    segs.push_back({sp.s, sp.row0, sp.V, sp.tree ? tree_dev_ + i : nullptr});
  }
  forward_rows(pin_->rows, V, Pass::Verify, -1, segs);
  // Each sequence's top K over its own rows (K differs between a greedy and a sampled one), or one launch over a run
  // of sequences with the same K (speculate_batch sets the runs and offsets): the kernels work per row, so the bits are
  // the same either way. A constrained sequence's rows take their masks (structured output) and it is never in a run.
  for (size_t i = 0; i < plans.size(); ++i) {
    const StepPlan& sp = plans[i];
    if (sp.topk_run == 0) continue;
    const StepPlan& last = plans[i + sp.topk_run - 1];
    const int rows = last.row0 + last.V - sp.row0;
    const size_t at = sp.topk_at, n = size_t(rows) * sp.K;
    if (sp.masked) {  // its masks read in place from the page-locked rows (verify_launch says why)
      kernels::topk_rows_masked(logits_dev_ + size_t(sp.row0) * c.vocab, sp.V, c.vocab, sp.K, sp.mask, mask_words_,
                                topk_scratch_, vals_dev_ + at, ids_out_dev_ + at, stream_);
    } else {
      kernels::topk_rows(logits_dev_ + size_t(sp.row0) * c.vocab, rows, c.vocab, sp.K, topk_scratch_, vals_dev_ + at,
                         ids_out_dev_ + at, stream_);
    }
    check(gpu::memcpy_async(pin_->topk_vals + at, vals_dev_ + at, n * sizeof(float), gpu::kD2H, stream_),
          "topk");
    check(gpu::memcpy_async(pin_->topk_ids + at, ids_out_dev_ + at, n * sizeof(int), gpu::kD2H, stream_),
          "topk");
  }
}

bool Engine::cascade_batch(std::span<const StepPlan> plans) const {
  std::vector<Seg> segs;  // the groups read only each sequence's session
  for (const StepPlan& sp : plans) segs.push_back({sp.s, 0, 0, nullptr});
  return cascade_groups(segs).n > 0;
}

void Engine::speculate_batch(std::span<SeqStep> seqs) {
  settle_tail();  // RAGON_COMMIT_NOSYNC: the last speculate's commit, unsynced
  if (seqs.empty()) return;
  // A sequence marked drafter_off rides along (BATCHING §5.8 stage 10): its guard has the step plain, so it adds one
  // row (its anchor) to the verify and commits it as a step that accepted nothing, which is the plain step's state,
  // ring entry and token (speculate()'s comment on the guard). Riders come after every drafting sequence, and at least
  // one sequence drafts (a batch of riders only is step_batch's).
  int nd = 0;
  for (const SeqStep& q : seqs) {
    if (q.session < 0 || q.session >= sessions() || !q.params) throw std::runtime_error("speculate_batch: bad entry");
    if (q.drafter_off ? !(can_step_batch(q.session) && drafter_off(q.session, *q.params) && !masked_next(q.session))
                      : !can_batch(q.session, *q.params))
      throw std::runtime_error("speculate_batch: a sequence cannot join the batch");
    if (!q.drafter_off && &q != &seqs[nd]) throw std::runtime_error("speculate_batch: a drafting sequence after a rider");
    nd += !q.drafter_off;
    for (const SeqStep& o : seqs)
      if (&o != &q && o.session == q.session) throw std::runtime_error("speculate_batch: a session twice");
  }
  if (nd == 0) throw std::runtime_error("speculate_batch: no sequence drafts");
  if (seqs.size() == 1) {  // a batch of one is the one-row step (graphs and all)
    SeqStep& q = seqs[0];
    select_session(q.session);
    try {
      q.out = speculate(q.anchor, *q.params, q.row_logits);
    } catch (const NonFiniteLogits&) {
      q.error = std::current_exception();
      reset_session();
    } catch (const ConstraintError&) {  // structured output: the request fails, the session stands (step_batch's rule)
      q.error = std::current_exception();
    }
    return;
  }
  const int B = opts_.draft_block, n = static_cast<int>(seqs.size());
  if (n > kernels::kMaxSeqs) throw std::runtime_error("speculate_batch: more sequences than kMaxSeqs");
  if (kv_book_) {  // P4b: every sequence's verify pages first, all or nothing (see speculate)
    int need = 0;
    for (const SeqStep& q : seqs) need += kv_step_need(q.session, !q.drafter_off);
    if (need > kv_book_->free_pages()) kv_retire(false);
    if (need > kv_book_->free_pages()) kv_retire(true);
    if (need > kv_book_->free_pages())
      throw KvPoolExhausted("KV page pool exhausted: the batch's step needs " + std::to_string(need) + " pages, " +
                            std::to_string(kv_book_->free_pages()) + " free");
    for (const SeqStep& q : seqs) {
      Session& s = sessions_[q.session];
      kv_ensure(s, s.pos, s.pos + kv_step_rows(s, !q.drafter_off), stream_);
    }
  }
  const size_t vocab = model_->config().vocab;
  const int K16 = draft_->config().selector_top_k, E = B - 1;
  auto t0 = std::chrono::steady_clock::now();
  // 0. Per sequence: its seed and its lookup proposal.
  std::vector<StepPlan> plans(n);
  bool any_lookup = false;
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) {
    StepPlan& sp = plans[i];
    sp.s = &sessions_[seqs[i].session];
    sp.p = seqs[i].params;
    sp.anchor = seqs[i].anchor;
    // A session on an adapter as -1 - its index: its graphs have the adapter launches, the base's do not (LORA §3).
    order[i] = sp.s->lora_slot >= 0 ? -1 - seqs[i].session : seqs[i].session;
    if (i >= nd) {  // a rider: its anchor's row, its top K as step_batch takes it
      sp.ride = true;
      sp.greedy = sp.p->temperature <= 0.f;
      sp.rows.assign(1, sp.anchor);
      sp.E = 0;
      sp.V = 1;
      sp.K = sp.greedy ? 1 : sp.p->top_k;
      continue;
    }
    plan_begin(sp, B);
    any_lookup = any_lookup || sp.use_lookup;
  }
  // MULTI_DRAFTER §2.3: one drafter's pass covers the whole batch only when every sequence uses that drafter, and its
  // graphs bake in the drafter's weights, so they are keyed by it. Sequences on different drafters draft one pass each.
  // A rider drafts nothing, but its commit carries its drafter's ring forward, so it counts too.
  const int drafter0 = plans[0].s->drafter;
  bool same_drafter = true;
  for (const StepPlan& sp : plans) same_drafter = same_drafter && sp.s->drafter == drafter0;
  if (nd < n) order.push_back(std::numeric_limits<int>::min() + nd);  // the riders' graphs are their batch's own
  if (same_drafter) {
    draft_ = drafters_[drafter0].get();
    if (drafter0 > 0) order.push_back(kBatchOrderDrafter - drafter0);
  }
  // 1. The drafter over every sequence's block at once (stage 4), then each sequence's lattice walk; a batch with a
  // lookup chain (whose rows replace the drafter's) drafts per sequence, eagerly, as stage 3 did. With step graphs
  // the batch's draft, verify and commits replay as graphs keyed by the order of its sessions.
  const bool together = !any_lookup && same_drafter;
  const bool graph = graphs_ && together;
  // Sessions sharing a prefix's pages (cascade groups, BATCHING §5.8) verify jointly, the shared keys read once a group,
  // unless a sequence verifies a tree, which makes the pass sequence by sequence. Above kCascadeTreesUpTo sessions the
  // shared reads are worth more than a tree's acceptance, so none is planned. A joint verify runs eagerly, since a
  // captured pass takes no groups. RAGON_CASCADE_TREES=1 keeps the trees, RAGON_CASCADE_GRAPH=1 the graphed verify, each
  // for a comparison.
  static const bool keep_trees = env_flag("RAGON_CASCADE_TREES"), graph_verify = env_flag("RAGON_CASCADE_GRAPH");
  const bool cascade = cascade_batch(plans), trees = !cascade || keep_trees || n <= kCascadeTreesUpTo;
  if (graph) {  // the positions every graph of this step reads
    for (int i = 0; i < n; ++i) pin_->seq_pos[i] = plans[i].s->pos;
    check(gpu::memcpy_async(pos_dev_, pin_->seq_pos, n * sizeof(int), gpu::kH2D, stream_), "positions");
    for (int i = 0; i < n; ++i) pin_->seq_rdelta[i] = plans[i].s->rope_delta;
    check(gpu::memcpy_async(rdelta_dev_, pin_->seq_rdelta, n * sizeof(int), gpu::kH2D, stream_),
          "rope deltas");
    if (lora_seq_dev_) {
      for (int i = 0; i < n; ++i) pin_->lora_slot[i] = plans[i].s->lora_slot;
      check(gpu::memcpy_async(lora_seq_dev_, pin_->lora_slot, n * sizeof(int), gpu::kH2D, stream_),
            "lora slots");
    }
  }
  if (together) {
    const std::span<StepPlan> drafting = std::span<StepPlan>(plans).first(nd);
    for (int i = 0; i < nd; ++i) {
      pin_->draft_ids[i * B] = plans[i].anchor;
      for (int j = 1; j < B; ++j) pin_->draft_ids[i * B + j] = draft_->config().mask_token;
    }
    // BACKLOG 19: each sequence takes the head its session takes alone (bit i: the sparse one), and the graph is the
    // batch's for that combination. Riders do not draft. eng-fanout-policy: with more than sparse_head_batch drafting,
    // a greedy sequence takes the full head (one pass for the batch against a gather per sequence), its fallback
    // state still synced.
    const bool batch_full = opts_.sparse_head_batch > 0 && nd > opts_.sparse_head_batch;
    unsigned sparse = 0;
    for (int i = 0; i < nd; ++i) {
      const bool si = sparse_head_sync(*plans[i].s) && !(batch_full && plans[i].p->temperature <= 0.f);
      sparse |= si ? 1u << i : 0u;
    }
    if (graph) {
      BatchGraphs& bg = batch_graphs_[order];
      run_graph(sparse ? bg.draft_sparse[sparse] : bg.draft, "draft", [&] { draft_batch_launch(drafting, B, sparse); });
    } else {
      draft_batch_launch(drafting, B, sparse);
    }
    for (int i = 0; i < nd; ++i) {
      const bool si = (sparse >> i) & 1u;
      plans[i].s->sh_last_sparse = si;
      if (si) ++plans[i].s->spec.sparse_steps;
    }
    check(gpu::stream_sync(stream_), "draft");
    // BACKLOG 26: each sequence's tree, as it takes one alone, while the rows left hold the sequences after it. At the
    // default shape two trees fit the tier (2 x 16 rows); a batch with a lookup chain verifies chains. RAGON_TREE_BATCH
    // sets the share per batch size (tree_nodes_for).
    const int tree_nodes = tree_nodes_for(nd, B);
    const int tree_rows = std::min(B, opts_.tree_chain + 1) + tree_nodes;
    int used = n - nd;  // the riders' rows
    int at = 0;         // the sequence's first row (its row0), where its masks go (structured output)
    for (int i = 0; i < nd; ++i) {
      const float* scores = pin_->scores + size_t(i) * E * K16 * K16;
      plan_mask_rows(plans[i], at, std::max(B, tree_rows));
      plan_walk(plans[i], B, pin_->cand + size_t(i) * E * K16, scores);
      if (trees && used + tree_rows + (nd - 1 - i) * B <= kernels::kMaxStreamRows)
        plan_tree(plans[i], B, tree_nodes, scores, seqs[i].row_logits != nullptr, pin_->tree[i]);
      used += plans[i].V;
      at += plans[i].V;
    }
  } else {
    // Per sequence, eagerly: a lookup chain's rows replace the drafter's, or the sequences use different drafters. With
    // no lookup each takes its tree as above; each pass leaves its results in the first sequence's place. Riders do not
    // draft.
    const int tree_nodes = tree_nodes_for(nd, B);
    const int tree_rows = std::min(B, opts_.tree_chain + 1) + tree_nodes;
    int used = n - nd;  // the riders' rows
    int at = 0;         // as above
    for (int i = 0; i < nd; ++i) {
      StepPlan& sp = plans[i];
      plan_mask_rows(sp, at, std::max(B, tree_rows));
      if (sp.use_lookup) {  // its proposal's masks and cut (structured output)
        plan_fixed(sp);
        at += sp.V;
        continue;
      }
      bind_session(sp.s);
      plan_draft(sp, B, false);
      if (!any_lookup && trees && used + tree_rows + (nd - 1 - i) * B <= kernels::kMaxStreamRows)
        plan_tree(sp, B, tree_nodes, pin_->scores, seqs[i].row_logits != nullptr, pin_->tree[i]);
      used += sp.V;
      at += sp.V;
    }
  }
  int V = 0;
  for (int i = 0; i < n; ++i) {
    plans[i].row0 = V;
    V += plans[i].V;
    seqs[i].rows = plans[i].V;
  }
  if (V > kernels::kMaxStreamRows) throw std::runtime_error("speculate_batch: more rows than kMaxStreamRows");
  // Each sequence's top K at 64 values per row from its first row on; with RAGON_TOPK_BATCH a run of neighbours with
  // the same K shares one launch, its sequences' values back to back from the run's first row on (the regions still
  // never overlap: a run of r rows takes r x K <= r x 64). Set here, outside the launch, so a graph replay reads them.
  for (int i = 0; i < n;) {
    int j = i + 1;
    if (topk_batch_)
      while (j < n && plans[j].K == plans[i].K && !plans[i].masked && !plans[j].masked) ++j;  // a masked one alone
    plans[i].topk_run = j - i;
    for (int k = i; k < j; ++k) {
      plans[k].topk_at = size_t(plans[i].row0) * 64 + size_t(plans[k].row0 - plans[i].row0) * plans[i].K;
      if (k > i) plans[k].topk_run = 0;
    }
    if (j - i > 1) ++topk_batch_launches_, topk_batch_seqs_ += j - i;
    i = j;
  }
  for (StepPlan& sp : plans) kv_ensure(*sp.s, sp.s->pos, sp.s->pos + sp.V, stream_);  // P4b: mapped above; a check
  auto t1 = std::chrono::steady_clock::now();

  // 2. One verify over every sequence's rows, then 3. each sequence's accept. A non-finite row fails only its own
  // sequence: the verify wrote no state of it, its commit is skipped and its session reset.
  for (const StepPlan& sp : plans) std::copy(sp.rows.begin(), sp.rows.end(), pin_->rows + sp.row0);
  bool any_tree = false;
  for (const StepPlan& sp : plans) any_tree = any_tree || sp.tree;
  // RAGON_MK_GDN_FUSED: every joint verify runs the fused recurrence (its graphs too); it takes the previous step's
  // pending rows when all their sessions are in it, each at its slot's row of pend_dev_; otherwise join_commit
  // flushes them first and the counts are 0.
  const bool fused = gdn_fused_ && n > 1 && !any_tree;
  gdn_defer_ = fused;  // a tree step commits as before: the next verify is likely a tree too, so beside the draft
  if (fused) {
    std::array<int, 2 * kernels::kMaxSeqs> pend{};
    bool take = gdn_deferred_;
    for (size_t j = 0; take && j < pend_s_.size(); ++j) {
      int i = 0;
      while (i < n && plans[i].s != pend_s_[j]) ++i;
      take = i < n;
      if (take) pend[i] = pend_r0_[j], pend[kernels::kMaxSeqs + i] = pend_n_[j];
    }
    if (!take) pend = {};
    // From pageable memory: the copy is staged before the call returns, so pend may go.
    check(gpu::memcpy_async(pend_dev_, pend.data(), sizeof(pend), gpu::kH2D, stream_), "pending rows");
    if (take) {
      gdn_deferred_ = false;  // this verify replays them
      ++gdn_fused_verifies_;
      gdn_fused_seqs_ += static_cast<long long>(pend_s_.size());
      if ((gdn_fused_verifies_ & (gdn_fused_verifies_ - 1)) == 0)  // the server's log: 1, 2, 4, ...
        std::fprintf(stderr, "gdn fused: %lld verifies, %lld sequences replayed in them, %lld flushes\n",
                     gdn_fused_verifies_, gdn_fused_seqs_, gdn_fused_flushes_);
    }
  }
  join_commit();  // the previous step's DeltaNet replays, beside this step's draft until here
  verify_fused_ = fused;
  std::unique_ptr<bool, void (*)(bool*)> fused_off(&verify_fused_, [](bool* f) { *f = false; });
  if (graph && !(cascade && !any_tree && !graph_verify)) {
    std::vector<int> ks(n);  // each sequence's top K, and whether it is a tree (a full one: its rows are fixed)
    for (int i = 0; i < n; ++i) ks[i] = 2 * plans[i].K + (plans[i].tree ? 1 : 0) + (plans[i].masked ? 256 : 0);
    // Looked up again: a failed capture of the draft has cleared batch_graphs_.
    run_graph(batch_graphs_[order].verify[ks], "verify", [&] { verify_batch_launch(plans, V); });
  } else {
    verify_batch_launch(plans, V);
  }
  fused_off.reset();
  std::vector<std::vector<float>> own(n);  // the whole row of each rider that keeps its own draw
  for (int i = nd; i < n; ++i) {
    if (!own_draw(seqs[i])) continue;
    own[i].resize(vocab);
    check(gpu::memcpy_async(own[i].data(), logits_dev_ + size_t(plans[i].row0) * vocab, vocab * sizeof(float), gpu::kD2H,
                          stream_),
          "rider row");
  }
  check(gpu::stream_sync(stream_), "verify");
  for (size_t i = 0; i < plans.size(); ++i) {
    StepPlan& sp = plans[i];
    const size_t at = sp.topk_at;
    try {
      if (sp.ride) {  // the token step_batch draws for this row (its anchor counted in the history the seed sees)
        const SamplingParams& p = *sp.p;
        const float* vals = pin_->topk_vals + at;
        const int* ids = pin_->topk_ids + at;
        if (p.seed != 0 && p.temperature > 0.f) sp.s->rng.seed(p.seed + sp.s->history.size() + 1);
        sp.accepted = 0;
        if (!own[i].empty()) {
          sp.next = sample_logits(own[i], p, penalizes(p) ? output_with(*sp.s, sp.anchor) : std::vector<int>{}, sp.s->rng);
          continue;
        }
        require_finite_topk({vals, size_t(sp.K)}, {ids, size_t(sp.K)}, static_cast<int>(vocab));
        sp.next = sp.K == 1 && sp.greedy ? ids[0] : sample_topk({vals, size_t(sp.K)}, {ids, size_t(sp.K)}, p, sp.s->rng);
        continue;
      }
      try {
        plan_accept(sp, pin_->topk_vals + at, pin_->topk_ids + at);
      } catch (const ConstraintError&) {  // as in speculate(): its anchor is committed below
        seqs[i].error = std::current_exception();
      }
      if (sp.tree) plan_gather(sp);
    } catch (const NonFiniteLogits&) {
      seqs[i].error = std::current_exception();
      sp.failed = true;
    }
  }
  auto t2 = std::chrono::steady_clock::now();

  // 4. Per sequence: its rows' logits when asked, then its commit from its own rows.
  for (size_t i = 0; i < plans.size(); ++i) {
    const StepPlan& sp = plans[i];
    if (sp.failed || !seqs[i].row_logits) continue;
    const int k = sp.accepted + 1;
    seqs[i].row_logits->resize(size_t(k) * vocab);
    check(gpu::memcpy_async(seqs[i].row_logits->data(), logits_dev_ + size_t(sp.row0) * vocab,
                          size_t(k) * vocab * sizeof(float), gpu::kD2H, stream_),
          "row logits");
  }
  // With the commit beside the next draft, every sequence's DeltaNet replay in one launch per kernel and layer: one
  // replay per sequence (a graph each, a few small blocks per launch) left a 32-wide step's next verify waiting ~39 ms
  // on commit_done_ (BATCHING §5.8 stage 10).
  bool state_batched = false;
  if (commit_overlap_ && commit_state_batch_) {
    std::vector<Session*> ss;
    std::vector<int> r0, kk;
    for (const StepPlan& sp : plans) {
      if (sp.failed) continue;
      ss.push_back(sp.s);
      r0.push_back(sp.row0);
      kk.push_back(sp.accepted + 1);
    }
    state_batched = !ss.empty() && ss.size() <= size_t(kernels::kMaxSeqs);
    if (state_batched) commit_state_seqs(ss, r0, kk);
  }
  // RAGON_COMMIT_DRAFT_BATCH (default on, 0 off): every sequence's drafter context KV in one pass (one fc GEMM and one k/v
  // GEMM per drafter layer over all the accepted rows) instead of one commit per sequence, each re-reading the fc
  // weight (eng-fanout-verify-levers lever 1: ~17 ms of a 32-wide step). Falls back when the rows do not fit one pass.
  bool draft_batched = false;
  if (commit_draft_batch_ && commit_overlap_) {
    std::vector<Session*> ss;
    std::vector<int> r0, kk;
    for (const StepPlan& sp : plans) {
      if (sp.failed) continue;
      ss.push_back(sp.s);
      r0.push_back(sp.row0);
      kk.push_back(sp.accepted + 1);
    }
    draft_batched = draft_materialize_rows(ss, r0, kk);
    if (!draft_batched && !ss.empty()) commit_draft_fallbacks_ += 1;
  }
  for (int i = 0; i < n; ++i) {
    StepPlan& sp = plans[i];
    if (sp.failed) continue;
    const int k = sp.accepted + 1;
    bind_session(sp.s);
    if (commit_overlap_ && !state_batched) commit_state_async(sp.row0, k, graph);
    if (draft_batched) {
      // the drafter's context KV is in place (draft_materialize_rows)
    } else if (graph) {
      // Slot i's commit reads its position from pos_dev_[i] and its rows from row0 (which depends on whether the
      // sequences before it took trees); slot 0's is the one-row step's own commit graph (the same rows, the same
      // position slot).
      gpu::GraphExec* g = nullptr;
      if (i == 0) {
        const size_t count = size_t(std::max(B, sp.V)) + 1;
        if (s_->commit_graphs.size() < count) s_->commit_graphs.resize(count, nullptr);
        g = &s_->commit_graphs[k];
      } else {
        g = &s_->batch_commit_graphs[{i, sp.row0, k}];
      }
      dpos_slot_ = i;
      try {
        run_graph(*g, "commit", [&] { commit_launch(sp.row0, k); });
      } catch (...) {
        dpos_slot_ = 0;
        throw;
      }
      dpos_slot_ = 0;
    } else {
      commit_launch(sp.row0, k);
    }
    sp.s->history.insert(sp.s->history.end(), sp.rows.begin(), sp.rows.begin() + k);
    sp.s->pos += k;
  }
  check(gpu::stream_sync(stream_), "commit");
  const double draft_s = std::chrono::duration<double>(t1 - t0).count();
  const double verify_s = std::chrono::duration<double>(t2 - t1).count(), commit_s = seconds_since(t2);
  for (size_t i = 0; i < plans.size(); ++i) {
    StepPlan& sp = plans[i];
    if (sp.ride) {  // counted as speculate()'s plain step: the guard's count to its next probe
      sp.s->guard.plain();
      sp.s->spec.drafter_off_steps += 1;
      sp.s->spec.ride_steps += 1;
    }
    if (sp.failed) {
      bind_session(sp.s);
      reset_session();
      continue;
    }
    if (seqs[i].error) continue;
    if (sp.ride) {
      seqs[i].out = {sp.next};
    } else {
      // The batch's wall times, charged to each sequence in it (its step period).
      sp.s->spec.draft_seconds += draft_s;
      sp.s->spec.verify_seconds += verify_s;
      sp.s->spec.commit_seconds += commit_s;
      sp.s->spec.batched_steps += 1;
      plan_count(sp);
      seqs[i].out.assign(sp.rows.begin() + 1, sp.rows.begin() + sp.accepted + 1);
      seqs[i].out.push_back(sp.next);
    }
    if (sp.s->constraint) {  // the real constraint follows its committed tokens, a rider's too, as speculate()'s
      try {
        for (int t : seqs[i].out) constraint_advance(*sp.s, t);
      } catch (const ConstraintError&) {
        seqs[i].error = std::current_exception();
      }
    }
  }
}

void Engine::score_shadow(Session& s, bool all) {
  // A record is scored once the tokens after its anchor are known (or, with `all`, as far as they are):
  // the proposal would have had accepted its leading tokens that equal what was generated.
  const int L = static_cast<int>(s.history.size());
  size_t keep = 0;
  for (size_t i = 0; i < s.shadow.size(); ++i) {
    ShadowRecord& r = s.shadow[i];
    const int need = r.pos + 1 + static_cast<int>(r.tokens.size());
    if (need > L && !all) {
      s.shadow[keep++] = std::move(r);
      continue;
    }
    int k = 0;
    while (k < static_cast<int>(r.tokens.size()) && r.pos + 1 + k < L && s.history[r.pos + 1 + k] == r.tokens[k]) ++k;
    s.spec.shadow_steps[r.bucket] += 1;
    s.spec.shadow_lookup[r.bucket] += k;
    s.spec.shadow_dflash[r.bucket] += r.dflash_accepted;
    s.spec.shadow_best += std::max(k, r.dflash_accepted);
  }
  s.shadow.resize(keep);
}

}  // namespace ragon
