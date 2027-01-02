// The hybrid Qwen3.8 model on the Metal backend (METAL spec, first lane): the checkpoint mapped as shipped
// (NVFP4 FFN and head, FP8 projections, BF16 embedding), unpacked in the kernels, and a forward pass over T
// tokens at a position (prefill chunks and M=1 decode share it). Objective-C++ only.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <memory>

#include "backend/metal/ane_ffn.hpp"
#include "backend/metal/device.hpp"
#include "backend/metal/slot_plan.hpp"
#include "core/picture_rope.hpp"

namespace ragon::metal {

// Structured output's masks for one verify step. The model drafts and verifies; the caller owns the grammar's
// matcher (on Metal the serve, with core walk_fixed and walk_tree, the CUDA engine's walks), so the model layer
// never sees the grammar. A mask is words() int32 words, bit i allowing token i; all ones leaves a row unmasked.
class RowMasks {
 public:
  virtual ~RowMasks() = default;
  virtual int words() const = 0;
  // A chain of E drafts after the anchor: row r's mask is the matcher's state after drafts[0..r). Returns the last
  // masked row (the walk stops at the first draft its row refuses, or after the draft that ends the grammar), or
  // -1 when no row is masked.
  virtual int chain(const int* drafts, int E, int32_t* masks) = 0;
  // A tree (rows' tokens and children, its chain rows 1 .. E): each node's row is the state after its path; dead[r]
  // marks a node the grammar refuses, or one after the grammar's end. Returns false when no row is masked.
  virtual bool tree(const std::vector<int>& token, const std::vector<std::vector<int>>& children, int E,
                    int32_t* masks, std::vector<char>& dead) = 0;
};

struct Tensor {
  View v;
  std::string dtype;
  std::vector<int64_t> shape;
  size_t bytes = 0;
};

// safetensors shards, each mapped once; a tensor becomes a no-copy Metal buffer over its own pages (copied
// when not 16-byte aligned or when the OS refuses the wrap).
class Checkpoint {
 public:
  void open(Queue& q, const std::string& dir);
  bool has(const std::string& name) const { return where_.count(name) != 0; }
  Tensor get(const std::string& name);    // a view over the tensor's pages (copied if not 16-byte aligned)
  View f32(const std::string& name);       // a small tensor converted to f32 on the host
  float scalar(const std::string& name);
  size_t mapped_bytes() const { return mapped_; }
  void mem_log() const;  // each shard: mapped size, bytes in memory now (mincore); bytes wrapped and copied

 private:
  struct Shard {
    std::string path;
    const uint8_t* base = nullptr;
    size_t size = 0, data = 0;  // data = 8 + header length
    NSDictionary* hdr = nil;
  };
  const uint8_t* locate(const std::string& name, Tensor& t);  // header entry into t; returns the bytes
  Queue* q_ = nullptr;
  std::vector<Shard> shards_;
  std::map<std::string, int> where_;
  size_t mapped_ = 0, wrapped_ = 0, copied_ = 0;
};

struct Lin {
  enum Fmt { kNvfp4, kFp8, kBf16, kQ4 } fmt = kBf16;  // kQ4: built at load from kFp8
  View w, sc;
  float scale = 1.0f;
  uint32_t N = 0, K = 0;
  uint32_t ldw = 0;  // row length of the half weight when the matmul takes the leading K columns of it (0: K)
  // layer-major prefill: the half weight already sits at wlay_ + dq_off (dequantized once for all chunks)
  bool dq_ready = false;
  size_t dq_off = 0;
};

struct Layer {
  bool attn = false;
  View in_norm, post_norm;
  // gated delta net
  Lin qkv, z, a, b, out;
  View conv_w, A_log, dt_bias, gnorm, conv_state, S;
  // full attention
  Lin q, k, v, o;
  View q_norm, k_norm, kc, vc;
  View ks, vs;  // int8 KV option: f32 scale a position and kv head
  // MLP
  Lin gate, up, down;
};

// One layer of the DFlash2 drafter (speculative decode): attention and MLP each wrapped in a grouped convolution
// whose per-row coefficients come from a BF16 kernel projection; sliding-window K/V in a ring of positions.
struct DraftLayer {
  View in_norm, post_norm, q_norm, k_norm, attn_base, mlp_base, kc, vc;
  Lin q, k, v, o, gate, up, down, attn_kproj, mlp_kproj;
};

class Model {
 public:
  using Dump = std::function<void(const std::string& name, View v, std::vector<int64_t> shape)>;

  // full_logits: logits() holds a whole chunk of rows (the run tool's dump and teacher modes); otherwise 64 rows,
  // all that serving reads (one row, a speculative verify of <= 16, the drafter's block), and forward() stops on more.
  // The MB the start leaves beside its plan for the Neural Engine split (before load; -1: no limit): after the share
  // is calibrated the split runs only if its working set (ane::working_set_mb) fits, else it is off and ane_note says
  // why. RAGON_METAL_ANE set by hand is not limited (the serve passes -1 then).
  void set_ane_room_mb(long mb) { ane_room_mb_ = mb; }
  int ane_channels() const { return ane_ne_ > 0 ? ane_ne_ : 0; }  // the split's channels after load; 0: off
  const std::string& ane_note() const { return ane_note_; }      // why the room or the GPU's default turned it off; empty otherwise
  void load(Queue& q, const std::string& dir, int max_ctx, int chunk, bool full_logits = false);
  // The start-up check load() ends with: a short fixed prompt through each attention path (a 64-row tile chunk, the
  // verify rows at 9 and 4 tokens, one decode token, and a 10-token sequence from position 0), twice; stops the
  // process when a logit is not finite or the two runs differ in any bit (a kernel this GPU does not run right).
  void self_check();
  // RAGON_METAL_MEMLOG=1: the device's allocated bytes, the process footprint and each checkpoint file's residency.
  void mem_log(const char* when) const;
  void reset();  // a new sequence: zero the recurrent and conv states (the KV cache is overwritten by position)
  // The pictures of the current slot's prompt, set before the prompt is read (none: text) and kept with the slot. Where they
  // stand gives every row its rotary positions, also of what is written after them; a row keeps its index in the KV cache.
  void pictures(std::vector<PictureSpan> spans);
  // A picture's rows, [len][hidden] BF16, for the forward that reads its ids. They may lie where the last one's did: the
  // model is done with those.
  using PictureRows = std::function<View(const PictureSpan&)>;
  // Runs T <= chunk tokens at positions pos0.. and leaves logits for the last row (all rows if all_logits) in
  // logits(). With dump set, syncs at each check point and hands the buffer to it.
  void forward(const uint32_t* ids, int T, int pos0, bool all_logits, const Dump& dump = nullptr,
               const PictureRows& rows = nullptr);
  // A new sequence's whole prompt (P tokens from position 0) in chunk-sized pieces, layer by layer: each layer's
  // weights are dequantized once for all chunks. Same kernels on the same inputs as forward() chunk by chunk, so
  // the same results; RAGON_METAL_LAYER_MAJOR=0 runs the chunk loop instead. Returns the number of reusable rows (P and the last row's logits
  // on success). A partially written layer-major window has no reusable recurrent state.
  int prefill_rows(const uint32_t* ids, int P, const std::atomic<bool>* cancelled);
  bool prefill(const uint32_t* ids, int P, const std::atomic<bool>* cancelled = nullptr);
  // Greedy decode without a CPU round trip a token: greedy_begin(id0, banned, n) puts the first id on the device;
  // each greedy_step(pos) encodes one token, picks the next id on the GPU (the largest logit outside banned, ties to
  // the lower id) into the device's id slot and commits without waiting, so the next step is encoded while this one
  // runs. greedy_wait(k) blocks until step k has run; greedy_out(k) is then {id, top, second} (floats as bits).
  void greedy_begin(uint32_t id0, const std::vector<int>& banned, int steps);
  void greedy_step(int pos);
  void greedy_wait(int k);
  const uint32_t* greedy_out(int k) const { return gout_.host<uint32_t>() + size_t(k) * 3; }
  const float* logits() const { return logits_.host<float>(); }
  int vocab() const { return V_; }
  int chunk() const { return C_; }
  std::vector<int> eos_ids;
  // The DFlash2 drafter (METAL spec, lane 7): draft_load maps it; from then on every forward captures the
  // drafter's target features and writes its context K/V (verify rows wait for the commit). speculate() runs one
  // step at pos: the anchor (the next token, not fed yet) and B - 1 drafted tokens through the target at once, the
  // longest prefix the target's greedy pick agrees with, plus the target's own next token. out gets those n >= 1
  // tokens (the last is the next anchor, not fed); returns n, or -1 when a verify row's top logit is not finite.
  // The accepted rows' GDN state and drafter context are committed into the command buffer that the next GPU work
  // (the next step, or any forward) runs first.
  // With sampling set, the step samples instead: each drafted token is drawn from the selector's softmax over its
  // 16 candidates at the request's temperature, and the chain is accepted by the standard rule against the target's
  // distribution from each row's top-k logits (core/accept.hpp), so the tokens are distributed as plain sampling.
  struct SpecSampling {
    float temperature = 1.f, top_p = 1.f, min_p = 0.f;
    int top_k = 20;  // 1..64
    std::mt19937_64* rng = nullptr;
  };
  void draft_load(const std::string& dir);
  // The drafter's sparse head (BACKLOG 19, core/sparse_head.cu on CUDA): model.safetensors in dir with us, vt and
  // fixed. Each draft step then scores the fixed rows, the session's context vocabulary and the RAGON_SH_DYNAMIC rows
  // the rank-256 copy rates best, instead of the whole head; a session whose last RAGON_SH_WINDOW tokens fall
  // outside them too often (above RAGON_SH_HI, back below RAGON_SH_LO) drafts with the full head. The target
  // verifies every token, so only the proposals change. RAGON_DRAFT_HEAD=full keeps the full head.
  void sparse_head_load(const std::string& dir);
  bool sparse_head() const { return sh_on_; }
  long sh_sparse_steps = 0, sh_full_steps = 0, sh_fallbacks = 0;
  bool has_draft() const { return !dl_.empty(); }
  int draft_block() const { return dblock_; }
  // defer: the accepted rows are not committed yet; spec_commit(k) then commits the first k of the n rows (1 <= k
  // <= n), so a request that stops inside the block leaves the model's sequence at exactly the tokens it kept.
  // fixed (the context lookup's tokens, see lookup()): verified in place of the drafter's chain, B ignored; the
  // drafter does not run that step (its ring takes the accepted rows at the commit as always).
  // masks (structured output, RowMasks): the matcher, already past the anchor. Each verify row then decides among
  // the ids it allows after the tokens before it on its path (greedy: the allowed id with the highest logit;
  // sampling: the top-k among the allowed ids), as the host loop's masked pick does; a tree's dead nodes are never
  // accepted (the CUDA engine's rule). The matcher ends where it was, so the caller feeds it the kept tokens. No
  // banned ids with masks.
  int speculate(uint32_t anchor, int pos, int B, const std::vector<int>& banned, uint32_t* out,
                const SpecSampling* sampling = nullptr, bool defer = false,
                const std::vector<uint32_t>* fixed = nullptr, RowMasks* masks = nullptr);
  // The verify row the last speculate() step chose its i-th returned token from (0 <= i < n): i on a chain, the
  // accepted path's row on a tree; logits() + row * vocab() is that row's raw logits until the next forward.
  int spec_row(int i) const { return int(pend_path_[i]); }
  // The context lookup (core/lookup.hpp, the CUDA engine's rule): when the history and the anchor end in a run of
  // at least kLookupMatch tokens that occurred before, the tokens that followed it there, at most kLookupMax
  // (a verify of up to 15 rows costs about what 8 do with gemv_tc); otherwise none. At 32K on the M5 Pro the copy
  // chain lifts the tokens a step from 5.2 to 6.9 offline, against the same greedy ids.
  static constexpr int kLookupMatch = 8, kLookupMax = 14;
  static std::vector<uint32_t> lookup(const std::vector<uint32_t>& history, uint32_t anchor);
  long lookup_steps = 0;  // speculate() steps that verified a lookup chain
  // Greedy steps verify a tree (core/tree.hpp, the CUDA engine's shape): the drafter's chain plus kTreeNodes more
  // lattice paths, best first at temperature 1.5, 15 rows in all; the accepted path is still the target's greedy
  // continuation. Offline against fixed greedy ids on the M5 Pro: 5.70 -> 6.33 tokens a step on a short prompt.
  static constexpr int kTreeNodes = 7;
  // Past kTreeWidePos the tree keeps to one verify attention group of 8 rows (the drafter's first token plus 6
  // best-first nodes): each group reads every key, so a 15-row tree pays the attention twice. On the M5 Max at
  // 100K the 15-row tree cut writing speed from 142 to 128 tokens/s.
  static constexpr int kTreeWidePos = 16384, kTreeNarrowNodes = 6;
  long tree_steps = 0, tree_side = 0;  // tree verifies, and those whose accepted path left the chain
  // Cost-driven rows (RAGON_METAL_ROWS=cost; off by default because step boundaries then follow measured times, so
  // greedy text can differ from run to run). Each greedy step takes the shape with the most tokens per millisecond
  // measured so far: before the draft, a lookup chain against drafting; after it, the tree against the chain alone,
  // per bucket of the chain's expected accepted length. A cycle's time runs from one speculate() to the next on the
  // same sequence (commit and host work included). Every (bucket, shape) is tried kRowTries times first and again on
  // every kRowProbe-th step, so the table follows the context length as it grows.
  static constexpr int kRowTries = 4, kRowProbe = 32;
  long row_lookup_declined = 0, row_tree_declined = 0;  // steps the cost rule turned a lookup or a tree down
  void spec_commit(int k);
  void spec_drop() { pend_n_ = 0; }  // a failed request: the deferred step is never committed
  // Session slots (eng-metal-sessions-1): slots_init(n, snaps) after the drafter and the sparse head gives the model
  // n independent sequences, each with its own attention KV cache, GDN conv and recurrent state, drafter K/V ring and
  // sparse-head context (slot 0 is the state load() made). use_slot(s) points every later forward at slot s.
  // A snapshot holds a slot's position-free state at one position (GDN, drafter ring, sparse head): the KV cache is
  // indexed by position, so a slot's rows [0, pos) and its snapshot at pos restore that sequence exactly, in place
  // or in another slot (fork: copy_kv the prefix rows, then snap_load). Copies are GPU blits ordered with the work.
  void slots_init(int n, int snaps, bool reserve_snapshots = false);
  int slots() const { return int(slots_.size()); }
  int slot() const { return cur_; }
  int snaps() const { return nsnap_; }
  void use_slot(int s);
  void copy_kv(int src, int rows);   // slot src's KV rows [0, rows) into the current slot
  // logits: the snapshot also keeps logits() (the row of its last position, one vocabulary of floats): taken right
  // after a prompt is read, it lets the same prompt start again with nothing read (snap_load with logits restores it).
  void snap_save(int k, bool logits = false);
  // The next forward() also saves the current slot's state after its first row rows (0 < row < T) into snapshot k,
  // without logits (the forward keeps only its last row's): the snapshot at a turn's last header costs no second
  // forward (each forward reads every weight once).
  void snap_within(int row, int k);
  void snap_load(int src, int k, bool logits = false);  // slot src's snapshot k into the current slot
  size_t slot_bytes() const, snap_bytes() const;
  // The drive tier of reopen writes and reads a slot's state in place (unified memory: no staging copy). Both wait for
  // the GPU first; the spans stay valid until the next call that queues work.
  // kv_bytes: slot s's KV rows [row0, row0 + rows), every attention layer's K, V (and int8 scales) in layer order.
  // snap_state: snapshot k of slot s with its logits: GDN and drafter state, sparse-head mask and window, the logits
  // row; make: allocates them first (a snapshot loaded from the drive). snap_scalars: its sparse-head counters.
  // snap_lacks: what a snapshot misses to be saved (null: nothing). Ask it first: snap_state of one that misses
  // something ends the process, and every other conversation with it.
  struct Bytes {
    uint8_t* p;
    size_t n;
  };
  std::vector<Bytes> kv_bytes(int s, int row0, int rows);
  size_t kv_row_bytes() const;
  const char* snap_lacks(int s, int k) const;
  std::vector<Bytes> snap_state(int s, int k, bool make);
  size_t snap_state_bytes() const;
  std::array<int32_t, 8> snap_scalars(int s, int k) const;
  void snap_set_scalars(int s, int k, const std::array<int32_t, 8>& v);
  // The slot's shape as loaded, and as plan_shape() reads it from the checkpoints' config.json before anything is
  // loaded (slot_plan.hpp): ragon-serve plans its memory with the second and checks it equals the first once loaded.
  SlotShape slot_shape() const;
  static SlotShape plan_shape(const std::string& dir, const std::string& draft_dir, int chunk);
  double spec_s[3] = {0, 0, 0};  // host seconds in the draft, the verify and the accept (commit encoding included)
  long spec_steps = 0, spec_tokens = 0;
  int last_verify_rows = 0;  // includes the anchor and any extra tree rows
  long lookup_accepted = 0;
  // RAGON_METAL_PROF=1: sync after each block and add its GPU seconds to prof[0..3] = attention, GDN, MLP, head;
  // prof[4] = the GDN recurrence alone (part of prof[1]).
  double prof[5] = {0, 0, 0, 0, 0};
  double gpu_s = 0;  // GPU time of forward()'s last command buffer, summed (a decode step is one command buffer)
  // RAGON_METAL_PROF=2 also syncs after each prefill matmul pass: pm[0..4] = weight dequant, x to half, matmul,
  // store, silu_mul; pm[5] = the other work queued before each matmul (these seconds are then missing from
  // prof[0..3]). RAGON_METAL_PROF=4 also syncs around each GEMV (decode): pm[2] = the GEMVs, pm[5] = the rest.
  double pm[6] = {0, 0, 0, 0, 0, 0};
  double dpm[5] = {0, 0, 0, 0, 0};  // RAGON_METAL_PROF=5: draft-step sections (speculate)

 private:
  static constexpr int kDraftWindow = 2048;  // the drafter's window when its config names none
  static constexpr int kVerifyRows = 16;     // verify rows the saved GDN inputs hold
  // y[T][N] (=|+=) x[T][K] W^T: GEMV kernels for decode and short chunks, tensor-op matmul for T >= mm_min_.
  // mode 2 (prefill matmul only, see mm_fused()): y = silu(y) * (x W^T), the MLP up projection over the gate.
  // reuse_x: x is the input of the previous gemv call and unchanged since, so its half copy is kept.
  // mode 3 (prefill matmul only): as mode 2, but the result goes only to xh2_ as half, the A of the next gemv;
  // xa: the half A that a mode-3 gemv wrote (skips the x_half pass; x is then unused).
  // group: one group of a 9..63-row call (gemv8 even for a 1-row group).
  void gemv(const Lin& l, View x, View y, int T, int ldx, int ldy, bool add, int mode = 0, bool reuse_x = false,
            View xa = View{}, bool group = false);
  bool mm_fused(const Lin& l, int T) const { return !mm_old_ && use_mm(l, T); }
  bool use_mm(const Lin& l, int T) const;
  void attention_mm(Layer& L, int T, int pos0);
  bool reads_pictures(const uint32_t* ids, int T, int pos0) const;  // rows pos0 .. touch one; the ids and the places agree
  void picture_rows(int T, int pos0, const PictureRows& rows);      // the pictures' rows over h_'s
  void picture_turns(int T, int pos0);                              // pcos_ and psin_ for these rows
  id<MTLComputeCommandEncoder> pm_sync(id<MTLComputeCommandEncoder> e, int k);
  // next/T: when next takes the matmul path over these T tokens, the norm also writes out's half copy into xh_
  // (no x_half pass for it); out must be [T][ldo_t] with next.K == ldo_t.
  void norm(View x, View w, View z, View out, int rows, int n, int rpt, int ldt, int ldh, int ldo_t, int ldo_h,
            int mode, float scale = 1.0f, const Lin* next = nullptr, int T = 0);
  void gdn(Layer& L, int T, const Dump& dump, const std::string& tag);
  void layer(size_t i, int T, int pos0, const Dump& dump);  // one decoder layer over h_'s T rows
  void dequant(id<MTLComputeCommandEncoder> e, const Lin& l, View out);
  void attention(Layer& L, int T, int pos0, const Dump& dump, const std::string& tag);
  Lin lin(const std::string& prefix) { return lin_of(ck_, prefix); }
  Lin lin_of(Checkpoint& ck, const std::string& prefix);
  // drafter
  void capture(int T, int pos0, size_t layer);  // the target layer's rows inside [cap_lo_, cap_hi_) into cap_
  void draft_materialize(int n, int pos0, int r0 = 0);  // cap_ rows r0 .. r0+n-1 (positions pos0 ..) into the ring
  void draft_forward(int B, uint32_t anchor, int pos);
  void sh_observe(const uint32_t* ids, int n, int pos0);  // tokens of the history at pos0 ..
  void sh_reset();
  void sh_rewin();
  bool sh_decide();          // true: this step drafts with the sparse head
  void sh_head(int E);       // the selection and the selected rows' logits (E x sh_cap_) into logits_
  Checkpoint shck_;
  bool sh_on_ = false, sh_full_ = true;
  View sh_us_, sh_vt_, sh_mask_, sh_keys_, sh_hist_, sh_state_, sh_counts_, sh_rows_, sh_nrows_, sh_p_;
  std::vector<uint8_t> sh_fixed_, sh_win_;
  int sh_nfixed_ = 0, sh_cap_ = 0, sh_dyn_ = 16384, sh_ctxmax_ = 32768, sh_W_ = 64, sh_ctx_ = 0, sh_n_ = 0;
  int sh_wpos_ = 0, sh_wn_ = 0, sh_novel_ = 0;
  double sh_hi_ = 0.15, sh_lo_ = 0.08;
  bool sh_verbose_ = false;
  void commit(int n, int pos0);
  void gather_path(int k);  // a tree step's first k accepted rows to depths 0 .. k-1 (GDN inputs, KV, features)
  int pend_n_ = 0, pend_pos_ = 0;  // a deferred speculate step: its rows and the history they add
  uint32_t pend_h_[16] = {};
  uint32_t pend_path_[16] = {};  // its accepted rows (a tree's row indices; a chain's are 0, 1, ..)
  View tree_;                     // the step's TreeDesc (kernels.metal)
  bool tree_on_ = false;          // the forward running is a tree verify
  struct RowStat {
    double tok = 0, ms = 0;  // running means (weight 1/16 after the first kRowTries samples)
    long n = 0;
  };
  bool row_cost_ = false;
  RowStat row_stat_[5][2] = {};  // [bucket 0..3][chain, tree]; [4][draft, lookup]
  long row_step_ = 0;
  struct RowPending {
    int bucket = -1, shape = 0, slot = 0, end = 0, tok = 0;
    std::chrono::steady_clock::time_point t0;
  } row_pend_;
  bool row_pick(int bucket);  // true: shape 1 (tree, or the lookup in bucket 4)
  void row_record(int bucket, int shape, double tok, double ms);
  struct ShHost {  // the sparse head's host state of one sequence
    int ctx = 0, n = 0, wpos = 0, wn = 0, novel = 0;
    bool full = true;
    std::vector<uint8_t> win;
  };
  void sh_get(ShHost& h) const;
  void sh_set(const ShHost& h);
  struct Snap {
    bool saved = false;
    View gdn, ring;  // every GDN layer's conv state and S, every drafter layer's K/V ring, packed
    std::vector<uint8_t> mask;
    ShHost sh;
    std::vector<float> logits;  // empty: not kept
  };
  void reserve_snap(Snap& snapshot);
  struct Slot {
    std::vector<View> kc, vc, ks, vs, conv, S, dkc, dvc;  // by layer index (empty where the layer has none)
    View mask;
    ShHost sh;
    std::vector<Snap> snaps;
    std::vector<PictureSpan> pictures;
  };
  std::vector<Slot> slots_;
  int cur_ = 0, nsnap_ = 0;
  std::vector<PictureSpan> pictures_;  // the current slot's
  bool turns_ = false;                 // the forward running reads a picture: its rows turn by pcos_ and psin_
  View pcos_, psin_, prow_;            // a chunk's turns [row][half_rot], and which row of its picture each one is
  int cut_ = 0, cut_k_ = -1;  // snap_within: armed for the next forward, then the forward's own (gdn() reads it)
  Snap& snap_buf(int k);       // the current slot's snapshot k, its buffers allocated on first use
  size_t snap_gdn_off(size_t li) const;  // where GDN layer li's conv state (then its S) sits in Snap::gdn
  void snap_ring(Snap& P);     // the drafter rings into P (GPU copies, ordered with the work)
  void snap_host(Snap& P);     // the sparse head's host state into P
  void copy_rows(View src, View dst, int rows, int cols, int lds, int ldd);
  Checkpoint dck_;
  std::vector<DraftLayer> dl_;
  std::vector<int> feat_;  // target layer -> feature slot (-1: none)
  Lin dfc_, dsel_;
  View dxb_;  // prefill: the captured rows in bf16, the fc matmul's A (empty: the fc runs as a GEMV)
  View dhnorm_, dnorm_, dpred_, dsucc_;
  int dH_ = 0, dI_ = 0, dHq_ = 0, dKV_ = 0, dblock_ = 8, dgroups_ = 0, dwin_ = kDraftWindow, ring_ = 0, dmask_ = 0, nfeat_ = 0;
  float dtheta_ = 1e7f, deps_ = 1e-6f;
  int cap_lo_ = 0, cap_hi_ = 0, cap_rows_ = 0;
  View cap_, dctx_, dres_, dh_, dh2_, dcoef_, dq_, dk_, dv_, dattn_, dg_, du_, dout_, dunary_, dcand_, dhp_, dscores_,
      dids_, vout_;
  bool verify_ = false;
  bool fp8_tc_ = false;  // RAGON_METAL_FP8_VERIFY_TC=1: FP8 verify rows on gemv_tc (model.mm, off until its quality night)
  int vmax_ = kVerifyRows;              // verify rows the saved GDN inputs hold
  std::vector<View> vpre_, vg_, vbeta_;  // per GDN layer: the verify rows' conv input, g and beta

  Queue* q_ = nullptr;
  Checkpoint ck_;
  std::vector<Layer> layers_;
  View embed_, final_norm_;
  Lin head_;
  int H_ = 0, KV_ = 0, D_ = 0, Hk_ = 0, Hv_ = 0, Dk_ = 0, Dv_ = 0, hidden_ = 0, ffn_ = 0, V_ = 0, rot_ = 0;
  int max_ctx_ = 0, C_ = 0, Ct_ = 0,  // Ct_: the most rows a prompt's last chunk takes (prefill)
      nchunk_max_ = 32, mm_min_ = 64, logit_rows_ = 0;
  size_t part_rows_ = 0;  // rows x key chunks the attention partials buffer holds
  bool attn_gqa_ = true;
  int mq_nch_ = 32;  // verify attention key chunks (RAGON_METAL_MQ_NCH, 0: the decode kernel per row)
  View xt_;  // x of a 2..16-row GEMV for gemv_tc: 16 half rows, k permuted per weight format (x_half_t)
  size_t xt_cap_ = 0;
  const void* xt_buf_ = nullptr;  // what xt_ holds: x's buffer, offset, K, T, ldx, weight format
  size_t xt_off_ = 0;
  uint32_t xt_k_ = 0, xt_t_ = 0, xt_ld_ = 0, xt_fmt_ = 0;
  bool mm_old_ = false;  // RAGON_METAL_MM_OLD=1: the lane 2 prefill matmul (64x64 tiles, separate store pass)
  const void* xh_buf_ = nullptr;  // what xh_ holds: x's buffer, offset, K, T, ldx
  size_t xh_off_ = 0;
  uint32_t xh_k_ = 0, xh_t_ = 0, xh_ld_ = 0;
  bool xh_fresh_ = false;  // a norm just wrote xh_ for the next gemv (as reuse_x for that one call)
  bool xh_fuse_ = true;    // RAGON_METAL_XH_OLD=1: the separate x_half passes (lane 3)
  // Decode (one row): the residual-stream rmsnorms after layer 0 fold into the GEMVs around them. The GEMV that adds
  // into h_ while fold_out_ is set writes fxw_ = h * (1 + fold_out_) and fpart_ (sums of h*h, 8 rows each); a GEMV
  // of xn_ while fold_in_ is set reads fxw_ and scales by the rms from fpart_. Not bit-exact with the norm pass (the
  // scale goes after the dot). RAGON_METAL_NORM_FOLD=0 runs the norm passes.
  bool fold_ = true, fold_in_ = false;
  View fold_out_, fxw_, fpart_;
  View xh2_;               // half silu(gate)*up, the MLP down projection's A (mode 3)
  bool kv8_ = false;  // int8 KV cache option (RAGON_METAL_KV=int8)
  uint32_t flash_dbg_ = 0;  // flash timing probes (RAGON_METAL_FLASH_DBG, wrong results): skip 1 rescale, 2 PV, 4 softmax, 16 QK; 8 QK via registers
  int tile_lay_ = 0;   // this GPU's tile layout (probe_layouts): 0 M5, 1 the M2 pair layout; picks the gemv_tc variant
  int flash_lay_ = 0;  // the attn_flash2 variant: tile_lay_ unless RAGON_METAL_FLASH_LAY forces it
  bool flash_w_ = false;  // prefill rows through attn_flash2w (128 keys an iteration): layout 0 and probe_w128 (RAGON_METAL_FLASH_W=0: off)
  int attn_flash_ = 2;  // prefill attention (RAGON_METAL_ATTN_FLASH): 0 = S/P matmuls; 2 = flash2 (softmax in registers);
                        // 4, 8, 128, 192 = the first flash kernel
  View kdq_, vdq_;    // int8 KV: bfloat scratch of one layer's cache for the prefill matmuls
  void to_q4(Lin& l);  // the Mac-native 4-bit projection format, the default (projection.hpp)
  int attn_nch_ = 16, attn_chunk_min_ = 64;  // fused decode attention: max key chunks, min keys a chunk
  int prof_ = 0;
  size_t wdq_cap_ = 0;
  float eps_ = 1e-6f;
  // activations [C][...] f32
  View gout_;
  std::vector<id<MTLCommandBuffer>> gcb_;  // the last command buffer of each greedy step
  std::vector<uint32_t> gban_;
  int gstep_ = 0;
  bool greedy_ = false;  // inside greedy_step: forward() ends with the pick and a commit instead of a sync
  View ids_, h_, xn_, qkv_, zb_, ab_, bb_, core_, gated_, qg_, kb_, vb_, ob_, part_, gb_, ub_, logits_, cos_, sin_;
  // prefill matmul scratch: half weights, half activations, f32 product; attention Q, scores, probabilities
  View wdq_, xh_, mmc_, qb_, S_, P_;
  // layer-major prefill: the whole prompt's hidden rows and one layer's half weights
  View hall_, wlay_;
  bool layer_major_ = true;
  int win_ = 16;  // layer-major prefill: chunks a window (RAGON_METAL_PREFILL_WINDOW), the rows hall_ holds
  // prefill: the next matmul's weight is expanded into the other half-weight slot (wdq2_) while the current matmul
  // runs, in a concurrent encoder that keeps a barrier before every other dispatch
  View wdq2_;
  std::map<const Lin*, const Lin*> mm_next_;  // the matmul that follows each one in a prefill forward
  const Lin* pf_lin_ = nullptr;               // the weight expanded into slot pf_slot_ ahead of its matmul
  int pf_slot_ = 0;
  void plan_prefetch();
  bool conc_ = true;  // decode: a concurrent encoder, barriers only between dependent dispatches (RAGON_METAL_CONC)
  int flush_ = 4;  // decode: commit the command buffer every flush_ layers so the GPU starts while the CPU encodes
  // chunked GDN prefill (RAGON_METAL_GDN_OLD=1 keeps the token loop): half q/k/v, per (sub-chunk, head) W, Uv, A2, lg
  View gq_, gk_, gv_, gW_, gU_, gA2_, glg_;
  double gtp_[3] = {0, 0, 0};  // RAGON_METAL_PROF=3: the chunked kernels apart (measurement only)
  long gtn_ = 0;
  int gdn_min_ = 64;  // chunk sizes from which the chunked recurrence runs; 0 = never
  // Neural Engine feed-forward slice (on by default except with the pair tile layout, gpu_support.hpp; RAGON_METAL_ANE=0 turns it off, 1 on, "fail" forces every compile to
  // fail): the last ane_ne_ intermediate channels of layer-major prefill chunks run on the ANE while the GPU does the
  // rest. On by default because 39 SWE-bench tasks solved 28 with it against 25-27 without (M5 Max, 3584 channels).
  int ane_mode_ = 1;  // 0 off, 1 on, 2 on with the compile forced to fail
  int ane_ne_ = 0;    // channels on the ANE (0: not set up, or given up for good)
  long ane_room_mb_ = -1;  // set_ane_room_mb
  std::string ane_note_;
  bool ane_copy_ = false;  // the GPU buffers are copies of the ANE surfaces
  std::unique_ptr<ane::Ffn> ane_;
  View ane_in_, ane_out_;
  void ane_setup();                       // at load (ane_prepare): open the client and pick the share
  void ane_prepare();                     // at load: every layer's slice built, so no request pays the compile
  void wlay_alloc();                      // the layer-major staging buffer wlay_, once
  int ane_calibrate(Layer& L);            // the share: trial slices against the GPU's FFN time, kept on disk per machine
  void ane_build(size_t i, Layer& L);     // layer i's int8 slice from the dequantized half weights in wlay_
  void ane_room_off(int channels);        // the split off: its working set does not fit ane_room_mb_ (ane_note_)
  bool ane_layer(size_t i, int T) const;  // layer i's chunk of T rows takes the split
  void ane_tail_gpu(Layer& L, int T);     // the slice on the GPU after an ANE failure
};

}  // namespace ragon::metal
