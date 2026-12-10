#include "backend/metal/ane_plan.hpp"
#include "backend/metal/model.hpp"
#include "backend/metal/args.hpp"
#include "backend/metal/tiles.hpp"

#include <dispatch/dispatch.h>

#include "core/accept.hpp"
#include "core/lookup.hpp"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace ragon::metal {

[[noreturn]] static void fail(const std::string& msg) {
  std::fprintf(stderr, "metal model: %s\n", msg.c_str());
  std::exit(2);
}

static int pad64(int n) { return (n + 63) / 64 * 64; }

static NSDictionary* read_json(const std::string& path) {
  NSData* d = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
  if (!d) fail("cannot read " + path);
  NSError* err = nil;
  id j = [NSJSONSerialization JSONObjectWithData:d options:0 error:&err];
  if (![j isKindOfClass:[NSDictionary class]]) fail("bad json " + path);
  return j;
}

static float bf16_to_f32(uint16_t v) {
  uint32_t u = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// ---- checkpoint ---------------------------------------------------------------------------------

void Checkpoint::open(Queue& q, const std::string& dir) {
  q_ = &q;
  const std::string ix = dir + "/model.safetensors.index.json";
  const bool single = ![[NSFileManager defaultManager] fileExistsAtPath:[NSString stringWithUTF8String:ix.c_str()]];
  NSDictionary* wm = single ? @{} : read_json(ix)[@"weight_map"];
  if (single) {  // one model.safetensors: the names come from its header
    Shard s;
    s.path = dir + "/model.safetensors";
    shards_.push_back(s);
  }
  std::map<std::string, int> file_ix;
  for (NSString* k in wm) {
    std::string f = [wm[k] UTF8String];
    if (!file_ix.count(f)) {
      file_ix[f] = int(shards_.size());
      Shard s;
      s.path = dir + "/" + f;
      shards_.push_back(s);
    }
    where_[[k UTF8String]] = file_ix[f];
  }
  const size_t page = size_t(getpagesize());
  for (Shard& s : shards_) {
    int fd = ::open(s.path.c_str(), O_RDONLY);
    if (fd < 0) fail("cannot open " + s.path);
    struct stat st;
    fstat(fd, &st);
    s.size = size_t(st.st_size);
    s.mtime_ns = int64_t(st.st_mtimespec.tv_sec) * 1000000000 + st.st_mtimespec.tv_nsec;
    const size_t len = (s.size + page - 1) / page * page;
    void* p = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) fail("mmap " + s.path);
    s.base = static_cast<const uint8_t*>(p);
    uint64_t n;
    std::memcpy(&n, s.base, 8);
    s.data = 8 + n;
    NSData* hd = [NSData dataWithBytesNoCopy:(void*)(s.base + 8) length:n freeWhenDone:NO];
    NSError* err = nil;
    s.hdr = [NSJSONSerialization JSONObjectWithData:hd options:0 error:&err];
    if (!s.hdr) fail("bad header " + s.path);
    if (single)
      for (NSString* k in s.hdr)
        if (![k isEqualToString:@"__metadata__"]) where_[[k UTF8String]] = 0;
    mapped_ += s.size;
  }
}

void Checkpoint::mem_log() const {
  const size_t page = size_t(getpagesize());
  for (const Shard& s : shards_) {
    if (!s.base) continue;
    const size_t len = (s.size + page - 1) / page * page;
    std::vector<char> v(len / page);
    size_t in = 0;
    if (mincore((caddr_t)s.base, len, v.data()) == 0)
      for (char c : v) in += (c & MINCORE_INCORE) != 0;
    const size_t sl = s.path.rfind('/');
    std::fprintf(stderr, "  %s: %.2f GiB mapped, %.2f GiB in memory\n", s.path.substr(sl + 1).c_str(),
                 double(s.size) / (1 << 30), double(in * page) / (1 << 30));
  }
  if (!shards_.empty())
    std::fprintf(stderr, "  wrapped no-copy %.2f GiB, copied %.2f GiB\n", double(wrapped_) / (1 << 30),
                 double(copied_) / (1 << 30));
}

std::string Checkpoint::identity() const {
  std::string id;
  for (const Shard& s : shards_)
    id += s.path + " " + std::to_string(s.size) + " " + std::to_string(s.mtime_ns) + "\n";
  return id;
}

const uint8_t* Checkpoint::locate(const std::string& name, Tensor& t) {
  auto it = where_.find(name);
  if (it == where_.end()) fail("missing tensor " + name);
  Shard& s = shards_[it->second];
  NSDictionary* e = s.hdr[[NSString stringWithUTF8String:name.c_str()]];
  t.dtype = [e[@"dtype"] UTF8String];
  for (NSNumber* d in e[@"shape"]) t.shape.push_back([d longLongValue]);
  NSArray* offs = e[@"data_offsets"];
  const size_t a = [offs[0] unsignedLongLongValue], b = [offs[1] unsignedLongLongValue];
  t.bytes = b - a;
  return s.base + s.data + a;
}

// A 16-byte-aligned tensor is wrapped no-copy over just the pages it covers: the tensors the model never
// keeps (FP8 sources once converted to Q4, the vision tower, the MTP head) are never part of a Metal buffer,
// so binding a weight wires only live bytes. An unaligned tensor (or a refused wrap) is copied.
// Weights are only read once loaded: untracked, so a step binding hundreds of tensor buffers costs no hazard tracking.
static const MTLResourceOptions kWeightOpts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;

Tensor Checkpoint::get(const std::string& name) {
  Tensor t;
  const uint8_t* p = locate(name, t);
  const uintptr_t page = uintptr_t(getpagesize());
  const uintptr_t lo = uintptr_t(p) / page * page, hi = (uintptr_t(p) + t.bytes + page - 1) / page * page;
  id<MTLBuffer> b = nil;
  if (uintptr_t(p) % 16 == 0 && t.bytes) {
    b = [q_->dev newBufferWithBytesNoCopy:(void*)lo length:hi - lo options:kWeightOpts
                              deallocator:nil];
    if (b) {
      wrapped_ += hi - lo;
      t.v = {b, size_t(uintptr_t(p) - lo)};
      return t;
    }
  }
  b = [q_->dev newBufferWithBytes:p length:(t.bytes ? t.bytes : 16) options:kWeightOpts];
  if (!b) fail("buffer for " + name);
  copied_ += t.bytes;
  t.v = {b, 0};
  return t;
}

View Checkpoint::f32(const std::string& name) {  // read from the mapping: no GPU buffer for the source
  Tensor t;
  const uint8_t* p = locate(name, t);
  size_t n = 1;
  for (int64_t d : t.shape) n *= size_t(d);
  View out = q_->alloc(n * 4);
  float* o = out.host<float>();
  if (t.dtype == "BF16") {
    for (size_t i = 0; i < n; ++i) {
      uint16_t v;
      std::memcpy(&v, p + 2 * i, 2);
      o[i] = bf16_to_f32(v);
    }
  } else if (t.dtype == "F32") {
    std::memcpy(o, p, n * 4);
  } else {
    fail(name + ": unexpected dtype " + t.dtype);
  }
  return out;
}

float Checkpoint::scalar(const std::string& name) {
  Tensor t;
  const uint8_t* p = locate(name, t);
  if (t.dtype == "F32") {
    float f;
    std::memcpy(&f, p, 4);
    return f;
  }
  if (t.dtype == "BF16") {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return bf16_to_f32(v);
  }
  fail(name + ": unexpected scalar dtype " + t.dtype);
}

// ---- model --------------------------------------------------------------------------------------

static const char* kPfx = "model.language_model.";

Lin Model::lin_of(Checkpoint& ck_, const std::string& prefix) {
  Lin l;
  Tensor w;
  const uint8_t* wb = ck_.bytes(prefix + ".weight", w);
  l.N = uint32_t(w.shape[0]);
  if (w.dtype == "U8") {  // NVFP4 and FP8: read by Model::tile only (the GPU reads the tiles)
    l.fmt = Lin::kNvfp4;
    l.K = uint32_t(w.shape[1] * 2);
    l.src_w = wb;
    Tensor s;
    l.src_sc = ck_.bytes(prefix + ".weight_scale", s);
    l.scale = ck_.scalar(prefix + ".weight_scale_2");
  } else if (w.dtype == "F8_E4M3") {
    l.fmt = Lin::kFp8;
    l.K = uint32_t(w.shape[1]);
    l.src_w = wb;
    l.scale = ck_.scalar(prefix + ".weight_scale");
  } else if (w.dtype == "BF16") {
    l.fmt = Lin::kBf16;
    l.K = uint32_t(w.shape[1]);
    l.w = ck_.get(prefix + ".weight").v;
  } else {
    fail(prefix + ": unsupported weight dtype " + w.dtype);
  }
  if (l.K % 256) fail(prefix + ": K not a multiple of 256");
  return l;
}

// mmt's K split: the fewest of 1, 2, 4, 8 threadgroups a 64-column strip that makes 1024 threadgroups (more loads in
// flight: the down projection, N 5120 K 17408 at 32 rows, 500 us unsplit and 240 us split 4 ways on the M5 Max),
// each split a whole number of 64-k steps.
constexpr size_t kMmpSlot = size_t(2048) * 64 * 64 * 4;  // mmt_split stops below 2048 strips: 64 rows of each
// mmt takes up to 128 rows (a short prompt, a new turn) instead of the whole-weight decode of the matmul path: that
// decode is a fixed ~0.5 s a forward on the M5 Pro (64 rows 0.74 s vs 32 rows 0.16 s), mmt128 runs 1.5 ms a 17408x5120.
constexpr int kMmtRows = 128;
static uint32_t mmt_split(uint32_t N, uint32_t K) {
  uint32_t s = 1;
  while (s < 8 && N / 64 * s < 1024 && K / 64 % (2 * s) == 0) s *= 2;
  return s;
}

void Model::load(Queue& q, const std::string& dir, int max_ctx, int chunk, bool full_logits) {
  q_ = &q;
  if (const char* kv = std::getenv("RAGON_METAL_KV")) {
    if (std::string(kv) == "int8") kv8_ = true;
    else if (std::string(kv) != "bf16") fail(std::string("RAGON_METAL_KV: unknown value ") + kv + " (bf16 or int8)");
  }
  max_ctx_ = max_ctx;
  C_ = chunk;
  NSDictionary* cfg = read_json(dir + "/config.json");
  NSDictionary* tc = cfg[@"text_config"] ? cfg[@"text_config"] : cfg;
  auto I = [&](NSString* k) { return [tc[k] intValue]; };
  hidden_ = I(@"hidden_size");
  ffn_ = I(@"intermediate_size");
  V_ = I(@"vocab_size");
  H_ = I(@"num_attention_heads");
  KV_ = I(@"num_key_value_heads");
  D_ = I(@"head_dim");
  Hk_ = I(@"linear_num_key_heads");
  Hv_ = I(@"linear_num_value_heads");
  Dk_ = I(@"linear_key_head_dim");
  Dv_ = I(@"linear_value_head_dim");
  eps_ = [tc[@"rms_norm_eps"] floatValue];
  NSDictionary* rp = tc[@"rope_parameters"] ? tc[@"rope_parameters"] : tc;
  double theta = rp[@"rope_theta"] ? [rp[@"rope_theta"] doubleValue] : 1e7;
  double prf = rp[@"partial_rotary_factor"] ? [rp[@"partial_rotary_factor"] doubleValue] : 0.25;
  rot_ = int(D_ * prf);
  if (D_ != 256 || Dk_ != 128 || hidden_ % 256) fail("kernel shape assumptions (head_dim 256, Dk 128) do not hold");
  id eos = tc[@"eos_token_id"] ? tc[@"eos_token_id"] : cfg[@"eos_token_id"];
  if ([eos isKindOfClass:[NSArray class]]) {
    for (NSNumber* e in eos) eos_ids.push_back([e intValue]);
  } else if (eos) {
    eos_ids.push_back([eos intValue]);
  }
  // generation_config.json lists every end id (end of text and end of turn); the recipe bans them all
  if (NSDictionary* gen = [[NSFileManager defaultManager]
                              fileExistsAtPath:[NSString stringWithUTF8String:(dir + "/generation_config.json").c_str()]]
                              ? read_json(dir + "/generation_config.json")
                              : nil) {
    id ge = gen[@"eos_token_id"];
    NSArray* gl = [ge isKindOfClass:[NSArray class]] ? ge : (ge ? @[ ge ] : @[]);
    for (NSNumber* x in gl)
      if (std::find(eos_ids.begin(), eos_ids.end(), [x intValue]) == eos_ids.end()) eos_ids.push_back([x intValue]);
  }
  NSArray* types = tc[@"layer_types"];
  const int L = I(@"num_hidden_layers");

  ck_.open(q, dir);
  Tensor emb = ck_.get(std::string(kPfx) + "embed_tokens.weight");
  if (emb.dtype != "BF16") fail("embedding is not BF16");
  embed_ = emb.v;
  final_norm_ = ck_.f32(std::string(kPfx) + "norm.weight");
  head_ = lin(ck_.has("lm_head.weight") ? "lm_head" : std::string(kPfx) + "embed_tokens");

  layers_.resize(L);
  for (int i = 0; i < L; ++i) {
    Layer& Ly = layers_[i];
    const std::string p = std::string(kPfx) + "layers." + std::to_string(i) + ".";
    Ly.attn = [types[i] isEqualToString:@"full_attention"];
    Ly.in_norm = ck_.f32(p + "input_layernorm.weight");
    Ly.post_norm = ck_.f32(p + "post_attention_layernorm.weight");
    if (Ly.attn) {
      const std::string a = p + "self_attn.";
      Ly.q = lin(a + "q_proj");
      Ly.k = lin(a + "k_proj");
      Ly.v = lin(a + "v_proj");
      Ly.o = lin(a + "o_proj");
      Ly.q_norm = ck_.f32(a + "q_norm.weight");
      Ly.k_norm = ck_.f32(a + "k_norm.weight");
      const size_t kvb = kv8_ ? 1 : 2;
      Ly.kc = q.alloc(size_t(pad64(max_ctx)) * KV_ * D_ * kvb);  // padded: prefill matmuls read whole 64-key tiles
      Ly.vc = q.alloc(size_t(pad64(max_ctx)) * KV_ * D_ * kvb);
      if (kv8_) {
        Ly.ks = q.alloc(size_t(pad64(max_ctx)) * KV_ * 4);
        Ly.vs = q.alloc(size_t(pad64(max_ctx)) * KV_ * 4);
      }
    } else {
      const std::string a = p + "linear_attn.";
      Ly.qkv = lin(a + "in_proj_qkv");
      Ly.z = lin(a + "in_proj_z");
      Ly.a = lin(a + "in_proj_a");
      Ly.b = lin(a + "in_proj_b");
      Ly.out = lin(a + "out_proj");
      Ly.conv_w = ck_.f32(a + "conv1d.weight");
      Ly.A_log = ck_.f32(a + "A_log");
      Ly.dt_bias = ck_.f32(a + "dt_bias");
      Ly.gnorm = ck_.f32(a + "norm.weight");
      Ly.conv_state = q.alloc(size_t(3) * Ly.qkv.N * 4);
      Ly.S = q.alloc(size_t(Hv_) * Dv_ * Dk_ * 4);
    }
    Ly.gate = lin(p + "mlp.gate_proj");
    Ly.up = lin(p + "mlp.up_proj");
    Ly.down = lin(p + "mlp.down_proj");
  }

  {
    std::vector<Lin*> ls{&head_};
    for (Layer& Ly : layers_)
      for (Lin* l : {&Ly.qkv, &Ly.z, &Ly.a, &Ly.b, &Ly.out, &Ly.q, &Ly.k, &Ly.v, &Ly.o, &Ly.gate, &Ly.up, &Ly.down})
        ls.push_back(l);
    tile(ck_, ls);
  }
  // Projection weights: the checkpoint's FP8 as shipped (default) or the Mac-native 4-bit option, converted here.
  if (const char* pj = std::getenv("RAGON_METAL_PROJ")) {
    if (std::string(pj) == "q4") {
      // RAGON_METAL_PROJ_KEEP: comma-separated projections that stay FP8 (qkv,z,a,b,out,q,k,v,o).
      const char* kp = std::getenv("RAGON_METAL_PROJ_KEEP");
      const std::string keep = std::string(",") + (kp ? kp : "") + ",";
      static const char* names[] = {"qkv", "z", "a", "b", "out", "q", "k", "v", "o"};
      for (Layer& Ly : layers_) {
        Lin* lins[] = {&Ly.qkv, &Ly.z, &Ly.a, &Ly.b, &Ly.out, &Ly.q, &Ly.k, &Ly.v, &Ly.o};
        for (int i = 0; i < 9; ++i)
          if (lins[i]->fmt == Lin::kFp8 && lins[i]->N && keep.find(std::string(",") + names[i] + ",") == std::string::npos)
            to_q4(*lins[i]);
      }
      q.sync();
    } else if (std::string(pj) != "fp8") {
      fail(std::string("RAGON_METAL_PROJ: unknown value ") + pj + " (fp8 or q4)");
    }
  }

  // A prompt's last chunk may run up to Ct_ rows (the chunk plus an eighth): a tail of 64 rows or more joins the chunk
  // before it instead of running as a chunk of its own (prefill(); 0.08 s off a 2148-token prompt on an M5 Pro).
  Ct_ = C_;
  if (C_ >= 256 && C_ % 64 == 0) Ct_ = C_ + pad64(C_ / 8);  // a folded tail keeps the 64-row tiles of its own chunk
  const size_t C = size_t(pad64(Ct_));  // prefill matmuls write whole 64-row tiles
  const size_t conv_w = size_t(2 * Hk_ * Dk_ + Hv_ * Dv_);
  ids_ = q.alloc(C * 4);
  h_ = q.alloc(C * hidden_ * 4);
  xn_ = q.alloc(C * hidden_ * 4);
  fxw_ = q.alloc(hidden_ * 4);
  fpart_ = q.alloc(hidden_ / 8 * 4);
  if (const char* v = std::getenv("RAGON_METAL_MQ_NCH")) mq_nch_ = std::max(0, std::atoi(v));
  xt_cap_ = size_t(std::max({hidden_, ffn_, H_ * D_, 8192})) * 64;  // 32 half rows
  xt_ = q.alloc(xt_cap_);
  tree_ = q.alloc(sizeof(TreeDesc));
  xp8_cap_ = size_t(std::max({hidden_, ffn_, H_ * D_, 8192})) * 64 * 4;  // kMmtRows half rows of the widest K (mmt)
  xp8_ = q.alloc(xp8_cap_);
  mmp_ = q.alloc(2 * kMmpSlot);
  qkv_ = q.alloc(C * std::max(conv_w, size_t(H_) * 2 * D_) * 4);
  zb_ = q.alloc(C * Hv_ * Dv_ * 4);
  ab_ = q.alloc(C * Hv_ * 4);
  bb_ = q.alloc(C * Hv_ * 4);
  core_ = q.alloc(C * Hv_ * Dv_ * 4);
  gated_ = q.alloc(C * std::max(Hv_ * Dv_, H_ * D_) * 4);
  qg_ = qkv_;  // attention layers reuse the GDN projection buffer
  kb_ = q.alloc(C * KV_ * D_ * 4);
  vb_ = q.alloc(C * KV_ * D_ * 4);
  ob_ = core_;
  gb_ = q.alloc(C * ffn_ * 4);
  ub_ = q.alloc(C * ffn_ * 4);
  const int Cl = pad64(C_);  // all rows' logits: a chunk at most (forward); a folded tail never needs them
  logit_rows_ = full_logits ? Cl : std::min(Cl, 64);  // one 64-row tile: a matmul head writes whole tiles
  logits_ = q.alloc(size_t(logit_rows_) * V_ * 4);
  if (const char* pr = std::getenv("RAGON_METAL_PROF")) prof_ = std::max(1, std::atoi(pr));
  if (const char* c = std::getenv("RAGON_METAL_CONC")) conc_ = std::atoi(c) != 0;
  if (const char* mm = std::getenv("RAGON_METAL_MM_MIN")) mm_min_ = std::max(1, std::atoi(mm));
  mm_old_ = std::getenv("RAGON_METAL_MM_OLD") != nullptr;
  // Prefill: the norms and the MLP up matmul write the next matmul's half A themselves; =1 keeps the x_half passes.
  xh_fuse_ = std::getenv("RAGON_METAL_XH_OLD") == nullptr;
  if (const char* v = std::getenv("RAGON_METAL_NORM_FOLD")) fold_ = std::atoi(v) != 0;
  if (const char* v = std::getenv("RAGON_METAL_LAYER_MAJOR")) layer_major_ = std::atoi(v) != 0;
  if (const char* v = std::getenv("RAGON_METAL_PREFILL_WINDOW")) win_ = std::max(1, std::atoi(v));  // chunks a prefill window
  if (const char* v = std::getenv("RAGON_METAL_FLUSH")) flush_ = std::max(0, std::atoi(v));
  if (const char* v = std::getenv("RAGON_METAL_ANE")) ane_mode_ = std::string(v) == "fail" ? 2 : std::atoi(v) != 0 ? 1 : 0;
  if (const char* v = std::getenv("RAGON_METAL_ROWS")) row_cost_ = std::string(v) == "cost";
  // Decode attention: the GQA-fused kernel by default; RAGON_METAL_ATTN_OLD=1 keeps the per-head kernel for A/B checks.
  attn_gqa_ = std::getenv("RAGON_METAL_ATTN_OLD") == nullptr;
  if (const char* v = std::getenv("RAGON_METAL_ATTN_NCH")) attn_nch_ = std::max(1, std::atoi(v));
  if (const char* v = std::getenv("RAGON_METAL_ATTN_CHUNK_MIN")) attn_chunk_min_ = std::max(4, std::atoi(v));
  // Prefill attention: flash2 by default; RAGON_METAL_ATTN_FLASH=0 keeps the S/P matmuls, 8 the first flash kernel.
  if (const char* v = std::getenv("RAGON_METAL_ATTN_FLASH")) attn_flash_ = std::atoi(v);
  if (attn_flash_ != 0 && attn_flash_ != 2 && attn_flash_ != 4 && attn_flash_ != 8 && attn_flash_ != 128 && attn_flash_ != 192)
    fail("RAGON_METAL_ATTN_FLASH must be 0, 2, 4, 8, 128 or 192");
  if (D_ != 256 || H_ != 6 * KV_) attn_flash_ = 0;
  if (const char* v = std::getenv("RAGON_METAL_FLASH_DBG")) flash_dbg_ = uint32_t(std::atoi(v));
  {  // the kernels' register layouts on this GPU: choose the attention kernels that match, or stop
    bool g8ok = false;
    flash_lay_ = probe_layouts(q, &g8ok);
    // RAGON_METAL_FLASH_LAY=0|1 forces a variant (to reproduce a mismatch; the start-up self-check then judges it)
    if (const char* v = std::getenv("RAGON_METAL_FLASH_LAY")) flash_lay_ = std::atoi(v) == 1 ? 1 : 0;
    flash_w_ = flash_lay_ == 0 && probe_w128(q);
    if (const char* v = std::getenv("RAGON_METAL_FLASH_W")) flash_w_ = flash_w_ && std::atoi(v) != 0;
    if (!g8ok) fail("this GPU's simdgroup 8x8 element layout is not the one gemv8 assumes: unsupported device");
    if (flash_lay_ < 0) {  // neither measured layout: the flash kernels whose softmax goes through threadgroup memory
      if (attn_flash_ == 2) attn_flash_ = 8;
      mq_nch_ = 0;
    }
    static bool said = false;
    if (!said) {
      said = true;
      const char* pre = attn_flash_ == 2 ? (flash_lay_ == 1 ? "attn_flash2_6p" : flash_w_ ? "attn_flash2_6w" : "attn_flash2_6") : attn_flash_ == 8 ? "attn_flash6_8"
                        : attn_flash_ == 0 ? "S/P matmuls" : "attn_flash6 variant";
      const char* ver = mq_nch_ ? (flash_lay_ == 1 ? "attn_flash2_6sp" : "attn_flash2_6s") : "attn_gqa6 per row";
      std::fprintf(stderr, "metal: %s: tile layout %s%s; prefill attention %s, verify attention %s, topk16 threads %u\n",
                   [[q.dev name] UTF8String], flash_lay_ == 0 ? "apple9" : flash_lay_ == 1 ? "apple8-pair" : "UNKNOWN (slow kernels)", std::getenv("RAGON_METAL_FLASH_LAY") ? " (forced by RAGON_METAL_FLASH_LAY)" : "",
                   pre, ver, q.threads("topk16_rows", 1024, true));
    }
  }
  if (std::getenv("RAGON_METAL_GDN_OLD")) gdn_min_ = 0;
  if (const char* v = std::getenv("RAGON_METAL_GDN_MIN")) gdn_min_ = std::max(0, std::atoi(v));
  if (gdn_min_ && Dk_ == 128 && Dv_ == 128 && Hv_ % Hk_ == 0) {
    gq_ = q.alloc(C * Hk_ * Dk_ * 2);
    gk_ = q.alloc(C * Hk_ * Dk_ * 2);
    gv_ = q.alloc(C * Hv_ * Dv_ * 2);
    gW_ = q.alloc(C * Hv_ * Dk_ * 2);
    gU_ = q.alloc(C * Hv_ * Dv_ * 2);
    gA2_ = q.alloc(C * Hv_ * (Dk_ + 64) * 2);
    glg_ = q.alloc(C * Hv_ * 2 * 4);
  } else {
    gdn_min_ = 0;
  }
  // Attention partials: only the rows below the matmul path (T < mm_min_ once C_ >= mm_min_) reach them, each with at
  // most max(attn_nch_, nchunk_max_) key chunks (the verify rows T <= 10: mq_nch_). Sized for those, not C * nchunk_max_.
  {
    const size_t rows = size_t(C_ >= mm_min_ ? mm_min_ - 1 : C_);
    part_rows_ = std::max(rows * size_t(std::max(attn_nch_, nchunk_max_)), size_t(10) * size_t(mq_nch_));
    part_rows_ = std::min(part_rows_, C * size_t(nchunk_max_));
    part_ = q.alloc(part_rows_ * H_ * (2 + D_) * 4);
  }
  std::fprintf(stderr, "metal model: GDN prefill %s\n", gdn_min_ ? ("chunked from " + std::to_string(gdn_min_) + " tokens").c_str() : "token loop");
  if (C_ >= mm_min_) {
    size_t maxk = 0, maxn = 0;
    for (const Layer& Ly : layers_)
      for (const Lin* l : {&Ly.qkv, &Ly.z, &Ly.out, &Ly.q, &Ly.k, &Ly.v, &Ly.o, &Ly.gate, &Ly.up, &Ly.down})
        if (l->fmt != Lin::kBf16 && l->N) {
          wdq_cap_ = std::max(wdq_cap_, size_t(l->N) * l->K);
          maxk = std::max(maxk, size_t(l->K));
          maxn = std::max(maxn, size_t(l->N));
        }
    const size_t kvp = size_t(pad64(max_ctx));
    wdq_ = q.alloc(wdq_cap_ * 2);
    if (!mm_old_) wdq2_ = q.alloc(wdq_cap_ * 2);
    xh_ = q.alloc(C * maxk * 2);
    if (xh_fuse_) xh2_ = q.alloc(C * size_t(ffn_) * 2);
    mmc_ = q.alloc(C * maxn * 4);
    qb_ = q.alloc(size_t(H_) * C * D_ * 2);
    if (!attn_flash_) S_ = q.alloc(size_t(H_) * C * kvp * 4);
    if (kv8_) {
      kdq_ = q.alloc(kvp * KV_ * D_ * 2);
      vdq_ = q.alloc(kvp * KV_ * D_ * 2);
    }
    if (!attn_flash_) P_ = q.alloc(size_t(H_) * C * kvp * 2);
  }
  // RoPE table in double: inv_freq_i = theta^(-2i/rot), pairs (i, i + rot/2)
  const int hr = rot_ / 2;
  cos_ = q.alloc(size_t(max_ctx) * hr * 4);
  sin_ = q.alloc(size_t(max_ctx) * hr * 4);
  float* cs = cos_.host<float>();
  float* sn = sin_.host<float>();
  for (int p = 0; p < max_ctx; ++p)
    for (int i = 0; i < hr; ++i) {
      const double ang = double(p) * std::pow(theta, -2.0 * i / rot_);
      cs[size_t(p) * hr + i] = float(std::cos(ang));
      sn[size_t(p) * hr + i] = float(std::sin(ang));
    }
  plan_prefetch();  // before the self-check: its forwards use the plan
  self_check();
  if (ane_mode_ && layer_major_ && !wdq_.empty()) ane_prepare();
}

void Model::mem_log(const char* when) const {
  task_vm_info_data_t vi{};
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  task_info(mach_task_self(), TASK_VM_INFO, task_info_t(&vi), &n);
  std::fprintf(stderr, "metal memory (%s): device allocated %.2f GiB, process footprint %.2f GiB; checkpoints:\n", when,
               double([q_->dev currentAllocatedSize]) / (1 << 30), double(vi.phys_footprint) / (1 << 30));
  ck_.mem_log();
  dck_.mem_log();
  shck_.mem_log();
}

void Model::self_check() {
  const int T1 = std::min(80, C_), n = T1 + 14;
  if (max_ctx_ < n || C_ < 10) return;
  std::vector<uint32_t> ids(n);
  for (int i = 0; i < n; ++i) ids[i] = uint32_t((1000 + 7919ull * i) % uint64_t(std::min(V_, 150000)));
  auto run = [&]() {
    std::vector<float> out;
    auto take = [&](int rows) { out.insert(out.end(), logits(), logits() + size_t(rows) * V_); };
    reset();
    forward(ids.data(), T1, 0, false);
    take(1);
    forward(ids.data() + T1, 9, T1, true);
    take(9);
    forward(ids.data() + T1 + 9, 4, T1 + 9, true);
    take(4);
    forward(ids.data() + T1 + 13, 1, T1 + 13, false);
    take(1);
    reset();
    forward(ids.data(), 10, 0, true);
    take(10);
    return out;
  };
  const std::vector<float> a = run(), b = run();
  reset();
  size_t bad = 0, diff = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    bad += !std::isfinite(a[i]) || !std::isfinite(b[i]);
    diff += std::memcmp(&a[i], &b[i], 4) != 0;
  }
  if (bad || diff)
    fail("start-up self-check: " + std::to_string(bad) + " non-finite and " + std::to_string(diff) + " run-to-run different logits of " +
         std::to_string(a.size()) + ": this GPU does not run these kernels right; refusing to serve");
  std::fprintf(stderr, "metal model: start-up self-check passed (%zu logits finite, identical across two runs)\n", a.size());
}

// The order of a prefill forward's weight matmuls (layer(), gdn(), attention(), then draft_materialize()), so that each
// one's weight is expanded while the matmul before it runs; a call out of this order expands its own weight.
void Model::plan_prefetch() {
  mm_next_.clear();
  if (wdq2_.empty()) return;
  std::vector<const Lin*> seq;
  auto add = [&](const Lin& l) {
    if (l.N && use_mm(l, mm_min_)) seq.push_back(&l);
  };
  for (const Layer& L : layers_) {
    if (L.attn)
      for (const Lin* l : {&L.q, &L.k, &L.v, &L.o}) add(*l);
    else
      for (const Lin* l : {&L.qkv, &L.z, &L.a, &L.b, &L.out}) add(*l);
    for (const Lin* l : {&L.gate, &L.up, &L.down}) add(*l);
  }
  for (const DraftLayer& L : dl_) {
    add(L.k);
    add(L.v);
  }
  for (size_t i = 0; i + 1 < seq.size(); ++i) mm_next_[seq[i]] = seq[i + 1];
}

void Model::to_q4(Lin& l) {
  if (l.K % 64) fail("q4: K not a multiple of 64");
  const uint32_t ng = l.N * (l.K / 64);
  View w = q_->alloc(size_t(l.N) * l.K / 2), sb = q_->alloc(size_t(ng) * 4);
  id<MTLComputeCommandEncoder> e = q_->encoder();
  if (!l.tiles) fail("q4: the FP8 source is not in tiles");
  const uint32_t gk[2] = {ng, l.K};
  [e setComputePipelineState:q_->pipe("q4_quant")];
  bind(e, {l.w, w, sb});
  [e setBytes:gk length:8 atIndex:3];
  [q_->pre(e) dispatchThreads:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  l.fmt = Lin::kQ4;
  l.tiles = false;
  l.w = w;
  l.sc = sb;  // l.scale (the per-tensor FP8 scale) stays
}

// Every NVFP4 and FP8 projection is read in 64-row plane tiles (tiles.hpp; adapted from Splash 63603d4, Apache-2.0,
// third_party/splash/LICENSE; changed: the layout only, packed on the host), the only copy in memory. The tiles live
// in a file packed once on the first load into the user's cache directory, then mapped and wrapped no-copy like the
// checkpoint itself: they stay file-backed, out of the process footprint and dropped and re-read under memory
// pressure (an in-memory copy instead took the 27B FP8 serve from 19 to 36 GB footprint on an M5 Pro). The file is
// keyed by the checkpoint's paths, sizes and times and the tensors' shapes; without room for it the tiles are packed
// into memory (same layout, a warning says so).
void Model::tile(Checkpoint& ck, const std::vector<Lin*>& all) {
  std::vector<Lin*> ls;
  for (Lin* l : all)
    if ((l->fmt == Lin::kNvfp4 || l->fmt == Lin::kFp8) && l->N && !l->tiles) ls.push_back(l);
  if (ls.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  const size_t page = size_t(getpagesize());
  auto up = [&](size_t b) { return (b + page - 1) / page * page; };
  // line 2 names the checkpoint's files alone: a tile file with the same line 2 and another key is stale (the
  // checkpoint changed in place) and goes when this one is written
  const std::string ident = ck.identity();
  std::string files = "files";
  for (size_t a = 0, b; (b = ident.find('\n', a)) != std::string::npos; a = b + 1) {
    const std::string ln = ident.substr(a, b - a);
    files += " " + ln.substr(0, ln.rfind(' ', ln.rfind(' ') - 1));
  }
  std::string key = "ragon metal plane tiles 1\n" + files + "\n" + ident;
  for (Lin* l : ls) {
    if (l->ldw || l->K % (l->fmt == Lin::kFp8 ? 64 : 32)) fail("tiles: K not a whole number of groups");
    key += std::to_string(int(l->fmt)) + " " + std::to_string(l->N) + " " + std::to_string(l->K) + "\n";
  }
  std::vector<size_t> woff(ls.size()), soff(ls.size());
  size_t total = up(16 + key.size());
  for (size_t i = 0; i < ls.size(); ++i) {
    const Lin& l = *ls[i];
    const bool fp8 = l.fmt == Lin::kFp8;
    woff[i] = total;
    total += up(fp8 ? tiles::fp8_bytes(l.N, l.K) : tiles::fp4_bytes(l.N, l.K));
    soff[i] = total;
    if (!fp8) total += up(tiles::fp4_scale_bytes(l.N, l.K));
  }
  uint64_t h = 1469598103934665603ull;  // FNV-1a of the key: the file name; the key itself is checked in the header
  for (unsigned char c : key) h = (h ^ c) * 1099511628211ull;
  char hx[17];
  std::snprintf(hx, sizeof hx, "%016llx", (unsigned long long)h);
  NSString* dir = [NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject
      stringByAppendingPathComponent:@"ragon"];
  [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
  const std::string path = std::string([dir UTF8String]) + "/tiles-" + hx + ".bin";
  auto header_ok = [&](const uint8_t* b) {
    uint64_t n;
    std::memcpy(&n, b + 8, 8);
    return std::memcmp(b, "RGTILES1", 8) == 0 && n == key.size() && std::memcmp(b + 16, key.data(), n) == 0;
  };
  auto pack = [&](uint8_t* base) {  // every tile of every Lin, spread over the CPU cores
    std::vector<std::pair<uint32_t, uint32_t>> jobs;
    for (size_t i = 0; i < ls.size(); ++i)
      for (size_t t = 0; t < tiles::rows64(ls[i]->N) / 64; ++t) jobs.emplace_back(uint32_t(i), uint32_t(t));
    dispatch_apply(jobs.size(), DISPATCH_APPLY_AUTO, ^(size_t j) {
      const Lin& l = *ls[jobs[j].first];
      if (l.fmt == Lin::kFp8)
        tiles::pack_fp8_tile(l.src_w, l.N, l.K, jobs[j].second, base + woff[jobs[j].first]);
      else
        tiles::pack_fp4_tile(l.src_w, l.src_sc, l.N, l.K, jobs[j].second,
                             base + woff[jobs[j].first], base + soff[jobs[j].first]);
    });
  };
  const uint8_t* map = nullptr;
  const char* how = "mapped";
  if (int fd = ::open(path.c_str(), O_RDONLY); fd >= 0) {
    struct stat st;
    if (fstat(fd, &st) == 0 && size_t(st.st_size) == total) {
      void* p = mmap(nullptr, total, PROT_READ, MAP_SHARED, fd, 0);
      if (p != MAP_FAILED && header_ok(static_cast<const uint8_t*>(p))) map = static_cast<const uint8_t*>(p);
      else if (p != MAP_FAILED) munmap(p, total);
    }
    ::close(fd);
  }
  if (!map) {  // pack into a new file beside it, then rename: a crash or a second loader never sees half a file
    for (NSString* f in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil]) {
      const std::string old = std::string([dir UTF8String]) + "/" + [f UTF8String];
      if (![f hasPrefix:@"tiles-"]) continue;
      if (NSRange r = [f rangeOfString:@".bin.tmp"]; r.location != NSNotFound) {  // a loader killed while packing
        const int pid = int([[f substringFromIndex:r.location + r.length] intValue]);
        if (pid > 0 && kill(pid, 0) != 0 && errno == ESRCH) ::unlink(old.c_str());
        continue;
      }
      if (![f hasSuffix:@".bin"] || old == path) continue;
      char hb[4096] = {};
      const int ofd = ::open(old.c_str(), O_RDONLY);
      if (ofd < 0) continue;
      const ssize_t got = ::read(ofd, hb, sizeof hb - 1);
      ::close(ofd);
      const char* l2 = got > 16 ? std::strchr(hb + 16, '\n') : nullptr;
      if (l2 && std::strncmp(l2 + 1, (files + "\n").c_str(), files.size() + 1) == 0) ::unlink(old.c_str());
    }
    struct statvfs vs;
    const bool room = statvfs([dir UTF8String], &vs) == 0 && uint64_t(vs.f_bavail) * vs.f_frsize > total + (size_t(2) << 30);
    const std::string tmp = path + ".tmp" + std::to_string(getpid());
    int fd = room ? ::open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644) : -1;
    if (fd >= 0 && ftruncate(fd, off_t(total)) == 0) {
      void* p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (p != MAP_FAILED) {
        uint8_t* b = static_cast<uint8_t*>(p);
        const uint64_t n = key.size();
        std::memcpy(b, "RGTILES1", 8);
        std::memcpy(b + 8, &n, 8);
        std::memcpy(b + 16, key.data(), n);
        pack(b);
        const bool ok = msync(p, total, MS_SYNC) == 0;
        munmap(p, total);
        if (ok && ::rename(tmp.c_str(), path.c_str()) == 0) {
          void* r = mmap(nullptr, total, PROT_READ, MAP_SHARED, fd, 0);
          if (r != MAP_FAILED) map = static_cast<const uint8_t*>(r);
        }
      }
    }
    if (fd >= 0) ::close(fd);
    if (!map) ::unlink(tmp.c_str());
    how = "packed into the cache";
  }
  if (!map) {  // no room or no cache directory: the same tiles in memory
    std::fprintf(stderr, "metal model: WARNING: cannot write the weight tiles to %s (%.1f GiB): packed in memory, the "
                 "process footprint grows by that much\n", path.c_str(), double(total) / (1 << 30));
    View v = q_->alloc(total);
    pack(v.host<uint8_t>());
    for (size_t i = 0; i < ls.size(); ++i) {
      ls[i]->w = v.at(woff[i]);
      if (ls[i]->fmt == Lin::kNvfp4) ls[i]->sc = v.at(soff[i]);
      ls[i]->tiles = true;
      ls[i]->src_w = ls[i]->src_sc = nullptr;
    }
    return;
  }
  auto wrap = [&](size_t off, size_t len) {
    id<MTLBuffer> b = [q_->dev newBufferWithBytesNoCopy:(void*)(map + off) length:up(len) options:kWeightOpts
                                            deallocator:nil];
    if (!b) fail("tiles: cannot wrap " + path);
    return View{b, 0};
  };
  for (size_t i = 0; i < ls.size(); ++i) {
    Lin& l = *ls[i];
    const bool fp8 = l.fmt == Lin::kFp8;
    l.w = wrap(woff[i], fp8 ? tiles::fp8_bytes(l.N, l.K) : tiles::fp4_bytes(l.N, l.K));
    if (!fp8) l.sc = wrap(soff[i], tiles::fp4_scale_bytes(l.N, l.K));
    l.tiles = true;
    l.src_w = l.src_sc = nullptr;
  }
  std::fprintf(stderr, "metal model: weight tiles %s (%.2f GiB, %zu tensors, %.1f s): %s\n", how,
               double(total) / (1 << 30), ls.size(),
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), path.c_str());
}

void Model::reset() {
  q_->sync();  // a commit still running may write the states the host clears here
  for (Layer& L : layers_) {
    if (L.attn) continue;
    std::memset(L.conv_state.host<uint8_t>(), 0, [L.conv_state.buf length]);
    std::memset(L.S.host<uint8_t>(), 0, [L.S.buf length]);
  }
}

struct MmArgs {
  uint32_t M, N, K, lda, ldb, ldc, sa, sb, sc, bdiv;
};

bool Model::use_mm(const Lin& l, int T) const {
  return T >= mm_min_ && (prefill_tail_ || T > kMmtRows) && !wdq_.empty() && l.fmt != Lin::kBf16 && l.N % 64 == 0 && l.K % 64 == 0 &&
         size_t(l.N) * l.K <= wdq_cap_;
}

id<MTLComputeCommandEncoder> Model::pm_sync(id<MTLComputeCommandEncoder> e, int k) {
  if (prof_ < 2) return e;
  pm[k] += q_->sync();
  return q_->encoder();
}

void Model::dequant(id<MTLComputeCommandEncoder> e, const Lin& l, View out) {
  if (l.fmt == Lin::kNvfp4 || l.fmt == Lin::kQ4) {
    const uint32_t n32 = l.N * (l.K / 32), nk[2] = {n32, l.K};
    if (l.fmt == Lin::kNvfp4 && !l.tiles) fail("dequant: NVFP4 weights not in tiles");
    [e setComputePipelineState:q_->pipe(l.fmt == Lin::kQ4 ? "dq_q4" : "dq_nvfp4")];
    bind(e, {l.w, l.sc, out});
    if (l.fmt == Lin::kQ4) [e setBytes:&n32 length:4 atIndex:3];
    else [e setBytes:nk length:8 atIndex:3];
    [q_->pre(e) dispatchThreads:MTLSizeMake(n32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    const uint32_t nk[2] = {l.N * (l.K / 16), l.K};
    if (!l.tiles) fail("dequant: FP8 weights not in tiles");
    [e setComputePipelineState:q_->pipe("dq_fp8")];
    bind(e, {l.w, out});
    [e setBytes:nk length:8 atIndex:2];
    [q_->pre(e) dispatchThreads:MTLSizeMake(nk[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

void Model::gemv(const Lin& l, View x, View y, int T, int ldx, int ldy, bool add, int mode, bool reuse_x,
                 View xa, bool group) {
  id<MTLComputeCommandEncoder> e = q_->encoder();
  const bool fresh = xh_fresh_;
  xh_fresh_ = false;
  if (use_mm(l, T)) {
    const uint32_t Mp = uint32_t(pad64(T));
    e = pm_sync(e, 5);
    int slot = 0;  // the half weight: wlay_ (layer-major), else wdq_ (slot 0) or wdq2_ (slot 1)
    if (!l.dq_ready && pf_lin_ == &l) slot = pf_slot_;  // expanded beside the matmul before this one
    else if (!l.dq_ready) dequant(e, l, wdq_);
    pf_lin_ = nullptr;
    const View wd = l.dq_ready ? wlay_.at(l.dq_off) : slot ? wdq2_ : wdq_;
    e = pm_sync(e, 0);
    const bool have_x = !xa.empty() || ((reuse_x || fresh) && !mm_old_ && xh_buf_ == (__bridge const void*)x.buf &&
                                         xh_off_ == x.off && xh_k_ == l.K && xh_t_ == uint32_t(T) &&
                                         xh_ld_ == uint32_t(ldx));
    if (!have_x) {
      const uint32_t xa[4] = {l.K, uint32_t(T), uint32_t(ldx), 0};
      [e setComputePipelineState:q_->pipe("x_half")];
      bind(e, {x, xh_});
      [e setBytes:xa length:16 atIndex:2];
      [q_->pre(e) dispatchThreads:MTLSizeMake(l.K, Mp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      xh_buf_ = (__bridge const void*)x.buf;
      xh_off_ = x.off;
      xh_k_ = l.K;
      xh_t_ = uint32_t(T);
      xh_ld_ = uint32_t(ldx);
      e = pm_sync(e, 1);
    }
    if (!mm_old_) {
      // one pass: 64x128 tiles (64x64 when N is not a multiple of 128) with the scale, add and row clip fused in
      const bool wide = l.N % 128 == 0;
      const uint32_t md = mode >= 2 ? uint32_t(mode) : add ? 1u : 0u;
      struct { uint32_t M, N, K, T, ldy, mode; float scale; uint32_t ldw; } ea = {Mp, l.N, l.K, uint32_t(T), uint32_t(ldy), md, l.scale, l.ldw ? l.ldw : l.K};
      [e setComputePipelineState:q_->pipe(wide ? "mm_ep_64x128" : "mm_ep_64x64")];
      bind(e, {xa.empty() ? xh_ : xa, wd, y});
      [e setBytes:&ea length:sizeof(ea) atIndex:3];
      [e setBuffer:(mode == 3 ? xh2_ : y).buf offset:(mode == 3 ? xh2_ : y).off atIndex:4];
      [q_->pre(e) dispatchThreadgroups:MTLSizeMake(l.N / (wide ? 128 : 64), Mp / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      if (q_->strict && q_->conc_enc_ && !wdq2_.empty() && !l.dq_ready) {
        // No barrier: mm_next_'s weight is expanded into slot ^ 1 while this matmul runs (the expansion costs about
        // 7 % of the matmul it feeds on an M5 Max). Slot ^ 1 is free to overwrite: the matmul that last used it
        // completed before this one began.
        const auto nx = mm_next_.find(&l);
        if (nx != mm_next_.end()) {
          q_->overlap_now();
          dequant(e, *nx->second, slot ? wdq_ : wdq2_);
          pf_lin_ = nx->second;
          pf_slot_ = slot ^ 1;
        }
      }
      e = pm_sync(e, 2);
      return;
    }
    MmArgs m{Mp, l.N, l.K, l.K, l.K, l.N, 0, 0, 0, 1};
    [e setComputePipelineState:q_->pipe("mm_nt_h")];
    bind(e, {xh_, wd, mmc_});
    bind_args(e, 3, m);
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake(l.N / 64, Mp / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    e = pm_sync(e, 2);
    const uint32_t sa[4] = {l.N, uint32_t(T), uint32_t(ldy), add ? 1u : 0u};
    const float f[2] = {l.scale, 0};
    [e setComputePipelineState:q_->pipe("mm_store")];
    bind(e, {mmc_, y});
    [e setBytes:sa length:16 atIndex:2];
    [e setBytes:f length:8 atIndex:3];
    [q_->pre(e) dispatchThreads:MTLSizeMake(l.N, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    e = pm_sync(e, 3);
    return;
  }
  if ((l.fmt == Lin::kNvfp4 || l.fmt == Lin::kFp8) && (!l.tiles || l.ldw))
    fail("gemv: NVFP4/FP8 weights must be whole tensors in tiles (a slice reads its half copy)");
  const bool lane_batch = !lanes_.empty() || draft_lane_rows_ != 0;
  // Lane batches route FP8 through the same shared-decode GEMV (its x layout is NVFP4's): verify 144 -> ~120 ms a
  // four-lane round on the M5 Pro if FP8 gains what Q4 did; solo FP8 rows keep mmt, so only batched output changes.
  const bool packed_tc = lane_batch && (l.fmt == Lin::kNvfp4 || l.fmt == Lin::kQ4 || l.fmt == Lin::kFp8) &&
                         l.K % 64 == 0 && size_t(l.K) * 64 <= xt_cap_ && T <= 32;
  if (!prefill_tail_ && !packed_tc && ((T > 8 && (!verify_ || !lanes_.empty() || T > 16) && T <= kMmtRows && l.fmt != Lin::kBf16) || (T >= 2 && T <= 8 && l.fmt == Lin::kFp8)) &&
      l.N % 64 == 0 && l.K % 64 == 0 && size_t(l.K) * 2 * kMmtRows <= xp8_cap_) {
    // 9..128 rows (several sessions' verify rows, a short prompt or a new turn) and FP8 verify rows: x as half [MR][K]
    // (MR 16, 32, 64 or 128, rows >= T zero), then mmt on the tensor units, the weights decoded once for all rows, K
    // split mmt_split ways up to 64 rows (128 rows fill the GPU unsplit: 1.5 vs 1.6 ms split 2 on the M5 Pro)
    const uint32_t MR = T <= 16 ? 16 : T <= 32 ? 32 : T <= 64 ? 64 : 128, S = MR > 64 ? 1 : mmt_split(l.N, l.K);
    const bool have = xp8_buf_ == (__bridge const void*)x.buf && xp8_off_ == x.off && xp8_k_ == l.K &&
                      xp8_t_ == uint32_t(T) + 1000u * MR && xp8_ld_ == uint32_t(ldx) && reuse_x;
    if (!have) {
      const uint32_t xa4[4] = {l.K, uint32_t(T), uint32_t(ldx), 0};
      [e setComputePipelineState:q_->pipe("x_half")];
      bind(e, {x, xp8_});
      [e setBytes:xa4 length:16 atIndex:2];
      [q_->pre(e) dispatchThreads:MTLSizeMake(l.K, MR, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      xp8_buf_ = (__bridge const void*)x.buf;
      xp8_off_ = x.off;
      xp8_k_ = l.K;
      xp8_t_ = uint32_t(T) + 1000u * MR;  // this layout, not x_pack8's
      xp8_ld_ = uint32_t(ldx);
    }
    GemvArgs a{l.N, l.K, uint32_t(ldx), S == 1 ? uint32_t(ldy) : l.N, uint32_t(T), S == 1 ? l.scale : 1.0f,
               S == 1 && add ? 1u : 0u, eps_, 0};
    const char* fmt = l.fmt == Lin::kQ4 ? "q4" : l.fmt == Lin::kFp8 ? "fp8" : "nvfp4";
    [e setComputePipelineState:q_->pipe(("mmt" + std::to_string(MR) + "_" + fmt).c_str())];
    const View part = mmp_.at((mmp_turn_++ & 1u) * kMmpSlot);
    bind(e, {xp8_, l.w, l.fmt == Lin::kFp8 ? l.w : l.sc, S == 1 ? y : part});
    bind_args(e, 4, a);
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake(l.N / 64, S, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (S > 1) {
      const uint32_t sa[4] = {l.N, uint32_t(T), uint32_t(ldy), S};
      const float f[2] = {l.scale, add ? 1.0f : 0.0f};
      [e setComputePipelineState:q_->pipe("mmt_sum")];
      bind(e, {part, y});
      [e setBytes:sa length:16 atIndex:2];
      [e setBytes:f length:8 atIndex:3];
      [q_->pre(e) dispatchThreads:MTLSizeMake(l.N, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return;
  }
  const bool tc = packed_tc || ((l.fmt == Lin::kNvfp4 || l.fmt == Lin::kQ4) && l.K % 64 == 0 &&
                                 size_t(l.K) * 32 <= xt_cap_);
  if (tc && T > 16 && !packed_tc) {
    // Pack each group after the previous dispatch has finished reading the shared buffer.
    for (int r = 0; r < T; r += 16) {
      q_->overlap_ = false;
      gemv(l, x.at(size_t(r) * ldx * 4), y.at(size_t(r) * ldy * 4), std::min(16, T - r), ldx, ldy, add, 0, false, View{}, true);
    }
    return;
  }
  if (tc && (T >= 2 || group)) {
    // the verify rows: x as 16 half rows with k permuted, then the matrix-unit GEMV (gemv_tc in kernels.metal)
    const int padded = T > 16 ? 32 : 16;
    const bool have = xt_buf_ == (__bridge const void*)x.buf && xt_off_ == x.off && xt_k_ == l.K &&
                      xt_t_ == uint32_t(T) && xt_ld_ == uint32_t(ldx) && xt_fmt_ == uint32_t(l.fmt) && reuse_x;
    if (!have) {
      const uint32_t pa[4] = {l.K, uint32_t(T), uint32_t(ldx), 0};
      [e setComputePipelineState:q_->pipe(l.fmt == Lin::kQ4 ? "x_half_t_q4" : "x_half_t_nvfp4")];
      bind(e, {x, xt_});
      [e setBytes:pa length:16 atIndex:2];
      [q_->pre(e) dispatchThreads:MTLSizeMake(l.K, padded, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      xt_buf_ = (__bridge const void*)x.buf;
      xt_off_ = x.off;
      xt_k_ = l.K;
      xt_t_ = uint32_t(T);
      xt_ld_ = uint32_t(ldx);
      xt_fmt_ = uint32_t(l.fmt);
    }
    GemvArgs a{l.N, l.K, uint32_t(ldx), uint32_t(ldy), uint32_t(T), l.scale, add ? 1u : 0u, eps_, 0};
    const char* f = l.fmt == Lin::kQ4 ? "q4" : l.fmt == Lin::kFp8 ? "fp8" : "nvfp4";
    // NVFP4/FP8 tiles: 17..32 rows (lane batches) 32 columns a simdgroup on Apple 9/10 (gemv_tpmc32: 0.68-0.81x the
    // 16-column kernel's time at 32 rows on an M5 Pro), 16 columns on an M2 (the 32-column kernel takes 1.09-1.23x
    // there); up to 16 rows (one stream's verify) 16 columns (gemv_tc: 0.83x the 32-column time at 8 rows on an M2
    // Ultra). Every choice gives the same bits. Q4: gemv_tc / gemv_tc32
    const bool wide = l.fmt != Lin::kQ4 && T > 16 && flash_lay_ == 0;
    const std::string kn = std::string(wide ? "gemv_tpmc32_" : T > 16 ? "gemv_tc32_" : "gemv_tc_") + f;
    const uint32_t C = wide ? 32 : 16;
    [e setComputePipelineState:q_->pipe(kn.c_str())];
    bind(e, {xt_, l.w, l.fmt == Lin::kFp8 ? l.w : l.sc, y});
    bind_args(e, 4, a);
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake((l.N + C - 1) / C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return;
  }
  const char* k = l.fmt == Lin::kNvfp4 ? "gemv_nvfp4"
                  : l.fmt == Lin::kQ4  ? "gemv_q4"
                  : l.fmt == Lin::kFp8 ? "gemv_fp8"
                                       : "gemv_bf16";
  if (prof_ == 4) e = pm_sync(e, 5);  // decode split: the GEMV passes apart from the rest
  // decode: a GEMV of the normed row reads fxw_ and folds the norm in; a residual add writes the next fxw_ (see fold_in_)
  const bool fin = fold_in_ && T == 1 && x.buf == xn_.buf && x.off == xn_.off;
  if (fin && l.N % 8) fail("gemv: the norm fold needs N a multiple of 8 (RAGON_METAL_NORM_FOLD=0)");
  const bool fout = !fold_out_.empty() && T == 1 && add && y.buf == h_.buf && y.off == h_.off && l.N % 8 == 0;
  if (fin) x = fxw_;
  [e setComputePipelineState:q_->pipe(k, T == 1 ? 1 : 8, (fin ? 1u : 0u) | (fout ? 2u : 0u))];
  if (fin) [e setBuffer:fpart_.buf offset:fpart_.off atIndex:6];
  if (fout) {
    [e setBuffer:fold_out_.buf offset:fold_out_.off atIndex:7];
    [e setBuffer:fxw_.buf offset:fxw_.off atIndex:8];
    [e setBuffer:fpart_.buf offset:fpart_.off atIndex:9];
  }
  GemvArgs a{l.N, l.K, uint32_t(ldx), uint32_t(ldy), uint32_t(T), l.scale, add ? 1u : 0u, eps_, uint32_t(l.K / 8)};
  if (l.fmt == Lin::kNvfp4 || l.fmt == Lin::kQ4) {
    bind(e, {x, l.w, l.sc, y});
    bind_args(e, 4, a);
  } else {
    bind(e, {x, l.w, y});
    bind_args(e, 3, a);
  }
  // one dispatch: threadgroup (x, y) takes output rows 8x.. and activation rows 8y..
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake((l.N + 7) / 8, (T + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  if (prof_ == 4) pm_sync(e, 2);
}

struct NormArgs {
  uint32_t n, rpt, ldt, ldh, ldo_t, ldo_h;
  float eps;
  uint32_t mode;
  float scale;
  uint32_t half_out, tvalid;
};

void Model::norm(View x, View w, View z, View out, int rows, int n, int rpt, int ldt, int ldh, int ldo_t,
                 int ldo_h, int mode, float scale, const Lin* next, int T) {
  const bool ho = xh_fuse_ && next && T > 0 && mm_fused(*next, T) && int(next->K) == ldo_t && rows == T * rpt &&
                  ldo_t == n * rpt && (rpt == 1 || ldo_h == n);
  if (ho) rows = pad64(T) * rpt;  // the pad rows zero xh_ as x_half does
  id<MTLComputeCommandEncoder> e = q_->encoder();
  [e setComputePipelineState:q_->pipe("rmsnorm_rows")];
  NormArgs a{uint32_t(n),  uint32_t(rpt), uint32_t(ldt), uint32_t(ldh), uint32_t(ldo_t), uint32_t(ldo_h), eps_,
             uint32_t(mode), scale, ho ? 1u : 0u, uint32_t(T)};
  bind(e, {x, w.empty() ? x : w, z.empty() ? x : z, out});
  bind_args(e, 4, a);
  const View oh = xh_.empty() ? out : xh_;  // xh_ exists only with the prefill matmul
  [e setBuffer:oh.buf offset:oh.off atIndex:5];
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  if (ho) {
    xh_buf_ = (__bridge const void*)out.buf;
    xh_off_ = out.off;
    xh_k_ = next->K;
    xh_t_ = uint32_t(T);
    xh_ld_ = uint32_t(ldo_t);
    xh_fresh_ = true;
  }
}

struct GdnChunkArgs {
  uint32_t T, Hk, Hv, ldc;
};

namespace {
size_t conv_bytes(const Layer& L) { return size_t(3) * L.qkv.N * 4; }
}  // namespace

void Model::gdn(Layer& L, int T, const Dump& dump, const std::string& tag) {
  const int cw = int(L.qkv.N), vw = Hv_ * Dv_;
  gemv(L.qkv, xn_, qkv_, T, hidden_, cw, false);
  q_->overlap();  // z, a and b read xn_ like qkv
  gemv(L.z, xn_, zb_, T, hidden_, vw, false, 0, true);
  q_->overlap();
  gemv(L.a, xn_, ab_, T, hidden_, Hv_, false, 0, true);
  q_->overlap();
  gemv(L.b, xn_, bb_, T, hidden_, Hv_, false, 0, true);
  if (dump) {
    q_->sync();
    dump(tag + "qkv", qkv_, {T, cw});
  }
  const size_t li = size_t(&L - layers_.data());
  if (verify_) copy_rows(qkv_, vpre_[li], T, cw, cw, cw);  // the conv input, for the commit's replay
  id<MTLComputeCommandEncoder> e = q_->encoder();
  const bool chunked = !verify_ && gdn_min_ && T >= gdn_min_;  // the chunked path runs its own conv (half output)
  // snap_within: the conv and the recurrence run rows [0, cut) and [cut, T) apart, the state copied in between
  // (both walk the rows in order, so the split leaves every value as it was)
  const int cut = chunked ? 0 : cut_;
  View snap;
  if (cut) snap = snap_buf(cut_k_).gdn.at(snap_gdn_off(li));
  if (!chunked && lanes_.empty()) {
    for (int r0 = 0; r0 < T;) {
      const int n = r0 == 0 && cut ? cut : T - r0;
      e = q_->encoder();
      [e setComputePipelineState:q_->pipe(tree_on_ ? "gdn_conv_tree" : "gdn_conv")];
      bind(e, {qkv_.at(size_t(r0) * cw * 4), L.conv_state, L.conv_w});
      uint32_t ca[4] = {uint32_t(cw), uint32_t(n), verify_ ? 1u : 0u, 0};
      [e setBytes:ca length:16 atIndex:3];
      if (tree_on_) {  // the taps along each row's ancestors, from the rows saved before the conv
        [e setBuffer:vpre_[li].buf offset:vpre_[li].off atIndex:4];
        [e setBuffer:tree_.buf offset:tree_.off atIndex:5];
      }
      [q_->pre(e) dispatchThreads:MTLSizeMake(cw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      r0 += n;
      if (r0 < T) q_->copy(L.conv_state, snap, conv_bytes(L));
    }
    e = q_->encoder();
  } else if (!chunked) {  // each lane's rows through its own slot's conv state (disjoint rows: no barriers between)
    [e setComputePipelineState:q_->pipe("gdn_conv")];
    for (size_t k = 0; k < lanes_.size(); ++k) {
      const LaneRun& r = lanes_[k];
      bind(e, {qkv_.at(size_t(r.r0) * cw * 4), slots_[size_t(r.slot)].conv[li], L.conv_w});
      uint32_t ca[4] = {uint32_t(cw), uint32_t(r.T), 1u, 0};
      [e setBytes:ca length:16 atIndex:3];
      if (k) q_->overlap();
      [q_->pre(e) dispatchThreads:MTLSizeMake(cw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }
  if (!chunked) q_->overlap();  // the gates do not touch the conv's buffers
  [e setComputePipelineState:q_->pipe("gdn_gates")];
  bind(e, {ab_, bb_, L.A_log, L.dt_bias});
  uint32_t ga[2] = {uint32_t(Hv_), uint32_t(T)};
  [e setBytes:ga length:8 atIndex:4];
  [q_->pre(e) dispatchThreads:MTLSizeMake(Hv_ * T, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  if (verify_) {
    copy_rows(ab_, vg_[li], T, Hv_, Hv_, Hv_);
    q_->overlap();
    copy_rows(bb_, vbeta_[li], T, Hv_, Hv_, Hv_);
    e = q_->encoder();
  }
  if (dump) {
    q_->sync();
    if (!chunked) dump(tag + "conv", qkv_, {T, cw});
    dump(tag + "g", ab_, {T, Hv_});
    dump(tag + "beta", bb_, {T, Hv_});
    e = q_->encoder();
  }
  if (prof_) {
    prof[1] += q_->sync();
    e = q_->encoder();
  }
  if (chunked) {
    // chunked recurrence: the conv in token blocks to raw half q/k/v, every (sub-chunk, head) in parallel, then the
    // sub-chunks in order per head
    const uint32_t nc = uint32_t((T + 63) / 64);
    GdnChunkArgs ga2{uint32_t(T), uint32_t(Hk_), uint32_t(Hv_), uint32_t(cw)};
    [e setComputePipelineState:q_->pipe("gdn_conv_h")];
    bind(e, {qkv_, L.conv_state, L.conv_w, gq_, gk_, gv_});
    bind_args(e, 6, ga2);
    [q_->pre(e) dispatchThreads:MTLSizeMake(cw, nc, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (nc > 1) {
      [e setComputePipelineState:q_->pipe("gdn_conv_state")];
      bind(e, {qkv_, L.conv_state});
      bind_args(e, 2, ga2);
      [q_->pre(e) dispatchThreads:MTLSizeMake(cw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (prof_ >= 3) {
      gtp_[0] += q_->sync();
      e = q_->encoder();
    }
    [e setComputePipelineState:q_->pipe("gdn_chunk_prep")];
    bind(e, {gq_, gk_, gv_, ab_, bb_, gW_, gU_, gA2_, glg_});
    bind_args(e, 9, ga2);
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake(nc, Hv_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (prof_ >= 3) {
      gtp_[1] += q_->sync();
      e = q_->encoder();
    }
    [e setComputePipelineState:q_->pipe("gdn_chunk_seq")];
    bind(e, {gk_, gW_, gU_, gA2_, glg_, L.S, core_});
    bind_args(e, 7, ga2);
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake(Dv_ / 32, Hv_, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (prof_ >= 3) {
      gtp_[2] += q_->sync();
      if (++gtn_ % 48 == 0) std::fprintf(stderr, "gdn chunk s: conv %.3f prep %.3f seq %.3f\n", gtp_[0], gtp_[1], gtp_[2]);
    }
  } else if (lanes_.empty()) {
    for (int r0 = 0; r0 < T;) {
      const int n = r0 == 0 && cut ? cut : T - r0;
      const bool four = !verify_ && n >= 16;  // prefill: four state rows a simdgroup
      e = q_->encoder();
      [e setComputePipelineState:q_->pipe(tree_on_ ? "gdn_recurrent_tree" : four ? "gdn_recurrent4" : "gdn_recurrent")];
      bind(e, {qkv_.at(size_t(r0) * cw * 4), ab_.at(size_t(r0) * Hv_ * 4), bb_.at(size_t(r0) * Hv_ * 4), L.S,
               core_.at(size_t(r0) * vw * 4)});
      GdnArgs g{uint32_t(n), uint32_t(Hk_), uint32_t(Hv_), uint32_t(Dk_), uint32_t(Dv_), uint32_t(cw), verify_ ? 1u : 0u};
      bind_args(e, 5, g);
      if (tree_on_) [e setBuffer:tree_.buf offset:tree_.off atIndex:6];
      [q_->pre(e) dispatchThreadgroups:MTLSizeMake(Hv_ * Dv_ / (four ? 32 : 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      r0 += n;
      if (r0 < T) q_->copy(L.S, snap.at(conv_bytes(L)), size_t(Hv_) * Dv_ * Dk_ * 4);
    }
  } else {  // each lane's rows on its own slot's recurrent state (verify: the state is not written)
    for (size_t k = 0; k < lanes_.size(); ++k) {
      const LaneRun& r = lanes_[k];
      const size_t r0 = size_t(r.r0);
      const bool four = r.T >= 16;
      [e setComputePipelineState:q_->pipe(four ? "gdn_recurrent4" : "gdn_recurrent")];
      bind(e, {qkv_.at(r0 * cw * 4), ab_.at(r0 * Hv_ * 4), bb_.at(r0 * Hv_ * 4), slots_[size_t(r.slot)].S[li],
               core_.at(r0 * vw * 4)});
      GdnArgs g{uint32_t(r.T), uint32_t(Hk_), uint32_t(Hv_), uint32_t(Dk_), uint32_t(Dv_), uint32_t(cw), 1u};
      bind_args(e, 5, g);
      if (k) q_->overlap();
      [q_->pre(e) dispatchThreadgroups:MTLSizeMake(Hv_ * Dv_ / (four ? 32 : 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }
  if (prof_) {
    const double tr = q_->sync();
    prof[1] += tr;
    prof[4] += tr;
  }
  if (dump) {
    q_->sync();
    dump(tag + "core", core_, {T, vw});
    dump(tag + "state", L.S, {Hv_, Dv_, Dk_});
  }
  // gated norm: rms over Dv with weight, times silu(z)
  norm(core_, L.gnorm, zb_, gated_, T * Hv_, Dv_, Hv_, vw, Dv_, vw, Dv_, 1, 1.0f, &L.out, T);
  gemv(L.out, gated_, h_, T, vw, hidden_, true);
}


void Model::attention(Layer& L, int T, int pos0, const Dump& dump, const std::string& tag) {
  const int qw = H_ * 2 * D_, kw = KV_ * D_;
  gemv(L.q, xn_, qg_, T, hidden_, qw, false);
  q_->overlap();  // k and v read xn_ like q
  gemv(L.k, xn_, kb_, T, hidden_, kw, false, 0, true);
  q_->overlap();
  gemv(L.v, xn_, vb_, T, hidden_, kw, false, 0, true);
  norm(qg_, L.q_norm, View{}, qg_, T * H_, D_, H_, qw, 2 * D_, qw, 2 * D_, 0);
  q_->overlap();  // k's norm is independent of q's
  norm(kb_, L.k_norm, View{}, kb_, T * KV_, D_, KV_, kw, D_, kw, D_, 0);
  if (lanes_.empty()) {
    attn_core(L, T, pos0, dump, tag);
  } else {  // each lane's rows on its own slot's KV cache at its own positions (part_ and qb_ are shared: in order)
    const View qg = qg_, kb = kb_, vb = vb_, ob = ob_;
    const size_t li = size_t(&L - layers_.data());
    for (const LaneRun& r : lanes_) {
      const size_t r0 = size_t(r.r0);
      qg_ = qg.at(r0 * qw * 4), kb_ = kb.at(r0 * kw * 4), vb_ = vb.at(r0 * kw * 4), ob_ = ob.at(r0 * H_ * D_ * 4);
      const Slot& S = slots_[size_t(r.slot)];
      L.kc = S.kc[li], L.vc = S.vc[li];
      if (kv8_) L.ks = S.ks[li], L.vs = S.vs[li];
      attn_core(L, r.T, r.pos, nullptr, tag);
    }
    qg_ = qg, kb_ = kb, vb_ = vb, ob_ = ob;
    const Slot& S = slots_[size_t(cur_)];
    L.kc = S.kc[li], L.vc = S.vc[li];
    if (kv8_) L.ks = S.ks[li], L.vs = S.vs[li];
  }
  id<MTLComputeCommandEncoder> e = q_->encoder();
  [e setComputePipelineState:q_->pipe("sigmoid_gate")];
  uint32_t hd[4] = {uint32_t(H_), uint32_t(D_), 0, 0};
  bind(e, {ob_, qg_});
  [e setBytes:hd length:16 atIndex:2];
  [q_->pre(e) dispatchThreads:MTLSizeMake(H_ * D_, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  gemv(L.o, ob_, h_, T, H_ * D_, hidden_, true);
}

// attention()'s middle over T rows at pos0: rope, the KV write, attention into ob_ (the members' current views).
void Model::attn_core(Layer& L, int T, int pos0, const Dump& dump, const std::string& tag) {
  const int qw = H_ * 2 * D_, kw = KV_ * D_;
  id<MTLComputeCommandEncoder> e = q_->encoder();
  [e setComputePipelineState:q_->pipe(tree_on_ ? "rope_rows_tree" : "rope_rows")];
  RopeArgs rq{uint32_t(H_), uint32_t(qw), uint32_t(2 * D_), uint32_t(rot_ / 2), uint32_t(pos0)};
  bind(e, {qg_, cos_, sin_});
  bind_args(e, 3, rq);
  [e setBuffer:tree_.buf offset:tree_.off atIndex:4];
  [q_->pre(e) dispatchThreads:MTLSizeMake(rot_ / 2, T * H_, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
  RopeArgs rk{uint32_t(KV_), uint32_t(kw), uint32_t(D_), uint32_t(rot_ / 2), uint32_t(pos0)};
  q_->overlap();  // k's rope is independent of q's
  bind(e, {kb_, cos_, sin_});
  bind_args(e, 3, rk);
  [q_->pre(e) dispatchThreads:MTLSizeMake(rot_ / 2, T * KV_, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
  if (kv8_) {
    if (D_ != 256) fail("int8 KV needs head dim 256");
    [e setComputePipelineState:q_->pipe("kv_write8")];
    bind(e, {kb_, vb_, L.kc, L.vc, L.ks, L.vs});
    const uint32_t kva[4] = {uint32_t(KV_), uint32_t(D_), uint32_t(pos0), 0};
    [e setBytes:kva length:16 atIndex:6];
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake(KV_, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    [e setComputePipelineState:q_->pipe("kv_write")];
    bind(e, {kb_, vb_, L.kc, L.vc});
    uint32_t kva[2] = {uint32_t(kw), uint32_t(pos0)};
    [e setBytes:kva length:8 atIndex:4];
    [q_->pre(e) dispatchThreads:MTLSizeMake(kw, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  if (dump) {
    q_->sync();
    dump(tag + "qg", qg_, {T, H_, 2 * D_});
    dump(tag + "k", kb_, {T, KV_, D_});
    dump(tag + "v", vb_, {T, KV_, D_});
    e = q_->encoder();
  }
  if (T >= mm_min_ && (attn_flash_ || !S_.empty())) {
    attention_mm(L, T, pos0);
    e = q_->encoder();
  } else if (mq_nch_ && T >= 2 && T < mm_min_ && !qb_.empty() && !kv8_ && D_ == 256 && H_ == 6 * KV_) {
    // The verify rows, a new turn's rows: the G * n query rows of a kv head as one 64-row tensor-op tile, keys split
    // in chunks, so each group of at most 10 rows (6 heads x 10 = 60 tile rows) reads the cache once. One kernel a row
    // read it once a row: 20 rows after 100K took 0.35 s against 0.20 s as 8-row forwards on an M5 Max.
    const int group_rows = verify_ ? 8 : 10;
    const int ng = (T + group_rows - 1) / group_rows;
    for (int i = 0, r = 0, n = 0; i < ng; ++i, r += n) {
      n = verify_ ? std::min(group_rows, T - r) : (T - r + ng - i - 1) / (ng - i);
      const int t0 = pos0 + r;
      const uint32_t Tp = 16, D = uint32_t(D_), g = uint32_t(H_ / KV_), kvlen = uint32_t(t0 + n);
      PrefAttnArgs pa{uint32_t(n), Tp, uint32_t(H_), D, uint32_t(qw), 2 * D, uint32_t(t0), uint32_t(pad64(t0 + n)),
                      1.0f / std::sqrt(float(D_))};
      [e setComputePipelineState:q_->pipe("q_bf16g")];
      bind(e, {qg_.at(size_t(r) * qw * 4), qb_});
      bind_args(e, 2, pa);
      [e setBytes:&g length:4 atIndex:3];
      [q_->pre(e) dispatchThreads:MTLSizeMake(D, Tp, H_) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      const uint32_t nmax = uint32_t(std::max(1, std::min(mq_nch_, C_ * nchunk_max_ / n)));
      uint32_t chunk = (kvlen + nmax - 1) / nmax;
      chunk = std::max(64u, (chunk + 63) / 64 * 64);
      const uint32_t nch = (kvlen + chunk - 1) / chunk, sp[2] = {chunk, nch};
      if (size_t(n) * nch > part_rows_) fail("attention: more partials than part_ holds");
      const char* kernel = tree_on_ ? (flash_lay_ == 1 ? "attn_flash2_6spt" : "attn_flash2_6st")
                                    : (flash_lay_ == 1 ? "attn_flash2_6sp" : "attn_flash2_6s");
      [e setComputePipelineState:q_->pipe(kernel)];
      bind(e, {qb_, L.kc, L.vc, part_});
      bind_args(e, 4, pa);
      [e setBytes:&flash_dbg_ length:4 atIndex:5];
      [e setBytes:sp length:8 atIndex:6];
      const uint32_t tb[2] = {uint32_t(pos0), uint32_t(r)};
      [e setBuffer:tree_.buf offset:tree_.off atIndex:7];
      [e setBytes:tb length:8 atIndex:8];
      [q_->pre(e) dispatchThreadgroups:MTLSizeMake(nch, KV_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      AttnArgs a{uint32_t(H_), uint32_t(KV_), D, uint32_t(qw), 2 * D, uint32_t(t0), chunk, nch, 1.0f / std::sqrt(float(D_))};
      [e setComputePipelineState:q_->pipe("attn_combine")];
      bind(e, {part_, ob_.at(size_t(r) * H_ * D_ * 4)});
      bind_args(e, 2, a);
      [q_->pre(e) dispatchThreadgroups:MTLSizeMake(H_, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  } else {
  const int kvlen = pos0 + T;
  const bool fused = attn_gqa_ && D_ == 256 && H_ == 6 * KV_;
  if (kv8_ && !fused) fail("int8 KV needs the fused decode attention (6 query heads a kv head, head dim 256)");
  int chunk;
  if (fused) {
    // the fused kernel splits finer when T is small (part_ is sized for this bound, see load).
    const int nmax = std::max(1, std::min(attn_nch_, C_ * nchunk_max_ / T));
    chunk = std::max(attn_chunk_min_, (kvlen + nmax - 1) / nmax);
    chunk = (chunk + 3) / 4 * 4;
  } else {
    chunk = std::max(64, (kvlen + nchunk_max_ - 1) / nchunk_max_);
    chunk = (chunk + 7) / 8 * 8;
  }
  const int nch = (kvlen + chunk - 1) / chunk;
  if (size_t(T) * nch > part_rows_) fail("attention: more partials than part_ holds");
  AttnArgs a{uint32_t(H_), uint32_t(KV_), uint32_t(D_), uint32_t(qw), uint32_t(2 * D_), uint32_t(pos0),
             uint32_t(chunk), uint32_t(nch), 1.0f / std::sqrt(float(D_))};
  [e setComputePipelineState:q_->pipe(fused ? (kv8_ ? "attn_gqa6_q8" : "attn_gqa6") : "attn_partial")];
  bind(e, {qg_, L.kc, L.vc, part_});
  bind_args(e, 4, a);
  if (fused) {
    const View& ks = kv8_ ? L.ks : L.kc;  // unused by the bfloat kernel
    const View& vs = kv8_ ? L.vs : L.vc;
    [e setBuffer:ks.buf offset:ks.off atIndex:5];
    [e setBuffer:vs.buf offset:vs.off atIndex:6];
  }
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake(nch, fused ? KV_ : H_, T) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  [e setComputePipelineState:q_->pipe("attn_combine")];
  bind(e, {part_, ob_});
  bind_args(e, 2, a);
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake(H_, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  if (dump) {
    q_->sync();
    dump(tag + "attn", ob_, {T, H_ * D_});
  }
}

// Prefill attention as matmuls: S = Q K^T over the padded keys, causal softmax, O = P V into ob_ (bfloat inputs).
void Model::attention_mm(Layer& L, int T, int pos0) {
  id<MTLComputeCommandEncoder> e = q_->encoder();
  const uint32_t Tp = uint32_t(pad64(T)), kvp = uint32_t(pad64(pos0 + T)), D = uint32_t(D_), H = uint32_t(H_);
  const uint32_t kw = uint32_t(KV_ * D_), g = uint32_t(H_ / KV_);
  PrefAttnArgs a{uint32_t(T), Tp, H, D, uint32_t(H_ * 2 * D_), 2 * D, uint32_t(pos0), kvp, 1.0f / std::sqrt(float(D_))};
  const bool flash = attn_flash_ != 0;
  [e setComputePipelineState:q_->pipe(flash ? "q_bf16g" : "q_bf16")];
  bind(e, {qg_, qb_});
  bind_args(e, 2, a);
  if (flash) [e setBytes:&g length:4 atIndex:3];
  [q_->pre(e) dispatchThreads:MTLSizeMake(D, Tp, H) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  View kc = L.kc, vc = L.vc;
  if (kv8_) {  // expand this layer's int8 cache to bfloat once per chunk (rows past pos0 + T zero)
    [e setComputePipelineState:q_->pipe("kv_dq8")];
    bind(e, {L.kc, L.vc, L.ks, L.vs, kdq_, vdq_});
    const uint32_t da[4] = {uint32_t(KV_), D, uint32_t(pos0 + T), 0};
    [e setBytes:da length:16 atIndex:6];
    [q_->pre(e) dispatchThreads:MTLSizeMake(kw, kvp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    kc = kdq_;
    vc = vdq_;
  }
  if (flash) {
    // 2: flash2 (64 rows, 8 simdgroups); 4, 8: 64 query rows a threadgroup (4 or 8 simdgroups); 128, 192: taller tiles
    const char* fn = attn_flash_ == 2 ? (flash_lay_ == 1 ? "attn_flash2_6p" : flash_w_ ? "attn_flash2_6w" : "attn_flash2_6") : attn_flash_ == 8 ? "attn_flash6_8" : attn_flash_ == 128 ? "attn_flash6_128"
                     : attn_flash_ == 192 ? "attn_flash6_192" : "attn_flash6";
    const uint32_t br = attn_flash_ >= 128 ? uint32_t(attn_flash_) : 64, nsg = attn_flash_ == 192 ? 12 : attn_flash_ == 4 ? 4 : 8;
    [e setComputePipelineState:q_->pipe(fn)];
    bind(e, {qb_, kc, vc, ob_});
    bind_args(e, 4, a);
    [e setBytes:&flash_dbg_ length:4 atIndex:5];
    const uint32_t sp0[2] = {0, 0};
    [e setBytes:sp0 length:8 atIndex:6];
    [e setBuffer:tree_.buf offset:tree_.off atIndex:7];  // unused without a tree
    [e setBytes:sp0 length:8 atIndex:8];
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake(Tp * g / br, KV_, 1) threadsPerThreadgroup:MTLSizeMake(q_->threads(fn, 32 * nsg), 1, 1)];
    return;
  }
  MmArgs s{Tp, kvp, D, D, kw, kvp, Tp * D, D, Tp * kvp, g};
  [e setComputePipelineState:q_->pipe("mm_nt_b")];
  bind(e, {qb_, kc, S_});
  bind_args(e, 3, s);
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake(kvp / 64, Tp / 64, H) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [e setComputePipelineState:q_->pipe("softmax_causal")];
  bind(e, {S_, P_});
  bind_args(e, 2, a);
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake(Tp, H, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  MmArgs o{Tp, D, kvp, kvp, kw, H * D, Tp * kvp, D, D, g};
  [e setComputePipelineState:q_->pipe("mm_nn_b")];
  bind(e, {P_, vc, ob_});
  bind_args(e, 3, o);
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake(D / 64, Tp / 64, H) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// The ANE split applies to layer-major prefill chunks: the half weights of the layer are dense in wlay_ then.
bool Model::ane_layer(size_t i, int T) const {
  const Layer& L = layers_[i];
  // the program always runs C_ rows: the split pays from about two thirds of a full chunk (12 ms slice against 18 ms GPU FFN on M5 Max)
  // and at most C_ rows: a prompt's last chunk that took a folded tail runs on the GPU alone
  return ane_ne_ > 0 && 3 * T >= 2 * C_ && T <= C_ && ane_ && ane_->has_layer(int(i)) && L.gate.dq_ready && L.up.dq_ready && L.down.dq_ready;
}

void Model::ane_setup() {
  std::string why;
  ane_ = ane::Ffn::open(hidden_, C_, ane_mode_ == 2, &why);
  if (!ane_) {
    std::fprintf(stderr, "metal model: Neural Engine split off: %s\n", why.c_str());
    return;
  }
  // The ANE's surfaces become GPU buffers over the same memory when the size is a whole number of pages (the chunk
  // of 2048 rows is: 20 MB = 1280 pages), which saves two 20 MB copies a layer; otherwise the GPU side has its own
  // buffers and the host copies.
  const size_t sbytes = size_t(hidden_) * C_ * 2;
  auto wrap = [&](void* p) -> View {
    if (sbytes % 16384 || reinterpret_cast<uintptr_t>(p) % 16384) return {};
    id<MTLBuffer> b = [q_->dev newBufferWithBytesNoCopy:p length:sbytes options:MTLResourceStorageModeShared deallocator:nil];
    return b ? View{b, 0} : View{};
  };
  ane_in_ = wrap(ane_->in());
  ane_out_ = wrap(const_cast<uint16_t*>(ane_->out()));
  ane_copy_ = ane_in_.empty() || ane_out_.empty();
  if (ane_copy_) {
    ane_in_ = q_->alloc(sbytes);
    ane_out_ = q_->alloc(sbytes);
  }
  std::fprintf(stderr, "metal model: Neural Engine surfaces %s\n", ane_copy_ ? "copied to the GPU buffers" : "shared with the GPU");
  ane_ne_ = -1;  // set from the first layer's weights (ane_calibrate)
}

// The share is the channel count where the ANE slice and the GPU's rest take equally long. Trial slices of layer 0 at
// each candidate give the ANE time (chunk of C_ rows); the GPU's full FFN time scales with the channels left to it.
// The result is kept per machine (device name, OS build, widths, chunk) so the trials run once.
int Model::ane_calibrate(Layer& L) {
  NSString* name = [q_->dev name];
  char osb[64] = "";
  size_t n = sizeof(osb);
  sysctlbyname("kern.osversion", osb, &n, nullptr, 0);
  NSString* dir = [NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject
      stringByAppendingPathComponent:@"ragon"];
  NSString* file = [dir stringByAppendingFormat:@"/ane-share-%@-%s-%d-%d-%d.txt", [name stringByReplacingOccurrencesOfString:@" " withString:@"_"], osb, hidden_, ffn_, C_];
  if (NSString* t = [NSString stringWithContentsOfFile:file encoding:NSUTF8StringEncoding error:nil]) {
    const int v = t.intValue;
    if (v > 0 && ane::ane_channels(ffn_, v, 256) == v && v <= 4096) return v;  // a hand-edited or stale value must keep the matmul tiles
  }
  const size_t F = size_t(ffn_), H = size_t(hidden_);
  // the GPU's full FFN over C_ rows (output into scratch: the residual must stay untouched)
  auto gpu_ms = [&] {
    gemv(L.gate, xn_, gb_, C_, hidden_, ffn_, false);
    gemv(L.up, xn_, gb_, C_, hidden_, ffn_, false, 2, true);
    gemv(L.down, gb_, ub_, C_, ffn_, hidden_, false);
    return q_->sync() * 1000.0;
  };
  gpu_ms();
  double gfull = 1e30;
  for (int r = 0; r < 3; ++r) gfull = std::min(gfull, gpu_ms());
  const int scratch = int(layers_.size());
  int best = 0;
  double best_t = gfull;  // no ANE
  std::string why;
  // The share stops at 4096 channels: the worst of 5 prompts has next-token KL 6e-4 at 3072, 3.0e-3 at 5120 and 1.3e-2 at
  // 8192 against the GPU-only path (gate 3e-3), while the prefill time on M5 Pro is level from 3072 to 5120.
  for (int ne = 2048; ne <= std::min(int(F) / 2, 4096); ne += 512) {
    if (ane::ane_channels(ffn_, ne, 512) != ne) continue;
    std::vector<uint16_t> dg(H * size_t(ne));
    const uint16_t* d = wlay_.at(L.down.dq_off).host<uint16_t>();
    for (size_t r = 0; r < H; ++r) std::memcpy(&dg[r * size_t(ne)], d + r * F + (F - ne), size_t(ne) * 2);
    if (!ane_->add_layer(scratch, ne, wlay_.at(L.gate.dq_off).host<uint16_t>() + (F - ne) * H,
                         wlay_.at(L.up.dq_off).host<uint16_t>() + (F - ne) * H, dg.data(), 1.0f, 1.0f, 1.0f, &why)) {
      std::fprintf(stderr, "metal model: Neural Engine split off: %s\n", why.c_str());
      return 0;
    }
    double a = 1e30;
    for (int r = 0; r < 4; ++r) {
      ane_->start(scratch);
      if (!ane_->wait()) {
        a = 1e30;
        break;
      }
      if (r > 0) a = std::min(a, ane_->last_ms());
    }
    ane_->drop_layer(scratch);
    const double t = std::max(a, gfull * double(F - size_t(ne)) / double(F));
    std::fprintf(stderr, "metal model: ANE trial %d channels: slice %.1f ms, GPU rest %.1f ms\n", ne, a, gfull * double(F - size_t(ne)) / double(F));
    if (t < best_t) {
      best_t = t;
      best = ne;
    }
  }
  [NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
  [[NSString stringWithFormat:@"%d\n", best] writeToFile:file atomically:YES encoding:NSUTF8StringEncoding error:nil];
  return best;
}

void Model::ane_build(size_t i, Layer& L) {
  q_->sync();  // the layer's dequantized weights must be written before the CPU reads them
  if (ane_ne_ < 0) {
    ane_ne_ = ane_calibrate(L);
    std::fprintf(stderr, "metal model: Neural Engine split: %d of %d intermediate channels\n", ane_ne_, ffn_);
    if (ane_ne_ <= 0) return;
  }
  const size_t F = size_t(ffn_), H = size_t(hidden_), ne = size_t(ane_ne_);
  const uint16_t* g = wlay_.at(L.gate.dq_off).host<uint16_t>() + (F - ne) * H;
  const uint16_t* u = wlay_.at(L.up.dq_off).host<uint16_t>() + (F - ne) * H;
  const uint16_t* d = wlay_.at(L.down.dq_off).host<uint16_t>();
  std::vector<uint16_t> dg(H * ne);
  for (size_t r = 0; r < H; ++r) std::memcpy(&dg[r * ne], d + r * F + (F - ne), ne * 2);
  std::string why;
  if (!ane_->add_layer(int(i), int(ne), g, u, dg.data(), L.gate.scale, L.up.scale, L.down.scale, &why)) {
    std::fprintf(stderr, "metal model: Neural Engine split off at layer %zu: %s\n", i, why.c_str());
    ane_ne_ = 0;
  }
}

// The layer-major staging buffer: the largest layer's matmul weights in half.
void Model::wlay_alloc() {
  if (!wlay_.empty()) return;
  size_t cap = 0;
  for (Layer& L : layers_) {
    size_t n = 0;
    for (Lin* l : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down})
      if (l->N && use_mm(*l, C_)) n += size_t(l->N) * l->K * 2;
    cap = std::max(cap, n);
  }
  wlay_ = q_->alloc(cap);
}

// The slices are built at load, not inside a request: quantizing and compiling 64 layers' programs takes about 20 s on
// an M5 Pro, which the first long prompt after every start paid in its first-token time. Each layer's feed-forward
// weights are expanded to half in wlay_ as the layer-major prefill does, and ane_build reads them from there.
void Model::ane_prepare() {
  const auto t0 = std::chrono::steady_clock::now();
  wlay_alloc();
  ane_setup();
  int built = 0;
  for (size_t i = 0; ane_ && i < layers_.size(); ++i) {
    Layer& L = layers_[i];
    if (!use_mm(L.gate, C_) || !use_mm(L.up, C_) || !use_mm(L.down, C_)) continue;  // ane_layer needs all three staged
    id<MTLComputeCommandEncoder> e = q_->encoder();
    size_t off = 0;
    for (Lin* l : {&L.gate, &L.up, &L.down}) {
      dequant(e, *l, wlay_.at(off));
      l->dq_ready = true;
      l->dq_off = off;
      off += size_t(l->N) * l->K * 2;
    }
    ane_build(i, L);
    for (Lin* l : {&L.gate, &L.up, &L.down}) l->dq_ready = false;
    if (ane_ne_ == 0) break;
    ++built;
  }
  q_->sync();
  task_vm_info_data_t vi{};
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  task_info(mach_task_self(), TASK_VM_INFO, task_info_t(&vi), &n);
  std::fprintf(stderr, "metal model: Neural Engine slices built at load: %d layers in %.1f s, process footprint %.2f GiB\n", built,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), double(vi.phys_footprint) / (1 << 30));
}

// The slice's channels through the GPU matmuls (a failed ANE evaluation); the leading channels are done already.
void Model::ane_tail_gpu(Layer& L, int T) {
  const uint32_t F = uint32_t(ffn_), ne = uint32_t(ane_ne_);
  Lin g = L.gate, u = L.up, d = L.down;
  g.N = u.N = ne;
  g.dq_off += size_t(F - ne) * g.K * 2;
  u.dq_off += size_t(F - ne) * u.K * 2;
  d.K = ne;
  d.ldw = L.down.K;
  d.dq_off += size_t(F - ne) * 2;
  const size_t co = size_t(F - ne) * 4;
  gemv(g, xn_, gb_.at(co), T, hidden_, ffn_, false);
  gemv(u, xn_, gb_.at(co), T, hidden_, ffn_, false, 2, false);
  gemv(d, gb_.at(co), h_, T, ffn_, hidden_, true, 0, false);
}

void Model::layer(size_t i, int T, int pos0, const Dump& dump) {
  id<MTLComputeCommandEncoder> e;
  Layer& L = layers_[i];
  const bool inner = dump && (i == 0 || i == 3);
  const std::string tag = "l" + std::to_string(i) + ".";
  const bool fold = fold_ && T == 1 && !dump;  // decode: the GEMVs that read xn_ norm the residual row themselves
  fold_in_ = fold && i > 0;  // the previous layer's down GEMV wrote fxw_ and fpart_
  if (!fold_in_) norm(h_, L.in_norm, View{}, xn_, T, hidden_, 1, hidden_, 0, hidden_, 0, 0, 1.0f, L.attn ? &L.q : &L.qkv, T);
  if (inner) {
    q_->sync();
    dump(tag + "in_norm", xn_, {T, hidden_});
  }
  if (fold) fold_out_ = L.post_norm;  // the output projection's residual add
  if (L.attn) attention(L, T, pos0, inner ? dump : nullptr, tag);
  else gdn(L, T, inner ? dump : nullptr, tag);
  fold_out_ = View{};
  fold_in_ = fold;
  if (prof_) prof[L.attn ? 0 : 1] += q_->sync();
  if (!fold) norm(h_, L.post_norm, View{}, xn_, T, hidden_, 1, hidden_, 0, hidden_, 0, 0, 1.0f, &L.gate, T);
  if (inner) {
    q_->sync();
    dump(tag + "post_norm", xn_, {T, hidden_});
  }
  // The ANE takes the last ane_ne_ intermediate channels: the GPU matmuls see the leading ones (gate/up rows, down columns).
  const bool ane = !dump && ane_layer(i, T);
  Lin gate = L.gate, up = L.up, down = L.down;
  if (ane) {
    gate.N = up.N = uint32_t(ffn_ - ane_ne_);
    down.K = uint32_t(ffn_ - ane_ne_);
    down.ldw = L.down.K;
    const uint32_t a[3] = {uint32_t(hidden_), uint32_t(T), uint32_t(C_)};
    e = q_->encoder();
    [e setComputePipelineState:q_->pipe("ane_in")];
    bind(e, {xn_, ane_in_});
    [e setBytes:a length:12 atIndex:2];
    [q_->pre(e) dispatchThreads:MTLSizeMake(C_, hidden_, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    q_->sync();  // the ANE reads the surface: the input must be complete before it starts
    if (ane_copy_) std::memcpy(ane_->in(), ane_in_.host<void>(), size_t(hidden_) * C_ * 2);
    ane_->start(int(i));
  }
  gemv(gate, xn_, gb_, T, hidden_, ffn_, false);
  const bool h3 = xh_fuse_ && mm_fused(up, T) && mm_fused(down, T);
  if (h3) {
    gemv(up, xn_, gb_, T, hidden_, ffn_, false, 3, true);  // xh2 = half(silu(gate) * up), down's A
  } else if (mm_fused(up, T)) {
    gemv(up, xn_, gb_, T, hidden_, ffn_, false, 2, true);  // gb = silu(gate) * up in the matmul's store
  } else {
    q_->overlap();  // up reads xn_ like gate
    gemv(up, xn_, ub_, T, hidden_, ffn_, false, 0, true);
    e = q_->encoder();
    [e setComputePipelineState:q_->pipe("silu_mul")];
    bind(e, {gb_, ub_, gb_});
    const uint32_t n = uint32_t(T * ffn_);
    [e setBytes:&n length:4 atIndex:3];
    [q_->pre(e) dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    e = pm_sync(e, 4);
  }
  fold_in_ = false;
  if (fold) fold_out_ = i + 1 < layers_.size() ? layers_[i + 1].in_norm : final_norm_;
  gemv(down, gb_, h_, T, ffn_, hidden_, true, 0, false, h3 ? xh2_ : View{});
  fold_out_ = View{};
  if (ane) {
    q_->sync();
    if (ane_->wait()) {
      if (ane_copy_) std::memcpy(ane_out_.host<void>(), ane_->out(), size_t(hidden_) * C_ * 2);
      const uint32_t a[3] = {uint32_t(hidden_), uint32_t(T), uint32_t(C_)};
      e = q_->encoder();
      [e setComputePipelineState:q_->pipe("ane_add")];
      bind(e, {ane_out_, h_});
      [e setBytes:a length:12 atIndex:2];
      [q_->pre(e) dispatchThreads:MTLSizeMake(T, hidden_, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    } else {
      std::fprintf(stderr, "metal model: the Neural Engine evaluation failed at layer %zu; the GPU takes the slice from here\n", i);
      ane_tail_gpu(L, T);
      ane_ne_ = 0;
    }
  }
  if (!feat_.empty() && feat_[i] >= 0) capture(T, pos0, i);
  if (prof_) prof[2] += q_->sync();
  if (dump) {
    q_->sync();
    dump("h" + std::to_string(i), h_, {T, hidden_});
  }
}

void Model::forward(const uint32_t* ids, int T, int pos0, bool all_logits, const Dump& dump) {
  if (T > (all_logits ? C_ : Ct_)) fail("forward: T exceeds the chunk");
  if (pos0 + T > max_ctx_) fail("forward: context exceeds max_ctx");
  if (all_logits && T > logit_rows_) fail("forward: more rows of logits than loaded for (load with full_logits)");
  const int cut = cut_, ck = cut_k_;
  cut_ = 0, cut_k_ = -1;
  if (cut) {
    if (cut < 0 || cut >= T || !ids || verify_ || all_logits || dump || (has_draft() && T > cap_rows_))
      fail("forward: bad snap_within row");
    if (gdn_min_ && T >= gdn_min_) {  // the chunked recurrence has no state between its rows: two forwards
      forward(ids, cut, pos0, false);
      snap_save(ck);
      forward(ids + cut, T - cut, pos0 + cut, false);
      return;
    }
  }
  if (!lanes_.empty() && (!verify_ || dump || pos0 != 0)) fail("forward: lanes run verify rows only");
  if (ids) std::memcpy(ids_.host<uint32_t>(), ids, size_t(T) * 4);  // null: the ids are already on the device
  if (ids && !verify_) {
    sh_observe(ids, cut ? cut : T, pos0);
    if (cut) {
      Snap& P = snap_buf(ck);
      snap_host(P);
      P.logits.clear();  // only the last row's logits are computed
      sh_observe(ids + cut, T - cut, pos0 + cut);
    }
  }
  q_->concurrent = conc_ && T < mm_min_ && !prof_ && !dump;  // decode: independent small dispatches overlap
  // prefill: a concurrent encoder only for the weight expansion beside each matmul; every other dispatch keeps its
  // barrier (strict: the decode overlaps are off)
  pf_lin_ = nullptr;
  if (T >= mm_min_ && !wdq2_.empty() && !prof_ && !dump) q_->concurrent = q_->strict = true;
  id<MTLComputeCommandEncoder> e = q_->encoder();
  [e setComputePipelineState:q_->pipe("embed_bf16")];
  bind(e, {ids_, embed_, h_});
  const uint32_t dim = uint32_t(hidden_);
  [e setBytes:&dim length:4 atIndex:3];
  [q_->pre(e) dispatchThreads:MTLSizeMake(hidden_, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  if (dump) {
    q_->sync();
    dump("embed", h_, {T, hidden_});
  }
  const bool flush = flush_ > 0 && T < mm_min_ && !prof_ && !dump;
  cap_lo_ = std::max(pos0, pos0 + T - cap_rows_);  // a prompt's last chunk may run past the capture rows
  cap_hi_ = pos0 + T;
  cut_ = cut, cut_k_ = ck;  // gdn() saves each layer's state at row cut
  for (size_t i = 0; i < layers_.size(); ++i) {
    layer(i, T, pos0, dump);
    if (flush && (i + 1) % size_t(flush_) == 0) q_->flush();
  }
  cut_ = 0, cut_k_ = -1;
  if (has_draft() && !verify_) {  // verify rows: the commit writes the accepted ones
    draft_materialize(cut ? cut : cap_hi_ - cap_lo_, cap_lo_);
    if (cut) {
      snap_ring(snap_buf(ck));
      draft_materialize(T - cut, pos0 + cut, cut);
    }
  }
  const int r0 = all_logits ? 0 : T - 1, rows = all_logits ? T : 1;
  View hr = h_.at(size_t(r0) * hidden_ * 4);
  fold_in_ = fold_ && T == 1 && !dump;  // the last down GEMV wrote fxw_ and fpart_ with the final norm's weight
  if (!fold_in_) norm(hr, final_norm_, View{}, xn_, rows, hidden_, 1, hidden_, 0, hidden_, 0, 0);
  if (dump) {
    q_->sync();
    dump("final_norm", xn_, {rows, hidden_});
  }
  gemv(head_, xn_, logits_, rows, hidden_, V_, false);
  fold_in_ = false;
  q_->concurrent = q_->strict = false;  // the encoder in use keeps its kind
  if (verify_) {  // the target's greedy pick of every row, on the GPU
    struct {
      uint32_t n, nb, banned[8];
    } a{uint32_t(V_), uint32_t(gban_.size()), {}};
    std::copy(gban_.begin(), gban_.end(), a.banned);
    for (int r = 0; r < rows; ++r) {
      id<MTLComputeCommandEncoder> e2 = q_->encoder();
      [e2 setComputePipelineState:q_->pipe("top2_ban")];
      bind(e2, {logits_.at(size_t(r) * V_ * 4), vout_.at(size_t(vrows_) * 12 + size_t(r) * 4), vout_.at(size_t(r) * 12)});
      bind_args(e2, 3, a);
      if (r) q_->overlap();
      [q_->pre(e2) dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(q_->threads("top2_ban", 1024), 1, 1)];
    }
  }
  if (greedy_) {
    struct {
      uint32_t n, nb, banned[8];
    } a{uint32_t(V_), uint32_t(gban_.size()), {}};
    std::copy(gban_.begin(), gban_.end(), a.banned);
    id<MTLComputeCommandEncoder> e2 = q_->encoder();
    [e2 setComputePipelineState:q_->pipe("top2_ban")];
    bind(e2, {logits_, ids_, gout_.at(size_t(gstep_) * 12)});
    bind_args(e2, 3, a);
    [q_->pre(e2) dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(q_->threads("top2_ban", 1024), 1, 1)];
    id<MTLCommandBuffer> cb = q_->cb;
    q_->flush();
    gcb_.push_back(cb);
    return;
  }
  const double th = q_->sync();
  gpu_s += th;
  if (prof_) prof[3] += th;
}

void Model::greedy_begin(uint32_t id0, const std::vector<int>& banned, int steps) {
  if (banned.size() > 8) fail("greedy: more than 8 banned ids");
  gban_.assign(banned.begin(), banned.end());
  if (gout_.empty() || [gout_.buf length] < size_t(steps) * 12) gout_ = q_->alloc(size_t(steps) * 12);
  gcb_.clear();
  gstep_ = 0;
  ids_.host<uint32_t>()[0] = id0;
}

void Model::greedy_step(int pos) {
  if (size_t(gstep_ + 1) * 12 > [gout_.buf length]) fail("greedy: more steps than greedy_begin allowed");
  greedy_ = true;
  forward(nullptr, 1, pos, false);
  greedy_ = false;
  ++gstep_;
}

void Model::greedy_wait(int k) {
  q_->wait_for(gcb_.at(size_t(k)));
}

void Model::prefill(const uint32_t* ids, int P) {
  // Chunks of C_ rows; the last one takes the rest up to Ct_ rows when the rows past C_ are at least fold_min: a tail
  // that long runs the matmul, chunked-GDN and flash-attention paths as a chunk of its own would, row for row, so the
  // fold leaves the output bit for bit. A shorter tail stays a chunk of its own: its rows take the GEMV, token-loop
  // and multi-query paths, whose sums differ (folding 15 rows into 2048 moved a greedy token at 66 of 400).
  const int fold_min = std::max(mm_min_, gdn_min_);
  std::vector<int> cs;
  for (int s = 0; s < P;) {
    const int r = P - s, T = r <= C_ || (r <= Ct_ && r - C_ >= fold_min) ? r : C_;
    cs.push_back(s);
    s += T;
  }
  // A last chunk of 2 to fold_min - 1 rows runs after the others as a forward of its own (the per-chunk path, same
  // sums): inside the layer-major loop its rows cost 0.30 s on an M5 Pro, as a forward with its flushes 0.13 s.
  // A single row stays in the loop: a one-row forward takes the decode path, and the last logits moved (2049 tokens).
  const bool tail = cs.size() > 1 && P - cs.back() >= 2 && P - cs.back() < fold_min;
  const int Pm = tail ? cs.back() : P;  // the rows before the tail
  if (tail) cs.pop_back();
  cs.push_back(Pm);
  const int nc = int(cs.size()) - 1;
  // A separate tail must use the same projection reductions as before batched verify.
  auto forward_tail = [&] {
    struct TailGuard {
      bool& flag;
      ~TailGuard() { flag = false; }
    } guard{prefill_tail_};
    prefill_tail_ = true;
    forward(ids + Pm, P - Pm, Pm, false);
  };
  if (!layer_major_ || nc == 1 || wdq_.empty()) {
    for (int c = 0; c < nc; ++c) forward(ids + cs[size_t(c)], cs[size_t(c) + 1] - cs[size_t(c)], cs[size_t(c)], false);
    if (tail) forward_tail();
    return;
  }
  if (P > max_ctx_) fail("prefill: context exceeds max_ctx");
  sh_observe(ids, Pm, 0);  // the layer-major path does not go through forward()
  auto lins = [](Layer& L) { return std::array<Lin*, 10>{&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}; };
  wlay_alloc();
  // The prompt goes through in windows of win_ chunks: each layer runs a window's chunks in order and carries its KV
  // and GDN state into the next window, so the order per layer, and the result, is that of one window over the whole
  // prompt. hall_ holds one window's rows (640 MiB at 16 chunks of 2048), not the whole prompt's.
  const int win = std::min(nc, win_);
  const size_t row = size_t(hidden_) * 4, hb = (size_t(win - 1) * C_ + size_t(pad64(Ct_))) * row;
  if (hall_.empty() || [hall_.buf length] < hb) hall_ = q_->alloc(hb);
  const View h0 = h_;
  cap_lo_ = std::max(0, Pm - cap_rows_);  // the drafter's context: the prompt's last rows only
  cap_hi_ = Pm;
  int c0 = 0;
  for (; c0 < nc; c0 += win) {
    const int c1 = std::min(nc, c0 + win);
    const size_t r0 = size_t(cs[size_t(c0)]);  // the window's first row
    for (int c = c0; c < c1; ++c) {  // ids_ holds one chunk: embed and sync chunk by chunk
      const int T = cs[size_t(c) + 1] - cs[size_t(c)];
      std::memcpy(ids_.host<uint32_t>(), ids + cs[size_t(c)], size_t(T) * 4);
      id<MTLComputeCommandEncoder> e = q_->encoder();
      [e setComputePipelineState:q_->pipe("embed_bf16")];
      bind(e, {ids_, embed_, hall_.at((size_t(cs[size_t(c)]) - r0) * row)});
      const uint32_t dim = uint32_t(hidden_);
      [e setBytes:&dim length:4 atIndex:3];
      [q_->pre(e) dispatchThreads:MTLSizeMake(hidden_, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      q_->sync();
    }
    for (size_t i = 0; i < layers_.size(); ++i) {
      Layer& L = layers_[i];
      size_t off = 0;
      id<MTLComputeCommandEncoder> e = pm_sync(q_->encoder(), 5);
      for (Lin* l : lins(L))
        if (l->N && use_mm(*l, C_)) {
          dequant(e, *l, wlay_.at(off));
          l->dq_ready = true;
          l->dq_off = off;
          off += size_t(l->N) * l->K * 2;
        }
      pm_sync(e, 0);
      for (int c = c0; c < c1; ++c) {
        h_ = hall_.at((size_t(cs[size_t(c)]) - r0) * row);
        layer(i, cs[size_t(c) + 1] - cs[size_t(c)], cs[size_t(c)], nullptr);
      }
      for (Lin* l : lins(L)) l->dq_ready = false;
      q_->sync();  // one command buffer a layer
    }
  }
  c0 -= win;  // the last window: it holds row P - 1
  h_ = h0;
  if (has_draft()) draft_materialize(cap_hi_ - cap_lo_, cap_lo_);
  if (tail) {
    q_->sync();
    forward_tail();
    return;
  }
  norm(hall_.at((size_t(P - 1) - size_t(cs[size_t(c0)])) * row), final_norm_, View{}, xn_, 1, hidden_, 1, hidden_, 0, hidden_, 0, 0);
  gemv(head_, xn_, logits_, 1, hidden_, V_, false);
  const double th = q_->sync();
  if (prof_) prof[3] += th;
}


// ---- the DFlash2 drafter ------------------------------------------------------------------------

namespace {
struct CopyArgsH {
  uint32_t cols, lds, ldd;
};
struct GconvArgsH {
  uint32_t C, groups, block, side;
};
struct DRopeArgsH {
  uint32_t ld, pos0;
  float theta, eps;
};
struct DStoreArgsH {
  uint32_t w, pos0, ring;
};
struct DAttnArgsH {
  uint32_t L, B, wl, ring, Hq, KV;
};
}  // namespace

void Model::copy_rows(View src, View dst, int rows, int cols, int lds, int ldd) {
  id<MTLComputeCommandEncoder> e = q_->encoder();
  [e setComputePipelineState:q_->pipe("copy_rows")];
  bind(e, {src, dst});
  CopyArgsH a{uint32_t(cols), uint32_t(lds), uint32_t(ldd)};
  bind_args(e, 2, a);
  [q_->pre(e) dispatchThreads:MTLSizeMake(cols, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Model::draft_load(const std::string& dir) {
  NSDictionary* cfg = read_json(dir + "/config.json");
  NSDictionary* dc = cfg[@"dflash_config"];
  if (!dc) fail("drafter: no dflash_config in " + dir + "/config.json");
  auto I = [&](NSString* k) { return [cfg[k] intValue]; };
  dH_ = I(@"hidden_size");
  dI_ = I(@"intermediate_size");
  dHq_ = I(@"num_attention_heads");
  dKV_ = I(@"num_key_value_heads");
  const int hd = I(@"head_dim"), nl = I(@"num_hidden_layers");
  if (dH_ != hidden_) fail("drafter: hidden size does not match the target");
  if (hd != 128 || dHq_ != 4 * dKV_) fail("drafter: the Metal kernels need head_dim 128 and 4 query heads a kv head");
  if (cfg[@"sliding_window"]) dwin_ = I(@"sliding_window");
  deps_ = [cfg[@"rms_norm_eps"] floatValue];
  NSDictionary* rp = cfg[@"rope_parameters"];
  dtheta_ = rp ? [rp[@"rope_theta"] floatValue] : [cfg[@"rope_theta"] floatValue];
  dblock_ = [dc[@"block_size"] intValue];
  dgroups_ = dH_ / [dc[@"conv_group_size"] intValue];
  dmask_ = [dc[@"mask_token_id"] intValue];
  if ([dc[@"conv_kernel_size"] intValue] != 2) fail("drafter: conv_kernel_size must be 2");
  if ([dc[@"selector_top_k"] intValue] != 16 || [dc[@"selector_rank"] intValue] != 256)
    fail("drafter: the Metal selector needs top_k 16 and rank 256");
  NSArray* tl = dc[@"target_layer_ids"];
  nfeat_ = int(tl.count);
  feat_.assign(layers_.size(), -1);
  for (int i = 0; i < nfeat_; ++i) {
    const int li = [tl[i] intValue];
    if (li < 0 || li >= int(layers_.size())) fail("drafter: target layer out of range");
    feat_[size_t(li)] = i;
  }
  dck_.open(*q_, dir);
  dfc_ = lin_of(dck_, "fc");
  if (int(dfc_.K) != nfeat_ * dH_) fail("drafter: fc input does not match the target layers");
  dsel_ = lin_of(dck_, "candidate_selector.hidden_projection");
  dhnorm_ = dck_.f32("hidden_norm.weight");
  dnorm_ = dck_.f32("norm.weight");
  dpred_ = dck_.get("candidate_selector.predecessor_codebook").v;
  dsucc_ = dck_.get("candidate_selector.successor_codebook").v;
  cap_rows_ = std::max(C_, dwin_);
  ring_ = cap_rows_ + 2 * vmax_;
  const size_t kvw = size_t(dKV_) * 128;
  for (int l = 0; l < nl; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    DraftLayer L;
    L.in_norm = dck_.f32(p + "input_layernorm.weight");
    L.post_norm = dck_.f32(p + "post_attention_layernorm.weight");
    L.q_norm = dck_.f32(p + "self_attn.q_norm.weight");
    L.k_norm = dck_.f32(p + "self_attn.k_norm.weight");
    L.attn_base = dck_.f32(p + "attention_conv.base_kernel");
    L.mlp_base = dck_.f32(p + "mlp_conv.base_kernel");
    L.q = lin_of(dck_, p + "self_attn.q_proj");
    L.k = lin_of(dck_, p + "self_attn.k_proj");
    L.v = lin_of(dck_, p + "self_attn.v_proj");
    L.o = lin_of(dck_, p + "self_attn.o_proj");
    L.gate = lin_of(dck_, p + "mlp.gate_proj");
    L.up = lin_of(dck_, p + "mlp.up_proj");
    L.down = lin_of(dck_, p + "mlp.down_proj");
    L.attn_kproj = lin_of(dck_, p + "attention_conv.kernel_projection");
    L.mlp_kproj = lin_of(dck_, p + "mlp_conv.kernel_projection");
    if (int(L.attn_kproj.N) != 4 * dgroups_) fail("drafter: kernel projection is not 2 sides x 2 taps x groups");
    L.kc = q_->alloc(size_t(ring_) * kvw * 4);
    L.vc = q_->alloc(size_t(ring_) * kvw * 4);
    dl_.push_back(L);
  }
  {
    std::vector<Lin*> ls{&dfc_, &dsel_};
    for (DraftLayer& L : dl_)
      for (Lin* l : {&L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down, &L.attn_kproj, &L.mlp_kproj}) ls.push_back(l);
    tile(dck_, ls);
  }
  // the layer buffers hold every lane of a batched draft (draft_layers: vrows_ rows), the head's one lane
  const size_t B = size_t(vmax_), H = size_t(dH_), BL = size_t(std::max(vrows_, vmax_));
  cap_ = q_->alloc(size_t(cap_rows_) * nfeat_ * H * 4);
  dctx_ = q_->alloc(size_t(pad64(cap_rows_)) * H * 4);  // the fc matmul writes whole 64-row tiles
  // a BF16 fc runs prefill's captured rows as a tensor matmul (bf16 in, f32 out) instead of a GEMV per row block
  if (dfc_.fmt == Lin::kBf16 && !wdq_.empty() && cap_rows_ >= mm_min_ && dfc_.N % 64 == 0 && dfc_.K % 64 == 0)
    dxb_ = q_->alloc(size_t(pad64(cap_rows_)) * dfc_.K * 2);
  dk_ = q_->alloc(size_t(std::max(cap_rows_, int(BL))) * kvw * 4);
  dv_ = q_->alloc(size_t(std::max(cap_rows_, int(BL))) * kvw * 4);
  dres_ = q_->alloc(BL * H * 4);
  dh_ = q_->alloc(BL * H * 4);
  dh2_ = q_->alloc(BL * H * 4);
  dout_ = q_->alloc(BL * H * 4);
  dcoef_ = q_->alloc(BL * 4 * dgroups_ * 4);
  dq_ = q_->alloc(BL * dHq_ * 128 * 4);
  dattn_ = q_->alloc(BL * dHq_ * 128 * 4);
  dg_ = q_->alloc(BL * dI_ * 4);
  du_ = q_->alloc(BL * dI_ * 4);
  dunary_ = q_->alloc(B * 16 * 4);
  dcand_ = q_->alloc(B * 16 * 4);
  dhp_ = q_->alloc(B * 256 * 4);
  dscores_ = q_->alloc(B * 256 * 4);
  dids_ = q_->alloc(BL * 4);
  vrows_ = std::max(vrows_, vmax_);
  const size_t VR = size_t(vrows_);
  vout_ = q_->alloc(VR * 16);
  vpre_.assign(layers_.size(), View{});
  vg_.assign(layers_.size(), View{});
  vbeta_.assign(layers_.size(), View{});
  for (size_t i = 0; i < layers_.size(); ++i)
    if (!layers_[i].attn) {
      vpre_[i] = q_->alloc(VR * layers_[i].qkv.N * 4);
      vg_[i] = q_->alloc(VR * Hv_ * 4);
      vbeta_[i] = q_->alloc(VR * Hv_ * 4);
    }
  const size_t need = size_t(std::max({dI_, dH_, dHq_ * 128})) * 64;
  if (need > xt_cap_) {
    xt_cap_ = need;
    xt_ = q_->alloc(xt_cap_);
    xt_buf_ = nullptr;
  }
  const size_t mmt_need = size_t(std::max({dI_, dH_, dHq_ * 128})) * 16 * 4;
  if (mmt_need > xp8_cap_) {
    xp8_cap_ = mmt_need;
    xp8_ = q_->alloc(xp8_cap_);
    xp8_buf_ = nullptr;
  }
  std::fprintf(stderr, "metal drafter: %d layers, block %d, window %d, %d target features, %.2f GB mapped\n", nl,
               dblock_, dwin_, nfeat_, dck_.mapped_bytes() / 1e9);
  plan_prefetch();  // the drafter's matmuls follow the target's
}

struct ShArgsH {
  uint32_t N, K, E, cap, dynamic, level, ntg, pad;
};

void Model::sparse_head_load(const std::string& dir) {
  if (!has_draft()) fail("sparse head: load the drafter first");
  const char* hd = std::getenv("RAGON_DRAFT_HEAD");
  if (hd && std::string(hd) == "full") {
    std::fprintf(stderr, "drafter head: full (RAGON_DRAFT_HEAD=full)\n");
    return;
  }
  const std::string f = dir + "/model.safetensors";
  if (dir.empty() || ![[NSFileManager defaultManager] fileExistsAtPath:[NSString stringWithUTF8String:f.c_str()]]) {
    std::fprintf(stderr, "drafter head: full (no sparse head file)\n");
    return;
  }
  if ((head_.fmt != Lin::kNvfp4 && head_.fmt != Lin::kQ4) || head_.K % 256 != 0) {
    std::fprintf(stderr, "drafter head: full (the gathered head needs an NVFP4 or Q4 LM head)\n");
    return;
  }
  shck_.open(*q_, dir);
  Tensor us = shck_.get("us"), vt = shck_.get("vt"), fx = shck_.get("fixed");
  if (us.dtype != "BF16" || vt.dtype != "BF16" || fx.dtype != "I32" || us.shape.size() != 2 || vt.shape.size() != 2 ||
      us.shape[1] != 256 || us.shape[0] < V_ || vt.shape[0] != 256 || vt.shape[1] != dH_)
    fail("sparse head: us must be BF16 [>= vocab][256], vt BF16 [256][hidden], fixed I32");
  sh_us_ = us.v;  // rows past the vocabulary (padding) are never scored
  sh_vt_ = vt.v;
  auto envi = [](const char* k, int d) { const char* v = std::getenv(k); return v ? std::atoi(v) : d; };
  auto envd = [](const char* k, double d) { const char* v = std::getenv(k); return v ? std::atof(v) : d; };
  sh_dyn_ = envi("RAGON_SH_DYNAMIC", sh_dyn_);
  sh_ctxmax_ = envi("RAGON_SH_CONTEXT", sh_ctxmax_);
  sh_W_ = std::max(1, envi("RAGON_SH_WINDOW", sh_W_));
  sh_hi_ = envd("RAGON_SH_HI", sh_hi_);
  sh_lo_ = envd("RAGON_SH_LO", sh_lo_);
  sh_verbose_ = envi("RAGON_SH_VERBOSE", 0) != 0;
  sh_fixed_.assign(size_t(V_), 0);
  sh_nfixed_ = 0;
  const int32_t* fid = fx.v.host<int32_t>();
  for (size_t i = 0; i < fx.bytes / 4; ++i) {
    const int id = fid[i];
    if (id >= 0 && id < V_ && !sh_fixed_[size_t(id)]) sh_fixed_[size_t(id)] = 1, ++sh_nfixed_;
  }
  // as on CUDA: the fixed rows, the context rows, the chosen ones and their ties, so the clamp never bites in practice
  const long cap = long(sh_nfixed_) + sh_ctxmax_ + sh_dyn_ + 256;
  sh_cap_ = int(std::min<long>((cap + 63) / 64 * 64, (V_ + 63) / 64 * 64));
  const uint32_t ntg = uint32_t((V_ + 1023) / 1024);
  sh_mask_ = q_->alloc((size_t(V_) + 15) / 16 * 16);
  sh_keys_ = q_->alloc(size_t(V_) * 4);
  sh_hist_ = q_->alloc(2 * 4096 * 4);
  sh_state_ = q_->alloc(64);
  sh_counts_ = q_->alloc(size_t(ntg) * 4);
  sh_rows_ = q_->alloc(size_t(sh_cap_) * 4);
  sh_nrows_ = q_->alloc(16);
  sh_p_ = q_->alloc(16 * 256 * 4);
  if (size_t(vmax_) * size_t(sh_cap_) > size_t(logit_rows_) * size_t(V_)) fail("sparse head: logits buffer too small");
  sh_on_ = true;
  sh_reset();
  std::fprintf(stderr,
               "drafter head: sparse, %d fixed + up to %d context + %d chosen rows per step (rank 256, at most %d); full "
               "head above %.3f of the last %d tokens outside them, sparse again below %.3f\n",
               sh_nfixed_, sh_ctxmax_, sh_dyn_, sh_cap_, sh_hi_, sh_W_, sh_lo_);
}

void Model::sh_rewin() {
  sh_win_.assign(size_t(sh_W_), 0);
  sh_wpos_ = sh_wn_ = sh_novel_ = 0;
  sh_full_ = true;
}

void Model::sh_reset() {
  std::memcpy(sh_mask_.host<uint8_t>(), sh_fixed_.data(), size_t(V_));
  sh_ctx_ = 0;
  sh_n_ = 0;
  sh_rewin();
}

// The mask is only read by the draft step's selection, which has finished whenever the host gets here.
void Model::sh_observe(const uint32_t* ids, int n, int pos0) {
  if (!sh_on_ || n <= 0) return;
  if (pos0 == 0) sh_reset();               // a new history: the fixed list alone
  else if (pos0 < sh_n_) sh_rewin();       // a new turn on a kept prefix: the window decided again
  uint8_t* mk = sh_mask_.host<uint8_t>();
  for (int i = 0; i < n; ++i) {
    const uint32_t t = ids[i];
    if (t >= uint32_t(V_)) continue;
    const int novel = mk[t] ? 0 : 1;
    if (novel && sh_ctx_ < sh_ctxmax_) mk[t] = 1, ++sh_ctx_;
    sh_novel_ += novel - sh_win_[size_t(sh_wpos_)];
    sh_win_[size_t(sh_wpos_)] = uint8_t(novel);
    sh_wpos_ = (sh_wpos_ + 1) % sh_W_;
    sh_wn_ = std::min(sh_wn_ + 1, sh_W_);
  }
  sh_n_ = pos0 + n;
}

bool Model::sh_decide() {
  const double share = sh_wn_ ? double(sh_novel_) / sh_wn_ : 1.0;
  const bool was = sh_full_;
  if (sh_wn_ < std::min(sh_W_, 16)) sh_full_ = true;
  else if (!sh_full_ && share > sh_hi_) sh_full_ = true;
  else if (sh_full_ && share < sh_lo_) sh_full_ = false;
  if (sh_full_ && !was) ++sh_fallbacks;
  if (sh_verbose_ && sh_full_ != was)
    std::fprintf(stderr, "drafter head: %s at token %d (%.3f of the last %d new, %d context rows)\n",
                 sh_full_ ? "full" : "sparse", sh_n_, share, sh_wn_, sh_ctx_);
  return !sh_full_;
}

void Model::sh_head(int E) {
  const uint32_t ntg = uint32_t((V_ + 1023) / 1024);
  ShArgsH a{uint32_t(V_), uint32_t(dH_), uint32_t(E), uint32_t(sh_cap_), uint32_t(sh_dyn_), 0, ntg, 0};
  id<MTLComputeCommandEncoder> e = q_->encoder();
  [e setComputePipelineState:q_->pipe("sh_proj")];
  bind(e, {dh_, sh_vt_, sh_p_});
  bind_args(e, 3, a);
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  [e setComputePipelineState:q_->pipe("sh_approx")];
  bind(e, {sh_p_, sh_us_, sh_mask_, sh_keys_});
  bind_args(e, 4, a);
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake((V_ + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  for (uint32_t lv = 0; lv < 2; ++lv) {
    a.level = lv;
    [e setComputePipelineState:q_->pipe("sh_hist")];
    bind(e, {sh_keys_, sh_hist_, sh_state_});
    bind_args(e, 3, a);
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(q_->threads("sh_hist", 1024), 1, 1)];
    [e setComputePipelineState:q_->pipe("sh_find")];
    bind(e, {sh_hist_, sh_state_});
    bind_args(e, 2, a);
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(q_->threads("sh_find", 1024), 1, 1)];
  }
  [e setComputePipelineState:q_->pipe("sh_count")];
  bind(e, {sh_keys_, sh_mask_, sh_state_, sh_counts_});
  bind_args(e, 4, a);
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(q_->threads("sh_count", 1024), 1, 1)];
  [e setComputePipelineState:q_->pipe("sh_write")];
  bind(e, {sh_keys_, sh_mask_, sh_state_, sh_counts_, sh_rows_, sh_nrows_});
  bind_args(e, 6, a);
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(q_->threads("sh_write", 1024), 1, 1)];
  // the selected rows' exact logits: gemv_tc over the gathered head rows (the full head's arithmetic per row)
  const uint32_t pa[4] = {uint32_t(dH_), uint32_t(E), uint32_t(dH_), 0};
  [e setComputePipelineState:q_->pipe(head_.fmt == Lin::kQ4 ? "x_half_t_q4" : "x_half_t_nvfp4")];
  bind(e, {dh_, xt_});
  [e setBytes:pa length:16 atIndex:2];
  [q_->pre(e) dispatchThreads:MTLSizeMake(dH_, 16, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  xt_buf_ = nullptr;
  GemvArgs g{uint32_t(sh_cap_), head_.K, uint32_t(dH_), uint32_t(sh_cap_), uint32_t(E), head_.scale, 0u, eps_, 0};
  [e setComputePipelineState:q_->pipe(head_.fmt == Lin::kQ4 ? "gemv_tcg_q4" : "gemv_tcg_nvfp4")];
  bind(e, {xt_, head_.w, head_.sc, logits_});
  bind_args(e, 4, g);
  [e setBuffer:sh_rows_.buf offset:sh_rows_.off atIndex:5];
  [e setBuffer:sh_nrows_.buf offset:sh_nrows_.off atIndex:6];
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake((sh_cap_ + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Model::capture(int T, int pos0, size_t layer) {
  const int r0 = std::max(0, cap_lo_ - pos0), r1 = std::min(T, cap_hi_ - pos0);
  if (r1 <= r0) return;
  const size_t H = size_t(hidden_);
  copy_rows(h_.at(size_t(r0) * H * 4), cap_.at((size_t(pos0 + r0 - cap_lo_) * nfeat_ + size_t(feat_[layer])) * H * 4),
            r1 - r0, hidden_, hidden_, nfeat_ * hidden_);
}

void Model::draft_materialize(int n, int pos0, int r0) {
  if (n <= 0) return;
  const int H = dH_, kvw = dKV_ * 128;
  if (n >= mm_min_ && !dxb_.empty()) {
    // the captured rows rounded to bf16, then dctx = cap dfc^T on the matrix units (a BF16 weight has scale 1)
    const uint32_t Mp = uint32_t(pad64(n)), K = dfc_.K;
    id<MTLComputeCommandEncoder> e = q_->encoder();
    const uint32_t xa[4] = {K, uint32_t(n), K, 0};
    [e setComputePipelineState:q_->pipe("x_bf16")];
    bind(e, {cap_.at(size_t(r0) * K * 4), dxb_});
    [e setBytes:xa length:16 atIndex:2];
    [q_->pre(e) dispatchThreads:MTLSizeMake(K, Mp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    MmArgs m{Mp, dfc_.N, K, K, K, uint32_t(H), 0, 0, 0, 1};
    [e setComputePipelineState:q_->pipe("mm_nt_b")];
    bind(e, {dxb_, dfc_.w, dctx_});
    bind_args(e, 3, m);
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake(dfc_.N / 64, Mp / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  } else {
    gemv(dfc_, cap_.at(size_t(r0) * dfc_.K * 4), dctx_, n, dfc_.K, H, false);
  }
  norm(dctx_, dhnorm_, View{}, dctx_, n, H, 1, H, 0, H, 0, 3);
  for (DraftLayer& L : dl_) {
    gemv(L.k, dctx_, dk_, n, H, kvw, false);
    q_->overlap();
    gemv(L.v, dctx_, dv_, n, H, kvw, false, 0, true);
    id<MTLComputeCommandEncoder> e = q_->encoder();
    [e setComputePipelineState:q_->pipe("draft_qk_rope")];
    bind(e, {dk_, L.k_norm});
    DRopeArgsH ra{uint32_t(kvw), uint32_t(pos0), dtheta_, deps_};
    bind_args(e, 2, ra);
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake(dKV_, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e setComputePipelineState:q_->pipe("draft_store_kv")];
    bind(e, {dk_, dv_, L.kc, L.vc});
    DStoreArgsH sa{uint32_t(kvw), uint32_t(pos0), uint32_t(ring_)};
    bind_args(e, 4, sa);
    [q_->pre(e) dispatchThreads:MTLSizeMake(kvw, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

// The drafter's layers over nl lanes of B rows each (lane l: rows l*B.., its anchor first, then mask rows), one pass
// for all lanes: the projections and the MLP read each weight once for every lane (4 lanes = 32 rows on the tensor
// units, mmt), rope, the KV store and attention run per lane in its own slot's ring at its own position. One lane keeps
// the current slot. 4 lanes on the M5 Max: four passes 28.5 ms a round -> one (spec_batch).
void Model::draft_layers(const DraftLane* ln, int nl, int B) {
  const int H = dH_, R = nl * B, dq = dHq_ * 128, kvw = dKV_ * 128;
  uint32_t* ids = dids_.host<uint32_t>();
  for (int l = 0; l < nl; ++l) {
    ids[l * B] = ln[l].anchor;
    for (int i = 1; i < B; ++i) ids[l * B + i] = uint32_t(dmask_);
  }
  id<MTLComputeCommandEncoder> e = q_->encoder();
  [e setComputePipelineState:q_->pipe("embed_bf16")];
  bind(e, {dids_, embed_, dres_});
  const uint32_t dim = uint32_t(H);
  [e setBytes:&dim length:4 atIndex:3];
  [q_->pre(e) dispatchThreads:MTLSizeMake(H, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  auto add = [&](View x, View y) {
    id<MTLComputeCommandEncoder> e2 = q_->encoder();
    [e2 setComputePipelineState:q_->pipe("add_rows")];
    bind(e2, {x, y});
    const uint32_t n = uint32_t(R * H);
    [e2 setBytes:&n length:4 atIndex:2];
    [q_->pre(e2) dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  };
  auto gconv = [&](View h, View base, int side, View out) {
    id<MTLComputeCommandEncoder> e2 = q_->encoder();
    [e2 setComputePipelineState:q_->pipe("draft_gconv")];
    bind(e2, {h, dcoef_, base, out});
    GconvArgsH a{uint32_t(H), uint32_t(dgroups_), uint32_t(B), uint32_t(side)};
    bind_args(e2, 4, a);
    [q_->pre(e2) dispatchThreads:MTLSizeMake(H, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  };
  auto rope = [&](View x, View w, int heads, int ld, int pos) {
    id<MTLComputeCommandEncoder> e2 = q_->encoder();
    [e2 setComputePipelineState:q_->pipe("draft_qk_rope")];
    bind(e2, {x, w});
    DRopeArgsH a{uint32_t(ld), uint32_t(pos), dtheta_, deps_};
    bind_args(e2, 2, a);
    [q_->pre(e2) dispatchThreadgroups:MTLSizeMake(heads, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  };
  auto tick = [&](int k) {  // RAGON_METAL_PROF=6: the draft layers split by kind
    if (prof_ == 6) dpm[k] += q_->sync();
  };
  for (size_t l = 0; l < dl_.size(); ++l) {
    DraftLayer& L = dl_[l];
    if (l > 0) add(dres_, dout_);
    norm(dres_, L.in_norm, View{}, dh_, R, H, 1, H, 0, H, 0, 3);
    gemv(L.attn_kproj, dh_, dcoef_, R, H, 4 * dgroups_, false);
    gconv(dh_, L.attn_base, 0, dh2_);
    tick(3);
    gemv(L.q, dh2_, dq_, R, H, dq, false);
    q_->overlap();
    gemv(L.k, dh2_, dk_, R, H, kvw, false, 0, true);
    q_->overlap();
    gemv(L.v, dh2_, dv_, R, H, kvw, false, 0, true);
    tick(0);
    for (int l = 0; l < nl; ++l) {
      if (nl > 1) use_slot(ln[l].slot);
      const size_t qo = size_t(l) * B * dq * 4, ko = size_t(l) * B * kvw * 4;
      const int pos = ln[l].pos;
      rope(dq_.at(qo), L.q_norm, dHq_, dq, pos);
      q_->overlap();
      rope(dk_.at(ko), L.k_norm, dKV_, kvw, pos);
      e = q_->encoder();
      [e setComputePipelineState:q_->pipe("draft_store_kv")];
      bind(e, {dk_.at(ko), dv_.at(ko), L.kc, L.vc});
      DStoreArgsH sa{uint32_t(kvw), uint32_t(pos), uint32_t(ring_)};
      bind_args(e, 4, sa);
      [q_->pre(e) dispatchThreads:MTLSizeMake(kvw, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e setComputePipelineState:q_->pipe("draft_attn")];
      bind(e, {dq_.at(qo), L.kc, L.vc, dattn_.at(qo)});
      DAttnArgsH aa{uint32_t(pos), uint32_t(B), uint32_t(dwin_ - 1), uint32_t(ring_), uint32_t(dHq_), uint32_t(dKV_)};
      bind_args(e, 4, aa);
      [q_->pre(e) dispatchThreadgroups:MTLSizeMake(B, dKV_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    tick(1);
    gemv(L.o, dattn_, dh2_, R, dq, H, false);
    tick(0);
    gconv(dh2_, L.attn_base, 1, dout_);
    add(dres_, dout_);
    norm(dres_, L.post_norm, View{}, dh_, R, H, 1, H, 0, H, 0, 3);
    gemv(L.mlp_kproj, dh_, dcoef_, R, H, 4 * dgroups_, false);
    gconv(dh_, L.mlp_base, 0, dh2_);
    tick(3);
    gemv(L.gate, dh2_, dg_, R, H, dI_, false);
    q_->overlap();
    gemv(L.up, dh2_, du_, R, H, dI_, false, 0, true);
    tick(2);
    e = q_->encoder();
    [e setComputePipelineState:q_->pipe("silu_mul")];
    bind(e, {dg_, du_, dg_});
    const uint32_t ng = uint32_t(R * dI_);
    [e setBytes:&ng length:4 atIndex:3];
    [q_->pre(e) dispatchThreads:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    tick(3);
    gemv(L.down, dg_, dh2_, R, dI_, H, false);
    tick(2);
    gconv(dh2_, L.mlp_base, 1, dout_);
  }
  add(dres_, dout_);
  if (prof_ == 5) dpm[2] += q_->sync();
}

// The drafter's head for the lane whose B rows start at row r0 of the last draft_layers: the mask rows' final norm,
// the (sparse) head, the candidate selector and the top-16 lattice, then a sync (draft_pick reads the results).
void Model::draft_head(int B, uint32_t anchor, int r0) {
  const int H = dH_, E = B - 1;
  norm(dres_.at(size_t(r0 + 1) * H * 4), dnorm_, View{}, dh_, E, H, 1, H, 0, H, 0, 3);
  id<MTLComputeCommandEncoder> e;
  const bool sparse = sh_on_ && E >= 2 && E <= 8 && sh_decide();
  if (sparse) {
    sh_head(E);
    ++sh_sparse_steps;
  } else {
    gemv(head_, dh_, logits_, E, H, V_, false);
    if (sh_on_) ++sh_full_steps;
  }
  q_->overlap();
  gemv(dsel_, dh_, dhp_, E, H, 256, false);
  if (prof_ == 5) dpm[3] += q_->sync();
  e = q_->encoder();
  [e setComputePipelineState:q_->pipe("topk16_rows")];
  bind(e, {logits_, dunary_, dcand_});
  const uint32_t nv = uint32_t(sparse ? sh_cap_ : V_);
  [e setBytes:&nv length:4 atIndex:3];
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(q_->threads("topk16_rows", 1024, true), 1, 1)];
  if (sparse) {  // the selected columns back to token ids
    [e setComputePipelineState:q_->pipe("sh_ids")];
    bind(e, {sh_rows_, dcand_});
    const uint32_t ni = uint32_t(E * 16);
    [e setBytes:&ni length:4 atIndex:2];
    [q_->pre(e) dispatchThreads:MTLSizeMake(ni, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }
  [e setComputePipelineState:q_->pipe("selector_lattice")];
  bind(e, {dhp_, dcand_, dunary_, dpred_, dsucc_, dscores_});
  [e setBytes:&anchor length:4 atIndex:6];
  [q_->pre(e) dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  if (prof_ == 5) dpm[4] += q_->sync();
  else q_->sync();
}

void Model::draft_forward(int B, uint32_t anchor, int pos) {
  const DraftLane one{cur_, anchor, pos};
  draft_layers(&one, 1, B);
  draft_head(B, anchor, 0);
}

void Model::commit(int n, int pos0, int r0) {
  for (size_t i = 0; i < layers_.size(); ++i) {
    Layer& L = layers_[i];
    if (L.attn) continue;
    const int cw = int(L.qkv.N);
    id<MTLComputeCommandEncoder> e = q_->encoder();
    [e setComputePipelineState:q_->pipe("gdn_conv")];
    const size_t ro = size_t(r0);
    bind(e, {vpre_[i].at(ro * cw * 4), L.conv_state, L.conv_w});
    uint32_t ca[4] = {uint32_t(cw), uint32_t(n), 0, 0};
    [e setBytes:ca length:16 atIndex:3];
    [q_->pre(e) dispatchThreads:MTLSizeMake(cw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e setComputePipelineState:q_->pipe("gdn_recurrent")];
    bind(e, {vpre_[i].at(ro * cw * 4), vg_[i].at(ro * Hv_ * 4), vbeta_[i].at(ro * Hv_ * 4), L.S, core_});
    GdnArgs g{uint32_t(n), uint32_t(Hk_), uint32_t(Hv_), uint32_t(Dk_), uint32_t(Dv_), uint32_t(cw), 0};
    bind_args(e, 5, g);
    [q_->pre(e) dispatchThreadgroups:MTLSizeMake(Hv_ * Dv_ / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  if (prof_ == 5) dpm[0] += q_->sync();
  draft_materialize(n, pos0, r0);
  if (prof_ == 5) dpm[1] += q_->sync();
  q_->flush();  // the GPU starts the commit while the host prepares the next draft
}

namespace {
// The target's sampling distribution for one row from its top-k logits (descending): temperature, top-p, min-p,
// as core's speculative path builds it (target_dist in core/speculate.cpp).
Dist row_dist(const float* vals, const int* ids, int k, const Model::SpecSampling& p) {
  std::vector<double> probs(static_cast<size_t>(k));
  double sum = 0;
  for (int i = 0; i < k; ++i) sum += probs[size_t(i)] = std::exp((double(vals[i]) - vals[0]) / p.temperature);
  for (double& pr : probs) pr /= sum;
  int keep = k;
  if (p.top_p < 1.f) {
    double cum = 0;
    for (int i = 0; i < k; ++i) {
      cum += probs[size_t(i)];
      if (cum >= p.top_p) {
        keep = i + 1;
        break;
      }
    }
  }
  if (p.min_p > 0.f) {
    const double floor = probs[0] * p.min_p;
    int n = 0;
    while (n < keep && probs[size_t(n)] >= floor) ++n;
    keep = std::max(n, 1);
  }
  double kept = 0;
  for (int i = 0; i < keep; ++i) kept += probs[size_t(i)];
  Dist d(static_cast<size_t>(keep));
  for (int i = 0; i < keep; ++i) d[size_t(i)] = {ids[i], probs[size_t(i)] / kept};
  return d;
}

// The k largest logits of a row (descending) and their ids, banned ids left out; false when one is not finite.
bool row_topk(const float* lg, int V, int k, const std::vector<int>& banned, float* vals, int* ids) {
  int n = 0;  // vals[0..n) ascending while scanning
  for (int i = 0; i < V; ++i) {
    const float x = lg[i];
    if (n == k && !(x > vals[0])) continue;
    if (!banned.empty() && std::find(banned.begin(), banned.end(), i) != banned.end()) continue;
    int j = n < k ? n++ : 0;
    if (n == k && j == 0) {  // drop the smallest, sift x up
      while (j + 1 < k && vals[j + 1] < x) {
        vals[j] = vals[j + 1];
        ids[j] = ids[j + 1];
        ++j;
      }
    } else {
      while (j > 0 && vals[j - 1] > x) {
        vals[j] = vals[j - 1];
        ids[j] = ids[j - 1];
        --j;
      }
    }
    vals[j] = x;
    ids[j] = i;
  }
  std::reverse(vals, vals + n);
  std::reverse(ids, ids + n);
  if (n < k) return false;
  for (int i = 0; i < n; ++i)
    if (!std::isfinite(vals[i])) return false;
  return true;
}
}  // namespace

std::vector<uint32_t> Model::lookup(const std::vector<uint32_t>& history, uint32_t anchor) {
  std::vector<int> seq(history.begin(), history.end());
  seq.push_back(int(anchor));
  const LookupProposal p = lookup_propose(seq, kLookupMax);
  if (p.match < kLookupMatch) return {};
  return std::vector<uint32_t>(p.tokens.begin(), p.tokens.end());
}

int Model::speculate(uint32_t anchor, int pos, int B, const std::vector<int>& banned, uint32_t* out,
                     const SpecSampling* smp, bool defer, const std::vector<uint32_t>* fixed) {
  if (!has_draft()) fail("speculate: no drafter loaded");
  if (pend_n_) fail("speculate: the last deferred step is not committed");
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  const bool cost = row_cost_ && !smp;
  if (cost && row_pend_.bucket >= 0 && row_pend_.slot == cur_ && row_pend_.end == pos) {
    const double ms = std::chrono::duration<double, std::milli>(t0 - row_pend_.t0).count();
    row_record(row_pend_.bucket, row_pend_.shape, row_pend_.tok, ms);
    if (row_pend_.bucket < 4) row_record(4, 0, row_pend_.tok, ms);  // a drafted step, against the lookup
  }
  row_pend_.bucket = -1;
  ++row_step_;
  bool fix = fixed && !fixed->empty();
  if (fix && cost && !row_pick(4)) {
    fix = false;
    ++row_lookup_declined;
  }
  if (fix) B = int(fixed->size()) + 1;
  if (B < 2 || (!fix && B > dblock_) || B > 15 || B > vmax_) fail("speculate: block length out of range");
  if (banned.size() > 8) fail("speculate: more than 8 banned ids");
  if (pos + B > max_ctx_) fail("speculate: context exceeds max_ctx");
  if (!fix) draft_forward(B, anchor, pos);
  const int E = B - 1;
  uint32_t rows[16];
  rows[0] = anchor;
  const uint32_t* cand = dcand_.host<uint32_t>();
  const float* sc = dscores_.host<float>();
  if (smp && (smp->top_k < 1 || smp->top_k > 64 || !smp->rng || !(smp->temperature > 0.f)))
    fail("speculate: sampling needs 1 <= top_k <= 64, a temperature above zero and a generator");
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  double q[16][16] = {};  // q[e][c]: the draft's probability of candidate c at drafted position e
  int prev = 0;
  int picks[16] = {};
  if (fix) {
    std::copy(fixed->begin(), fixed->end(), rows + 1);
    ++lookup_steps;
  }
  for (int e = 0; e < E && !fix; ++e) {
    const float* s = sc + (size_t(e) * 16 + size_t(e == 0 ? 0 : prev)) * 16;
    int pick = 0;
    if (!smp) {
      for (int c = 1; c < 16; ++c)
        if (s[c] > s[pick]) pick = c;  // ties to the lower index
    } else {
      const double T = std::max(double(smp->temperature), 1e-5);
      double mx = s[0], sum = 0;
      for (int c = 1; c < 16; ++c) mx = std::max(mx, double(s[c]));
      for (int c = 0; c < 16; ++c) sum += q[e][c] = std::exp((s[c] - mx) / T);
      const double u = uni(*smp->rng) * sum;
      double cum = 0;
      pick = 15;
      for (int c = 0; c < 16; ++c) {
        cum += q[e][c];
        if (u < cum) {
          pick = c;
          break;
        }
      }
      for (int c = 0; c < 16; ++c) q[e][c] /= sum;
    }
    rows[e + 1] = cand[e * 16 + pick];
    picks[e] = pick;
    prev = pick;
  }
  // greedy: the chain and kTreeNodes more lattice paths as one tree (the verify attention's tensor-op path only)
  DraftTree tree;
  bool tr = !smp && !fix && mq_nch_ && !qb_.empty() && !kv8_ && D_ == 256 && H_ == 6 * KV_ &&
            pos + B + kTreeNodes <= max_ctx_;
  int bucket = 4;
  if (cost && !fix) {
    // the chain's expected accepted length from its picks' probabilities (temperature 1), in quarters of E
    double run = 1, len = 0;
    for (int e = 0; e < E; ++e) {
      const float* s = sc + (size_t(e) * 16 + size_t(e == 0 ? 0 : picks[e - 1])) * 16;
      double z = 0;
      for (int c = 0; c < 16; ++c) z += std::exp(double(s[c]) - double(s[picks[e]]));
      len += run /= z;
    }
    bucket = std::min(3, int(len * 4 / E));
    if (tr && !row_pick(bucket)) {
      tr = false;
      ++row_tree_declined;
    }
  }
  if (tr) {
    std::vector<int> ct(rows + 1, rows + B), cp(picks, picks + E), ci(cand, cand + size_t(E) * 16);
    TreeShape shape;
    shape.nodes = kTreeNodes;
    shape.temp = 1.5;
    if (pos > kTreeWidePos) {
      shape.chain = 1;
      shape.nodes = kTreeNarrowNodes;
    }
    tree = build_tree(int(anchor), ci.data(), sc, E, 16, ct, cp, shape);
    tr = tree_desc(tree, *tree_.host<TreeDesc>());
    for (int r = 0; r < tree.rows() && tr; ++r) rows[r] = uint32_t(tree.token[r]);
  }
  const int T = tr ? tree.rows() : B;
  const auto t1 = clk::now();
  gban_.assign(banned.begin(), banned.end());
  verify_ = true;
  tree_on_ = tr;
  forward(rows, T, pos, true);
  tree_on_ = false;
  verify_ = false;
  const auto t2 = clk::now();
  const uint32_t* vo = vout_.host<uint32_t>();
  for (int i = 0; i < T; ++i) {
    float top;
    std::memcpy(&top, vo + size_t(i) * 3 + 1, 4);
    if (!std::isfinite(top)) return -1;
  }
  int a = 0;
  uint32_t next = 0;
  for (int i = 0; i < 16; ++i) pend_path_[i] = uint32_t(i);
  if (tr) {
    int argmax[16], nx = 0;
    for (int r = 0; r < T; ++r) argmax[r] = int(vo[size_t(r) * 3]);
    const std::vector<int> path = accept_tree_greedy(tree, argmax, nx);
    a = int(path.size()) - 1;
    for (int i = 0; i <= a; ++i) pend_path_[i] = uint32_t(path[size_t(i)]);
    for (int i = 0; i < a; ++i) rows[i + 1] = uint32_t(tree.token[size_t(path[size_t(i) + 1])]);
    next = uint32_t(nx);
    ++tree_steps;
    if (a > 0 && pend_path_[a] != uint32_t(a)) ++tree_side;
  } else if (!smp) {
    while (a < E && rows[a + 1] == vo[size_t(a) * 3]) ++a;
    next = vo[size_t(a) * 3];
  } else {
    const int k = smp->top_k;
    std::vector<float> vals(size_t(B) * size_t(k));
    std::vector<int> ids(size_t(B) * size_t(k));
    bool finite[16];
    // one row per core: blocks capture by value, so the block gets plain pointers
    const float* lg = logits_.host<float>();
    float* vp = vals.data();
    int* ip = ids.data();
    bool* fp = finite;
    const std::vector<int>* bp = &banned;
    const int V = V_;
    dispatch_apply(size_t(B), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
      fp[r] = row_topk(lg + r * size_t(V), V, k, *bp, vp + r * size_t(k), ip + r * size_t(k));
    });
    for (int r = 0; r < B; ++r)
      if (!finite[r]) return -1;
    std::vector<Dist> P(static_cast<size_t>(B));
    for (int r = 0; r < B; ++r) P[size_t(r)] = row_dist(vals.data() + size_t(r) * k, ids.data() + size_t(r) * k, k, *smp);
    auto q_of = [&](int e, int token) {
      if (fix) return token == int(rows[e + 1]) ? 1.0 : 0.0;  // a deterministic proposal
      double qt = 0;
      for (int c = 0; c < 16; ++c)
        if (int(cand[e * 16 + c]) == token) qt += q[e][c];
      return qt;
    };
    const auto [acc, tok] = accept_sampled(P, std::vector<int>(rows + 1, rows + B), q_of, *smp->rng);
    a = acc;
    next = uint32_t(tok);
  }
  const int n = a + 1;
  for (int i = 0; i < a; ++i) out[i] = rows[i + 1];
  out[a] = next;
  pend_n_ = n;
  pend_pos_ = pos;
  pend_h_[0] = anchor;  // the history grows by the anchor and the accepted drafts (the next anchor joins next step)
  for (int i = 0; i + 1 < n; ++i) pend_h_[i + 1] = out[i];
  if (cost) row_pend_ = {bucket, bucket == 4 ? 1 : int(tr), cur_, pos + n, n, t0};
  if (!defer) spec_commit(n);
  const auto t3 = clk::now();
  spec_s[0] += std::chrono::duration<double>(t1 - t0).count();
  spec_s[1] += std::chrono::duration<double>(t2 - t1).count();
  spec_s[2] += std::chrono::duration<double>(t3 - t2).count();
  ++spec_steps;
  spec_tokens += n;
  return n;
}

bool Model::row_pick(int bucket) {
  const RowStat& a = row_stat_[bucket][0];
  const RowStat& b = row_stat_[bucket][1];
  if (a.n < kRowTries || b.n < kRowTries) return b.n < a.n;  // the less tried first; ties to shape 0
  if (row_step_ % kRowProbe == 0) return b.n < a.n;
  return b.tok * a.ms > a.tok * b.ms;  // tokens per ms; ties to shape 0
}

void Model::row_record(int bucket, int shape, double tok, double ms) {
  RowStat& r = row_stat_[bucket][shape];
  const double w = r.n < kRowTries ? 1.0 / double(r.n + 1) : 1.0 / 16;
  r.tok += w * (tok - r.tok);
  r.ms += w * (ms - r.ms);
  ++r.n;
}

void Model::gather_path(int k) {
  int d = 1;
  while (d < k && pend_path_[d] == uint32_t(d)) ++d;
  if (d >= k) return;  // the chain's rows: already at their depths
  auto gather = [&](View x, uint32_t cols, bool bf16) {
    id<MTLComputeCommandEncoder> e = q_->encoder();
    [e setComputePipelineState:q_->pipe(bf16 ? "gather_rows_bf16" : "gather_rows_f32")];
    const uint32_t a[4] = {cols, uint32_t(k), cols, 0};
    [e setBuffer:x.buf offset:x.off atIndex:0];
    [e setBytes:a length:16 atIndex:1];
    [e setBytes:pend_path_ length:sizeof pend_path_ atIndex:2];
    [q_->pre(e) dispatchThreads:MTLSizeMake(cols, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  };
  const size_t kw = size_t(KV_) * size_t(D_);
  for (size_t i = 0; i < layers_.size(); ++i) {
    Layer& L = layers_[i];
    if (L.attn) {
      gather(L.kc.at(size_t(pend_pos_) * kw * 2), uint32_t(kw), true);
      q_->overlap();
      gather(L.vc.at(size_t(pend_pos_) * kw * 2), uint32_t(kw), true);
    } else {
      gather(vpre_[i], L.qkv.N, false);
      q_->overlap();
      gather(vg_[i], uint32_t(Hv_), false);
      q_->overlap();
      gather(vbeta_[i], uint32_t(Hv_), false);
    }
    q_->overlap();
  }
  gather(cap_, uint32_t(nfeat_ * hidden_), false);
}

void Model::draft_pick(int B, uint32_t anchor, const SpecSampling* smp, uint32_t* rows, double (*q)[16]) {
  const int E = B - 1;
  rows[0] = anchor;
  const uint32_t* cand = dcand_.host<uint32_t>();
  const float* sc = dscores_.host<float>();
  if (smp && (smp->top_k < 1 || smp->top_k > 64 || !smp->rng || !(smp->temperature > 0.f)))
    fail("speculate: sampling needs 1 <= top_k <= 64, a temperature above zero and a generator");
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  int prev = 0;
  for (int e = 0; e < E; ++e) {
    const float* s = sc + (size_t(e) * 16 + size_t(e == 0 ? 0 : prev)) * 16;
    int pick = 0;
    if (!smp) {
      for (int c = 1; c < 16; ++c)
        if (s[c] > s[pick]) pick = c;  // ties to the lower index
    } else {
      const double T = std::max(double(smp->temperature), 1e-5);
      double mx = s[0], sum = 0;
      for (int c = 1; c < 16; ++c) mx = std::max(mx, double(s[c]));
      for (int c = 0; c < 16; ++c) sum += q[e][c] = std::exp((s[c] - mx) / T);
      const double u = uni(*smp->rng) * sum;
      double cum = 0;
      pick = 15;
      for (int c = 0; c < 16; ++c) {
        cum += q[e][c];
        if (u < cum) {
          pick = c;
          break;
        }
      }
      for (int c = 0; c < 16; ++c) q[e][c] /= sum;
    }
    rows[e + 1] = cand[e * 16 + pick];
    prev = pick;
  }
}

int Model::accept_rows(const uint32_t* rows, int B, int r0, const SpecSampling* smp, const double (*q)[16],
                       const uint32_t* cand, const std::vector<int>& banned, uint32_t* out) {
  const int E = B - 1;
  const uint32_t* vo = vout_.host<uint32_t>() + size_t(r0) * 3;
  for (int i = 0; i < B; ++i) {
    float top;
    std::memcpy(&top, vo + size_t(i) * 3 + 1, 4);
    if (!std::isfinite(top)) return -1;
  }
  int a = 0;
  uint32_t next = 0;
  if (!smp) {
    while (a < E && rows[a + 1] == vo[size_t(a) * 3]) ++a;
    next = vo[size_t(a) * 3];
  } else {
    const int k = smp->top_k;
    std::vector<float> vals(size_t(B) * size_t(k));
    std::vector<int> ids(size_t(B) * size_t(k));
    bool finite[16];
    // one row per core: blocks capture by value, so the block gets plain pointers
    const float* lg = logits_.host<float>() + size_t(r0) * size_t(V_);
    float* vp = vals.data();
    int* ip = ids.data();
    bool* fp = finite;
    const std::vector<int>* bp = &banned;
    const int V = V_;
    dispatch_apply(size_t(B), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
      fp[r] = row_topk(lg + r * size_t(V), V, k, *bp, vp + r * size_t(k), ip + r * size_t(k));
    });
    for (int r = 0; r < B; ++r)
      if (!finite[r]) return -1;
    std::vector<Dist> P(static_cast<size_t>(B));
    for (int r = 0; r < B; ++r) P[size_t(r)] = row_dist(vals.data() + size_t(r) * k, ids.data() + size_t(r) * k, k, *smp);
    auto q_of = [&](int e, int token) {
      double qt = 0;
      for (int c = 0; c < 16; ++c)
        if (int(cand[e * 16 + c]) == token) qt += q[e][c];
      return qt;
    };
    const auto [acc, tok] = accept_sampled(P, std::vector<int>(rows + 1, rows + B), q_of, *smp->rng);
    a = acc;
    next = uint32_t(tok);
  }
  for (int i = 0; i < a; ++i) out[i] = rows[i + 1];
  out[a] = next;
  return a + 1;
}

void Model::spec_batch(SpecLane* ln, int nl, const std::vector<int>& banned) {
  if (!has_draft()) fail("spec_batch: no drafter loaded");
  if (pend_n_) fail("spec_batch: a deferred speculate step is not committed");
  if (nl < 1 || nl > 16) fail("spec_batch: lane count out of range");
  if (banned.size() > 8) fail("spec_batch: more than 8 banned ids");
  if (lpend_.size() != slots_.size()) lpend_.assign(slots_.size(), LanePend{});
  for (const LanePend& p : lpend_)
    if (p.n) fail("spec_batch: a lane's last step is not committed");
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  std::vector<uint32_t> rows(static_cast<size_t>(vrows_)), cands(size_t(nl) * 256);
  std::vector<double> qs(size_t(nl) * 256, 0.0);
  int R = 0;
  lanes_.clear();
  struct LaneGuard {  // a failed step leaves no lanes behind for the next forward
    std::vector<LaneRun>& v;
    ~LaneGuard() { v.clear(); }
  } lane_guard{lanes_};
  for (int l = 0; l < nl; ++l) {
    SpecLane& s = ln[l];
    if (s.B < 2 || s.B > dblock_ || s.B > 15 || s.B > vmax_) fail("spec_batch: block length out of range");
    if (s.pos + s.B > max_ctx_) fail("spec_batch: context exceeds max_ctx");
    if (s.slot < 0 || s.slot >= slots()) fail("spec_batch: no such slot");
    for (int j = 0; j < l; ++j)
      if (ln[j].slot == s.slot) fail("spec_batch: a slot in two lanes");
    if (R + s.B > vrows_) fail("spec_batch: more verify rows than the buffers hold");
    R += s.B;
  }
  // lanes of one block length draft in one pass (draft_layers), each then takes its head and picks its rows
  bool joint = nl > 1;
  std::vector<DraftLane> dln;
  for (int l = 0; l < nl; ++l) {
    joint = joint && ln[l].B == ln[0].B;
    dln.push_back({ln[l].slot, ln[l].anchor, ln[l].pos});
  }
  if (joint) {
    draft_lane_rows_ = ln[0].B;
    try {
      draft_layers(dln.data(), nl, ln[0].B);
    } catch (...) {
      draft_lane_rows_ = 0;
      throw;
    }
    draft_lane_rows_ = 0;
  }
  R = 0;
  for (int l = 0; l < nl; ++l) {
    SpecLane& s = ln[l];
    use_slot(s.slot);
    if (joint)
      draft_head(s.B, s.anchor, R);
    else
      draft_forward(s.B, s.anchor, s.pos);
    draft_pick(s.B, s.anchor, s.smp, rows.data() + R, reinterpret_cast<double(*)[16]>(qs.data() + size_t(l) * 256));
    if (s.smp) std::memcpy(cands.data() + size_t(l) * 256, dcand_.host<uint32_t>(), size_t(s.B - 1) * 16 * 4);
    lanes_.push_back({s.slot, R, s.B, s.pos});
    R += s.B;
  }
  const auto t1 = clk::now();
  gban_.assign(banned.begin(), banned.end());
  verify_ = true;
  try {
    if (nl == 1) {  // one lane: speculate's forward (no per-lane split), the same rows at the lane's positions
      lanes_.clear();
      forward(rows.data(), R, ln[0].pos, true);
    } else {
      forward(rows.data(), R, 0, true);
    }
  } catch (...) {
    verify_ = false;
    throw;
  }
  verify_ = false;
  lanes_.clear();
  const auto t2 = clk::now();
  for (int l = 0; l < nl; ++l) {
    SpecLane& s = ln[l];
    const int r0 = int(std::accumulate(ln, ln + l, 0, [](int a, const SpecLane& x) { return a + x.B; }));
    s.n = accept_rows(rows.data() + r0, s.B, r0, s.smp, reinterpret_cast<const double(*)[16]>(qs.data() + size_t(l) * 256),
                      cands.data() + size_t(l) * 256, banned, s.out);
    if (s.n < 0) continue;
    LanePend& p = lpend_[size_t(s.slot)];
    p.n = s.n, p.pos = s.pos, p.r0 = r0;
    p.h[0] = s.anchor;
    for (int i = 0; i + 1 < s.n; ++i) p.h[i + 1] = s.out[i];
    spec_tokens += s.n;
  }
  const auto t3 = clk::now();
  spec_s[0] += std::chrono::duration<double>(t1 - t0).count();
  spec_s[1] += std::chrono::duration<double>(t2 - t1).count();
  spec_s[2] += std::chrono::duration<double>(t3 - t2).count();
  spec_steps += nl;
}

void Model::spec_lane_commit(int slot, int k) {
  if (slot < 0 || size_t(slot) >= lpend_.size() || lpend_[size_t(slot)].n == 0)
    fail("spec_lane_commit: no batched step of this slot to commit");
  LanePend& p = lpend_[size_t(slot)];
  if (k < 1 || k > p.n) fail("spec_lane_commit: row count out of range");
  p.n = 0;
  use_slot(slot);
  commit(k, p.pos, p.r0);
  sh_observe(p.h, k, p.pos);
}

void Model::spec_lane_drop(int slot) {
  if (slot >= 0 && size_t(slot) < lpend_.size()) lpend_[size_t(slot)].n = 0;
}

void Model::spec_commit(int k) {
  if (pend_n_ == 0) fail("spec_commit: no speculate step to commit");
  if (k < 1 || k > pend_n_) fail("spec_commit: row count out of range");
  pend_n_ = 0;
  gather_path(k);
  commit(k, pend_pos_);
  sh_observe(pend_h_, k, pend_pos_);
}

void Model::sh_get(ShHost& h) const {
  h.ctx = sh_ctx_, h.n = sh_n_, h.wpos = sh_wpos_, h.wn = sh_wn_, h.novel = sh_novel_, h.full = sh_full_;
  h.win = sh_win_;
}

void Model::sh_set(const ShHost& h) {
  sh_ctx_ = h.ctx, sh_n_ = h.n, sh_wpos_ = h.wpos, sh_wn_ = h.wn, sh_novel_ = h.novel, sh_full_ = h.full;
  sh_win_ = h.win;
  if (sh_win_.size() != size_t(sh_W_)) sh_win_.assign(size_t(sh_W_), 0);
}

size_t Model::slot_bytes() const {
  size_t b = 0;
  const size_t kvb = kv8_ ? 1 : 2;
  for (const Layer& L : layers_) {
    if (L.attn) b += 2 * size_t(pad64(max_ctx_)) * KV_ * D_ * kvb + (kv8_ ? 2 * size_t(pad64(max_ctx_)) * KV_ * 4 : 0);
    else b += conv_bytes(L) + size_t(Hv_) * Dv_ * Dk_ * 4;
  }
  return b + dl_.size() * 2 * size_t(ring_) * dKV_ * 128 * 4 + size_t(V_);
}

size_t Model::snap_bytes() const {
  size_t b = 0;
  for (const Layer& L : layers_)
    if (!L.attn) b += conv_bytes(L) + size_t(Hv_) * Dv_ * Dk_ * 4;
  return b + dl_.size() * 2 * size_t(ring_) * dKV_ * 128 * 4 + size_t(V_);
}

void Model::slots_init(int n, int snaps) {
  if (n < 1) fail("slots_init: at least one slot");
  q_->sync();
  nsnap_ = std::max(0, snaps);
  slots_.assign(size_t(n), Slot{});
  const size_t kvb = kv8_ ? 1 : 2, rows = size_t(pad64(max_ctx_));
  const size_t ringb = size_t(ring_) * dKV_ * 128 * 4;
  for (int s = 0; s < n; ++s) {
    Slot& S = slots_[size_t(s)];
    S.kc.resize(layers_.size()), S.vc.resize(layers_.size()), S.ks.resize(layers_.size()), S.vs.resize(layers_.size());
    S.conv.resize(layers_.size()), S.S.resize(layers_.size());
    S.dkc.resize(dl_.size()), S.dvc.resize(dl_.size());
    S.snaps.resize(size_t(nsnap_));
    for (size_t i = 0; i < layers_.size(); ++i) {
      const Layer& L = layers_[i];
      if (L.attn) {
        S.kc[i] = s ? q_->alloc(rows * KV_ * D_ * kvb) : L.kc;
        S.vc[i] = s ? q_->alloc(rows * KV_ * D_ * kvb) : L.vc;
        if (kv8_) {
          S.ks[i] = s ? q_->alloc(rows * KV_ * 4) : L.ks;
          S.vs[i] = s ? q_->alloc(rows * KV_ * 4) : L.vs;
        }
      } else {
        S.conv[i] = s ? q_->alloc(conv_bytes(L)) : L.conv_state;
        S.S[i] = s ? q_->alloc(size_t(Hv_) * Dv_ * Dk_ * 4) : L.S;
      }
    }
    for (size_t l = 0; l < dl_.size(); ++l) {
      S.dkc[l] = s ? q_->alloc(ringb) : dl_[l].kc;
      S.dvc[l] = s ? q_->alloc(ringb) : dl_[l].vc;
    }
    if (sh_on_) {
      S.mask = s ? q_->alloc((size_t(V_) + 15) / 16 * 16) : sh_mask_;
      if (s) std::memcpy(S.mask.host<uint8_t>(), sh_fixed_.data(), size_t(V_));
    }
    S.sh.win.assign(size_t(sh_W_), 0);
  }
  cur_ = 0;
  sh_get(slots_[0].sh);
}

void Model::use_slot(int s) {
  if (s < 0 || s >= slots()) fail("use_slot: no such slot");
  if (s == cur_) return;
  if (pend_n_) fail("use_slot: a deferred speculate step is not committed");
  sh_get(slots_[size_t(cur_)].sh);
  cur_ = s;
  Slot& S = slots_[size_t(s)];
  for (size_t i = 0; i < layers_.size(); ++i) {
    Layer& L = layers_[i];
    if (L.attn) {
      L.kc = S.kc[i], L.vc = S.vc[i];
      if (kv8_) L.ks = S.ks[i], L.vs = S.vs[i];
    } else {
      L.conv_state = S.conv[i], L.S = S.S[i];
    }
  }
  for (size_t l = 0; l < dl_.size(); ++l) dl_[l].kc = S.dkc[l], dl_[l].vc = S.dvc[l];
  if (sh_on_) sh_mask_ = S.mask;
  sh_set(S.sh);
}

void Model::copy_kv(int src, int rows) {
  if (src < 0 || src >= slots() || rows < 0 || rows > max_ctx_) fail("copy_kv: bad slot or row count");
  if (src == cur_ || rows == 0) return;
  const Slot& S = slots_[size_t(src)];
  const size_t kvb = kv8_ ? 1 : 2;
  for (size_t i = 0; i < layers_.size(); ++i) {
    const Layer& L = layers_[i];
    if (!L.attn) continue;
    q_->copy(S.kc[i], L.kc, size_t(rows) * KV_ * D_ * kvb);
    q_->copy(S.vc[i], L.vc, size_t(rows) * KV_ * D_ * kvb);
    if (kv8_) {
      q_->copy(S.ks[i], L.ks, size_t(rows) * KV_ * 4);
      q_->copy(S.vs[i], L.vs, size_t(rows) * KV_ * 4);
    }
  }
}

Model::Snap& Model::snap_buf(int k) {
  if (k < 0 || k >= nsnap_) fail("snapshot: no such snapshot");
  if (pend_n_) fail("snapshot: a deferred speculate step is not committed");
  Snap& P = slots_[size_t(cur_)].snaps[size_t(k)];
  if (P.gdn.empty()) {
    P.gdn = q_->alloc(snap_gdn_off(layers_.size()));
    if (!dl_.empty()) P.ring = q_->alloc(dl_.size() * 2 * size_t(ring_) * dKV_ * 128 * 4);
  }
  return P;
}

size_t Model::snap_gdn_off(size_t li) const {
  size_t o = 0;
  for (size_t i = 0; i < li; ++i)
    if (!layers_[i].attn) o += conv_bytes(layers_[i]) + size_t(Hv_) * Dv_ * Dk_ * 4;
  return o;
}

void Model::snap_ring(Snap& P) {
  const size_t ringb = size_t(ring_) * dKV_ * 128 * 4;
  size_t o = 0;
  for (const DraftLayer& L : dl_) {
    q_->copy(L.kc, P.ring.at(o), ringb);
    q_->copy(L.vc, P.ring.at(o + ringb), ringb);
    o += 2 * ringb;
  }
}

void Model::snap_host(Snap& P) {
  // the mask is written by the host only (sh_observe), after every draft step that read it has finished
  if (sh_on_) P.mask.assign(sh_mask_.host<uint8_t>(), sh_mask_.host<uint8_t>() + V_);
  sh_get(P.sh);
}

void Model::snap_within(int row, int k) {
  snap_buf(k);
  cut_ = row, cut_k_ = k;
}

void Model::snap_save(int k, bool logits) {
  Snap& P = snap_buf(k);
  size_t o = 0;
  for (const Layer& L : layers_) {
    if (L.attn) continue;
    q_->copy(L.conv_state, P.gdn.at(o), conv_bytes(L));
    o += conv_bytes(L);
    q_->copy(L.S, P.gdn.at(o), size_t(Hv_) * Dv_ * Dk_ * 4);
    o += size_t(Hv_) * Dv_ * Dk_ * 4;
  }
  snap_ring(P);
  q_->flush();
  snap_host(P);
  if (logits) {
    q_->sync();  // the forward that wrote the row has finished
    P.logits.assign(logits_.host<float>(), logits_.host<float>() + V_);
  } else {
    P.logits.clear();
  }
}

void Model::snap_load(int src, int k, bool logits) {
  if (src < 0 || src >= slots() || k < 0 || k >= nsnap_) fail("snap_load: no such snapshot");
  if (pend_n_) fail("snap_load: a deferred speculate step is not committed");
  const Snap& P = slots_[size_t(src)].snaps[size_t(k)];
  if (P.gdn.empty()) fail("snap_load: the snapshot was never saved");
  if (logits && P.logits.size() != size_t(V_)) fail("snap_load: the snapshot kept no logits");
  q_->sync();  // nothing still running reads the mask or the logits the host overwrites below
  if (logits) std::memcpy(logits_.host<float>(), P.logits.data(), size_t(V_) * 4);
  size_t o = 0;
  for (const Layer& L : layers_) {
    if (L.attn) continue;
    q_->copy(P.gdn.at(o), L.conv_state, conv_bytes(L));
    o += conv_bytes(L);
    q_->copy(P.gdn.at(o), L.S, size_t(Hv_) * Dv_ * Dk_ * 4);
    o += size_t(Hv_) * Dv_ * Dk_ * 4;
  }
  const size_t ringb = size_t(ring_) * dKV_ * 128 * 4;
  o = 0;
  for (const DraftLayer& L : dl_) {
    q_->copy(P.ring.at(o), L.kc, ringb);
    q_->copy(P.ring.at(o + ringb), L.vc, ringb);
    o += 2 * ringb;
  }
  if (sh_on_) {
    std::memcpy(sh_mask_.host<uint8_t>(), P.mask.data(), size_t(V_));
    sh_set(P.sh);
  }
}

std::vector<Model::Bytes> Model::kv_bytes(int s, int row0, int rows) {
  if (s < 0 || s >= slots() || row0 < 0 || rows < 0 || row0 + rows > max_ctx_) fail("kv_bytes: bad slot or rows");
  q_->sync();
  const Slot& S = slots_[size_t(s)];
  const size_t kvr = size_t(KV_) * D_ * (kv8_ ? 1 : 2), sr = size_t(KV_) * 4;
  std::vector<Bytes> v;
  for (size_t i = 0; i < layers_.size(); ++i) {
    if (!layers_[i].attn) continue;
    v.push_back({S.kc[i].host<uint8_t>() + row0 * kvr, rows * kvr});
    v.push_back({S.vc[i].host<uint8_t>() + row0 * kvr, rows * kvr});
    if (kv8_) {
      v.push_back({S.ks[i].host<uint8_t>() + row0 * sr, rows * sr});
      v.push_back({S.vs[i].host<uint8_t>() + row0 * sr, rows * sr});
    }
  }
  return v;
}

size_t Model::kv_row_bytes() const {
  size_t n = 0;
  for (const Layer& L : layers_)
    if (L.attn) n += 2 * size_t(KV_) * D_ * (kv8_ ? 1 : 2) + (kv8_ ? 2 * size_t(KV_) * 4 : 0);
  return n;
}

size_t Model::snap_state_bytes() const {
  size_t g = 0;
  for (const Layer& L : layers_)
    if (!L.attn) g += conv_bytes(L) + size_t(Hv_) * Dv_ * Dk_ * 4;
  return g + dl_.size() * 2 * size_t(ring_) * dKV_ * 128 * 4 + (sh_on_ ? size_t(V_) : 0) + size_t(V_) * 4 +
         size_t(sh_W_);
}

std::vector<Model::Bytes> Model::snap_state(int s, int k, bool make) {
  if (s < 0 || s >= slots() || k < 0 || k >= nsnap_) fail("snap_state: no such snapshot");
  q_->sync();
  Snap& P = slots_[size_t(s)].snaps[size_t(k)];
  size_t g = 0;
  for (const Layer& L : layers_)
    if (!L.attn) g += conv_bytes(L) + size_t(Hv_) * Dv_ * Dk_ * 4;
  const size_t rb = dl_.size() * 2 * size_t(ring_) * dKV_ * 128 * 4;
  if (make) {
    if (P.gdn.empty()) P.gdn = q_->alloc(g);
    if (rb && P.ring.empty()) P.ring = q_->alloc(rb);
    P.mask.resize(sh_on_ ? size_t(V_) : 0);
    P.logits.resize(size_t(V_));
    P.sh.win.resize(size_t(sh_W_));
  }
  if (P.gdn.empty() || P.logits.size() != size_t(V_) || P.sh.win.size() != size_t(sh_W_))
    fail("snap_state: the snapshot kept no logits");
  std::vector<Bytes> v{{P.gdn.host<uint8_t>(), g}};
  if (rb) v.push_back({P.ring.host<uint8_t>(), rb});
  if (sh_on_) v.push_back({P.mask.data(), P.mask.size()});
  v.push_back({reinterpret_cast<uint8_t*>(P.logits.data()), P.logits.size() * 4});
  v.push_back({P.sh.win.data(), P.sh.win.size()});
  return v;
}

std::array<int32_t, 8> Model::snap_scalars(int s, int k) const {
  if (s < 0 || s >= slots() || k < 0 || k >= nsnap_) fail("snap_scalars: no such snapshot");
  const ShHost& h = slots_[size_t(s)].snaps[size_t(k)].sh;
  return {h.ctx, h.n, h.wpos, h.wn, h.novel, h.full ? 1 : 0, 0, 0};
}

void Model::snap_set_scalars(int s, int k, const std::array<int32_t, 8>& v) {
  if (s < 0 || s >= slots() || k < 0 || k >= nsnap_) fail("snap_set_scalars: no such snapshot");
  ShHost& h = slots_[size_t(s)].snaps[size_t(k)].sh;
  h.ctx = v[0], h.n = v[1], h.wpos = v[2], h.wn = v[3], h.novel = v[4], h.full = v[5] != 0;
}

}  // namespace ragon::metal
