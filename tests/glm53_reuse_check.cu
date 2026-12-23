// Context reuse on GLM-5.3's real kernels (advisor/reuse.hpp): a prompt resumed from a stored prefix against the
// same prompt computed from position 0, on one stage holding every layer. Usage:
//   ragon-glm53-reuse-check CKPT_DIR [bf16|w8 [CHUNK [2bit]]]     (the matrices' form, default the pair tool's)
// on tests/glm53/synth_ckpt.py's checkpoint (KDA and DSA layers, 1,000 tokens of vocabulary). Pass: every pick's
// token and logit-row digest bit-identical to the uncached run's, at the resume point the rule gives, and the
// stage's memory plan grown by exactly the store's budget. The prompts pass 2,051 positions, where the DSA indexer
// starts choosing among pooled keys, and one diverges from the stored prompt inside a group of 4 (position 2,305):
// a restore that mixed two prompts' keys for that group would change the selection after it.
// With CHUNK (2, 4 or 512; a checkpoint made with synth_ckpt.py --mtp) the same with drafts instead, K = 3 or, at chunk
// 2, 1: the draft layer of a resumed conversation is byte for byte the one that read the whole prompt (its rows, its
// groups' keys, its kept hidden rows and its cursor) at the resume point and at every later one, and each step's
// proposals are the same. There every device call of a restore and of a store also fails once as out of memory.
// 2bit: the drafts are picked by the 2-bit copy of the head.
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "advisor/glm53_stage.hpp"
#include "advisor/pair.hpp"
#include "advisor/reuse.hpp"
#include "backend/runtime.hpp"
#include "core/glm53_config.hpp"
#include "core/glm53_model.hpp"

using namespace ragon::advisor;

// Rule of the injected failures: while g_calls >= 0 each wrapped runtime call takes one off, and the one that finds 0
// reports that the device has no memory. As the runtime's own, a failed call stays the last error until it is read; a
// failure of cudaGetLastError itself is one that no call returned.
int g_calls = -1, g_failed = 0, g_failed_launches = 0, g_failed_checks = 0;
bool g_pending = false;
#ifdef RAGON_FAIL_DEVICE_CALLS
static bool fails() {
  if (g_calls < 0 || g_calls-- > 0) return false;
  ++g_failed;
  return true;
}
static bool fails_and_stays() {
  if (!fails()) return false;
  g_pending = true;
  return true;
}
extern "C" {
cudaError_t __real_cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t __real_cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t __real_cudaDeviceSynchronize();
cudaError_t __real_cudaGetLastError();
cudaError_t __real_cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**);
cudaError_t __wrap_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k) {
  return fails_and_stays() ? cudaErrorMemoryAllocation : __real_cudaMemcpy(d, s, n, k);
}
cudaError_t __wrap_cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t q) {
  return fails_and_stays() ? cudaErrorMemoryAllocation : __real_cudaMemcpyAsync(d, s, n, k, q);
}
cudaError_t __wrap_cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind k,
                                     cudaStream_t q) {
  return fails_and_stays() ? cudaErrorMemoryAllocation : __real_cudaMemcpy2DAsync(d, dp, s, sp, w, h, k, q);
}
cudaError_t __wrap_cudaDeviceSynchronize() {
  return fails_and_stays() ? cudaErrorMemoryAllocation : __real_cudaDeviceSynchronize();
}
cudaError_t __wrap_cudaGetLastError() {
  const cudaError_t e = __real_cudaGetLastError();
  if (std::exchange(g_pending, false)) return cudaErrorMemoryAllocation;
  if (!fails()) return e;
  ++g_failed_checks;
  return cudaErrorMemoryAllocation;
}
cudaError_t __wrap_cudaLaunchKernelExC(const cudaLaunchConfig_t* c, const void* f, void** a) {
  if (!fails_and_stays()) return __real_cudaLaunchKernelExC(c, f, a);
  ++g_failed_launches;
  return cudaErrorMemoryAllocation;
}
}
#endif

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

constexpr int kChunk = 256, kContext = 4096;
constexpr uint32_t kStride = 512, kVocab = 1000, kNew = 8;

std::vector<uint32_t> tokens(size_t n, uint32_t seed) {
  std::vector<uint32_t> t(n);
  uint64_t x = seed * 6364136223846793005ull + 1442695040888963407ull;
  for (auto& v : t) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    v = uint32_t((x >> 33) % kVocab);
  }
  return t;
}

// head[0, keep) then other tokens, the first of them different from head[keep].
std::vector<uint32_t> spliced(const std::vector<uint32_t>& head, size_t keep, size_t n, uint32_t seed) {
  std::vector<uint32_t> p(head.begin(), head.begin() + keep);
  for (uint32_t t : tokens(n - keep, seed)) p.push_back(t);
  if (keep < head.size() && p[keep] == head[keep]) p[keep] = (head[keep] + 1) % kVocab;
  return p;
}

// A draft layer's bytes at a committed position n: rows [0, n), keys [0, n / 4), the kept hidden rows.
struct DraftBytes {
  std::vector<uint8_t> rows, keys, hidden;
  bool operator==(const DraftBytes&) const = default;
};

// Device calls count against `calls` while this lives; what is left goes back to it.
struct Failing {
  int& calls;
  explicit Failing(int& c) : calls(c) { g_calls = c; }
  ~Failing() { calls = std::exchange(g_calls, -1); }
};

// The next restore gets no recurrent state: the runtime refuses the null copy after the cache copies ran, a real
// failed call with a part of the prefix already in the session. Or it fails after the whole of it (fail_late).
class FaultStage final : public Glm53StageModel {
 public:
  using Glm53StageModel::Glm53StageModel;
  bool fail_restore = false, fail_late = false;
  int oom_restore = -1, oom_store = -1;  // the device call of the next restores or stores, from 0, that finds no memory
  void reuse_store_kv(uint32_t session, void* buf, int buf_start, int buf_len, int from, int to) override {
    const Failing f(oom_store);
    Glm53StageModel::reuse_store_kv(session, buf, buf_start, buf_len, from, to);
  }
  void reuse_store_state(uint32_t session, void* dst) override {
    const Failing f(oom_store);
    Glm53StageModel::reuse_store_state(session, dst);
  }
  void reuse_restore(uint32_t session, const std::vector<ragon::PrefixKvTree::Segment>& segments, int n,
                     const void* state, const std::vector<uint32_t>& prompt) override {
    const bool fail = std::exchange(fail_restore, false);
    {
      const Failing f(oom_restore);
      Glm53StageModel::reuse_restore(session, segments, n, fail ? nullptr : state, prompt);
    }
    if (std::exchange(fail_late, false)) throw std::runtime_error("the restore's last check");
    if (max_draft()) keep(session, true);
  }
  void draft(uint32_t session, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) override {
    Glm53StageModel::draft(session, rows, next, k, out);
    keep(session, false);
  }
  // The layer at each multiple of the stride, by position. Cleared by the reader before a run.
  std::map<int, DraftBytes> layers;
  bool restored_whole = true;  // a restore leaves both positions at n

 private:
  void keep(uint32_t id, bool restored) {
    const ragon::Glm53Session& s = session(id);
    const int n = s.draft_done;
    if (restored) restored_whole = restored_whole && s.draft_pos == n && s.pos == n;
    if (n == 0 || n % int(kStride)) return;
    const auto read = [](const void* from, size_t bytes) {
      std::vector<uint8_t> v(bytes);
      if (ragon::gpu::memcpy_sync(v.data(), from, bytes, ragon::gpu::kD2H) != ragon::gpu::kSuccess) throw std::runtime_error("read");
      return v;
    };
    const auto& d = s.dsa.back();  // the draft layer's, after the target layers'
    layers[n] = {read(d.latent, size_t(n) * 1024), read(d.pooled, size_t(n) / 4 * 256), read(s.draft_hidden, 4 * 8192)};
  }
};

// Drafts and reuse on one stage holding every layer and the draft layer, against the same stage without a store.
void drafted(const std::string& dir, int last, ragon::Glm53WeightFormat format, int chunk, bool low_head) {
  const int K = chunk == 2 ? 1 : 3;
  FaultStage st(dir, 0, last, chunk, kContext, format, -1, {}, K, true, low_head);
  std::printf("drafts, chunk %d, K %d: state %.1f MB, %zu bytes a position\n", chunk, K, st.reuse_state_bytes() / 1e6,
              st.reuse_kv_bytes());
  PrefixReuse reuse(st, size_t(512) << 20, kStride);
  Driver cached(st, nullptr, &reuse), cold(st, nullptr);
  GenerateConfig g;
  g.max_new = kNew;
  g.draft = uint32_t(K);
  const auto same_layers = [](const std::map<int, DraftBytes>& a, const std::map<int, DraftBytes>& b, uint32_t from, size_t n) {
    std::string wrong;
    for (uint32_t at = std::max(from, kStride); at <= n; at += kStride) {
      const auto x = a.find(int(at)), y = b.find(int(at));
      if (x == a.end() || y == b.end()) {
        wrong += " none at " + std::to_string(at);
        continue;
      }
      const auto first = [](const std::vector<uint8_t>& p, const std::vector<uint8_t>& q) {
        return size_t(std::mismatch(p.begin(), p.end(), q.begin()).first - p.begin());
      };
      if (x->second.rows != y->second.rows) wrong += " row " + std::to_string(first(x->second.rows, y->second.rows) / 1024) + " at " + std::to_string(at);
      if (x->second.keys != y->second.keys) wrong += " key " + std::to_string(first(x->second.keys, y->second.keys) / 256) + " at " + std::to_string(at);
      if (x->second.hidden != y->second.hidden) wrong += " hidden at " + std::to_string(at);
    }
    return wrong;
  };
  auto run = [&](const std::vector<uint32_t>& p, uint32_t want, const std::string& what) {
    st.layers.clear();
    const Answer a = cached.generate(p, g);
    const auto got = std::exchange(st.layers, {});
    const Answer b = cold.generate(p, g);
    const std::string wrong = same_layers(got, st.layers, want, p.size());
    bool same = a.end != Answer::End::kFailed && a.picks.size() == b.picks.size() && a.tokens == b.tokens;
    for (size_t i = 0; same && i < a.picks.size(); ++i) same = a.picks[i].digest == b.picks[i].digest;
    expect(same && a.reused == want && a.proposed == b.proposed && a.proposed.size() == size_t(a.steps) + 1 && wrong.empty() &&
               st.restored_whole,
           what + ": resumed at " + std::to_string(a.reused) + " (want " + std::to_string(want) + "), picks " +
               (same ? "bit-identical" : "DIFFER") + ", proposals " + (a.proposed == b.proposed ? "equal" : "DIFFER") +
               ", draft layer " + (wrong.empty() ? "bit-identical from there on" : "DIFFERS:" + wrong) +
               (a.why.empty() ? "" : " (" + a.why + ")"));
  };
  // Past 2,051 positions the draft layer's indexer chooses among pooled keys too. The cold run beside each prompt takes
  // the longest: chunks of 2 get every way to part from a stored prompt, not the shorter prompts and the failures.
  const auto a = tokens(2600, 11);
  run(a, 0, "a, 2,600 tokens (stores 512 .. 2,560)");
  run(spliced(a, 2560, 2700, 12), 2560, "parts from a at the point: the last row reads another token");
  const auto b = spliced(a, 2048, 2570, 13);
  run(b, 2048, "b parts from a at the point 512 before");
  run(spliced(b, 2565, 2600, 14), 2560, "a longer prompt after b, parting inside the group after the point");
  run(spliced(a, 2552, 2700, 15), 2048, "parts two groups before the point");
  run(spliced(a, 2557, 2700, 16), 2048, "parts inside the group before the point");
  if (chunk != 2) {
    const auto c = tokens(1024, 17);
    run(c, 0, "c, 1,024 tokens: ends at a point");
    run(c, 512, "c again: its last position always runs");
    run(spliced(c, 1024, 1100, 18), 1024, "longer than c");
    for (bool late : {false, true}) {
      (late ? st.fail_late : st.fail_restore) = true;
      run(a, 0, late ? "a, its restore fails at the end" : "a, its restore fails between the copies");
      expect(!st.fail_restore && !st.fail_late, "the restore was tried");
      run(a, 2560, "a after the failed restore");
    }
  }
#ifdef RAGON_FAIL_DEVICE_CALLS
  if (chunk != 2) {
    // Memory runs out at each device call of a restore, then of a store, until none is left to fail: oom each time, no
    // resume from a half restored prefix, a store that failed is empty, and the next conversation meets no stale error.
    run(a, 2560, "a before the device runs out of memory");
    for (const bool store : {false, true}) {
      const auto s = tokens(1024, 31);
      std::string wrong;
      int n = 0;
      const int launches = g_failed_launches, checks = g_failed_checks;
      for (;; ++n) {
        const int before = g_failed;
        (store ? st.oom_store : st.oom_restore) = n;
        const Answer f = cached.generate(store ? s : a, g);
        st.oom_store = st.oom_restore = -1;
        if (g_failed == before) break;
        if (f.end != Answer::End::kFailed || f.code != ragon::link::Code::kOom || !f.tokens.empty())
          wrong += " call " + std::to_string(n) + ": " + ragon::link::code_name(f.code) + " (" + f.why + ")";
        if (store && reuse.region_in_use()) wrong += " call " + std::to_string(n) + ": the store is not empty";
        const Answer next = cached.generate(store ? tokens(40, 32) : a, g);
        if (next.end == Answer::End::kFailed || next.reused != (store ? 0u : 2560u))
          wrong += " after call " + std::to_string(n) + ": resumed at " + std::to_string(next.reused) + " " + next.why;
      }
      // A restore's replay launches kernels, and its last check takes what no call returned: both have to fail once.
      if (!store && g_failed_launches == launches) wrong += " none of the replay's launches";
      if (!store && g_failed_checks == checks) wrong += " no last check";
      expect(n > 8 && wrong.empty(), std::string(store ? "a store" : "a restore") + " without device memory at each of its " +
                                         std::to_string(n) + " device calls: oom" + (wrong.empty() ? "" : "; WRONG:" + wrong));
    }
    run(a, 0, "a after the stores failed");
    run(a, 2560, "a again");
  }
#endif
  // Two conversations, their chunks interleaved: each point holds its own conversation's last hidden rows.
  const std::vector<uint32_t> two[2] = {tokens(1024, 21), tokens(1024, 22)};
  DraftState ds[2];
  const uint32_t ids[2] = {9001, 9002};
  for (int i : {0, 1}) {
    ds[i].k = uint32_t(K), ds[i].context = kContext, ds[i].prompt = two[i];
    st.open(ids[i]);
  }
  for (uint32_t at = 0; at < 1024; at += uint32_t(chunk)) {
    for (int i : {0, 1}) {
      st.run_tokens(ids[i], two[i].data() + at, uint32_t(chunk));
      uint32_t kept = 0;
      std::vector<uint32_t> drafts;
      head_answer(st, ids[i], ds[i], at, uint32_t(chunk), at + chunk == 1024, false, &kept, &drafts);
      reuse.after_run(ids[i], two[i], st.position(ids[i]));
    }
  }
  for (int i : {0, 1}) st.close(ids[i]);
  for (int i : {0, 1}) run(spliced(two[i], 1024, 1040, 23 + uint32_t(i)), 1024, "after interleaved conversation " + std::to_string(i + 1));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 5) {
    std::fprintf(stderr, "usage: ragon-glm53-reuse-check CKPT_DIR [bf16|w8 [CHUNK [2bit]]]\n");
    return 64;
  }
  const std::string dir = argv[1];
  try {
    const ragon::Glm53WeightFormat format = argc > 2 ? ragon::glm53_weight_format(argv[2]) : ragon::kGlm53DefaultWeights;
    const int last = ragon::Glm53Config::from_file(dir + "/config.json").layers - 1;
    if (argc > 3) {
      drafted(dir, last, format, std::stoi(argv[3]), argc > 4 && std::string(argv[4]) == "2bit");
      std::printf("%s\n", failures ? "FAIL" : "all ok");
      return failures ? 1 : 0;
    }
    const size_t budget = size_t(512) << 20;
    const size_t plain = Glm53StageModel::plan_bytes(dir, 0, last, kChunk, kContext, 1, format);
    const size_t with = ragon::advisor::plan_with_reuse(plain, budget);
    expect(with - plain == budget, "the memory plan counts the reuse store's budget (" +
                                       std::to_string(budget >> 20) + " MiB)");
    FaultStage st(dir, 0, last, kChunk, kContext, format);
    expect(st.reuse_align() == 4 && kStride % st.reuse_align() == 0,
           "states sit on whole groups of the indexer (align " + std::to_string(st.reuse_align()) + ")");
    std::printf("state %.1f MB, %zu bytes a position\n", st.reuse_state_bytes() / 1e6, st.reuse_kv_bytes());
    PrefixReuse reuse(st, budget, kStride);
    Driver cached(st, nullptr, &reuse), plain_driver(st, nullptr);
    GenerateConfig g;
    g.max_new = kNew;
    auto run = [&](const std::vector<uint32_t>& p, uint32_t want, const std::string& what) {
      const Answer a = cached.generate(p, g);
      const Answer b = plain_driver.generate(p, g);
      bool same = a.end != Answer::End::kFailed && a.picks.size() == b.picks.size() && a.tokens == b.tokens;
      for (size_t i = 0; same && i < a.picks.size(); ++i) same = a.picks[i].digest == b.picks[i].digest;
      expect(same && a.reused == want,
             what + ": resumed at " + std::to_string(a.reused) + " (want " + std::to_string(want) + "), " +
                 std::to_string(a.picks.size()) + " picks " + (same ? "bit-identical" : "DIFFER") +
                 " to the uncached run" + (a.why.empty() ? "" : " (" + a.why + ")"));
    };
    const auto a = tokens(2600, 1);
    run(a, 0, "a, 2,600 tokens (stores 512 .. 2,560)");
    const auto b = spliced(a, 2305, 2700, 2);
    run(b, 2048, "b shares 2,305 with a (inside a group of 4)");
    const auto d = spliced(b, 2600, 2700, 3);
    run(d, 2560, "d shares 2,600 with b: its group at 2,304 comes from b");
    run(b, 2560, "b again");
    st.fail_restore = true;
    run(b, 0, "b, its restore fails: read from 0");
    expect(!st.fail_restore, "the restore was tried");
    run(b, 2560, "b after the failed restore");
    run(spliced(a, 300, 900, 4), 0, "shares 300, below the first state");
    run(tokens(1200, 5), 0, "nothing shared");
  } catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 2;
  }
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
