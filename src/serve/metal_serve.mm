// ragon-serve on the Metal backend (the Mac node, BACKEND §8): the OpenAI-compatible HTTP surface of
// src/serve/main.cpp (Responses, chat completions, completions, models, health) over ragon::metal::Model.
//
//   ragon-serve --model DIR [--host 127.0.0.1] [--port 8000] [--served-model-name NAME] [--max-context N]
//               [--chunk C] [--keepalive-seconds N] [--repetition-detection P,p,R,K|off]
//               [--repetition-report incomplete|completed] [--api-key KEY] [--pretokenizer production|checkpoint]
//               [--draft DIR [--spec-block N] [--sparse-head-dir DIR]]
//
// The request handling is the CUDA serve's own (serve/api.hpp: parse_request, parse_responses_request,
// OutputParser, ResponseItems, StopScanner, RepetitionDetector, the context-overflow errors), and so are the
// response and event shapes; what differs is the engine and the HTTP layer:
// - one engine thread runs one request at a time (the Metal model holds one sequence). The sequence stays in the
//   model between requests: a prompt that extends it (an agent's next turn) feeds only the new tokens; any other
//   prompt starts over (the recurrent state cannot be rewound).
// - with --draft, greedy and sampled requests without penalties (top_k 0 or at most 64) decode speculatively:
//   the drafter (its sparse head from --sparse-head-dir, <draft>/sparse-head by default) drafts a block, the
//   target verifies it in one pass and the accepted rows are committed (Model::speculate).
// - otherwise plain greedy (temperature 0, no penalties) runs the GPU pick loop, two steps in flight
//   (Model::greedy_step); RAGON_METAL_SERVE_HOST_LOOP=1 forces the host loop. Anything else uses the serve's
//   sampler (core/sampling.hpp) on the host logits.
// - the HTTP layer is plain POSIX sockets, HTTP/1.1, one thread a connection, `Connection: close`. The engine
//   thread never writes to a socket: it appends to the request's outbox, which the connection thread drains, so a
//   slow client never stalls decoding; a failed write cancels the request.
// - Responses requests take `type: namespace` function tools (Codex's multi_agent_v1) as plain functions and
//   return their calls with the `namespace` field (parse_responses_request's `namespaces`). Hosted tools
//   (`web_search`) are not offered: the server has nothing to run them with.
// - n > 1, logprobs, images, adapters and structured output are refused or not supported (see the checks).
// RAGON_METAL_IGNORE_EOS=1 bans the end tokens (benchmarks only: the decode-speed recipe runs 400 tokens).

#import <Foundation/Foundation.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "backend/metal/model.hpp"
#include "core/sampling.hpp"
#include "serve/api.hpp"
#include "serve/metal_pages.hpp"
#include "tokenizer/tokenizer.hpp"

using ragon::SamplingParams;
using ragon::Tokenizer;
using ragon::metal::Model;
using ragon::metal::Queue;
using ragon::KvPool128;
using namespace ragon::serve;

namespace {

// A request the paged KV pool cannot hold now (eng-metal-paged S2): HTTP 503 with Retry-After.
constexpr const char* kKvPoolFull = "kv_pool_full";

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------------------------------------------------------
// HTTP

struct HttpRequest {
  std::string method, path, body;
  std::map<std::string, std::string> headers;  // lower-case names
};

const char* reason_of(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 415: return "Unsupported Media Type";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
  }
}

std::string head_of(int status, const std::string& content_type, long length, const std::string& extra = "") {
  std::string h = "HTTP/1.1 " + std::to_string(status) + " " + reason_of(status) + "\r\nContent-Type: " + content_type +
                  "\r\nConnection: close\r\n" + extra;
  if (length >= 0) h += "Content-Length: " + std::to_string(length) + "\r\n";
  else h += "Cache-Control: no-cache\r\n";
  return h + "\r\n";
}

std::string json_response(int status, const json& body, const std::string& extra = "") {
  const std::string b = dump_json(body);
  return head_of(status, "application/json", long(b.size()), extra) + b;
}

bool write_all(int fd, const char* p, size_t n) {
  while (n) {
    const ssize_t w = ::write(fd, p, n);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    p += w;
    n -= size_t(w);
  }
  return true;
}
bool write_all(int fd, const std::string& s) { return write_all(fd, s.data(), s.size()); }

constexpr size_t kMaxBody = 64u << 20;

// Reads one request. Returns false on a closed or malformed connection; sets `status` for a refusal to send.
bool read_request(int fd, HttpRequest& r, int& status) {
  std::string buf;
  char tmp[65536];
  size_t end = std::string::npos;
  while ((end = buf.find("\r\n\r\n")) == std::string::npos) {
    if (buf.size() > (1u << 20)) return status = 413, false;
    const ssize_t n = ::read(fd, tmp, sizeof tmp);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    buf.append(tmp, size_t(n));
  }
  const size_t line_end = buf.find("\r\n");
  const std::string line = buf.substr(0, line_end);
  const size_t s1 = line.find(' '), s2 = line.find(' ', s1 + 1);
  if (s1 == std::string::npos || s2 == std::string::npos) return status = 400, false;
  r.method = line.substr(0, s1);
  r.path = line.substr(s1 + 1, s2 - s1 - 1);
  if (const size_t q = r.path.find('?'); q != std::string::npos) r.path.resize(q);
  for (size_t p = line_end + 2; p < end;) {
    const size_t e = buf.find("\r\n", p);
    const std::string h = buf.substr(p, e - p);
    p = e + 2;
    const size_t c = h.find(':');
    if (c == std::string::npos) continue;
    std::string name = h.substr(0, c), value = h.substr(c + 1);
    for (char& ch : name) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    value.erase(0, value.find_first_not_of(" \t"));
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) value.pop_back();
    r.headers[name] = value;
  }
  if (r.headers.count("transfer-encoding")) return status = 400, false;  // clients here send Content-Length
  if (auto ce = r.headers.find("content-encoding"); ce != r.headers.end() && ce->second != "identity")
    return status = 415, false;
  size_t length = 0;
  if (auto cl = r.headers.find("content-length"); cl != r.headers.end()) length = std::strtoull(cl->second.c_str(), nullptr, 10);
  if (length > kMaxBody) return status = 413, false;
  if (auto ex = r.headers.find("expect"); ex != r.headers.end() && length > 0) write_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
  r.body = buf.substr(end + 4);
  while (r.body.size() < length) {
    const ssize_t n = ::read(fd, tmp, std::min(sizeof tmp, length - r.body.size()));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    r.body.append(tmp, size_t(n));
  }
  r.body.resize(length);
  return true;
}

json error_body(const std::string& msg, const std::string& type, const std::string& code = "") {
  json e = {{"message", msg}, {"type", type}};
  if (!code.empty()) e["code"] = code;
  return json{{"error", e}};
}
std::string error_type(const std::string& code) {
  return code == kContextLengthExceeded ? "invalid_request_error" : "server_error";
}
int error_status(const std::string& code) { return code == kContextLengthExceeded ? 400 : code == kKvPoolFull ? 503 : 500; }
std::string error_response(const std::string& msg, const std::string& code) {
  return json_response(error_status(code), error_body(msg, error_type(code), code),
                       code == kKvPoolFull ? "Retry-After: 5\r\n" : "");
}

// What the engine thread writes for one request, drained by its connection thread.
struct Outbox {
  std::mutex mu;
  std::condition_variable cv;
  std::string buf;
  bool closed = false;
  bool wrote = false;  // the engine has written (keep-alives stop)
  // A stream's head (status line, first events) waits here until something else is written, so a request refused
  // before it starts (paged KV, eng-metal-paged S2) still gets its HTTP status; a keep-alive sends it.
  std::string head;
  void put_head(const std::string& s) {
    std::lock_guard<std::mutex> l(mu);
    head += s;
  }
  // The response `r` instead of the held head; false when the head went out already.
  bool refuse(const std::string& r) {
    {
      std::lock_guard<std::mutex> l(mu);
      if (head.empty()) return false;
      head.clear();
      buf += r;
    }
    cv.notify_one();
    return true;
  }
  void put(const std::string& s, bool from_engine = true) {
    {
      std::lock_guard<std::mutex> l(mu);
      buf += head;
      head.clear();
      buf += s;
      wrote = wrote || from_engine;
    }
    cv.notify_one();
  }
  void close() {
    {
      std::lock_guard<std::mutex> l(mu);
      closed = true;
    }
    cv.notify_one();
  }
};

// ---------------------------------------------------------------------------------------------------------------
// The engine

struct Sink {
  std::function<void(const std::string&)> text;
  std::function<void(const std::string& finish, int prompt_tokens, int completion_tokens, int cached, int reasoning)> done;
  std::function<void(const std::string& msg, const std::string& code)> error;
};

struct Job {
  Request req;
  std::vector<int> prompt;
  Sink sink;
  std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
  // Set once the engine took the request (paged KV: its pages were found). Keep-alives wait for it, so a stream's
  // head is still unsent when the request is refused and the refusal is an HTTP 503 (eng-metal-paged S2).
  std::shared_ptr<std::atomic<bool>> admitted = std::make_shared<std::atomic<bool>>(false);
  std::string route;
};

struct Specials {
  int think_end = -1, im_start = -1, im_end = -1, newline = -1, blank_line = -1;
};

class Engine {
 public:
  Engine(Model& m, const Tokenizer& tok, Specials sp, int max_ctx, int chunk, bool ignore_eos, int spec_block)
      : m_(m), tok_(tok), sp_(sp), max_ctx_(max_ctx), chunk_(chunk), spec_block_(m.has_draft() ? spec_block : 0) {
    sl_.resize(size_t(std::max(1, m.slots())));
    for (MetalSlot& s : sl_) s.snap_pos.assign(size_t(m.snaps()), -1), s.snap_used.assign(size_t(m.snaps()), 0);
    stop_ids_ = m.eos_ids;
    if (sp.im_end >= 0 && std::find(stop_ids_.begin(), stop_ids_.end(), sp.im_end) == stop_ids_.end())
      stop_ids_.push_back(sp.im_end);
    if (ignore_eos) banned_ = stop_ids_;
    busy_.assign(sl_.size(), 0);
    if (m.paged()) {
      pages_ = std::make_unique<SlotPages>(*m.kv_pool(), [this](int s) -> std::vector<int>& { return m_.kv_table(s); });
      kv_gauges();
    }
    // One worker a session slot (eng-metal-sessions-2): up to slots() requests run at once, taking turns on the
    // model step by step (take/give/yield below); with one slot this is the old single request loop.
    for (size_t i = 0; i < sl_.size(); ++i) workers_.emplace_back([this] { loop(); });
  }
  int max_context() const { return max_ctx_; }
  bool paged() const { return pages_ != nullptr; }
  // The paged KV's counters and gauges (Prometheus text; empty without --paged-kv).
  std::string kv_metrics() const {
    if (!pages_) return "";
    char b[640];
    std::snprintf(b, sizeof b,
                  "# TYPE kv_pages_free gauge\nkv_pages_free %d\n# TYPE kv_pages_pending gauge\nkv_pages_pending %d\n"
                  "# TYPE kv_pages_evicted_total counter\nkv_pages_evicted_total %ld\n"
                  "# TYPE kv_sessions_evicted_total counter\nkv_sessions_evicted_total %ld\n"
                  "# TYPE kv_admission_refused_total counter\nkv_admission_refused_total %ld\n",
                  kv_free_.load(), kv_pending_.load(), kv_pages_evicted_.load(), kv_sessions_evicted_.load(),
                  kv_refused_.load());
    return b;
  }
  void submit(std::shared_ptr<Job> j) {
    {
      std::lock_guard<std::mutex> l(mu_);
      q_.push_back(std::move(j));
    }
    cv_.notify_one();
  }

 private:
  void loop() {
    for (;;) {
      std::shared_ptr<Job> j;
      {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return !q_.empty(); });
        j = std::move(q_.front());
        q_.pop_front();
      }
      @autoreleasepool {
        take();
        int slot = -1;
        try {
          run(*j, slot);
        } catch (const std::exception& e) {
          m_.spec_drop();
          if (slot >= 0) forget(slot, 0);  // the slot's sequence is unknown now
          std::fprintf(stderr, "request failed: %s\n", e.what());
          j->sink.error(e.what(), "server_error");
        }
        if (slot >= 0) busy_[size_t(slot)] = 0;
        give();
      }
    }
  }

  int pick(const std::vector<int>& out, const SamplingParams& sp, std::mt19937_64& rng) {
    const float* lg = m_.logits();
    const int V = m_.vocab();
    if (sp.temperature <= 0.f && sp.presence_penalty == 0.f && sp.repetition_penalty == 1.f) {
      int best = -1;
      float v = -INFINITY;
      for (int i = 0; i < V; ++i) {
        if (!(lg[i] > v)) continue;
        if (!banned_.empty() && std::find(banned_.begin(), banned_.end(), i) != banned_.end()) continue;
        v = lg[i];
        best = i;
      }
      if (best < 0 || !std::isfinite(v)) throw ragon::NonFiniteLogits();
      return best;
    }
    if (banned_.empty()) return ragon::sample_logits(std::span<const float>(lg, size_t(V)), sp, out, rng);
    row_.assign(lg, lg + V);
    for (int b : banned_) row_[size_t(b)] = -1e30f;  // finite: the sampler refuses non-finite logits
    return ragon::sample_logits(row_, sp, out, rng);
  }

  void run(Job& j, int& run_slot) {
    const Request& req = j.req;
    const int P = int(j.prompt.size());
    if (j.cancelled->load()) return;
    if (P == 0) throw std::invalid_argument("the prompt is empty");
    if (exceeds_context(size_t(P), max_ctx_)) {  // behind the handler's own check
      j.sink.error(context_overflow_message(size_t(P), max_ctx_), kContextLengthExceeded);
      return;
    }
    std::vector<uint32_t> ids(j.prompt.begin(), j.prompt.end());
    // The start (eng-metal-sessions-1, serve/metal_pages.hpp choose_slot): extend a slot's sequence, restore a
    // snapshot in place or into another slot (a fork), or a new sequence. Snapshots are taken where the prompt starts
    // feeding (the branch point of later forks), where its last turn header starts and where it ends.
    const double tp = now_s();
    const SlotChoice ch = choose_slot(sl_, busy_, ids);
    const int bs = ch.bs, bk = ch.bk, ts = ch.ts;
    size_t reuse = ch.reuse;
    if (ts < 0) throw std::logic_error("no free session slot");  // one worker a slot: cannot happen
    if (bs >= 0 && bk < 0 && ts != bs) throw std::logic_error("extend outside the slot");
    run_slot = ts;
    busy_[size_t(ts)] = 1;
    cs_ = ts;
    m_.use_slot(ts);
    // Paged KV (eng-metal-paged S2): the pages the prompt takes are found before anything is fed, evicting parked
    // slots when the pool is short; a request they cannot cover is refused (HTTP 503 with Retry-After).
    const int donor = bs >= 0 && bk >= 0 && ts != bs ? bs : -1;
    if (pages_ && !admit(ts, bs, int(reuse), P, donor)) {
      kv_refused_.fetch_add(1);
      std::fprintf(stderr, "[%s] refused: the KV pool cannot hold a prompt of %d (reused %zu): %d free, %d pending\n",
                   j.route.c_str(), P, reuse, m_.kv_pool()->free_pages(), m_.kv_pool()->pending_pages());
      kv_gauges();
      j.sink.error("the KV memory is in use by running requests; retry shortly", kKvPoolFull);
      return;
    }
    j.admitted->store(true);
    MetalSlot& slot = sl_[size_t(ts)];
    slot.used = ++tick_;
    slot.stale = false;
    std::vector<uint32_t>& fed_ = slot.fed;
    const char* how = "new";
    double copy_s = 0;
    if (bs >= 0 && bk < 0) {
      how = "extend";
      forget(ts, int(reuse));
      if (m_.snaps() > 0) save_snap(int(reuse));
    } else if (bs >= 0) {
      const double tc = now_s();
      if (ts != bs) {
        how = "fork";
        forget(ts, 0);
        if (!pages_) m_.copy_kv(bs, int(reuse));
      } else {
        how = "restore";
        forget(ts, int(reuse));
      }
      m_.snap_load(bs, bk);
      sl_[size_t(bs)].snap_used[size_t(bk)] = ++tick_;
      copy_s = now_s() - tc;
    } else {
      forget(ts, 0);
    }
    if (pages_) map_prompt(ts, int(reuse), P, donor);
    // the kept prefix stays in fed_ while the rest feeds: a request that runs meanwhile may fork from it
    fed_.assign(ids.begin(), ids.begin() + std::ptrdiff_t(reuse));
    // A snapshot also where the last turn header starts: the next request re-renders this turn's answer (its
    // thinking dropped), so its common prefix with this prompt ends inside the header, short of P.
    int mid = P;
    if (m_.snaps() > 0 && sp_.im_start >= 0)
      for (int i = P - 1; i > int(reuse) && i >= P - 64; --i)
        if (ids[size_t(i)] == uint32_t(sp_.im_start)) {
          mid = i;
          break;
        }
    if (reuse) {
      feed(ids.data(), int(reuse), mid);
    } else {
      m_.reset();
      m_.prefill(ids.data(), mid);
    }
    if (mid < P) {
      save_snap(mid);
      feed(ids.data(), mid, P);
    }
    fed_ = ids;
    if (m_.snaps() > 0 && size_t(P) > reuse) save_snap(P);
    const double prefill_s = now_s() - tp;

    const int ctx_left = max_ctx_ - P;
    const int limit = req.max_tokens > 0 ? std::min(req.max_tokens, ctx_left) : ctx_left;
    ragon::StreamDecoder dec(tok_);
    StopScanner stops(req.stop);
    std::optional<RepetitionDetector> repeat;
    if (req.repetition.on()) repeat.emplace(req.repetition);
    std::mt19937_64 rng(req.sampling.seed ? req.sampling.seed : std::random_device{}());
    std::vector<int> out;
    std::string finish = "length";
    bool in_think = req.reasoning;
    int newlines_after_think = 0, reasoning = 0, produced = 0;
    bool kv_short = false;  // paged KV: a step found no page, the stream ends with finish_reason length
    const double td = now_s();
    int steps = 0;
    // accept(t): one produced token through the stop ids, the think accounting, the stop strings and the
    // repetition detector; false ends the request (finish says why).
    auto accept = [&](int t) -> bool {
      if (j.cancelled->load()) {
        finish = "cancelled";
        return false;
      }
      if (std::find(stop_ids_.begin(), stop_ids_.end(), t) != stop_ids_.end()) {
        finish = "stop";
        return false;
      }
      ++produced;
      out.push_back(t);
      if (in_think) {
        ++reasoning;
        if (t == sp_.think_end) {
          in_think = false;
          newlines_after_think = 2;
        }
      } else if (newlines_after_think > 0) {
        if (t == sp_.blank_line && newlines_after_think == 2) {
          ++reasoning;
          newlines_after_think = 0;
        } else if (t == sp_.newline) {
          ++reasoning;
          --newlines_after_think;
        } else {
          newlines_after_think = 0;
        }
      }
      const std::string ready = stops.push(dec.push(t));
      if (!ready.empty()) j.sink.text(ready);
      if (stops.stopped()) {
        finish = "stop";
        return false;
      }
      if (repeat && repeat->push(t)) {
        finish = "repetition";
        return false;
      }
      return produced < limit;
    };
    const SamplingParams& spm = req.sampling;
    bool host_loop = false;
    const bool gpu_greedy = spm.temperature <= 0.f && spm.presence_penalty == 0.f && spm.repetition_penalty == 1.f &&
                            banned_.size() <= 8 && !std::getenv("RAGON_METAL_SERVE_HOST_LOOP");
    int t = pick(out, spm, rng);
    long spec_steps = 0, spec_tokens = 0;  // this request's (the model's counters run over every slot)
    // Speculation as core's can_speculate allows it: no penalties (they need the whole vocabulary), and greedy or
    // a top-k of at most 64 (the accept step builds the target's distribution from each row's top-k logits).
    const bool spec = spec_block_ > 0 && spm.presence_penalty == 0.f && spm.repetition_penalty == 1.f &&
                      banned_.size() <= 8 && (spm.temperature <= 0.f || (spm.top_k > 0 && spm.top_k <= 64));
    Model::SpecSampling smp;
    smp.temperature = spm.temperature;
    smp.top_p = spm.top_p;
    smp.min_p = spm.min_p;
    smp.top_k = spm.top_k;
    smp.rng = &rng;
    const Model::SpecSampling* sampled = spm.temperature > 0.f ? &smp : nullptr;
    if (spec) {
      // Speculative decode: the drafter drafts spec_block_ rows from the last token, the target verifies them in
      // one forward; greedy keeps the longest matching prefix plus the target's own next token (the same ids as
      // plain greedy decode), sampling accepts by the standard rule (Model::speculate). Only the rows up to a stop are
      // committed, so fed_ holds exactly the rows the model has taken.
      uint32_t buf[16];
      bool more = accept(t);
      while (more) {
        yield(ts);  // between steps the slot is whole (spec_commit has run): another request may take a step
        const int pos = int(fed_.size());
        if (pos + spec_block_ > max_ctx_ || !step_room(pos, pos + spec_block_)) {  // no room for a block: one step
          if (!step_room(pos, pos + 1)) {
            finish = "length";
            kv_short = true;
            break;
          }
          const uint32_t u = uint32_t(t);
          m_.forward(&u, 1, pos, false);
          fed_.push_back(u);
          ++steps;
          t = pick(out, spm, rng);
          more = accept(t);
          continue;
        }
        // deferred commit: a stop inside the block commits only the rows up to it, so the sequence the slot keeps
        // is the prompt and the kept tokens (the next turn's prompt extends it)
        const int n = m_.speculate(uint32_t(t), pos, spec_block_, banned_, buf, sampled, true);
        if (n < 0) {
          fed_.clear();
          throw ragon::NonFiniteLogits();
        }
        const uint32_t anchor = uint32_t(t);
        int k = n;
        for (int i = 0; i < n && more; ++i) {
          t = int(buf[i]);
          more = accept(t);
          if (!more) k = i + 1;
        }
        m_.spec_commit(k);
        ++spec_steps;
        spec_tokens += k;
        fed_.push_back(anchor);
        for (int i = 0; i + 1 < k; ++i) fed_.push_back(buf[i]);
        ++steps;
      }
    } else if (gpu_greedy && !contended()) {
      // The GPU picks each next id itself (Model::greedy_step), two steps in flight: step k feeds the token
      // produced last at position fed_.size() and leaves the next id in greedy_out(k). The host handles token k
      // while step k+1 runs, and encodes step k+2 only once token k is accepted, so a stop leaves exactly one step
      // in flight; that step's input (the stopping token) is then part of the model's sequence, and fed_ says so.
      if (accept(t)) {
        const int base = int(fed_.size());
        const int nsteps = limit - produced;  // step k produces token produced+k+1
        m_.greedy_begin(uint32_t(t), banned_, nsteps);
        int enq = 0;
        auto enqueue = [&] {
          if (kv_short) return;
          if (!step_room(base + enq, base + enq + 1)) {  // no page for it: the stream ends after the steps in flight
            kv_short = true;
            return;
          }
          m_.greedy_step(base + enq);
          ++enq;
        };
        enqueue();
        if (nsteps > 1) enqueue();
        uint32_t fed_tok = uint32_t(t);  // the input of the oldest unfinished step
        for (int k = 0;; ++k) {
          if (k >= enq) {
            finish = "length";
            break;
          }
          m_.greedy_wait(k);
          fed_.push_back(fed_tok);
          ++steps;
          const uint32_t* o = m_.greedy_out(k);
          const float top = std::bit_cast<float>(o[1]);
          if (!std::isfinite(top)) {
            if (enq > k + 1) m_.greedy_wait(k + 1);
            fed_.clear();
            throw ragon::NonFiniteLogits();
          }
          t = int(o[0]);
          fed_tok = uint32_t(t);
          const bool more = accept(t);
          if (!more) {
            if (enq > k + 1) {  // the step that took t as its input
              m_.greedy_wait(k + 1);
              fed_.push_back(fed_tok);
            }
            break;
          }
          if (contended() && enq > k + 1) {
            // another request waits: drain the step in flight (its input t is accepted) and go on one host step at
            // a time, which can yield between steps; the pipeline is the model's, not the slot's
            m_.greedy_wait(k + 1);
            fed_.push_back(fed_tok);
            ++steps;
            const uint32_t* o1 = m_.greedy_out(k + 1);
            if (!std::isfinite(std::bit_cast<float>(o1[1]))) {
              fed_.clear();
              throw ragon::NonFiniteLogits();
            }
            t = int(o1[0]);
            host_loop = true;
            break;
          }
          if (enq < nsteps) enqueue();
        }
      }
    } else {
      host_loop = true;
    }
    if (host_loop) {
      while (accept(t)) {
        yield(ts);
        if (!step_room(int(fed_.size()), int(fed_.size()) + 1)) {
          finish = "length";
          kv_short = true;
          break;
        }
        const uint32_t u = uint32_t(t);
        m_.forward(&u, 1, int(fed_.size()), false);
        fed_.push_back(u);
        ++steps;
        t = pick(out, spm, rng);
      }
    }
    const double decode_s = now_s() - td;
    if (finish == "cancelled") {
      std::fprintf(stderr, "[%s] cancelled after %d tokens\n", j.route.c_str(), produced);
      return;
    }
    if (!stops.stopped()) {
      std::string rest = stops.push(dec.flush());
      if (!stops.stopped()) rest += stops.finish();
      if (!rest.empty()) j.sink.text(rest);
    }
    char spec_note[96] = "";
    if (spec_steps > 0)
      std::snprintf(spec_note, sizeof spec_note, " (speculative: %.2f tokens a step)",
                    double(spec_tokens) / double(spec_steps));
    std::fprintf(stderr,
                 "[%s] prompt %d reused %zu prefill %d tok in %.3f s (%.0f tok/s) | out %d (reasoning %d) steps %d%s in "
                 "%.3f s = %.2f tok/s | finish %s | slot %d %s%s\n",
                 j.route.c_str(), P, reuse, P - int(reuse), prefill_s, prefill_s > 0 ? (P - reuse) / prefill_s : 0.0,
                 produced, reasoning, steps, spec_note, decode_s, produced > 0 ? produced / decode_s : 0.0,
                 finish.c_str(), ts, how, copy_note(copy_s).c_str());
    if (kv_short) std::fprintf(stderr, "[%s] ended: no KV page for the next step\n", j.route.c_str());
    if (pages_) kv_gauges();
    if (std::getenv("RAGON_METAL_MEMLOG")) m_.mem_log("after a request");
    std::fflush(stderr);
    j.sink.done(finish, P, produced, int(reuse), reasoning);
  }

  Model& m_;
  const Tokenizer& tok_;
  Specials sp_;
  int max_ctx_, chunk_, spec_block_;
  std::vector<int> stop_ids_, banned_;
  // ids[from, to) into the model at their positions, chunk_ tokens a forward. A piece shorter than the matmul path's
  // 64 rows (a new turn, a fork's instruction) runs as 8-row forwards: the 2..8-row GEMV reads each weight once for
  // 8 rows, the GEMV over 9..63 rows once a row (RAGON_METAL_FEED8=0: one forward).
  // A feed of 64 rows or more lets a waiting request take a step once it has held the model kFeedHold seconds (a
  // fork's short instruction runs to its first token at once).
  void feed(const uint32_t* ids, int from, int to) {
    const int me = cs_;
    for (int s = from; s < to;) {
      int n = std::min(chunk_, to - s);
      if (feed8_ && n > 8 && n < 64) n = 8;
      m_.forward(ids + s, n, s, false);
      s += n;
      if (s < to && to - from >= 64 && contended() && now_s() - held_since_ > kFeedHold) yield(me);
    }
  }
  static constexpr double kFeedHold = 0.5;
  // Turns on the model (eng-metal-sessions-2): each worker runs one request in its own slot and holds the model
  // while it encodes; the holder is the front of turns_ (first come, first served). A decode step ends with the slot
  // whole (spec_commit flushed, fed_ updated), so between steps the holder passes the model on when someone waits and
  // queues again behind it; a lone request never hands off (one atomic load a step).
  void take() {
    std::unique_lock<std::mutex> l(tm_);
    const long me = ++tnext_;
    turns_.push_back(me);
    nturn_.fetch_add(1);
    tcv_.wait(l, [&] { return turns_.front() == me; });
    held_since_ = now_s();
  }
  void give() {
    {
      std::lock_guard<std::mutex> l(tm_);
      turns_.pop_front();
      nturn_.fetch_sub(1);
    }
    tcv_.notify_all();
  }
  bool contended() const { return nturn_.load(std::memory_order_relaxed) > 1; }
  // The holder of slot ts lets the waiting requests take their turns, then takes ts back.
  void yield(int ts) {
    if (!contended()) return;
    give();
    take();
    cs_ = ts;
    m_.use_slot(ts);
  }
  std::mutex tm_;
  std::condition_variable tcv_;
  std::deque<long> turns_;
  long tnext_ = 0;
  std::atomic<int> nturn_{0};
  double held_since_ = 0;
  std::vector<char> busy_;  // a slot a running request owns: never a target, but a fork may copy its kept prefix
  std::vector<std::thread> workers_;
  const bool feed8_ = !std::getenv("RAGON_METAL_FEED8") || std::atoi(std::getenv("RAGON_METAL_FEED8")) != 0;
  std::vector<MetalSlot> sl_;
  int cs_ = 0;  // the slot of the running request
  long tick_ = 0;
  // Slot s writes from position from on: its snapshots past from no longer hold (from 0: none does).
  void forget(int s, int from) {
    MetalSlot& sl = sl_[size_t(s)];
    if (from == 0) sl.fed.clear();
    for (int& p : sl.snap_pos)
      if (p > from || from == 0) p = -1;
  }
  // The current slot's state at pos into a free snapshot, else the one used longest ago.
  void save_snap(int pos) {
    MetalSlot& sl = sl_[size_t(cs_)];
    size_t k = 0;
    long best = LONG_MAX;
    for (size_t i = 0; i < sl.snap_pos.size(); ++i) {
      if (sl.snap_pos[i] == pos) return;  // already there
      const long u = sl.snap_pos[i] < 0 ? -1 : sl.snap_used[i];
      if (u < best) best = u, k = i;
    }
    m_.snap_save(int(k));
    sl.snap_pos[k] = pos;
    sl.snap_used[k] = ++tick_;
  }
  // Paged KV (eng-metal-paged S2; scratch/reports/eng-metal-paged-design.md sections 5-6). pages_: the slots' tables in
  // the model's pool (null: the flat per-slot KV).
  std::unique_ptr<SlotPages> pages_;
  std::atomic<long> kv_refused_{0}, kv_pages_evicted_{0}, kv_sessions_evicted_{0};
  std::atomic<int> kv_free_{0}, kv_pending_{0};
  void kv_gauges() {
    kv_free_.store(m_.kv_pool()->free_pages());
    kv_pending_.store(m_.kv_pool()->pending_pages());
  }
  // A reclaim's eviction of parked slot s: whole (its sequence and snapshots gone) or its KV past its last snapshot
  // (only a snapshot resumes it now).
  void evicted(int s, bool whole) {
    MetalSlot& sl = sl_[size_t(s)];
    if (whole) {
      forget(s, 0);
      kv_sessions_evicted_.fetch_add(1);
    } else {
      sl.fed.resize(std::min(sl.fed.size(), size_t(last_snap(sl))));
      sl.stale = true;
    }
  }
  // Makes room for need(gone) pages, the slots in `keep` and every running one kept; drains the queued steps when
  // the room is in released pages. False: not even evicting every parked slot makes it.
  bool make_room(const std::function<int(const KvPool128::Refs*)>& need, const std::vector<int>& keep) {
    KvPool128& pool = *m_.kv_pool();
    const int before = pool.free_pages() + pool.pending_pages();
    const double t0 = now_s();
    const bool ok = need(nullptr) <= pages_->have() ||
                    pages_->reclaim(need, sl_, busy_, keep, [&](int s, bool whole) { evicted(s, whole); });
    const int gained = pool.free_pages() + pool.pending_pages() - before;
    if (gained > 0) kv_pages_evicted_.fetch_add(gained);
    if (ok && need(nullptr) > pool.free_pages()) m_.kv_drain();
    if (gained > 0)
      std::fprintf(stderr, "kv reclaim: %d pages in %.1f ms (%d free, %d pending)\n", gained, (now_s() - t0) * 1e3,
                   pool.free_pages(), pool.pending_pages());
    kv_gauges();
    return ok && need(nullptr) <= pool.free_pages();
  }
  // Admission into slot ts (nothing changed yet): room for the prompt, keeping ts and the slot it resumes from.
  bool admit(int ts, int bs, int reuse, int P, int donor) {
    std::vector<int> keep = {ts};
    if (bs >= 0) keep.push_back(bs);
    return make_room([&](const KvPool128::Refs* gone) { return pages_->admit_need(ts, reuse, P, donor, gone); }, keep);
  }
  // The admitted prompt's pages: the donor's below reuse, new ones for the rest and the first decode position.
  void map_prompt(int ts, int reuse, int P, int donor) {
    pages_->admit(ts, reuse, P, donor);
    if (!m_.kv_room(reuse, P + 1)) {
      m_.kv_drain();
      if (!m_.kv_room(reuse, P + 1)) throw std::logic_error("paged KV: an admitted prompt found no pages");
    }
    kv_gauges();
  }
  // Pages for a decode step writing [from, to) of the running slot; false: none even after reclaim (the stream
  // ends with finish_reason length, its pages kept).
  bool step_room(int from, int to) {
    if (!pages_ || m_.kv_room(from, to)) return true;
    const std::vector<int>& t = m_.kv_table(cs_);
    KvPool128& pool = *m_.kv_pool();
    return make_room([&](const KvPool128::Refs* gone) { return pool.needed(t, from, to, gone); }, {cs_}) &&
           m_.kv_room(from, to);
  }
  static std::string copy_note(double s) {
    if (s <= 0) return "";
    char b[48];
    std::snprintf(b, sizeof b, " (state copy %.1f ms)", s * 1e3);
    return b;
  }
  std::vector<float> row_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> q_;
};

// ---------------------------------------------------------------------------------------------------------------
// The server

struct Server {
  Engine* engine = nullptr;
  const Tokenizer* tok = nullptr;
  std::string model_name, model_dir, api_key;
  RepetitionDetection repetition = kRepetitionDefault;
  bool repetition_completed = false;
  int keepalive_ms = 15000;
  long started = std::time(nullptr);
};

// Drains the job's outbox to the socket until the engine closes it; keep-alives while the engine has not written.
void pump(int fd, Outbox& box, Job& job, int keepalive_ms, const std::function<void()>& keepalive) {
  for (;;) {
    std::string chunk;
    bool closed = false, tick = false;
    {
      std::unique_lock<std::mutex> l(box.mu);
      const bool ready = keepalive_ms > 0
                             ? box.cv.wait_for(l, std::chrono::milliseconds(keepalive_ms), [&] { return !box.buf.empty() || box.closed; })
                             : (box.cv.wait(l, [&] { return !box.buf.empty() || box.closed; }), true);
      chunk.swap(box.buf);
      closed = box.closed;
      tick = !ready && !box.wrote;
    }
    if (!chunk.empty() && !write_all(fd, chunk)) {
      job.cancelled->store(true);
      return;
    }
    if (closed) return;
    if (tick && keepalive) keepalive();
  }
}

void handle_generate(Server& S, int fd, const HttpRequest& hr, const std::string& route) {
  const bool responses = route == "responses", chat = route == "chat";
  auto job = std::make_shared<Job>();
  job->route = route;
  try {
    const json body = json::parse(hr.body);
    job->req = responses ? parse_responses_request(body, false, true) : parse_request(body, chat, false);
    Request& q = job->req;
    if (q.n != 1) throw std::invalid_argument("n > 1 is not supported on the Metal backend");
    if (q.logprobs) throw std::invalid_argument("logprobs are not supported on the Metal backend");
    if (!q.image_urls.empty()) throw std::invalid_argument("images are not supported on the Metal backend");
    q.repetition = resolve_repetition(q, S.repetition);
    job->prompt = q.prompt_ids.empty() ? S.tok->encode(q.prompt_text) : q.prompt_ids;
    for (int t : job->prompt)
      if (t < 0 || t >= S.tok->vocab_size())
        throw std::invalid_argument("prompt token " + std::to_string(t) + " is outside the vocabulary");
  } catch (const std::exception& e) {
    write_all(fd, json_response(400, error_body(e.what(), "invalid_request_error")));
    return;
  }
  const Request req = job->req;
  const std::string model = req.model.empty() ? S.model_name : req.model;
  const long created = std::time(nullptr);
  const int max_ctx = S.engine->max_context();
  auto box = std::make_shared<Outbox>();
  std::function<void()> keepalive;

  if (responses) {
    struct State {
      std::mutex mu;  // the engine's sink calls and the connection thread's keep-alive
      long seq = 0;
      std::shared_ptr<Outbox> box;
      bool stream = false;
      std::optional<OutputParser> parser;
      std::optional<ResponseItems> items;
      std::string id = new_id("resp_");
      void emit(const std::string& type, json payload, bool from_engine = true, bool held = false) {
        if (!stream) return;
        payload["type"] = type;
        payload["sequence_number"] = seq++;
        const std::string e = "event: " + type + "\ndata: " + dump_json(payload) + "\n\n";
        if (held) box->put_head(e);
        else box->put(e, from_engine);
      }
    };
    auto st = std::make_shared<State>();
    st->box = box;
    st->stream = req.stream;
    st->parser.emplace(req.reasoning, req.tools);
    st->items.emplace(req.custom_tools, [st](const std::string& type, json payload) { st->emit(type, std::move(payload)); });
    st->items->set_namespaces(req.tool_namespaces);
    auto response_obj = [st, created, model](const std::string& status) {
      return json{{"id", st->id}, {"object", "response"}, {"created_at", created}, {"status", status},
                  {"model", model}, {"output", st->items->output()}, {"tools", json::array()}};
    };
    auto fail = [=](const std::string& msg, const std::string& code) {
      std::lock_guard<std::mutex> l(st->mu);
      if (code == kKvPoolFull && req.stream && box->refuse(error_response(msg, code))) {
        box->close();
        return;
      }
      if (req.stream) {
        json failed = response_obj("failed");
        failed["error"] = {{"code", code}, {"message", msg}};
        st->emit("response.failed", {{"response", failed}});
      } else {
        box->put(error_response(msg, code));
      }
      box->close();
    };
    if (req.stream) box->put_head(head_of(200, "text/event-stream", -1));
    st->emit("response.created", {{"response", response_obj("in_progress")}}, false, true);
    if (exceeds_context(job->prompt.size(), max_ctx)) {
      fail(context_overflow_message(job->prompt.size(), max_ctx), kContextLengthExceeded);
    } else {
      job->sink.text = [st](const std::string& piece) {
        std::lock_guard<std::mutex> l(st->mu);
        st->items->deliver(st->parser->push(piece));
      };
      job->sink.error = fail;
      const bool repetition_completed = S.repetition_completed;
      job->sink.done = [=](const std::string& finish, int prompt_tokens, int completion_tokens, int cached,
                           int reasoning_tokens) {
        std::lock_guard<std::mutex> l(st->mu);
        st->items->deliver(st->parser->finish());
        st->items->close();
        const bool repeated = finish == "repetition", rep_incomplete = repeated && !repetition_completed;
        json resp = response_obj(finish == "length" || rep_incomplete ? "incomplete" : "completed");
        if (finish == "length") resp["incomplete_details"] = {{"reason", "max_output_tokens"}};
        if (rep_incomplete) resp["incomplete_details"] = {{"reason", "repetition"}};
        if (repeated) resp["stop_reason"] = "repetition";
        resp["usage"] = {{"input_tokens", prompt_tokens},
                         {"input_tokens_details", {{"cached_tokens", cached}}},
                         {"output_tokens", completion_tokens},
                         {"output_tokens_details", {{"reasoning_tokens", reasoning_tokens}}},
                         {"total_tokens", prompt_tokens + completion_tokens}};
        if (req.stream) st->emit(rep_incomplete ? "response.incomplete" : "response.completed", {{"response", resp}});
        else box->put(json_response(200, resp));
        box->close();
      };
      if (req.stream) {
        const json in_progress = {{"response", response_obj("in_progress")}};
        keepalive = [st, in_progress, admitted = job->admitted] {
          if (!admitted->load()) return;
          std::lock_guard<std::mutex> l(st->mu);
          st->emit("response.in_progress", in_progress, false);
        };
      }
      if (!S.engine->paged()) job->admitted->store(true);  // flat: no admission, keep-alives at once as before
      S.engine->submit(job);
    }
  } else {
    if (exceeds_context(job->prompt.size(), max_ctx)) {  // refused before any header
      write_all(fd, json_response(400, context_overflow_error(job->prompt.size(), max_ctx)));
      return;
    }
    struct State {
      OutputParser parser;
      std::string content, reasoning;
      std::vector<ToolCall> calls;
      bool first = true;
      State(bool r, const json& t) : parser(r, t) {}
    };
    auto st = std::make_shared<State>(req.reasoning, req.tools);
    const std::string id = new_id(chat ? "chatcmpl-" : "cmpl-");
    auto chunk_of = [=](json delta, json finish) {
      json c = {{"id", id}, {"object", chat ? "chat.completion.chunk" : "text_completion"}, {"created", created},
                {"model", model}};
      json choice = {{"index", 0}};
      if (chat) choice["delta"] = std::move(delta);
      else choice["text"] = delta.is_string() ? delta : json("");
      choice["finish_reason"] = std::move(finish);
      c["choices"] = json::array({choice});
      return c;
    };
    auto sse = [box](const json& c) { box->put("data: " + dump_json(c) + "\n\n"); };
    auto deliver = [=](const OutputParser::Delta& d) {
      st->content += d.content;
      st->reasoning += d.reasoning;
      if (!req.stream) {
        st->calls.insert(st->calls.end(), d.tool_calls.begin(), d.tool_calls.end());
        return;
      }
      if (!chat) {
        if (!d.content.empty()) sse(chunk_of(json(d.content), nullptr));
        return;
      }
      json delta = json::object();
      if (st->first) {
        delta["role"] = "assistant";
        st->first = false;
      }
      if (!d.reasoning.empty()) delta["reasoning_content"] = d.reasoning;
      if (!d.content.empty()) delta["content"] = d.content;
      if (!d.tool_calls.empty()) {
        json calls = json::array();
        for (const auto& c : d.tool_calls) {
          calls.push_back({{"index", static_cast<int>(st->calls.size())},
                           {"id", new_id("call_")},
                           {"type", "function"},
                           {"function", {{"name", c.name}, {"arguments", c.arguments}}}});
          st->calls.push_back(c);
        }
        delta["tool_calls"] = calls;
      }
      if (delta.size() > 0) sse(chunk_of(delta, nullptr));
    };
    job->sink.text = [=](const std::string& piece) {
      deliver(chat ? st->parser.push(piece) : OutputParser::Delta{{}, piece, {}});
    };
    job->sink.error = [=](const std::string& msg, const std::string& code) {
      const json error = error_body(msg, error_type(code), code);
      if (req.stream && !(code == kKvPoolFull && box->refuse(error_response(msg, code))))
        box->put(stream_error_tail(error, chunk_of(json::object(), kStreamErrorFinish)));
      else if (!req.stream) box->put(error_response(msg, code));
      box->close();
    };
    job->sink.done = [=](const std::string& finish_in, int prompt_tokens, int completion_tokens, int cached,
                         int reasoning_tokens) {
      if (chat) deliver(st->parser.finish());
      const std::string finish = !st->calls.empty() && finish_in == "stop" ? "tool_calls" : finish_in;
      json usage = {{"prompt_tokens", prompt_tokens},
                    {"completion_tokens", completion_tokens},
                    {"total_tokens", prompt_tokens + completion_tokens},
                    {"prompt_tokens_details", {{"cached_tokens", cached}}}};
      if (chat) usage["completion_tokens_details"] = {{"reasoning_tokens", reasoning_tokens}};
      if (req.stream) {
        sse(chunk_of(json::object(), finish));
        if (req.include_usage)
          sse({{"id", id}, {"object", chat ? "chat.completion.chunk" : "text_completion"}, {"created", created},
               {"model", model}, {"choices", json::array()}, {"usage", usage}});
        box->put("data: [DONE]\n\n");
        box->close();
        return;
      }
      json choice = {{"index", 0}, {"finish_reason", finish}};
      if (chat) {
        json msg = {{"role", "assistant"},
                    {"content", st->content.empty() && !st->calls.empty() ? json() : json(st->content)}};
        if (!st->reasoning.empty()) msg["reasoning_content"] = st->reasoning;
        if (!st->calls.empty()) {
          json calls = json::array();
          for (const auto& c : st->calls)
            calls.push_back({{"id", new_id("call_")}, {"type", "function"},
                             {"function", {{"name", c.name}, {"arguments", c.arguments}}}});
          msg["tool_calls"] = calls;
        }
        choice["message"] = msg;
      } else {
        choice["text"] = st->content;
      }
      box->put(json_response(200, {{"id", id}, {"object", chat ? "chat.completion" : "text_completion"},
                                   {"created", created}, {"model", model}, {"choices", json::array({choice})},
                                   {"usage", usage}}));
      box->close();
    };
    if (req.stream) {
      box->put_head(head_of(200, "text/event-stream", -1));
      keepalive = [box, admitted = job->admitted] {
        if (admitted->load()) box->put(": keep-alive\n\n", false);
      };
    }
    if (!S.engine->paged()) job->admitted->store(true);  // flat: no admission, keep-alives at once as before
    S.engine->submit(job);
  }
  pump(fd, *box, *job, req.stream ? S.keepalive_ms : 0, keepalive);
}

void handle(Server& S, int fd) {
  HttpRequest hr;
  int status = 0;
  if (!read_request(fd, hr, status)) {
    if (status) write_all(fd, json_response(status, error_body(reason_of(status), "invalid_request_error")));
    return;
  }
  if (hr.path == "/health" || hr.path == "/healthz") {
    write_all(fd, head_of(200, "text/plain", 2) + "ok");
    return;
  }
  if (hr.method == "GET" && hr.path == "/metrics") {
    const std::string b = S.engine->kv_metrics();
    write_all(fd, head_of(200, "text/plain; version=0.0.4", long(b.size())) + b);
    return;
  }
  if (!S.api_key.empty()) {
    auto a = hr.headers.find("authorization");
    if (a == hr.headers.end() || a->second != "Bearer " + S.api_key) {
      write_all(fd, json_response(401, error_body("invalid API key", "invalid_request_error", "invalid_api_key")));
      return;
    }
  }
  const int max_ctx = S.engine->max_context();
  if (hr.method == "GET" && hr.path == "/v1/models") {
    json m = {{"id", S.model_name}, {"object", "model"}, {"created", S.started}, {"owned_by", "ragon-engine"},
              {"root", S.model_name}, {"max_model_len", max_ctx}};
    write_all(fd, json_response(200, {{"object", "list"}, {"data", json::array({m})}}));
    return;
  }
  if (hr.method == "GET" && hr.path == "/model_info") {
    write_all(fd, json_response(200, {{"model_path", S.model_name}, {"backend", "metal"}, {"max_model_len", max_ctx},
                                      {"context_length", max_ctx}}));
    return;
  }
  if (hr.method == "POST") {
    const auto ends = [&](const char* s) {
      const size_t n = std::strlen(s);
      return hr.path.size() >= n && hr.path.compare(hr.path.size() - n, n, s) == 0;
    };
    if (ends("/responses")) return handle_generate(S, fd, hr, "responses");
    if (ends("/chat/completions")) return handle_generate(S, fd, hr, "chat");
    if (hr.path == "/v1/completions") return handle_generate(S, fd, hr, "completions");
  }
  write_all(fd, json_response(404, error_body("no route " + hr.method + " " + hr.path, "invalid_request_error")));
}

constexpr int kSpecBlock = 8;  // the draft block on the M5 Max (lane 7 sweep)

int usage() {
  std::fprintf(stderr,
               "usage: ragon-serve --model DIR [--host 127.0.0.1] [--port 8000] [--served-model-name NAME] "
               "[--max-context N] [--chunk C] [--keepalive-seconds N] [--repetition-detection P,p,R,K|off] "
               "[--repetition-report incomplete|completed] [--api-key KEY] [--pretokenizer production|checkpoint] "
               "[--draft DIR [--spec-block N] [--sparse-head-dir DIR]] [--sessions N] [--paged-kv [--kv-pages N]]\n");
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    std::string model_dir, host = "127.0.0.1", name, pretokenizer = "production", repetition_arg, report = "incomplete";
    std::string api_key = std::getenv("RAGON_API_KEY") ? std::getenv("RAGON_API_KEY") : "";
    std::string draft_dir, sparse_head_dir;
    int port = 8000, max_ctx = 65536, chunk = 2048, keepalive_s = 15, spec_block = 0, sessions = 1, kv_pages = 0;
    bool paged = false;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) {
          std::fprintf(stderr, "%s needs a value\n", a.c_str());
          std::exit(2);
        }
        return argv[++i];
      };
      if (a == "--model") model_dir = next();
      else if (a == "--host") host = next();
      else if (a == "--port") port = std::atoi(next().c_str());
      else if (a == "--served-model-name") name = next();
      else if (a == "--max-context") max_ctx = std::atoi(next().c_str());
      else if (a == "--chunk") chunk = std::atoi(next().c_str());
      else if (a == "--keepalive-seconds") keepalive_s = std::atoi(next().c_str());
      else if (a == "--repetition-detection") repetition_arg = next();
      else if (a == "--repetition-report") report = next();
      else if (a == "--api-key") api_key = next();
      else if (a == "--pretokenizer") pretokenizer = next();
      else if (a == "--draft") draft_dir = next();
      else if (a == "--spec-block") spec_block = std::atoi(next().c_str());
      else if (a == "--sparse-head-dir") sparse_head_dir = next();
      else if (a == "--sessions") sessions = std::atoi(next().c_str());
      else if (a == "--paged-kv") paged = true;
      else if (a == "--kv-pages") kv_pages = std::atoi(next().c_str());
      else return usage();
    }
    if (model_dir.empty() || max_ctx < 2 || chunk < 1 || sessions < 1 || sessions > 16 || (report != "incomplete" && report != "completed") ||
        (pretokenizer != "production" && pretokenizer != "checkpoint"))
      return usage();
    while (model_dir.size() > 1 && model_dir.back() == '/') model_dir.pop_back();
    if (name.empty()) name = model_dir.substr(model_dir.find_last_of('/') + 1);
    if (const char* k = std::getenv("RAGON_KEEPALIVE_SECONDS")) keepalive_s = std::atoi(k);

    Server S;
    S.model_name = name;
    S.model_dir = model_dir;
    S.api_key = api_key;
    S.keepalive_ms = std::max(0, keepalive_s) * 1000;
    S.repetition_completed = report == "completed";
    if (repetition_arg == "off") {
      S.repetition = RepetitionDetection{0, 0, 0, 0};
    } else if (!repetition_arg.empty()) {
      RepetitionDetection r{};
      if (std::sscanf(repetition_arg.c_str(), "%d,%d,%d,%d", &r.max_pattern_size, &r.min_pattern_size,
                      &r.min_count, &r.max_run) != 4)
        return usage();
      validate(r);
      S.repetition = r;
    }

    Tokenizer tok(model_dir + "/tokenizer.json", pretokenizer == "production" ? ragon::kProductionPretokenizer : "");
    S.tok = &tok;
    Specials sp;
    sp.think_end = tok.token_id("</think>");
    sp.im_start = tok.token_id("<|im_start|>");
    sp.im_end = tok.token_id("<|im_end|>");
    if (const auto one = tok.encode("\n"); one.size() == 1) sp.newline = one[0];
    if (const auto two = tok.encode("\n\n"); two.size() == 1) sp.blank_line = two[0];

    Queue q;
    q.open();
    Model m;
    const double t0 = now_s();
    // --paged-kv: a small pool for load()'s check, sized once everything else is loaded (below)
    m.load(q, model_dir, max_ctx, chunk, false, paged ? 4 : 0);
    const char* ie = std::getenv("RAGON_METAL_IGNORE_EOS");
    const bool ignore_eos = ie && std::atoi(ie) == 1;
    std::fprintf(stderr, "metal serve: %s loaded in %.1f s, max context %d, chunk %d%s\n", name.c_str(), now_s() - t0,
                 max_ctx, chunk, ignore_eos ? ", END TOKENS BANNED (RAGON_METAL_IGNORE_EOS=1)" : "");
    if (!draft_dir.empty()) {
      m.draft_load(draft_dir);
      if (spec_block <= 0) spec_block = kSpecBlock;
      spec_block = std::min(spec_block, m.draft_block());
      // the drafter's sparse head (its own "drafter head: ..." line), <draft>/sparse-head without the flag
      m.sparse_head_load(sparse_head_dir.empty() ? draft_dir + "/sparse-head" : sparse_head_dir);
      std::fprintf(stderr, "metal serve: drafter %s, block %d\n", draft_dir.c_str(), spec_block);
    }
    // Session slots: each has its own KV cache and recurrent state (no re-read when conversations alternate), and
    // RAGON_METAL_SNAPSHOTS (default 4) snapshots of its recurrent state, for forks and re-rendered histories.
    const char* sn = std::getenv("RAGON_METAL_SNAPSHOTS");
    const int snaps = sn ? std::max(0, std::atoi(sn)) : 4;
    m.slots_init(sessions, snaps);
    std::fprintf(stderr, "metal serve: %d session slot%s of %.2f GiB, %d snapshots of %.0f MiB a slot\n", sessions,
                 sessions == 1 ? "" : "s", double(m.slot_bytes()) / (1 << 30), snaps, double(m.snap_bytes()) / (1 << 20));
    if (paged) {
      // The pool from the device (eng-metal-paged design section 4): the working-set limit, less what is allocated
      // now (weights, drafter, slots, snapshots: measured), the per-chunk working buffers and a margin; RAM less a
      // reserve for the system caps the limit (RAGON_METAL_RESERVE_GB, 12 on a desktop). --kv-pages sets it instead.
      const double G = double(1ull << 30);
      uint64_t ram = 0;
      size_t len = sizeof ram;
      sysctlbyname("hw.memsize", &ram, &len, nullptr, 0);
      const char* rv = std::getenv("RAGON_METAL_RESERVE_GB");
      const double reserve = rv ? std::atof(rv) : 12.0, working = 1.6, margin = 1.0;
      const double U = std::min(double(ram) / G - reserve, double(m.gpu_limit()) / G);
      const double fixed = double(m.gpu_allocated()) / G, pool = U - fixed - working - margin;
      const size_t pb = m.kv_page_bytes();
      if (kv_pages <= 0) {
        if (fixed + working > U) {
          std::fprintf(stderr, "metal serve: this Mac cannot run the model: it needs %.1f GiB (%.1f loaded, %.1f working) and "
                               "the GPU may use %.1f GiB\n", fixed + working, fixed, working, U);
          return 1;
        }
        // never more than every slot at the context cap can hold: the whole pool is committed at its first use
        // (a fixed pool; R6 grows it on demand), and 85 GiB of it on a 128 GB Mac slowed the first requests by
        // about 40 % against a pool the slots can fill (eng-metal-paged S2, studio-2)
        const int cap = sessions * (KvPool128::pages_for(max_ctx) + 1);
        kv_pages = std::min(cap, std::max(0, int(pool * G / double(pb))));
      }
      const int one = KvPool128::pages_for(max_ctx);
      if (kv_pages < one)
        std::fprintf(stderr, "metal serve: WARNING: the KV pool (%d pages) holds less than one %d-token context\n",
                     kv_pages, max_ctx);
      else if (kv_pages < 2 * one)
        std::fprintf(stderr, "metal serve: warning: the KV pool holds one %d-token context, not two\n", max_ctx);
      if (kv_pages < 2) return std::fprintf(stderr, "metal serve: no room for the KV pool\n"), 1;
      m.kv_resize(kv_pages + 1);  // page 0 is reserved
      std::fprintf(stderr, "metal serve: paged KV: %d pages of %d tokens (%.2f GiB; limit %.1f GiB, loaded %.1f GiB)\n",
                   kv_pages, KvPool128::kPageTokens, double(kv_pages) * double(pb) / G, U, fixed);
    }
    if (std::getenv("RAGON_METAL_MEMLOG")) m.mem_log("loaded");
    Engine engine(m, tok, sp, max_ctx, chunk, ignore_eos, spec_block);
    S.engine = &engine;

    signal(SIGPIPE, SIG_IGN);
    const int ls = ::socket(AF_INET, SOCK_STREAM, 0);
    const int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
      std::fprintf(stderr, "--host %s: not an IPv4 address\n", host.c_str());
      return 2;
    }
    if (::bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || ::listen(ls, 64) != 0) {
      std::perror("bind/listen");
      return 1;
    }
    std::fprintf(stderr, "metal serve: listening on %s:%d\n", host.c_str(), port);
    std::fflush(stderr);
    for (;;) {
      const int fd = ::accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
      setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      std::thread([&S, fd] {
        @autoreleasepool {
          try {
            handle(S, fd);
          } catch (const std::exception& e) {
            std::fprintf(stderr, "connection: %s\n", e.what());
          }
          ::shutdown(fd, SHUT_WR);
          ::close(fd);
        }
      }).detach();
    }
  }
}
