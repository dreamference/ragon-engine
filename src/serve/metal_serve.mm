// ragon-serve on the Metal backend (the Mac node, BACKEND §8): the OpenAI-compatible HTTP surface of
// src/serve/main.cpp (Responses, chat completions, completions, models, health) over ragon::metal::Model.
//
//   ragon-serve --model DIR [--host 127.0.0.1] [--port 8000] [--served-model-name NAME] [--max-context N]
//               [--chunk C] [--keepalive-seconds N] [--repetition-detection P,p,R,K|off]
//               [--repetition-report incomplete|completed] [--api-key KEY] [--pretokenizer production|checkpoint]
//               [--draft DIR [--spec-block N] [--sparse-head-dir DIR]] [--start-wait-seconds S] [--telemetry ENDPOINT]
//               [--vision on|off]
//
// --vision on reads pictures (off without it: nothing of the checkpoint's tower is looked at, and a request with one is
// refused). The start then plans the tower, its output and one decoding before the conversations, and is refused where
// they do not fit, the tower is not the published one, or macOS would not take the decoders' memory back.
//
// --telemetry ENDPOINT (off without it) sends one record per generation request, its span, to the local telemetry
// writer that listens on ENDPOINT (serve/request_span.hpp; API §6).
//
// A start the host's available memory cannot hold yet, though the Mac's physical memory can, waits for it: up to
// --start-wait-seconds (default 120, RAGON_START_WAIT_SECONDS overrides, 0 refuses at once), re-reading once a second
// (serve/host_memory.hpp, metal_start_plan).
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
// - structured output (a build with RAGON_GRAMMAR; off on Metal unless RAGON_STRUCTURED=1): the request's
//   grammar (serve/structured.hpp) masks the host sampler (sample_logits_masked) from the first token, or from the
//   one after `</think>` when it thinks; speculation verifies under per-row masks (Model::speculate), the GPU pick
//   loop is off for such requests (it cannot mask). Every other request decodes exactly as without it, ordinary
//   tools requests too unless --auto-tool-grammar is on or names. A formatted custom tool also opts into masking.
// - a thinking budget (serve/thinking_budget.hpp) is a constraint too, from the first token on, the request's grammar
//   inside it. While it allows every token nothing is masked; only the GPU pick loop is off for the whole request.
// - the HTTP layer is plain POSIX sockets, HTTP/1.1, one thread a connection, `Connection: close`. The engine
//   thread never writes to a socket: it appends to the request's outbox, which the connection thread drains, so a
//   slow client never stalls decoding; a client that left, or a failed write, cancels the request.
// - Responses requests take `type: namespace` function tools (Codex's multi_agent_v1) as plain functions and
//   return their calls with the `namespace` field (parse_responses_request's `namespaces`). Hosted tools
//   (`web_search`) are not offered: the server has nothing to run them with.
// - n > 1 (chat and completions, as on CUDA): choice 0 reads the prompt and keeps its snapshot there with the logits
//   row; then the other choices are queued, each a fork of that snapshot (no prefill), with its own seed and matcher.
//   They run in other session slots when free, else after it; a slot a choice takes is one kept conversation fewer.
// - logprobs (chat and completions): from the raw logits row each token was chosen from (before the grammar's mask
//   and the ban): the host row, or the speculative verify's row; the GPU pick loop (no host row) is off for them.
// - adapters are refused, and images without --vision on.
// RAGON_METAL_IGNORE_EOS=1 bans the end tokens (benchmarks only: the decode-speed recipe runs 400 tokens).

#import <Foundation/Foundation.h>

#include <arpa/inet.h>
#include <dirent.h>
#include <mach-o/dyld.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "backend/metal/model.hpp"
#include "backend/metal/pictures.hpp"
#include "core/constraint.hpp"
#include "core/mac_memory.hpp"
#include "core/picture_rope.hpp"
#include "core/sampling.hpp"
#include "core/session_start.hpp"
#include "core/walk.hpp"
#include "link/port.hpp"
#include "serve/api.hpp"
#include "serve/cache_break.hpp"
#include "serve/choices.hpp"
#include "serve/left.hpp"
#include "serve/picture_line.hpp"
#include "serve/request_span.hpp"
#include "serve/session_store.hpp"
#include "serve/host_memory.hpp"
#include "serve/switches.hpp"
#include "serve/spec_stats.hpp"
#include "serve/thinking_budget.hpp"
#include "tokenizer/tokenizer.hpp"
#ifdef RAGON_HAS_GRAMMAR
#include "serve/structured.hpp"
#endif

using ragon::SamplingParams;
using ragon::Tokenizer;
using ragon::metal::Model;
using ragon::metal::Queue;
using namespace ragon::serve;

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------------------------------------------------------
// HTTP

struct HttpRequest {
  std::string method, path, body;
  std::map<std::string, std::string> headers;  // lower-case names
  std::set<std::string> repeated;              // those of them sent more than once
  // The value of a header (its name in lower case) that was sent exactly once, else empty.
  std::string one(const std::string& name) const {
    const auto h = headers.find(name);
    return h == headers.end() || repeated.count(name) ? std::string() : h->second;
  }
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

std::string json_response(int status, const json& body, const std::string& extra_headers = "") {
  const std::string b = dump_json(body);
  return head_of(status, "application/json", long(b.size()), extra_headers) + b;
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

// Whether the client closed the connection, or only its sending direction (as mini_http.cpp's peer_closed).
bool client_left(int fd) {
  char c;
  const ssize_t n = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
  return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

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
    if (!r.headers.insert_or_assign(name, value).second) r.repeated.insert(name);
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

// What the engine thread writes for one request, drained by its connection thread.
struct Outbox {
  std::mutex mu;
  std::condition_variable cv;
  std::string buf;
  bool closed = false;
  bool wrote = false;  // the engine has written (keep-alives stop)
  std::shared_ptr<RequestSpan> span;  // the request's; null without one
  void put(const std::string& s, bool from_engine = true) {
    {
      std::lock_guard<std::mutex> l(mu);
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

// A verify step's masks from the request's matcher (Model::speculate): core walk_fixed for a chain and walk_tree for
// a tree, the CUDA engine's walks, so a step under a grammar accepts what the masked host loop would pick. The
// matcher stays armed for the step (the serve passes none before `</think>`) and ends where it was.
class MatcherMasks final : public ragon::metal::RowMasks {
 public:
  explicit MatcherMasks(ragon::TokenConstraint* con) : con_(con) {}
  int words() const override { return con_->words(); }
  int chain(const int* drafts, int E, int32_t* masks) override {
    ragon::FixedWalk w;
    w.tokens = drafts;
    w.E = E;
    w.con = con_;
    w.armed = true;
    w.masks = masks;
    w.words = con_->words();
    ragon::walk_fixed(w);
    return w.masked ? w.cut : -1;
  }
  bool tree(const std::vector<int>& token, const std::vector<std::vector<int>>& children, int E, int32_t* masks,
            std::vector<char>& dead) override {
    ragon::TreeMaskWalk w;
    w.token = &token;
    w.children = &children;
    w.E = E;
    w.con = con_;
    w.armed = true;
    w.masks = masks;
    w.words = con_->words();
    ragon::walk_tree(w);
    dead = std::move(w.dead);
    return w.masked;
  }

 private:
  ragon::TokenConstraint* con_;
};

struct Sink {
  std::function<void(const std::string&)> text;
  // matched_stop: the request's stop string that ended the output, empty when none did.
  std::function<void(const std::string& finish, int prompt_tokens, int completion_tokens, int cached, int reasoning,
                     const std::string& matched_stop)> done;
  std::function<void(const std::string& msg, const std::string& code)> error;
  // Per produced token when the request asks for logprobs: top_logprobs() of its raw row, before its text.
  std::function<void(const std::vector<TokenLogprob>& entries)> logprobs;
};

struct Job {
  Request req;
  std::vector<int> prompt;
  std::vector<ragon::PromptImage> images;  // the pictures whose ids the prompt holds, and where their rows come from
  Model::PictureRows picture_rows;
  Sink sink;
  std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
  std::string route;
  std::shared_ptr<ragon::TokenConstraint> constraint;  // the thinking budget, the grammar's matcher, or both; null: none
  std::vector<std::shared_ptr<Job>> forks;  // choices 1..n-1, queued once this one has read the prompt
  bool fork = false;                        // a choice past the first: it starts from choice 0's snapshot at P
};

// Choice i > 0 of a request (chat and completions), queued behind its first: the same prompt, n = 1, its own seed, one
// cancel flag. It keeps the pictures' rows: choice 0's snapshot may be gone when it starts, then it reads the prompt itself.
std::shared_ptr<Job> add_choice(Job& first, int i) {
  auto c = std::make_shared<Job>();
  c->req = first.req;
  c->req.n = 1;
  c->req.sampling.seed = choice_seed(first.req.sampling.seed, i);
  c->prompt = first.prompt;
  c->images = first.images;
  c->picture_rows = first.picture_rows;
  c->route = first.route;
  c->cancelled = first.cancelled;
  c->fork = true;
  first.forks.push_back(c);
  return c;
}

struct Specials {
  int think_end = -1, im_start = -1, im_end = -1, newline = -1, blank_line = -1;
  bool stray_think_end = false;  // --stray-think-end: a stray "</think>" ends the answer
};

class Engine {
 public:
  Engine(Model& m, const Tokenizer& tok, Specials sp, int max_ctx, int chunk, bool ignore_eos, int spec_block,
         bool reopen)
      : m_(m), tok_(tok), sp_(sp), max_ctx_(max_ctx), chunk_(chunk), spec_block_(m.has_draft() ? spec_block : 0),
        reopen_(reopen), watch_(sp.im_end, [&tok](const std::vector<int>& t) { return tok.decode(t); }, true) {
    sl_.resize(size_t(std::max(1, m.slots())));
    for (Slot& s : sl_)
      s.snap_pos.assign(size_t(m.snaps()), -1), s.snap_used.assign(size_t(m.snaps()), 0),
          s.snap_full.assign(size_t(m.snaps()), 0), s.snap_disk.assign(size_t(m.snaps()), 0);
    stop_ids_ = m.eos_ids;
    if (sp.im_end >= 0 && std::find(stop_ids_.begin(), stop_ids_.end(), sp.im_end) == stop_ids_.end())
      stop_ids_.push_back(sp.im_end);
    if (ignore_eos) banned_ = stop_ids_;
    busy_.assign(sl_.size(), 0);
    // One worker a session slot (eng-metal-sessions-2): up to slots() requests run at once, taking turns on the
    // model step by step (take/give/yield below); with one slot this is the old single request loop.
    for (size_t i = 0; i < sl_.size(); ++i) workers_.emplace_back([this] { loop(); });
  }
  // A start that ends after the engine is made (its port is taken, say) destroys it: the idle workers go first.
  ~Engine() {
    {
      std::lock_guard<std::mutex> l(mu_);
      stopping_ = true;
    }
    cv_.notify_all();
    for (std::thread& w : workers_) w.join();
  }
  int max_context() const { return max_ctx_; }
  bool bans_stops() const { return !banned_.empty(); }  // RAGON_METAL_IGNORE_EOS
  int think_end() const { return sp_.think_end; }       // -1: the model has no `</think>` token
  int mask_words() const { return (m_.vocab() + 31) / 32; }  // a constraint's mask; the grammar's width too
  // --reopen DIR: the drive tier (serve/session_store.hpp), set before the first request.
  void attach_store(std::unique_ptr<ragon::SessionStore> s) { store_ = std::move(s); }
  // At SIGTERM/SIGINT: every kept conversation not yet on the drive goes there, between the steps of running ones, or is
  // left out with one line.
  void flush_to_drive() {
    take();
    const double t0 = now_s();
    int n = 0;
    for (size_t s = 0; s < sl_.size(); ++s) {
      bool any = false;
      for (size_t k = 0; k < sl_[s].snap_pos.size(); ++k) {
        any = any || for_drive(sl_[s], k);
        n += to_drive(int(s), int(k));
      }
      if (!any && !sl_[s].fed.empty())
        std::fprintf(stderr, "reopen: %zu tokens not saved to the drive: no kept state of %d tokens or more\n",
                     sl_[s].fed.size(), kDriveMin);
    }
    std::fprintf(stderr, "reopen: %d conversation%s saved at exit in %.1f s\n", n, n == 1 ? "" : "s", now_s() - t0);
    std::fflush(stderr);
  }
  long evictions() const { return evictions_.load(); }
  long generation_tokens() const { return generation_tokens_.load(std::memory_order_relaxed); }
  std::pair<long, long> request_counts() {
    std::lock_guard<std::mutex> l(mu_);
    return {running_, long(q_.size())};
  }
  json spec_stats() {
    std::lock_guard<std::mutex> l(stats_mu_);
    json j = spec_counters(spec_stats_);
    if (spec_block_ > 0) {
      const auto& s = spec_stats_;
      j["drafters"]["general"] = {{"requests", draft_requests_}, {"steps", s.steps}, {"drafted", s.drafted},
                                  {"accepted", s.accepted}, {"draft_seconds", s.draft_seconds},
                                  {"verify_seconds", s.verify_seconds}, {"commit_seconds", s.commit_seconds}};
      j["drafter_changes"] = {{"count", 0}, {"prefill_tokens", 0}, {"prefill_seconds", 0}};
      j["drafter_chosen"] = {{"declared", 0}, {"inferred", 0}, {"default", draft_requests_}};
    }
    return j;
  }
  void submit(std::shared_ptr<Job> j) {
    {
      std::lock_guard<std::mutex> l(mu_);
      q_.push_back(std::move(j));
    }
    cv_.notify_one();
  }

 private:
  void count_verify(int accepted, double commit_s) {
    std::lock_guard<std::mutex> l(stats_mu_);
    auto& s = spec_stats_;
    ++s.steps;
    s.drafted += m_.last_verify_rows - 1;
    s.accepted += accepted;
    ++s.accept_hist[size_t(accepted)];
    s.lookup_steps = m_.lookup_steps;
    s.lookup_accepted = m_.lookup_accepted;
    s.tree_steps = m_.tree_steps;
    s.tree_branch_steps = m_.tree_side;
    for (int i = 1; i <= accepted; ++i) s.tree_off_chain += m_.spec_row(i) != i;
    s.sparse_steps = m_.sh_sparse_steps;
    s.sparse_fallbacks = m_.sh_fallbacks;
    s.draft_seconds = m_.spec_s[0];
    s.verify_seconds = m_.spec_s[1];
    commit_seconds_ += commit_s;
    s.commit_seconds = m_.spec_s[2] + commit_seconds_;
  }
  void loop() {
    for (;;) {
      std::shared_ptr<Job> j;
      {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return stopping_ || !q_.empty(); });
        if (stopping_) return;
        j = std::move(q_.front());
        q_.pop_front();
        ++running_;
      }
      @autoreleasepool {
        take();
        int slot = -1;
        Prefill pre;
        try {
          run(*j, slot, pre);
        } catch (const std::exception& e) {
          log_cache_break(watch_.failed(pre.look, j->prompt, pre.read_to));  // nothing when the prefill was over
          m_.spec_drop();
          if (slot >= 0) forget(slot, 0, false);  // the slot's sequence is unknown now: nothing of it is saved
          std::fprintf(stderr, "request failed: %s\n", e.what());
          j->sink.error(e.what(), "server_error");
        }
        if (slot >= 0) busy_[size_t(slot)] = 0;
        give();
        std::lock_guard<std::mutex> l(mu_);
        --running_;
      }
    }
  }

  // mask: the constraint's allowed ids (no stop ban then: such requests are refused with one).
  int pick(const std::vector<int>& out, const SamplingParams& sp, std::mt19937_64& rng, const int32_t* mask = nullptr) {
    const float* lg = m_.logits();
    const int V = m_.vocab();
    if (mask) return ragon::sample_logits_masked(std::span<const float>(lg, size_t(V)), sp, out, rng, mask);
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

  // A request's prefill, for the log line of a lost prompt cache (serve/cache_break.hpp).
  struct Prefill {
    CacheLook look;
    int read_to = 0;  // behind the last forward that finished
  };
  static void log_cache_break(const std::string& line) {
    if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
  }

  void run(Job& j, int& run_slot, Prefill& pre) {
    const Request& req = j.req;
    const int P = int(j.prompt.size());
    if (j.cancelled->load()) return;
    if (P == 0) throw std::invalid_argument("the prompt is empty");
    if (exceeds_context(size_t(P), max_ctx_)) {  // behind the handler's own check
      j.sink.error(context_overflow_message(size_t(P), max_ctx_), kContextLengthExceeded);
      return;
    }
    std::vector<uint32_t> ids(j.prompt.begin(), j.prompt.end());
    std::vector<ragon::PictureSpan> pictures = ragon::picture_spans(j.prompt, m_.vocab(), j.images);
    // The start (eng-metal-sessions-1, core/session_start.hpp): the session slot whose sequence the prompt extends,
    // or the latest snapshot at or below the longest common prefix with any slot (restored in place, or copied into
    // another slot: a fork), or a new sequence. Snapshots are taken where the prompt starts feeding (the branch point
    // of later forks), where its last turn header starts and where it ends; the last two also keep their logits row,
    // so with --reopen the same prompt again (a reopened conversation) reads nothing.
    // A slot another running request holds (eng-metal-sessions-2) is never extended or taken: its rows below its
    // kept prefix and its snapshots there stay valid, so it can still be the source of a fork.
    // A slot of another share scope (X-Ragon-Share-Scope) is none of these, and the drive's records are kept by scope too.
    const double tp = now_s();
    std::vector<ragon::StartSlot> view(sl_.size());
    for (size_t s = 0; s < sl_.size(); ++s)
      view[s] = ragon::StartSlot{&sl_[s].fed, &sl_[s].snap_pos, &sl_[s].snap_full, sl_[s].scope, busy_[s] != 0};
    // a fork may start from a snapshot at P with its logits row (choice 0 keeps one), as a reopen does
    const ragon::Start st = ragon::session_start(ids, req.share_scope, view, reopen_ || j.fork);
    pre.look = watch_.start(req.conversation, req.session_key, req.share_scope, j.fork, [&](const std::vector<int>& before) {
      std::vector<uint32_t> longer(before.begin(), before.end());
      longer.push_back(UINT32_MAX);  // a prompt that goes on from it: it may start at its end without a logits row
      return int(ragon::session_start(longer, req.share_scope, view, false).reuse);
    });
    const int bs = st.slot, bk = st.snap;  // slot, snapshot (-1: the slot's sequence itself)
    size_t reuse = st.reuse;
    // The drive (--reopen DIR): a saved conversation that is the head of the prompt is read from the drive when it
    // keeps at least 64 + pos/64 tokens more than the slots do (a re-read of 64 tokens costs about what reading
    // the state does, and the drive read grows with the length: 0.1 s for 2K, about 1 s for 100K on an M5).
    ragon::SessionStore::Found df;
    if (store_) {
      df = store_->find(ids, req.share_scope, reuse + 64);
      if (!df.name.empty() && df.pos - reuse < 64 + df.pos / 64) df = {};
    }
    const bool drive = !df.name.empty();
    int ts = bs;  // the slot that runs the request
    if (bs < 0 || bk >= 0 || drive) {  // a new sequence or a snapshot: an empty free slot, else the free one used longest ago
      ts = -1;
      for (size_t s = 0; s < sl_.size() && ts < 0; ++s)
        if (!busy_[s] && sl_[s].fed.empty() &&
            std::all_of(sl_[s].snap_pos.begin(), sl_[s].snap_pos.end(), [](int p) { return p < 0; }))
          ts = int(s);
      // A full-prompt replay can restore its own idle slot when the pool is full.
      // A busy source still forks and a shorter branch still preserves the source's longer history.
      if (ts < 0 && !drive && bs >= 0 && bk >= 0 && reuse == ids.size() && !busy_[size_t(bs)] &&
          sl_[size_t(bs)].read_to == int(reuse)) ts = bs;
      if (ts < 0)
        for (size_t s = 0; s < sl_.size(); ++s)
          if (!busy_[s] && (ts < 0 || sl_[s].used < sl_[size_t(ts)].used)) ts = int(s);
    }
    if (ts < 0) throw std::logic_error("no free session slot");  // one worker a slot: cannot happen
    if (bs >= 0 && bk < 0 && ts != bs && !drive) throw std::logic_error("extend outside the slot");
    // An eviction: a new sequence or a fork takes a slot that held another conversation, whose next turn prefills
    // again (the CUDA server's ragon:session_evictions_total).
    const bool evicts = (bs < 0 || ts != bs) && (!sl_[size_t(ts)].fed.empty() ||
                                                 std::any_of(sl_[size_t(ts)].snap_pos.begin(),
                                                             sl_[size_t(ts)].snap_pos.end(), [](int p) { return p >= 0; }));
    run_slot = ts;
    busy_[size_t(ts)] = 1;
    cs_ = ts;
    m_.use_slot(ts);
    Slot& slot = sl_[size_t(ts)];
    slot.used = ++tick_;
    std::vector<uint32_t>& fed_ = slot.fed;
    const char* how = "new";
    double copy_s = 0;
    if (drive) {
      const double tc = now_s();
      forget(ts, 0);
      const std::string why = from_drive(ts, df, ids);
      if (why.empty()) {
        how = "drive";
        reuse = df.pos;
      } else {
        std::fprintf(stderr, "reopen: the drive's copy of %zu tokens refused (%s): read again\n", df.pos, why.c_str());
        reuse = 0;
      }
      copy_s = now_s() - tc;
    } else if (bs >= 0 && bk < 0) {
      how = "extend";
      forget(ts, int(reuse));
      if (m_.snaps() > 0) save_snap(int(reuse));
    } else if (bs >= 0) {
      const double tc = now_s();
      if (ts != bs) {
        how = reuse == size_t(P) ? "reopen fork" : "fork";
        forget(ts, 0);
        m_.copy_kv(bs, int(reuse));
      } else {
        how = reuse == size_t(P) ? "reopen" : "restore";
        forget(ts, int(reuse));
      }
      m_.snap_load(bs, bk, reuse == size_t(P));
      sl_[size_t(bs)].snap_used[size_t(bk)] = ++tick_;
      copy_s = now_s() - tc;
    } else {
      forget(ts, 0);
    }
    slot.scope = req.share_scope;  // after forget(), which saves what the slot held under the scope it had
    if (evicts) evictions_.fetch_add(1);
    watch_.bound(pre.look, j.prompt, int(reuse));
    pre.read_to = int(reuse);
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
    // Whatever the slot held: its rows turn as this prompt's pictures say, also where only an answer is written.
    const bool pictured = !pictures.empty();
    m_.pictures(std::move(pictures));
    if (!reuse) m_.reset();
    if (reuse || pictured) {
      feed(ids.data(), int(reuse), P, pre.read_to, *j.cancelled, mid, j.picture_rows);
    } else {
      pre.read_to = m_.prefill_rows(ids.data(), mid, j.cancelled.get());
      if (mid < P && !j.cancelled->load()) {
        save_snap(mid, reopen_);
        feed(ids.data(), mid, P, pre.read_to, *j.cancelled);
      }
    }
    slot.read_to = pre.read_to;
    if (j.cancelled->load()) {
      // A finished forward has all layers, even at a chunk boundary inside a picture.
      // Keep exactly those rows; prefill reports zero if layer-major state is incomplete.
      log_cache_break(watch_.failed(pre.look, j.prompt, pre.read_to));
      forget(ts, pre.read_to, false);
      fed_.assign(ids.begin(), ids.begin() + pre.read_to);
      return;
    }
    log_cache_break(watch_.read(pre.look, j.prompt));
    fed_ = ids;
    if (m_.snaps() > 0 && size_t(P) > reuse) save_snap(P, reopen_ || !j.forks.empty());
    for (std::shared_ptr<Job>& f : j.forks) submit(std::move(f));  // after the snapshot they start from
    j.forks.clear();
    j.images.clear(), j.picture_rows = nullptr;  // their room is the next request's while this one answers
    const double prefill_s = now_s() - tp;

    const int ctx_left = max_ctx_ - P;
    const int limit = req.max_tokens > 0 ? std::min(req.max_tokens, ctx_left) : ctx_left;
    ragon::StreamDecoder dec(tok_), ahead(tok_);  // of the tokens sent; for `stray`, of those it holds too
    StopScanner stops(req.stop);
    std::optional<StrayThinkEnd> stray;  // with thinking off
    if (sp_.stray_think_end && req.thinking_off && !req.ignore_eos && !bans_stops()) stray.emplace(sp_.think_end);
    std::optional<RepetitionDetector> repeat;
    if (req.repetition.on()) repeat.emplace(req.repetition);
    std::mt19937_64 rng(req.sampling.seed ? req.sampling.seed : std::random_device{}());
    std::vector<int> out;
    std::string finish = "length";
    bool in_think = req.reasoning;
    int newlines_after_think = 0, reasoning = 0, produced = 0;
    const double td = now_s();
    int steps = 0;
    // Structured output (core Engine's set_constraint/sample/constraint_advance): the matcher masks every pick once
    // armed, from the first token, or from the one after `</think>` when the request thinks; it takes every token.
    // A thinking budget counts the thinking, so it is armed from the first token.
    ragon::TokenConstraint* const con = j.constraint.get();
    MatcherMasks con_masks(con);
    const int arm_token = req.reasoning && req.thinking_budget < 0 ? sp_.think_end : -1;
    bool armed = con && arm_token < 0;
    std::vector<int32_t> mask(con ? size_t(con->words()) : 0);
    auto choose = [&] {
      if (!armed || con->terminated() || con->allows_all()) return pick(out, req.sampling, rng);
      con->fill(mask.data());
      return pick(out, req.sampling, rng, mask.data());
    };
    // send(token): one token of the answer through the logprobs, the think accounting, the stop strings and the
    // repetition detector; false ends the request (finish says why).
    auto send = [&](const AnswerToken& token) -> bool {
      const int t = token.id;
      ++produced;
      generation_tokens_.fetch_add(1, std::memory_order_relaxed);
      if (req.logprobs) j.sink.logprobs(token.top);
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
    // accept(t, row): one produced token through the matcher, the stop ids and the stray `</think>` rule, then sent
    // (row: the raw logits it was chosen from, read only when the request asks for logprobs); false as send's.
    const int V = m_.vocab();
    auto accept = [&](int t, const float* row) -> bool {
      if (j.cancelled->load()) {
        finish = "cancelled";
        return false;
      }
      if (con) {
        if (!armed) armed = t == arm_token;  // the thinking span ends: the grammar starts with the next token
        else if (!con->terminated() && !con->accept(t))
          throw ragon::ConstraintError("structured output: the grammar refuses token " + std::to_string(t));
      }
      if (std::find(stop_ids_.begin(), stop_ids_.end(), t) != stop_ids_.end()) {
        generation_tokens_.fetch_add(1, std::memory_order_relaxed);  // SGLang counts the stop token
        finish = "stop";
        return false;
      }
      out.push_back(t);
      AnswerToken token{t, stray ? ahead.push(t) : "", {}};
      if (req.logprobs) {  // the whole row is checked: a NaN never reaches the client
        const std::span<const float> r(row, size_t(V));
        ragon::require_finite(r);
        token.top = top_logprobs(r, t, req.top_logprobs);
      }
      if (!stray) return send(token);
      for (const AnswerToken& next : stray->push(std::move(token), limit - produced))
        if (!send(next)) return false;
      if (stray->ended()) finish = "stop";
      return !stray->ended();
    };
    const SamplingParams& spm = req.sampling;
    bool host_loop = false;
    const bool gpu_greedy = spm.temperature <= 0.f && spm.presence_penalty == 0.f && spm.repetition_penalty == 1.f &&
                            banned_.size() <= 8 && !con && !req.logprobs && !std::getenv("RAGON_METAL_SERVE_HOST_LOOP");
    int t = choose();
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
      bool more = accept(t, m_.logits());
      while (more) {
        yield(ts);  // between steps the slot is whole (spec_commit has run): another request may take a step
        const int pos = int(fed_.size());
        if (pos + spec_block_ > max_ctx_) {  // no room for a whole block: one plain step
          const uint32_t u = uint32_t(t);
          m_.forward(&u, 1, pos, false);
          fed_.push_back(u);
          ++steps;
          t = choose();
          more = accept(t, m_.logits());
          continue;
        }
        // deferred commit: a stop inside the block commits only the rows up to it, so the sequence the slot keeps
        // is the prompt and the kept tokens (the next turn's prompt extends it)
        // a verbatim copy in progress verifies the context lookup's continuation instead of the drafter's chain;
        // structured output: the verify rows pick under the matcher's masks (Model::speculate)
        std::vector<uint32_t> lk = Model::lookup(fed_, uint32_t(t));
        if (pos + int(lk.size()) + 1 > max_ctx_) lk.resize(size_t(std::max(0, max_ctx_ - pos - 1)));
        const int n = m_.speculate(uint32_t(t), pos, spec_block_, banned_, buf, sampled, true, &lk,
                                   armed && !con->terminated() ? &con_masks : nullptr);
        if (n < 0) {
          fed_.clear();
          throw ragon::NonFiniteLogits();
        }
        const uint32_t anchor = uint32_t(t);
        int k = n;
        for (int i = 0; i < n && more; ++i) {
          const bool was_armed = armed;
          t = int(buf[i]);
          // the verify row that chose buf[i] (a tree step: its accepted path's row); read before the commit
          more = accept(t, m_.logits() + size_t(m_.spec_row(i)) * size_t(V));
          if (!more || (armed && !was_armed)) {  // `</think>` armed the grammar: the rows after it were unmasked
            k = i + 1;
            break;
          }
        }
        const double commit_start = now_s();
        m_.spec_commit(k);
        count_verify(n - 1, now_s() - commit_start);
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
      if (accept(t, m_.logits())) {
        const int base = int(fed_.size());
        const int nsteps = limit - produced;  // step k produces token produced+k+1
        m_.greedy_begin(uint32_t(t), banned_, nsteps);
        int enq = 0;
        auto enqueue = [&] {
          m_.greedy_step(base + enq);
          ++enq;
        };
        enqueue();
        if (nsteps > 1) enqueue();
        uint32_t fed_tok = uint32_t(t);  // the input of the oldest unfinished step
        for (int k = 0;; ++k) {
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
          const bool more = accept(t, nullptr);  // no logprobs on this path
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
      while (accept(t, m_.logits())) {
        yield(ts);
        const uint32_t u = uint32_t(t);
        m_.forward(&u, 1, int(fed_.size()), false);
        fed_.push_back(u);
        ++steps;
        t = choose();
      }
    }
    const double decode_s = now_s() - td;
    if (spec_block_ > 0) {
      std::lock_guard<std::mutex> l(stats_mu_);
      if (!spec) spec_stats_.plain_sampling += steps;
      if (finish != "cancelled") ++draft_requests_;
    }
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
    if (std::getenv("RAGON_METAL_MEMLOG")) m_.mem_log("after a request");
    std::fflush(stderr);
    j.sink.done(finish, P, produced, int(reuse), reasoning, stops.matched());
  }

  Model& m_;
  const Tokenizer& tok_;
  Specials sp_;
  int max_ctx_, chunk_, spec_block_;
  std::vector<int> stop_ids_, banned_;
  // ids[from, to) into the model at their positions, chunk_ tokens a forward: a new turn's 9..63 rows are one
  // forward (the model runs its 8-row GEMV over each group of 8 rows in it). at (from < at < to): a snapshot of the
  // state at position at, taken inside the forward that crosses it.
  // A feed of 64 rows or more lets a waiting request take a step once it has held the model kFeedHold seconds (a
  // fork's short instruction runs to its first token at once), but never inside a picture: the other request's would take
  // the tower's one buffer, and this one be read again for every chunk of it.
  // read_to follows the forwards that finished.
  void feed(const uint32_t* ids, int from, int to, int& read_to, const std::atomic<bool>& cancelled,
            int at = 0, const Model::PictureRows& rows = nullptr) {
    const int me = cs_;
    for (int s = from; s < to && !cancelled.load();) {
      const int n = std::min(chunk_, to - s);
      if (at == s) save_snap(at, reopen_ && s > from);  // after a forward: its last row's logits are at's
      if (at > s && at < s + n)  // inside a forward: no logits row at at
        if (const int k = snap_for(at); k >= 0) mark_snap(k, at, false), m_.snap_within(at - s, k);
      m_.forward(ids + s, n, s, false, nullptr, rows);
      read_to = s += n;
      const bool inside = s < to && ids[s] >= uint32_t(ragon::kImageTokenBase) && ids[s] == ids[s - 1];
      if (s < to && !inside && to - from >= 64 && contended() && now_s() - held_since_ > kFeedHold) yield(me);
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
  const bool reopen_;  // --reopen: the snapshots where a prompt was read keep their logits row
  CacheWatch watch_;   // each conversation's last prompt; read and written only by the worker that holds the model
  // A session slot: the sequence in the model's slot (prompt and the tokens fed after it) and the positions of its
  // snapshots (-1: none), which of them kept their logits row.
  struct Slot {
    std::vector<uint32_t> fed;
    std::vector<int> snap_pos;
    std::vector<long> snap_used;
    std::vector<char> snap_full;
    std::vector<char> snap_disk;  // on the drive already (or not to be saved)
    int read_to = 0;  // last prompt row count, excluding generated tokens; includes a stopped turn's complete rows
    long used = 0;
    uint64_t scope = 0;  // the share scope of the request whose tokens fed holds
  };
  std::vector<Slot> sl_;
  int cs_ = 0;  // the slot of the running request
  long tick_ = 0;
  // Slot s writes from position from on: its snapshots past from no longer hold (from 0: none does). keep: the
  // drive tier saves those of them it keeps first.
  void forget(int s, int from, bool keep = true) {
    Slot& sl = sl_[size_t(s)];
    for (size_t k = 0; k < sl.snap_pos.size(); ++k)
      if (sl.snap_pos[k] >= 0 && (sl.snap_pos[k] > from || from == 0)) {
        if (keep) to_drive(s, int(k));
        sl.snap_pos[k] = -1;
      }
    if (from == 0) sl.fed.clear();
  }
  // The current slot's state at pos into a free snapshot, else the one used longest ago. full: the model's logits
  // are pos's row (a prompt was just read up to pos); a snapshot already at pos without them is taken again.
  void save_snap(int pos, bool full = false) {
    if (const int k = snap_for(pos, full); k >= 0) mark_snap(k, pos, full), m_.snap_save(k, full);
  }
  // The snapshot a state at pos goes into (-1: one already holds pos, with logits if full asks for them).
  int snap_for(int pos, bool full = false) const {
    const Slot& sl = sl_[size_t(cs_)];
    int k = 0;
    long best = LONG_MAX;
    for (size_t i = 0; i < sl.snap_pos.size(); ++i) {
      if (sl.snap_pos[i] == pos) return sl.snap_full[i] || !full ? -1 : int(i);
      const long u = sl.snap_pos[i] < 0 ? -1 : sl.snap_used[i];
      if (u < best) best = u, k = int(i);
    }
    return k;
  }
  // Snapshot k now holds (or, inside the next forward, will hold) the state at pos. The one it replaces goes to the
  // drive first, while its buffers still hold it.
  void mark_snap(int k, int pos, bool full) {
    Slot& sl = sl_[size_t(cs_)];
    if (sl.snap_pos[size_t(k)] >= 0 && sl.snap_pos[size_t(k)] != pos) to_drive(cs_, k);
    sl.snap_pos[size_t(k)] = pos;
    sl.snap_used[size_t(k)] = ++tick_;
    sl.snap_full[size_t(k)] = full;
    sl.snap_disk[size_t(k)] = 0;
  }
  // The drive tier (--reopen DIR). The fixed rule: a conversation is written when the server is about to drop it
  // (its slot or snapshot reused, or the server stopping), never while it is in use and never twice; only snapshots
  // with their logits row (a whole prompt read) of at least kDriveMin tokens. Writing costs the request that evicts
  // it about 0.5 s for 32K on an M5; a conversation that is never evicted is never written.
  static constexpr int kDriveMin = 1024;  // below it the 230 MiB of state outweighs the KV rows; a re-read is < 3 s
  std::unique_ptr<ragon::SessionStore> store_;
  // The KV rows [0, rows) of slot s as the store's pieces: each layer's whole span, sliced by rows.
  static std::function<std::vector<ragon::IoSpan>(size_t, size_t)> kv_pieces(std::vector<Model::Bytes> whole,
                                                                             size_t rows) {
    return [whole = std::move(whole), rows](size_t r0, size_t n) {
      std::vector<ragon::IoSpan> v;
      for (const Model::Bytes& b : whole) v.push_back({b.p + r0 * (b.n / rows), n * (b.n / rows)});
      return v;
    };
  }
  // The rule's snapshots: a whole prompt read, long enough, still the slot's sequence.
  static bool for_drive(const Slot& sl, size_t k) {
    const int p = sl.snap_pos[k];
    return p >= kDriveMin && sl.snap_full[k] && size_t(p) <= sl.fed.size();
  }
  // Snapshot k of slot s to the drive if the rule says so; 1 if it was written. One that cannot be saved is left out
  // with one line: it costs neither the other conversations nor the request that evicts it.
  int to_drive(int s, int k) {
    Slot& sl = sl_[size_t(s)];
    const int p = sl.snap_pos[size_t(k)];
    if (!for_drive(sl, size_t(k)) || sl.snap_disk[size_t(k)]) return 0;
    if (!store_) {  // memory only: the conversation is gone, and says so
      std::fprintf(stderr, "reopen: %d tokens dropped from memory (no drive tier): a reopen reads them again\n", p);
      return 0;
    }
    sl.snap_disk[size_t(k)] = 1;
    ragon::SessionStore::Stats st;
    std::string why;
    try {
      if (store_->has(sl.fed.data(), size_t(p), sl.scope)) return 0;
      if (const char* lacks = m_.snap_lacks(s, k)) {
        why = lacks;
      } else {
        ragon::StoreIo io;
        io.kv = kv_pieces(m_.kv_bytes(s, 0, p), size_t(p));
        for (const Model::Bytes& b : m_.snap_state(s, k, false)) io.state.push_back({b.p, b.n});
        io.scalars = m_.snap_scalars(s, k);
        why = store_->save(sl.fed.data(), size_t(p), sl.scope, io, &st);
      }
    } catch (const std::exception& e) {
      why = e.what();
    }
    if (!why.empty()) {
      std::fprintf(stderr, "reopen: %d tokens not saved to the drive: %s\n", p, why.c_str());
      return 0;
    }
    std::fprintf(stderr, "reopen: %d tokens saved to the drive in %.3f s (%.0f MiB written, %d blocks shared; %.1f of "
                 "%.1f GiB used)\n", p, st.seconds, double(st.bytes) / (1 << 20), st.blocks_shared,
                 double(store_->bytes()) / (1 << 30), double(store_->quota()) / (1 << 30));
    return 1;
  }
  // Record f into slot ts (empty, current) as its snapshot 0, then that snapshot restored: the state after f.pos
  // tokens, logits included. "" or why it was refused (the slot is empty then).
  std::string from_drive(int ts, const ragon::SessionStore::Found& f, const std::vector<uint32_t>& ids) {
    Slot& sl = sl_[size_t(ts)];
    if (sl.snap_pos.empty()) return "no snapshots";
    ragon::StoreIo io;
    io.kv = kv_pieces(m_.kv_bytes(ts, 0, int(f.pos)), f.pos);
    for (const Model::Bytes& b : m_.snap_state(ts, 0, true)) io.state.push_back({b.p, b.n});
    ragon::SessionStore::Stats st;
    const std::string why = store_->load(f.name, ids, io, &st);
    if (!why.empty()) return why;
    m_.snap_set_scalars(ts, 0, io.scalars);
    m_.snap_load(ts, 0, true);
    sl.snap_pos[0] = int(f.pos), sl.snap_full[0] = 1, sl.snap_disk[0] = 1, sl.snap_used[0] = ++tick_;
    std::fprintf(stderr, "reopen: %zu tokens read from the drive in %.3f s (%.0f MiB)\n", f.pos, st.seconds,
                 double(st.bytes) / (1 << 20));
    return "";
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
  bool stopping_ = false;
  std::deque<std::shared_ptr<Job>> q_;
  long running_ = 0;  // protected with the queue by mu_
  std::atomic<long> generation_tokens_{0}, evictions_{0};
  std::mutex stats_mu_;
  ragon::SpecStats spec_stats_;
  long draft_requests_ = 0;
  double commit_seconds_ = 0;  // deferred commits, outside Model::speculate's timers
};

// ---------------------------------------------------------------------------------------------------------------
// The server

// Whether the request carries the server's key (--api-key) as a Bearer token; never without one.
bool holds_key(const std::string& key, const HttpRequest& hr) {
  const auto a = hr.headers.find("authorization");
  return !key.empty() && a != hr.headers.end() && a->second == "Bearer " + key;
}

// --telemetry: the sender of the request spans, and the connections of the requests that have one.
class Spans {
 public:
  explicit Spans(const std::string& endpoint) : sender_(endpoint) {}
  // The span of a request that was read; null when it gets none. The connection's thread ends it with close().
  std::shared_ptr<RequestSpan> open(int fd, const HttpRequest& hr, const std::string& key) noexcept {
    try {
      const auto held = std::make_shared<std::optional<RequestSpan>>();
      open_span(*held, [this](std::string_view record) { sender_.send(record); }, hr.one("traceparent"),
                [&] { return holds_key(key, hr); });
      if (!*held) return nullptr;
      std::lock_guard<std::mutex> l(mu_);
      open_.insert(fd);
      if (stopped_) ::shutdown(fd, SHUT_RDWR);
      return {held, &**held};
    } catch (...) {
      return nullptr;
    }
  }
  // The request is over and its connection still open. A span that no answer closed: refused, or a server error.
  void close(int fd, RequestSpan& span) noexcept {
    span.close(false);
    std::lock_guard<std::mutex> l(mu_);
    open_.erase(fd);
    changed_.notify_all();
  }
  // An orderly stop: ends every open request as if its client had left, and sends what is queued.
  void stop() {
    std::unique_lock<std::mutex> l(mu_);
    stopped_ = true;
    for (const int fd : open_) ::shutdown(fd, SHUT_RDWR);
    changed_.wait(l, [&] { return open_.empty(); });
    sender_.finish();
  }

 private:
  SpanSender sender_;
  std::mutex mu_;
  std::condition_variable changed_;
  std::set<int> open_;
  bool stopped_ = false;
};

struct Server {
  Engine* engine = nullptr;
  std::shared_ptr<Spans> spans;  // --telemetry; null: no request has a span
  const Tokenizer* tok = nullptr;
  std::string model_name, model_dir, api_key;
  RepetitionDetection repetition = kRepetitionDefault;
  bool repetition_completed = false;
  int keepalive_ms = 15000;
  long started = std::time(nullptr);
  long admit_reserve_mb = 0;              // --admit-reserve-mb: 503 host_memory_low below it (0: off)
  ragon::MacMemory at_ready;              // the Mac's memory once the server was loaded (mac_request_mb)
  std::atomic<long> memory_refusals{0};
  int sessions = 0, sessions_planned = 0;  // the start's session slots, and the count its Mac's tier plans
  std::string sessions_note;              // metal_sessions_note: why a default start has fewer; empty when it has all
  int ane_channels = 0;                   // the Neural Engine split's channels (0: off)
  std::string ane_note;                   // why the start's memory or the GPU's default turned the split off; empty otherwise
#ifdef RAGON_HAS_GRAMMAR
  // Structured output: the vocabulary as the grammar sees it and the compiler (its cache locked inside); null: off.
  const ragon::grammar::Vocab* grammar_vocab = nullptr;
  ragon::grammar::Compiler* grammar_compiler = nullptr;
#endif
  ragon::serve::AutoToolGrammar auto_tool_grammar = ragon::serve::AutoToolGrammar::Off;
  bool late_reminders = false;     // --late-reminders: a late developer message stays in its place
  PictureLine* pictures = nullptr;  // --vision on; null: pictures are refused
  ragon::metal::PictureRowsBuffer* tower = nullptr;
};

// Drains the job's outbox to the socket until the engine closes it; keep-alives while the engine has not written.
// Returns whether the whole answer was sent. It looks for a client that left every kLeftEveryMs (serve/left.hpp): while
// a long prompt is read nothing is written, and the first write to a closed connection succeeds.
bool pump(int fd, Outbox& box, Job& job, int keepalive_ms, const std::function<void()>& keepalive) {
  using clock = std::chrono::steady_clock;
  clock::time_point silent = clock::now();  // since the last write
  for (;;) {
    std::string chunk;
    bool closed = false, wrote = false;
    {
      std::unique_lock<std::mutex> l(box.mu);
      box.cv.wait_for(l, std::chrono::milliseconds(kLeftEveryMs), [&] { return !box.buf.empty() || box.closed; });
      chunk.swap(box.buf);
      closed = box.closed;
      wrote = box.wrote;
    }
    if (closed && chunk.empty()) return true;  // a client that has the whole answer may be gone by now
    if (client_left(fd) || (!chunk.empty() && !write_all(fd, chunk))) {
      job.cancelled->store(true);
      return false;
    }
    if (closed) return true;
    if (!chunk.empty()) {
      silent = clock::now();
    } else if (keepalive_ms > 0 && !wrote && clock::now() - silent >= std::chrono::milliseconds(keepalive_ms)) {
      silent = clock::now();
      if (keepalive) keepalive();
    }
  }
}

struct ClientLeft {};  // while its request waited to read its pictures: nobody to answer

// The request of a body and its prompt's token ids, for the route that serves it and for /tokenize, which only counts
// them (`images` null). Throws ModelNotFound (a 404) and ClientLeft; any other error is a 400.
Request parse_body(const Server& S, int fd, const std::string& text, const std::string& route, std::vector<int>& prompt,
                   std::vector<ragon::PromptImage>* images) {
  const bool vision = S.pictures != nullptr;
  const char* refuses = vision ? nullptr : "Metal";  // a 400 for image parts, which the text-only parser would drop
  Request q = [&] {
    const json body = json::parse(text);
    return route == "responses" ? parse_responses_request(body, vision, true, refuses, S.late_reminders)
                                : parse_request(body, route.empty() ? body.contains("messages") : route == "chat", vision, refuses);
  }();
  q.model = base_model_of(q.model, S.model_name);
  prompt = q.prompt_ids.empty() ? S.tok->encode(q.prompt_text) : q.prompt_ids;
  for (int t : prompt)
    if (t < 0 || t >= S.tok->vocab_size())
      throw std::invalid_argument("prompt token " + std::to_string(t) + " is outside the vocabulary");
  if (vision && S.pictures->reads(prompt, q.image_urls)) {
    if (!S.pictures->attach(prompt, q.image_urls, images, [fd] { return client_left(fd); })) throw ClientLeft{};
    q.image_urls.clear();  // up to 64 MB, of which every choice would keep a copy
  }
  return q;
}

// POST /tokenize (API §2), as on the CUDA server: counted and not run. A prompt over the context is counted too, and low
// host memory does not refuse it, since it takes no session.
void tokenize(const Server& S, int fd, const HttpRequest& hr) {
  std::vector<int> prompt;
  try {
    parse_body(S, fd, hr.body, "", prompt, nullptr);
  } catch (const ClientLeft&) {
    return;
  } catch (const ModelNotFound& e) {
    write_all(fd, json_response(404, error_body(e.what(), "invalid_request_error", "model_not_found")));
    return;
  } catch (const ImageError& e) {
    write_all(fd, json_response(400, error_body(e.what(), "invalid_request_error", e.code)));
    return;
  } catch (const std::exception& e) {
    write_all(fd, json_response(400, error_body(e.what(), "invalid_request_error")));
    return;
  }
  write_all(fd, json_response(200, {{"tokens", prompt}, {"count", prompt.size()}, {"max_model_len", S.engine->max_context()}}));
}

void handle_generate(Server& S, int fd, const HttpRequest& hr, const std::string& route,
                     const std::shared_ptr<RequestSpan>& span) {
  // Admission on host memory, the CUDA server's rule (serve/host_memory.hpp): while available memory is below
  // --admit-reserve-mb a generation request is answered 503 host_memory_low with Retry-After before anything is
  // parsed or queued; a request already running is not touched.
  if (S.admit_reserve_mb > 0) {
    const long available_mb = ragon::mac_request_mb(ragon::read_mac_memory(), S.at_ready, host_available_mb());
    const std::string why = refuse_request(available_mb, S.admit_reserve_mb);
    if (!why.empty()) {
      S.memory_refusals.fetch_add(1);
      std::fprintf(stderr, "request refused: %s\n", why.c_str());
      if (span) span->failed("host_memory_low");
      write_all(fd, json_response(503, error_body(why, "server_error", "host_memory_low"), "Retry-After: 5\r\n"));
      return;
    }
  }
  const bool responses = route == "responses", chat = route == "chat";
  auto job = std::make_shared<Job>();
  job->route = route;
#ifdef RAGON_HAS_GRAMMAR
  std::optional<ragon::grammar::Grammar> grammar;  // the request's; every choice its own matcher of it
#endif
  try {
    job->req = parse_body(S, fd, hr.body, route, job->prompt, &job->images);
    if (!job->images.empty())
      job->picture_rows = [tower = S.tower, images = job->images](const ragon::PictureSpan& s) { return tower->rows(images[size_t(s.image)]); };
    Request& q = job->req;
    log_dropped_tools(q, route);
    identify(q, identity_of([&](std::string name) {
      for (char& ch : name) ch = char(std::tolower(static_cast<unsigned char>(ch)));
      return hr.one(name);
    }));
    q.repetition = resolve_repetition(q, S.repetition);
    const bool limited = q.thinking_budget >= 0 && q.reasoning;  // `thinking_token_budget`: nothing without thinking
    if (limited && S.engine->think_end() < 0)
      throw std::invalid_argument("thinking_token_budget: this model has no </think> token");
    if (limited && S.engine->bans_stops())
      throw std::invalid_argument("RAGON_METAL_IGNORE_EOS cannot be combined with thinking_token_budget");
#ifdef RAGON_HAS_GRAMMAR
    if (S.grammar_compiler)
      if (std::optional<ragon::grammar::Grammar> g = request_grammar(*S.grammar_compiler, q, S.auto_tool_grammar)) {
        if (S.engine->bans_stops())
          throw std::invalid_argument("RAGON_METAL_IGNORE_EOS cannot be combined with structured output");
        grammar = std::move(g);
      }
#endif
    for (int i = 0; i < job->req.n; ++i) {  // every choice has its own constraint
      const std::shared_ptr<Job> c = i ? add_choice(*job, i) : job;
#ifdef RAGON_HAS_GRAMMAR
      if (grammar) c->constraint = std::make_shared<GrammarConstraint>(*grammar, S.grammar_vocab->words());
#endif
      if (limited)
        c->constraint = std::make_shared<ThinkingBudget>(S.engine->mask_words(), q.thinking_budget, S.engine->think_end(),
                                                         c->constraint);
    }
#ifdef RAGON_HAS_GRAMMAR
  } catch (const ragon::grammar::Error& e) {  // the schema or the tools outside the subset: stage 1's code and text
    write_all(fd, json_response(400, error_body(e.what(), "invalid_request_error", e.code)));
    return;
#endif
  } catch (const ClientLeft&) {
    if (span) span->close(false);
    return;
  } catch (const ModelNotFound& e) {
    write_all(fd, json_response(404, error_body(e.what(), "invalid_request_error", "model_not_found")));
    return;
  } catch (const ImageError& e) {
    write_all(fd, json_response(400, error_body(e.what(), "invalid_request_error", e.code)));
    return;
  } catch (const std::exception& e) {
    write_all(fd, json_response(400, error_body(e.what(), "invalid_request_error")));
    return;
  }
  const Request req = job->req;
  const std::string model = req.model;  // the served one (parse_body)
  const long created = std::time(nullptr);
  const int max_ctx = S.engine->max_context();
  auto box = std::make_shared<Outbox>();
  box->span = span;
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
      void emit(const std::string& type, json payload, bool from_engine = true) {
        if (!stream) return;
        payload["type"] = type;
        payload["sequence_number"] = seq++;
        box->put("event: " + type + "\ndata: " + dump_json(payload) + "\n\n", from_engine);
      }
    };
    auto st = std::make_shared<State>();
    st->box = box;
    st->stream = req.stream;
    st->parser.emplace(req.reasoning, req.tools);
    st->items.emplace(req.custom_tools, [st](const std::string& type, json payload) { st->emit(type, std::move(payload)); });
    st->items->set_namespaces(req.tool_namespaces);
    auto response_obj = [st, created, model, notice = req.image_notice](const std::string& status) {
      json r = {{"id", st->id}, {"object", "response"}, {"created_at", created}, {"status", status},
                {"model", model}, {"output", st->items->output()}, {"tools", json::array()}};
      if (!notice.empty()) r["warning"] = notice;  // not in the output, which clients send back on later turns
      return r;
    };
    auto fail = [=](const std::string& msg, const std::string& code) {
      std::lock_guard<std::mutex> l(st->mu);
      if (box->span) box->span->failed(code);
      if (req.stream) {
        json failed = response_obj("failed");
        failed["error"] = {{"code", code}, {"message", msg}};
        st->emit("response.failed", {{"response", failed}});
      } else {
        box->put(json_response(code == kContextLengthExceeded ? 400 : 500, error_body(msg, error_type(code), code)));
      }
      box->close();
    };
    if (req.stream) box->put(head_of(200, "text/event-stream", -1), false);
    st->emit("response.created", {{"response", response_obj("in_progress")}}, false);
    if (exceeds_context(job->prompt.size(), max_ctx)) {
      fail(context_overflow_message(job->prompt.size(), max_ctx), kContextLengthExceeded);
    } else {
      job->sink.text = [st](const std::string& piece) {
        std::lock_guard<std::mutex> l(st->mu);
        st->items->deliver(st->parser->push(piece));
      };
      job->sink.error = fail;
      const bool repetition_completed = S.repetition_completed;
      job->sink.done = [=](const std::string& finish_in, int prompt_tokens, int completion_tokens, int cached,
                           int reasoning_tokens, const std::string&) {
        std::lock_guard<std::mutex> l(st->mu);
        if (box->span) box->span->output_tokens(completion_tokens);
        std::string finish = finish_in;
        st->items->deliver(st->parser->finish(finish));
        st->items->close();
        json resp = response_obj("in_progress");
        const std::string last_event = end_response(resp, finish, repetition_completed);
        resp["usage"] = {{"input_tokens", prompt_tokens},
                         {"input_tokens_details", {{"cached_tokens", cached}}},
                         {"output_tokens", completion_tokens},
                         {"output_tokens_details", {{"reasoning_tokens", reasoning_tokens}}},
                         {"total_tokens", prompt_tokens + completion_tokens}};
        if (req.stream) st->emit(last_event, {{"response", resp}});
        else box->put(json_response(200, resp));
        box->close();
      };
      if (req.stream) {
        const json in_progress = {{"response", response_obj("in_progress")}};
        keepalive = [st, in_progress] {
          std::lock_guard<std::mutex> l(st->mu);
          st->emit("response.in_progress", in_progress, false);
        };
      }
      if (span) span->admitted();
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
      std::optional<ChoiceLogprobs> logprobs;
      State(bool r, const json& t, bool pieces) : parser(r, t, pieces) {}
    };
    // What the choices share. Every sink call runs on an engine worker while it holds the model's turn (Engine::take),
    // so the choices' calls never overlap; the mutex says so where it matters, for the cost of an uncontended lock.
    struct Shared {
      std::mutex mu;
      ChoiceFan fan;
      explicit Shared(int n) : fan(n) {}
    };
    auto shared = std::make_shared<Shared>(req.n);
    const std::string id = new_id(chat ? "chatcmpl-" : "cmpl-");
    const Tokenizer* tok = S.tok;
    auto cancelled = job->cancelled;
    // One choice's callbacks: its index in the response, its own parser and logprobs.
    auto sink_for = [&](const int index) {
      Sink sink;
      auto st = std::make_shared<State>(req.reasoning, req.tools, req.stream && req.tool_stream);
      if (req.logprobs)
        st->logprobs.emplace(chat, req.top_logprobs, [tok](int t) { return tok->token_bytes(t); });
      auto chunk_of = [=](json delta, json finish, json logprobs = json()) {
        json c = {{"id", id}, {"object", chat ? "chat.completion.chunk" : "text_completion"}, {"created", created},
                  {"model", model}};
        json choice = {{"index", index}};
        if (chat) choice["delta"] = std::move(delta);
        else choice["text"] = delta.is_string() ? delta : json("");
        if (!logprobs.is_null()) choice["logprobs"] = std::move(logprobs);
        choice["finish_reason"] = std::move(finish);
        if (chat && index == 0 && !req.image_notice.empty() && choice["delta"].contains("role")) c["warning"] = req.image_notice;
        c["choices"] = json::array({choice});
        return c;
      };
      auto sse = [box](const json& c) { box->put("data: " + dump_json(c) + "\n\n"); };
      // A streamed chunk carries the logprobs of the tokens produced since the previous chunk (a token's text may
      // follow its entry by a chunk when the decoder or the parser held it back).
      auto chunk_logprobs = [st] { return st->logprobs ? st->logprobs->take() : json(); };
      auto deliver = [=](const OutputParser::Delta& d) {
        st->content += d.content;
        st->reasoning += d.reasoning;
        if (!req.stream) {
          st->calls.insert(st->calls.end(), d.tool_calls.begin(), d.tool_calls.end());
          return;
        }
        if (!chat) {
          if (!d.content.empty()) sse(chunk_of(json(d.content), nullptr, chunk_logprobs()));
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
        if (!d.call_pieces.empty()) {  // the id, type and name on a call's first piece only
          json calls = json::array();
          for (const auto& p : d.call_pieces) {
            json call = {{"index", p.index}};
            if (!p.name.empty()) {
              call["id"] = new_id("call_");
              call["type"] = "function";
              call["function"]["name"] = p.name;
            }
            call["function"]["arguments"] = p.arguments;
            calls.push_back(std::move(call));
          }
          delta["tool_calls"] = calls;
        }
        if (delta.size() > 0) sse(chunk_of(delta, nullptr, chunk_logprobs()));
      };
      sink.text = [=](const std::string& piece) {
        std::lock_guard<std::mutex> l(shared->mu);
        if (shared->fan.closed) return;
        deliver(chat ? st->parser.push(piece) : OutputParser::Delta{{}, piece, {}});
      };
      if (req.logprobs)
        sink.logprobs = [st](const std::vector<TokenLogprob>& entries) { st->logprobs->add(entries); };
      sink.error = [=](const std::string& msg, const std::string& code) {
        std::lock_guard<std::mutex> l(shared->mu);
        if (shared->fan.closed) return;
        if (box->span) box->span->failed(code);
        const json error = error_body(msg, error_type(code), code);
        if (req.stream) box->put(stream_error_tail(error, chunk_of(json::object(), kStreamErrorFinish)));
        else box->put(json_response(code == kContextLengthExceeded ? 400 : 500, error));
        shared->fan.closed = true;
        cancelled->store(true);  // the other choices stop: the response is over
        box->close();
      };
      sink.done = [=](const std::string& finish_in, int prompt_tokens, int completion_tokens, int cached,
                      int reasoning_tokens, const std::string& matched_stop) {
        std::lock_guard<std::mutex> l(shared->mu);
        if (shared->fan.closed) return;
        std::string finish = finish_in;
        if (chat) deliver(st->parser.finish(finish));
        const bool name_stop = req.return_matched_stop && !matched_stop.empty();
        ChoiceFan& fan = shared->fan;
        const bool last = fan.finish(index, completion_tokens, reasoning_tokens, cached);
        const json usage = fan.usage(prompt_tokens, chat);
        if (last && box->span) box->span->output_tokens(fan.completion);
        if (req.stream) {
          // Entries still pending (their text held back to the end) ride on the finish chunk.
          json end = chunk_of(json::object(), finish, st->logprobs && st->logprobs->pending() ? st->logprobs->take() : json());
          if (name_stop) end["choices"][0]["matched_stop"] = matched_stop;
          sse(end);
          if (!last) return;
          if (req.include_usage)
            sse({{"id", id}, {"object", chat ? "chat.completion.chunk" : "text_completion"}, {"created", created},
                 {"model", model}, {"choices", json::array()}, {"usage", usage}});
          box->put("data: [DONE]\n\n");
          box->close();
          return;
        }
        json choice = {{"index", index}, {"finish_reason", finish}};
        if (name_stop) choice["matched_stop"] = matched_stop;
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
        if (st->logprobs) choice["logprobs"] = st->logprobs->take();
        fan.choices[size_t(index)] = std::move(choice);
        if (!last) return;
        json body = {{"id", id}, {"object", chat ? "chat.completion" : "text_completion"}, {"created", created},
                     {"model", model}, {"choices", fan.choices}, {"usage", usage}};
        if (!req.image_notice.empty()) body["warning"] = req.image_notice;
        box->put(json_response(200, body));
        box->close();
      };
      return sink;
    };
    job->sink = sink_for(0);
    for (size_t i = 0; i < job->forks.size(); ++i) job->forks[i]->sink = sink_for(int(i) + 1);
    if (req.stream) {
      box->put(head_of(200, "text/event-stream", -1), false);
      keepalive = [box] { box->put(": keep-alive\n\n", false); };
    }
    if (span) span->admitted();
    S.engine->submit(job);
  }
  const bool delivered = pump(fd, *box, *job, req.stream ? S.keepalive_ms : 0, keepalive);
  if (span) span->close(delivered);
}

// The route of a generation request, else null.
const char* generation_route(const HttpRequest& hr) {
  if (hr.method != "POST") return nullptr;
  if (hr.path.ends_with("/responses")) return "responses";
  if (hr.path.ends_with("/chat/completions")) return "chat";
  return hr.path == "/v1/completions" ? "completions" : nullptr;
}

// Answers a request; `refused`: the status of one that read_request refused, else 0. `span`: null without one.
void answer(Server& S, int fd, const HttpRequest& hr, int refused, const std::shared_ptr<RequestSpan>& span) {
  if (refused) {
    write_all(fd, json_response(refused, error_body(reason_of(refused), "invalid_request_error")));
    return;
  }
  if (hr.path == "/health" || hr.path == "/healthz") {
    write_all(fd, head_of(200, "text/plain", 2) + "ok");
    return;
  }
  if (hr.method == "GET" && hr.path == kVersionPath) {  // before the key: anyone may ask
    write_all(fd, json_response(200, version_answer(std::getenv(kReleaseVariable))));
    return;
  }
  if (!S.api_key.empty() && !holds_key(S.api_key, hr)) {
    write_all(fd, json_response(401, error_body("invalid API key", "invalid_request_error", "invalid_api_key")));
    return;
  }
  const int max_ctx = S.engine->max_context();
  if (hr.method == "GET" && hr.path == "/v1/models") {
    json m = {{"id", S.model_name}, {"object", "model"}, {"created", S.started}, {"owned_by", "ragon-engine"},
              {"root", S.model_name}, {"max_model_len", max_ctx}};
    write_all(fd, json_response(200, {{"object", "list"}, {"data", json::array({m})}}));
    return;
  }
  if (hr.method == "GET" && hr.path == "/spec_stats") {
    write_all(fd, json_response(200, S.engine->spec_stats()));
    return;
  }
  if (hr.method == "GET" && hr.path == "/metrics") {
    std::string out;
    auto counter = [&](const char* name, long v, const char* help) {
      out += std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " counter\n" + name + "{model_name=\"" +
             S.model_name + "\"} " + std::to_string(v) + "\n";
    };
    counter("sglang:generation_tokens_total", S.engine->generation_tokens(), "Generated tokens.");
    counter("ragon:memory_refusals_total", S.memory_refusals.load(),
            "Generation requests answered 503 because host memory was below --admit-reserve-mb.");
    counter("ragon:session_evictions_total", S.engine->evictions(), "Resident sessions replaced by a new session.");
    auto gauge = [&](const char* name, long v, const char* help) {
      out += std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " gauge\n" + name + "{model_name=\"" +
             S.model_name + "\"} " + std::to_string(v) + "\n";
    };
    const auto [running, queued] = S.engine->request_counts();
    gauge("sglang:num_running_reqs", running, "Requests being prefilled or generated.");
    gauge("sglang:num_queue_reqs", queued, "Requests waiting for the engine.");
    gauge("sglang:max_total_num_tokens", long(S.sessions) * max_ctx, "Total token capacity of the resident sessions.");
    gauge("ragon:sessions", S.sessions, "Resident session slots.");
    gauge("ragon:sessions_planned", S.sessions_planned,
          "Session slots this Mac's tier plans (or --sessions); more than ragon:sessions when memory was short at start.");
    gauge("ragon:neural_engine_channels", S.ane_channels,
          "Intermediate channels of the Neural Engine split; 0 when it is off (no room beside the sessions, off by default on this GPU, or not set up).");
    write_all(fd, head_of(200, "text/plain; version=0.0.4", long(out.size())) + out);
    return;
  }
  if (hr.method == "GET" && (hr.path == "/model_info" || hr.path == "/get_model_info")) {
    json info = {{"model_path", S.model_name}, {"is_generation", true}, {"has_image_understanding", bool(S.pictures)},
                 {"backend", "metal"}, {"max_model_len", max_ctx},
                 {"context_length", max_ctx}, {"sessions", S.sessions},
                 {"sessions_planned", S.sessions_planned}, {"sessions_note", S.sessions_note},
                 {"neural_engine_channels", S.ane_channels}, {"neural_engine_note", S.ane_note}};
    write_all(fd, json_response(200, info));
    return;
  }
  if (hr.method == "POST" && hr.path == "/tokenize") return tokenize(S, fd, hr);
  if (const char* route = generation_route(hr)) return handle_generate(S, fd, hr, route, span);
  write_all(fd, json_response(404, error_body("no route " + hr.method + " " + hr.path, "invalid_request_error")));
}

void handle(Server& S, int fd) {
  HttpRequest hr;
  int refused = 0;
  if (!read_request(fd, hr, refused) && !refused) return;
  const std::shared_ptr<RequestSpan> span =
      S.spans && generation_route(hr) ? S.spans->open(fd, hr, S.api_key) : nullptr;
  try {
    answer(S, fd, hr, refused, span);
  } catch (...) {
    if (span) span->failed("server_error"), S.spans->close(fd, *span);
    throw;
  }
  if (span) S.spans->close(fd, *span);
}

constexpr int kSpecBlock = 8;  // the draft block on the M5 Max (lane 7 sweep)
// What a server allocates after its start beside the checkpoints' files and the session slots: the plan counts every
// checkpoint byte although the GPU wraps part of the files in place, so the start allocation itself fits in the plan
// (Qwen3.8-27B, 4 x 262,144 on the M2 Ultra: device allocated 86.87 GiB, 3.6 GiB under files + slots); buffers made
// on the first request add 0.45 GiB. 1 GiB covers that growth.
constexpr size_t kMetalScratchBytes = size_t(1) << 30;

int usage() {
  std::fprintf(stderr,
               "usage: ragon-serve --model DIR [--host 127.0.0.1] [--port 8000] [--served-model-name NAME] "
               "[--max-context N] [--chunk C] [--keepalive-seconds N] [--repetition-detection P,p,R,K|off] "
               "[--repetition-report incomplete|completed] [--api-key KEY] [--pretokenizer production|checkpoint] "
               "[--draft DIR [--spec-block N] [--sparse-head-dir DIR]] [--sessions N] [--reopen memory|off|DIR (default memory)] "
               "[--host-reserve-mb MB] [--admit-reserve-mb MB] [--start-wait-seconds S (default 120)] [--telemetry ENDPOINT] "
               "[--auto-tool-grammar off|names|custom|on] [--stray-think-end on|off (default off)] [--late-reminders on|off (default off)] "
               "[--vision on|off (default off)]\n");
  std::fputs(ragon::serve::kAutoToolGrammarHelp, stderr);
  return 2;
}

}  // namespace

// The drive tier's namespace: what changes the saved bytes. The model, drafter and sparse-head files (name, size,
// modification time), this executable, the chunk and every RAGON_ setting but the key, the keepalive, the room, the wait
// at the start and the release's name; another value of any of them starts an empty store (the old one is deleted), so
// a saved state is never read by a build or a model that did not write it.
static uint64_t store_namespace(const std::vector<std::string>& dirs, int chunk, char** envp) {
  std::vector<std::string> parts{"chunk=" + std::to_string(chunk)};
  auto file = [&](const std::string& f) {
    struct stat sb{};
    if (stat(f.c_str(), &sb) == 0 && S_ISREG(sb.st_mode))
      parts.push_back(f + ":" + std::to_string(sb.st_size) + ":" + std::to_string(sb.st_mtimespec.tv_sec) + "." +
                      std::to_string(sb.st_mtimespec.tv_nsec));
  };
  for (const std::string& d : dirs)
    if (DIR* dp = opendir(d.c_str())) {
      while (dirent* e = readdir(dp)) file(d + "/" + e->d_name);
      closedir(dp);
    }
  char exe[4096];
  uint32_t n = sizeof exe;
  if (_NSGetExecutablePath(exe, &n) == 0) file(exe);
  for (char** e = envp; *e; ++e) {
    const std::string v = *e;
    if (v.rfind("RAGON_", 0) == 0 && v.rfind("RAGON_API_KEY=", 0) && v.rfind("RAGON_KEEPALIVE_SECONDS=", 0) &&
        v.rfind("RAGON_REOPEN_ROOM_GIB=", 0) && v.rfind("RAGON_START_WAIT_SECONDS=", 0) &&
        v.rfind(std::string(kReleaseVariable) + "=", 0))
      parts.push_back(v);
  }
  std::sort(parts.begin(), parts.end());
  uint64_t h = 0x52474e5345535331ull;  // the namespace format, version 1
  for (const std::string& x : parts) {
    std::vector<uint32_t> v(x.begin(), x.end());
    h = ragon::ids_hash(v.data(), v.size(), h);
  }
  return h;
}

int main(int argc, char** argv, char** envp) try {
  const bool freed_returned = mac_returns_freed_blocks(argv);  // may start the program again, so nothing comes before it
  @autoreleasepool {
    std::string model_dir, host = "127.0.0.1", name, pretokenizer = "production", repetition_arg, report = "incomplete";
    std::string api_key = std::getenv("RAGON_API_KEY") ? std::getenv("RAGON_API_KEY") : "";
    // --reopen memory is the default: it keeps 0.95 MiB of logits a snapshot (3.8 MiB a slot at 4 snapshots) and
    // costs nothing per request (A/B on an M5 Pro: every row within 2 %); the drive tier (DIR) stays opt-in because
    // the request that evicts a long conversation pays its write (0.8 s at 100K).
    std::string draft_dir, sparse_head_dir, reopen = "memory";
    const long total_mb = host_total_mb();
    const uint64_t memsize = total_mb > 0 ? uint64_t(total_mb) << 20 : 0;
    uint16_t port = 8000;
    int max_ctx = metal_default_context(memsize), chunk = 2048, keepalive_s = 15, spec_block = 0;
    std::optional<int> requested_sessions;
    bool context_given = false;
    std::optional<long> requested_host_reserve_mb;
    std::optional<std::string> telemetry;  // --telemetry: the local telemetry writer's endpoint
    long admit_reserve_mb = metal_admit_reserve_mb(memsize);
    long start_wait_s = kMetalStartWaitSeconds;
    ragon::serve::AutoToolGrammar auto_tool_grammar = ragon::serve::AutoToolGrammar::Off;
    bool stray_think_end = false, late_reminders = false;
    std::string vision = "off";
    const ragon::serve::Switch switches[] = {
        {"--auto-tool-grammar", "RAGON_AUTO_TOOL_GRAMMAR", &auto_tool_grammar},
        {"--stray-think-end", "RAGON_STRAY_THINK_END", &stray_think_end},
        {"--late-reminders", "RAGON_LATE_REMINDERS", &late_reminders},
    };
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) {
          std::fprintf(stderr, "%s needs a value\n", a.c_str());
          std::exit(2);
        }
        return argv[++i];
      };
      if (a == "--help") {
        usage();
        return 0;
      }
      if (a == "--model") model_dir = next();
      else if (a == "--host") host = next();
      else if (a == "--port") port = ragon::link::port_number(a, next());
      else if (a == "--served-model-name") name = next();
      else if (a == "--max-context") max_ctx = std::atoi(next().c_str()), context_given = true;
      else if (a == "--chunk") chunk = std::atoi(next().c_str());
      else if (a == "--keepalive-seconds") keepalive_s = std::atoi(next().c_str());
      else if (a == "--repetition-detection") repetition_arg = next();
      else if (a == "--repetition-report") report = next();
      else if (a == "--api-key") api_key = next();
      else if (a == "--pretokenizer") pretokenizer = next();
      else if (a == "--draft") draft_dir = next();
      else if (a == "--spec-block") {
        const auto value = next();
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, spec_block);
        if (parsed.ec != std::errc{} || parsed.ptr != end || spec_block < 2 || spec_block > 15) {
          std::fprintf(stderr, "--spec-block needs an integer from 2 to 15\n");
          return 2;
        }
      }
      else if (a == "--sparse-head-dir") sparse_head_dir = next();
      else if (a == "--sessions") requested_sessions = std::atoi(next().c_str());
      else if (a == "--reopen") reopen = next();
      else if (a == "--host-reserve-mb") requested_host_reserve_mb = std::atol(next().c_str());
      else if (a == "--admit-reserve-mb") admit_reserve_mb = std::atol(next().c_str());
      else if (a == "--telemetry") telemetry = next();
      else if (a == "--vision") vision = next();
      else if (a == "--start-wait-seconds") start_wait_s = std::atol(next().c_str());
      else if (const ragon::serve::Switch* s = ragon::serve::find_switch(switches, a)) {
        if (!s->set(next())) return usage();
      }
      else return usage();
    }
    if (model_dir.empty() || max_ctx < 2 || chunk < 1 || (requested_sessions && (*requested_sessions < 1 || *requested_sessions > 16)) ||
        requested_host_reserve_mb.value_or(0) < 0 || admit_reserve_mb < 0 ||
        (report != "incomplete" && report != "completed") || (vision != "on" && vision != "off") ||
        (pretokenizer != "production" && pretokenizer != "checkpoint") || reopen.empty())
      return usage();
    while (model_dir.size() > 1 && model_dir.back() == '/') model_dir.pop_back();
    if (name.empty()) name = model_dir.substr(model_dir.find_last_of('/') + 1);
    if (const char* k = std::getenv("RAGON_KEEPALIVE_SECONDS")) keepalive_s = std::atoi(k);
    if (const char* w = std::getenv("RAGON_START_WAIT_SECONDS")) start_wait_s = std::atol(w);
    if (start_wait_s < 0 || ragon::serve::read_switch_env(switches)) return usage();

    // Session slots: each has its own KV cache and recurrent state (no re-read when conversations alternate), and
    // RAGON_METAL_SNAPSHOTS (default 4) snapshots of its recurrent state, for forks and re-rendered histories.
    const char* sn = std::getenv("RAGON_METAL_SNAPSHOTS");
    const int snaps = sn ? std::max(0, std::atoi(sn)) : 4;
    const std::string head_dir = draft_dir.empty() ? "" : sparse_head_dir.empty() ? draft_dir + "/sparse-head"
                                                                                  : sparse_head_dir;

    // A default start keeps the request reserve free (owner ruling 12-08: no start margin on top), never less than the
    // tier's own (--admit-reserve-mb 0 disables the request guard, not the start's headroom). An explicit host reserve
    // remains available for a manually sized pool. Both checks run before loading weights or opening Metal.
    const long default_reserve_mb = std::max(metal_admit_reserve_mb(memsize), admit_reserve_mb);
    const long host_reserve_mb = requested_sessions ? requested_host_reserve_mb.value_or(default_reserve_mb)
                                                   : std::max(default_reserve_mb, requested_host_reserve_mb.value_or(0));
    const ragon::metal::SlotShape shape = Model::plan_shape(model_dir, draft_dir, chunk);
    MemoryPlan plan;
    plan.weights = checkpoint_bytes(model_dir) + checkpoint_bytes(draft_dir) + checkpoint_bytes(head_dir);
    plan.per_session = ragon::metal::session_bytes(shape, max_ctx, snaps);
    plan.scratch = kMetalScratchBytes;
    const auto no_pictures = [](const std::exception& e) {
      std::fprintf(stderr, "ragon-serve: refused to start: pictures: %s\n", e.what());
      return 3;
    };
    ragon::metal::PicturePlan picture_plan;
    if (vision == "on") try {
      picture_plan = ragon::metal::plan_pictures(model_dir, plan, max_ctx, freed_returned);
    } catch (const std::exception& e) {
      return no_pictures(e);
    }
    if (in_addr v4{}; inet_pton(AF_INET, host.c_str(), &v4) != 1) {
      std::fprintf(stderr, "--host %s: not an IPv4 address\n", host.c_str());
      return 2;
    }
    // Before the wait for memory and the load: a taken port costs neither.
    ragon::link::HeldPort held(host, port, "--port", ragon::link::Addresses::first);
    long avail = host_available_mb();
    const StartWaitIo wait_io{host_available_mb, [] { std::this_thread::sleep_for(std::chrono::seconds(1)); },
                              [](const std::string& line) { std::fprintf(stderr, "ragon-serve: %s\n", line.c_str()); }};
    // Below 64 GB a default start does not refuse: one session at a context that fits, else with a warning.
    std::string small_mac_warning;
    const auto slot_bytes = [&](int c) { return ragon::metal::session_bytes(shape, c, snaps); };
    const auto why = metal_start(plan, memsize, avail, requested_sessions.value_or(0), host_reserve_mb, start_wait_s,
                                 wait_io, max_ctx, context_given, slot_bytes, small_mac_warning);
    if (!why.empty()) {
      std::fprintf(stderr, "ragon-serve: refused to start: %d tokens per session: %s\n", max_ctx, why.c_str());
      return 3;
    }
    // --reopen DIR and --telemetry: SIGTERM and SIGINT are taken by one thread (below) that first saves the kept
    // conversations, or ends the open requests and sends their spans; blocked here, after the start's wait for memory
    // (a stop during it ends the process) and before any thread starts, so every thread inherits the mask.
    const bool drive = reopen != "off" && reopen != "memory";
    sigset_t stop_sigs;
    sigemptyset(&stop_sigs);
    sigaddset(&stop_sigs, SIGTERM), sigaddset(&stop_sigs, SIGINT);
    const bool saves = drive && snaps > 0;
    if (saves || telemetry) pthread_sigmask(SIG_BLOCK, &stop_sigs, nullptr);
    const int sessions = plan.session_count;
    const std::string pictures_plan = plan.vision ? ", pictures " + gb(plan.vision + plan.picture_patches) : "";
    std::fprintf(stderr, "metal serve: memory plan %s (weights %s, %d sessions x %s, scratch %s%s), %ld MB available, "
                 "kept free %ld MB; requests refused below %ld MB\n", gb(plan.total()).c_str(), gb(plan.weights).c_str(),
                 sessions, gb(plan.per_session).c_str(), gb(plan.scratch).c_str(), pictures_plan.c_str(), avail, host_reserve_mb, admit_reserve_mb);
    const std::string sessions_note =
        !small_mac_warning.empty() ? small_mac_warning
                                   : metal_sessions_note(plan, memsize, avail, requested_sessions.value_or(0), host_reserve_mb);
    if (!sessions_note.empty()) std::fprintf(stderr, "metal serve: %s\n", sessions_note.c_str());

    Server S;
    S.model_name = name;
    S.model_dir = model_dir;
    S.api_key = api_key;
    S.keepalive_ms = std::max(0, keepalive_s) * 1000;
    S.admit_reserve_mb = admit_reserve_mb;
    S.sessions = sessions, S.sessions_note = sessions_note;
    S.sessions_planned = requested_sessions.value_or(metal_tier_sessions(memsize));
    S.repetition_completed = report == "completed";
    if (telemetry) {  // an endpoint nothing can listen on is refused before the load; one nobody listens on yet is not
      try {
        S.spans = std::make_shared<Spans>(*telemetry);
      } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "ragon-serve: %s\n", e.what());
        return 2;
      }
    }
    if (telemetry && !saves)  // a stop during the load too; the process then ends by the signal, as without the switch
      std::thread([stop_sigs, spans = S.spans] {
        int sig = 0;
        sigwait(&stop_sigs, &sig);
        spans->stop();
        pthread_sigmask(SIG_UNBLOCK, &stop_sigs, nullptr);
        raise(sig);
        _exit(128 + sig);  // the signal was ignored: no server goes on without its open requests
      }).detach();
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
    sp.stray_think_end = stray_think_end;
    sp.im_start = tok.token_id("<|im_start|>");
    sp.im_end = tok.token_id("<|im_end|>");
    if (const auto one = tok.encode("\n"); one.size() == 1) sp.newline = one[0];
    if (const auto two = tok.encode("\n\n"); two.size() == 1) sp.blank_line = two[0];

    Queue q;
    q.open();
    std::optional<PictureLine> pictures;
    std::optional<ragon::metal::PictureRowsBuffer> tower;
    if (vision == "on") try {
      const int pad = tok.token_id("<|image_pad|>");
      if (pad < 0) throw std::runtime_error("the tokenizer has no <|image_pad|>");
      // What Metal will not read in place must fit as well, by the start's own rule: only a Mac below 64 GB may take some of
      // the reserve for it, with the warning. The sessions and their context are settled.
      tower.emplace(q, model_dir, picture_plan, [&](size_t more) {
        if (!more) return;
        MemoryPlan with = plan;
        with.vision += more;
        int context = max_ctx;
        std::string warning;
        const std::string why = metal_start(with, memsize, avail, requested_sessions.value_or(0), host_reserve_mb, 0, wait_io,
                                            context, true, slot_bytes, warning);
        if (!why.empty() || with.session_count != sessions)
          throw std::runtime_error(gb(more) + " of the tower cannot be read in place: no room for " + std::to_string(sessions) +
                                   " sessions with them" + (why.empty() ? "" : ": " + why));
        if (!warning.empty()) {
          std::fprintf(stderr, "metal serve: %s\n", warning.c_str());
          S.sessions_note = warning;
        }
      });
      pictures.emplace(pad, max_ctx);
      S.tower = &*tower, S.pictures = &*pictures;
      std::fprintf(stderr, "metal serve: pictures on (--vision on): a BF16 tower of %d tensors, %s, and at most %s of workspace; at "
                   "most %s of prepared pictures in all requests\n", picture_plan.weights.tensors, gb(picture_plan.weights.bytes).c_str(),
                   gb(kPictureTowerBytes).c_str(), gb(plan.picture_patches).c_str());
    } catch (const std::exception& e) {
      return no_pictures(e);
    } else {
      std::fprintf(stderr, "metal serve: pictures off (--vision off, the default)\n");
    }
    Model m;
    const double t0 = now_s();
    // The Neural Engine split runs only in the memory the plan leaves (metal_ane_room_mb) unless RAGON_METAL_ANE is set.
    m.set_ane_room_mb(std::getenv("RAGON_METAL_ANE") ? -1 : metal_ane_room_mb(plan, avail, host_reserve_mb, admit_reserve_mb));
    m.load(q, model_dir, max_ctx, chunk);
    S.ane_channels = m.ane_channels(), S.ane_note = m.ane_note();
    const char* ie = std::getenv("RAGON_METAL_IGNORE_EOS");
    const bool ignore_eos = ie && std::atoi(ie) == 1;
    std::fprintf(stderr, "metal serve: %s loaded in %.1f s, max context %d, chunk %d%s\n", name.c_str(), now_s() - t0,
                 max_ctx, chunk, ignore_eos ? ", END TOKENS BANNED (RAGON_METAL_IGNORE_EOS=1)" : "");
    if (!draft_dir.empty()) {
      m.draft_load(draft_dir);
      if (spec_block <= 0) spec_block = kSpecBlock;
      spec_block = std::min(spec_block, m.draft_block());
      if (spec_block < 2) {
        std::fprintf(stderr, "metal serve: drafter block must support at least two rows\n");
        return 2;
      }
      // the drafter's sparse head (its own "drafter head: ..." line), <draft>/sparse-head without the flag
      m.sparse_head_load(head_dir);
      std::fprintf(stderr, "metal serve: drafter %s, block %d\n", draft_dir.c_str(), spec_block);
    }
    const bool reserve_snapshots = metal_entry_tier(memsize);
    m.slots_init(sessions, snaps, reserve_snapshots);
    if (reserve_snapshots && Queue::wire_refused_bytes) {
      std::fprintf(stderr, "ragon-serve: refused to start: %zu bytes could not be locked for the entry plan\n",
                   Queue::wire_refused_bytes);
      return 3;
    }
    if (!(m.slot_shape() == shape)) {  // the start's plan must be what was allocated
      std::fprintf(stderr, "metal serve: the memory plan's slot (%zu bytes) is not the slot allocated (%zu bytes)\n",
                   ragon::metal::slot_bytes(shape, max_ctx), m.slot_bytes());
      return 2;
    }
    std::fprintf(stderr, "metal serve: %d session slot%s of %.2f GiB, %d snapshots of %.0f MiB a slot\n", sessions,
                 sessions == 1 ? "" : "s", double(m.slot_bytes()) / (1 << 30), snaps, double(m.snap_bytes()) / (1 << 20));
    // --reopen memory: a prompt sent again (a reopened conversation) starts from the snapshot where it was read
    // (its logits row kept with it, 0.95 MiB a snapshot) and reads nothing.
    if (reopen != "off" && snaps == 0) std::fprintf(stderr, "metal serve: --reopen needs snapshots, off\n");
    if (std::getenv("RAGON_METAL_MEMLOG")) m.mem_log("loaded");
    Engine engine(m, tok, sp, max_ctx, chunk, ignore_eos, spec_block, reopen != "off" && snaps > 0);
    // Structured output on Metal is OFF by default until its paired quality night reads EQUAL (an agent turn that
    // offers a grammar tool is a constrained request, and its masked acceptance changes sampled text); RAGON_STRUCTURED=1 turns it on in a
    // build with RAGON_GRAMMAR. Off, those fields are read and not enforced, as before the grammar was wired in.
#ifdef RAGON_HAS_GRAMMAR
    std::unique_ptr<ragon::grammar::Vocab> grammar_vocab;
    std::unique_ptr<ragon::grammar::Compiler> grammar_compiler;
#endif
    bool structured = false;
    if (const char* e = std::getenv("RAGON_STRUCTURED"); e && std::string(e) == "1") {
#ifdef RAGON_HAS_GRAMMAR
      grammar_vocab = std::make_unique<ragon::grammar::Vocab>(tok, m.vocab());
      grammar_compiler = std::make_unique<ragon::grammar::Compiler>(*grammar_vocab);
      S.grammar_vocab = grammar_vocab.get();
      S.grammar_compiler = grammar_compiler.get();
      structured = true;
      std::fprintf(stderr, "structured output on: response_format, text.format, tool_choice, parallel_tool_calls and "
                           "custom-tool grammars are enforced (RAGON_STRUCTURED=1)\n");
#else
      std::fprintf(stderr, "RAGON_STRUCTURED=1 ignored: this build has no grammar library (RAGON_GRAMMAR)\n");
#endif
    } else {
      std::fprintf(stderr, "structured output off (the Metal default; RAGON_STRUCTURED=1 turns it on): those fields "
                           "are read and not enforced\n");
    }
    S.auto_tool_grammar = auto_tool_grammar;
    std::fprintf(stderr, "%s\n",
                 ragon::serve::auto_tool_grammar_line(structured, auto_tool_grammar).c_str());
    std::fprintf(stderr, "%s\n", ragon::serve::stray_think_end_line(stray_think_end));
    S.late_reminders = late_reminders;
    std::fprintf(stderr, "%s\n", ragon::serve::late_reminders_line(late_reminders));
    std::fprintf(stderr, "metal serve: reopen %s\n", reopen == "off" || snaps == 0 ? "off" : drive ? "memory and drive" : "memory");
    S.engine = &engine;
    if (saves) {
      ragon::SessionStore::Options o;
      o.dir = reopen;
      std::vector<std::string> dirs{model_dir};
      if (!draft_dir.empty()) dirs.push_back(draft_dir), dirs.push_back(head_dir);
      o.ns = store_namespace(dirs, chunk, envp);
      o.row_bytes = m.kv_row_bytes();
      o.state_bytes = m.snap_state_bytes();
      // RAGON_REOPEN_ROOM_GIB: a smaller room than the rule's min(25 % of the free space, 64 GiB), never a larger one
      if (const char* r = std::getenv("RAGON_REOPEN_ROOM_GIB")) o.quota = uint64_t(std::max(0.0, std::atof(r)) * (1ull << 30));
      auto st = std::make_unique<ragon::SessionStore>(o);
      std::fprintf(stderr, "metal serve: reopen drive %s: %zu conversations, %.1f of %.1f GiB (%s)\n", st->path().c_str(),
                   st->records(), double(st->bytes()) / (1 << 30), double(st->quota()) / (1 << 30), st->scan_note.c_str());
      engine.attach_store(std::move(st));
    }

    signal(SIGPIPE, SIG_IGN);
    const int ls = int(held.listen(64));
    const int one = 1;
    S.at_ready = ragon::mac_ready_memory(ragon::read_mac_memory,
                                         [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); });
    std::fprintf(stderr, "metal serve: %s\n", mac_ready_line(S.at_ready, host_available_mb()).c_str());
    if (!freed_returned)
      std::fprintf(stderr, "metal serve: macOS may keep charging this server for memory it has freed, up to gigabytes after "
                           "large requests: MallocLargeCache=0 did not take effect\n");
    std::fprintf(stderr, "metal serve: listening on %s:%d\n", host.c_str(), port);
    std::fflush(stderr);
    if (saves) {
      // Last of the start: it uses the engine, which a start that fails takes down. A signal that came before waits for it.
      // SIGTERM/SIGINT: save, then exit 0; a second signal or 30 s without the save done exits 1 at once.
      std::thread([stop_sigs, &engine, spans = S.spans] {
        int sig = 0;
        sigwait(&stop_sigs, &sig);
        std::fprintf(stderr, "metal serve: signal %d: saving the kept conversations\n", sig);
        std::fflush(stderr);
        std::thread([stop_sigs] {
          int again = 0;
          std::thread([] {
            std::this_thread::sleep_for(std::chrono::seconds(30));
            std::fprintf(stderr, "metal serve: the save at exit took over 30 s: stopped, the rest not saved\n");
            _exit(1);
          }).detach();
          sigwait(&stop_sigs, &again);
          _exit(1);
        }).detach();
        engine.flush_to_drive();
        if (spans) spans->stop();
        _exit(0);
      }).detach();
    }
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
} catch (const std::exception& e) {  // a start that cannot go on (no memory for the load, no port) is a refusal, not an abort
  std::fprintf(stderr, "ragon-serve: %s\n", e.what());
  return 2;
}
