#include "advisor/pair.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>
#include <string>
#include <type_traits>

#include "advisor/reuse.hpp"

namespace ragon::advisor {

using link::Code;
using link::decode_picks;
using link::encode_picks;
using link::Event;
using link::Header;
using link::Kind;
using link::Message;
using link::Ms;
namespace flag = link::flag;

namespace {

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// An ERROR frame's payload: the code u32, then the reason in words.
std::vector<uint8_t> error_payload(Code code, std::string_view why) {
  std::vector<uint8_t> p(4 + why.size());
  const uint32_t c = uint32_t(code);
  std::memcpy(p.data(), &c, 4);
  std::memcpy(p.data() + 4, why.data(), why.size());
  return p;
}

// Short enough for a string's own storage: nothing may allocate while a failed allocation is answered.
constexpr const char* kOutOfMemory = "out of memory";

}  // namespace

uint64_t fnv1a(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

Pick pick_of(const float* l, size_t n) {
  if (n == 0) throw std::invalid_argument("pick of an empty logit row");
  size_t best = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(l[i])) {
      throw std::domain_error("logit " + std::to_string(i) + " is " + std::to_string(l[i]) + ": no greedy pick");
    }
    if (l[i] > l[best]) best = i;
  }
  float second = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (i != best) second = std::max(second, l[i]);
  }
  return {uint32_t(best), l[best] - second, fnv1a(l, n * sizeof(float))};
}

uint32_t kept_drafts(const std::vector<Pick>& picks, const std::vector<uint32_t>& drafts) {
  uint32_t n = 0;
  while (n < drafts.size() && n + 1 < picks.size() && picks[n].token == drafts[n]) ++n;
  return n;
}

const char* batch_fault(const DraftState& st, uint64_t step, uint32_t rows, bool final, bool drafted) {
  if (drafted && st.k == 0) return "a drafted batch in a conversation without drafts";
  if (drafted && (!final || st.drafts.size() + 1 != rows)) return "a drafted batch that is not FINAL with one row more than its drafts";
  // A prompt chunk: row i's next token is the prompt's at step + i + 1; after the prompt's last, the pick.
  if (!drafted && st.k > 0 && !(step + rows < st.prompt.size() || (final && step + rows == st.prompt.size()))) {
    return "a prompt chunk past the tokens OPEN gave";
  }
  return nullptr;
}

std::vector<Pick> head_answer(StageModel& stage, uint32_t session, DraftState& st, uint64_t step, uint32_t rows,
                              bool final, bool drafted, uint32_t* kept, std::vector<uint32_t>* drafts) {
  if (const char* why = batch_fault(st, step, rows, final, drafted)) {
    throw std::logic_error(std::string(why) + " (" + std::to_string(rows) + " rows at " + std::to_string(step) + ", " +
                           std::to_string(st.drafts.size()) + " drafts, a prompt of " +
                           std::to_string(st.prompt.size()) + ")");
  }
  *kept = 0;
  drafts->clear();
  std::vector<Pick> picks;
  if (final) picks = stage.picks(drafted ? rows : 1);
  if (st.k == 0) return picks;
  std::vector<uint32_t> next;
  uint32_t read = rows;
  if (drafted) {
    *kept = kept_drafts(picks, st.drafts);
    read = *kept + 1;
    next.assign(st.drafts.begin(), st.drafts.begin() + *kept);
    next.push_back(picks[*kept].token);
  } else {
    // A prompt chunk (batch_fault held it inside the prompt): row i's next token is the prompt's at step + i + 1;
    // after the prompt's last, the pick.
    for (uint32_t i = 0; i < rows; ++i) {
      const uint64_t at = step + i + 1;
      next.push_back(at < st.prompt.size() ? st.prompt[at] : picks.back().token);
    }
  }
  // The next batch starts at the committed position c and runs 1 + d rows on every stage: d <= limit - c - 1 with the
  // smaller context of this stage and the driver's (the draft steps then stay inside it too). At its end d = 0 and the
  // answer ends as without drafts.
  const uint64_t committed = step + read, limit = std::min(stage.max_context(), st.context);
  const uint64_t room = limit > committed ? limit - committed - 1 : 0;
  drafts->resize(final ? uint32_t(std::min<uint64_t>(st.k, room)) : 0);
  stage.draft(session, read, next.data(), uint32_t(drafts->size()), drafts->data());
  st.drafts = *drafts;
  return picks;
}

std::vector<uint8_t> open_payload(const std::vector<uint32_t>& prompt, uint32_t draft, uint64_t context) {
  std::string json = "{\"prompt_tokens\":" + std::to_string(prompt.size());
  if (draft == 0) json += "}";
  else json += ",\"draft\":" + std::to_string(draft) + ",\"context\":" +
               std::to_string(std::min<uint64_t>(context, 999999999)) + "}\n";
  std::vector<uint8_t> p(json.begin(), json.end());
  if (draft == 0) return p;
  const size_t at = p.size();
  p.resize(at + prompt.size() * 4);
  if (!prompt.empty()) std::memcpy(p.data() + at, prompt.data(), prompt.size() * 4);
  return p;
}

Driver::Driver(StageModel& stage, link::Link* link, PrefixReuse* reuse) : stage_(stage), link_(link), reuse_(reuse) {
  if (!stage.has_embed()) throw std::invalid_argument("the driver's stage holds the embedding");
  if ((link == nullptr) != stage.has_head()) {
    throw std::invalid_argument(link ? "a stage with the head has no next stage" : "a stage without the head needs a link");
  }
  if (link_) link_->attach(*this);
}

Driver::~Driver() {
  if (link_) link_->detach(*this);
}

void Driver::release_epoch(uint32_t) {
  // A blocked send or answer wakes on invalidation. The generating thread closes its session
  // before releasing this lock, including on an exception. An idle driver acknowledges immediately.
  std::lock_guard quiesce(model_mu_);
}

bool Driver::wait_answer(uint32_t session, uint32_t epoch, Ms deadline, Message* m, Answer* a) {
  const auto end = std::chrono::steady_clock::now() + deadline;
  Event e;
  while (true) {
    const auto left = std::chrono::duration_cast<Ms>(end - std::chrono::steady_clock::now());
    if (left.count() <= 0 || !link_->next(&e, left, epoch)) {
      a->code = Code::kPeerLost;
      a->why = link_->epoch() == epoch ? "no answer within " + std::to_string(deadline.count()) + " ms" : "link lost";
      return false;
    }
    // Answers of conversations that already ended, and connections before this one, are dropped.
    if (e.type != Event::Type::kMessage || e.epoch != epoch || e.msg.h.session != session) continue;
    if (e.msg.h.kind == Kind::Error) {
      uint32_t c = 0;
      if (e.msg.payload.size() >= 4) std::memcpy(&c, e.msg.payload.data(), 4);
      a->code = Code(c);
      a->why = "stage 1: " + std::string(e.msg.payload.begin() + std::min<size_t>(4, e.msg.payload.size()),
                                         e.msg.payload.end());
      return false;
    }
    *m = std::move(e.msg);
    return true;
  }
}

// The answer is handed out by moves alone: a copy of its tokens could fail after the last handler.
static_assert(std::is_nothrow_move_constructible_v<Answer>);

Answer Driver::generate(const std::vector<uint32_t>& prompt, const GenerateConfig& g) {
  Answer a;
  try {
    converse(prompt, g, a);
  } catch (const std::bad_alloc&) {  // before the conversation could open; after that converse() has its own handler
    a.end = Answer::End::kFailed;
    a.code = Code::kOom;
    a.why = kOutOfMemory;
  }
  return a;
}

void Driver::converse(const std::vector<uint32_t>& prompt, const GenerateConfig& g, Answer& a) {
  if (prompt.empty() || g.max_new == 0) throw std::invalid_argument("a prompt and at least one new token");
  if (g.draft && !g.forced.empty()) throw std::invalid_argument("forced tokens run without drafts");
  if (g.draft > 64) throw std::invalid_argument("at most 64 drafts a step");
  // A resumed conversation's draft layer never read the reused prefix (the store holds the target layers' cache and
  // state only), so its drafts would come from a cache that is not the prompt's: speculation and reuse are one or the
  // other until the store keeps the draft layer too.
  if (g.draft && reuse_) throw std::invalid_argument("drafts with context reuse: refused (no draft-layer cache stored)");
  std::lock_guard running(model_mu_);
  uint32_t session = link_ ? 0 : next_session_++;  // with a link: its OPEN's number, 0 until that is queued
  const uint32_t epoch = link_ ? link_->epoch() : 0;
  if (link_ && epoch == 0) {
    a.code = Code::kPeerLost;
    a.why = "the pair is not connected";
    return;
  }
  std::vector<uint8_t> rows;
  auto send = [&](Header h, std::vector<uint8_t> payload, Ms wait) {
    h.session = session;
    const Code c = link_->send(epoch, h, std::move(payload), wait);
    if (c != Code::kNone) {
      a.code = c;
      a.why = std::string("send: ") + link::code_name(c);
    }
    return c == Code::kNone;
  };
  // The link numbers the conversation as it queues the OPEN, so the OPENs of one connection arrive in number order.
  auto open_peer = [&](Header h, std::vector<uint8_t> payload) {
    h.kind = Kind::Open;
    uint32_t id = 0;
    const Code c = link_->open(epoch, h, std::move(payload), &id);
    if (c != Code::kNone) {
      a.code = c;
      a.why = std::string("send: ") + link::code_name(c);
      return false;
    }
    session = id;
    return true;
  };
  auto finish = [&](Answer::End end) {
    a.end = end;
    if (session == 0) return;  // no OPEN went out: nothing is open on either stage
    if (link_) {
      Header h;
      h.kind = end == Answer::End::kFailed ? Kind::Cancel : Kind::Close;
      h.session = session;
      const auto code = link_->send(epoch, h, {}, Ms(0));
      if (code != Code::kNone) {
        link_->abort_epoch(epoch);
        if (end != Answer::End::kFailed) {
          a.end = Answer::End::kFailed;
          a.code = code;
          a.why = "could not queue CLOSE";
        }
      }
    }
  };
  // Without a link this stage is also the head: its speculation state, as stage 1's server keeps it.
  DraftState local;
  local.k = g.draft;
  local.context = stage_.max_context();
  if (!link_ && g.draft) local.prompt = prompt;
  // Runs n tokens at the conversation's position; with a link, sends the rows (FINAL: stage 1 answers a pick; DRAFT:
  // every row's pick); without one, the head answers here. `answer` needs the same run's arguments.
  std::vector<Pick> local_picks;
  std::vector<uint32_t> local_drafts;
  auto run = [&](const uint32_t* tokens, uint32_t n, bool final, bool drafted, Ms wait) {
    const uint64_t pos = stage_.position(session);
    stage_.run_tokens(session, tokens, n);
    if (!link_) {
      uint32_t kept = 0;
      local_picks = head_answer(stage_, session, local, pos, n, final, drafted, &kept, &local_drafts);
      return true;
    }
    rows.resize(size_t(n) * stage_.row_bytes());
    stage_.read_rows(rows.data());
    Header h;
    h.kind = Kind::Rows;
    h.step = pos;
    h.rows = n;
    h.flags = (final ? flag::kFinal : 0) | (drafted ? flag::kDraft : 0);
    return send(h, std::move(rows), wait);
  };
  // The answer to the last run (n picks, then g.draft drafts when drafting): from this stage's head, or from stage
  // 1's TOKEN for position `pos`.
  auto answer = [&](uint64_t pos, uint32_t n, Ms wait, std::vector<Pick>* p, std::vector<uint32_t>* drafts) {
    drafts->clear();
    if (!link_) {
      *p = local_picks;
      *drafts = local_drafts;
      return true;
    }
    Message m;
    if (!wait_answer(session, epoch, wait, &m, &a)) return false;
    std::vector<Pick> picks;
    const bool drafting = (m.h.flags & flag::kDraft) != 0;
    if (m.h.kind != Kind::Token || m.h.step != pos || !decode_picks(m.payload, m.h.rows, &picks) ||
        drafting != (g.draft > 0) || picks.size() < n || picks.size() > n + g.draft) {
      a.code = Code::kProtocol;
      a.why = std::string("stage 1 answered ") + link::kind_name(m.h.kind) + " at " + std::to_string(m.h.step) +
              " where TOKEN at " + std::to_string(pos) + " with " + std::to_string(n) + " to " +
              std::to_string(n + g.draft) + " rows was due";
      return false;
    }
    for (uint32_t i = n; i < picks.size(); ++i) drafts->push_back(picks[i].token);
    picks.resize(n);
    *p = std::move(picks);
    return true;
  };

  struct Session {
    StageModel& stage;
    const uint32_t& id;
    ~Session() { if (id) stage.close(id); }
  } local_session{stage_, session};
  try {
    std::chrono::steady_clock::time_point t0;
    uint32_t from = 0;
    if (!reuse_) {
      if (link_ && !open_peer({}, open_payload(prompt, g.draft, stage_.max_context()))) {
        return finish(Answer::End::kFailed);
      }
      stage_.open(session);
      t0 = std::chrono::steady_clock::now();
    } else {
      // With reuse the prefill's time starts before the points are found: the offer, the OPEN and stage 1's answer
      // are part of what a resume costs.
      t0 = std::chrono::steady_clock::now();
      reuse_->begin();
      const std::vector<uint32_t> have = reuse_->have(prompt);  // largest first
      if (link_) {
        Header open;
        open.flags = flag::kResume;  // the first chunk starts where stage 1 answers, at most at have[0]
        open.step = have.empty() ? 0 : have[0];
        const std::string json = reuse_->offer(prompt, have);
        if (!open_peer(open, std::vector<uint8_t>(json.begin(), json.end()))) return finish(Answer::End::kFailed);
        stage_.open(session);
        // Stage 1 answers by an empty ACK at the point it resumed from: one this stage named, or 0.
        Message m;
        if (!wait_answer(session, epoch, g.chunk_deadline, &m, &a)) return finish(Answer::End::kFailed);
        if (m.h.kind != Kind::Ack || m.h.rows != 0 || !m.payload.empty() ||
            (m.h.step != 0 && std::find(have.begin(), have.end(), m.h.step) == have.end())) {
          a.code = Code::kProtocol;
          a.why = std::string("stage 1 answered the OPEN by ") + link::kind_name(m.h.kind) + " at " +
                  std::to_string(m.h.step) + " (" + std::to_string(m.payload.size()) +
                  " payload bytes), not an empty ACK at a point stage 0 named";
          return finish(Answer::End::kFailed);
        }
        from = uint32_t(m.h.step);
      } else {
        stage_.open(session);
        if (!have.empty()) from = have[0];
      }
      if (from != 0 && !reuse_->restore(session, prompt, from)) {
        a.code = Code::kProtocol;
        a.why = "stage 0 no longer holds the prefix of " + std::to_string(from) + " it named";
        return finish(Answer::End::kFailed);
      }
      a.reused = from;
    }
    const uint32_t chunk = stage_.max_rows();
    uint32_t chunks = 0;
    uint64_t last_pos = from;
    for (uint64_t pos = from; pos < prompt.size(); pos += chunk) {
      const uint32_t n = uint32_t(std::min<uint64_t>(chunk, prompt.size() - pos));
      last_pos = pos;
      if (!run(prompt.data() + pos, n, pos + n == prompt.size(), false, g.chunk_deadline)) {
        return finish(Answer::End::kFailed);
      }
      if (reuse_) reuse_->after_run(session, prompt, pos + n);
      ++chunks;
    }
    // Every chunk but the last is answered by an ACK (stage 1 took it), the last by the prompt's pick.
    for (uint32_t i = 0; link_ && i + 1 < chunks; ++i) {
      Message m;
      if (!wait_answer(session, epoch, g.chunk_deadline, &m, &a)) return finish(Answer::End::kFailed);
      if (m.h.kind != Kind::Ack) {
        a.code = Code::kProtocol;
        a.why = std::string("stage 1 answered ") + link::kind_name(m.h.kind) + " where ACK was due";
        return finish(Answer::End::kFailed);
      }
    }
    std::vector<Pick> picks;    // the picks to emit, in order
    std::vector<uint32_t> drafts;  // the head's drafts after the last of them
    if (!answer(last_pos, 1, g.chunk_deadline, &picks, &drafts)) return finish(Answer::End::kFailed);
    a.prefill_ms = ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    uint64_t pos = prompt.size();  // the committed position: the next run starts here
    std::vector<uint32_t> batch;
    while (true) {
      uint32_t next = 0;
      for (const Pick& p : picks) {
        const bool forced = a.tokens.size() < g.forced.size();
        next = forced ? g.forced[a.tokens.size()] : p.token;
        a.tokens.push_back(next);
        a.picks.push_back(p);
        if (!forced && std::find(g.stop.begin(), g.stop.end(), next) != g.stop.end()) {
          a.decode_ms = ms_since(t1);
          return finish(Answer::End::kStop);
        }
        if (a.tokens.size() >= g.max_new) {
          a.decode_ms = ms_since(t1);
          return finish(Answer::End::kMaxNew);
        }
      }
      // The rows past the committed position were rejected drafts: this stage drops them; the next stage drops its
      // own when the batch below starts there.
      if (stage_.position(session) > pos) stage_.rewind(session, pos);
      batch.assign(1, next);
      batch.insert(batch.end(), drafts.begin(), drafts.end());
      const uint32_t n = uint32_t(batch.size());
      // With drafts on, every decode batch is a drafted one, also with no drafts at the end of the context (1 row):
      // the head verifies it and drafts again, where a plain chunk would be read as part of the prompt.
      if (!run(batch.data(), n, true, g.draft > 0, g.decode_deadline)) return finish(Answer::End::kFailed);
      const std::vector<uint32_t> fed(batch.begin() + 1, batch.end());
      if (!answer(pos, n, g.decode_deadline, &picks, &drafts)) return finish(Answer::End::kFailed);
      const uint32_t kept = kept_drafts(picks, fed);
      ++a.steps;
      a.drafted += n - 1;
      a.accepted += kept;
      picks.resize(kept + 1);
      pos += kept + 1;
    }
  } catch (const std::bad_alloc&) {
    a.code = Code::kOom;
    a.why = kOutOfMemory;
    return finish(Answer::End::kFailed);
  } catch (const std::exception& e) {
    a.code = Code::kProtocol;
    try {
      a.why = std::string("stage 0: ") + e.what();
    } catch (const std::bad_alloc&) {
      a.why.clear();
    }
    return finish(Answer::End::kFailed);
  }
}

StageServer::StageServer(StageModel& stage, link::Link& link, size_t max_sessions, PrefixReuse* reuse)
    : stage_(stage), link_(link), max_sessions_(max_sessions), reuse_(reuse) {
  if (stage.has_embed() || !stage.has_head()) {
    throw std::invalid_argument("the stage server is the last stage of a pair: the head, no embedding");
  }
  if (reuse && stage.max_draft() > 0) {
    throw std::invalid_argument("a stage with context reuse loads no draft layer: the store holds no draft-layer cache");
  }
  // A drafted batch is the committed token and its drafts: one run must hold them all.
  if (stage.max_draft() >= stage.max_rows()) {
    throw std::invalid_argument("a stage that drafts " + std::to_string(stage.max_draft()) + " a step runs at least one row more, not " +
                                std::to_string(stage.max_rows()));
  }
  link_.attach(*this);
}

StageServer::~StageServer() {
  link_.detach(*this);
  release_epoch(0);
}

void StageServer::release_epoch(uint32_t epoch) {
  std::lock_guard quiesce(model_mu_);
  if (epoch && epoch != epoch_) return;
  while (!live_.empty()) forget(live_.begin()->first);
  greatest_open_ = 0;
  epoch_ = 0;
}

size_t StageServer::draft_states() const {
  return std::count_if(live_.begin(), live_.end(), [](const auto& entry) { return entry.second.draft.k != 0; });
}

void StageServer::stop() {
  stop_ = true;
  link_.stop();
}

void StageServer::fail(uint32_t session, uint32_t epoch, Code code, std::string_view why) {
  Header h;
  h.kind = Kind::Error;
  h.session = session;
  try {
    if (link_.send(epoch, h, error_payload(code, why), Ms(1000)) != Code::kNone) link_.abort_epoch(epoch);
  } catch (const std::exception&) {
    link_.abort_epoch(epoch);
  }
  forget(session);
}

void StageServer::forget(uint32_t session) {
  if (live_.erase(session)) stage_.close(session);
}

// One OPEN: refused by check_open(), or admitted (and, flagged, answered by ACK at the point it resumes from).
void StageServer::admit(const Event& e) {
  const uint32_t id = e.msg.h.session;
  OpenLimits lim;
  lim.context = stage_.max_context();
  lim.max_draft = stage_.max_draft();
  lim.vocab = stage_.vocab();
  lim.stride = reuse_ ? reuse_->stride() : 0;
  lim.open = live_.size();
  lim.max_open = max_sessions_;
  const OpenVerdict v = check_open(e.msg.h, e.msg.payload, lim);
  if (v.code != Code::kNone) {
    fail(id, e.epoch, v.code, v.why);
    return;
  }
  // Admitted. Every step from here may allocate or fail, and each failure ends this OPEN alone (fail() closes what
  // was opened): out of memory anywhere, or the session's opening, is ERROR oom; a restore that fails otherwise is
  // ERROR protocol.
  bool opened = false;
  try {
    Live& live = live_.try_emplace(id).first->second;
    DraftState& ds = live.draft;
    ds.k = v.k;
    ds.context = v.context;
    copy_prompt(e.msg.payload, v, &ds.prompt);
    std::vector<uint32_t> tokens, have;
    if (reuse_) copy_offer(e.msg.payload, v, &tokens, &have);
    stage_.open(id);
    SessionState& st = live.state;
    st.grid = v.resume && reuse_;
    st.prompt = v.prompt;
    st.context = v.k > 0 ? std::min(lim.context, v.context) : lim.context;
    st.k = v.k;
    opened = true;
    if (!v.resume) return;
    // Stage 0 named the points it can resume from: resume from the largest this stage holds and answer it.
    uint32_t at = 0;
    if (reuse_) {
      reuse_->begin();
      for (uint32_t point : have) {
        if (reuse_->restore(id, tokens, point)) {
          at = point;
          break;
        }
      }
      live.reuse_prompt = std::move(tokens);
      st.position = at;
    }
    Header ack;
    ack.kind = Kind::Ack;
    ack.session = id;
    ack.step = at;
    const Code sent = link_.send(e.epoch, ack, {}, Ms(30000));
    if (sent != Code::kNone) fail(id, e.epoch, Code::kOom, "queueing RESUME reply");
  } catch (const std::bad_alloc&) {
    fail(id, e.epoch, Code::kOom, "opening session");
  } catch (const std::exception& x) {
    fail(id, e.epoch, opened ? Code::kProtocol : Code::kOom, std::string(opened ? "open: restore: " : "open: ") + x.what());
  }
}

// One message of a conversation: an OPEN (admit()), its end (CANCEL, CLOSE) or a run of rows.
void StageServer::handle(const Event& e) {
  const Header& in = e.msg.h;
  const uint32_t id = in.session;
  epoch_ = e.epoch;
  if (in.kind == Kind::Open) {
    if (id <= greatest_open_) {
      link_.abort_epoch(e.epoch, Code::kProtocol);
      return;
    }
    greatest_open_ = id;
    admit(e);
    return;
  }
  auto it = live_.find(id);
  if (in.kind == Kind::Cancel || in.kind == Kind::Close) {
    const Verdict v = admit_terminal(in, e.msg.payload);
    if (v.code == Code::kNone) forget(id);
    else if (it != live_.end()) fail(id, e.epoch, v.code, v.why);
    else link_.abort_epoch(e.epoch, Code::kProtocol);
    return;
  }
  if (it == live_.end()) {
    if (id > greatest_open_) link_.abort_epoch(e.epoch, Code::kProtocol);
    return;  // queued ROWS for an ended request have already returned their credit
  }
  Live& live = it->second;
  SessionState& st = live.state;
  RowsLimits lim;
  lim.row_bytes = stage_.row_bytes();
  lim.max_rows = stage_.max_rows();
  const RowsVerdict v = admit_rows(in, e.msg.payload, st, lim);
  if (v.code != Code::kNone) {
    fail(id, e.epoch, v.code, v.why);
    return;
  }
  DraftState& ds = live.draft;
  // The rows past the committed position were rejected drafts of the last batch: dropped now that the next is admitted.
  if (ds.k > 0 && in.step < stage_.position(id)) {
    try {
      stage_.rewind(id, in.step);
    } catch (const std::bad_alloc& x) {
      fail(id, e.epoch, Code::kOom, x.what());
      return;
    } catch (const std::exception& x) {
      fail(id, e.epoch, Code::kProtocol, std::string("rewind: ") + x.what());
      return;
    }
  }
  Header out;
  out.session = id;
  out.step = in.step;
  std::vector<uint8_t> payload;
  try {
    stage_.run_rows(id, e.msg.payload.data(), in.rows);
    uint32_t kept = 0;
    std::vector<uint32_t> drafts;
    std::vector<Pick> picks = head_answer(stage_, id, ds, in.step, in.rows, v.final, v.drafted, &kept, &drafts);
    st.position = in.step + (v.drafted ? kept + 1 : in.rows);
    st.decode = v.final;
    st.drafts = uint32_t(drafts.size());
    if (v.final) {
      out.kind = Kind::Token;
      for (uint32_t d : drafts) picks.push_back(Pick{d, 0.f, 0});
      out.rows = uint32_t(picks.size());
      out.flags = ds.k > 0 ? flag::kDraft : 0;
      payload = encode_picks(picks);
    } else {
      out.kind = Kind::Ack;
    }
    if (st.grid) reuse_->after_run(id, live.reuse_prompt, stage_.position(id));
  } catch (const std::length_error& x) {
    fail(id, e.epoch, Code::kContextLimit, x.what());
    return;
  } catch (const std::bad_alloc& x) {
    fail(id, e.epoch, Code::kOom, x.what());
    return;
  } catch (const std::exception& x) {
    fail(id, e.epoch, Code::kProtocol, std::string("run: ") + x.what());
    return;
  }
  rows_done_ += in.rows;
  const Code sent = link_.send(e.epoch, out, std::move(payload), Ms(30000));
  if (sent != Code::kNone) fail(id, e.epoch, Code::kOom, "queueing ROWS reply");
}

void StageServer::run() {
  Event e;
  while (!stop_) {
    if (!link_.next(&e, Ms(100))) {
      if (link_.stopped()) break;
      continue;
    }
    if (e.type != Event::Type::kMessage) continue;
    std::lock_guard running(model_mu_);
    if (e.epoch != link_.epoch()) continue;
    // No exception leaves a message's handling: whatever handle() throws past its own handlers (a failed allocation
    // in a refusal's message, an ACK's or an answer's queueing) ends that conversation with ERROR, and the server
    // goes on with the others.
    try {
      handle(e);
    } catch (const std::bad_alloc&) {
      fail(e.msg.h.session, e.epoch, Code::kOom, "out of memory");
    } catch (const std::exception&) {
      fail(e.msg.h.session, e.epoch, Code::kProtocol, "failed");
    }
  }
  release_epoch(0);
}

}  // namespace ragon::advisor
