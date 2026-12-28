#include "advisor/pair.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string_view>
#include <string>
#include <type_traits>
#include <utility>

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

// Says the line of the failed closes in `kept`, which `mu` guards. It needs no memory, so nothing stays for a later
// call. The owner of `kept` calls it at its own end too, for what an exception left there. Never on the link's thread:
// the conversations that end with their connection are one line, and that thread runs nobody's Say.
template <class Mutex>
void say_releases(FailedReleases& kept, Mutex& mu, uint32_t stage, const Say& say) noexcept {
  FailedReleases failed;
  {
    std::lock_guard lock(mu);
    failed = std::exchange(kept, {});
  }
  if (failed) say(failed.line(stage).data());
}

}  // namespace

SessionOpenError::SessionOpenError(const char* what) noexcept {
  std::snprintf(what_, sizeof what_, "open: %s", what);
}

void open_session(StageModel& stage, uint32_t session) {
  try {
    stage.open(session);
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const std::exception& e) {
    throw SessionOpenError(e.what());
  }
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
  // The rows past the committed position were rejected drafts. Dropped now, because the stage keeps what this needs for
  // one conversation at a time, and another one's batch may come before this one's next.
  if (read < rows) stage.rewind(session, committed);
  // Without room for a draft this answer is among the conversation's last two, and no read waited for the draft model's
  // kernels and the dropped rows: they end here, while the answer can still fail. Every other answer read its last draft.
  if (final && drafts->empty()) stage.settle();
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

// Unanswered prompt chunks a conversation may have at the next stage while others wait there: one runs and one is
// ready, so that stage never waits for rows and another conversation's step waits for at most two chunks of this one:
// of shared_rows(), or of max_rows() when they were sent before that conversation began.
constexpr uint32_t kChunksAhead = 2;
// A single cancellable prompt keeps one more chunk ready while an acknowledgement travels back to the front.
constexpr uint32_t kCancellableChunksAhead = 3;

Driver::Driver(StageModel& stage, link::Link* link, PrefixReuse* reuse, Say say, uint32_t conversations)
    : stage_(stage), link_(link), reuse_(reuse), say_(std::move(say)), conversations_(conversations) {
  if (conversations == 0) throw std::invalid_argument("a driver runs at least one conversation");
  if (!stage.has_embed()) throw std::invalid_argument("the driver's stage holds the embedding");
  if ((link == nullptr) != stage.has_head()) {
    throw std::invalid_argument(link ? "a stage with the head has no next stage" : "a stage without the head needs a link");
  }
  if (link_) {
    mail_.emplace(*link_);
    link_->attach(*this);
  }
}

Driver::~Driver() {
  if (link_) link_->detach(*this);
  say_releases(unreleased_, model_mu_, link_ ? link_->identity().stage : 0, say_);
}

bool Driver::alone() {
  std::lock_guard lk(places_mu_);
  return active_ == 1;
}

void Driver::release_epoch(uint32_t) {
  // A blocked send or answer wakes on invalidation, and each conversation closes its session before it gives its place
  // back, including on an exception. An idle driver acknowledges immediately.
  std::unique_lock lk(places_mu_);
  releasing_ = true;
  places_.wait(lk, [&] { return active_ == 0; });
  releasing_ = false;
  places_.notify_all();
}

bool Driver::wait_answer(uint32_t session, uint32_t epoch, Ms deadline, Message* m, Answer* a) {
  if (!mail_->take(session, epoch, std::chrono::steady_clock::now() + deadline, m)) {
    a->code = Code::kPeerLost;
    a->why = link_->epoch() == epoch ? "no answer within " + std::to_string(deadline.count()) + " ms" : "link lost";
    return false;
  }
  if (m->h.kind != Kind::Error) return true;
  uint32_t c = 0;
  if (m->payload.size() >= 4) std::memcpy(&c, m->payload.data(), 4);
  a->code = Code(c);
  a->why.assign(m->payload.begin() + std::min<size_t>(4, m->payload.size()), m->payload.end());
  if (link_->identity().stages == 2) a->why.insert(0, "stage 1: ");
  return false;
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
  say_releases(unreleased_, model_mu_, link_ ? link_->identity().stage : 0, say_);
  return a;
}

void Driver::converse(const std::vector<uint32_t>& prompt, const GenerateConfig& g, Answer& a) {
  if (prompt.empty() || g.max_new == 0) throw std::invalid_argument("a prompt and at least one new token");
  if (g.draft && !g.forced.empty()) throw std::invalid_argument("forced tokens run without drafts");
  if (g.draft > kMaxDraft) throw std::invalid_argument("at most " + std::to_string(kMaxDraft) + " drafts a step");
  // Only a split confirms its admission, and a split does not speculate (the pair tool refuses the two options).
  if (g.draft && g.confirm_admission) throw std::invalid_argument("drafts with a confirmed admission: refused");
  struct Place {  // given back last, after the session is closed
    Driver& d;
    explicit Place(Driver& driver) : d(driver) {
      std::unique_lock lk(d.places_mu_);
      d.places_.wait(lk, [&] { return d.active_ < d.conversations_ && !d.releasing_; });
      ++d.active_;
    }
    ~Place() {
      std::lock_guard lk(d.places_mu_);
      --d.active_;
      d.places_.notify_all();
    }
  } place(*this);
  auto number = [&] {  // with a link: the OPEN's number, 0 until that is queued
    if (link_) return uint32_t(0);
    std::lock_guard model(model_mu_);
    return next_session_++;
  };
  uint32_t session = number();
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
    const Code c = mail_->open(epoch, h, std::move(payload), &session);
    if (c != Code::kNone) {
      a.code = c;
      a.why = std::string("send: ") + link::code_name(c);
    }
    return c == Code::kNone;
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
    std::unique_lock model(model_mu_);  // the rows, picks and drafts are the last run's: read before another one
    const uint64_t pos = stage_.position(session);
    stage_.run_tokens(session, tokens, n);
    if (!link_) {
      uint32_t kept = 0;
      local_picks = head_answer(stage_, session, local, pos, n, final, drafted, &kept, &local_drafts);
      return true;
    }
    rows.resize(size_t(n) * stage_.row_bytes());
    stage_.read_rows(rows.data());
    model.unlock();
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

  auto failed = [&](Code code, const char* what) {
    a.code = code;
    try {
      a.why = std::string("stage 0: ") + what;
    } catch (const std::bad_alloc&) {  // no memory for the text: that is the failure to report
      a.code = Code::kOom;
      a.why = kOutOfMemory;
    }
  };

  // The last step of an answer that did not fail, once a request: what its work failed with is its own
  // failure, thrown before CLOSE goes out. ~Session closes after every other end.
  auto done = [&](Answer::End end) {
    {
      std::lock_guard model(model_mu_);
      stage_.end(session);
    }
    finish(end);
  };

  auto open_stage = [&] {
    std::lock_guard model(model_mu_);
    open_session(stage_, session);
  };
  auto close_stage = [&] {
    if (session == 0) return;
    if (mail_) mail_->close(session);
    std::lock_guard model(model_mu_);
    unreleased_.note(session, stage_.close(session));
  };
  struct Session {
    decltype(close_stage)& close;
    ~Session() { close(); }
  } local_session{close_stage};
  // One answer due for a chunk before the last: an ACK (the next stage took it).
  auto acknowledged = [&] {
    Message m;
    if (!wait_answer(session, epoch, g.chunk_deadline, &m, &a)) return false;
    if (m.h.kind == Kind::Ack) return true;
    a.code = Code::kProtocol;
    a.why = std::string("stage 1 answered ") + link::kind_name(m.h.kind) + " where ACK was due";
    return false;
  };
  auto cancelled = [&] {
    if (!g.cancel || !*g.cancel) return false;
    a.code = Code::kCancelled;
    a.why = "cancelled";
    return true;
  };
  try {
    std::chrono::steady_clock::time_point t0;
    uint32_t from = 0;
    if (!reuse_) {
      Header open;
      std::vector<uint8_t> payload = open_payload(prompt, g.draft, stage_.max_context());
      if (link_ && g.confirm_admission) {
        // An offer that names no points asks for an admission ACK at zero, with or without a prefix store.
        open.flags = flag::kResume;
        const std::string json = PrefixReuse::offer(prompt, {}, PrefixReuse::kStride);
        payload.assign(json.begin(), json.end());
      }
      if (link_ && !open_peer(open, std::move(payload))) return finish(Answer::End::kFailed);
      open_stage();
      if (link_ && g.confirm_admission) {
        Message admitted;
        if (!wait_answer(session, epoch, g.chunk_deadline, &admitted, &a)) return finish(Answer::End::kFailed);
        if (admitted.h.kind != Kind::Ack || admitted.h.step || admitted.h.rows || !admitted.payload.empty()) {
          a.code = Code::kProtocol;
          a.why = "expected an admission ACK at position zero";
          return finish(Answer::End::kFailed);
        }
      }
      t0 = std::chrono::steady_clock::now();
    } else {
      // With reuse the prefill's time starts before the points are found: the offer, the OPEN and stage 1's answer
      // are part of what a resume costs.
      t0 = std::chrono::steady_clock::now();
      std::vector<uint32_t> have;  // largest first
      {
        std::lock_guard model(model_mu_);
        reuse_->begin();
        have = reuse_->have(prompt);
      }
      // Another conversation may push a point out of the store before it is restored here: a failed restore, as below.
      auto resumed = [&] {
        PrefixReuse::RestoreReport report{reuse_};
        std::lock_guard model(model_mu_);
        return reuse_->resume(session, prompt, {from}, &unreleased_, report.line) == from;
      };
      while (true) {
        if (link_) {
          Header open;
          open.flags = flag::kResume;  // the first chunk starts where stage 1 answers, at most at have[0]
          open.step = have.empty() ? 0 : have[0];
          const std::string json =
              PrefixReuse::offer(prompt, have, reuse_->stride(), g.draft, stage_.max_context());
          if (!open_peer(open, std::vector<uint8_t>(json.begin(), json.end()))) return finish(Answer::End::kFailed);
          open_stage();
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
          open_stage();
          from = have.empty() ? 0 : have[0];
        }
        if (from == 0 || resumed()) break;
        // This stage could not restore the point and stage 1 already stands at it: the prompt starts over from 0 on
        // both as a new conversation that names no points, so this happens at most once.
        have.clear();
        Header cancel;
        cancel.kind = Kind::Cancel;
        if (link_ && !send(cancel, {}, g.chunk_deadline)) return finish(Answer::End::kFailed);
        {
          std::lock_guard model(model_mu_);
          stage_.end(session);
        }
        close_stage();  // its answers are not waited for any more
        session = 0;
        session = number();
      }
      a.reused = from;
    }
    const uint32_t ahead = conversations_ > 1 ? kChunksAhead : (g.cancel ? kCancellableChunksAhead : UINT32_MAX);
    uint32_t unanswered = 0;
    uint64_t last_pos = from;
    for (uint64_t pos = from, n; pos < prompt.size(); pos += n) {
      for (; link_ && unanswered >= ahead; --unanswered) {
        if (!acknowledged()) return finish(Answer::End::kFailed);
      }
      if (cancelled()) {
        // The chunks sent are answered first. A CANCEL queued behind their rows could reach the next stage after the
        // OPEN of the conversation that takes this place, which would then find no session free.
        for (; link_ && unanswered; --unanswered) {
          if (!acknowledged()) break;
        }
        return finish(Answer::End::kFailed);
      }
      // Up to the next multiple of the piece and of a full one: a full one after smaller ones ends where it would have
      // without them, so every grid point of the reuse store stays the end of a piece.
      const uint32_t piece = alone() ? stage_.max_rows() : stage_.shared_rows();
      n = std::min<uint64_t>({piece - pos % piece, stage_.max_rows() - pos % stage_.max_rows(), prompt.size() - pos});
      last_pos = pos;
      if (!run(prompt.data() + pos, uint32_t(n), pos + n == prompt.size(), false, g.chunk_deadline)) {
        return finish(Answer::End::kFailed);
      }
      if (reuse_) {
        std::lock_guard model(model_mu_);
        reuse_->after_run(session, prompt, pos + n);
      }
      ++unanswered;
    }
    // Every chunk but the last is answered by an ACK, the last by the prompt's pick.
    for (; link_ && unanswered > 1; --unanswered) {
      if (!acknowledged()) return finish(Answer::End::kFailed);
    }
    std::vector<Pick> picks;    // the picks to emit, in order
    std::vector<uint32_t> drafts;  // the head's drafts after the last of them
    if (!answer(last_pos, 1, g.chunk_deadline, &picks, &drafts)) return finish(Answer::End::kFailed);
    if (g.draft) a.proposed.push_back(drafts);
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
        if (g.on_token) g.on_token(next);
        if (!forced && std::find(g.stop.begin(), g.stop.end(), next) != g.stop.end()) {
          a.decode_ms = ms_since(t1);
          return done(Answer::End::kStop);
        }
        if (a.tokens.size() >= g.max_new) {
          a.decode_ms = ms_since(t1);
          return done(Answer::End::kMaxNew);
        }
      }
      // The rows past the committed position were rejected drafts: this stage drops them; the stage with the head
      // dropped its own before it answered (head_answer).
      if (cancelled()) return finish(Answer::End::kFailed);
      {
        std::lock_guard model(model_mu_);
        if (stage_.position(session) > pos) stage_.rewind(session, pos);
      }
      batch.assign(1, next);
      batch.insert(batch.end(), drafts.begin(), drafts.end());
      const uint32_t n = uint32_t(batch.size());
      // With drafts on, every decode batch is a drafted one, also with no drafts at the end of the context (1 row):
      // the head verifies it and drafts again, where a plain chunk would be read as part of the prompt.
      if (!run(batch.data(), n, true, g.draft > 0, g.decode_deadline)) return finish(Answer::End::kFailed);
      const std::vector<uint32_t> fed(batch.begin() + 1, batch.end());
      if (!answer(pos, n, g.decode_deadline, &picks, &drafts)) return finish(Answer::End::kFailed);
      if (g.draft) a.proposed.push_back(drafts);
      const uint32_t kept = kept_drafts(picks, fed);
      ++a.steps;
      a.drafted += n - 1;
      a.accepted += kept;
      picks.resize(kept + 1);
      pos += kept + 1;
    }
  } catch (const SessionOpenError& e) {
    failed(Code::kOom, e.what());
    return finish(Answer::End::kFailed);
  } catch (const std::bad_alloc&) {
    a.code = Code::kOom;
    a.why = kOutOfMemory;
    a.tokens.resize(std::min(a.tokens.size(), a.picks.size()));  // a last token whose pick found no memory
    return finish(Answer::End::kFailed);
  } catch (const std::exception& e) {
    failed(Code::kProtocol, e.what());
    return finish(Answer::End::kFailed);
  }
}

// The link ends a connection with more sessions than an honest driver can have in it: keep it far above the conversations.
static_assert(link::kMostSessions >= 16 * StageServer::kMaxSessions);

StageServer::StageServer(StageModel& stage, link::Link& link, size_t max_sessions, PrefixReuse* reuse,
                         link::Link* downstream, Say say)
    : stage_(stage), link_(link), max_sessions_(max_sessions), reuse_(reuse), downstream_(downstream), say_(std::move(say)) {
  if (stage.has_embed() || stage.has_head() != (downstream == nullptr))
    throw std::invalid_argument("only the final receiving stage holds the head");
  if (downstream_ && reuse_) throw std::invalid_argument("an intermediate cannot restore a two-stage prefix");
  if (downstream_ && stage.max_draft() > 0) throw std::invalid_argument("only the stage with the head drafts");
  // A drafted batch is the committed token and its drafts: one run must hold them all.
  if (stage.max_draft() >= stage.max_rows()) {
    throw std::invalid_argument("a stage that drafts " + std::to_string(stage.max_draft()) + " a step runs at least one row more, not " +
                                std::to_string(stage.max_rows()));
  }
  if (!downstream_) {
    link_.attach(*this);
    return;
  }
  // Registered with both links or with neither: a constructor that throws gets no destructor call, and a link that
  // kept the registration would call the dead object at its next lost connection.
  events_ = std::make_shared<link::EventSignal>();
  downstream_->attach(downstream_owner_);
  try {
    link_.attach(*this);
  } catch (...) {
    downstream_->detach(downstream_owner_);
    throw;
  }
  link_.notify_on_event(events_);
  downstream_->notify_on_event(events_);
}

StageServer::~StageServer() {
  link_.detach(*this);
  if (downstream_) downstream_->detach(downstream_owner_);
  release_epoch(0);
  say_releases(unreleased_, model_mu_, link_.identity().stage, say_);
}

void StageServer::release_epoch(uint32_t epoch) {
  std::lock_guard quiesce(model_mu_);
  if (epoch && epoch != epoch_) return;
  while (!live_.empty()) forget(live_.begin()->first);
  greatest_open_ = 0;
  epoch_ = 0;
}

// The next stage's connection `epoch` ended: every conversation that crossed it ends here with ERROR.
void StageServer::release_downstream(uint32_t epoch) {
  std::lock_guard quiesce(model_mu_);
  // Nothing above this call takes an exception: without memory for the reason, the conversations end by a shorter one.
  std::string text;
  std::string_view why = "lost the next stage";
  try {
    text = "lost stage " + std::to_string(link_.identity().stage + 1) + ": " + downstream_->stats().last_failure;
    why = text;
  } catch (const std::bad_alloc&) {
  }
  for (auto it = live_.begin(); it != live_.end();) {
    const auto& [id, live] = *it++;
    if (live.next_epoch == epoch) fail(id, epoch_, Code::kPeerLost, why);
  }
}

size_t StageServer::draft_states() const {
  return std::count_if(live_.begin(), live_.end(), [](const auto& entry) { return entry.second.draft.k != 0; });
}

void StageServer::stop() {
  stop_ = true;
  if (downstream_) downstream_->stop();  // first: a run blocked in a send to it holds what link_'s stop waits for
  link_.stop();
  if (events_) events_->notify();
}

void StageServer::fail(uint32_t session, uint32_t epoch, Code code, std::string_view why) {
  Header h;
  h.kind = Kind::Error;
  h.session = session;
  try {
    const auto& me = link_.identity();
    const std::string origin = me.stages > 2 ? "stage " + std::to_string(me.stage) + ": " : "";
    if (link_.send(epoch, h, error_payload(code, origin + std::string(why)), Ms(1000)) != Code::kNone)
      link_.abort_epoch(epoch);
  } catch (const std::exception&) {
    link_.abort_epoch(epoch);
  }
  forget(session);
}

void StageServer::forget(uint32_t session, Kind end) {
  const auto it = live_.find(session);
  if (it == live_.end()) return;
  const uint32_t next_epoch = it->second.next_epoch, next_id = it->second.next_id;
  live_.erase(it);
  unreleased_.note(session, stage_.close(session));
  if (next_id == 0) return;
  Header h;
  h.kind = end;
  h.session = next_id;
  // As the driver's own CLOSE: an end that cannot be queued ends the connection, so the next stage never keeps it.
  if (downstream_->send(next_epoch, h, {}, Ms(0)) != Code::kNone) downstream_->abort_epoch(next_epoch);
}

// An answer from the next stage goes back up under the number the conversation has on this stage's connection. Only
// ACK, TOKEN and ERROR get here: the link ends a connection that carries anything else upward.
void StageServer::relay(Event& e) {
  const auto it = std::find_if(live_.begin(), live_.end(), [&](const auto& entry) {
    return entry.second.next_epoch == e.epoch && entry.second.next_id == e.msg.h.session;
  });
  if (it == live_.end()) return;  // a conversation that already ended
  const uint32_t id = it->first;
  Header reply = e.msg.h;
  reply.session = id;
  const bool ended = reply.kind == Kind::Error;
  if (link_.send(epoch_, reply, std::move(e.msg.payload), kReplyDeadline) != Code::kNone) {
    fail(id, epoch_, Code::kOom, "queueing a relayed reply");
  } else if (ended) {
    forget(id);
  }
}

// One OPEN: refused by check_open(), or admitted (and, flagged, answered by ACK at the point it resumes from).
void StageServer::admit(Event& e, std::string& report) {
  const uint32_t id = e.msg.h.session;
  OpenLimits lim;
  lim.context = stage_.max_context();
  lim.max_draft = stage_.max_draft();
  lim.vocab = stage_.vocab();
  lim.stride = reuse_ ? reuse_->stride() : 0;
  lim.relays = downstream_ != nullptr;
  lim.open = live_.size();
  lim.max_open = max_sessions_;
  const OpenVerdict v = check_open(e.msg.h, e.msg.payload, lim);
  if (v.code != Code::kNone) {
    fail(id, e.epoch, v.code, v.why);
    return;
  }
  const uint32_t next_epoch = downstream_ ? downstream_->epoch() : 0;
  if (downstream_ && next_epoch == 0) {  // nothing can run without the next stage: no session is opened for it
    fail(id, e.epoch, Code::kPeerLost, "the next stage is not connected");
    return;
  }
  // Admitted. Every step from here may allocate or fail, and each failure ends this OPEN alone (fail() closes what
  // was opened): out of memory anywhere, or a session that does not open (the first or the one after a failed
  // restore), is ERROR oom; anything else is ERROR protocol.
  try {
    Live& live = live_.try_emplace(id).first->second;
    DraftState& ds = live.draft;
    ds.k = v.k;
    ds.context = v.context;
    std::vector<uint32_t> have;
    if (v.k > 0 || reuse_) copy_prompt(e.msg.payload, v, &ds.prompt);
    if (reuse_) copy_points(e.msg.payload, v, &have);
    open_session(stage_, id);
    SessionState& st = live.state;
    st.grid = v.resume && reuse_;
    st.prompt = v.prompt;
    st.context = v.k > 0 ? std::min(lim.context, v.context) : lim.context;
    st.k = v.k;
    if (downstream_) {  // the last stage's admission comes back through every hop
      Header open = e.msg.h;
      uint32_t next_id = 0;
      const Code code = downstream_->open(next_epoch, open, std::move(e.msg.payload), &next_id);
      if (code != Code::kNone) {
        fail(id, e.epoch, code, "OPEN to stage " + std::to_string(link_.identity().stage + 1) + " failed");
        return;
      }
      live.next_epoch = next_epoch;
      live.next_id = next_id;
      return;
    }
    if (!v.resume) return;
    // Stage 0 named the points it can resume from: resume from the largest this stage holds and answer it.
    uint32_t at = 0;
    if (reuse_) {
      reuse_->begin();
      at = reuse_->resume(id, ds.prompt, have, &unreleased_, report);
      st.position = at;
    }
    Header ack;
    ack.kind = Kind::Ack;
    ack.session = id;
    ack.step = at;
    const Code sent = link_.send(e.epoch, ack, {}, kReplyDeadline);
    if (sent != Code::kNone) fail(id, e.epoch, Code::kOom, "queueing RESUME reply");
  } catch (const SessionOpenError& x) {
    fail(id, e.epoch, Code::kOom, x.what());
  } catch (const std::bad_alloc&) {
    fail(id, e.epoch, Code::kOom, "opening session");
  } catch (const std::exception& x) {
    fail(id, e.epoch, Code::kProtocol, std::string("open: ") + x.what());
  }
}

// One message of a conversation: an OPEN (admit()), its end (CANCEL, CLOSE) or a run of rows.
void StageServer::handle(Event& e, std::string& report) {
  const Header& in = e.msg.h;
  const uint32_t id = in.session;
  epoch_ = e.epoch;
  if (in.kind == Kind::Open) {
    if (id <= greatest_open_) {
      link_.abort_epoch(e.epoch, Code::kProtocol);
      return;
    }
    greatest_open_ = id;
    admit(e, report);
    return;
  }
  auto it = live_.find(id);
  if (in.kind == Kind::Cancel || in.kind == Kind::Close) {
    const Verdict v = admit_terminal(in, e.msg.payload);
    if (v.code == Code::kNone) forget(id, in.kind);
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
  Header out;
  out.session = id;
  out.step = in.step;
  std::vector<uint8_t> payload;
  try {
    stage_.run_rows(id, e.msg.payload.data(), in.rows);
    if (downstream_) {
      std::vector<uint8_t> rows(e.msg.payload.size());
      stage_.read_rows(rows.data());
      Header forward = in;
      forward.session = live.next_id;
      const Code code = downstream_->send(live.next_epoch, forward, std::move(rows), kPrefillDeadline);
      if (code != Code::kNone) {
        fail(id, e.epoch, code, "ROWS to stage " + std::to_string(link_.identity().stage + 1) + " failed");
        return;
      }
      st.position = in.step + in.rows;
      st.decode = v.final;
      rows_done_ += in.rows;
      return;
    }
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
    if (st.grid) reuse_->after_run(id, ds.prompt, stage_.position(id));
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
  const Code sent = link_.send(e.epoch, out, std::move(payload), kReplyDeadline);
  if (sent != Code::kNone) fail(id, e.epoch, Code::kOom, "queueing ROWS reply");
}

bool StageServer::run(std::optional<Ms> most) {
  Event e;
  bool left = false;
  const auto start = std::chrono::steady_clock::now();
  while (!stop_) {
    say_releases(unreleased_, model_mu_, link_.identity().stage, say_);  // also those the link's thread closed
    // Take one event per direction per turn so a busy prefill cannot starve errors.
    const bool returned = downstream_ && downstream_->next(&e, Ms(0));
    if (returned && e.type == Event::Type::kMessage) {
      std::lock_guard running(model_mu_);
      relay(e);
    }
    if (!link_.next(&e, downstream_ ? Ms(0) : Ms(100))) {
      if (link_.stopped()) break;
      if (most && std::chrono::steady_clock::now() - start >= *most) {
        uint64_t connections = 0;
        link_.wait_up(Ms(0), &connections);
        if ((left = connections == 0)) break;
        most.reset();
      }
      if (downstream_ && !returned) events_->wait(Ms(100));
      continue;
    }
    if (e.type != Event::Type::kMessage) continue;
    PrefixReuse::RestoreReport report{reuse_};
    std::lock_guard running(model_mu_);
    if (e.epoch != link_.epoch()) continue;
    // A conversation error (including an allocation while queueing an answer) ends that conversation with ERROR.
    // A fatal device failure unwinds the server to the command that owns the stage.
    try {
      handle(e, report.line);
    } catch (const std::bad_alloc&) {
      fail(e.msg.h.session, e.epoch, Code::kOom, "out of memory");
    } catch (const std::exception&) {
      fail(e.msg.h.session, e.epoch, Code::kProtocol, "failed");
    }
  }
  release_epoch(0);
  const uint32_t stage = link_.identity().stage;
  say_releases(unreleased_, model_mu_, stage, say_);
  if (!left) return true;
  const std::string why = link_.stats().last_failure;
  say_("stage " + std::to_string(stage) + ": stage " + std::to_string(stage - 1) + " did not come in " +
       std::to_string(most->count() / 1000) + " s" + (why.empty() ? "" : ": " + why));
  return false;
}

OutageWait::QuestionLink OutageWait::wait_for_question() {
  uint64_t before = 0;
  {
    std::lock_guard lock(mu_);
    if (link_.wait_up(link::Ms(0), &before)) return QuestionLink::kReady;
    if (before == given_up_) return QuestionLink::kDown;
  }

  // Each question waits independently, even if the connection count changes while it waits.
  if (link_.wait_up(most_)) return QuestionLink::kReady;

  std::lock_guard lock(mu_);
  uint64_t after = 0;
  link_.wait_up(link::Ms(0), &after);
  if (before != after || after == given_up_) return QuestionLink::kDown;
  given_up_ = after;  // Report a continuous outage once, without charging it to a newer connection.
  return QuestionLink::kReportDown;
}

bool OutageWait::gave_up() {
  std::lock_guard one(mu_);
  uint64_t seen = 0, outage;
  if (link_.wait_up(link::Ms(0), &seen) || seen == given_up_) return false;
  do {  // a connection that came and went meanwhile left an outage of its own
    outage = seen;
    if (link_.wait_up(most_, &seen)) return false;
  } while (seen != outage);
  given_up_ = outage;
  return true;
}

}  // namespace ragon::advisor
