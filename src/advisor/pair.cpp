#include "advisor/pair.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>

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
std::vector<uint8_t> error_payload(Code code, const std::string& why) {
  std::vector<uint8_t> p(4 + why.size());
  const uint32_t c = uint32_t(code);
  std::memcpy(p.data(), &c, 4);
  std::memcpy(p.data() + 4, why.data(), why.size());
  return p;
}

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

Driver::Driver(StageModel& stage, link::Link* link, PrefixReuse* reuse) : stage_(stage), link_(link), reuse_(reuse) {
  if (!stage.has_embed()) throw std::invalid_argument("the driver's stage holds the embedding");
  if ((link == nullptr) != stage.has_head()) {
    throw std::invalid_argument(link ? "a stage with the head has no next stage" : "a stage without the head needs a link");
  }
}

bool Driver::wait_answer(uint32_t session, uint32_t epoch, Ms deadline, Message* m, Answer* a) {
  const auto end = std::chrono::steady_clock::now() + deadline;
  Event e;
  while (true) {
    const auto left = std::chrono::duration_cast<Ms>(end - std::chrono::steady_clock::now());
    if (left.count() <= 0 || !link_->next(&e, left)) {
      a->code = Code::kPeerLost;
      a->why = "no answer within " + std::to_string(deadline.count()) + " ms";
      return false;
    }
    if (e.type == Event::Type::kDown && e.epoch == epoch) {
      a->code = Code::kPeerLost;
      a->why = "link lost: " + e.why;
      return false;
    }
    // Answers of conversations that already ended, and connections before this one, are dropped.
    if (e.type != Event::Type::kMessage || e.epoch != epoch || e.msg.h.session != session) continue;
    if (e.msg.h.kind == Kind::Error) {
      uint32_t c = 0;
      if (e.msg.payload.size() >= 4) std::memcpy(&c, e.msg.payload.data(), 4);
      a->code = Code(c);
      a->why.assign(e.msg.payload.begin() + std::min<size_t>(4, e.msg.payload.size()), e.msg.payload.end());
      if (link_->identity().stages == 2) a->why.insert(0, "stage 1: ");
      return false;
    }
    *m = std::move(e.msg);
    return true;
  }
}

Answer Driver::generate(const std::vector<uint32_t>& prompt, const GenerateConfig& g) {
  if (prompt.empty() || g.max_new == 0) throw std::invalid_argument("a prompt and at least one new token");
  Answer a;
  uint32_t session = next_session_++;
  const uint32_t epoch = link_ ? link_->epoch() : 0;
  if (link_ && epoch == 0) {
    a.code = Code::kPeerLost;
    a.why = "the pair is not connected";
    return a;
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
  auto finish = [&](Answer::End end) {
    a.end = end;
    if (link_) {
      Header h;
      h.kind = end == Answer::End::kFailed ? Kind::Cancel : Kind::Close;
      h.session = session;
      link_->send(epoch, h, {}, Ms(0));
    }
    stage_.close(session);
    return a;
  };
  // Runs n tokens at the conversation's position; with a link, sends the rows (FINAL: stage 1 answers a pick).
  auto run = [&](const uint32_t* tokens, uint32_t n, bool final, Ms wait) {
    const uint64_t pos = stage_.position(session);
    stage_.run_tokens(session, tokens, n);
    if (!link_) return true;
    rows.resize(size_t(n) * stage_.row_bytes());
    stage_.read_rows(rows.data());
    Header h;
    h.kind = Kind::Rows;
    h.step = pos;
    h.rows = n;
    h.flags = final ? flag::kFinal : 0;
    return send(h, std::move(rows), wait);
  };
  // The pick of the last run's last row: from this stage's head, or from stage 1's TOKEN for position `pos`.
  auto answer = [&](uint64_t pos, Ms wait, Pick* p) {
    if (!link_) {
      *p = stage_.pick();
      return true;
    }
    Message m;
    if (!wait_answer(session, epoch, wait, &m, &a)) return false;
    std::vector<Pick> picks;
    if (m.h.kind != Kind::Token || m.h.step != pos || !decode_picks(m.payload, m.h.rows, &picks) ||
        picks.size() != 1) {
      a.code = Code::kProtocol;
      a.why = std::string("stage 1 answered ") + link::kind_name(m.h.kind) + " at " + std::to_string(m.h.step) +
              " where TOKEN at " + std::to_string(pos) + " was due";
      return false;
    }
    *p = picks[0];
    return true;
  };

  try {
    stage_.open(session);
    std::chrono::steady_clock::time_point t0;
    uint32_t from = 0;
    if (!reuse_) {
      if (link_) {
        Header open;
        open.kind = Kind::Open;
        // RESUME at zero requests an admission ACK at zero, even without a prefix store.
        if (g.confirm_admission) open.flags = flag::kResume;
        const std::string json = "{\"prompt_tokens\":" + std::to_string(prompt.size()) + "}";
        if (!send(open, std::vector<uint8_t>(json.begin(), json.end()), g.chunk_deadline)) {
          return finish(Answer::End::kFailed);
        }
        if (g.confirm_admission) {
          Message admitted;
          if (!wait_answer(session, epoch, g.chunk_deadline, &admitted, &a)) return finish(Answer::End::kFailed);
          if (admitted.h.kind != Kind::Ack || admitted.h.step || admitted.h.rows || !admitted.payload.empty()) {
            a.code = Code::kProtocol;
            a.why = "expected an admission ACK at position zero";
            return finish(Answer::End::kFailed);
          }
        }
      }
      t0 = std::chrono::steady_clock::now();
    } else {
      // With reuse the prefill's time starts before the points are found: the offer, the OPEN and stage 1's answer
      // are part of what a resume costs.
      t0 = std::chrono::steady_clock::now();
      reuse_->begin();
      std::vector<uint32_t> have = reuse_->have(prompt);  // largest first
      while (true) {
        if (link_) {
          Header open;
          open.kind = Kind::Open;
          open.flags = flag::kResume;  // the first chunk starts where stage 1 answers, at most at have[0]
          open.step = have.empty() ? 0 : have[0];
          const std::string json = reuse_->offer(prompt, have);
          if (!send(open, std::vector<uint8_t>(json.begin(), json.end()), g.chunk_deadline)) {
            return finish(Answer::End::kFailed);
          }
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
          from = have.empty() ? 0 : have[0];
        }
        if (from == 0 || reuse_->resume(session, prompt, {from}) == from) break;
        // This stage could not restore the point and stage 1 already stands at it: the prompt starts over from 0 on
        // both as a new conversation that names no points, so this happens at most once.
        have.clear();
        Header cancel;
        cancel.kind = Kind::Cancel;
        if (link_ && !send(cancel, {}, g.chunk_deadline)) return finish(Answer::End::kFailed);
        stage_.close(session);
        session = next_session_++;
        stage_.open(session);
      }
      a.reused = from;
    }
    const uint32_t chunk = stage_.max_rows();
    uint32_t chunks = 0;
    uint64_t last_pos = from;
    for (uint64_t pos = from; pos < prompt.size(); pos += chunk) {
      const uint32_t n = uint32_t(std::min<uint64_t>(chunk, prompt.size() - pos));
      last_pos = pos;
      if (!run(prompt.data() + pos, n, pos + n == prompt.size(), g.chunk_deadline)) return finish(Answer::End::kFailed);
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
    Pick p;
    if (!answer(last_pos, g.chunk_deadline, &p)) return finish(Answer::End::kFailed);
    a.prefill_ms = ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    while (true) {
      const bool forced = a.tokens.size() < g.forced.size();
      const uint32_t next = forced ? g.forced[a.tokens.size()] : p.token;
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
      const uint64_t pos = stage_.position(session);
      if (!run(&next, 1, true, g.decode_deadline) || !answer(pos, g.decode_deadline, &p)) {
        return finish(Answer::End::kFailed);
      }
    }
  } catch (const std::exception& e) {
    a.code = Code::kProtocol;
    a.why = std::string("stage 0: ") + e.what();
    return finish(Answer::End::kFailed);
  }
}

StageServer::StageServer(StageModel& stage, link::Link& link, size_t max_sessions, PrefixReuse* reuse,
                         link::Link* downstream)
    : stage_(stage), link_(link), max_sessions_(max_sessions), reuse_(reuse),
      downstream_(downstream) {
  if (stage.has_embed() || stage.has_head() != (downstream == nullptr))
    throw std::invalid_argument("only the final receiving stage holds the head");
  if (downstream_) {
    if (reuse_) throw std::invalid_argument("an intermediate cannot restore a two-stage prefix");
    events_ = std::make_shared<link::EventSignal>();
    link_.notify_on_event(events_);
    downstream_->notify_on_event(events_);
  }
}

void StageServer::stop() {
  stop_ = true;
  if (events_) events_->notify();
}

void StageServer::fail(uint32_t session, uint32_t epoch, Code code, const std::string& why) {
  Header h;
  h.kind = Kind::Error;
  h.session = session;
  const auto& me = link_.identity();
  const auto origin = me.stages > 2 ? "stage " + std::to_string(me.stage) + ": " : "";
  link_.send(epoch, h, error_payload(code, origin + why), Ms(1000));
  forget(session);
}

void StageServer::forget(uint32_t session, Kind end) {
  const auto it = epoch_of_.find(session);
  if (it != epoch_of_.end()) {
    if (downstream_ && it->second.next_epoch) {
      Header h;
      h.kind = end;
      h.session = it->second.next_id;
      downstream_->send(it->second.next_epoch, h, {}, Ms(0));
    }
    epoch_of_.erase(it);
  }
  stage_.close(session);
  if (reuse_) prompt_of_.erase(session);
}

void StageServer::downstream_event(Event& e) {
  if (e.type == Event::Type::kUp) return;
  for (auto it = epoch_of_.begin(); it != epoch_of_.end();) {
    const auto [id, hop] = *it++;
    if (hop.next_epoch != e.epoch) continue;
    if (e.type == Event::Type::kDown) {
      fail(id, hop.epoch, Code::kPeerLost, "lost stage " + std::to_string(link_.identity().stage + 1) + ": " + e.why);
      continue;
    }
    if (hop.next_id != e.msg.h.session) continue;
    Header reply = e.msg.h;
    reply.session = id;
    if (reply.kind != Kind::Ack && reply.kind != Kind::Token && reply.kind != Kind::Error) {
      fail(id, hop.epoch, Code::kProtocol, "unexpected downstream reply");
      return;
    }
    if (link_.send(hop.epoch, reply, std::move(e.msg.payload), kReplyDeadline) != Code::kNone ||
        reply.kind == Kind::Error) forget(id);
    return;
  }
}

void StageServer::run() {
  Event e;
  std::vector<uint8_t> rows;
  while (!stop_) {
    // Take one event per direction per turn so a busy prefill cannot starve errors.
    const bool returned = downstream_ && downstream_->next(&e, Ms(0));
    if (returned) downstream_event(e);
    if (!link_.next(&e, downstream_ ? Ms(0) : Ms(100))) {
      if (downstream_ && !returned) events_->wait(Ms(100));
      continue;
    }
    if (e.type == Event::Type::kDown) {
      for (auto it = epoch_of_.begin(); it != epoch_of_.end();) {
        const auto [id, hop] = *it++;
        if (hop.epoch == e.epoch) forget(id);
      }
      continue;
    }
    if (e.type != Event::Type::kMessage) continue;
    const Header& in = e.msg.h;
    const uint32_t id = in.session;
    if (in.kind == Kind::Open) {
      forget(id);
      // The RESUME flag alone asks for reuse: an unflagged OPEN is the exchange without reuse, its payload not read.
      // A flagged one is checked before it is admitted; a stage without reuse answers it by ACK 0 unread.
      const bool resume = (in.flags & flag::kResume) != 0;
      std::vector<uint32_t> tokens, have;
      if (resume && reuse_) {
        const std::string why = reuse_->check_offer(e.msg.payload, in.step, &tokens, &have);
        if (!why.empty()) {
          fail(id, e.epoch, Code::kProtocol, "open: " + why);
          continue;
        }
      }
      const size_t open_here = size_t(std::count_if(epoch_of_.begin(), epoch_of_.end(),
                                                     [&](const auto& kv) { return kv.second.epoch == e.epoch; }));
      if (open_here >= max_sessions_) {
        fail(id, e.epoch, Code::kOom,
             "open: " + std::to_string(open_here) + " conversations are open on this connection, the most it holds");
        continue;
      }
      try {
        stage_.open(id);
        epoch_of_[id] = {e.epoch, 0, 0};
      } catch (const std::exception& x) {
        fail(id, e.epoch, Code::kOom, std::string("open: ") + x.what());
        continue;
      }
      if (downstream_) {
        if (in.step != 0) {
          fail(id, e.epoch, Code::kUnsupported, "a chain opens at position zero");
          continue;
        }
        Hop& hop = epoch_of_.at(id);
        hop.next_epoch = downstream_->epoch();
        if (++next_id_ == 0) ++next_id_;
        hop.next_id = next_id_;
        Header open = in;
        open.session = hop.next_id;
        const Code code = downstream_->send(hop.next_epoch, open, std::move(e.msg.payload), kPrefillDeadline);
        if (code != Code::kNone) fail(id, e.epoch, code, "OPEN to stage " + std::to_string(link_.identity().stage + 1) + " failed");
        continue;  // the last stage returns admission through every hop
      }
      if (!resume) continue;
      // Stage 0 named the points it can resume from: resume from the largest this stage holds and answer it.
      uint32_t at = 0;
      if (reuse_) {
        try {
          reuse_->begin();
          at = reuse_->resume(id, tokens, have);
        } catch (const std::exception& x) {
          fail(id, e.epoch, Code::kProtocol, std::string("open: restore: ") + x.what());
          continue;
        }
        prompt_of_[id] = std::move(tokens);
      }
      Header ack;
      ack.kind = Kind::Ack;
      ack.session = id;
      ack.step = at;
      if (link_.send(e.epoch, ack, {}, kReplyDeadline) != Code::kNone) {
        forget(id);
      }
      continue;
    }
    auto it = epoch_of_.find(id);
    if (it == epoch_of_.end() || it->second.epoch != e.epoch) continue;  // a conversation that already ended
    if (in.kind == Kind::Cancel || in.kind == Kind::Close) {
      forget(id, in.kind);
      continue;
    }
    if (in.kind != Kind::Rows) continue;
    if (in.step != stage_.position(id)) {
      fail(id, e.epoch, Code::kProtocol,
           "rows at " + std::to_string(in.step) + ", the conversation is at " + std::to_string(stage_.position(id)));
      continue;
    }
    if (in.rows > stage_.max_rows()) {
      fail(id, e.epoch, Code::kUnsupported, std::to_string(in.rows) + " rows, above the chunk of " +
                                                std::to_string(stage_.max_rows()));
      continue;
    }
    if (reuse_) {
      // A stored point must have the chunk history of every run that resumes from it: a reused prompt's chunks start
      // on this stage's chunk grid and are full, but for the one that ends the prompt. A stage 0 with another chunk
      // (say a restart with another --max-chunk; the pair tool's manifest names the chunk too) is refused here.
      const auto p = prompt_of_.find(id);
      const uint32_t c = stage_.max_rows();
      if (p != prompt_of_.end() && in.step < p->second.size() &&
          (in.step % c != 0 || (in.rows != c && in.step + in.rows != p->second.size()))) {
        fail(id, e.epoch, Code::kProtocol,
             "rows [" + std::to_string(in.step) + ", " + std::to_string(in.step + in.rows) +
                 ") off this stage's chunk grid of " + std::to_string(c) + ": reuse needs one chunk on both stages");
        continue;
      }
      // A reused prompt's prefill ends at the offered length: rows past it are positions the checked offer never
      // declared (after_run stores nothing past it, so they would run unchecked); the driver sends the exact remainder.
      if (p != prompt_of_.end() && in.step < p->second.size() && in.step + in.rows > p->second.size()) {
        fail(id, e.epoch, Code::kProtocol,
             "rows [" + std::to_string(in.step) + ", " + std::to_string(in.step + in.rows) + ") past the offered " +
                 std::to_string(p->second.size()) + " tokens");
        continue;
      }
    }
    Header out;
    out.session = id;
    out.step = in.step;
    std::vector<uint8_t> payload;
    try {
      stage_.run_rows(id, e.msg.payload.data(), in.rows);
      if (downstream_) {
        rows.resize(e.msg.payload.size());
        stage_.read_rows(rows.data());
        Header forward = in;
        forward.session = it->second.next_id;
        const Code code = downstream_->send(it->second.next_epoch, forward, std::move(rows), kPrefillDeadline);
        if (code != Code::kNone) fail(id, e.epoch, code, "ROWS to stage " + std::to_string(link_.identity().stage + 1) + " failed");
        else rows_done_ += in.rows;
        continue;
      }
      if (in.flags & flag::kFinal) {
        out.kind = Kind::Token;
        out.rows = 1;
        payload = encode_picks({stage_.pick()});
      } else {
        out.kind = Kind::Ack;
      }
      if (reuse_) {
        const auto p = prompt_of_.find(id);
        if (p != prompt_of_.end()) reuse_->after_run(id, p->second, stage_.position(id));
      }
    } catch (const std::length_error& x) {
      fail(id, e.epoch, Code::kContextLimit, x.what());
      continue;
    } catch (const std::bad_alloc& x) {
      fail(id, e.epoch, Code::kOom, x.what());
      continue;
    } catch (const std::exception& x) {
      fail(id, e.epoch, Code::kProtocol, std::string("run: ") + x.what());
      continue;
    }
    rows_done_ += in.rows;
    if (link_.send(e.epoch, out, std::move(payload), kReplyDeadline) != Code::kNone) {
      forget(id);
    }
  }
  while (!epoch_of_.empty()) forget(epoch_of_.begin()->first);
}

}  // namespace ragon::advisor
