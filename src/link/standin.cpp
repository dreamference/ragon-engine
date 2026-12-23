#include "link/standin.hpp"

#include <cstring>
#include <stdexcept>

#include <nlohmann/json.hpp>
#include <unordered_map>

namespace ragon::link::standin {
namespace {

// Every value stays a small integer (embed below 97, each stage adds at most stages + 12), so float sums are exact
// and every box computes the same bits.
uint64_t checksum(const float* row, size_t n) {
  uint64_t c = 0;
  for (size_t j = 0; j < n; ++j) c += uint64_t(row[j]) * (j % 5 + 1);
  return c % 65521;
}

// TOKEN payloads (frame.hpp's picks): the stand-in has no logits, so gap and digest stay 0.
std::vector<uint8_t> tokens_payload(const std::vector<uint32_t>& t) {
  std::vector<Pick> picks(t.size());
  for (size_t i = 0; i < t.size(); ++i) picks[i].token = t[i];
  return encode_picks(picks);
}

// The tokens of a TOKEN message; empty when its payload does not hold its rows' picks.
std::vector<uint32_t> payload_tokens(const Message& m) {
  std::vector<Pick> picks;
  if (!decode_picks(m.payload, m.h.rows, &picks)) return {};
  std::vector<uint32_t> t;
  for (const Pick& p : picks) t.push_back(p.token);
  return t;
}

void busy(Us t) {
  if (t.count() > 0) std::this_thread::sleep_for(t);
}

}  // namespace

void Model::embed(uint32_t token, float* row) const {
  for (size_t j = 0; j < floats(); ++j) row[j] = float((uint64_t(token) * 7 + j) % 97);
}

uint32_t Model::sample(const float* row) const {
  uint64_t s = 0;
  for (size_t j = 0; j < floats(); ++j) s += uint64_t(row[j]) * (j % 3 + 1);
  return uint32_t(s % vocab);
}

void apply_stage(const Model& m, uint32_t stage, History& h, uint64_t pos, float* rows, uint32_t n) {
  if (h.end() != pos) throw std::logic_error("stage history does not end at the chunk's position");
  size_t f = m.floats();
  for (uint32_t r = 0; r < n; ++r) {
    float* row = rows + size_t(r) * f;
    float add = float(stage + 1 + h.prefix.back() % 13);
    for (size_t j = 0; j < f; ++j) row[j] += add;
    h.prefix.push_back(h.prefix.back() + checksum(row, f));
  }
}

std::vector<uint32_t> reference(const Model& m, const std::vector<uint32_t>& prompt, uint32_t max_new) {
  std::vector<History> hist(m.stages);
  std::vector<float> row(m.floats());
  std::vector<uint32_t> out;
  uint32_t next = 0;
  for (uint64_t p = 0; p < prompt.size(); ++p) {
    m.embed(prompt[p], row.data());
    for (uint32_t s = 0; s < m.stages; ++s) apply_stage(m, s, hist[s], p, row.data(), 1);
    next = m.sample(row.data());
  }
  uint64_t pos = prompt.size();
  while (out.size() < max_new) {
    out.push_back(next);
    if (out.size() == max_new) break;
    m.embed(next, row.data());
    for (uint32_t s = 0; s < m.stages; ++s) apply_stage(m, s, hist[s], pos, row.data(), 1);
    next = m.sample(row.data());
    ++pos;
  }
  return out;
}

StageNode::StageNode(const Model& m, uint32_t stage, Link& in, Link* out, Us compute_per_row)
    : m_(m), stage_(stage), in_(in), out_(out), compute_(compute_per_row), last_(stage + 1 == m.stages) {
  if (stage == 0 || stage >= m.stages) throw std::invalid_argument("StageNode runs stages 1..N-1");
  if ((m.stages > 2) != (out != nullptr)) throw std::invalid_argument("N > 2 needs an outgoing link, N = 2 none");
  thread_ = std::thread([this] { loop(); });
}

StageNode::~StageNode() { stop(); }

void StageNode::stop() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
}

void StageNode::drain_out() {
  Event e;
  while (out_ && out_->next(&e, Ms(0))) {
    if (e.type != Event::Type::kDown) continue;
    for (auto it = sessions_.begin(); it != sessions_.end();) {
      if (it->second.out_epoch == e.epoch) {
        // The last hop's front saw this DOWN directly. An interior hop carries it back to the waiting front.
        if (!last_) in_.abort_epoch(it->second.in_epoch);
        it = sessions_.erase(it);
      } else {
        ++it;
      }
    }
  }
}

Code StageNode::forward(const Session& s, Header h, std::vector<uint8_t> payload) {
  h.session = s.out_id;
  return (out_ ? *out_ : in_).send(s.out_epoch, h, std::move(payload), Ms(30000));
}

void StageNode::loop() {
  Event e;
  while (!stop_) {
    drain_out();
    if (!in_.next(&e, Ms(100))) continue;
    if (e.type == Event::Type::kDown) {
      for (auto it = sessions_.begin(); it != sessions_.end();) {
        if (it->second.in_epoch != e.epoch) {
          ++it;
          continue;
        }
        if (!last_) {
          Header cancel;
          cancel.kind = Kind::Cancel;
          forward(it->second, cancel, {});
        }
        it = sessions_.erase(it);
      }
      continue;
    }
    if (e.type != Event::Type::kMessage) continue;
    Message& msg = e.msg;
    uint32_t id = msg.h.session;
    auto it = sessions_.find(id);
    if (msg.h.kind == Kind::Open) {
      Session s;
      s.in_epoch = e.epoch;
      s.out_epoch = out_ ? out_->epoch() : e.epoch;
      s.hist.base = msg.h.step;
      s.earliest = msg.h.flags & flag::kResume ? 0 : msg.h.step;
      s.out_id = id;
      if (!last_) {
        // The next link numbers its own OPENs. Carry the return mailbox unchanged around the ring.
        if (stage_ == 1 && !msg.h.rows) msg.h.rows = id;
        if (out_->open(s.out_epoch, msg.h, std::move(msg.payload), &s.out_id) != Code::kNone) {
          // No downstream conversation exists to carry a terminal answer back round the ring.
          in_.abort_epoch(e.epoch);
          continue;
        }
      } else if (out_) {
        if (msg.h.rows) s.out_id = msg.h.rows;
        auto meta = nlohmann::json::parse(msg.payload.begin(), msg.payload.end(), nullptr, false);
        if (meta.contains("reply_epoch")) {
          const auto& epoch = meta["reply_epoch"];
          if (!epoch.is_number_unsigned() || epoch.get<uint64_t>() > UINT32_MAX) {
            in_.abort_epoch(e.epoch);
            continue;
          }
          // A front whose return epoch ended already failed this request. Leave newer mailboxes alone.
          if (epoch.get<uint32_t>() != s.out_epoch) continue;
        }
      }
      sessions_.insert_or_assign(id, std::move(s));
      continue;
    }
    if (it == sessions_.end() || it->second.in_epoch != e.epoch) continue;  // a conversation that already failed
    Session& s = it->second;
    if (msg.h.kind == Kind::Cancel || msg.h.kind == Kind::Close) {
      if (!last_ || (msg.h.kind == Kind::Cancel && !msg.payload.empty())) {
        if (last_) msg.h.kind = Kind::Error;
        if (forward(s, msg.h, std::move(msg.payload)) != Code::kNone) in_.abort_epoch(e.epoch);
      }
      sessions_.erase(it);
      continue;
    }
    if (msg.h.kind != Kind::Rows) continue;
    if (msg.h.step < s.earliest || msg.h.step > s.hist.end()) {
      // A middle stage carries the failure forward on CANCEL; only the last hop sends ERROR to the front.
      Header terminal;
      terminal.kind = last_ ? Kind::Error : Kind::Cancel;
      uint32_t code = uint32_t(Code::kProtocol);
      std::vector<uint8_t> payload(sizeof(code));
      std::memcpy(payload.data(), &code, sizeof(code));
      if (forward(s, terminal, std::move(payload)) != Code::kNone) in_.abort_epoch(e.epoch);
      sessions_.erase(it);
      continue;
    }
    s.hist.rewind(msg.h.step);
    s.earliest = msg.h.step + ((msg.h.flags & flag::kDraft) ? 1 : msg.h.rows);
    float* rows = reinterpret_cast<float*>(msg.payload.data());
    apply_stage(m_, stage_, s.hist, msg.h.step, rows, msg.h.rows);
    busy(compute_ * msg.h.rows);
    rows_done_ += msg.h.rows;
    Code c;
    if (!last_) {
      c = forward(s, msg.h, std::move(msg.payload));
    } else {
      Header h;
      h.step = msg.h.step;
      if (!(msg.h.flags & flag::kFinal)) {
        h.kind = Kind::Ack;
        c = forward(s, h, {});
      } else {
        // A drafted step samples every row (stage 0 keeps the drafts that match); otherwise only the last row.
        std::vector<uint32_t> tokens;
        size_t f = m_.floats();
        uint32_t first = (msg.h.flags & flag::kDraft) ? 0 : msg.h.rows - 1;
        for (uint32_t r = first; r < msg.h.rows; ++r) tokens.push_back(m_.sample(rows + size_t(r) * f));
        h.kind = Kind::Token;
        h.rows = uint32_t(tokens.size());
        c = forward(s, h, tokens_payload(tokens));
      }
    }
    if (c != Code::kNone) {
      in_.abort_epoch(e.epoch);
      sessions_.erase(it);
    }
  }
}

Front::Front(const Model& m, Link& out, Link& in, FrontConfig cfg) : m_(m), out_(out), in_(in), cfg_(cfg) {
  if (cfg_.draft == 0 || cfg_.chunk_rows == 0) throw std::invalid_argument("draft and chunk_rows must be positive");
  in_thread_ = std::thread([this] { dispatch(in_, true); });
  if (&out_ != &in_) out_thread_ = std::thread([this] { dispatch(out_, false); });
}

Front::~Front() {
  stop_ = true;
  if (in_thread_.joinable()) in_thread_.join();
  if (out_thread_.joinable()) out_thread_.join();
}

void Front::dispatch(Link& link, bool answers) {
  bool both = &out_ == &in_;
  Event e;
  while (!stop_) {
    if (!link.next(&e, Ms(100))) continue;
    std::lock_guard lk(mu_);
    if (e.type == Event::Type::kDown) {
      // Every conversation that crossed the dead connection fails now, not at its deadline.
      for (auto& [id, box] : boxes_) {
        bool crossed = answers ? box.in_epoch == e.epoch : box.out_epoch == e.epoch;
        if (both) crossed = box.in_epoch == e.epoch;
        if (crossed && box.lost == Code::kNone) {
          box.lost = Code::kPeerLost;
          box.why = e.why;
        }
      }
      cv_.notify_all();
      continue;
    }
    if (e.type != Event::Type::kMessage || !answers) continue;
    auto it = boxes_.find(e.msg.h.session);
    if (it == boxes_.end() || it->second.in_epoch != e.epoch) continue;
    it->second.inbox.push_back(std::move(e.msg));
    cv_.notify_all();
  }
}

bool Front::wait_message(uint32_t session, Ms deadline, Message* m, Result* r) {
  std::unique_lock lk(mu_);
  Mailbox& box = boxes_[session];
  bool ok = cv_.wait_for(lk, deadline, [&] { return !box.inbox.empty() || box.lost != Code::kNone || stop_; });
  if (!box.inbox.empty()) {
    *m = std::move(box.inbox.front());
    box.inbox.pop_front();
    if (m->h.kind == Kind::Error) {
      uint32_t code = uint32_t(Code::kProtocol);
      if (m->payload.size() >= sizeof(code)) std::memcpy(&code, m->payload.data(), sizeof(code));
      r->code = code && code <= uint32_t(Code::kWindowFull) ? Code(code) : Code::kProtocol;
      r->why = code_name(r->code);
      return false;
    }
    return true;
  }
  r->code = box.lost != Code::kNone ? box.lost : Code::kPeerLost;
  r->why = box.lost != Code::kNone ? box.why : (ok ? "stopped" : "no answer within the deadline");
  return false;
}

Result Front::generate(const std::vector<uint32_t>& prompt, uint32_t max_new) {
  Result r;
  if (prompt.empty() || max_new == 0) throw std::invalid_argument("a prompt and at least one new token");
  uint32_t out_epoch = out_.epoch(), in_epoch = in_.epoch();
  if (out_epoch == 0 || in_epoch == 0) {
    r.code = Code::kPeerLost;
    r.why = "the pair is not connected";
    return r;  // Ragon never waits on a missing peer
  }
  Header open;
  open.kind = Kind::Open;
  std::string json = "{\"prompt_tokens\":" + std::to_string(prompt.size());
  uint32_t mailbox = 0;
  if (&in_ != &out_) {
    // The return link can survive a restart of the request link. Its mailboxes must not alias late answers.
    r.code = in_.reserve_mailbox(in_epoch, &mailbox);
    if (r.code != Code::kNone) {
      r.why = code_name(r.code);
      return r;
    }
    open.rows = mailbox;
    json += ",\"reply_epoch\":" + std::to_string(in_epoch);
  }
  json += "}";
  uint32_t id = 0;
  {
    // Under the mailboxes' lock: the conversation has its box before an answer or the connection's end is dispatched.
    std::lock_guard lk(mu_);
    Code c = out_.open(out_epoch, open, std::vector<uint8_t>(json.begin(), json.end()), &id);
    if (c != Code::kNone) {
      r.code = c;
      r.why = std::string("send: ") + code_name(c);
      return r;
    }
    if (!mailbox) mailbox = id;
    Mailbox& box = boxes_[mailbox];
    box.out_epoch = out_epoch;
    box.in_epoch = in_epoch;
  }
  auto finish = [&](Code c, const std::string& why) {
    if (r.code == Code::kNone) {
      r.code = c;
      r.why = why;
    }
    Header h;
    h.session = id;
    h.kind = r.code == Code::kNone ? Kind::Close : Kind::Cancel;
    out_.send(out_epoch, h, {}, Ms(0));
    std::lock_guard lk(mu_);
    boxes_.erase(mailbox);
    return r;
  };
  auto send = [&](Header h, std::vector<uint8_t> p, Ms wait) {
    h.session = id;
    Code c = out_.send(out_epoch, h, std::move(p), wait);
    if (c != Code::kNone) {
      r.code = c;
      r.why = std::string("send: ") + code_name(c);
    }
    return c == Code::kNone;
  };

  History hist;
  size_t f = m_.floats();
  std::vector<uint32_t> context = prompt;  // the drafter looks up what followed a token before
  std::unordered_map<uint32_t, uint32_t> follows;
  for (size_t i = 0; i + 1 < context.size(); ++i) follows[context[i]] = context[i + 1];

  // Prefill: chunks go out back to back (credit bounds them); every chunk but the last is answered by an ACK.
  uint32_t chunks = 0;
  for (uint64_t pos = 0; pos < prompt.size(); pos += cfg_.chunk_rows) {
    uint32_t n = uint32_t(std::min<uint64_t>(cfg_.chunk_rows, prompt.size() - pos));
    std::vector<uint8_t> payload(size_t(n) * m_.row_bytes);
    float* rows = reinterpret_cast<float*>(payload.data());
    {
      std::lock_guard g(gpu_);
      for (uint32_t i = 0; i < n; ++i) m_.embed(prompt[pos + i], rows + size_t(i) * f);
      apply_stage(m_, 0, hist, pos, rows, n);
      busy(cfg_.compute_per_row * n);
    }
    Header h;
    h.kind = Kind::Rows;
    h.step = pos;
    h.rows = n;
    if (pos + n == prompt.size()) h.flags = flag::kFinal;
    if (!send(h, std::move(payload), cfg_.chunk_deadline)) return finish(r.code, r.why);
    ++chunks;
  }
  Message m;
  uint32_t next = 0;
  for (uint32_t got = 0; got < chunks; ++got) {
    if (!wait_message(mailbox, cfg_.chunk_deadline, &m, &r)) return finish(r.code, r.why);
    if (m.h.kind == Kind::Token) {
      std::vector<uint32_t> t = payload_tokens(m);
      if (t.size() != 1 || got + 1 != chunks) return finish(Code::kProtocol, "unexpected TOKEN in prefill");
      next = t[0];
    } else if (m.h.kind != Kind::Ack) {
      return finish(Code::kProtocol, std::string("unexpected ") + kind_name(m.h.kind));
    }
  }

  // Decode: one row per step, or the committed token and draft-1 drafts with DRAFT.
  uint64_t pos = prompt.size();
  while (true) {
    r.tokens.push_back(next);
    context.push_back(next);
    follows[context[context.size() - 2]] = next;
    if (r.tokens.size() >= max_new) break;
    std::vector<uint32_t> inputs{next};
    while (inputs.size() < cfg_.draft) {
      auto fit = follows.find(inputs.back());
      if (fit == follows.end()) break;
      inputs.push_back(fit->second);
    }
    uint32_t n = uint32_t(inputs.size());
    std::vector<uint8_t> payload(size_t(n) * m_.row_bytes);
    float* rows = reinterpret_cast<float*>(payload.data());
    {
      std::lock_guard g(gpu_);
      hist.rewind(pos);
      for (uint32_t i = 0; i < n; ++i) m_.embed(inputs[i], rows + size_t(i) * f);
      apply_stage(m_, 0, hist, pos, rows, n);
      busy(cfg_.compute_per_row * n);
    }
    Header h;
    h.kind = Kind::Rows;
    h.step = pos;
    h.rows = n;
    h.flags = flag::kFinal | (n > 1 ? flag::kDraft : 0);
    if (!send(h, std::move(payload), cfg_.decode_deadline)) return finish(r.code, r.why);
    if (!wait_message(mailbox, cfg_.decode_deadline, &m, &r)) return finish(r.code, r.why);
    std::vector<uint32_t> t = payload_tokens(m);
    if (m.h.kind != Kind::Token || m.h.step != pos || t.size() != n) {
      return finish(Code::kProtocol, "TOKEN does not answer the step");
    }
    // Keep sampled token j while the draft fed at row j + 1 equals it (sample, then compare: exact at any setting).
    uint32_t keep = 1;
    while (keep < n && inputs[keep] == t[keep - 1]) ++keep;
    drafted_ += n - 1;
    accepted_ += keep - 1;
    for (uint32_t j = 0; j + 1 < keep && r.tokens.size() < max_new; ++j) {
      r.tokens.push_back(t[j]);
      context.push_back(t[j]);
      follows[context[context.size() - 2]] = t[j];
    }
    next = t[keep - 1];
    pos += keep;
    if (r.tokens.size() >= max_new) break;
  }
  return finish(Code::kNone, "");
}

}  // namespace ragon::link::standin
