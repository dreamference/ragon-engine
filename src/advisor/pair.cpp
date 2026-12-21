#include "advisor/pair.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>
#include <string>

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

std::vector<Pick> head_answer(StageModel& stage, uint32_t session, DraftState& st, uint64_t step, uint32_t rows,
                              bool final, bool drafted, uint32_t* kept, std::vector<uint32_t>* drafts) {
  *kept = 0;
  drafts->clear();
  std::vector<Pick> picks;
  if (final) picks = stage.picks(drafted ? rows : 1);
  if (st.k == 0) {
    if (drafted) throw std::logic_error("a drafted batch in a conversation without drafts");
    return picks;
  }
  std::vector<uint32_t> next;
  uint32_t read = rows;
  if (drafted) {
    if (!final || st.drafts.size() + 1 != rows) {
      throw std::logic_error("a drafted batch of " + std::to_string(rows) + " rows after " +
                             std::to_string(st.drafts.size()) + " drafts");
    }
    *kept = kept_drafts(picks, st.drafts);
    read = *kept + 1;
    next.assign(st.drafts.begin(), st.drafts.begin() + *kept);
    next.push_back(picks[*kept].token);
  } else {
    // A prompt chunk: row i's next token is the prompt's at step + i + 1; after the prompt's last, the pick.
    for (uint32_t i = 0; i < rows; ++i) {
      const uint64_t at = step + i + 1;
      if (at < st.prompt.size()) {
        next.push_back(st.prompt[at]);
      } else if (final && i + 1 == rows && at == st.prompt.size()) {
        next.push_back(picks.back().token);
      } else {
        throw std::logic_error("a prompt chunk past the " + std::to_string(st.prompt.size()) + " tokens OPEN gave");
      }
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
  std::memcpy(p.data() + at, prompt.data(), prompt.size() * 4);
  return p;
}

namespace {

// OPEN's JSON object, read in place by JSON's grammar: the three draft fields at the top level, every other value
// skipped. Nesting deeper than 32 is refused: an OPEN header never nests, and the recursion stays bounded. Nothing is
// allocated (keys are compared in a fixed buffer), so a request is read before admission at no cost in memory.
class OpenHeader {
 public:
  explicit OpenHeader(const std::vector<uint8_t>& p) : p_(p) {}
  // Reads the object; *end is the offset after its '}'.
  bool read(size_t* end) {
    ws();
    if (!eat('{')) return false;
    ws();
    if (!eat('}')) {
      do {
        ws();
        Key key;
        if (!string(&key)) return false;
        ws();
        if (!eat(':')) return false;
        ws();
        Field* f = key.is("prompt_tokens") ? &n : key.is("draft") ? &k : key.is("context") ? &c : nullptr;
        if (f ? (f->present || !integer(&f->v)) : !value(1)) return false;
        if (f) f->present = true;
        ws();
      } while (eat(','));
      if (!eat('}')) return false;
    }
    *end = i_;
    return true;
  }
  // Whether the object names "draft" at its top level: every value is skipped by JSON's grammar alone and keys may
  // repeat, so a field that read() refuses does not hide the key behind it. Absent only when the object was read to
  // its closing brace; a scan that stops before it (text that is not JSON, nesting past 32) cannot rule the key out.
  DraftKey draft_key() {
    ws();
    if (!eat('{')) return DraftKey::kUnread;
    ws();
    if (eat('}')) return DraftKey::kAbsent;
    do {
      ws();
      Key k;
      if (!string(&k)) return DraftKey::kUnread;
      if (k.is("draft")) return DraftKey::kNamed;
      ws();
      if (!eat(':')) return DraftKey::kUnread;
      ws();
      if (!value(1)) return DraftKey::kUnread;
      ws();
    } while (eat(','));
    return eat('}') ? DraftKey::kAbsent : DraftKey::kUnread;
  }
  // After read(): only JSON whitespace up to the payload's end (an OPEN without drafts is the object and nothing else).
  bool only_whitespace_left() {
    ws();
    return !more();
  }
  struct Field {
    bool present = false;
    uint64_t v = 0;
  } n, k, c;

 private:
  // A key decoded into 16 bytes: the longest name looked for has 13, so a longer key names none of them.
  struct Key {
    char s[16];
    size_t n = 0;
    void push_back(char ch) {
      if (n < sizeof s) s[n] = ch;
      ++n;
    }
    bool is(const char* w) const {
      const size_t m = std::strlen(w);
      return n == m && std::memcmp(s, w, m) == 0;
    }
  };
  bool more() const { return i_ < p_.size(); }
  bool eat(char ch) {
    if (!more() || p_[i_] != uint8_t(ch)) return false;
    ++i_;
    return true;
  }
  void ws() {
    while (more() && (p_[i_] == ' ' || p_[i_] == '\t' || p_[i_] == '\n' || p_[i_] == '\r')) ++i_;
  }
  bool digit() const { return more() && p_[i_] >= '0' && p_[i_] <= '9'; }
  // A draft field: 0, or 1 to 9 digits without a leading zero; no sign, fraction or exponent.
  bool integer(uint64_t* v) {
    size_t digits = 0;
    for (*v = 0; digit(); ++i_, ++digits) *v = *v * 10 + uint64_t(p_[i_] - '0');
    return digits >= 1 && digits <= 9 && !(digits > 1 && p_[i_ - digits] == '0');  // a '.' or 'e' after: no ',' or '}'
  }
  // A string as JSON text holds it: UTF-8 throughout (no overlong form, no surrogate, at most U+10FFFF) and
  // a \\u escape of a surrogate only as a high-low pair, so every string decodes to Unicode. *out (when given) gets it
  // with its escapes resolved, a \\u escape above 0x7f as 0x01 (no key has one).
  bool string(Key* out) {
    if (!eat('"')) return false;
    while (more()) {
      const uint8_t ch = p_[i_++];
      if (ch == '"') return true;
      if (ch < 0x20) return false;
      if (ch >= 0x80) {
        if (!utf8(ch, out)) return false;
        continue;
      }
      if (ch != '\\') {
        if (out) out->push_back(char(ch));
        continue;
      }
      if (!more()) return false;
      const uint8_t e = p_[i_++];
      static const char kFrom[] = "\"\\/bfnrt", kTo[] = "\"\\/\b\f\n\r\t";
      if (const char* at = e ? std::strchr(kFrom, e) : nullptr) {
        if (out) out->push_back(kTo[at - kFrom]);
        continue;
      }
      uint32_t u = 0, low = 0;
      if (e != 'u' || !hex4(&u) || (u >= 0xdc00 && u <= 0xdfff)) return false;
      if (u >= 0xd800 && u <= 0xdbff && !(eat('\\') && eat('u') && hex4(&low) && low >= 0xdc00 && low <= 0xdfff)) {
        return false;
      }
      if (out) out->push_back(u < 0x80 ? char(u) : '\x01');
    }
    return false;
  }
  // The rest of a UTF-8 sequence whose lead byte (above 0x7f) was just read: 1 to 3 continuation bytes, the first one's
  // range narrowed after E0, ED, F0 and F4 so that overlong forms, surrogates and code points past U+10FFFF fail.
  bool utf8(uint8_t lead, Key* out) {
    int tail = 0;
    uint8_t lo = 0x80, hi = 0xbf;
    if (lead >= 0xc2 && lead <= 0xdf) {
      tail = 1;
    } else if (lead >= 0xe0 && lead <= 0xef) {
      tail = 2;
      if (lead == 0xe0) lo = 0xa0;
      if (lead == 0xed) hi = 0x9f;
    } else if (lead >= 0xf0 && lead <= 0xf4) {
      tail = 3;
      if (lead == 0xf0) lo = 0x90;
      if (lead == 0xf4) hi = 0x8f;
    } else {
      return false;  // a continuation byte, C0, C1 or F5..FF where a sequence starts
    }
    if (out) out->push_back(char(lead));
    for (int j = 0; j < tail; ++j, lo = 0x80, hi = 0xbf) {
      if (!more() || p_[i_] < lo || p_[i_] > hi) return false;
      if (out) out->push_back(char(p_[i_]));
      ++i_;
    }
    return true;
  }
  // The 4 hex digits of a \\u escape.
  bool hex4(uint32_t* u) {
    if (i_ + 4 > p_.size()) return false;
    *u = 0;
    for (int j = 0; j < 4; ++j, ++i_) {
      const uint8_t h = p_[i_];
      const int d = h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10
                    : h >= 'A' && h <= 'F' ? h - 'A' + 10 : -1;
      if (d < 0) return false;
      *u = *u * 16 + uint32_t(d);
    }
    return true;
  }
  bool number() {
    eat('-');
    if (!digit()) return false;
    if (!eat('0')) while (digit()) ++i_;
    if (eat('.')) {
      if (!digit()) return false;
      while (digit()) ++i_;
    }
    if (more() && (p_[i_] == 'e' || p_[i_] == 'E')) {
      ++i_;
      if (!eat('+')) eat('-');
      if (!digit()) return false;
      while (digit()) ++i_;
    }
    return true;
  }
  bool literal(const char* w) {
    const size_t n = std::strlen(w);
    if (i_ + n > p_.size() || std::memcmp(p_.data() + i_, w, n) != 0) return false;
    i_ += n;
    return true;
  }
  // Any JSON value, skipped; `depth` counts the objects and arrays around it.
  bool value(int depth) {
    if (!more() || depth > 32) return false;
    const uint8_t ch = p_[i_];
    if (ch == '"') return string(nullptr);
    if (ch == '{' || ch == '[') {
      const char close = ch == '{' ? '}' : ']';
      ++i_;
      ws();
      if (eat(close)) return true;
      do {
        ws();
        if (ch == '{') {
          if (!string(nullptr)) return false;
          ws();
          if (!eat(':')) return false;
          ws();
        }
        if (!value(depth + 1)) return false;
        ws();
      } while (eat(','));
      return eat(close);
    }
    if (ch == 't') return literal("true");
    if (ch == 'f') return literal("false");
    if (ch == 'n') return literal("null");
    return number();
  }
  const std::vector<uint8_t>& p_;
  size_t i_ = 0;
};

}  // namespace

bool parse_open(const std::vector<uint8_t>& payload, DraftState* st, size_t* ids_at) {
  *st = DraftState{};
  *ids_at = payload.size();
  if (payload.empty()) return true;  // an OPEN without a header: no drafts
  OpenHeader h(payload);
  size_t end = 0;
  if (!h.read(&end)) return false;
  if (!h.k.present || h.k.v == 0) return h.only_whitespace_left();  // no drafts: the object is the whole header
  const uint64_t n = h.n.v;
  if (!h.n.present || !h.c.present || h.c.v == 0 || h.k.v > 64 || end >= payload.size() || payload[end] != '\n' ||
      payload.size() - end - 1 != n * 4) {
    return false;
  }
  st->k = uint32_t(h.k.v);
  st->context = h.c.v;
  *ids_at = end + 1;
  return true;
}

void open_prompt(const std::vector<uint8_t>& payload, size_t ids_at, DraftState* st) {
  st->prompt.resize((payload.size() - ids_at) / 4);
  std::memcpy(st->prompt.data(), payload.data() + ids_at, st->prompt.size() * 4);
}

DraftKey open_draft_key(const std::vector<uint8_t>& payload) { return OpenHeader(payload).draft_key(); }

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
      a->why = "stage 1: " + std::string(e.msg.payload.begin() + std::min<size_t>(4, e.msg.payload.size()),
                                         e.msg.payload.end());
      return false;
    }
    *m = std::move(e.msg);
    return true;
  }
}

Answer Driver::generate(const std::vector<uint32_t>& prompt, const GenerateConfig& g) {
  if (prompt.empty() || g.max_new == 0) throw std::invalid_argument("a prompt and at least one new token");
  if (g.draft && !g.forced.empty()) throw std::invalid_argument("forced tokens run without drafts");
  if (g.draft > 64) throw std::invalid_argument("at most 64 drafts a step");
  // A resumed conversation's draft layer never read the reused prefix (the store holds the target layers' cache and
  // state only), so its drafts would come from a cache that is not the prompt's: speculation and reuse are one or the
  // other until the store keeps the draft layer too.
  if (g.draft && reuse_) throw std::invalid_argument("drafts with context reuse: refused (no draft-layer cache stored)");
  Answer a;
  const uint32_t session = next_session_++;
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

  try {
    stage_.open(session);
    std::chrono::steady_clock::time_point t0;
    uint32_t from = 0;
    if (!reuse_) {
      if (link_) {
        Header open;
        open.kind = Kind::Open;
        if (!send(open, open_payload(prompt, g.draft, stage_.max_context()), g.chunk_deadline)) {
          return finish(Answer::End::kFailed);
        }
      }
      t0 = std::chrono::steady_clock::now();
    } else {
      // With reuse the prefill's time starts before the points are found: the offer, the OPEN and stage 1's answer
      // are part of what a resume costs.
      t0 = std::chrono::steady_clock::now();
      reuse_->begin();
      const std::vector<uint32_t> have = reuse_->have(prompt);  // largest first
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
      } else if (!have.empty()) {
        from = have[0];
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
  } catch (const std::exception& e) {
    a.code = Code::kProtocol;
    a.why = std::string("stage 0: ") + e.what();
    return finish(Answer::End::kFailed);
  }
}

StageServer::StageServer(StageModel& stage, link::Link& link, size_t max_sessions, PrefixReuse* reuse)
    : stage_(stage), link_(link), max_sessions_(max_sessions), reuse_(reuse) {
  if (stage.has_embed() || !stage.has_head()) {
    throw std::invalid_argument("the stage server is the last stage of a pair: the head, no embedding");
  }
}

void StageServer::stop() { stop_ = true; }

void StageServer::fail(uint32_t session, uint32_t epoch, Code code, std::string_view why) {
  Header h;
  h.kind = Kind::Error;
  h.session = session;
  // The answer is best effort: if its few bytes cannot be allocated or queued, the conversation still ends here.
  try {
    link_.send(epoch, h, error_payload(code, why), Ms(1000));
  } catch (const std::exception&) {
  }
  forget(session);
  epoch_of_.erase(session);
  draft_of_.erase(session);
}

void StageServer::forget(uint32_t session) {
  stage_.close(session);
  if (reuse_) prompt_of_.erase(session);
}

// One OPEN: refused, or admitted (and, flagged, answered by ACK at the point it resumes from).
void StageServer::admit(const Event& e) {
  const Header& in = e.msg.h;
  const uint32_t id = in.session;
  forget(id);
  epoch_of_.erase(id);
  draft_of_.erase(id);
  // The RESUME flag alone asks for reuse: an unflagged OPEN is the exchange without reuse, its payload read
  // for drafts only (parse_open); a flagged one is checked before it is admitted. Speculation and reuse are
  // one or the other on every stage 1, before anything is opened: a flagged OPEN that names drafts, or whose
  // JSON object does not read to its closing brace (the key could follow where the scan stopped), is refused
  // whether or not this stage keeps a store (a stage without one answers any other flagged OPEN by ACK 0), and
  // a stage with a store refuses an unflagged OPEN with drafts (it holds no draft layer: the first draft step
  // would fail after the prompt's rows ran).
  // Admission runs in two parts. First the refusals that read the payload in place and copy nothing of it (the
  // draft fields, the draft key, the session cap); then, for an OPEN that passed them, everything that copies or
  // opens (the offer's check, the prompt's ids, the session) inside this request's handler: an allocation that
  // fails there answers ERROR oom and ends this request only, and a refused OPEN never copies its ids (up to 4 bytes
  // a context token). run() catches whatever else an OPEN throws.
  const bool resume = (in.flags & flag::kResume) != 0;
  DraftState ds;
  size_t ids_at = 0;
  if (resume) {
    const DraftKey d = open_draft_key(e.msg.payload);
    if (d != DraftKey::kAbsent) {
      fail(id, e.epoch, Code::kProtocol,
           d == DraftKey::kNamed
               ? "open: a RESUME OPEN with drafts: speculation does not resume a prefix"
               : "open: a RESUME OPEN whose JSON object does not read to its end: drafts cannot be ruled out");
      return;
    }
  } else {
    if (!parse_open(e.msg.payload, &ds, &ids_at)) {
      fail(id, e.epoch, Code::kProtocol, "open: an unreadable payload");
      return;
    }
    if (ds.k > 0 && reuse_) {
      fail(id, e.epoch, Code::kProtocol, "open: drafts on a stage with context reuse: refused (no draft layer)");
      return;
    }
  }
  const size_t open_here = size_t(std::count_if(epoch_of_.begin(), epoch_of_.end(),
                                                 [&](const auto& kv) { return kv.second == e.epoch; }));
  if (open_here >= max_sessions_) {
    fail(id, e.epoch, Code::kOom,
         "open: " + std::to_string(open_here) + " conversations are open on this connection, the most it holds");
    return;
  }
  std::vector<uint32_t> tokens, have;
  try {
    if (resume && reuse_) {
      const std::string why = reuse_->check_offer(e.msg.payload, in.step, &tokens, &have);
      if (!why.empty()) {
        fail(id, e.epoch, Code::kProtocol, "open: " + why);
        return;
      }
    }
    if (ds.k > 0) open_prompt(e.msg.payload, ids_at, &ds);
    stage_.open(id);
    epoch_of_[id] = e.epoch;
    if (ds.k > 0) draft_of_[id] = std::move(ds);
  } catch (const std::exception& x) {
    fail(id, e.epoch, Code::kOom, std::string("open: ") + x.what());
    return;
  }
  if (!resume) return;
  // Stage 0 named the points it can resume from: resume from the largest this stage holds and answer it.
  uint32_t at = 0;
  if (reuse_) {
    try {
      reuse_->begin();
      for (uint32_t p : have) {
        if (reuse_->restore(id, tokens, p)) {
          at = p;
          break;
        }
      }
      prompt_of_[id] = std::move(tokens);
    } catch (const std::bad_alloc& x) {
      fail(id, e.epoch, Code::kOom, std::string("open: restore: ") + x.what());
      return;
    } catch (const std::exception& x) {
      fail(id, e.epoch, Code::kProtocol, std::string("open: restore: ") + x.what());
      return;
    }
  }
  Header ack;
  ack.kind = Kind::Ack;
  ack.session = id;
  ack.step = at;
  if (link_.send(e.epoch, ack, {}, Ms(30000)) != Code::kNone) {
    forget(id);
    epoch_of_.erase(id);
  }
}

void StageServer::run() {
  Event e;
  std::vector<uint8_t> rows;
  while (!stop_) {
    if (!link_.next(&e, Ms(100))) continue;
    if (e.type == Event::Type::kDown) {
      for (auto it = epoch_of_.begin(); it != epoch_of_.end();) {
        if (it->second != e.epoch) {
          ++it;
          continue;
        }
        forget(it->first);
        draft_of_.erase(it->first);
        it = epoch_of_.erase(it);
      }
      continue;
    }
    if (e.type != Event::Type::kMessage) continue;
    const Header& in = e.msg.h;
    const uint32_t id = in.session;
    if (in.kind == Kind::Open) {
      // No exception leaves an OPEN's handling: whatever admit() throws past its own handlers (a failed allocation
      // in a refusal's message or the ACK's queueing) ends that OPEN with ERROR, and the server goes on.
      try {
        admit(e);
      } catch (const std::bad_alloc&) {
        fail(id, e.epoch, Code::kOom, "open: out of memory");
      } catch (const std::exception&) {
        fail(id, e.epoch, Code::kProtocol, "open: failed");
      }
      continue;
    }
    auto it = epoch_of_.find(id);
    if (it == epoch_of_.end() || it->second != e.epoch) continue;  // a conversation that already ended
    if (in.kind == Kind::Cancel || in.kind == Kind::Close) {
      forget(id);
      epoch_of_.erase(it);
      draft_of_.erase(id);
      continue;
    }
    if (in.kind != Kind::Rows) continue;
    auto dit = draft_of_.find(id);
    DraftState plain;  // a conversation without drafts: k = 0, nothing allocated
    DraftState& ds = dit == draft_of_.end() ? plain : dit->second;
    // After a drafted batch the next one may start inside it (the link's check holds it to the batch): the rows past
    // that start were rejected drafts.
    if (ds.k > 0 && in.step < stage_.position(id)) {
      try {
        stage_.rewind(id, in.step);
      } catch (const std::exception& x) {
        fail(id, e.epoch, Code::kProtocol, std::string("rewind: ") + x.what());
        continue;
      }
    }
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
      uint32_t kept = 0;
      std::vector<uint32_t> drafts;
      std::vector<Pick> picks = head_answer(stage_, id, ds, in.step, in.rows, (in.flags & flag::kFinal) != 0,
                                            (in.flags & flag::kDraft) != 0, &kept, &drafts);
      if (in.flags & flag::kFinal) {
        out.kind = Kind::Token;
        for (uint32_t d : drafts) picks.push_back(Pick{d, 0.f, 0});
        out.rows = uint32_t(picks.size());
        out.flags = ds.k > 0 ? flag::kDraft : 0;
        payload = encode_picks(picks);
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
    if (link_.send(e.epoch, out, std::move(payload), Ms(30000)) != Code::kNone) {
      forget(id);
      epoch_of_.erase(id);
      draft_of_.erase(id);
    }
  }
}

}  // namespace ragon::advisor
