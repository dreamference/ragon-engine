#include "advisor/pair.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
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
  std::memcpy(p.data() + at, prompt.data(), prompt.size() * 4);
  return p;
}

namespace {

// Whether a RESUME OPEN's leading object names "draft" at its top level (OpenHeader::draft_key).
enum class DraftKey { kAbsent, kNamed, kUnread };

// OPEN's JSON object, read in place by JSON's grammar: the three draft fields at the top level, every other value
// skipped; or the reuse offer, exactly. Nesting deeper than 32 is refused: an OPEN header never nests, and the
// recursion stays bounded. Nothing is allocated (keys are compared in a fixed buffer), so a request is read before
// admission at no cost in memory.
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
  // The reuse offer: the object and its "reuse" member each with exactly their members, once each, then only JSON
  // whitespace. The numbers are read as unsigned integers (their ranges are check_open's); the arrays are counted
  // and their ids checked to fit 32 bits as they are read, so nothing of an array is kept.
  struct Offer {
    uint64_t n = 0, stride = 0, tokens = 0, have = 0;
    size_t tokens_at = 0, have_at = 0;  // each array's '['
  };
  bool offer(Offer* o) {
    ws();
    if (!eat('{')) return false;
    bool n_seen = false, reuse_seen = false;
    do {
      ws();
      Key key;
      if (!string(&key)) return false;
      ws();
      if (!eat(':')) return false;
      ws();
      if (key.is("prompt_tokens") && !n_seen) {
        if (!uint(&o->n)) return false;
        n_seen = true;
      } else if (key.is("reuse") && !reuse_seen) {
        if (!reuse(o)) return false;
        reuse_seen = true;
      } else {
        return false;  // another member, or one given twice
      }
      ws();
    } while (eat(','));
    if (!eat('}') || !n_seen || !reuse_seen) return false;
    ws();
    return !more();
  }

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
  bool reuse(Offer* o) {
    if (!eat('{')) return false;
    bool stride_seen = false, have_seen = false, tokens_seen = false;
    do {
      ws();
      Key key;
      if (!string(&key)) return false;
      ws();
      if (!eat(':')) return false;
      ws();
      if (key.is("stride") && !stride_seen) {
        if (!uint(&o->stride)) return false;
        stride_seen = true;
      } else if (key.is("have") && !have_seen) {
        o->have_at = i_;
        if (!ids(&o->have)) return false;
        have_seen = true;
      } else if (key.is("tokens") && !tokens_seen) {
        o->tokens_at = i_;
        if (!ids(&o->tokens)) return false;
        tokens_seen = true;
      } else {
        return false;
      }
      ws();
    } while (eat(','));
    return eat('}') && stride_seen && have_seen && tokens_seen;
  }
  // An array of ids of 32 bits; *count gets its length.
  bool ids(uint64_t* count) {
    *count = 0;
    if (!eat('[')) return false;
    ws();
    if (eat(']')) return true;
    do {
      ws();
      uint64_t v = 0;
      if (!uint(&v) || v > std::numeric_limits<uint32_t>::max()) return false;
      ++*count;
      ws();
    } while (eat(','));
    return eat(']');
  }
  // An unsigned JSON integer: 0, or 1 to 19 digits without a leading zero (below 2^64); a sign, a fraction or an
  // exponent fails.
  bool uint(uint64_t* v) {
    size_t digits = 0;
    for (*v = 0; digit() && digits < 19; ++i_, ++digits) *v = *v * 10 + uint64_t(p_[i_] - '0');
    if (digits == 0 || digit() || (digits > 1 && p_[i_ - digits] == '0')) return false;
    return !(more() && (p_[i_] == '.' || p_[i_] == 'e' || p_[i_] == 'E'));
  }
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

namespace {

// The ids of an array check_open() read (`at`: its '['), in order. The array holds only digits, commas and JSON
// whitespace, so a byte that is not a digit ends a number.
template <class F>
void each_id(const std::vector<uint8_t>& p, size_t at, F f) {
  uint64_t v = 0;
  bool in = false;
  for (size_t i = at + 1; p[i] != ']'; ++i) {
    if (p[i] >= '0' && p[i] <= '9') {
      v = v * 10 + uint64_t(p[i] - '0');
      in = true;
    } else if (in) {
      f(uint32_t(v));
      v = 0;
      in = false;
    }
  }
  if (in) f(uint32_t(v));
}

// A refusal: the code and the reason, formatted into the verdict's own buffer (no allocation).
OpenVerdict refused(Code code, const char* format, ...) {
  OpenVerdict v;
  v.code = code;
  va_list args;
  va_start(args, format);
  std::vsnprintf(v.why, sizeof v.why, format, args);
  va_end(args);
  return v;
}

using ull = unsigned long long;

}  // namespace

OpenVerdict check_open(const Header& h, const std::vector<uint8_t>& p, const OpenLimits& lim) {
  OpenVerdict v;
  if (h.flags & flag::kResume) {
    switch (OpenHeader(p).draft_key()) {
      case DraftKey::kNamed:
        return refused(Code::kProtocol, "open: a RESUME OPEN with drafts: speculation does not resume a prefix");
      case DraftKey::kUnread:
        return refused(Code::kProtocol,
                       "open: a RESUME OPEN whose JSON object does not read to its end: drafts cannot be ruled out");
      case DraftKey::kAbsent:
        break;
    }
    OpenHeader::Offer o;
    if (!OpenHeader(p).offer(&o)) {
      return refused(Code::kProtocol,
                     "open: a RESUME OPEN that is not exactly {prompt_tokens, reuse: {stride, have, tokens}}, each "
                     "once, unsigned integers");
    }
    if (o.n == 0) return refused(Code::kProtocol, "open: a RESUME OPEN of 0 prompt tokens");
    if (o.n > lim.context) {
      return refused(Code::kContextLimit, "open: a prompt of %llu tokens, above the context of %llu", ull(o.n),
                     ull(lim.context));
    }
    if (o.stride == 0 || (lim.stride != 0 && o.stride != lim.stride)) {
      return refused(Code::kProtocol, "open: reuse stride %llu against this stage's %u", ull(o.stride), lim.stride);
    }
    if (o.tokens != o.n) {
      return refused(Code::kProtocol, "open: reuse.tokens holds %llu ids, not the %llu of prompt_tokens",
                     ull(o.tokens), ull(o.n));
    }
    if (o.have > o.n / o.stride) {
      return refused(Code::kProtocol, "open: reuse.have names %llu points, above the %llu a prompt of %llu holds",
                     ull(o.have), ull(o.n / o.stride), ull(o.n));
    }
    uint64_t largest = 0, prev = 0, bad = 0;
    bool first = true, ok = true;
    each_id(p, o.have_at, [&](uint32_t at) {
      if (ok && (at == 0 || at % o.stride != 0 || at >= o.n || (!first && at >= prev))) ok = false, bad = at;
      if (first) largest = at;
      first = false;
      prev = at;
    });
    if (!ok) {
      return refused(Code::kProtocol, "open: reuse point %llu: not a grid point below %llu, largest first", ull(bad),
                     ull(o.n));
    }
    if (h.step != largest) {
      return refused(Code::kProtocol, "open: OPEN step %llu is not the largest point named (%llu)", ull(h.step),
                     ull(largest));
    }
    v.resume = true;
    v.prompt = o.n;
    v.stride = uint32_t(o.stride);
    v.tokens_at = o.tokens_at;
    v.have_at = o.have_at;
    v.have = o.have;
  } else {
    OpenHeader r(p);
    size_t end = p.size();
    bool ok = p.empty();  // an OPEN without a header: no drafts
    if (!ok && r.read(&end)) {
      ok = !r.k.present || r.k.v == 0
               ? r.only_whitespace_left()
               : r.n.present && r.c.present && r.c.v > 0 && r.k.v <= 64 && end < p.size() && p[end] == '\n' &&
                     p.size() - end - 1 == r.n.v * 4;
    }
    if (!ok) return refused(Code::kProtocol, "open: an unreadable payload");
    if (h.step != 0) {
      return refused(Code::kProtocol, "open: an OPEN without RESUME at step %llu: a new conversation starts at 0",
                     ull(h.step));
    }
    const uint64_t k = r.k.present ? r.k.v : 0;
    if (k > lim.max_draft) {
      return lim.stride != 0
                 ? refused(Code::kUnsupported,
                           "open: %llu drafts a step on a stage with context reuse: refused (no draft layer)", ull(k))
                 : refused(Code::kUnsupported, "open: %llu drafts a step, above the %u this stage drafts", ull(k),
                           lim.max_draft);
    }
    if (r.n.present) {
      const uint64_t context = k > 0 ? std::min(lim.context, r.c.v) : lim.context;
      if (r.n.v == 0) return refused(Code::kProtocol, "open: a prompt of 0 tokens");
      if (r.n.v > context) {
        return refused(Code::kContextLimit,
                       "open: a prompt of %llu tokens, above the context of %llu (this stage's %llu, the driver's %llu)",
                       ull(r.n.v), ull(context), ull(lim.context), ull(k > 0 ? r.c.v : lim.context));
      }
    }
    v.k = uint32_t(k);
    v.context = k > 0 ? r.c.v : 0;
    v.prompt = r.n.present ? r.n.v : 0;
    v.ids_at = k > 0 ? end + 1 : p.size();
  }
  if (lim.open >= lim.max_open) {
    return refused(Code::kOom, "open: %zu conversations are open on this connection, the most it holds", lim.open);
  }
  return v;
}

void copy_prompt(const std::vector<uint8_t>& payload, const OpenVerdict& v, std::vector<uint32_t>* ids) {
  ids->resize(v.k > 0 ? v.prompt : 0);
  if (!ids->empty()) std::memcpy(ids->data(), payload.data() + v.ids_at, ids->size() * 4);
}

void copy_offer(const std::vector<uint8_t>& payload, const OpenVerdict& v, std::vector<uint32_t>* tokens,
                std::vector<uint32_t>* have) {
  tokens->clear();
  have->clear();
  if (!v.resume) return;
  tokens->reserve(v.prompt);
  have->reserve(v.have);
  each_id(payload, v.tokens_at, [&](uint32_t id) { tokens->push_back(id); });
  each_id(payload, v.have_at, [&](uint32_t at) { have->push_back(at); });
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

Answer Driver::generate(const std::vector<uint32_t>& prompt, const GenerateConfig& g) {
  if (prompt.empty() || g.max_new == 0) throw std::invalid_argument("a prompt and at least one new token");
  if (g.draft && !g.forced.empty()) throw std::invalid_argument("forced tokens run without drafts");
  if (g.draft > 64) throw std::invalid_argument("at most 64 drafts a step");
  // A resumed conversation's draft layer never read the reused prefix (the store holds the target layers' cache and
  // state only), so its drafts would come from a cache that is not the prompt's: speculation and reuse are one or the
  // other until the store keeps the draft layer too.
  if (g.draft && reuse_) throw std::invalid_argument("drafts with context reuse: refused (no draft-layer cache stored)");
  std::lock_guard running(model_mu_);
  Answer a;
  uint32_t session = link_ ? 0 : next_session_++;  // with a link: its OPEN's number, 0 until that is queued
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
    if (session == 0) return a;  // no OPEN went out: nothing is open on either stage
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
  if (reuse && stage.max_draft() > 0) {
    throw std::invalid_argument("a stage with context reuse loads no draft layer: the store holds no draft-layer cache");
  }
  link_.attach(*this);
}

StageServer::~StageServer() {
  link_.detach(*this);
  release_epoch(0);
}

void StageServer::release_epoch(uint32_t epoch) {
  std::lock_guard quiesce(model_mu_);
  for (auto it = epoch_of_.begin(); it != epoch_of_.end();) {
    if (epoch && it->second != epoch) {
      ++it;
      continue;
    }
    forget(it->first);
    draft_of_.erase(it->first);
    it = epoch_of_.erase(it);
  }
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
  epoch_of_.erase(session);
  draft_of_.erase(session);
}

void StageServer::forget(uint32_t session) {
  stage_.close(session);
  if (reuse_) prompt_of_.erase(session);
}

// One OPEN: refused by check_open(), or admitted (and, flagged, answered by ACK at the point it resumes from).
void StageServer::admit(const Event& e) {
  const uint32_t id = e.msg.h.session;
  forget(id);  // a conversation of an earlier connection under the same number
  epoch_of_.erase(id);
  draft_of_.erase(id);
  OpenLimits lim;
  lim.context = stage_.max_context();
  lim.max_draft = stage_.max_draft();
  lim.stride = reuse_ ? reuse_->stride() : 0;
  lim.open = size_t(std::count_if(epoch_of_.begin(), epoch_of_.end(),
                                  [&](const auto& kv) { return kv.second == e.epoch; }));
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
    DraftState ds;
    ds.k = v.k;
    ds.context = v.context;
    copy_prompt(e.msg.payload, v, &ds.prompt);
    std::vector<uint32_t> tokens, have;
    if (reuse_) copy_offer(e.msg.payload, v, &tokens, &have);
    stage_.open(id);
    epoch_of_[id] = e.epoch;
    if (ds.k > 0) draft_of_[id] = std::move(ds);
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
      prompt_of_[id] = std::move(tokens);
    }
    Header ack;
    ack.kind = Kind::Ack;
    ack.session = id;
    ack.step = at;
    const Code sent = link_.send(e.epoch, ack, {}, Ms(30000));
    if (sent == Code::kOom) throw std::bad_alloc();
    if (sent != Code::kNone) {  // the connection is gone: nobody to answer
      forget(id);
      epoch_of_.erase(id);
    }
  } catch (const std::bad_alloc& x) {
    fail(id, e.epoch, Code::kOom, std::string("open: ") + x.what());
  } catch (const std::exception& x) {
    fail(id, e.epoch, opened ? Code::kProtocol : Code::kOom, std::string(opened ? "open: restore: " : "open: ") + x.what());
  }
}

// One message of a conversation: an OPEN (admit()), its end (CANCEL, CLOSE) or a run of rows.
void StageServer::handle(const Event& e) {
  const Header& in = e.msg.h;
  const uint32_t id = in.session;
  if (in.kind == Kind::Open) {
    admit(e);
    return;
  }
  auto it = epoch_of_.find(id);
  if (it == epoch_of_.end() || it->second != e.epoch) return;  // a conversation that already ended
  if (in.kind == Kind::Cancel || in.kind == Kind::Close) {
    forget(id);
    epoch_of_.erase(it);
    draft_of_.erase(id);
    return;
  }
  if (in.kind != Kind::Rows) return;
  auto dit = draft_of_.find(id);
  DraftState plain;  // a conversation without drafts: k = 0, nothing allocated
  DraftState& ds = dit == draft_of_.end() ? plain : dit->second;
  const bool final = (in.flags & flag::kFinal) != 0, drafted = (in.flags & flag::kDraft) != 0;
  // A batch the head cannot answer is refused before it runs (the conversation's state stays as it was).
  if (const char* why = batch_fault(ds, in.step, in.rows, final, drafted)) {
    fail(id, e.epoch, Code::kProtocol, why);
    return;
  }
  // After a drafted batch the next one starts at the committed position, inside it when drafts were rejected: the rows
  // past that start are dropped. The link judges no position between chunks, so any other start is refused here.
  if (ds.k > 0 && in.step != ds.next) {
    fail(id, e.epoch, Code::kProtocol,
         "rows at " + std::to_string(in.step) + ", the conversation continues at " + std::to_string(ds.next));
    return;
  }
  if (ds.k > 0 && in.step < stage_.position(id)) {
    try {
      stage_.rewind(id, in.step);
    } catch (const std::exception& x) {
      fail(id, e.epoch, Code::kProtocol, std::string("rewind: ") + x.what());
      return;
    }
  }
  if (in.step != stage_.position(id)) {
    fail(id, e.epoch, Code::kProtocol,
         "rows at " + std::to_string(in.step) + ", the conversation is at " + std::to_string(stage_.position(id)));
    return;
  }
  if (in.rows > stage_.max_rows()) {
    fail(id, e.epoch, Code::kUnsupported, std::to_string(in.rows) + " rows, above the chunk of " +
                                              std::to_string(stage_.max_rows()));
    return;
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
      return;
    }
    // A reused prompt's prefill ends at the offered length: rows past it are positions the checked offer never
    // declared (after_run stores nothing past it, so they would run unchecked); the driver sends the exact remainder.
    if (p != prompt_of_.end() && in.step < p->second.size() && in.step + in.rows > p->second.size()) {
      fail(id, e.epoch, Code::kProtocol,
           "rows [" + std::to_string(in.step) + ", " + std::to_string(in.step + in.rows) + ") past the offered " +
               std::to_string(p->second.size()) + " tokens");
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
    std::vector<Pick> picks = head_answer(stage_, id, ds, in.step, in.rows, final, drafted, &kept, &drafts);
    ds.next = drafted ? in.step + kept + 1 : in.step + in.rows;
    if (final) {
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
    return;
  } catch (const std::bad_alloc& x) {
    fail(id, e.epoch, Code::kOom, x.what());
    return;
  } catch (const std::exception& x) {
    fail(id, e.epoch, Code::kProtocol, std::string("run: ") + x.what());
    return;
  }
  rows_done_ += in.rows;
  if (link_.send(e.epoch, out, std::move(payload), Ms(30000)) != Code::kNone) {
    forget(id);
    epoch_of_.erase(id);
    draft_of_.erase(id);
  }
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
