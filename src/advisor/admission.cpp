#include "advisor/admission.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>

namespace ragon::advisor {

using link::Code;
using link::Header;
namespace flag = link::flag;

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
  // whitespace. The numbers are read as unsigned integers (their ranges are admit_resume_open's); the arrays are counted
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
  // An unsigned JSON integer below 2^64: 0, or digits without a leading zero; a sign, a fraction or an exponent fails.
  bool uint(uint64_t* v) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    size_t digits = 0;
    for (*v = 0; digit(); ++i_, ++digits) {
      const uint64_t d = uint64_t(p_[i_] - '0');
      if (*v > (kMax - d) / 10) return false;
      *v = *v * 10 + d;
    }
    if (digits == 0 || (digits > 1 && p_[i_ - digits] == '0')) return false;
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

// The ids of an array admit_resume_open() read (`at`: its '['), in order. The array holds only digits, commas and JSON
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
template <class V = Verdict>
V refused(Code code, const char* format, ...) {
  V v;
  v.code = code;
  va_list args;
  va_start(args, format);
  std::vsnprintf(v.why, sizeof v.why, format, args);
  va_end(args);
  return v;
}

using ull = unsigned long long;

// Pass 4 of an OPEN: `v`, admitted by passes 1 to 3, takes a free place or is refused.
OpenVerdict placed(const OpenVerdict& v, const OpenLimits& lim) {
  if (lim.open < lim.max_open) return v;
  return refused<OpenVerdict>(Code::kOom, "open: %zu conversations are open on this connection, the most it holds",
                              lim.open);
}

}  // namespace

OpenVerdict admit_fresh_open(const Header& h, const std::vector<uint8_t>& p, const OpenLimits& lim) {
  constexpr auto no = refused<OpenVerdict>;
  // Pass 1: protocol.
  if (h.flags != 0 || h.rows != 0) {
    return no(Code::kProtocol, "open: an OPEN with flags %u and %u rows: neither belongs to it", h.flags, h.rows);
  }
  OpenHeader r(p);
  size_t end = p.size();
  bool ok = p.empty();  // an OPEN without a header: no drafts, a prompt of unknown length
  if (!ok && r.read(&end)) {
    ok = !r.k.present || r.k.v == 0
             ? r.only_whitespace_left()
             : r.n.present && r.c.present && r.c.v > 0 && r.k.v <= 64 && end < p.size() && p[end] == '\n' &&
                   p.size() - end - 1 == r.n.v * 4;
  }
  if (!ok) return no(Code::kProtocol, "open: an unreadable payload");
  if (h.step != 0) {
    return no(Code::kProtocol, "open: an OPEN without RESUME at step %llu: a new conversation starts at 0", ull(h.step));
  }
  if (r.n.present && r.n.v == 0) return no(Code::kProtocol, "open: a prompt of 0 tokens");
  const uint64_t k = r.k.present ? r.k.v : 0;
  if (k > 0) {
    for (uint64_t i = 0; i < r.n.v; ++i) {
      uint32_t id = 0;
      std::memcpy(&id, p.data() + end + 1 + i * 4, 4);
      if (id >= lim.vocab) {
        return no(Code::kProtocol, "open: prompt id %u at %llu, outside the vocabulary of %u", id, ull(i), lim.vocab);
      }
    }
  }
  // Pass 2: context_limit.
  const uint64_t context = k > 0 ? std::min(lim.context, r.c.v) : lim.context;
  if (r.n.present && r.n.v > context) {
    return no(Code::kContextLimit,
              "open: a prompt of %llu tokens, above the context of %llu (this stage's %llu, the driver's %llu)",
              ull(r.n.v), ull(context), ull(lim.context), ull(k > 0 ? r.c.v : lim.context));
  }
  // Pass 3: unsupported.
  if (k > lim.max_draft) {
    return lim.stride != 0
               ? no(Code::kUnsupported,
                    "open: %llu drafts a step on a stage with context reuse: refused (no draft layer)", ull(k))
               : no(Code::kUnsupported, "open: %llu drafts a step, above the %u this stage drafts", ull(k),
                    lim.max_draft);
  }
  OpenVerdict v;
  v.k = uint32_t(k);
  v.context = k > 0 ? r.c.v : 0;
  v.prompt = r.n.present ? r.n.v : 0;
  v.ids_at = k > 0 ? end + 1 : p.size();
  return placed(v, lim);
}

OpenVerdict admit_resume_open(const Header& h, const std::vector<uint8_t>& p, const OpenLimits& lim) {
  constexpr auto no = refused<OpenVerdict>;
  // Pass 1: protocol.
  if (h.flags != flag::kResume || h.rows != 0) {
    return no(Code::kProtocol, "open: a RESUME OPEN with flags %u and %u rows: RESUME alone belongs to it", h.flags,
              h.rows);
  }
  switch (OpenHeader(p).draft_key()) {
    case DraftKey::kNamed:
      return no(Code::kProtocol, "open: a RESUME OPEN with drafts: speculation does not resume a prefix");
    case DraftKey::kUnread:
      return no(Code::kProtocol,
                "open: a RESUME OPEN whose JSON object does not read to its end: drafts cannot be ruled out");
    case DraftKey::kAbsent:
      break;
  }
  OpenHeader::Offer o;
  if (!OpenHeader(p).offer(&o)) {
    return no(Code::kProtocol,
              "open: a RESUME OPEN that is not exactly {prompt_tokens, reuse: {stride, have, tokens}}, each once, "
              "unsigned integers");
  }
  if (o.n == 0) return no(Code::kProtocol, "open: a RESUME OPEN of 0 prompt tokens");
  if (o.stride == 0 || o.stride > std::numeric_limits<uint32_t>::max() || (lim.stride != 0 && o.stride != lim.stride)) {
    return no(Code::kProtocol, "open: reuse stride %llu against this stage's %u", ull(o.stride), lim.stride);
  }
  if (o.tokens != o.n) {
    return no(Code::kProtocol, "open: reuse.tokens holds %llu ids, not the %llu of prompt_tokens", ull(o.tokens),
              ull(o.n));
  }
  if (o.have > o.n / o.stride) {
    return no(Code::kProtocol, "open: reuse.have names %llu points, above the %llu a prompt of %llu holds", ull(o.have),
              ull(o.n / o.stride), ull(o.n));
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
    return no(Code::kProtocol, "open: reuse point %llu: not a grid point below %llu, largest first", ull(bad), ull(o.n));
  }
  if (h.step != largest) {
    return no(Code::kProtocol, "open: OPEN step %llu is not the largest point named (%llu)", ull(h.step), ull(largest));
  }
  // Pass 2: context_limit.
  if (o.n > lim.context) {
    return no(Code::kContextLimit, "open: a prompt of %llu tokens, above the context of %llu", ull(o.n),
              ull(lim.context));
  }
  // Pass 3: unsupported. An offer asks for no drafts.
  if (lim.relays && o.have > 0) {
    return no(Code::kUnsupported, "open: %llu reuse points on an intermediate stage: a chain opens at position zero",
              ull(o.have));
  }
  OpenVerdict v;
  v.resume = true;
  v.prompt = o.n;
  v.stride = uint32_t(o.stride);
  v.tokens_at = o.tokens_at;
  v.have_at = o.have_at;
  v.have = o.have;
  return placed(v, lim);
}

OpenVerdict check_open(const Header& h, const std::vector<uint8_t>& p, const OpenLimits& lim) {
  return h.flags & flag::kResume ? admit_resume_open(h, p, lim) : admit_fresh_open(h, p, lim);
}

RowsVerdict admit_rows(const Header& h, const std::vector<uint8_t>& p, const SessionState& s, const RowsLimits& lim) {
  constexpr auto no = refused<RowsVerdict>;
  RowsVerdict v;
  v.final = (h.flags & flag::kFinal) != 0;
  v.drafted = (h.flags & flag::kDraft) != 0;
  // Pass 1: protocol.
  if (h.flags & ~(flag::kFinal | flag::kDraft)) return no(Code::kProtocol, "rows: flags %u do not belong to ROWS", h.flags);
  if (h.rows == 0 || p.size() != uint64_t(h.rows) * lim.row_bytes) {
    return no(Code::kProtocol, "rows: %u rows in %zu bytes", h.rows, p.size());
  }
  if (h.step != s.position) {
    return no(Code::kProtocol, "rows at %llu, the conversation is at %llu", ull(h.step), ull(s.position));
  }
  if (s.decode) {
    if (!v.final || v.drafted != (s.k > 0)) {
      return no(Code::kProtocol, "rows: a decode step with flags %u in a conversation of %u drafts a step", h.flags, s.k);
    }
    if (h.rows != uint64_t(s.drafts) + 1) {
      return no(Code::kProtocol, "rows: a decode step of %u rows, not one and the %u drafts offered", h.rows, s.drafts);
    }
  } else {
    if (v.drafted) return no(Code::kProtocol, "rows: a drafted batch before the prompt's end");
    // position < prompt here: the chunk that reaches the prompt's end is FINAL and starts decoding.
    const uint64_t left = s.prompt - s.position;
    if (s.prompt != 0 && (h.rows > left || v.final != (h.rows == left))) {
      return no(Code::kProtocol, "rows [%llu, +%u)%s: the prompt ends at %llu, and FINAL with it", ull(h.step), h.rows,
                v.final ? " FINAL" : "", ull(s.prompt));
    }
    // A chunk above max_rows is off the grid by its size alone: pass 3 names that.
    if (s.grid && (h.step % lim.max_rows != 0 || (h.rows < lim.max_rows && h.rows != left))) {
      return no(Code::kProtocol, "rows [%llu, +%u) off this stage's chunk grid of %u: reuse needs one chunk on both stages",
                ull(h.step), h.rows, lim.max_rows);
    }
  }
  // Pass 2: context_limit.
  if (s.position > s.context || h.rows > s.context - s.position) {
    return no(Code::kContextLimit, "rows [%llu, +%u) past the context of %llu", ull(h.step), h.rows, ull(s.context));
  }
  // Pass 3: unsupported.
  if (h.rows > lim.max_rows) {
    return no(Code::kUnsupported, "%u rows, above the chunk of %u", h.rows, lim.max_rows);
  }
  return v;
}

Verdict admit_terminal(const Header& h, const std::vector<uint8_t>& p) {
  if (h.flags == 0 && h.step == 0 && h.rows == 0 && p.empty()) return {};
  return refused(Code::kProtocol, "%s with flags %u, step %llu, %u rows and %zu bytes: all are zero", link::kind_name(h.kind),
                 h.flags, ull(h.step), h.rows, p.size());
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

}  // namespace ragon::advisor
