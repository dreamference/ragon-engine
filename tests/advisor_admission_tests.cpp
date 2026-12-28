// Stage 1's admission (src/advisor/admission.hpp) against an independent oracle: the oracle reads a payload with
// nlohmann's parser into a tree that keeps repeated members, finds the header's end by itself, and gives the exact
// code and fields the rules call for. No verdict may allocate.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "advisor/admission.hpp"

using namespace ragon::advisor;
using ragon::link::Code;
using ragon::link::code_name;
using ragon::link::Header;
using ragon::link::Kind;
namespace flag = ragon::link::flag;

static uint64_t g_allocs = 0;
void* operator new(std::size_t n) {
  ++g_allocs;
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using Bytes = std::vector<uint8_t>;
using Ids = std::vector<uint64_t>;

int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  failures += !ok;
}

// ---- The oracle ------------------------------------------------------------------------------------------------

struct Node {
  enum Type { kOther, kUint, kArray, kObject } type = kOther;
  uint64_t v = 0;
  std::vector<std::pair<std::string, Node>> members;  // kArray: nameless
  std::vector<const Node*> named(const std::string& name) const {
    std::vector<const Node*> out;
    for (const auto& m : members) if (m.first == name) out.push_back(&m.second);
    return out;
  }
};

struct Tree : nlohmann::json_sax<nlohmann::json> {
  Node root;
  size_t overflow_end = 0;
  std::string overflow_token;
  std::vector<Node*> at;
  std::string name;
  size_t around = 0;  // the most containers around any value
  bool put(Node n) {
    around = std::max(around, at.size());
    if (at.empty()) root = std::move(n);
    else at.back()->members.emplace_back(std::move(name), std::move(n));
    name.clear();
    return true;
  }
  bool enter(Node::Type t) {
    Node n;
    n.type = t;
    Node* parent = at.empty() ? nullptr : at.back();
    put(std::move(n));
    at.push_back(parent ? &parent->members.back().second : &root);
    return true;
  }
  bool leave() { return at.pop_back(), true; }
  bool null() override { return put({}); }
  bool boolean(bool) override { return put({}); }
  bool number_integer(number_integer_t) override { return put({}); }
  bool number_unsigned(number_unsigned_t v) override {
    Node n;
    n.type = Node::kUint;
    n.v = v;
    return put(std::move(n));
  }
  bool number_float(number_float_t, const string_t&) override { return put({}); }
  bool string(string_t&) override { return put({}); }
  bool binary(binary_t&) override { return false; }
  bool start_object(std::size_t) override { return enter(Node::kObject); }
  bool key(string_t& k) override { return name = k, true; }
  bool end_object() override { return leave(); }
  bool start_array(std::size_t) override { return enter(Node::kArray); }
  bool end_array() override { return leave(); }
  bool parse_error(std::size_t end, const std::string& token, const nlohmann::detail::exception& e) override {
    if (e.id == 406) {  // nlohmann recognized a JSON number but could not represent it
      overflow_end = end;
      overflow_token = token;
    }
    return false;
  }
};

// One JSON object and nothing else. nlohmann takes a NUL for the text's end and skips a byte order mark: neither is JSON.
bool parse_object(const std::string& text, Tree* t) {
  if (text.find('\0') != std::string::npos || text.rfind("\xef\xbb\xbf", 0) == 0) return false;
  std::string input = text;
  while (!nlohmann::json::sax_parse(input, t)) {
    // All non-uint values become kOther in the oracle. Substitute only the exact numeric token the
    // parser marked out of range, then let it check the rest of the document (including its syntax).
    const auto end = t->overflow_end, len = t->overflow_token.size();
    if (!len || end < len || end > input.size() || input.compare(end - len, len, t->overflow_token) != 0) return false;
    input.replace(end - len, len, "null");
    *t = Tree{};
  }
  return t->root.type == Node::kObject && t->around <= 32;
}

struct Expected {
  Code code = Code::kProtocol;
  uint64_t k = 0, context = 0, prompt = 0, stride = 0;
  Ids ids, have;
};

Expected oracle_fresh(const Header& h, const Bytes& p, const OpenLimits& lim) {
  Expected x;
  if (h.flags || h.rows || h.step) return x;
  uint64_t n = 0, k = 0, c = 0;
  bool named = false;
  if (!p.empty()) {
    // The object is the shortest prefix that is one: no proper prefix of an object's text is an object.
    const std::string all(p.begin(), p.end());
    Tree t;
    size_t end = 0;
    for (size_t i = all.find('}'); i != std::string::npos && end == 0; i = all.find('}', i + 1)) {
      Tree candidate;
      if (parse_object(all.substr(0, i + 1), &candidate)) t = std::move(candidate), end = i + 1;
    }
    if (end == 0) return x;
    for (auto [field, out] : {std::pair{"prompt_tokens", &n}, std::pair{"draft", &k}, std::pair{"context", &c}}) {
      const auto found = t.root.named(field);
      if (found.empty()) continue;
      if (found.size() > 1 || found[0]->type != Node::kUint || found[0]->v > 999999999) return x;
      *out = found[0]->v;
      if (out == &n) named = true;
    }
    if (named && n == 0) return x;
    const std::string tail = all.substr(end);
    if (k == 0) {
      if (tail.find_first_not_of(" \t\r\n") != std::string::npos) return x;
    } else {
      if (k > 64 || !named || c == 0 || tail.size() != 1 + 4 * n || tail[0] != '\n') return x;
      for (size_t i = 1; i < tail.size(); i += 4) {
        uint64_t id = 0;
        for (size_t b = 4; b-- > 0;) id = id * 256 + uint8_t(tail[i + b]);
        if (id >= lim.vocab) return x;
        x.ids.push_back(id);
      }
    }
  }
  x.k = k, x.context = k ? c : 0, x.prompt = n;
  if (n > lim.context || (k && n > c)) x.code = Code::kContextLimit;
  else if (k > lim.max_draft) x.code = Code::kUnsupported;
  else x.code = lim.open < lim.max_open ? Code::kNone : Code::kOom;
  return x;
}

bool u32s(const Node& a, Ids* out) {
  if (a.type != Node::kArray) return false;
  for (const auto& m : a.members) {
    if (m.second.type != Node::kUint || m.second.v > UINT32_MAX) return false;
    out->push_back(m.second.v);
  }
  return true;
}

Expected oracle_resume(const Header& h, const Bytes& p, const OpenLimits& lim) {
  Expected x;
  Tree t;
  if (h.flags != flag::kResume || h.rows || !parse_object(std::string(p.begin(), p.end()), &t)) return x;
  const auto n = t.root.named("prompt_tokens"), r = t.root.named("reuse"), k = t.root.named("draft"), c = t.root.named("context");
  const bool drafts = k.size() == 1 && c.size() == 1;
  if (t.root.members.size() != (drafts ? 4u : 2u) || n.size() != 1 || r.size() != 1 || n[0]->type != Node::kUint ||
      r[0]->type != Node::kObject || r[0]->members.size() != 3) {
    return x;
  }
  const auto s = r[0]->named("stride"), have = r[0]->named("have"), tokens = r[0]->named("tokens");
  if (s.size() != 1 || have.size() != 1 || tokens.size() != 1 || s[0]->type != Node::kUint) return x;
  if (!u32s(*have[0], &x.have) || !u32s(*tokens[0], &x.ids)) return x;
  x.prompt = n[0]->v, x.stride = s[0]->v;
  if (x.prompt == 0 || x.ids.size() != x.prompt || x.stride == 0 || x.stride > UINT32_MAX) return x;
  if (lim.stride && x.stride != lim.stride) return x;
  uint64_t above = x.prompt;  // strictly descending multiples below N: never more than N / S of them
  for (uint64_t at : x.have) {
    if (at == 0 || at >= above || at % x.stride) return x;
    above = at;
  }
  if (h.step != (x.have.empty() ? 0 : x.have[0])) return x;
  if (drafts) {
    if (k[0]->type != Node::kUint || c[0]->type != Node::kUint) return x;
    x.k = k[0]->v, x.context = c[0]->v;
    if (x.k < 1 || x.k > 64 || x.context < 1) return x;
    if (std::any_of(x.ids.begin(), x.ids.end(), [&](uint64_t id) { return id >= lim.vocab; })) return x;
  }
  if (x.prompt > lim.context || (drafts && x.prompt > x.context)) x.code = Code::kContextLimit;
  else if (x.k > lim.max_draft) x.code = Code::kUnsupported;
  else if (lim.relays && !x.have.empty()) x.code = Code::kUnsupported;
  else x.code = lim.open < lim.max_open ? Code::kNone : Code::kOom;
  return x;
}

// ---- The comparison --------------------------------------------------------------------------------------------

struct Tally {
  std::map<Code, int> codes;
  int cases = 0, wrong = 0, allocated = 0;
  std::string first;
  void add(bool ok, bool alloc, Code code, const std::string& what) {
    ++cases, ++codes[code];
    allocated += alloc;
    if (!ok && wrong++ == 0) first = what;
  }
  void report(const std::string& name, const std::vector<Code>& seen) {
    std::string n;
    bool all = true;
    for (const auto& [c, count] : codes) n += std::string(n.empty() ? "" : ", ") + code_name(c) + " " + std::to_string(count);
    for (Code c : seen) all = all && codes[c] > 0;
    expect(wrong == 0 && allocated == 0 && all,
           name + ": " + std::to_string(cases) + " cases (" + n + "), " + std::to_string(wrong) + " unlike the oracle, " +
               std::to_string(allocated) + " allocated" + (first.empty() ? "" : " (first: " + first + ")"));
  }
};

Header open_header(uint32_t flags, uint64_t step) {
  Header h;
  h.kind = Kind::Open;
  h.session = 1;
  h.flags = flags;
  h.step = step;
  return h;
}

OpenLimits limits(uint64_t context, uint32_t max_draft, uint32_t stride, size_t open = 0) {
  OpenLimits l;
  l.context = context;
  l.max_draft = max_draft;
  l.vocab = 50;
  l.stride = stride;
  l.open = open;
  l.max_open = 4;
  return l;
}

Code compare(const Header& h, const Bytes& p, const OpenLimits& lim, Tally* t) {
  const Expected x = h.flags & flag::kResume ? oracle_resume(h, p, lim) : oracle_fresh(h, p, lim);
  const uint64_t before = g_allocs;
  const OpenVerdict v = check_open(h, p, lim);
  const bool alloc = g_allocs != before;
  bool ok = v.code == x.code && (v.code == Code::kNone) == (v.why[0] == 0);
  if (ok && v.code == Code::kNone) {
    std::vector<uint32_t> got, have;
    copy_prompt(p, v, &got);
    copy_points(p, v, &have);
    ok = v.resume == (h.flags == flag::kResume) && v.k == x.k && v.context == x.context && v.prompt == x.prompt &&
         v.stride == x.stride && Ids(got.begin(), got.end()) == x.ids && Ids(have.begin(), have.end()) == x.have;
  }
  std::string text;
  if (!ok) {
    for (uint8_t b : p) text += b >= 0x20 && b < 0x7f ? std::string(1, char(b)) : "<" + std::to_string(b) + ">";
    text = text.substr(0, 300) + " flags " + std::to_string(h.flags) + " step " + std::to_string(h.step) + ": want " +
           code_name(x.code) + ", got " + code_name(v.code) + " (" + v.why + ")";
  }
  t->add(ok, alloc, v.code, text);
  return v.code;
}

Bytes bytes_of(const std::string& s) { return Bytes(s.begin(), s.end()); }

std::string fresh_text(const std::string& n, const std::string& k, const std::string& c, const Ids& ids) {
  std::string s = "{\"prompt_tokens\":" + n + ",\"draft\":" + k + ",\"context\":" + c + "}\n";
  for (uint64_t id : ids) for (int b = 0; b < 4; ++b) s += char(uint8_t(id >> (8 * b)));
  return s;
}

std::string list_text(const Ids& v) {
  std::string t;
  for (uint64_t x : v) t += (t.empty() ? "" : ",") + std::to_string(x);
  return "[" + t + "]";
}

std::string offer_text(const std::string& n, const std::string& stride, const Ids& have, const Ids& tokens,
                       const std::string& drafts = "") {
  return "{\"prompt_tokens\":" + n + drafts + ",\"reuse\":{\"stride\":" + stride + ",\"have\":" + list_text(have) +
         ",\"tokens\":" + list_text(tokens) + "}}";
}

// ---- The cases ------------------------------------------------------------------------------------------------

// Which refusal wins: each pair of faults gets the earlier pass's code, and each code alone its own.
void test_order() {
  Tally t;
  const Ids ids24(24, 7), ids65(65, 7);
  const Header fresh = open_header(0, 0);
  const auto resume = [](uint64_t step) { return open_header(flag::kResume, step); };
  const auto is = [&](Code want, const Header& h, const std::string& p, const OpenLimits& lim, const std::string& what) {
    const Code got = compare(h, bytes_of(p), lim, &t);
    expect(got == want, "order: " + what + ": " + code_name(got));
  };
  is(Code::kNone, fresh, fresh_text("24", "3", "64", ids24), limits(64, 3, 0), "a drafted OPEN within every limit");
  is(Code::kNone, resume(8), offer_text("24", "8", {8}, ids24), limits(64, 0, 8), "an offer within every limit");
  is(Code::kProtocol, resume(0), offer_text("65", "16", {}, ids65), limits(64, 0, 8), "a wrong stride and N above the context");
  is(Code::kProtocol, resume(6), offer_text("65", "8", {6}, ids65), limits(64, 0, 8), "a wrong point and N above the context");
  is(Code::kProtocol, resume(16), offer_text("65", "8", {8}, ids65), limits(64, 0, 8), "a wrong step and N above the context");
  is(Code::kProtocol, resume(0), offer_text("65", "8", {}, ids24), limits(64, 0, 0), "missing ids and N above the context");
  is(Code::kContextLimit, resume(8), offer_text("65", "8", {8}, ids65), limits(64, 0, 8, 4), "an offer above the context, no place");
  is(Code::kContextLimit, fresh, fresh_text("65", "4", "99", ids65), limits(64, 3, 0), "N above the context and K above the loaded");
  is(Code::kContextLimit, fresh, fresh_text("24", "4", "23", ids24), limits(64, 3, 0), "N above the driver's context and K above the loaded");
  is(Code::kUnsupported, fresh, fresh_text("24", "4", "64", ids24), limits(64, 3, 0, 4), "K above the loaded and no place");
  is(Code::kUnsupported, fresh, fresh_text("24", "1", "64", ids24), limits(64, 0, 8), "drafts on a stage that loaded no draft layer");
  const auto drafted = [](const std::string& k, const std::string& c) { return ",\"draft\":" + k + ",\"context\":" + c; };
  Ids far = ids65;
  far[64] = 50;
  is(Code::kNone, resume(8), offer_text("24", "8", {8}, ids24, drafted("3", "64")), limits(64, 3, 8), "a drafted offer within every limit");
  is(Code::kNone, resume(8), offer_text("24", "8", {8}, ids24, drafted("1", "24")), limits(64, 3, 0), "the same on a stage without a store");
  is(Code::kProtocol, resume(0), offer_text("65", "8", {}, far, drafted("4", "64")), limits(64, 3, 8, 4), "an offer's bad id, N above the context, K above the loaded, no place");
  is(Code::kContextLimit, resume(0), offer_text("65", "8", {}, ids65, drafted("4", "99")), limits(64, 3, 8, 4), "an offer's N above the context and K above the loaded");
  is(Code::kContextLimit, resume(8), offer_text("24", "8", {8}, ids24, drafted("4", "23")), limits(64, 3, 8, 4), "an offer's N above the driver's context and K above the loaded");
  is(Code::kUnsupported, resume(8), offer_text("24", "8", {8}, ids24, drafted("4", "64")), limits(64, 3, 8, 4), "an offer's K above the loaded and no place");
  is(Code::kUnsupported, resume(8), offer_text("24", "8", {8}, ids24, drafted("1", "64")), limits(64, 0, 8), "an offer's drafts on a stage that loaded no draft layer");
  is(Code::kOom, resume(8), offer_text("24", "8", {8}, ids24, drafted("3", "64")), limits(64, 3, 8, 4), "a drafted offer and no place");
  is(Code::kProtocol, resume(8), offer_text("24", "8", {8}, ids24, drafted("65", "64")), limits(64, 3, 8), "an offer's K = 65");
  is(Code::kProtocol, resume(8), offer_text("24", "8", {8}, ids24, ",\"draft\":3"), limits(64, 3, 8), "an offer's drafts without a context");
  is(Code::kNone, resume(8), offer_text("65", "8", {8}, far), limits(65, 3, 8), "without drafts an offer's ids are not read against the vocabulary");
  is(Code::kProtocol, fresh, fresh_text("0", "4", "64", {}), limits(64, 3, 0, 4), "N = 0, K above the loaded, no place");
  is(Code::kProtocol, fresh, fresh_text("24", "65", "64", ids24), limits(64, 3, 0), "K = 65");
  is(Code::kOom, fresh, fresh_text("24", "3", "64", ids24), limits(64, 3, 0, 4), "a drafted OPEN and no place");
  is(Code::kOom, resume(8), offer_text("24", "8", {8}, ids24), limits(64, 0, 8, 4), "an offer and no place");
  auto middle = limits(64, 0, 0, 4);
  middle.relays = true;
  is(Code::kProtocol, resume(8), offer_text("24", "8", {6}, ids24), middle, "a wrong point on a middle stage");
  is(Code::kContextLimit, resume(8), offer_text("65", "8", {8}, ids65), middle, "points on a middle stage and N above the context");
  is(Code::kUnsupported, resume(8), offer_text("24", "8", {8}, ids24), middle, "points on a middle stage and no place");
  is(Code::kOom, resume(0), offer_text("24", "8", {}, ids24), middle, "no points on a middle stage and no place");
  middle.open = 0;
  is(Code::kUnsupported, resume(8), offer_text("24", "8", {8}, ids24), middle, "points on a middle stage with a place");
  is(Code::kNone, resume(0), offer_text("24", "8", {}, ids24), middle, "no points on a middle stage with a place");
  t.report("order", {Code::kNone, Code::kProtocol, Code::kContextLimit, Code::kUnsupported, Code::kOom});
}

// The vocabulary V = 50 at the first and at later ids, numbers at their widths' ends, the header's own fields.
void test_edges() {
  Tally t;
  const auto lim = limits(64, 3, 0);
  const auto h = open_header(0, 0);
  const Code omitted = compare(h, bytes_of(R"({"prompt_tokens":1})"), lim, &t);
  expect(omitted == Code::kNone, "edges: fresh OPEN with one prompt token");
  for (const char* json : {R"({"ignored":1e400,"prompt_tokens":1})",
                           R"({"prompt_tokens":1,"ignored":[-1e400,{"n":1e9999}]})"}) {
    expect(compare(h, bytes_of(json), lim, &t) == omitted, "edges: ignored out-of-range numbers leave OPEN unchanged");
  }
  for (const char* json : {R"({"prompt_tokens":1e400})", R"({"prompt_tokens":1000000000,"ignored":1e400})",
                           R"({"ignored":1e400e2})", R"({"ignored":[1e400,]})"}) {
    expect(compare(h, bytes_of(json), lim, &t) == Code::kProtocol, "edges: known width and JSON syntax stay strict");
  }
  int refused = 0;
  for (size_t at : {size_t(0), size_t(1), size_t(23)}) {
    for (uint64_t id : {uint64_t(49), uint64_t(50), uint64_t(UINT32_MAX)}) {
      Ids ids(24, 7);
      ids[at] = id;
      const Code c = compare(open_header(0, 0), bytes_of(fresh_text("24", "3", "64", ids)), lim, &t);
      refused += c == Code::kProtocol;
      expect(c == (id < 50 ? Code::kNone : Code::kProtocol),
             "edges: id " + std::to_string(id) + " at " + std::to_string(at) + " of a vocabulary of 50: " + code_name(c));
    }
  }
  OpenLimits wide = limits(UINT64_MAX, 3, 0);
  for (const char* n : {"0", "00", "01", "1", "64", "65", "-1", "-0", "1.0", "1e0", "999999999", "1000000000", "4294967295",
                        "4294967296", "4294967304", "9999999999999999999", "18446744073709551615", "18446744073709551616",
                        "99999999999999999999"}) {
    for (const OpenLimits& l : {limits(64, 3, 0), limits(64, 0, 8), wide}) {
      compare(open_header(0, 0), bytes_of(std::string("{\"prompt_tokens\":") + n + "}"), l, &t);
      compare(open_header(0, 0), bytes_of(fresh_text(n, "3", "64", {7})), l, &t);
      compare(open_header(0, 0), bytes_of(fresh_text("1", n, "64", {7})), l, &t);
      compare(open_header(0, 0), bytes_of(fresh_text("1", "3", n, {7})), l, &t);
      compare(open_header(flag::kResume, 0), bytes_of(offer_text(n, "8", {}, {7})), l, &t);
      compare(open_header(flag::kResume, 0), bytes_of(offer_text("1", n, {}, {7})), l, &t);
    }
  }
  // A length of 20 digits is read as the number it is: what refuses it is its missing ids.
  const OpenVerdict most = check_open(open_header(flag::kResume, 0), bytes_of(offer_text("18446744073709551615", "8", {}, {7})), wide);
  expect(most.code == Code::kProtocol && std::string(most.why).find("not the 18446744073709551615") != std::string::npos,
         std::string("edges: prompt_tokens 2^64 - 1 is read in full: ") + most.why);
  const Bytes storeless = bytes_of(offer_text("1", "4294967304", {}, {7}));
  expect(compare(open_header(flag::kResume, 0), storeless, limits(64, 0, 0), &t) == Code::kProtocol,
         "edges: a stride of 2^32 + 8 on a stage without a store: protocol");
  for (uint32_t flags : {0u, flag::kMore, flag::kFinal, flag::kDraft, flag::kResume, flag::kResume | flag::kFinal,
                         flag::kResume | flag::kDraft}) {
    for (uint32_t rows : {0u, 1u}) {
      for (uint64_t step : {uint64_t(0), uint64_t(8), UINT64_MAX}) {
        Header h = open_header(flags, step);
        h.rows = rows;
        for (const std::string& p : {std::string(), std::string("{}"), fresh_text("1", "3", "64", {7}),
                                     offer_text("24", "8", {8}, Ids(24, 7)), offer_text("1", "8", {}, {7})}) {
          compare(h, bytes_of(p), lim, &t);
        }
      }
    }
  }
  t.report("edges", {Code::kNone, Code::kProtocol, Code::kContextLimit});
  expect(refused == 6, "edges: every id outside the vocabulary refused");
}

// Random OPENs of both kinds: members in every order, repeated, missing or unknown, names escaped, values at and around
// every limit, nesting around 32, whitespace, then up to two bytes changed, dropped or added, on stages with and
// without a store and at every load. One seed: a failure repeats.
void test_generated() {
  std::mt19937_64 rng(544);
  const auto pick = [&](uint64_t n) { return rng() % n; };
  const auto one_in = [&](uint64_t n) { return rng() % n == 0; };
  const auto space = [&] { return one_in(12) ? std::string(1, " \t\r\n"[pick(4)]) : std::string(); };
  const auto named = [&](const std::string& name) {
    std::string s = "\"";
    const size_t escaped = one_in(6) ? pick(name.size()) : name.size();
    for (size_t i = 0; i < name.size(); ++i) {
      char u[8];
      std::snprintf(u, sizeof u, "\\u%04x", unsigned(uint8_t(name[i])));
      s += i == escaped ? std::string(u) : std::string(1, name[i]);
    }
    return s + "\"";
  };
  const auto nested = [&](size_t depth, const std::string& inside) {
    std::string s = inside;
    for (size_t i = 0; i < depth; ++i) s = i % 2 ? "[" + s + "]" : "{\"a\":" + s + "}";
    return s;
  };
  const auto unknown = [&]() -> std::string {
    switch (pick(8)) {
      case 0: return nested(30 + pick(4), "1");
      case 1: return nested(30 + pick(4), "[]");
      case 2: return "\"\\ud83d\\ude00 \xc3\xa9 }\"";
      case 3: return "\"\\ud83d\"";
      case 4: return "\"\xc3\"";
      case 5: return "{\"draft\":3,\"draft\":4,\"prompt_tokens\":0}";
      case 6: return "[-1.5e2,true,null,{},1e400,-3.1e9999]";
      default: return "\"x\"";
    }
  };
  const auto object = [&](std::vector<std::pair<std::string, std::string>> m) {
    std::shuffle(m.begin(), m.end(), rng);
    if (one_in(16)) m.push_back(m[pick(m.size())]);
    if (one_in(24)) m.erase(m.begin() + long(pick(m.size())));
    std::string s = "{" + space();
    for (size_t i = 0; i < m.size(); ++i) s += (i ? "," : "") + space() + named(m[i].first) + space() + ":" + space() + m[i].second + space();
    return s + "}";
  };
  Tally t;
  for (int run = 0; run < 150000; ++run) {
    const uint32_t store = one_in(2) ? 8 : 0;
    OpenLimits lim = limits(one_in(2) ? 24 : 40, uint32_t(pick(3) * 2), store, 2 + pick(3));
    lim.relays = !store && lim.max_draft == 0 && one_in(2);  // a middle stage has neither a store nor drafts
    const uint64_t counts[] = {24, 24, 24, 23, 25, 1, 40, 41, 0};
    const uint64_t n = counts[pick(std::size(counts))];
    Ids ids(one_in(12) ? n + 1 : n);
    for (uint64_t& id : ids) id = pick(50);
    std::string text;
    Header h;
    if (one_in(2)) {
      const uint64_t stride = one_in(8) ? 16 : 8;
      Ids have;
      for (uint64_t at = n / stride * stride; at > 0; at -= stride) if (at < n && one_in(2)) have.push_back(at);
      if (one_in(12)) have.push_back(pick(3) * 4);
      if (one_in(16)) std::reverse(have.begin(), have.end());
      if (one_in(24) && !ids.empty()) ids[pick(ids.size())] = uint64_t(UINT32_MAX) + pick(2);
      h = open_header(flag::kResume, (have.empty() ? 0 : have[0]) + (one_in(12) ? 8 : 0));
      std::vector<std::pair<std::string, std::string>> r = {
          {"stride", std::to_string(stride)}, {"have", list_text(have)}, {"tokens", list_text(ids)}};
      if (one_in(24)) r.push_back({"x", unknown()});
      std::vector<std::pair<std::string, std::string>> m = {{"prompt_tokens", std::to_string(n)}, {"reuse", object(r)}};
      if (one_in(2)) {
        const uint64_t drafts[] = {1, 2, 3, 4, 4, 5, 64, 65, 0}, contexts[] = {40, 24, 25, 23, 0, 999999999, UINT64_MAX};
        m.push_back({"draft", std::to_string(drafts[pick(std::size(drafts))])});
        m.push_back({"context", std::to_string(contexts[pick(std::size(contexts))])});
        if (one_in(16) && !ids.empty()) r[2].second = list_text([&] { auto far = ids; far[pick(far.size())] = 50; return far; }()), m[1].second = object(r);
      }
      if (one_in(16)) m.push_back({one_in(2) ? "draft" : "x", one_in(2) ? "3" : unknown()});
      text = space() + object(m) + space();
    } else {
      const uint64_t drafts[] = {0, 1, 2, 3, 4, 5, 64, 65}, contexts[] = {0, 23, 24, 25, 999999999};
      const uint64_t k = drafts[pick(std::size(drafts))];
      h = open_header(0, one_in(16) ? 8 : 0);
      std::vector<std::pair<std::string, std::string>> m = {{"prompt_tokens", std::to_string(n)}};
      if (k || one_in(2)) m.push_back({"draft", std::to_string(k)});
      if (k || one_in(2)) m.push_back({"context", std::to_string(contexts[pick(std::size(contexts))])});
      while (one_in(3)) m.push_back({one_in(2) ? "x" : "draft_", unknown()});
      text = space() + object(m);
      if (k) {
        if (one_in(16) && !ids.empty()) ids[pick(ids.size())] = 50;
        text += "\n";
        for (uint64_t id : ids) for (int b = 0; b < 4; ++b) text += char(uint8_t(id >> (8 * b)));
      } else {
        text += space();
      }
    }
    Bytes p = bytes_of(text);
    if (one_in(4)) {
      const uint8_t edits[] = {0x00, '"', '{', '}', '[', ']', ',', ':', '0', '9', '-', '.', '\\', 0x80, 0xff, ' ', '\n'};
      for (uint64_t i = pick(2) + 1; i > 0 && !p.empty(); --i) {
        const size_t at = pick(p.size());
        const uint8_t b = edits[pick(std::size(edits))];
        switch (pick(4)) {
          case 0: p.erase(p.begin() + long(at)); break;
          case 1: p.insert(p.begin() + long(at), b); break;
          case 2: p.resize(at); break;
          default: p[at] = b;
        }
      }
    }
    compare(h, p, lim, &t);
  }
  t.report("generated", {Code::kNone, Code::kProtocol, Code::kContextLimit, Code::kUnsupported, Code::kOom});
}

// Every ROWS at and around the limits of every state, against the rules put as one list of facts.
void test_rows() {
  Tally t;
  const RowsLimits lim{8, 4};
  std::vector<SessionState> states;
  const auto state = [&](bool decode, bool grid, uint64_t position, uint64_t prompt, uint64_t context, uint32_t k, uint32_t drafts) {
    SessionState s;
    s.decode = decode, s.grid = grid, s.position = position, s.prompt = prompt, s.context = context, s.k = k, s.drafts = drafts;
    states.push_back(s);
  };
  for (uint64_t context : {uint64_t(10), uint64_t(12), uint64_t(1) << 40}) {
    for (uint64_t position : {uint64_t(0), uint64_t(4), uint64_t(8)}) {
      state(false, false, position, 0, context, 0, 0);
      for (uint64_t prompt : {position + 1, position + 3, position + 4, position + 5, position + 9}) {
        if (prompt > context) continue;
        state(false, false, position, prompt, context, 0, 0);
        state(false, false, position, prompt, context, 3, 0);
        state(false, true, position, prompt, context, 0, 0);
      }
    }
    for (uint64_t position : {uint64_t(1), uint64_t(3), uint64_t(6)})  // behind a shorter chunk
      for (uint64_t prompt : {position + 1, position + 2, position + 4})
        if (prompt <= context) state(false, true, position, prompt, context, 0, 0);
    for (uint64_t position : {uint64_t(5), uint64_t(9), uint64_t(10), uint64_t(12)}) {
      if (position > context) continue;
      state(true, false, position, 5, context, 0, 0);
      state(true, true, position, 5, context, 0, 0);
      for (uint32_t d = 0; d <= 5; ++d) state(true, false, position, 5, context, 5, d);
    }
  }
  for (const SessionState& s : states) {
    for (uint32_t rows = 0; rows <= 10; ++rows) {
      for (int extra : {0, 1, -1}) {
        const size_t size = size_t(std::max(0, int(rows * lim.row_bytes) + extra));
        const Bytes p(size);
        for (uint32_t flags : {0u, flag::kFinal, flag::kDraft, flag::kFinal | flag::kDraft, flag::kResume,
                               flag::kResume | flag::kFinal, flag::kMore}) {
          for (uint64_t step : {s.position, s.position + 1, s.position - 1, UINT64_MAX}) {
            Header h;
            h.kind = Kind::Rows;
            h.session = 1;
            h.step = step, h.rows = rows, h.flags = flags;
            const bool final = flags & flag::kFinal, draft = flags & flag::kDraft;
            const uint64_t end = s.position + rows;
            bool good = step == s.position && rows > 0 && extra == 0 && (flags | flag::kFinal | flag::kDraft) == (flag::kFinal | flag::kDraft);
            if (s.decode) {
              good = good && final && draft == (s.k != 0) && rows == 1 + s.drafts;
            } else {
              good = good && !draft;
              if (s.prompt) good = good && end <= s.prompt && final == (end == s.prompt);
              // Across no line of the grid. More than 4 rows are refused for their number.
              if (s.grid) good = good && (rows > 4 || step % 4 + rows <= 4);
            }
            const Code want = !good ? Code::kProtocol : end > s.context ? Code::kContextLimit
                              : rows > 4 ? Code::kUnsupported : Code::kNone;
            const uint64_t before = g_allocs;
            const RowsVerdict v = admit_rows(h, p, s, lim);
            const bool alloc = g_allocs != before;
            const bool ok = v.code == want && (want != Code::kNone || (v.final == final && v.drafted == draft));
            t.add(ok, alloc, v.code, ok ? "" : std::string(s.decode ? "decode" : "prompt") + (s.grid ? " grid" : "") + " at " +
                  std::to_string(s.position) + " prompt " + std::to_string(s.prompt) + " context " + std::to_string(s.context) +
                  " k " + std::to_string(s.k) + " drafts " + std::to_string(s.drafts) + ", rows " + std::to_string(rows) + " step " +
                  std::to_string(step) + " flags " + std::to_string(flags) + " extra " + std::to_string(extra) + ": want " +
                  code_name(want) + ", got " + code_name(v.code) + " (" + v.why + ")");
          }
        }
      }
    }
  }
  t.report("rows", {Code::kNone, Code::kProtocol, Code::kContextLimit, Code::kUnsupported});
}

void test_terminals() {
  Tally t;
  for (Kind kind : {Kind::Close, Kind::Cancel}) {
    for (uint32_t flags : {0u, flag::kFinal, flag::kResume}) {
      for (uint64_t step : {uint64_t(0), uint64_t(1), UINT64_MAX}) {
        for (uint32_t rows : {0u, 1u}) {
          for (size_t size : {size_t(0), size_t(1)}) {
            Header h;
            h.kind = kind;
            h.session = 1;
            h.flags = flags, h.step = step, h.rows = rows;
            const Bytes p(size);
            const Code want = flags || step || rows || size ? Code::kProtocol : Code::kNone;
            const uint64_t before = g_allocs;
            const Code got = admit_terminal(h, p).code;
            t.add(got == want, g_allocs != before, got, "a terminal");
          }
        }
      }
    }
  }
  t.report("terminals", {Code::kNone, Code::kProtocol});
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // Windows ends the process for line buffering of size 0
  test_order();
  test_edges();
  test_generated();
  test_rows();
  test_terminals();
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
