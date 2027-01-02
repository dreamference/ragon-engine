// Tests the output parsers and the chat template without a server or a GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "serve/admission.hpp"
#include "serve/api.hpp"
#include "serve/switches.hpp"
#include "tokenizer/chat_template.hpp"

using ragon::serve::json;
using ragon::serve::OutputParser;

static int failures = 0;
#define EXPECT(cond)                                              \
  do {                                                            \
    if (!(cond)) {                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                 \
    }                                                             \
  } while (0)

// A behaviour SGLang or vLLM got wrong and ragon-serve still gets wrong (reports/engine-issues.md):
// reported, not counted as a failure, so the suite stays green until the fix lands; the fix then turns
// the line into an EXPECT.
static int known_gaps = 0;
#define KNOWN(cond)                                                                        \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::printf("KNOWN GAP %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
      ++known_gaps;                                                                        \
    } else {                                                                               \
      std::printf("known gap now passes, make it an EXPECT: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    }                                                                                      \
  } while (0)

static bool valid_utf8(const std::string& s) {
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (n == 0 || i + n > s.size()) return false;
    for (size_t k = 1; k < n; ++k)
      if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
    i += n;
  }
  return true;
}

static int count_of(const std::string& s, const std::string& sub) {
  int n = 0;
  for (size_t p = s.find(sub); p != std::string::npos; p = s.find(sub, p + sub.size())) ++n;
  return n;
}

// Feeds `text` one byte at a time, as a stream would, and collects everything.
static OutputParser::Delta feed(OutputParser& p, const std::string& text, std::string why = "stop") {
  OutputParser::Delta all;
  auto add = [&](const OutputParser::Delta& d) {
    all.reasoning += d.reasoning;
    all.content += d.content;
    all.tool_calls.insert(all.tool_calls.end(), d.tool_calls.begin(), d.tool_calls.end());
  };
  for (char c : text) add(p.push(std::string(1, c)));
  add(p.finish(why));
  return all;
}

// vLLM's check_sequence_repetition (v1/core/sched/utils.py) on the whole output, the reference the incremental
// RepetitionDetector must match at every token.
static bool vllm_repetition(const std::vector<int>& t, int max_p, int min_p, int min_count) {
  if (min_p <= 0) min_p = 1;
  if (max_p <= 0 || min_count < 2 || min_p > max_p) return false;
  const long n = static_cast<long>(t.size());
  for (int P = min_p; P <= max_p; ++P) {
    if (static_cast<long>(P) * min_count > n) return false;
    bool rep = true;
    for (int k = 1; k <= P && rep; ++k)
      for (int m = 1; m < min_count && rep; ++m) rep = t[n - (static_cast<long>(P) * m + k)] == t[n - k];
    if (rep) return true;
  }
  return false;
}

// API §9: the repetition stop rule, its parsing and its resolution against the server's default.
static void test_repetition() {
  using ragon::serve::RepetitionDetection;
  using ragon::serve::RepetitionDetector;
  // The incremental test is vLLM's at every token: random outputs over small alphabets (so loops happen), planted
  // loops, every size range.
  unsigned seed = 12345;
  auto rnd = [&] { return seed = seed * 1103515245u + 12345u, (seed >> 16) & 0x7fff; };
  int compared = 0, hits = 0;
  for (int trial = 0; trial < 400; ++trial) {
    const int alphabet = 2 + trial % 4, max_p = 1 + trial % 9, min_p = trial % 3 == 0 ? 0 : 1 + trial % std::max(1, max_p);
    const int min_count = 2 + trial % 4;
    RepetitionDetector d(RepetitionDetection{max_p, std::min(min_p, max_p), min_count, 0});
    std::vector<int> out;
    for (int i = 0; i < 120; ++i) {
      int tok = static_cast<int>(rnd() % alphabet);
      if (out.size() > 8 && rnd() % 3 == 0) tok = out[out.size() - 1 - rnd() % 4];  // echoes: periodic stretches
      out.push_back(tok);
      const bool got = d.push(tok), want = vllm_repetition(out, max_p, std::min(min_p, max_p), min_count);
      EXPECT(got == want);
      ++compared;
      hits += want;
    }
  }
  EXPECT(hits > 100);  // the comparison saw loops, not only their absence
  std::printf("repetition detector: %d prefixes against vLLM's test, %d loops\n", compared, hits);
  {  // a block of 3 repeated 4 times ends the output at its last token, not before
    RepetitionDetector d(RepetitionDetection{8, 2, 4, 0});
    const std::vector<int> t = {9, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2};
    for (int x : t) EXPECT(!d.push(x));
    EXPECT(d.push(3));
  }
  {  // with max_run on, a run of one token is max_run's alone, though it is also a block of 2 repeated (the block
     // test, which would stop it at 2 x 3 = 6, leaves it); a two-token block still stops at its third copy
    RepetitionDetector d(RepetitionDetection{8, 2, 3, 9});
    for (int i = 0; i < 8; ++i) EXPECT(!d.push(7));
    EXPECT(d.push(7));
    RepetitionDetector e(RepetitionDetection{8, 2, 3, 9});
    for (int x : {7, 7, 7, 1, 2, 1, 2, 1}) EXPECT(!e.push(x));
    EXPECT(e.push(2));
  }
  {  // max_run off: vLLM's test as it is, the run stopped as a block of 2
    RepetitionDetector d(RepetitionDetection{8, 2, 3, 0});
    for (int i = 0; i < 5; ++i) EXPECT(!d.push(7));
    EXPECT(d.push(7));
  }
  {  // off
    RepetitionDetector d(RepetitionDetection{0, 0, 0, 0});
    for (int i = 0; i < 1000; ++i) EXPECT(!d.push(i % 2));
  }
  {  // the default: a 40-token paragraph looping, stopped at its twelfth copy; ordinary repetition is not
    RepetitionDetector d(ragon::serve::kRepetitionDefault);
    int stopped_at = -1;
    for (int i = 0; i < 40 * 20 && stopped_at < 0; ++i)
      if (d.push(1000 + i % 40)) stopped_at = i;
    EXPECT(stopped_at == 40 * 12 - 1);
    RepetitionDetector e(ragon::serve::kRepetitionDefault), z(ragon::serve::kRepetitionDefault);
    bool any = false;
    for (int i = 0; i < 4000; ++i) any |= e.push(i % 2 ? 11 : 100 + static_cast<int>(rnd() % 1000));  // "a, b, c, ..."
    for (int i = 0; i < 11 * 2; ++i) any |= z.push(i % 2 ? 11 : 0);  // "0, " eleven times
    RepetitionDetector h(ragon::serve::kRepetitionDefault);  // " hello" alone: a run, stopped at 64, not at 24
    for (int i = 0; i < 63; ++i) any |= h.push(42);
    EXPECT(h.push(42));
    EXPECT(!any);
    const bool z0 = z.push(0), z1 = z.push(11);
    EXPECT(!z0 && z1);  // the twelfth "0, "
  }
  // Parsing: absent leaves every field to the server, false switches it off, an object sets its fields.
  const std::string msgs = R"("messages":[{"role":"user","content":"hi"}])";
  auto req = [&](const std::string& extra) { return ragon::serve::parse_request(json::parse("{" + msgs + extra + "}"), true); };
  const RepetitionDetection server{256, 2, 12, 64};
  {
    const auto r = ragon::serve::resolve_repetition(req(""), server);
    EXPECT(r.max_pattern_size == 256 && r.min_pattern_size == 2 && r.min_count == 12 && r.max_run == 64);
  }
  {
    const auto r = ragon::serve::resolve_repetition(req(R"(,"repetition_detection":false)"), server);
    EXPECT(!r.on());
  }
  {
    const auto r = ragon::serve::resolve_repetition(req(R"(,"repetition_detection":{"min_count":20,"max_run":0})"), server);
    EXPECT(r.max_pattern_size == 256 && r.min_pattern_size == 2 && r.min_count == 20 && r.max_run == 0);
  }
  {  // max_pattern_size alone below the server's min_pattern_size: the minimum follows it down
    const auto r = ragon::serve::resolve_repetition(req(R"(,"repetition_detection":{"max_pattern_size":1})"), server);
    EXPECT(r.max_pattern_size == 1 && r.min_pattern_size == 1);
  }
  {  // `n`: one by default and when null; an integer from 1 to kMaxChoices, anything else a 400
    EXPECT(req("").n == 1);
    EXPECT(req(R"(,"n":null)").n == 1);
    EXPECT(req(R"(,"n":32)").n == 32);
    EXPECT(req(R"(,"n":128)").n == ragon::serve::kMaxChoices);
    for (const char* bad : {R"(,"n":0)", R"(,"n":129)", R"(,"n":"2")", R"(,"n":1.5)", R"(,"n":true)"}) {
      bool threw = false;
      try {
        req(bad);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      EXPECT(threw);
    }
  }
  auto refused = [&](const std::string& extra) {
    try {
      ragon::serve::resolve_repetition(req(extra), server);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  EXPECT(refused(R"(,"repetition_detection":{"min_count":1})"));
  EXPECT(refused(R"(,"repetition_detection":{"min_pattern_size":300})"));
  EXPECT(refused(R"(,"repetition_detection":{"max_run":1})"));
  EXPECT(refused(R"(,"repetition_detection":{"max_pattern_size":-1})"));
  EXPECT(refused(R"(,"repetition_detection":"yes")"));
  EXPECT(!refused(R"(,"repetition_detection":{"max_pattern_size":0,"min_pattern_size":0,"max_run":0})"));
  {  // /v1/responses forwards the field
    const auto r = ragon::serve::parse_responses_request(
        json::parse(R"({"input":"hi","repetition_detection":{"min_count":30}})"));
    EXPECT(ragon::serve::resolve_repetition(r, server).min_count == 30);
  }
}

// The Responses route's items and events (ResponseItems), the model's text pushed one byte at a time as tokens arrive:
// every text delta names an item that is open (added, not yet done), each item's deltas add up to its final text, every
// item added is done once, in output order, and whitespace after a call opens no item (SGLang's rule). Before
// 2026-11-04 the "\n" between two calls went out as a delta of the message the first call had closed (an A/B run,
// django-12741: "I'll make the changes now." and four calls to apply_patch, which the tools did not offer).
struct ItemsRun {
  json output;
  int text_deltas = 0, orphan_deltas = 0, added = 0, done = 0;
  bool consistent = true;  // per item: deltas == final text, done once, output_index == position
};

static ItemsRun run_items(const json& tools, bool reasoning, const std::string& text,
                          std::vector<std::string> custom = {}) {
  using ragon::serve::ResponseItems;
  ItemsRun r;
  std::map<std::string, std::string> streamed;  // item id -> deltas so far
  std::map<std::string, int> index_of;          // open item id -> output_index
  std::set<std::string> seen;
  auto emit = [&](const std::string& type, json p) {
    if (type == "response.output_item.added") {
      ++r.added;
      const std::string id = p["item"]["id"];
      if (seen.count(id)) r.consistent = false;
      seen.insert(id);
      index_of[id] = p["output_index"];
    } else if (type == "response.output_text.delta" || type == "response.reasoning_text.delta") {
      if (type == "response.output_text.delta") ++r.text_deltas;
      const std::string id = p["item_id"];
      if (!index_of.count(id) || index_of[id] != p["output_index"].get<int>()) ++r.orphan_deltas;
      streamed[id] += p["delta"].get<std::string>();
    } else if (type == "response.output_item.done") {
      ++r.done;
      const json& item = p["item"];
      const std::string id = item["id"];
      if (!index_of.count(id) || index_of[id] != p["output_index"].get<int>()) r.consistent = false;
      if (item["type"] == "message" && item["content"][0]["text"] != streamed[id]) r.consistent = false;
      if (item["type"] == "reasoning" && item["content"][0]["text"] != streamed[id]) r.consistent = false;
      index_of.erase(id);
    }
  };
  OutputParser p(reasoning, tools);
  ResponseItems items(std::move(custom), emit);
  for (char c : text) items.deliver(p.push(std::string(1, c)));
  std::string why = "stop";
  items.deliver(p.finish(why));
  items.close();
  r.output = items.output();
  if (!index_of.empty()) r.consistent = false;  // an item added and never done
  for (size_t i = 0; i < r.output.size(); ++i)
    if (!seen.count(r.output[i]["id"].get<std::string>())) r.consistent = false;
  return r;
}

static std::string types_of(const json& output) {
  std::string t;
  for (const json& item : output) t += (t.empty() ? "" : ",") + item["type"].get<std::string>();
  return t;
}

static void test_response_items() {
  const json exec_only = json::parse(R"([{"type":"function","function":{"name":"exec","parameters":{"type":"object",
    "properties":{"input":{"type":"string"}},"required":["input"]}}}])");
  const std::string patch_call =
      "<tool_call>\n<function=apply_patch>\n<parameter=input>\n*** Begin Patch\n*** End Patch\n</parameter>\n"
      "</function>\n</tool_call>";
  const std::string exec_call =
      "<tool_call>\n<function=exec>\n<parameter=input>\ntext(1);\n</parameter>\n</function>\n</tool_call>";
  {
    // django-12741's shape: a message, then four calls separated by "\n".
    auto r = run_items(exec_only, false,
                       "I'll make the changes now.\n\n" + patch_call + "\n" + patch_call + "\n" + patch_call + "\n" + patch_call);
    EXPECT(r.orphan_deltas == 0);
    EXPECT(r.consistent);
    EXPECT(types_of(r.output) == "message,function_call,function_call,function_call,function_call");
    EXPECT(r.added == 5 && r.done == 5);
    EXPECT(r.text_deltas == static_cast<int>(std::string("I'll make the changes now.\n\n").size()));
    EXPECT(r.output[0]["content"][0]["text"] == "I'll make the changes now.\n\n");
  }
  {
    // Calls with no text before them: no whitespace-only message between or after them.
    auto r = run_items(exec_only, false, exec_call + "\n" + exec_call + "\n\n");
    EXPECT(r.orphan_deltas == 0 && r.consistent);
    EXPECT(types_of(r.output) == "function_call,function_call");
    EXPECT(r.text_deltas == 0);
  }
  {
    // Text after a call opens a new message item; the whitespace before it is the separator.
    auto r = run_items(exec_only, false, "First.\n\n" + exec_call + "\n\nThen this.");
    EXPECT(r.orphan_deltas == 0 && r.consistent);
    EXPECT(types_of(r.output) == "message,function_call,message");
    if (r.output.size() == 3) {
      EXPECT(r.output[0]["content"][0]["text"] == "First.\n\n");
      EXPECT(r.output[2]["content"][0]["text"] == "Then this.");
      EXPECT(r.output[0]["id"] != r.output[2]["id"]);
    }
    EXPECT(r.text_deltas == static_cast<int>(std::string("First.\n\nThen this.").size()));
  }
  {
    // Reasoning, then text, then a call, then whitespace: reasoning, message, call.
    auto r = run_items(exec_only, true, "Think.\n</think>\n\nNow.\n" + exec_call + "\n");
    EXPECT(r.orphan_deltas == 0 && r.consistent);
    EXPECT(types_of(r.output) == "reasoning,message,function_call");
  }
  {
    // A custom tool's call keeps its events; the "\n" after it opens nothing.
    auto r = run_items(exec_only, false, exec_call + "\n", {"exec"});
    EXPECT(r.orphan_deltas == 0 && r.consistent);
    EXPECT(types_of(r.output) == "custom_tool_call");
  }
  {
    // Plain text only: one message, unchanged.
    auto r = run_items(exec_only, false, "\n\nJust text.\n");
    EXPECT(r.orphan_deltas == 0 && r.consistent);
    EXPECT(types_of(r.output) == "message" && r.output[0]["content"][0]["text"] == "\n\nJust text.\n");
  }
}

// Structured output stage 4: the request fields each route reads (enforcement is structured_tests').
static void test_structured_fields() {
  namespace rs = ragon::serve;
  const std::string msgs = R"("messages":[{"role":"user","content":"hi"}],)";
  const std::string tools = R"("tools":[{"type":"function","function":{"name":"a","parameters":{"type":"object"}}},
    {"type":"function","function":{"name":"b","parameters":{"type":"object"}}}])";
  auto chat = [&](const std::string& extra) { return rs::parse_request(json::parse("{" + msgs + extra + "}"), true); };
  rs::Request r = chat(tools);
  EXPECT(!r.tool_choice_required && r.tool_choice_named.empty() && r.parallel_tool_calls && r.response_format.is_null());
  r = chat(tools + R"(,"tool_choice":"required","parallel_tool_calls":false)");
  EXPECT(r.tool_choice_required && !r.parallel_tool_calls && r.tools.size() == 2);
  r = chat(tools + R"(,"tool_choice":{"type":"function","function":{"name":"b"}})");
  EXPECT(r.tool_choice_named == "b" && r.tools.size() == 1 && r.tools[0]["function"]["name"] == "b");
  r = chat(tools + R"(,"parallel_tool_calls":"no")");  // not a boolean: the default
  EXPECT(r.parallel_tool_calls);
  r = chat(R"("response_format":{"type":"json_object"},"stream":false)");
  EXPECT(r.response_format["type"] == "json_object" && r.response_format_param == "response_format.json_schema.schema");
  // Completions read response_format too.
  r = rs::parse_request(json::parse(R"({"prompt":"hi","response_format":{"type":"json_schema",
    "json_schema":{"name":"x","schema":{"type":"object"}}}})"), false);
  EXPECT(r.response_format["type"] == "json_schema" && r.response_format["json_schema"]["schema"]["type"] == "object");
  r = rs::parse_request(json::parse(R"({"prompt":"hi","response_format":{"type":"text"}})"), false);
  EXPECT(r.response_format.is_null());
  // Responses: text.format is flat; tool_choice in both shapes; a custom tool's grammar format keeps its body index.
  r = rs::parse_responses_request(json::parse(R"({"input":"hi","text":{"format":{"type":"json_schema","name":"x",
    "strict":true,"schema":{"type":"object"}}}})"));
  EXPECT(r.response_format["type"] == "json_schema" && r.response_format["json_schema"]["schema"]["type"] == "object" &&
         r.response_format_param == "text.format.schema");
  r = rs::parse_responses_request(json::parse(R"({"input":"hi","text":{"format":{"type":"json_object"}}})"));
  EXPECT(r.response_format["type"] == "json_object" && r.response_format_param == "text.format.schema");
  r = rs::parse_responses_request(json::parse(R"({"input":"hi","text":{"format":{"type":"text"}}})"));
  EXPECT(r.response_format.is_null());
  const std::string rtools = R"("tools":[{"type":"function","name":"shell","parameters":{"type":"object"}},
    {"type":"custom","name":"apply_patch","format":{"type":"grammar","syntax":"lark","definition":"start: \"x\""}},
    {"type":"custom","name":"note"}])";
  r = rs::parse_responses_request(json::parse("{\"input\":\"hi\"," + rtools + ",\"parallel_tool_calls\":false}"));
  EXPECT(r.tools.size() == 3 && !r.parallel_tool_calls && r.custom_formats.size() == 1);
  EXPECT(r.custom_formats[0].name == "apply_patch" && r.custom_formats[0].syntax == "lark" &&
         r.custom_formats[0].definition == "start: \"x\"" && r.custom_formats[0].index == 1);
  r = rs::parse_responses_request(json::parse("{\"input\":\"hi\"," + rtools + R"(,"tool_choice":{"type":"custom","name":"apply_patch"}})"));
  EXPECT(r.tool_choice_named == "apply_patch" && r.tools.size() == 1);
  r = rs::parse_responses_request(json::parse("{\"input\":\"hi\"," + rtools + R"(,"tool_choice":{"type":"function","name":"shell"}})"));
  EXPECT(r.tool_choice_named == "shell" && r.tools.size() == 1);
  r = rs::parse_responses_request(json::parse("{\"input\":\"hi\"," + rtools + R"(,"tool_choice":"none"})"));
  EXPECT(r.tools.empty() && r.custom_formats.empty());
}

// `ignore_eos` (API §3): absent or null is off and changes nothing else; true needs a cap and no structured output; any
// other value is a 400. Chat and completions read it.
static void test_ignore_eos() {
  namespace rs = ragon::serve;
  const std::string msgs = R"("messages":[{"role":"user","content":"hi"}])";
  auto chat = [&](const std::string& extra) { return rs::parse_request(json::parse("{" + msgs + extra + "}"), true); };
  auto refused = [&](const std::string& extra) {
    try {
      chat(extra);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  EXPECT(!chat("").ignore_eos);
  EXPECT(!chat(R"(,"ignore_eos":null,"max_tokens":8)").ignore_eos);
  EXPECT(!chat(R"(,"ignore_eos":false)").ignore_eos);  // false needs no cap
  {  // Fit's writing request, as the card sends it
    const rs::Request r = chat(R"(,"max_tokens":256,"temperature":0,"stream":true,"stream_options":{"include_usage":true},
      "chat_template_kwargs":{"enable_thinking":false},"ignore_eos":true)");
    const rs::Request plain = chat(R"(,"max_tokens":256,"temperature":0,"stream":true,"stream_options":{"include_usage":true},
      "chat_template_kwargs":{"enable_thinking":false})");
    EXPECT(r.ignore_eos && r.max_tokens == 256 && r.include_usage && r.stream && !r.reasoning);
    EXPECT(!plain.ignore_eos && plain.prompt_text == r.prompt_text && plain.sampling.temperature == r.sampling.temperature);
  }
  EXPECT(chat(R"(,"ignore_eos":true,"max_completion_tokens":128)").ignore_eos);
  EXPECT(refused(R"(,"ignore_eos":"true","max_tokens":8)"));
  EXPECT(refused(R"(,"ignore_eos":1,"max_tokens":8)"));
  EXPECT(refused(R"(,"ignore_eos":true)"));  // no cap: it would run to the end of the context
  EXPECT(refused(R"(,"ignore_eos":true,"max_tokens":0)"));
  EXPECT(refused(R"(,"ignore_eos":true,"max_tokens":8,"response_format":{"type":"json_object"})"));
  const std::string tools = R"(,"tools":[{"type":"function","function":{"name":"a","parameters":{"type":"object"}}}])";
  EXPECT(refused(tools + R"(,"ignore_eos":true,"max_tokens":8,"tool_choice":"required")"));
  EXPECT(refused(tools + R"(,"ignore_eos":true,"max_tokens":8,"tool_choice":{"type":"function","function":{"name":"a"}})"));
  EXPECT(refused(tools + R"(,"ignore_eos":true,"max_tokens":8,"parallel_tool_calls":false)"));
  EXPECT(!refused(tools + R"(,"ignore_eos":true,"max_tokens":8)"));  // tool_choice auto is not constrained
  EXPECT(!refused(R"(,"ignore_eos":true,"max_tokens":8,"response_format":{"type":"text"})"));
  const rs::Request c = rs::parse_request(json::parse(R"({"prompt":"hi","ignore_eos":true,"max_tokens":4})"), false);
  EXPECT(c.ignore_eos && c.max_tokens == 4);
}

// Which stop string ended the text: of those complete, the one that starts first, then the first in the list.
static void test_matched_stop() {
  using ragon::serve::StopScanner;
  auto matched = [](const std::vector<std::string>& stops, const std::string& text) {
    StopScanner whole(stops), bytes(stops);
    whole.push(text);
    for (char c : text) bytes.push(std::string(1, c));
    EXPECT(whole.stopped() == !whole.matched().empty());
    EXPECT(bytes.stopped() == whole.stopped());
    return whole.matched();
  };
  EXPECT(matched({"later", "now"}, "stop now, not later") == "now");
  EXPECT(matched({"now", "now,"}, "stop now, not later") == "now");
  EXPECT(matched({"now,", "now"}, "stop now, not later") == "now,");
  EXPECT(matched({"", "never"}, "stop now") == "");
  EXPECT(matched({}, "stop now") == "");
}

// `continue_final_message`: the prompt ends in the last assistant turn's own text, exactly as given, with its thinking
// span closed and the output not read as reasoning; without the field the prompt is unchanged.
static void test_continue_final() {
  using ragon::serve::parse_request;
  const json user = {{"role", "user"}, {"content", "Count."}};
  auto body = [&](const json& last, const json& more = json::object()) {
    json b = {{"messages", json::array({user, last})}};
    b.update(more);
    return b;
  };
  auto ends = [](const std::string& s, const std::string& tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
  };
  const json on = {{"continue_final_message", true}};
  const json turn = {{"role", "assistant"}, {"content", "One, two, "}};
  const std::string head = "<|im_start|>user\nCount.<|im_end|>\n<|im_start|>assistant\n<think>\n";
  const auto r = parse_request(body(turn, on), true);
  EXPECT(ends(r.prompt_text, head + "\n</think>\n\nOne, two, "));
  EXPECT(!r.reasoning);
  // Text parts, the turn's reasoning, and thinking switched off explicitly: the same shape.
  EXPECT(ends(parse_request(body({{"role", "assistant"}, {"content", json::array({{{"type", "text"}, {"text", "One, "}}})},
                                  {"reasoning_content", "Easy."}}, on), true).prompt_text,
              head + "Easy.\n</think>\n\nOne, "));
  json off = on;
  off["enable_thinking"] = false;
  EXPECT(ends(parse_request(body(turn, off), true).prompt_text, head + "\n</think>\n\nOne, two, "));
  // Without the field, or with false or null, the turn is one more user message and the model thinks.
  const auto plain = parse_request(body(turn), true);
  EXPECT(ends(plain.prompt_text, "<|im_start|>user\nOne, two,<|im_end|>\n<|im_start|>assistant\n<think>\n"));
  EXPECT(plain.reasoning);
  for (const json& v : {json(false), json()})
    EXPECT(parse_request(body(turn, {{"continue_final_message", v}}), true).prompt_text == plain.prompt_text);
  auto refused = [&](const json& b) {
    try {
      parse_request(b, true);
    } catch (const std::invalid_argument& e) {
      return std::string(e.what()).find("continue_final_message") != std::string::npos;
    }
    return false;
  };
  const json call = {{"id", "c"}, {"type", "function"}, {"function", {{"name", "f"}, {"arguments", "{}"}}}};
  EXPECT(refused(body(user, on)));
  EXPECT(refused(body({{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({call})}}, on)));
  EXPECT(refused(body(turn, {{"continue_final_message", 1}})));
  EXPECT(refused(body(turn, {{"continue_final_message", true}, {"response_format", {{"type", "json_object"}}}})));
}

static void test_responses_thinking_budget() {
  using namespace ragon::serve;
  for (const json& budget : std::vector<json>{nullptr, 0, 7, 2147483648LL, -1, 1.5, "low", true}) {
    for (bool thinking : {true, false}) {
      json chat = {{"messages", {{{"role", "user"}, {"content", "hi"}}}},
                   {"chat_template_kwargs", {{"enable_thinking", thinking}}}, {"thinking_token_budget", budget}};
      json resp = {{"input", "hi"}, {"reasoning", {{"effort", thinking ? "medium" : "none"}}},
                   {"thinking_token_budget", budget}};
      auto outcome = [](auto parse) -> json {
        try {
          const Request r = parse();
          return {r.reasoning, r.thinking_budget};
        } catch (const std::invalid_argument& e) {
          return e.what();
        }
      };
      EXPECT(outcome([&] { return parse_request(chat, true); }) ==
             outcome([&] { return parse_responses_request(resp); }));
    }
  }
  EXPECT(parse_responses_request({{"input", "hi"}}).thinking_budget == -1);
  try {
    parse_responses_request({{"input", "hi"}, {"thinking_token_budget", 1}, {"ignore_eos", true}});
    EXPECT(false);
  } catch (const std::invalid_argument& e) {
    EXPECT(std::string(e.what()) == "ignore_eos cannot be combined with thinking_token_budget");
  }
}

static void test_thinking_budget_field() {
  using ragon::serve::parse_request;
  auto body = [](const json& more) {
    json b = {{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}};
    b.update(more);
    return b;
  };
  EXPECT(parse_request(body(json::object()), true).thinking_budget == -1);
  EXPECT(parse_request(body({{"thinking_token_budget", nullptr}}), true).thinking_budget == -1);
  EXPECT(parse_request(body({{"thinking_token_budget", 0}}), true).thinking_budget == 0);
  EXPECT(parse_request(body({{"thinking_token_budget", 1024}}), true).thinking_budget == 1024);
  auto refused = [&](const json& more) {
    try {
      parse_request(body(more), true);
    } catch (const std::invalid_argument& e) {
      return std::string(e.what()).find("thinking_token_budget") != std::string::npos;
    }
    return false;
  };
  EXPECT(refused({{"thinking_token_budget", -1}}));
  EXPECT(refused({{"thinking_token_budget", 1.5}}));
  EXPECT(refused({{"thinking_token_budget", "low"}}));
  EXPECT(refused({{"thinking_token_budget", 8}, {"ignore_eos", true}, {"max_tokens", 9}}));
}

// `tool_stream`: whatever the block and however it is cut, a call's pieces join to the arguments the whole call has,
// under one name and index; text that is no call stays text; the string values go out before the call ends.
static void test_tool_stream() {
  using ragon::serve::parse_request;
  const json properties = {{"path", {{"type", "string"}}}, {"text", {{"type", "string"}}},
                           {"count", {{"type", "integer"}}}, {"edits", {{"type", "array"}}},
                           {"any", json::object()}};
  const json tools = json::array(
      {{{"type", "function"}, {"function", {{"name", "write"}, {"parameters", {{"properties", properties}}}}}}});
  struct Joined {
    std::string content;
    std::vector<ragon::serve::ToolCall> calls;
    int last = 0, pieces = 0;
    bool ok = true;
  };
  auto run = [&](const std::string& text, auto cut, std::string why = "stop") {
    OutputParser p(false, tools, true);
    Joined j;
    auto add = [&](const OutputParser::Delta& d) {
      j.content += d.content;
      j.ok = j.ok && d.tool_calls.empty();
      for (const auto& c : d.call_pieces) {
        ++j.pieces;
        if (!c.name.empty()) j.calls.push_back({c.name, ""});
        j.ok = j.ok && c.index == static_cast<int>(j.calls.size()) - 1 && j.last <= c.index;
        if (j.calls.empty()) continue;
        j.calls.back().arguments += c.arguments;
        j.last += c.last;
      }
    };
    for (size_t at = 0; at < text.size();) {
      size_t n = std::min<size_t>(cut(), text.size() - at);
      while (at + n < text.size() && (static_cast<unsigned char>(text[at + n]) & 0xC0) == 0x80) ++n;  // whole characters
      add(p.push(text.substr(at, n)));
      at += n;
    }
    add(p.finish(why));
    return j;
  };
  auto call = [](const std::string& body) { return "<tool_call>\n<function=write>\n" + body + "</function>\n</tool_call>"; };
  auto param = [](const std::string& name, const std::string& value) {
    return "<parameter=" + name + ">\n" + value + "\n</parameter>\n";
  };
  const std::vector<std::string> texts = {
      call(param("path", "a.txt") + param("text", "line \"1\"\n\tline 2 é 長\n\n")),
      "Now.\n\n" + call(param("count", " 3 ") + param("edits", "[{\"a\": 1.50}, \"</b>\"]")) + "\n" + call(param("path", "b")),
      call(""), call(param("path", "")), call(param("path", "\n")), call(param("path", "\n\n\n")),
      call(param("count", "three") + param("any", "{\"k\": [1, 2]}") + param("undeclared", "7")),
      call(param("text", "if (a </parameter && b <parameter=x> \n<param </funct <tool_call> <")),
      call(param("text", "</function> inside")),                                    // the tag as part of a value
      call("<parameter=path>\nleft open\n<parameter=text>\nnext\n</parameter>\n"),  // a value left open
      call("<parameter=path>\n<parameter=text>\nnext\n</parameter>\n"),              // an empty one left open
      call("<parameter=text>\nleft open\n"), call("<parameter=path>a.txt</parameter>"),
      "<tool_call><function=write><parameter=path>x</parameter></function>",       // ended before </tool_call>
      "<tool_call>\n<parameter=write>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>",  // the loose form
      "<tool_call>\n<function=function_name>\n</function>\n</tool_call> is the format",
      "```\n" + call(param("path", "a")) + "\n```\nand " + call(param("path", "b")),
      "a <tool_call> in prose"};
  unsigned seed = 7;
  auto rnd = [&](unsigned n) { return seed = seed * 1103515245u + 12345u, (seed >> 16) % n; };
  auto same = [&](const std::string& text) {
    OutputParser p(false, tools);
    const OutputParser::Delta whole = feed(p, text);
    bool ok = true;
    for (int trial = 0; trial < 12; ++trial) {
      const unsigned most = trial == 0 ? 1 : trial == 1 ? 100000 : 2 + trial * 2;
      const Joined j = run(text, [&] { return trial < 2 ? most : 1 + rnd(most); });
      ok = ok && j.ok && j.calls.size() == whole.tool_calls.size() && j.last == static_cast<int>(j.calls.size());
      for (size_t i = 0; ok && i < j.calls.size(); ++i)
        ok = j.calls[i].name == whole.tool_calls[i].name && j.calls[i].arguments == whole.tool_calls[i].arguments;
      // Blank text beside a call goes or stays with how the text was cut, as without the field.
      auto dense = [](std::string s) {
        s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); }), s.end());
        return s;
      };
      ok = ok && dense(j.content) == dense(whole.content);
    }
    if (!ok) std::printf("tool_stream differs on: %s\n", text.c_str());
    return ok;
  };
  for (const std::string& t : texts) EXPECT(same(t));
  // Values put together at random from the pieces that matter to the parser.
  const std::vector<std::string> bits = {"\n", "\n", "a", "\"", "\\", "é", "<", "</", "</parameter", "</parameter>",
                                         "\n<parameter=", "<parameter=text>", "</function>", "</function", "</tool_call", "</tool_call>", "> "};
  int differ = 0;
  for (int trial = 0; trial < 4000; ++trial) {
    std::string value;
    for (unsigned n = rnd(7); n > 0; --n) value += bits[rnd(static_cast<unsigned>(bits.size()))];
    const std::string text = call("<parameter=path>\n" + value + (rnd(3) ? "\n</parameter>\n" : "\n"));
    OutputParser p(false, tools);
    const auto calls = feed(p, text).tool_calls;
    if (calls.empty() || count_of(text, "<parameter=") > 1) continue;  // a parameter twice: compared below
    differ += !same(text);
  }
  EXPECT(differ == 0);
  // A parameter written twice is twice in the pieces; what a reader keeps is the whole call's.
  const std::string twice = call(param("path", "a") + param("path", "b"));
  const Joined j = run(twice, [] { return 3u; });
  OutputParser whole(false, tools);
  EXPECT(j.calls.size() == 1 && json::parse(j.calls[0].arguments) == json::parse(feed(whole, twice).tool_calls[0].arguments));
  // The text goes out as it comes: the name, then the value, long before the end.
  OutputParser p(false, tools, true);
  EXPECT(p.push("<tool_call>\n<function=write>").call_pieces.at(0).name == "write");
  EXPECT(p.push("\n<parameter=text>\nHello").call_pieces.at(0).arguments == "\"text\":\"Hello");
  EXPECT(p.push(" world\n").call_pieces.at(0).arguments == " world");
  EXPECT(p.push("again").call_pieces.at(0).arguments == "\\nagain");
  // An answer cut inside the call leaves it unfinished: its JSON is not closed and it does not count as a call.
  std::string why = "length";
  const auto cut = p.finish(why);
  EXPECT(cut.content.empty() && std::none_of(cut.call_pieces.begin(), cut.call_pieces.end(), [](const auto& c) { return c.last; }));
  // Until its end a call's pieces are no JSON, so no client can take a cut call for a whole one: cut at every byte, right
  // after its name and inside values that quote the tags too. `end`: where the call has ended.
  const std::vector<std::string> quoting = {
      param("text", "document mentions </function> and more words"), param("path", "a </function>") + param("text", "b"),
      param("text", "echo '</tool_call>' > f"), param("text", "x </function> y </tool_call> z </function>"),
      param("edits", "[\"</function>\", {\"k\": \"</tool_call>\"}, 1]"), param("count", "3"), "",
      param("text", "echo '</function></tool_call>' > f"), param("text", "ends with </function>\n</tool_call>"),
      param("text", "a </function>\n</tool_call>\n<tool_call>\n<function=b>\n</function>\n</tool_call> c </tool_call>"),
      param("text", "a </function></tool_call> <tool_call><function=b> c"), "<parameter=text>x</function></tool_call></parameter>"};
  for (const std::string& body : quoting) {
    const std::string text = call(body);
    const size_t end = text.size() - std::string("\n</tool_call>").size();
    for (size_t n = 0; n <= text.size(); ++n)
      for (const unsigned step : {1u, 100000u}) {
        const Joined at = run(text.substr(0, n), [&] { return step; }, "length");
        const bool whole_call = n >= end;
        EXPECT(at.last == whole_call);
        if (!at.calls.empty()) EXPECT(json::accept(at.calls[0].arguments) == whole_call);
      }
  }
  // Whole calls keep the same rule at every cut: a call only once it has ended, with its whole argument, and nothing of
  // an unfinished one is text. (`<tool_call>` is one token, so no answer ends inside it.)
  const std::string marker = "<tool_call>";
  for (const std::string& body : quoting) {
    const std::string text = call(body), before = "Prose first.\n";
    const size_t end = text.size() - std::string("\n</tool_call>").size();
    for (size_t n = marker.size(); n <= text.size(); ++n) {
      OutputParser cut_at(false, tools);
      const auto d = feed(cut_at, before + text.substr(0, n), "length");
      EXPECT(d.tool_calls.size() == (n >= end ? 1u : 0u));
      if (!d.tool_calls.empty()) EXPECT(d.tool_calls[0].arguments == run(text, [] { return 3u; }).calls.at(0).arguments);
      EXPECT(d.content == before);
    }
  }
  // A quoted tag stays part of the value; so does everything after one in a value without its end tag.
  const auto arguments = [&](const std::string& body) {
    const Joined all = run(call(body), [] { return 3u; });
    return all.calls.size() == 1 && all.last == 1 ? json::parse(all.calls[0].arguments) : json();
  };
  EXPECT(arguments(quoting[2]) == json({{"text", "echo '</tool_call>' > f"}}));
  EXPECT(arguments(quoting[3]) == json({{"text", "x </function> y </tool_call> z </function>"}}));
  EXPECT(arguments(quoting[7]) == json({{"text", "echo '</function></tool_call>' > f"}}));
  EXPECT(arguments(quoting[8]) == json({{"text", "ends with </function>\n</tool_call>"}}));
  EXPECT(arguments(quoting[9]) ==
         json({{"text", "a </function>\n</tool_call>\n<tool_call>\n<function=b>\n</function>\n</tool_call> c </tool_call>"}}));
  // A last value the model left open ends with the call when the answer stops there by itself or goes on with further
  // calls, and keeps every tag it quotes. Cut there, or followed by anything else, it may be the middle of the value.
  const std::string open_value = "<tool_call>\n<function=write>\n<parameter=text>\nsays </function> once\n</function>\n</tool_call>",
                    next = "\n" + call(param("path", "b")), bare = "\n<tool_call>\n<function=write>\n</function>\n</tool_call>";
  struct Read { std::string text, why; std::vector<std::string> arguments; };
  const std::string says = "{\"text\":\"says </function> once\"}", b = "{\"path\":\"b\"}";
  const std::string lookup = "<tool_call><function=lookup><parameter=key>", close = "</function></tool_call>";
  const std::string quoted = "alpha" + close + "<tool_call><function=lookup><parameter=unfinished",
                    example = "documentation: " + close + " <tool_call><function=example><parameter= (unfinished example",
                    line_break = "alpha" + close + "<tool_call><function=lookup><parameter=unfinished\nname>";
  const auto key = [](const std::string& value) { return json({{"key", value}}).dump(); };
  for (const Read& read : {Read{lookup + quoted + "</parameter>", "length", {}},
                           Read{lookup + quoted + "</parameter>" + close, "stop", {key(quoted)}},
                           Read{lookup + example + "</parameter>" + close, "stop", {key(example)}},
                           Read{lookup + line_break + "</parameter>" + close, "stop", {key(line_break)}},
                           Read{open_value, "stop", {says}}, Read{open_value + " \n", "stop", {says}},
                           Read{open_value, "length", {}}, Read{open_value, "repetition", {}},
                           Read{open_value + next, "stop", {says, b}}, Read{open_value + next, "length", {says, b}},
                           Read{open_value + bare, "stop", {says, "{}"}}, Read{open_value + bare, "length", {}},
                           Read{open_value + bare + next, "length", {says, "{}", b}},
                           Read{open_value + "\n" + open_value, "stop", {says, says}},
                           Read{open_value + "\n" + open_value, "length", {}},
                           Read{open_value + "\n" + open_value + " and more", "stop", {}},
                           Read{open_value + " and more", "stop", {}},
                           Read{open_value + next.substr(0, next.find("</parameter>")), "length", {}}}) {
    for (size_t split = 0; split <= read.text.size(); ++split) {
      for (bool pieces : {false, true}) {
        OutputParser p(false, tools, pieces);
        std::string why = read.why, argument, name;
        std::vector<std::string> got;
        const std::string expected_name = read.text.starts_with(lookup) ? "lookup" : "write";
        for (const auto& delta : {p.push(read.text.substr(0, split)), p.push(read.text.substr(split)), p.finish(why)}) {
          for (const auto& c : delta.tool_calls) {
            EXPECT(c.name == expected_name);
            got.push_back(c.arguments);
          }
          for (const auto& piece : delta.call_pieces) {
            if (!piece.name.empty()) name = piece.name;
            argument += piece.arguments;
            if (piece.last) {
              EXPECT(name == expected_name);
              got.push_back(argument);
              argument.clear();
            }
          }
        }
        EXPECT(got == read.arguments);
      }
    }
    OutputParser p(false, tools);
    std::vector<std::string> got, pieces;
    for (const auto& c : feed(p, read.text, read.why).tool_calls) got.push_back(c.arguments);
    EXPECT(got == read.arguments);
    for (const unsigned step : {1u, 5u, 100000u}) {
      const Joined j = run(read.text, [&] { return step; }, read.why);
      pieces.clear();
      for (int i = 0; i < j.last; ++i) pieces.push_back(j.calls[i].arguments);
      EXPECT(pieces == read.arguments);
    }
  }
  for (const std::string open : {"<function=write>\n<parameter=path>\nno end tags</tool_call>",
                                 "<parameter=write>\n<parameter=text>\nsays </function> here"}) {
    const Joined none = run("<tool_call>\n" + open, [] { return 2u; });
    EXPECT(none.last == 0 && (none.calls.empty() || !json::accept(none.calls[0].arguments)));
    OutputParser p(false, tools);
    EXPECT(feed(p, "<tool_call>\n" + open).tool_calls.empty());
  }
  // Why the answer ended decides about the text a call may have begun with, and an answer that stopped inside a call
  // does not end as a finished one. A name that is no call's stays text either way.
  const std::string first = call(param("path", "b"));
  struct Stop { std::string text, content; size_t calls; bool malformed; };
  for (const Stop& stop : {Stop{"The marker is <tool_call>", "The marker is <tool_call>", 0, false},
                           Stop{"The marker is <tool_call>\n<func", "The marker is <tool_call>\n<func", 0, false},
                           Stop{"<tool_call>\n<parameter=text>\nx", "<tool_call>\n<parameter=text>\nx", 0, false},
                           Stop{"Now.\n<tool_call>\n<function=wri", "Now.\n", 0, true},
                           Stop{"Now.\n<tool_call>\n<function=write>\n<parameter=text>\nhalf", "Now.\n", 0, true},
                           Stop{"<tool_call>\n<parameter=write>\n<parameter=text>\nhalf", "", 0, true},
                           Stop{first + "\n<tool_call>\n<function=write>\n<parameter=text>\nhalf", "", 1, true},
                           Stop{first, "", 1, false}, Stop{"Done.", "Done.", 0, false}})
    for (const std::string end : {"stop", "length", "repetition"})
      for (const bool pieces : {false, true}) {
        OutputParser p(false, tools, pieces);
        const OutputParser::Delta d = p.push(stop.text);
        std::string why = end;
        const OutputParser::Delta rest = p.finish(why);
        size_t calls = d.tool_calls.size() + rest.tool_calls.size();
        for (const auto* part : {&d, &rest})
          for (const auto& c : part->call_pieces) calls += c.last;
        EXPECT(calls == stop.calls);
        EXPECT(why == (end != "stop" ? end : stop.malformed ? "malformed_tool_call" : stop.calls > 0 ? "tool_calls" : "stop"));
        if (end == "stop") EXPECT(d.content + rest.content == stop.content);
      }
  // The field: chat only, a boolean.
  json body = {{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}};
  EXPECT(!parse_request(body, true).tool_stream);
  body["tool_stream"] = true;
  EXPECT(parse_request(body, true).tool_stream);
  body["tool_stream"] = "yes";
  bool refused = false;
  try {
    parse_request(body, true);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  EXPECT(refused);
}

// `tool_stream`: an array or object goes out as it is written, byte for byte what the whole call has; one that is not
// JSON after all reads as the string the whole call has.
static void test_tool_stream_json() {
  const json tools = json::parse(
      R"([{"type":"function","function":{"name":"f","parameters":{"properties":{"v":{"type":"array"},"any":{}}}}}])");
  const std::string head = "<tool_call><function=f><parameter=v>\n", tail = "\n</parameter></function></tool_call>";
  auto next = [](OutputParser& p, const std::string& text) {
    std::string out;
    for (const auto& c : p.push(text).call_pieces) out += c.arguments;
    return out;
  };
  {
    OutputParser p(false, tools, true);
    EXPECT(next(p, head) == "{\"v\":");
    EXPECT(next(p, "[1,") == "[1,");
    EXPECT(next(p, " 2, ") == "2,");
    EXPECT(next(p, "{\"path\": \"a/b") == "{\"path\":\"a/b");
    EXPECT(next(p, " c\\u00") == " c");
    EXPECT(next(p, "e9\\\\\"}, tr") == "é\\\\\"},");
    EXPECT(next(p, "ue, 1.5") == "true,");
    EXPECT(next(p, "0]") == "1.5]");
    EXPECT(next(p, tail) == "}");
  }
  {
    OutputParser p(false, tools, true);
    EXPECT(next(p, head + "[1, {'a") == "{\"v\":[1,{}],\"v\":\"[1, {'a");
    EXPECT(next(p, "': 2}]") == "': 2}]");
    EXPECT(next(p, tail) == "\"}");
  }
  {  // a scalar is read where it stands: the byte-order mark that may start a document refuses the value at once
    OutputParser p(false, tools, true);
    EXPECT(next(p, head + "[1,\xEF\xBB\xBF" "2,") == "{\"v\":[1,null],\"v\":\"[1,\xEF\xBB\xBF" "2,");
    EXPECT(next(p, "3]" + tail) == "3]\"}");
  }
  unsigned seed = 11;
  auto rnd = [&](unsigned n) { return seed = seed * 1103515245u + 12345u, (seed >> 16) % n; };
  const std::vector<std::string> blanks = {"", "", " ", "\n", "\t "},
      strings = {"", "a", "é 長", "\\n", "\\\"", "\\\\", "\\/", "\\u00e9", "\\u0001", "\\ud83d\\ude00", "[,]}:", "</b>", "<param", "\xf0\x9f\x98\x80"},
      scalars = {"0", "-1", "1.50", "2e3", "1E-7", "18446744073709551615", "123456789012345678901234567890", "true", "false", "null"},
      noise = {"[", "]", "{", "}", ",", ":", "\"", "\\", "'", "x", "1", "1e999", "\\ud83d", "\\u12", "\n", " "};
  auto blank = [&] { return blanks[rnd(5)]; };
  auto quoted = [&] {
    std::string s = "\"";
    for (unsigned n = rnd(4); n > 0; --n) s += strings[rnd(static_cast<unsigned>(strings.size()))];
    return s + "\"";
  };
  std::function<std::string(int)> value = [&](int depth) -> std::string {
    const unsigned kind = depth == 0 ? rnd(2) : rnd(4);
    if (depth >= 4 || kind >= 2) return kind % 2 ? quoted() : scalars[rnd(static_cast<unsigned>(scalars.size()))];
    std::string s = kind ? "{" : "[";
    for (unsigned i = 0, n = rnd(4); i < n; ++i)
      s += (i ? "," : "") + blank() + (kind ? "\"k" + std::to_string(i) + "\"" + blank() + ":" + blank() : "") + value(depth + 1) + blank();
    return s + blank() + (kind ? "}" : "]");
  };
  int differ = 0, valid = 0, broken = 0;
  for (int trial = 0; trial < 20000; ++trial) {
    std::string text = value(0);
    const bool spoil = trial % 2;
    if (spoil) {
      size_t at = rnd(static_cast<unsigned>(text.size() + 1));
      while (at < text.size() && (static_cast<unsigned char>(text[at]) & 0xC0) == 0x80) ++at;
      if (rnd(3)) text.insert(at, noise[rnd(static_cast<unsigned>(noise.size()))]);
      else text.resize(at);
    }
    const std::string all = (rnd(2) ? head : "<tool_call><function=f><parameter=any>") + text + tail;
    OutputParser whole(false, tools), pieces(false, tools, true);
    const std::string want = feed(whole, all).tool_calls.at(0).arguments;
    std::string got;
    const unsigned most = 1 + rnd(12);
    for (size_t at = 0; at < all.size();) {
      size_t n = std::min<size_t>(1 + rnd(most), all.size() - at);
      while (at + n < all.size() && (static_cast<unsigned char>(all[at + n]) & 0xC0) == 0x80) ++n;
      got += next(pieces, all.substr(at, n));
      at += n;
    }
    const bool is_json = json::accept(text);
    (is_json ? valid : broken) += 1;
    // A spoiled text may repeat a key and stay JSON, or be cut to a scalar: equal as read, not in its bytes.
    const bool same = is_json && !spoil ? got == want : json::accept(got) && json::parse(got) == json::parse(want);
    if (!same && differ++ < 5) std::printf("tool_stream JSON differs: %s\n  %s\n  %s\n", text.c_str(), got.c_str(), want.c_str());
  }
  EXPECT(differ == 0 && valid > 9000 && broken > 4000);
}

// Any bytes, cut anywhere: a streamed value is the whole call's, in type and content. Every text comes whole and in two
// parts cut at every byte, through the scanner that keeps characters whole, as the server passes text on.
static void test_tool_stream_bytes() {
  const json tools = json::parse(
      R"([{"type":"function","function":{"name":"f","parameters":{"properties":{"v":{"type":"array"},"s":{"type":"string"},"any":{}}}}}])");
  const std::string tail = "\n</parameter></function></tool_call>";
  int differ = 0, arrays = 0, strings = 0;
  auto same = [&](const std::string& name, const std::string& value) {
    const std::string head = "<tool_call><function=f><parameter=" + name + ">\n", all = head + value + tail;
    OutputParser p(false, tools);
    const json want = json::parse(feed(p, all).tool_calls.at(0).arguments);
    (want.at(name).is_string() ? strings : arrays) += 1;
    for (size_t cut = head.size(); cut <= head.size() + value.size() + 1; ++cut) {
      ragon::serve::StopScanner characters({});
      OutputParser pieces(false, tools, true);
      std::string got;
      auto take = [&](const std::string& text) {
        for (const auto& c : pieces.push(text).call_pieces) got += c.arguments;
      };
      take(characters.push(all.substr(0, cut)));
      take(characters.push(all.substr(cut)));
      const bool ok = json::accept(got) && json::parse(got) == want;
      if (!ok && differ++ < 8)
        std::printf("tool_stream bytes differ at %zu: %s\n  %s\n  %s\n", cut - head.size(), json(value).dump(-1, ' ', true, json::error_handler_t::replace).c_str(),
                    json(got).dump(-1, ' ', true, json::error_handler_t::replace).c_str(), want.dump(-1, ' ', true).c_str());
    }
    return want.at(name);
  };
  const std::string bom = "\xEF\xBB\xBF", nul(1, '\0');
  const std::vector<std::string> refused = {"[1," + bom + "2]", "[" + bom + "1]", "{\"a\":" + bom + "true}", "[42" + nul + "oops]", "[42" + nul,
                                            "[1," + nul + "2]", "[\"a" + nul + "b\"]", "[\"\xE9\x95\"]", "[1] 2", "[1]]"};
  for (const std::string& text : refused) EXPECT(same("v", text).is_string());
  // The parser of the whole value reads these: a mark before it, a NUL after it.
  for (const std::string& read : {bom + "[1,2]", "[1,2]" + nul, "[1,2] " + nul + "oops"}) EXPECT(same("v", read) == json({1, 2}));
  unsigned seed = 23;
  auto rnd = [&](unsigned n) { return seed = seed * 1103515245u + 12345u, (seed >> 16) % n; };
  const std::vector<std::string> bases = {"[1,2]", "{\"a\": true, \"b\": [null, -1.5e3]}", "[\"\\ud83d\\ude00 \xE9\x95\xB7\", {}]", " [[], \"x\"] "},
      odd = {" ", bom, nul, "\xEF", "\xBF", "\xF0\x9F\x98\x80", "\v", "\f", "\x7F", "<", "\"", "\\", "]", ",", "0"};
  for (const std::string name : {"v", "s", "any"})
    for (const std::string& base : bases)
      for (size_t at = 0; at <= base.size(); ++at) {
        same(name, base.substr(0, at));
        for (const std::string& o : odd) same(name, base.substr(0, at) + o + base.substr(at));
        for (int i = 0; i < 4; ++i) {  // random bytes put in, and one put over what is there
          std::string text = base;
          for (unsigned n = 1 + rnd(3); n > 0; --n) text.insert(at, 1, static_cast<char>(rnd(256)));
          same(name, text);
          text = base;
          if (at < text.size()) text[at] = static_cast<char>(rnd(256));
          same(name, text);
        }
      }
  std::printf("tool_stream bytes: %d arrays, %d strings\n", arrays, strings);
  EXPECT(differ == 0 && arrays > 300 && strings > 3000);
}

// Sets an environment variable of this process; a null value removes it. The Windows C runtime has no setenv.
static void set_env(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

// The on/off start options: the values they take, the environment over the option, a bad value named.
static void test_switches() {
  using ragon::serve::Switch;
  bool a = false, b = true;
  const Switch all[] = {{"--a", "RAGON_TEST_SWITCH_A", &a}, {"--b", "RAGON_TEST_SWITCH_B", &b}};
  const Switch* s = ragon::serve::find_switch(all, "--a");
  EXPECT(s == &all[0] && !ragon::serve::find_switch(all, "--c"));
  EXPECT(s->set("on") && a && s->set("off") && !a && s->set("1") && a && s->set("0") && !a);
  EXPECT(s->set("on") && !s->set("yes") && !s->set("") && a);
  EXPECT(!ragon::serve::read_switch_env(all) && a && b);
  set_env("RAGON_TEST_SWITCH_A", "off");
  EXPECT(!ragon::serve::read_switch_env(all) && !a && b);
  set_env("RAGON_TEST_SWITCH_B", "maybe");
  const char* bad = ragon::serve::read_switch_env(all);
  EXPECT(bad && std::string(bad) == "RAGON_TEST_SWITCH_B" && b);
  set_env("RAGON_TEST_SWITCH_A", nullptr);
  set_env("RAGON_TEST_SWITCH_B", nullptr);
}

// The start log says what an ordinary tools request takes; without structured output the setting does nothing.
static void test_auto_tool_grammar_line() {
  using ragon::serve::auto_tool_grammar_line;
  using ragon::serve::AutoToolGrammar;
  EXPECT(auto_tool_grammar_line(true, AutoToolGrammar::Off) ==
         "ordinary tool requests: no grammar (--auto-tool-grammar off, the default)");
  EXPECT(auto_tool_grammar_line(true, AutoToolGrammar::On) ==
         "ordinary tool requests: a grammar from <tool_call> on (--auto-tool-grammar on)");
  EXPECT(auto_tool_grammar_line(false, AutoToolGrammar::On) ==
         "ordinary tool requests: no grammar, structured output is off (--auto-tool-grammar on has no effect)");
  EXPECT(auto_tool_grammar_line(false, AutoToolGrammar::Off) ==
         "ordinary tool requests: no grammar, structured output is off (--auto-tool-grammar off)");
}

static void test_stray_think_end_line() {
  using ragon::serve::stray_think_end_line;
  EXPECT(std::string(stray_think_end_line(true)) ==
         "stray </think> with thinking off: ends the answer (--stray-think-end on)");
  EXPECT(std::string(stray_think_end_line(false)) ==
         "stray </think> with thinking off: text (--stray-think-end off, the default)");
}

static void test_late_reminders_line() {
  using ragon::serve::late_reminders_line;
  EXPECT(std::string(late_reminders_line(true)) ==
         "late instructions: a reminder in their place (--late-reminders on)");
  EXPECT(std::string(late_reminders_line(false)) ==
         "late instructions: moved to the leading system message (--late-reminders off, the default)");
}

static void test_quoted_call_in_a_sentence_stays_text() {
  const json tools = json::array({{{"name", "ping"}}});
  const std::string call = "<tool_call><function=ping></function></tool_call>";
  const std::string loose = "<tool_call><parameter=ping></function></tool_call>";
  auto check = [&](const std::string& answer, const std::string& expected_text, int expected_calls) {
    for (bool stream : {false, true}) {
      auto read = [&](const std::vector<std::string>& chunks) {
        OutputParser p(false, tools, stream);
        std::string text, why = "stop";
        int calls = 0;
        auto collect = [&](const OutputParser::Delta& delta) {
          text += delta.content;
          for (const auto& c : delta.tool_calls) {
            EXPECT(c.name == "ping" && c.arguments == "{}");
            ++calls;
          }
          for (const auto& piece : delta.call_pieces) {
            EXPECT(piece.index >= 0 && piece.index < expected_calls);
            if (!piece.name.empty()) EXPECT(piece.name == "ping");
            if (piece.last) ++calls;
          }
        };
        for (const auto& chunk : chunks) collect(p.push(chunk));
        collect(p.finish(why));
        EXPECT(text == expected_text && calls == expected_calls);
        EXPECT(why == (expected_calls ? "tool_calls" : "stop"));
      };
      read({answer});
      std::vector<std::string> bytes;
      for (char c : answer) bytes.emplace_back(1, c);
      read(bytes);
      const auto cut = answer.find("<tool_call>") + 5;
      read({answer.substr(0, cut), answer.substr(cut)});
    }
  };
  for (const auto& quote : {"The trace reads " + call + ".", "Use `" + loose + "` here.",
                            "The partial example is <tool_call><function=ping>" + std::string(".")})
    check(quote, quote, 0);
  check("The trace reads " + call + ".\n" + call, "The trace reads " + call + ".\n", 1);
  check("```ls -la```\n" + call, "```ls -la```\n", 1);
  check("An unmatched ` delimiter.\n" + call, "An unmatched ` delimiter.\n", 1);
  check("An escaped \\` delimiter.\n" + call + "`", "An escaped \\` delimiter.\n`", 1);
  for (const char* gap : {"\n", "\n\n", "\r\n\r\n"}) {  // a backtick in the call's own argument closes nothing before it
    const std::string before = std::string("The ` key.") + gap;
    check(before + "<tool_call><function=ping></function></tool_call>\nSee `b`.", before + "\nSee `b`.", 1);
  }
  check(call + loose, "", 2);
  check("Look.\n</think>" + call, "Look.\n</think>", 1);  // StrayThinkEnd sends the tag on before a call
  const std::string fenced = "```\n</think>```\n" + call + "\n```";  // the tag is code there, and closes no fence
  check(fenced, fenced, 0);
  check("Look.\n</think>```\n" + call, "Look.\n</think>```\n", 1);  // nor opens one
  check("Look.\n\r" + call, "Look.\n\r", 1);  // a lone carriage return is a blank
  check(call + "</think>" + call, "</think>", 2);
  check("Look.\n</thin" + call, "Look.\n</thin" + call, 0);
  check(call + " \t" + loose + "\nDone.", " \t\nDone.", 2);  // a blank between two calls is no prose
  check("Run it.\n \t<tool_call><function=ping></function>", "Run it.\n \t", 1);
}

int main() {
  test_quoted_call_in_a_sentence_stays_text();
  test_switches();
  test_auto_tool_grammar_line();
  test_stray_think_end_line();
  test_late_reminders_line();
  test_matched_stop();
  test_continue_final();
  test_thinking_budget_field();
  test_responses_thinking_budget();
  test_tool_stream();
  test_tool_stream_json();
  test_tool_stream_bytes();
  test_repetition();
  test_response_items();
  test_structured_fields();
  test_ignore_eos();

  {
    // P4c: X-Ragon-Share-Scope is opaque; absent or empty is the unscoped scope 0, any value a scope that is never 0.
    using ragon::serve::share_scope_of;
    auto scope = [](const char* v) { return share_scope_of(v); };
    EXPECT(scope("") == 0);
    EXPECT(scope("team-a") != 0 && scope("team-a") == scope("team-a"));
    EXPECT(scope("team-a") != scope("team-b"));
    EXPECT(scope("team-a") != scope("Team-a"));
    EXPECT((scope("x") & 1) == 1);

    // The identity both servers give a parsed request: its scope, and its thread unless the body names a session key.
    std::map<std::string, std::string> sent{{"X-Ragon-Share-Scope", "team-a"}, {"thread-id", "t1"}};
    const auto header = [&](const char* name) { return sent[name]; };
    ragon::serve::Request r, keyed;
    keyed.session_key = "k";
    identify(r, ragon::serve::identity_of(header));
    identify(keyed, ragon::serve::identity_of(header));
    EXPECT(r.share_scope == scope("team-a") && keyed.share_scope == scope("team-a"));
    EXPECT(r.session_key == ragon::thread_session_key("t1") && keyed.session_key == "k");
    sent.clear();
    ragon::serve::Request plain;
    identify(plain, ragon::serve::identity_of(header));
    EXPECT(plain.share_scope == 0 && plain.session_key.empty());
  }
  const json tools = json::parse(R"([{"type":"function","function":{"name":"shell","parameters":{"type":"object",
    "properties":{"command":{"type":"array"},"timeout_ms":{"type":"integer"},"workdir":{"type":"string"}}}}}])");
  {
    OutputParser p(true, json::array());
    auto d = feed(p, "Let me think.\n</think>\n\nThe answer is 4.");
    EXPECT(d.reasoning == "Let me think.\n");
    EXPECT(d.content == "The answer is 4.");
  }
  {
    OutputParser p(true, tools);
    auto d = feed(p,
                  "I should list files.\n</think>\n\n<tool_call>\n<function=shell>\n<parameter=command>\n[\"ls\", \"-la\"]\n"
                  "</parameter>\n<parameter=timeout_ms>\n1000\n</parameter>\n<parameter=workdir>\n/tmp\n</parameter>\n"
                  "</function>\n</tool_call>");
    EXPECT(d.reasoning == "I should list files.\n");
    EXPECT(d.content.empty());
    EXPECT(d.tool_calls.size() == 1);
    if (!d.tool_calls.empty()) {
      json args = json::parse(d.tool_calls[0].arguments);
      EXPECT(d.tool_calls[0].name == "shell");
      EXPECT(args["command"] == json::parse(R"(["ls", "-la"])"));
      EXPECT(args["timeout_ms"] == 1000);
      EXPECT(args["workdir"] == "/tmp");
    }
  }
  {
    OutputParser p(false, tools);  // thinking off: everything is content
    auto d = feed(p, "No tools needed: <tool_ca is not a tag.");
    EXPECT(d.content == "No tools needed: <tool_ca is not a tag.");
    EXPECT(d.reasoning.empty());
  }
  {
    json messages = json::parse(R"([{"role":"system","content":"Be brief."},{"role":"user","content":"hi"},
      {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"shell",
       "arguments":"{\"command\": [\"ls\"]}"}}]},{"role":"tool","tool_call_id":"c1","content":"a.txt"}])");
    ragon::ChatOptions o;
    std::string out = ragon::render_chat(messages, tools, o);
    EXPECT(out.find("<|im_start|>system\n# Tools\n\n") == 0);  // medium effort: no reasoning instructions
    EXPECT(out.find("\n\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n") != std::string::npos);
    EXPECT(out.find("<tool_call>\n<function=shell>\n<parameter=command>\n[\"ls\"]\n</parameter>\n</function>\n</tool_call><|im_end|>\n") !=
           std::string::npos);
    EXPECT(out.find("<|im_start|>user\n<tool_response>\na.txt\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n") !=
           std::string::npos);
    EXPECT(out.find("{\"type\": \"function\", \"function\": {\"name\": \"shell\"") != std::string::npos);
  }
  {
    // The Responses conversion as production does it (bench/render/render_test.py checks it on replayed
    // requests): tools dumped in production's key order, system parts as chunks of their own, assistant
    // list contents merged without a separator.
    json body = json::parse(R"({"instructions":"Base.","tools":[{"type":"function","name":"shell","description":"Run",
      "parameters":{"type":"object"},"strict":false}],"reasoning":{"effort":"none"},
      "input":[{"type":"message","role":"developer","content":[{"type":"input_text","text":"A"},{"type":"input_text","text":"B"}]},
               {"type":"message","role":"user","content":[{"type":"input_text","text":"go"}]},
               {"type":"message","role":"assistant","content":[{"type":"output_text","text":"one"}]},
               {"type":"message","role":"assistant","content":[{"type":"output_text","text":"two"}]},
               {"type":"message","role":"user","content":"next"}]})");
    const ragon::serve::Request r = ragon::serve::parse_responses_request(body);
    const std::string& t = r.prompt_text;
    EXPECT(t.find("{\"type\": \"function\", \"function\": {\"description\": \"Run\", \"name\": \"shell\", "
                  "\"parameters\": {\"type\": \"object\"}, \"strict\": false}, \"defer_loading\": null}") != std::string::npos);
    EXPECT(t.find("</IMPORTANT>\n\nBase.\n\nA\n\nB<|im_end|>") != std::string::npos);
    EXPECT(t.find("<think>\n\n</think>\n\nonetwo<|im_end|>") != std::string::npos);
    const std::string tail = "<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    EXPECT(t.size() >= tail.size() && t.compare(t.size() - tail.size(), tail.size(), tail) == 0);
  }
  {
    // API §4: a developer message added in the middle of a session stays in its place, so the prompt before it is a
    // strict prefix of the new one. The earlier prompt is compared without its generation prompt, which the next
    // request always replaces with the turn the model wrote.
    namespace rs = ragon::serve;
    const std::string generation = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    bool late_reminders = true;
    auto prompt = [&](std::initializer_list<const char*> items) {
      json body = json::parse(R"({"instructions":"Base.","reasoning":{"effort":"none"},"input":[]})");
      for (const char* i : items) body["input"].push_back(json::parse(i));
      const std::string t = rs::parse_responses_request(body, false, false, nullptr, late_reminders).prompt_text;
      EXPECT(t.size() > generation.size() && t.compare(t.size() - generation.size(), generation.size(), generation) == 0);
      return t.substr(0, t.size() - generation.size());
    };
    auto extends = [](const std::string& later, const std::string& earlier) {
      return later.size() > earlier.size() && later.compare(0, earlier.size(), earlier) == 0;
    };
    const char* rules = R"({"type":"message","role":"developer","content":[{"type":"input_text","text":"Rules."}]})";
    const char* go = R"({"type":"message","role":"user","content":[{"type":"input_text","text":"go"}]})";
    const char* call_a = R"({"type":"function_call","call_id":"a","name":"f","arguments":"{}"})";
    const char* call_b = R"({"type":"function_call","call_id":"b","name":"f","arguments":"{}"})";
    const char* out_a = R"({"type":"function_call_output","call_id":"a","output":"A"})";
    const char* out_b = R"({"type":"function_call_output","call_id":"b","output":"B"})";
    const char* notice = R"({"type":"message","role":"developer","content":[{"type":"input_text","text":"N1"},{"type":"input_text","text":"N2"}]})";
    const char* second = R"({"type":"message","role":"developer","content":"M"})";
    const std::string reminder = "<|im_start|>user\n<system-reminder>\nN1\n\nN2\n</system-reminder><|im_end|>\n";
    const std::string calls =
        "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=f>\n</function>\n</tool_call>\n<tool_call>\n"
        "<function=f>\n</function>\n</tool_call><|im_end|>\n";

    // Without one, the bytes are what they were: leading messages joined, tool results of one turn grouped.
    const std::string head = "<|im_start|>system\nBase.\n\nRules.<|im_end|>\n<|im_start|>user\ngo<|im_end|>\n";
    EXPECT(prompt({rules, go}) == head);
    EXPECT(prompt({rules, go, call_a, call_b, out_a, out_b}) ==
           head + calls + "<|im_start|>user\n<tool_response>\nA\n</tool_response>\n<tool_response>\nB\n</tool_response><|im_end|>\n");

    // At the tail; then a second one beside it, which must not be joined to the first.
    const std::string noticed = prompt({rules, go, notice});
    EXPECT(noticed == head + reminder);
    EXPECT(extends(noticed, prompt({rules, go})));
    EXPECT(extends(prompt({rules, go, notice, second}), noticed));

    // Between two tool results: each result keeps its place and its own user turn.
    const std::string between = prompt({rules, go, call_a, call_b, out_a, notice, out_b});
    EXPECT(between == head + calls + "<|im_start|>user\n<tool_response>\nA\n</tool_response><|im_end|>\n" + reminder +
                          "<|im_start|>user\n<tool_response>\nB\n</tool_response><|im_end|>\n");
    EXPECT(extends(between, prompt({rules, go, call_a, call_b, out_a})));

    // Without a leading message the notice is still not moved to the front; `system` is the same role.
    json bare = json::parse(R"({"input":[{"role":"user","content":"go"},{"role":"system","content":"N"}]})");
    for (json& m : bare["input"]) m["type"] = "message";
    EXPECT(rs::parse_responses_request(bare, false, false, nullptr, true).prompt_text.rfind(
               "<|im_start|>user\ngo<|im_end|>\n<|im_start|>user\n<system-reminder>\nN\n</system-reminder><|im_end|>\n", 0) == 0);

    // An image in one has never reached the model, and still does not: text only, no refusal, no image to fetch.
    json image = json::parse(R"({"input":[{"type":"message","role":"user","content":"go"},{"type":"message","role":"developer",
      "content":[{"type":"input_image","image_url":"data:,x"},{"type":"input_text","text":"N"}]}]})");
    const rs::Request with_image = rs::parse_responses_request(image, true, false, nullptr, true);
    EXPECT(with_image.image_urls.empty() && with_image.prompt_text.find("<|image_pad|>") == std::string::npos);
    EXPECT(with_image.prompt_text.find("<system-reminder>\nN\n") != std::string::npos);

    // A last assistant message is one rendering with a notice after it and without: content sent as a string is a user
    // turn (SGLang's rule for a final assistant message), content sent as parts an assistant turn.
    const char* reply = R"({"type":"message","role":"assistant","content":"reply"})";
    const char* reply_parts = R"({"type":"message","role":"assistant","content":[{"type":"output_text","text":"reply"}]})";
    const char* thought = R"({"type":"reasoning","summary":[{"type":"summary_text","text":"hm"}]})";
    EXPECT(prompt({rules, go, reply}) == head + "<|im_start|>user\nreply<|im_end|>\n");
    EXPECT(prompt({rules, go, reply_parts}) == head + "<|im_start|>assistant\n<think>\n\n</think>\n\nreply<|im_end|>\n");
    for (const char* last : {reply, reply_parts}) {
      EXPECT(prompt({rules, go, last, notice}) == prompt({rules, go, last}) + reminder);
      EXPECT(extends(prompt({rules, go, last, notice, second}), prompt({rules, go, last, notice})));
      EXPECT(prompt({rules, go, thought, last, notice}) == prompt({rules, go, thought, last}) + reminder);
      EXPECT(prompt({rules, go, call_a, out_a, last, notice}) == prompt({rules, go, call_a, out_a, last}) + reminder);
    }
    // One that is not the last item stays an assistant turn.
    EXPECT(prompt({rules, go, reply, notice, go}).rfind(head + "<|im_start|>assistant\n<think>\n\n</think>\n\nreply<|im_end|>\n", 0) == 0);
    // Without a user message such a request is served, a notice before, after or on both sides of the reply.
    const std::string alone = "<|im_start|>system\nBase.<|im_end|>\n<|im_start|>user\nreply<|im_end|>\n";
    auto served = [&](std::initializer_list<const char*> items) -> std::string {
      try {
        return prompt(items);
      } catch (const std::invalid_argument& e) {
        return std::string("400 ") + e.what();
      }
    };
    EXPECT(served({reply}) == alone);
    EXPECT(served({reply, notice}) == alone + reminder);
    EXPECT(served({reply, notice, second}) == alone + reminder + "<|im_start|>user\n<system-reminder>\nM\n</system-reminder><|im_end|>\n");
    EXPECT(served({rules, reply, second}).rfind("<|im_start|>system\nBase.\n\nRules.<|im_end|>\n<|im_start|>user\nreply", 0) == 0);

    // The drafter's rule reads the item before the notice (MULTI_DRAFTER §2.2).
    auto last_item = [&](std::initializer_list<const char*> items) {
      json body = json::parse(R"({"input":[]})");
      for (const char* i : items) body["input"].push_back(json::parse(i));
      return rs::parse_responses_request(body, false, false, nullptr, late_reminders).last_item;
    };
    EXPECT(last_item({go, call_a, out_a}) == rs::LastItem::kToolResult && last_item({go, call_a, out_a, notice, second}) == rs::LastItem::kToolResult);
    EXPECT(last_item({go}) == rs::LastItem::kUser && last_item({go, notice}) == rs::LastItem::kUser);
    EXPECT(last_item({go, reply}) == rs::LastItem::kOther && last_item({go, reply, notice}) == rs::LastItem::kOther);

    // --late-reminders off: every developer message joins the leading system message, so the tool results of one turn
    // are grouped again and a last assistant message is still the last. Without a late one nothing changes.
    const std::string plain = prompt({rules, go, call_a, call_b, out_a, out_b});
    late_reminders = false;
    const std::string joined =
        "<|im_start|>system\nBase.\n\nRules.\n\nN1\n\nN2<|im_end|>\n<|im_start|>user\ngo<|im_end|>\n";
    EXPECT(prompt({rules, go, call_a, call_b, out_a, out_b}) == plain);
    EXPECT(prompt({rules, go, notice}) == joined);
    EXPECT(prompt({rules, go, call_a, call_b, out_a, notice, out_b}) ==
           joined + calls +
               "<|im_start|>user\n<tool_response>\nA\n</tool_response>\n<tool_response>\nB\n</tool_response><|im_end|>\n");
    EXPECT(prompt({rules, go, reply, notice}) == joined + "<|im_start|>user\nreply<|im_end|>\n");
    EXPECT(prompt({go, notice, second}) ==
           "<|im_start|>system\nBase.\n\nN1\n\nN2\n\nM<|im_end|>\n<|im_start|>user\ngo<|im_end|>\n");
    EXPECT(last_item({go, call_a, out_a, notice}) == rs::LastItem::kToolResult && last_item({go, notice}) == rs::LastItem::kUser);
    // That is the default: a caller that names no setting gets the joined message.
    EXPECT(rs::parse_responses_request(bare).prompt_text.rfind(
               "<|im_start|>system\nN<|im_end|>\n<|im_start|>user\ngo<|im_end|>\n", 0) == 0);
    late_reminders = true;

    // Direct chat keeps its own reading: the last message is the last item, whatever its role.
    const rs::Request direct = rs::parse_request(json::parse(R"({"enable_thinking":false,"messages":[{"role":"user","content":"go"},
      {"role":"assistant","content":"reply"},{"role":"system","content":"N"}]})"), true);
    EXPECT(direct.last_item == rs::LastItem::kOther);
    EXPECT(direct.prompt_text == "<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nreply<|im_end|>\n"
                                 "<|im_start|>user\n<system-reminder>\nN\n</system-reminder><|im_end|>\n" + generation);
    EXPECT(rs::parse_request(json::parse(R"({"messages":[{"role":"user","content":"go"},{"role":"tool","content":"A"},
      {"role":"system","content":"N"}]})"), true).last_item == rs::LastItem::kOther);

    // serve/cache_break.hpp: an appended notice leaves the saved state usable, one moved to the front does not. The
    // tokens reused are what a server that holds the first prompt would resume, read from the two prompts. One token a
    // byte makes the generation prompt 41 tokens, so states sit at multiples of 64 here to fall before it.
    auto bytes = [](const std::string& t) { return std::vector<int>(t.begin(), t.end()); };
    auto loss = [&](const std::string& first, const std::string& next) {
      rs::CacheBreaks breaks(64, -1);
      breaks.read("th", "", bytes(first));
      const std::vector<int> before = *breaks.previous("th"), after = bytes(next);
      const int same = static_cast<int>(std::mismatch(before.begin(), before.end(), after.begin(), after.end()).first - before.begin());
      return breaks.check("th", "", after, same >= breaks.saved(before) ? breaks.saved(before) : 0, true).loss;
    };
    EXPECT(loss(prompt({rules, go}) + generation, noticed + generation) == rs::CacheLoss::kNone);
    EXPECT(loss(prompt({rules, go}) + generation, prompt({rules, notice, go}) + generation) == rs::CacheLoss::kPromptChanged);

    // Every generation route reads the conversation from client_metadata; one without it names none.
    for (const char* kind : {"turn", "compaction"}) {
      const json meta = {{"ragon_surface", "web"}, {"x-codex-turn-metadata", json{{"thread_id", "th"}, {"window_id", "th:1"}, {"request_kind", kind}}.dump()}};
      auto with = [&](const char* text) {
        json body = json::parse(text);
        body["client_metadata"] = meta;
        return body;
      };
      const char* chat = R"({"messages":[{"role":"user","content":"hi"}],"prompt_cache_key":"k"})";
      for (const rs::Request& r : {rs::parse_responses_request(with(R"({"input":"hi"})")), rs::parse_request(with(chat), true),
                                   rs::parse_request(with(R"({"prompt":"hi"})"), false)}) {
        const rs::Conversation& c = r.conversation;
        EXPECT(c.id == "th" && c.window == "th:1" && c.kind == kind && c.surface == "web" && c.turn() == (std::string(kind) == "turn"));
      }
      EXPECT(rs::parse_request(json::parse(chat), true).conversation.id.empty());
    }
  }
  {
    // M4 §1: prompt_cache_key (Codex's thread id) becomes the request's session key, the hint the session
    // pool looks at first; a request without one has an empty key.
    json body = json::parse(R"({"input":"hi","prompt_cache_key":"thread-1"})");
    EXPECT(ragon::serve::parse_responses_request(body).session_key == "thread-1");
    EXPECT(ragon::serve::parse_responses_request(json::parse(R"({"input":"hi"})")).session_key.empty());
    EXPECT(ragon::serve::parse_request(json::parse(R"({"messages":[{"role":"user","content":"hi"}],
      "prompt_cache_key":"chat-1"})"), true).session_key == "chat-1");
  }
  {
    // MULTI_DRAFTER §2.1, §2.2: the workload hint on each route, what the request ended with, and what is refused.
    namespace rs = ragon::serve;
    const char* chat_user = R"({"messages":[{"role":"user","content":"hi"}],"ragon":{"workload":"ask"}})";
    rs::Request r = rs::parse_request(json::parse(chat_user), true);
    EXPECT(r.workload == "ask");
    EXPECT(r.last_item == rs::LastItem::kUser);
    r = rs::parse_request(json::parse(R"({"messages":[{"role":"user","content":"hi"},
      {"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"v","arguments":"{}"}}]},
      {"role":"tool","tool_call_id":"c","content":"ok"}]})"), true);
    EXPECT(r.workload.empty());
    EXPECT(r.last_item == rs::LastItem::kToolResult);
    r = rs::parse_request(json::parse(R"({"prompt":"hi","ragon":{"workload":"night"}})"), false);
    EXPECT(r.workload == "night");
    EXPECT(r.last_item == rs::LastItem::kNone);
    EXPECT(rs::parse_request(json::parse(R"({"prompt":"hi","ragon":{"workload":"nonsense"}})"), false).workload.empty());
    EXPECT(rs::parse_request(json::parse(R"({"prompt":"hi","ragon":5})"), false).workload.empty());
    // Codex's per-turn metadata, and the documented form on the Responses route.
    json meta = json::parse(R"({"input":"hi"})");
    meta["client_metadata"]["x-codex-turn-metadata"] = R"({"turn_id":"t","ragon_workload":"phone"})";
    EXPECT(rs::parse_responses_request(meta).workload == "phone");
    meta["ragon"]["workload"] = "work";
    EXPECT(rs::parse_responses_request(meta).workload == "work");
    meta = json::parse(R"({"input":"hi","client_metadata":{"x-codex-turn-metadata":"{not json"}})");
    EXPECT(rs::parse_responses_request(meta).workload.empty());
    // A tool's output as the last item, and a custom apply_patch counted as a shell tool.
    r = rs::parse_responses_request(json::parse(R"({"input":[
      {"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]},
      {"type":"function_call","call_id":"c","name":"v","arguments":"{}"},
      {"type":"function_call_output","call_id":"c","output":"ok"}],
      "tools":[{"type":"custom","name":"apply_patch","description":"edit"}]})"));
    EXPECT(r.last_item == rs::LastItem::kToolResult);
    EXPECT(rs::tools_include_shell(r.tools));
    // API §8: a known key's malformed value is a 400 naming the key, on every route.
    auto refused = [](auto&& parse) {
      try {
        parse();
      } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find("ragon.workload") != std::string::npos;
      }
      return false;
    };
    EXPECT(refused([] { rs::parse_request(json::parse(R"({"prompt":"hi","ragon":{"workload":3}})"), false); }));
    EXPECT(refused([] { rs::parse_responses_request(json::parse(R"({"input":"hi","ragon":{"workload":3}})")); }));
  }
  // Bug classes from SGLang's and vLLM's trackers (reports/engine-issues.md, specs/DREAMFERENCE_RAGON_ENGINE_VALIDATION.md §18 "Known
  // pitfalls"). Each block names the upstream issue it guards against.
  const json edit_tools = json::parse(R"([{"type":"function","function":{"name":"edit","parameters":{"type":"object",
    "properties":{"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"}}}}}])");
  {
    // vllm#48753: string values keep their indentation and trailing newline (only the template's one
    // newline on each side is markup); a string that looks like JSON stays a string.
    OutputParser p(false, edit_tools);
    auto d = feed(p,
                  "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/a.py\n</parameter>\n<parameter=old_string>\n"
                  "    if x:\n        return 1\n\n</parameter>\n<parameter=new_string>\n{\"a\": 1}\n</parameter>\n"
                  "</function>\n</tool_call>");
    EXPECT(d.tool_calls.size() == 1);
    if (d.tool_calls.size() == 1) {
      json args = json::parse(d.tool_calls[0].arguments);
      EXPECT(args["path"] == "src/a.py");
      EXPECT(args["old_string"] == "    if x:\n        return 1\n");
      EXPECT(args["new_string"].is_string() && args["new_string"] == "{\"a\": 1}");
    }
  }
  {
    // Both output paths trim the key before applying the offered parameter's type.
    const std::string text = "<tool_call>\n<function=shell>\n<parameter= command >\n[\"ls\"]\n"
                             "</parameter>\n</function>\n</tool_call>";
    const json want = {{"command", {"ls"}}};
    OutputParser whole(false, tools);
    const auto d = feed(whole, text);
    EXPECT(d.tool_calls.size() == 1 && json::parse(d.tool_calls[0].arguments) == want);
    OutputParser streaming(false, tools, true);
    std::string args;
    for (char c : text)
      for (const auto& piece : streaming.push(std::string(1, c)).call_pieces) args += piece.arguments;
    std::string reason = "stop";
    for (const auto& piece : streaming.finish(reason).call_pieces) args += piece.arguments;
    EXPECT(json::parse(args) == want);
  }
  {
    // vllm#57699: a last parameter the model did not close is kept (ended at </function>).
    OutputParser p(false, tools);
    auto d = feed(p,
                  "<tool_call>\n<function=shell>\n<parameter=command>\n[\"ls\"]\n</parameter>\n<parameter=workdir>\n/tmp\n"
                  "</function>\n</tool_call>");
    EXPECT(d.tool_calls.size() == 1);
    if (d.tool_calls.size() == 1) {
      json args = json::parse(d.tool_calls[0].arguments);
      EXPECT(args["command"] == json::parse(R"(["ls"])"));
      EXPECT(args["workdir"] == "/tmp");
    }
  }
  {
    // vllm#57699, the other half: an unclosed parameter followed by another must not swallow it.
    OutputParser p(false, tools);
    auto d = feed(p,
                  "<tool_call>\n<function=shell>\n<parameter=workdir>\n/tmp\n<parameter=timeout_ms>\n5\n</parameter>\n"
                  "</function>\n</tool_call>");
    EXPECT(d.tool_calls.size() == 1);
    if (d.tool_calls.size() == 1) {
      json args = json::parse(d.tool_calls[0].arguments);
      EXPECT(args["workdir"] == "/tmp" && args.contains("timeout_ms") && args["timeout_ms"] == 5);
    }
  }
  {
    // ... while parameter markup inside a closed value, not at a line start, stays part of the value.
    OutputParser p(false, edit_tools);
    auto d = feed(p,
                  "<tool_call>\n<function=edit>\n<parameter=path>\na.md\n</parameter>\n<parameter=new_string>\n"
                  "write <parameter=x> to name one\n</parameter>\n</function>\n</tool_call>");
    EXPECT(d.tool_calls.size() == 1);
    if (d.tool_calls.size() == 1) {
      json args = json::parse(d.tool_calls[0].arguments);
      EXPECT(args["path"] == "a.md" && args["new_string"] == "write <parameter=x> to name one");
    }
  }
  {
    // vllm#50989: a call without parameters parses to an empty object.
    OutputParser p(false, tools);
    auto d = feed(p, "<tool_call>\n<function=shell>\n</function>\n</tool_call>");
    EXPECT(d.tool_calls.size() == 1);
    if (d.tool_calls.size() == 1) EXPECT(d.tool_calls[0].name == "shell" && d.tool_calls[0].arguments == "{}");
  }
  {
    // vllm#56658: a literal <tool_call> in prose, with no call after it, loses no text.
    const std::string text = "Wrap calls in a `<tool_call>` tag; the rest of this sentence must survive.";
    OutputParser p(false, tools);
    auto d = feed(p, text);
    EXPECT(d.tool_calls.empty());
    EXPECT(d.content == text);
  }
  {
    // vllm#56658: a literal marker followed by a real call keeps the prose between them.
    OutputParser p(false, tools);
    auto d = feed(p,
                  "Wrap calls in `<tool_call>` tags.\n<tool_call>\n<function=shell>\n<parameter=command>\n[\"pwd\"]\n"
                  "</parameter>\n</function>\n</tool_call>");
    EXPECT(d.tool_calls.size() == 1);
    EXPECT(d.content == "Wrap calls in `<tool_call>` tags.\n");
  }
  {
    // vllm#56658, streaming: the text after a literal marker is released as it arrives, not held back
    // until the end of the answer.
    OutputParser p(false, tools);
    std::string seen;
    for (char c : std::string("Use `<tool_call>` here, then more text")) seen += p.push(std::string(1, c)).content;
    EXPECT(seen.find("`<tool_call>` here, then more") != std::string::npos);
  }
  {
    // vllm#57541: an example inside a markdown code fence is text, not a call.
    const std::string text =
        "Example:\n```xml\n<tool_call>\n<function=shell>\n<parameter=command>\n[\"ls\"]\n</parameter>\n</function>\n"
        "</tool_call>\n```\nThat is the format.";
    OutputParser p(false, tools);
    auto d = feed(p, text);
    EXPECT(d.tool_calls.empty() && d.content == text);
  }
  {
    // A tilde fence counts too, and a real call after the fence has closed is still a call.
    OutputParser p(false, tools);
    auto d = feed(p,
                  "~~~\n<tool_call>\n<function=shell>\n</function>\n</tool_call>\n~~~\nNow for real:\n<tool_call>\n"
                  "<function=shell>\n<parameter=command>\n[\"ls\"]\n</parameter>\n</function>\n</tool_call>");
    EXPECT(d.tool_calls.size() == 1);
    EXPECT(d.content.find("~~~\n<tool_call>\n<function=shell>\n</function>\n</tool_call>\n~~~\nNow for real:") == 0);
  }
  {
    // vllm#58147: a call to a function the request did not offer (here the template's own placeholder)
    // is not executed as a tool call.
    OutputParser p(false, tools);
    const std::string text =
        "<tool_call>\n<function=function_name>\n<parameter=parameter_name>\nvalue\n</parameter>\n</function>\n"
        "</tool_call>";
    auto d = feed(p, text);
    EXPECT(d.tool_calls.empty());
    EXPECT(d.content == text);  // handed back as text, nothing lost
  }
  {
    // vllm#58147: tool-call markup quoted inside the reasoning never becomes a call. (The opposite
    // complaint, vllm#39056, is a real call written before </think>; it stays in the reasoning too.)
    OutputParser p(true, tools);
    auto d = feed(p,
                  "The format is <tool_call>\n<function=shell>\n</function>\n</tool_call>, but I will answer directly.\n"
                  "</think>\n\nNo call needed.");
    EXPECT(d.tool_calls.empty());
    EXPECT(d.reasoning.find("<tool_call>") != std::string::npos);
    EXPECT(d.content == "No call needed.");
  }
  {
    // vllm#55495: a replayed function_call whose arguments are not valid JSON must not make every later
    // request of the conversation fail (the Responses path renders it with no parameters).
    json body = json::parse(R"({"tools":[{"type":"function","name":"shell","parameters":{"type":"object",
      "properties":{"command":{"type":"array"}}}}],
      "input":[{"type":"message","role":"user","content":"run it"},
               {"type":"function_call","call_id":"c1","name":"shell","arguments":"{\"command\": [\"ec"},
               {"type":"function_call_output","call_id":"c1","output":"error"}]})");
    bool ok = true;
    std::string prompt;
    try {
      prompt = ragon::serve::parse_responses_request(body).prompt_text;
    } catch (const std::exception&) {
      ok = false;
    }
    EXPECT(ok);
    EXPECT(prompt.find("<function=shell>\n</function>") != std::string::npos);
  }
  {
    // vllm#47761: the same on chat completions (Continue and Cline replay their history there).
    // The owner's decision (2026-11-01, API section 3): a string that is not a JSON object is rendered
    // verbatim where the parameter blocks would go, one newline added when it has none; an empty
    // string renders no parameters; an object renders as parameters. Production refuses such a history
    // (SGLang's parse_tool_call_arguments, 400 "Assistant tool call function.arguments must be valid
    // JSON."), so this is the one place ragon-serve knowingly renders a prompt production would not.
    auto replay = [](const std::string& arguments) {
      json body = json::parse(R"({"messages":[{"role":"user","content":"run it"},
        {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"shell",
         "arguments":""}}]},
        {"role":"tool","tool_call_id":"c1","content":"error"}]})");
      body["messages"][1]["tool_calls"][0]["function"]["arguments"] = arguments;
      try {
        return ragon::serve::parse_request(body, true).prompt_text;
      } catch (const std::exception& e) {
        return std::string("refused: ") + e.what();
      }
    };
    const std::string head = "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=shell>\n";
    const std::string tail =
        "</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nerror\n</tool_response><|im_end|>\n";
    EXPECT(replay("{\"command\": [\"ec").find(head + "{\"command\": [\"ec\n" + tail) != std::string::npos);
    EXPECT(replay("{\"command\": [\"ec\n").find(head + "{\"command\": [\"ec\n" + tail) != std::string::npos);
    EXPECT(replay("").find(head + tail) != std::string::npos);
    EXPECT(replay("[\"ec\"]").find(head + "[\"ec\"]\n" + tail) != std::string::npos);
    EXPECT(replay("{\"command\": [\"ec\"]}").find(head + "<parameter=command>\n[\"ec\"]\n</parameter>\n" + tail) !=
           std::string::npos);
  }
  {
    // vllm#37167, sglang#42110: one assistant turn replayed as reasoning, a commentary message and two
    // function calls renders as ONE assistant block (plus the generation prompt).
    json body = json::parse(R"({"input":[{"type":"message","role":"user","content":"fix it"},
      {"type":"reasoning","summary":[{"type":"summary_text","text":"Look first."}]},
      {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Checking."}]},
      {"type":"function_call","call_id":"c1","name":"shell","arguments":"{\"command\": [\"ls\"]}"},
      {"type":"function_call","call_id":"c2","name":"shell","arguments":"{\"command\": [\"pwd\"]}"},
      {"type":"function_call_output","call_id":"c1","output":"a.txt"},
      {"type":"function_call_output","call_id":"c2","output":"/w"}]})");
    const std::string t = ragon::serve::parse_responses_request(body).prompt_text;
    EXPECT(count_of(t, "<|im_start|>assistant") == 2);
    EXPECT(count_of(t, "<tool_call>") == 2);
    EXPECT(count_of(t, "<tool_response>") == 2);
    EXPECT(t.find("Look first.") != std::string::npos && t.find("Checking.") != std::string::npos);
  }
  {
    // Namespace tools (Codex's multi_agent_v1): dropped by default, as production does; with `namespaces` (the
    // Metal serve) its function tools are offered as plain functions, mapped back to the namespace, and a call to
    // one goes out as a function_call with that `namespace` (Codex routes on it). Hosted web_search stays out.
    json body = json::parse(R"({"tools":[{"type":"namespace","name":"multi_agent_v1","description":"Sub-agents.",
      "tools":[{"type":"function","name":"spawn_agent","description":"Spawn one.","parameters":{"type":"object",
      "properties":{"message":{"type":"string"}},"required":["message"]}}]},
      {"type":"web_search","external_web_access":false},
      {"type":"function","name":"shell","description":"Run","parameters":{"type":"object"},"strict":false}],
      "reasoning":{"effort":"none"},"input":[{"type":"message","role":"user","content":"go"}]})");
    const ragon::serve::Request off = ragon::serve::parse_responses_request(body);
    EXPECT(off.tool_namespaces.empty() && off.prompt_text.find("spawn_agent") == std::string::npos);
    EXPECT(off.prompt_text.find("\"name\": \"shell\"") != std::string::npos);
    const ragon::serve::Request on = ragon::serve::parse_responses_request(body, false, true);
    EXPECT(on.tool_namespaces.size() == 1 && on.tool_namespaces.at("spawn_agent") == "multi_agent_v1");
    EXPECT(on.prompt_text.find("\"name\": \"spawn_agent\"") != std::string::npos);
    EXPECT(on.prompt_text.find("\"name\": \"shell\"") != std::string::npos);
    EXPECT(on.prompt_text.find("web_search") == std::string::npos);
    EXPECT(on.tools.size() == 2);
    json out;
    ragon::serve::ResponseItems items({}, [&](const std::string& type, json p) {
      if (type == "response.output_item.done") out.push_back(p["item"]);
    });
    items.set_namespaces(on.tool_namespaces);
    OutputParser parser(false, on.tools);
    items.deliver(parser.push("<tool_call>\n<function=spawn_agent>\n<parameter=message>\nhi\n</parameter>\n"
                              "</function>\n</tool_call>\n<tool_call>\n<function=shell>\n</function>\n</tool_call>"));
    std::string why = "stop";
    items.deliver(parser.finish(why));
    items.close();
    EXPECT(out.size() == 2 && out[0]["type"] == "function_call" && out[0]["name"] == "spawn_agent");
    EXPECT(out[0].value("namespace", "") == "multi_agent_v1" && !out[1].contains("namespace"));
  }
  {
    // BACKLOG §19.13: a `type: custom` (freeform) tool is offered to the model as a function with the one
    // string parameter `input`, its grammar appended to its description; the request remembers
    // which names are custom; a replayed custom_tool_call and its output render as that call and its
    // tool response.
    json body = json::parse(R"({"tools":[{"type":"custom","name":"apply_patch","description":"Edit files.",
      "format":{"type":"grammar","syntax":"lark","definition":"start: x"}},
      {"type":"function","name":"shell","description":"Run","parameters":{"type":"object"},"strict":false}],
      "reasoning":{"effort":"none"},
      "input":[{"type":"message","role":"user","content":"fix it"},
      {"type":"custom_tool_call","call_id":"c1","name":"apply_patch","input":"*** Begin Patch\n*** End Patch"},
      {"type":"custom_tool_call_output","call_id":"c1","output":"Done!"}]})");
    const ragon::serve::Request r = ragon::serve::parse_responses_request(body);
    const std::string& t = r.prompt_text;
    EXPECT(r.custom_tools == std::vector<std::string>{"apply_patch"});
    EXPECT(t.find("{\"type\": \"function\", \"function\": {\"description\": \"Edit files.\\n\\nThe input must follow "
                  "this lark grammar:\\nstart: x\", \"name\": \"apply_patch\", "
                  "\"parameters\": {\"type\": \"object\", \"properties\": {\"input\": {\"type\": \"string\", "
                  "\"description\": \"The tool's input, as free text\"}}, \"required\": [\"input\"]}, "
                  "\"strict\": false}, \"defer_loading\": null}") != std::string::npos);
    EXPECT(t.find("\"name\": \"shell\"") != std::string::npos);
    EXPECT(t.find("\"format\"") == std::string::npos);  // the grammar reaches the model as prose, not as a field
    EXPECT(t.find("<tool_call>\n<function=apply_patch>\n<parameter=input>\n*** Begin Patch\n*** End Patch\n</parameter>\n"
                  "</function>\n</tool_call><|im_end|>") != std::string::npos);
    EXPECT(t.find("<tool_response>\nDone!\n</tool_response>") != std::string::npos);
    // The parser hands the call back with `input` as a string, whatever the text looks like, and the
    // custom tool input is that text; a call the model made with some other single parameter, or with
    // no parsable arguments, still yields a usable input.
    OutputParser p(false, r.tools);
    const auto d = p.push("<tool_call>\n<function=apply_patch>\n<parameter=input>\n*** Begin Patch\n*** Update File: a.py\n"
                          "@@\n-1\n+2\n*** End Patch\n</parameter>\n</function>\n</tool_call>");
    EXPECT(d.tool_calls.size() == 1 && d.tool_calls[0].name == "apply_patch");
    if (d.tool_calls.size() == 1)
      EXPECT(ragon::serve::custom_tool_input(d.tool_calls[0].arguments) ==
             "*** Begin Patch\n*** Update File: a.py\n@@\n-1\n+2\n*** End Patch");
    EXPECT(ragon::serve::custom_tool_input("{\"patch\": \"p\"}") == "p");
    EXPECT(ragon::serve::custom_tool_input("{\"a\": \"p\", \"b\": \"q\"}") == "{\"a\": \"p\", \"b\": \"q\"}");
    EXPECT(ragon::serve::custom_tool_input("not json") == "not json");
    EXPECT(ragon::serve::custom_tool_input("{}") == "");
    // A chat tool without a `type`, or with one that is not a string, is still a function tool.
    json untyped = json::parse(R"({"messages":[{"role":"user","content":"hi"}],"tools":[
      {"function":{"name":"shell","parameters":{"type":"object"}}},
      {"type":null,"function":{"name":"edit","parameters":{"type":"object"}}}]})");
    const std::string u = ragon::serve::parse_request(untyped, true).prompt_text;
    EXPECT(u.find("\"name\": \"shell\"") != std::string::npos && u.find("\"name\": \"edit\"") != std::string::npos);
    // A function_call_output and a custom_tool_call_output share one wire shape; tool_choice "none"
    // drops custom tools with the rest.
    json none = body;
    none["tool_choice"] = "none";
    EXPECT(ragon::serve::parse_responses_request(none).prompt_text.find("# Tools") == std::string::npos);
    // On chat completions (the vLLM-compatible route) a custom tool is dropped, function tools stay.
    json chat = json::parse(R"({"messages":[{"role":"user","content":"hi"}],"tools":[
      {"type":"custom","name":"apply_patch","description":"Edit files.","format":{"type":"grammar","syntax":"lark","definition":"start: x"}},
      {"type":"function","function":{"name":"shell","parameters":{"type":"object"}}}]})");
    const std::string c = ragon::serve::parse_request(chat, true).prompt_text;
    EXPECT(c.find("\"name\": \"shell\"") != std::string::npos && c.find("apply_patch") == std::string::npos);
  }
  {
    // The prompt against production's (2026-11-02): a custom tool renders exactly as the function `ragon`
    // offers SGLang in its place (ragon-rs/tools custom.rs `as_function`), so ragon-serve and today's
    // production prefill the same prompt; SGLang drops a custom tool sent as it is, and that prompt is
    // this one less the tool's own line in <tools>. Recorded sessions of 2026-11-01 offered `exec`
    // custom to SGLang: replayed as captured on ragon-serve they prefill that line more (991 tokens on
    // M0's main set; bench/replay/replay.py --custom-tools, bench/render/render_test.py).
    const char* input = R"("reasoning":{"effort":"none"},"input":[{"type":"message","role":"user","content":"run it"}])";
    const json custom = json::parse(std::string(R"({"tools":[{"type":"custom","name":"exec","description":"Run JS.",
      "format":{"type":"grammar","syntax":"lark","definition":"start: SOURCE"}},
      {"type":"function","name":"wait","description":"Wait.","strict":false,"parameters":{"type":"object"}}],)") +
                                    input + "}");
    const json function = json::parse(std::string(R"({"tools":[{"type":"function","name":"exec",
      "description":"Run JS.\n\nThe input must follow this lark grammar:\nstart: SOURCE","strict":false,
      "parameters":{"type":"object","properties":{"input":{"type":"string","description":"The tool's input, as free text"}},"required":["input"]}},
      {"type":"function","name":"wait","description":"Wait.","strict":false,"parameters":{"type":"object"}}],)") +
                                      input + "}");
    const json dropped = json::parse(std::string(R"({"tools":[
      {"type":"function","name":"wait","description":"Wait.","strict":false,"parameters":{"type":"object"}}],)") +
                                     input + "}");
    const std::string tc = ragon::serve::parse_responses_request(custom).prompt_text;
    const std::string tf = ragon::serve::parse_responses_request(function).prompt_text;
    const std::string td = ragon::serve::parse_responses_request(dropped).prompt_text;
    EXPECT(tc == tf);
    const std::string line = "\n{\"type\": \"function\", \"function\": {\"description\": \"Run JS.\\n\\nThe input must "
                             "follow this lark grammar:\\nstart: SOURCE\", \"name\": \"exec\", \"parameters\": {\"type\": "
                             "\"object\", \"properties\": {\"input\": {\"type\": \"string\", \"description\": \"The tool's "
                             "input, as free text\"}}, \"required\": [\"input\"]}, \"strict\": false}, \"defer_loading\": null}";
    const size_t at = tc.find(line);
    EXPECT(at != std::string::npos);
    if (at != std::string::npos) EXPECT(std::string(tc).erase(at, line.size()) == td);
  }
  {
    // vllm#53284, vllm#52738: reasoning_effort "none" on chat completions means thinking off, as it
    // already does on the Responses path (it used to be a 400, "Unexpected reasoning effort none").
    json body = json::parse(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none"})");
    bool ok = true, thinking_off = false;
    try {
      thinking_off = !ragon::serve::parse_request(body, true).reasoning;
    } catch (const std::exception&) {
      ok = false;
    }
    EXPECT(ok && thinking_off);
    // The same through chat_template_kwargs; and the other efforts are untouched (high still thinks).
    json kw = json::parse(R"({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"reasoning_effort":"none"}})");
    EXPECT(!ragon::serve::parse_request(kw, true).reasoning);
    json high = json::parse(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high"})");
    const ragon::serve::Request h = ragon::serve::parse_request(high, true);
    EXPECT(h.reasoning && h.prompt_text.find("Reasoning effort is set to xhigh") != std::string::npos);
  }
  {
    // Which requests have a stray `</think>`: a chat with thinking off, whichever field switched it off.
    const auto off = [](const char* fields, bool chat = true) {
      const char* input = chat ? R"({"messages":[{"role":"user","content":"hi"}])" : R"({"prompt":"hi")";
      return ragon::serve::parse_request(json::parse(std::string(input) + fields + "}"), chat).thinking_off;
    };
    EXPECT(off(R"(,"chat_template_kwargs":{"enable_thinking":false})"));
    EXPECT(off(R"(,"enable_thinking":false)"));
    EXPECT(off(R"(,"reasoning_effort":"none")"));
    EXPECT(ragon::serve::parse_responses_request(json::parse(R"({"input":"hi","reasoning":{"effort":"none"}})")).thinking_off);
    EXPECT(!off(""));
    EXPECT(!off(R"(,"enable_thinking":true)"));
    EXPECT(!off("", false));  // raw text: the caller's own format
    EXPECT(!ragon::serve::parse_request(json::parse(R"({"messages":[{"role":"user","content":"hi"},
        {"role":"assistant","content":"so"}],"continue_final_message":true,"enable_thinking":false})"), true).thinking_off);

    // What a response delivers of an answer given as its tokens' texts, with the guard and, as a server without it does,
    // without. "@" is the tag's own token; "</think>" is the tag spelled by other tokens.
    using ragon::serve::StrayThinkEnd;
    const json bash = json::parse(R"([{"type":"function","function":{"name":"bash","parameters":{"type":"object",
        "properties":{"command":{"type":"string"}}}}}])");
    const auto delivered = [&](const std::vector<std::string>& tokens, bool guard, bool stream_calls, int room = 1 << 20) {
      StrayThinkEnd stray(guard ? 1 : -1);
      OutputParser parser(false, bash, stream_calls);
      json out = {{"content", ""}, {"calls", json::array()}, {"ended", false}};
      const auto add = [&](const OutputParser::Delta& d) {
        out["content"] = out["content"].get<std::string>() + d.content;
        for (const auto& c : d.tool_calls) out["calls"].push_back({c.name, c.arguments});
        for (const auto& c : d.call_pieces) {
          if (size_t(c.index) == out["calls"].size()) out["calls"].push_back({c.name, ""});
          json& arguments = out["calls"][c.index][1];
          arguments = arguments.get<std::string>() + c.arguments;
        }
      };
      std::string bytes;
      for (const std::string& token : tokens) {
        // As StreamDecoder does: a token that ends inside a character adds the whole ones, the next one the rest.
        bytes += token;
        size_t whole = bytes.size();
        while (whole > 0 && (bytes[whole - 1] & 0xC0) == 0x80) --whole;
        const unsigned char lead = whole > 0 ? bytes[whole - 1] : 0;
        const size_t need = lead < 0xC0 ? 0 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
        whole = bytes.size() - whole + 1 < need ? whole - 1 : bytes.size();
        const std::string t = bytes.substr(0, whole);
        bytes.erase(0, whole);
        for (const auto& next : stray.push({t == "@" ? 1 : 0, t == "@" ? "</think>" : t, {}}, room)) {
          add(parser.push(next.text));
          --room;
        }
        if (stray.ended()) break;
      }
      out["ended"] = stray.held() > 0;  // at the end of the turn too
      std::string why = "stop";
      add(parser.finish(why));
      return out;
    };
    // The ways a text can fall into tokens: a character each, one cut anywhere, and the calls' markers as tokens.
    const auto ways = [](const std::string& text) {
      const auto split = [](const std::vector<std::string>& in, const std::string& mark) {
        std::vector<std::string> out;
        for (const std::string& s : in) {
          size_t from = 0;
          for (size_t at; (at = s.find(mark, from)) != std::string::npos; from = at + mark.size()) {
            if (at > from) out.push_back(s.substr(from, at - from));
            out.push_back(mark);
          }
          if (from < s.size()) out.push_back(s.substr(from));
        }
        return out;
      };
      std::vector<std::vector<std::string>> out{split(split(split({text}, "@"), "<tool_call>"), "</tool_call>"), {}};
      for (const char c : text) out[1].push_back(std::string(1, c));
      for (size_t at = 1; at < text.size(); ++at) out.push_back(split({text.substr(0, at), text.substr(at)}, "@"));
      return out;
    };
    // A plain answer: `want` is its content, "|END" after it where the tag ended it.
    const auto plain = [&](const std::string& text, const std::string& want) {
      for (const auto& way : ways(text))
        for (const bool stream_calls : {false, true}) {
          const json got = delivered(way, true, stream_calls);
          if (got["content"].get<std::string>() + (got["ended"] ? "|END" : "") == want && got["calls"].empty()) continue;
          std::printf("  delivers %s\n", got.dump().c_str());
          return false;
        }
      return true;
    };
    // An answer with a tool marker: content, arguments and calls are those of a server without the guard.
    const auto untouched = [&](const std::string& text) {
      for (const auto& way : ways(text))
        for (const bool stream_calls : {false, true}) {
          const json got = delivered(way, true, stream_calls), want = delivered(way, false, stream_calls);
          if (got == want) continue;
          std::printf("  delivers %s\n  not      %s\n", got.dump().c_str(), want.dump().c_str());
          return false;
        }
      return true;
    };
    EXPECT(plain("4558\n@\n\n4558", "4558\n|END"));
    EXPECT(plain("a@b\n@", "a</think>b\n|END"));  // in the middle of a line
    for (const std::string blank : {" ", "   ", "\r", "\f"})  // an indented tag, or one after any other character
      EXPECT(plain("4558\n" + blank + "@\n@", "4558\n" + blank + "</think>\n|END"));
    EXPECT(delivered({"4558\n", "</think>", "\n"}, true, false)["content"] == "4558\n</think>\n");  // spelled out
    EXPECT(delivered({"4558\n", "", "@", "\n", "@"}, true, false)["content"] == "4558\n</think>\n");  // "": half a character
    // Before any visible text a tag is text; the next one at a line's start after some ends the answer.
    EXPECT(plain("@\n\n4558\n@", "</think>\n\n4558\n|END"));
    EXPECT(plain("@4558\n@", "</think>4558\n|END"));
    EXPECT(plain("\n  @\n@\n2436\n@", "\n  </think>\n</think>\n2436\n|END"));
    EXPECT(plain("\r\f\v\n@\n@", "\r\f\v\n</think>\n</think>"));
    // Prose that is close to code: the rule still holds.
    for (const std::string line : {"   three spaces", "a\tb", "a    b", "~~ about ~~", "~ ~ ~", "~~\n~", "a\n  \n ", "<tool", "<function", "\"a\" 'b' \\ * # > -"})
      EXPECT(plain(line + "\n@\nb", line + "\n|END"));
    // From the first sign of code on every tag is text: fences, spans, indented code, closed or not.
    for (const std::string code : {"`", "a `b` c", "\\`", "```\nx\n```\nDone.", "~~~", "a ~~~ b", "~~~~\nx\n~~~~", "    x", "  \n    x", "\tx", "   \tx", "\t", "    "}) {
      EXPECT(plain(code + "\n@\n\nb\n@", code + "\n</think>\n\nb\n</think>"));
      EXPECT(plain("@\nSo:\n" + code + "\n@", "</think>\nSo:\n" + code + "\n</think>"));
    }
    // Code that Markdown shows and a reader of single lines does not see: a fence in a list, a code span after a link
    // title with a backtick, code by four spaces, code by a tab, a tab in a fence.
    const std::string item = " item\n  ```\n  ";
    EXPECT(plain("- First" + item + "example\n- Second" + item + "@\n  ```\nDone.", "- First" + item + "example\n- Second" + item + "</think>\n  ```\nDone."));
    EXPECT(plain("[manual](doc \"type a ` here\") then `prefix\n@\nsuffix` stays.", "[manual](doc \"type a ` here\") then `prefix\n</think>\nsuffix` stays."));
    EXPECT(plain("Example:\n\n    @\n    more\n\nDone.\n@", "Example:\n\n    </think>\n    more\n\nDone.\n</think>"));
    EXPECT(plain("Example:\n\n\t@\n\tmore\n\nDone.\n@", "Example:\n\n\t</think>\n\tmore\n\nDone.\n</think>"));
    EXPECT(plain(" ```text\n\t```\n@\n ```\nDone.", " ```text\n\t```\n</think>\n ```\nDone."));

    // From the first tool marker on the guard does nothing, whatever the marker turns out to be.
    const std::string open = "<tool_call>\n<function=bash>\n<parameter=command>\n";
    const std::string close = "\n</parameter>\n</function>\n</tool_call>";
    const std::string quoted = open + "echo '</tool_call>\n@'" + close;
    const std::string placeholder = "<tool_call>\n<function=function_name>\n</function>\n</tool_call>\n2436\n@\n2436";
    for (const std::string& text : std::vector<std::string>{
             open + "grep '\n@' ```\n" + close + "\n@\nb\n@", quoted, quoted + "\n@\n2436", placeholder, "Write " + placeholder,
             "<function=function_name>\n2436\n@\n2436", "It writes <tool_call> first.\n4558\n@", "<tool_call>\n@\n@",
             "<tool_call>\n<parameter=bash>\n@", open + "x\n@", open + "echo '</function>\n</tool_call>\n@",
             "@```\n" + open + "x" + close, "@\n```\n" + open + "x" + close, "@\n\n" + open + "x" + close + "\n@",
             "Now:\n" + open + "a" + close + "\n@\n" + open + "b" + close, "```\n" + open + "x\n```\nSo.\n@"})
      EXPECT(untouched(text));
    const auto whole = [&](const std::string& text, bool stream_calls) { return delivered(ways(text)[0], true, stream_calls); };
    EXPECT(whole(quoted, true)["calls"] == json::parse(R"([["bash","{\"command\":\"echo '</tool_call>\\n</think>'\"}"]])"));
    EXPECT(whole(quoted, true)["content"] == "");
    for (const bool stream_calls : {false, true}) {
      const json got = whole(placeholder, stream_calls);
      EXPECT(got["calls"].empty() && got["content"] == placeholder.substr(0, placeholder.find('@')) + "</think>\n2436");
    }
    // A tag right before a fence: the fence does not open its line, so the block after it is a call.
    const std::string f = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
    for (const auto& way : ways("@```\n" + f))
      for (const bool stream_calls : {false, true}) {
        const json got = delivered(way, true, stream_calls);
        EXPECT(got["calls"] == json::parse(R"([["f","{}"]])") && got == delivered(way, false, stream_calls));
      }
    // A tag that would end the answer waits for what follows its whitespace. A call: all of it is delivered, and the
    // guard is off from there on. Anything else, or nothing more: the answer ends at the tag.
    const std::string call = open + "x" + close;
    for (const std::string& text : std::vector<std::string>{
             "2436\n@\n\n" + call, "2436\n@" + call + "\n@\n2436\n@", "2436\n@ \r\f\v\t\n    " + call + "@",
             "2436\n@\n" + f, "2436\n@\n<function=f>\n@", "2436\n@<tool_call> is text.\n@"})
      EXPECT(untouched(text));
    EXPECT(whole("2436\n@\n\n" + call, true)["calls"] == json::parse(R"([["bash","{\"command\":\"x\"}"]])"));
    for (const std::string& after : std::vector<std::string>{
             "", "\n\n", " ", "\n<", "\n<tool_cal", "<function", "\n<b>", "\n@", "\n@\n" + call, "`" + call,
             "\n2436\n" + call, "\u00e9" + call})
      EXPECT(plain("2436\n@" + after, "2436\n|END"));
    // Whitespace is Unicode's, before the tag and after it. The wait ends with the 16th token held that shows nothing.
    for (const std::string blank : {" ", "\f", "\u0085", "\u00a0", "\u1680", "\u2000", "\u200a", "\u2028", "\u2029", "\u202f",
                                    "\u205f", "\u3000"}) {
      EXPECT(untouched("2436\n@\n" + blank + call) && untouched(blank + "\n@\n2436"));
      EXPECT(plain("2436\n@" + blank + "2436\n" + call, "2436\n|END"));
    }
    for (const std::string mark : {"\u200b", "\ufeff", "\u2010"})  // these are no whitespace
      EXPECT(plain("2436\n@" + mark + call, "2436\n|END") && plain(mark + "\n@\n2436", mark + "\n|END"));
    for (const int blanks : {14, 15, 16}) {
      std::vector<std::string> way{"2436\n", "@"};
      way.insert(way.end(), blanks, "\n");
      way.insert(way.end(), {"<tool", "_call>"});
      EXPECT(delivered(way, true, false)["ended"] == (blanks > 14));
    }
    // Half a character after the tag is no call; `room` counts the tokens that may still be sent, the tag included.
    EXPECT(delivered({"2436\n", "@", "", "\u00e9", call}, true, false) == delivered({"2436\n", "@", "2"}, true, false));
    for (const int limit : {2, 3, 4})
      EXPECT(delivered({"2436\n", "@", "\n", "<tool", "_call>"}, true, false, limit)["ended"]);
    EXPECT(!delivered({"2436\n", "@", "\n", "<tool", "_call>"}, true, false, 5)["ended"]);
    {
      StrayThinkEnd stray(1);
      stray.push({0, "2436\n", {}}, 9);
      EXPECT(stray.push({1, "</think>", {{7, -0.5f}}}, 8).empty() && stray.held() == 1 && !stray.ended());
      const auto sent = stray.push({3, "<tool_call>", {{8, -1.5f}}}, 8);
      EXPECT(sent.size() == 2 && sent[0].id == 1 && sent[0].top.at(0).token == 7 && sent[1].id == 3 && sent[1].top.at(0).token == 8);
      EXPECT(stray.held() == 0 && !stray.ended());
    }
    // A tokenizer without the tag has nothing to end the answer with.
    StrayThinkEnd none(-1);
    none.push({0, "4558\n", {}}, 9);
    EXPECT(none.push({-1, "x", {}}, 8).size() == 1);
  }
  {
    // reports/api-compat-checklist.md gap 2: an image part is rendered as the placeholder `[image]` (no
    // vision encoder yet) instead of a 400, which ends the turn in Codex; the text parts stay as they are.
    // On chat completions (Cline's `image_url` part) ...
    json chat = json::parse(R"({"messages":[{"role":"user","content":[{"type":"text","text":"What is in this image?"},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}},
      {"type":"text","text":"Be brief."}]}],"chat_template_kwargs":{"enable_thinking":false}})");
    bool ok = true;
    std::string t;
    try {
      t = ragon::serve::parse_request(chat, true).prompt_text;
    } catch (const std::exception&) {
      ok = false;
    }
    EXPECT(ok);
    EXPECT(t.find("What is in this image?[image]Be brief.") != std::string::npos);
    EXPECT(t.find("base64") == std::string::npos);
    // ... and on the Responses path (Codex's `input_image` part).
    json resp = json::parse(R"({"reasoning":{"effort":"none"},"input":[{"type":"message","role":"user","content":[
      {"type":"input_text","text":"What is in this image?"},
      {"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgo="}]}]})");
    ok = true;
    t.clear();
    try {
      t = ragon::serve::parse_responses_request(resp).prompt_text;
    } catch (const std::exception&) {
      ok = false;
    }
    EXPECT(ok);
    EXPECT(t.find("What is in this image?[image]") != std::string::npos);
    EXPECT(t.find("base64") == std::string::npos);
  }
  {
    // Stop strings while streaming multi-byte text (the sglang#40529 family): the hold-back used to count
    // bytes, split a character, and the chunk's JSON dump then threw and ended the stream. Fed one byte
    // at a time (harsher than the decoder, which hands over whole characters): every piece is valid
    // UTF-8, the pieces add up to the text before the stop string, and the stop string never appears.
    const std::string text = "用中文写三句话。长城很长，很古老。完毕之后再写一句。";
    for (const std::string stop : {"完毕", "END", "很古老", "。"}) {
      ragon::serve::StopScanner s({stop});
      std::string out;
      bool pieces_valid = true;
      for (char c : text) {
        const std::string piece = s.push(std::string(1, c));
        pieces_valid = pieces_valid && valid_utf8(piece);
        out += piece;
        if (s.stopped()) break;
      }
      out += s.finish();
      const size_t at = text.find(stop);
      EXPECT(pieces_valid);
      EXPECT(out == (at == std::string::npos ? text : text.substr(0, at)));
      EXPECT(s.stopped() == (at != std::string::npos));
    }
  }
  {
    // The earliest of several stop strings wins; an empty stop string is ignored; no stops: all text.
    ragon::serve::StopScanner s({"", "</function", "STOP"});
    std::string out;
    for (const std::string piece : {"call <", "/funct", "ion> and STOP"}) out += s.push(piece);
    EXPECT(s.stopped() && out == "call ");
    ragon::serve::StopScanner none({});
    EXPECT(none.push("é") == "é" && none.push("\xE9\x95") == "" && none.push("\xBF") == "\xE9\x95\xBF");
  }
  {
    // vllm#27572 class: a chat stream that fails after its headers still ends with a finish chunk and
    // [DONE] after the error (it used to stop at the error object), and its finish_reason is not "stop".
    const json finish = {{"id", "chatcmpl-1"}, {"object", "chat.completion.chunk"},
                         {"choices", json::array({json{{"index", 0}, {"delta", json::object()},
                                                       {"finish_reason", ragon::serve::kStreamErrorFinish}}})}};
    const std::string tail = ragon::serve::stream_error_tail(
        json{{"error", {{"message", "bad \xE9"}, {"type", "server_error"}}}}, finish);
    std::vector<std::string> events;
    for (size_t at = 0, end; (end = tail.find("\n\n", at)) != std::string::npos; at = end + 2)
      events.push_back(tail.substr(at, end - at));
    EXPECT(events.size() == 3);
    if (events.size() == 3) {
      EXPECT(events[0].rfind("data: ", 0) == 0 && json::parse(events[0].substr(6)).contains("error"));
      const json chunk = json::parse(events[1].substr(6));
      EXPECT(chunk["choices"][0]["finish_reason"] == "error");
      EXPECT(events[2] == "data: [DONE]");
    }
  }
  {
    // Context overflow in the shape the clients recognise (reports/api-compat-checklist.md §5): code
    // context_length_exceeded, type invalid_request_error, and a message LiteLLM ("maximum context length
    // is") and Cline ("context length", "maximum context") match. A prompt that fills the context leaves
    // no room for one output token, so it overflows too.
    using ragon::serve::exceeds_context;
    EXPECT(!exceeds_context(65535, 65536) && exceeds_context(65536, 65536) && exceeds_context(70000, 65536));
    const json e = ragon::serve::context_overflow_error(70000, 65536)["error"];
    EXPECT(e["code"] == "context_length_exceeded" && e["type"] == "invalid_request_error");
    const std::string m = e["message"];
    EXPECT(m.rfind("This model's maximum context length is 65536 tokens.", 0) == 0);
    EXPECT(m.find("70000 input tokens") != std::string::npos && m.find("context length") != std::string::npos);
    EXPECT(std::string(ragon::serve::ContextOverflow(70000, 65536).what()) == m);
  }
  {
    // A dump never throws on bytes that are not UTF-8 (half a character): they become U+FFFD.
    bool ok = true;
    std::string out;
    try {
      out = ragon::serve::dump_json(json{{"delta", std::string("ok \xE9\x95")}});
    } catch (const std::exception&) {
      ok = false;
    }
    EXPECT(ok && valid_utf8(out) && out.find("\xEF\xBF\xBD") != std::string::npos);
  }
  {
    // Logprobs (API §3): the log-softmax of the raw logits, exact values on a small row, in vLLM's order
    // (the chosen token first, then the top k by rank without it; ties to the lower id, as greedy picks).
    using ragon::serve::top_logprobs;
    auto near = [](double a, double b) { return std::fabs(a - b) < 1e-5; };
    const std::vector<float> row = {1.f, 3.f, 2.f, 0.f};
    // m = 3; log(e^-2 + 1 + e^-1 + e^-3) = log(1.5530018) = 0.4401897; logprob(i) = row[i] - 3 - 0.4401897.
    const double lse = 0.44018970;
    auto ok = top_logprobs(row, 1, 2);  // the argmax chosen: k entries
    EXPECT(ok.size() == 2);
    if (ok.size() == 2) {
      EXPECT(ok[0].token == 1 && near(ok[0].logprob, -lse));
      EXPECT(ok[1].token == 2 && near(ok[1].logprob, -1 - lse));
      EXPECT(ok[0].logprob <= 0.f);  // the argmax's logprob never rounds above 0
    }
    auto off = top_logprobs(row, 3, 2);  // the chosen token outside the top k: k + 1 entries, chosen first
    EXPECT(off.size() == 3);
    if (off.size() == 3) {
      EXPECT(off[0].token == 3 && near(off[0].logprob, -3 - lse));
      EXPECT(off[1].token == 1 && near(off[1].logprob, -lse));
      EXPECT(off[2].token == 2 && near(off[2].logprob, -1 - lse));
    }
    auto only = top_logprobs(row, 0, 0);  // k = 0: the chosen token alone
    EXPECT(only.size() == 1 && only[0].token == 0 && near(only[0].logprob, -2 - lse));
    auto all = top_logprobs(row, 2, 4);  // k = the vocabulary: every token once, probabilities summing to 1
    double total = 0;
    for (const auto& e : all) total += std::exp(e.logprob);
    EXPECT(all.size() == 4 && near(total, 1.0) && all[0].token == 2 && all[1].token == 1 && all[2].token == 0 && all[3].token == 3);
    const std::vector<float> tie = {2.f, 2.f, 1.f};  // log(2 + e^-1) = 0.8619948
    auto t1 = top_logprobs(tie, 0, 1);
    EXPECT(t1.size() == 1 && t1[0].token == 0 && near(t1[0].logprob, -0.8619948));
    auto t2 = top_logprobs(tie, 1, 1);  // the tie's lower id ranks first; the chosen one still heads the list
    EXPECT(t2.size() == 2 && t2[0].token == 1 && t2[1].token == 0 && near(t2[1].logprob, -0.8619948));
    EXPECT(top_logprobs(std::vector<float>{}, 0, 2).empty());
    // The request fields as vLLM validates them.
    auto parses = [](const char* text, bool chat) {
      try {
        return std::optional<ragon::serve::Request>(ragon::serve::parse_request(json::parse(text), chat));
      } catch (const std::invalid_argument&) {
        return std::optional<ragon::serve::Request>();
      }
    };
    auto c1 = parses(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":3})", true);
    EXPECT(c1 && c1->logprobs && c1->top_logprobs == 3);
    auto c0 = parses(R"({"messages":[{"role":"user","content":"hi"}]})", true);
    EXPECT(c0 && !c0->logprobs && c0->top_logprobs == 0);
    EXPECT(!parses(R"({"messages":[{"role":"user","content":"hi"}],"top_logprobs":2})", true));  // needs logprobs: true
    EXPECT(!parses(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":21})", true));
    EXPECT(!parses(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":2})", true));  // chat: a boolean
    auto p2 = parses(R"({"prompt":"hi","logprobs":2})", false);
    EXPECT(p2 && p2->logprobs && p2->top_logprobs == 2);
    auto p0 = parses(R"({"prompt":"hi","logprobs":0})", false);
    EXPECT(p0 && p0->logprobs && p0->top_logprobs == 0);
    auto pn = parses(R"({"prompt":"hi","logprobs":null})", false);
    EXPECT(pn && !pn->logprobs);
    EXPECT(!parses(R"({"prompt":"hi","logprobs":21})", false) && !parses(R"({"prompt":"hi","logprobs":-1})", false));
  }
  {
    // Two A/B runs (2026-11-03): four agent messages that ended a turn as text because the parser kept back a
    // call it would not send, two of them the task's last answer (an empty patch: django-15554, django-13033). The
    // model's own outputs, verbatim. The request offered `exec` (Codex's code mode) and nothing else.
    const json offered = json::parse(R"([{"type":"function","function":{"name":"exec","parameters":{"type":"object",
      "properties":{"input":{"type":"string"}},"required":["input"]}}}])");
    // django-15554: a call to a shell command the model took for a tool. SGLang sends it as a call; the client
    // answers it as unsupported and the turn goes on.
    {
      OutputParser p(false, offered);
      auto d = feed(p, R"RAGON(<tool_call>
<function=ragon-search>
<parameter=--read>
Django FilteredRelation multiple same relation different conditions only one join generated ticket fix
</parameter>
</function>
</tool_call>)RAGON");
      EXPECT(d.content.empty() && d.tool_calls.size() == 1);
      if (d.tool_calls.size() == 1) {
        EXPECT(d.tool_calls[0].name == "ragon-search");
        EXPECT(json::parse(d.tool_calls[0].arguments)["--read"] ==
               "Django FilteredRelation multiple same relation different conditions only one join generated ticket fix");
      }
    }
    // sympy-19040: the function named in a `<parameter=` tag, the offered `exec`.
    {
      OutputParser p(false, offered);
      auto d = feed(p, R"RAGON(<tool_call>
<parameter=exec>
<parameter=input>
const r = await tools.exec_command({cmd: "cd /testbed && grep -n 'def get_ring' sympy/polys/domains/domain.py sympy/polys/domains/*.py 2>/dev/null; grep -rn 'class PolyRing' sympy/polys/domains/"});
text(r.output);

</parameter>
</function>
</tool_call>)RAGON");
      EXPECT(d.content.empty() && d.tool_calls.size() == 1);
      if (d.tool_calls.size() == 1) {
        EXPECT(d.tool_calls[0].name == "exec");
        const json a = json::parse(d.tool_calls[0].arguments);
        EXPECT(a.size() == 1 && a["input"].get<std::string>().find("const r = await tools.exec_command(") == 0);
      }
    }
    // sympy-13757: a call to `exec_command` (not offered) that the answer ended after `</function>`, with no
    // `</tool_call>`.
    {
      OutputParser p(false, offered);
      auto d = feed(p, R"RAGON(<tool_call>
<function=exec_command>
<parameter=cmd>
cd /testbed && python - <<'EOF' 2>&1 | grep -v -i "warn\|collections\|MutableSet\|Callable\|plotting\|OrderedSet\|^  from"
from sympy import Symbol, Poly
from sympy.polys.polytools import Poly as P

orig = P._mul_ground
def traced(self, g):
    print('>> _mul_ground(self=%r, g=%r)' % (self, g))
    try:
        r = orig(self, g)
        print('<< -> %r' % (r,))
        return r
    except Exception as e:
        print('<< raised %r' % (e,))
        raise
P._mul_ground = traced

x = Symbol('x')
print('=== Poly(1,x) * x')
try:
    r = P(1, x) * x
    print('result:', repr(r), type(r))
except Exception as e:
    print('raised', repr(e))
EOF
</parameter>
</function>
)RAGON");
      EXPECT(d.content.empty() && d.tool_calls.size() == 1);
      if (d.tool_calls.size() == 1) {
        EXPECT(d.tool_calls[0].name == "exec_command");
        EXPECT(json::parse(d.tool_calls[0].arguments)["cmd"].get<std::string>().find("cd /testbed && python - <<") == 0);
      }
    }
    // django-13033: prose, then `apply_patch` with the patch tool off.
    {
      OutputParser p(false, offered);
      auto d = feed(p, R"RAGON(Applying the patch now.

<tool_call>
<function=apply_patch>
<parameter=files>
[{"filePath": "django/db/models/sql/query.py", "diff": "@@ -1455,6 +1455,27 @@\n             if name == 'pk':\n                 name = opts.pk.name\n \n+            # If the name is the attname of a foreign key whose column lives\n+            # in the current table (e.g. a self-referential foreign key),\n+            # resolve it as the concrete column instead of joining through\n+            # the relation. The column holds the same value, and this avoids\n+            # an unnecessary join.\n+            if (\n+                hasattr(field, 'attname')\n+                and name == field.attname\n+                and pos + 1 == len(names)\n+                and field.many_to_one\n+                and field.model._meta.concrete_model == opts.model\n+            ):\n+                final_field = field.target_field\n+                targets = (final_field,)\n+                cur_names_with_path[1].append(PathInfo(\n+                    from_model=opts.model, to_model=field.related_model,\n+                    direct=True, transform=None, target_fields=(field.target_field,),\n+                    filter_params=field.get_extra_descriptor_filter(),\n+                    path_fields=(),\n+565440000                    join_field=field,\n+                    related_model=field.related_model,\n+                    is_reverse=True,\n+2147483648                    m2m=field.many_to_many,\n+1073741824                    m2m_field=None,\n+33554432                    m2m_reverse_field=None,\n+329985856                    m2m_target_fields=(),\n+                    filtered_relation=None,\n+                ))\n+                names_with_path.append(cur_names_with_path)\n+                break\n+\n             field = None\n             filtered_relation = None\n"}]
</parameter>
</function>
</tool_call>)RAGON");
      EXPECT(d.content == "Applying the patch now.\n\n" && d.tool_calls.size() == 1);
      if (d.tool_calls.size() == 1) {
        EXPECT(d.tool_calls[0].name == "apply_patch");
        EXPECT(json::parse(d.tool_calls[0].arguments).contains("files"));
      }
    }
    // What stays text: the template's placeholder (vllm#58147, above), a misnamed block whose `<parameter=` name is
    // not offered, and a name with spaces, also when the answer ends inside the block. A call cut off before its
    // `</function>` is neither: half a call is no answer.
    {
      OutputParser p(false, offered);
      const std::string t = "<tool_call>\n<parameter=shell>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>";
      auto d = feed(p, t);
      EXPECT(d.tool_calls.empty() && d.content == t);
    }
    {
      OutputParser p(false, offered);
      const std::string t = "<tool_call>\n<function=run a command>\n</function>\n</tool_call>";
      auto d = feed(p, t);
      EXPECT(d.tool_calls.empty() && d.content == t);
    }
    {
      OutputParser p(false, offered);
      const std::string t = "Write <tool_call><function=function_name> first.";
      auto d = feed(p, t);
      EXPECT(d.tool_calls.empty() && d.content == t);
    }
    {
      OutputParser p(false, offered);
      const std::string t = "<tool_call>\n<function=exec>\n<parameter=input>\ntext(1);";
      auto d = feed(p, t);
      EXPECT(d.tool_calls.empty() && d.content.empty());
    }
  }
  // How a Responses object ends: the last event's name follows the status.
  {
    const auto ended = [](const std::string& finish, bool repetition_completed) {
      json r = {{"status", "in_progress"}};
      const std::string event = ragon::serve::end_response(r, finish, repetition_completed);
      EXPECT(event == "response." + r["status"].get<std::string>());
      return r;
    };
    for (const bool report : {false, true}) {
      EXPECT(ended("stop", report) == json({{"status", "completed"}}));
      EXPECT(ended("length", report) ==
             json({{"status", "incomplete"}, {"incomplete_details", {{"reason", "max_output_tokens"}}}}));
    }
    EXPECT(ended("tool_calls", false) == json({{"status", "completed"}}));
    EXPECT(ended("malformed_tool_call", false) ==
           json({{"status", "incomplete"}, {"incomplete_details", {{"reason", "malformed_tool_call"}}}}));
    EXPECT(ended("repetition", false) == json({{"status", "incomplete"}, {"incomplete_details", {{"reason", "repetition"}}},
                                               {"stop_reason", "repetition"}}));
    EXPECT(ended("repetition", true) == json({{"status", "completed"}, {"stop_reason", "repetition"}}));
  }
  // Admission control on host memory (serve/admission.hpp; BATCHING §5.6, phase 0).
  {
    using namespace ragon::serve;
    ragon::ModelConfig c;  // Qwen3.8-27B's shapes (MODEL §5)
    c.layers = 64;
    c.kv_heads = 4;
    c.head_dim = 256;
    c.lin_k_heads = 16;
    c.lin_v_heads = 48;
    c.lin_k_dim = 128;
    c.lin_v_dim = 128;
    c.conv_kernel = 4;
    for (int i = 0; i < 64; ++i) c.full_attention.push_back(i % 4 == 3);
    // 64 KB of BF16 KV a token; the DeltaNet state 151 MB and the conv window 5.9 MB, twice (snap); the ring 168 MB.
    const size_t s64 = session_bytes(c, 65536, true);
    EXPECT(s64 == size_t(65536) * 65536 + 2 * (size_t(48) * 48 * 128 * 128 * 4 + size_t(48) * 10240 * 3 * 4) +
                      kDraftRingBytes + size_t(65536) * 4);
    EXPECT(s64 > size_t(4.6e9) && s64 < size_t(4.8e9));  // node-b, 2026-11-04: 4.2-4.6 GB a session measured
    EXPECT(session_bytes(c, 262144, true) - s64 == size_t(262144 - 65536) * (65536 + 4));
    const MemoryPlan two = plan_memory(c, size_t(23.47e9), 2, 65536, true);
    EXPECT(two.total() == two.weights + 2 * s64 + kScratchBytes);
    // The start refused when the plan and the reserve exceed what is available (the case that froze node-b would
    // be eight such sessions beside another server), allowed when they fit; and the reason names the shortfall.
    const long need_mb = static_cast<long>(two.total() >> 20);
    EXPECT(refuse_start(two, need_mb + 16384, 16384).empty());
    const std::string why = refuse_start(two, need_mb + 16383, 16384);
    EXPECT(!why.empty() && why.find("short by 1 MB") != std::string::npos);
    EXPECT(refuse_start(plan_memory(c, size_t(23.47e9), 8, 262144, true), 110000, 16384).find("8 sessions") !=
           std::string::npos);
    EXPECT(refuse_start(two, -1, 16384).empty());  // no /proc/meminfo: nothing to judge by
    // A request is refused below the admission reserve only.
    EXPECT(refuse_request(8192, 8192).empty());
    EXPECT(refuse_request(8191, 8192).find("host memory low: 8191 MB") == 0);
    EXPECT(refuse_request(-1, 8192).empty());
    // MemAvailable read from a /proc/meminfo-shaped file.
    const std::string path = "/tmp/ragon-api-tests-meminfo";
    if (FILE* f = std::fopen(path.c_str(), "w")) {
      std::fputs("MemTotal:       127535456 kB\nMemFree:         1000 kB\nMemAvailable:   41870336 kB\n", f);
      std::fclose(f);
      EXPECT(mem_available_mb(path) == 40889);
      std::remove(path.c_str());
    }
    EXPECT(mem_available_mb("/nonexistent/meminfo") == -1);
#if defined(__linux__) || defined(_WIN32)
    // The host this runs on has a figure to judge by, on Linux and on Windows alike.
    EXPECT(host_available_mb() > 0);
#endif

    // Auto-size (BATCHING §5.6, the owner's decision of 2026-11-04): what is not given is chosen by the same plan.
    // node-b with nothing else on the GPU (§3.5): 109,423 MiB available, weights 23.47 GB, the 16,384 MiB reserve.
    const size_t w = size_t(23.47e9), vis = kScratchBytes + (size_t(1100 + 512) << 20);
    const long nodeb = 109423, reserve = 16384;
    auto choose = [&](long avail, size_t scratch, std::optional<int> s, std::optional<int> ctx, bool on = true) {
      return choose_size(c, w, scratch, true, avail, reserve, 262144, s, ctx, on);
    };
    auto fits = [&](int n, int ctx, long avail, size_t scratch) {
      return refuse_start(plan_memory(c, w, n, ctx, true, false, scratch), avail, reserve).empty();
    };
    for (size_t scratch : {kScratchBytes, vis}) {  // images off (§3.5's table) and on (the default)
      // Four sessions at the full context are refused (§3.5: 1 GB short), three fit: three at 262,144, batch three.
      EXPECT(!fits(4, 262144, nodeb, scratch) && fits(3, 262144, nodeb, scratch));
      const SizeChoice a = choose(nodeb, scratch, {}, {});
      EXPECT(a.sessions == 3 && a.max_context == 262144 && a.sessions_auto && a.context_auto && a.sized);
    }
    // The plan_memory default scratch is the start check's when images are off.
    EXPECT(plan_memory(c, w, 3, 262144, true).total() == plan_memory(c, w, 3, 262144, true, false, kScratchBytes).total());
    // --sessions 4 given: the longest context four fit, halving from the full one (§3.5: 131,072 passes, 196,608 is
    // not a halving).
    {
      const SizeChoice a = choose(nodeb, kScratchBytes, 4, {});
      EXPECT(a.sessions == 4 && a.max_context == 131072 && !a.sessions_auto && a.context_auto);
      EXPECT(!fits(4, 262144, nodeb, kScratchBytes) && fits(4, 131072, nodeb, kScratchBytes));
    }
    // --max-context given: only the sessions are chosen, as many as fit (P4f: up to kAutoSessionsCap, 32).
    {
      const SizeChoice a = choose(nodeb, vis, {}, 262144);
      EXPECT(a.sessions == 3 && a.max_context == 262144 && a.sessions_auto && !a.context_auto);
      const SizeChoice b = choose(nodeb, kScratchBytes, {}, 65536);
      EXPECT(b.sessions > 4 && b.sessions < kAutoSessionsCap && b.max_context == 65536);
      EXPECT(fits(b.sessions, 65536, nodeb, kScratchBytes) && !fits(b.sessions + 1, 65536, nodeb, kScratchBytes));
    }
    // Both given: today's check exactly, nothing chosen (an over-large pair is left to the start check to refuse).
    {
      const SizeChoice a = choose(nodeb, kScratchBytes, 8, 262144);
      EXPECT(a.sessions == 8 && a.max_context == 262144 && !a.sessions_auto && !a.context_auto);
    }
    // A smaller box: one session does not fit at 262,144 or 131,072, so the context halves to 65,536 and the
    // sessions are then as many as fit there (one).
    {
      const SizeChoice a = choose(50000, kScratchBytes, {}, {});
      EXPECT(a.sessions == 1 && a.max_context == 65536);
      EXPECT(!fits(1, 131072, 50000, kScratchBytes) && fits(1, 65536, 50000, kScratchBytes) &&
             !fits(2, 65536, 50000, kScratchBytes));
    }
    // Too small even for one session at the floor: one at the floor, which the start check refuses (exit 3).
    {
      const SizeChoice a = choose(40000, kScratchBytes, {}, {});
      EXPECT(a.sessions == 1 && a.max_context == kAutoContextFloor);
      EXPECT(!refuse_start(plan_memory(c, w, a.sessions, a.max_context, true), 40000, reserve).empty());
      const SizeChoice b = choose(40000, kScratchBytes, 2, {});  // --sessions given: kept, the floor refused
      EXPECT(b.sessions == 2 && b.max_context == kAutoContextFloor);
    }
    // Auto-size off, MemAvailable unknown, or no reserve: today's defaults fill in what was not given.
    for (const SizeChoice& a : {choose(nodeb, kScratchBytes, {}, {}, false), choose(-1, kScratchBytes, {}, {}),
                                choose_size(c, w, kScratchBytes, true, nodeb, 0, 262144, {}, {})}) {
      EXPECT(a.sessions == kDefaultSessions && a.max_context == kDefaultContext && !a.sessions_auto &&
             !a.context_auto && !a.sized);
    }
    {
      const SizeChoice a = choose(nodeb, kScratchBytes, 3, {}, false);
      EXPECT(a.sessions == 3 && a.max_context == kDefaultContext);
    }
    // A model without max_position_embeddings is sized from today's default context, never beyond it.
    {
      const SizeChoice a = choose_size(c, w, kScratchBytes, true, nodeb, reserve, 0, {}, {});
      EXPECT(a.max_context == kDefaultContext && a.sessions == choose(nodeb, kScratchBytes, {}, kDefaultContext).sessions);
    }
    // The full context read from config.json: under text_config when there is one, else at the top; 0 without.
    const std::string cfg = "/tmp/ragon-api-tests-config.json";
    for (auto [text, want] :
         {std::pair<const char*, int>{R"({"text_config": {"max_position_embeddings": 262144}})", 262144},
          {R"({"max_position_embeddings": 131072})", 131072}, {R"({"text_config": {}})", 0}, {"not json", 0}}) {
      if (FILE* f = std::fopen(cfg.c_str(), "w")) {
        std::fputs(text, f);
        std::fclose(f);
        EXPECT(model_full_context(cfg) == want);
        std::remove(cfg.c_str());
      }
    }
    EXPECT(model_full_context("/nonexistent/config.json") == 0);
  }
  {
    // LORA §5: the model a request names, and the adapter it selects.
    using ragon::serve::adapter_of;
    using ragon::serve::ModelNotFound;
    using ragon::serve::parse_request;
    using ragon::serve::parse_responses_request;
    const std::string base = "qwen3.8-27b";
    EXPECT(adapter_of("", base).empty());
    EXPECT(adapter_of(base, base).empty());
    EXPECT(adapter_of("anything-else", base).empty());  // no '+': the base, as before adapters
    EXPECT(adapter_of(base + "+style_v2.1", base) == "style_v2.1");
    auto throws = [&](const std::string& model, bool not_found) {
      try {
        adapter_of(model, base);
      } catch (const ModelNotFound&) {
        return not_found;
      } catch (const std::invalid_argument&) {
        return !not_found;
      }
      return false;
    };
    EXPECT(throws(base + "+", false));
    EXPECT(throws(base + "+../x", false));
    EXPECT(throws(base + "+a/b", false));
    EXPECT(throws(base + "+.hidden", false));
    EXPECT(throws("other+style", true));
    EXPECT(throws(base + "x+style", true));
    // Without adapters every plain name is answered as the served one, a name in other letters too.
    using ragon::serve::base_model_of;
    for (const std::string& name : {std::string(), base, std::string("made-up-model"), std::string("Qwen3.8-27B")})
      EXPECT(base_model_of(name, base) == base);
    auto refusal = [&](const std::string& model) -> std::string {
      try {
        return "answered as " + base_model_of(model, base);
      } catch (const ModelNotFound&) {
        return "not found";
      } catch (const std::invalid_argument& e) {
        return e.what();
      }
    };
    EXPECT(refusal("other+style") == "not found");
    EXPECT(refusal("Qwen3.8-27B+style") == "not found");
    EXPECT(refusal(base + "+style") == "adapters are not supported on the Metal backend");
    EXPECT(refusal(base + "+a/b").find("the adapter's name must be") != std::string::npos);
    const json chat = {{"model", base + "+style"}, {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}};
    EXPECT(parse_request(chat, true).model == base + "+style");
    const json responses = {{"model", base + "+style"}, {"input", "hi"}};
    EXPECT(parse_responses_request(responses).model == base + "+style");
    EXPECT(parse_request(json{{"prompt", "hi"}}, false).model.empty());
    bool bad_type = false;
    try {
      parse_request(json{{"model", 3}, {"prompt", "hi"}}, false);
    } catch (const std::invalid_argument&) {
      bad_type = true;
    }
    EXPECT(bad_type);
  }
  {  // the version route: the release's name as it was given, null without one
    using ragon::serve::version_answer;
    EXPECT(version_answer("0.9.12.1-rc.2").dump() == R"({"version":"0.9.12.1-rc.2"})");
    EXPECT(version_answer(nullptr).dump() == R"({"version":null})");
    EXPECT(version_answer("").dump() == R"({"version":null})");
  }
  if (known_gaps) std::printf("%d known gaps (not failures; see specs/DREAMFERENCE_RAGON_ENGINE_VALIDATION.md section 18)\n", known_gaps);
  std::printf(failures ? "%d API TEST FAILURES\n" : "all api tests passed\n", failures);
  return failures ? 1 : 0;
}
