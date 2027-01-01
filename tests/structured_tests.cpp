// ragon-structured-tests [TOKENIZER_JSON]: structured output's server side (serve/structured.hpp, stages 2 and 4)
// against the model's vocabulary: every route's response_format, text.format, tool_choice, parallel_tool_calls and
// custom-tool grammars as parse_request and parse_responses_request read them, the
// grammar request_grammar builds from them (and its 400s), and GrammarConstraint driving the masked host sampler to
// an answer that parses and validates. The tokenizer comes as in ragon-grammar-tests; without one, exit 77.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/sampling.hpp"
#include "serve/structured.hpp"

using namespace ragon;
using namespace ragon::serve;
using ragon::grammar::Compiler;
using ragon::grammar::Vocab;

static int failures = 0;
#define EXPECT(cond)                                                                 \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      ++failures;                                                                    \
      std::fprintf(stderr, "%s:%d: EXPECT(%s) failed\n", __FILE__, __LINE__, #cond); \
    }                                                                                \
  } while (0)

namespace {

const Tokenizer* g_tok = nullptr;
Compiler* g_comp = nullptr;
int g_words = 0, g_vocab_size = 0, g_im_end = -1;

std::string tokenizer_path(int argc, char** argv) {
  if (argc > 1) return argv[1];
  if (const char* p = std::getenv("RAGON_TOKENIZER_JSON")) return p;
  // The first snapshot by name that holds one (glob's order), through std::filesystem so that Windows builds it too.
  const char* home = std::getenv("HOME");
  const std::filesystem::path snaps =
      std::filesystem::path(home ? home : "") / ".cache/huggingface/hub/models--RadixArk--Qwen3.8-27B-NVFP4/snapshots";
  std::string out;
  std::error_code ec;
  for (const auto& d : std::filesystem::directory_iterator(snaps, ec)) {
    const std::string f = (d.path() / "tokenizer.json").string();
    if (std::filesystem::exists(f, ec) && (out.empty() || f < out)) out = f;
  }
  return out;
}

const char* kSchema = R"({"type": "object", "properties": {"name": {"type": "string"}, "n": {"type": "integer"},
    "tags": {"type": "array", "items": {"type": "string"}}, "ok": {"type": "boolean"}},
    "required": ["name", "n", "tags", "ok"], "additionalProperties": false})";
const char* kTools = R"([{"type": "function", "function": {"name": "get_weather", "description": "Weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])";

json chat_body() {
  return json{{"model", "m"}, {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})}};
}

// The 400 request_grammar's caller answers: "code|message", "" when it builds.
std::string refusal(const Request& r) {
  try {
    (void)request_grammar(*g_comp, r, AutoToolGrammar::Off);
  } catch (const grammar::Error& e) {
    return e.code + "|" + e.what();
  } catch (const std::invalid_argument& e) {
    return std::string("invalid_request_error|") + e.what();
  }
  return "";
}

void test_parse() {
  json b = chat_body();
  Request r = parse_request(b, true);
  EXPECT(r.response_format.is_null() && !r.tool_choice_required);
  EXPECT(!request_grammar(*g_comp, r, AutoToolGrammar::Off));
  b["response_format"] = {{"type", "text"}};
  EXPECT(parse_request(b, true).response_format.is_null());
  b["response_format"] = {{"type", "json_object"}};
  r = parse_request(b, true);
  EXPECT(r.response_format.value("type", "") == "json_object" && request_grammar(*g_comp, r, AutoToolGrammar::Off));
  b["response_format"] = {{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", json::parse(kSchema)}}}};
  r = parse_request(b, true);
  EXPECT(r.response_format.value("type", "") == "json_schema" && request_grammar(*g_comp, r, AutoToolGrammar::Off));
  b.erase("response_format");
  b["tool_choice"] = "required";
  b["tools"] = json::parse(kTools);
  r = parse_request(b, true);
  EXPECT(r.tool_choice_required && request_grammar(*g_comp, r, AutoToolGrammar::Off));
  b["tools"] = json::array();
  b.erase("tools");
  EXPECT(!request_grammar(*g_comp, parse_request(b, true), AutoToolGrammar::Off));  // required without tools: nothing to call
  b["tool_choice"] = "auto";
  EXPECT(!parse_request(b, true).tool_choice_required);
  // Completions take response_format (stage 4), never tools.
  json cb = {{"model", "m"}, {"prompt", "Answer in JSON:"}};
  EXPECT(!request_grammar(*g_comp, parse_request(cb, false), AutoToolGrammar::Off));
  cb["response_format"] = {{"type", "text"}};
  EXPECT(!request_grammar(*g_comp, parse_request(cb, false), AutoToolGrammar::Off));
  cb["response_format"] = {{"type", "json_object"}};
  EXPECT(request_grammar(*g_comp, parse_request(cb, false), AutoToolGrammar::Off));
  cb["response_format"] = {{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", json::parse(kSchema)}}}};
  EXPECT(request_grammar(*g_comp, parse_request(cb, false), AutoToolGrammar::Off));
  cb["response_format"]["json_schema"]["schema"] = {{"type", "text"}};
  EXPECT(refusal(parse_request(cb, false)) ==
         "invalid_json_schema|response_format.json_schema.schema: 'type' must be one of object, array, string, number, "
         "integer, boolean, null at \"\"");
  cb["response_format"] = {{"type", "json_schema"}};
  EXPECT(refusal(parse_request(cb, false)) == "invalid_request_error|response_format.json_schema.schema must be an object");
  cb["response_format"] = {{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema",
      {{"type", "object"}, {"properties", {{"a", {{"type", "string"}, {"pattern", "x"}}}}}}}}}};
  EXPECT(refusal(parse_request(cb, false)) ==
         "unsupported_json_schema|response_format.json_schema.schema: the keyword 'pattern' at /properties/a is not "
         "supported (supported: type, properties, required, additionalProperties, items, enum, const, anyOf, $ref, $defs)");
  cb["response_format"]["json_schema"]["schema"] = {{"type", "string"}, {"pattern", "a+"}};
  EXPECT(refusal(parse_request(cb, false)).rfind(
             "unsupported_json_schema|response_format.json_schema.schema: the keyword 'pattern' at \"\"", 0) == 0);
}

const char* kApplyPatchLark =
    "start: begin_patch hunk+ end_patch\nbegin_patch: \"*** Begin Patch\" LF\nend_patch: \"*** End Patch\" LF?\n\n"
    "hunk: add_hunk | delete_hunk | update_hunk\nadd_hunk: \"*** Add File: \" filename LF add_line+\n"
    "delete_hunk: \"*** Delete File: \" filename LF\n"
    "update_hunk: \"*** Update File: \" filename LF change_move? change?\n\nfilename: /(.+)/\n"
    "add_line: \"+\" /(.*)/ LF -> line\n\nchange_move: \"*** Move to: \" filename LF\n"
    "change: (change_context | change_line)+ eof_line?\nchange_context: (\"@@\" | \"@@ \" /(.+)/) LF\n"
    "change_line: (\"+\" | \"-\" | \" \") /(.*)/ LF\neof_line: \"*** End of File\" LF\n\n%import common.LF\n";
const char* kCallEnd = "\n</parameter>\n</function>\n</tool_call>";

// A Responses body as Codex sends one: a function tool, then the apply_patch custom tool (index 1).
json responses_body() {
  return json{{"model", "m"},
              {"input", "fix it"},
              {"tool_choice", "auto"},
              {"tools", json::array({json{{"type", "function"}, {"name", "shell"}, {"description", "Run a command"},
                                          {"parameters", {{"type", "object"},
                                                          {"properties", {{"command", {{"type", "string"}}}}}}}},
                                     json{{"type", "custom"}, {"name", "apply_patch"}, {"description", "Edit files"},
                                          {"format", {{"type", "grammar"}, {"syntax", "lark"},
                                                      {"definition", kApplyPatchLark}}}}})}};
}

// Whether the grammar accepts `text` and may stop after it.
bool complete(const grammar::Grammar& g, const std::string& text) {
  grammar::Matcher m(g);
  return m.accept_string(text) && m.can_stop();
}

// Exercise the same start-option parser and request matcher as the servers.
void test_measurement_arms() {
  const std::string free_call = "<tool_call>\n<function=shell>\n<parameter= extra key >\n{anything}\nmore" +
                                std::string(kCallEnd);
  const std::string unknown = "<tool_call>\n<function=unoffered>\n</function>\n</tool_call>";
  json body = responses_body();
  body["tools"][1]["format"]["definition"] = "start: \"PATCH\"\n";
  body["tools"].push_back({{"type", "custom"}, {"name", "exec"},
                           {"format", {{"type", "grammar"}, {"syntax", "regex"}, {"definition", "[0-9]+"}}}});
  const Request mixed = parse_responses_request(body);
  body["tools"].erase(2);
  body["tools"].erase(1);
  const Request ordinary = parse_responses_request(body);
  for (const std::string value : {"names", "custom"}) {
    AutoToolGrammar mode = AutoToolGrammar::Off;
    Switch option{"--auto-tool-grammar", "RAGON_AUTO_TOOL_GRAMMAR", &mode};
    EXPECT(option.set(value));
    const auto g = request_grammar(*g_comp, mixed, mode);
    auto accepts = [&](const std::string& text) {
      if (!g) return false;
      grammar::Matcher m(*g);
      for (int id : g_tok->encode(text))
        if (!m.accept(id)) return false;
      return m.can_stop();
    };
    EXPECT(accepts("some prose\n" + free_call));
    EXPECT(accepts(unknown) == (value == "custom"));
    const std::string patch = grammar::custom_tool_prefix("apply_patch");
    const std::string exec = grammar::custom_tool_prefix("exec");
    EXPECT(accepts(free_call + "\n" + patch + "PATCH" + kCallEnd + "\n" + exec + "42" + kCallEnd));
    EXPECT(g && !accepts(patch + "wrong" + kCallEnd));
    EXPECT(g && !accepts(exec + "wrong" + kCallEnd));
    const auto f = request_grammar(*g_comp, ordinary, mode);
    if (value == "names")
      EXPECT(f && complete(*f, free_call) && !complete(*f, unknown));
    else
      EXPECT(!f);
    EXPECT(auto_tool_grammar_line(true, mode).find("--auto-tool-grammar " + value) != std::string::npos);
    EXPECT(auto_tool_grammar_line(false, mode).find("--auto-tool-grammar " + value) != std::string::npos);
  }
}

// A name offered twice (a function beside the custom tool of that name) is served by every value, as by off.
void test_tool_offered_twice() {
  json body = responses_body();
  body["tools"][1]["format"]["definition"] = "start: \"PATCH\"\n";
  body["tools"].push_back({{"type", "function"}, {"name", "apply_patch"}, {"parameters", {{"type", "object"}}}});
  const Request r = parse_responses_request(body);
  const std::string patch = grammar::custom_tool_prefix("apply_patch");
  for (auto mode : {AutoToolGrammar::Off, AutoToolGrammar::Names, AutoToolGrammar::Custom, AutoToolGrammar::On}) {
    try {
      const auto g = request_grammar(*g_comp, r, mode);
      EXPECT(g && complete(*g, patch + "PATCH" + kCallEnd) && !complete(*g, patch + "wrong" + kCallEnd));
    } catch (const std::exception& e) {
      std::fprintf(stderr, "value %d: %s\n", static_cast<int>(mode), e.what());
      EXPECT(false);
    }
  }
}

// Reviewer-added. Under names and custom every function body is free, an open tool's too. names holds a call to whole
// offered names, one that starts another among them; custom leaves function names alone, even one no grammar can hold.
void test_measurement_arm_names() {
  const std::string end = "</function>\n</tool_call>";
  const std::string body = "<parameter= any <key> >\n& {\"x\": 1}\n</parameter>\n<parameter=\nloose";
  auto call = [&](const std::string& name) { return "<tool_call>\n<function=" + name + ">\n" + body + end; };
  auto function = [](const std::string& name, bool open) {
    return json{{"type", "function"}, {"name", name},
                {"parameters", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}},
                                {"additionalProperties", open}}}};
  };
  json b = responses_body();
  b["tools"] = json::array({function("read", false), function("read_file", true), function("a & b", true)});
  while (b["tools"].size() < 128) b["tools"].push_back(function("tool_" + std::to_string(b["tools"].size()), true));
  auto g = request_grammar(*g_comp, parse_responses_request(b), AutoToolGrammar::Names);
  for (const char* name : {"read", "read_file", "a & b", "tool_127"}) EXPECT(g && complete(*g, "Hi.\n" + call(name)));
  for (const char* name : {"rea", "read_", "read_files", "a &amp; b", "tool_128"}) EXPECT(g && !complete(*g, call(name)));

  b["tools"].push_back(function("a<b", true));
  b["tools"].push_back({{"type", "custom"}, {"name", "exec"},
                        {"format", {{"type", "grammar"}, {"syntax", "regex"}, {"definition", "[0-9]+"}}}});
  const Request r = parse_responses_request(b);
  EXPECT(refusal(r).rfind("invalid_tools|", 0) == 0);
  try {
    g = request_grammar(*g_comp, r, AutoToolGrammar::Custom);
    const std::string exec = grammar::custom_tool_prefix("exec");
    EXPECT(g && complete(*g, call("a<b") + "\n" + call("read_file") + "\n" + exec + "42" + kCallEnd));
    EXPECT(g && !complete(*g, exec + "x" + kCallEnd));
  } catch (const grammar::Error&) {
    EXPECT(!"custom checks no function name");
  }
}

// Compare the serialized grammars, including their tag order, for each legacy request shape.
void test_legacy_arms() {
  using Choice = grammar::ToolCallSpec::Choice;
  for (const std::string offered : {"empty", "functions", "text-custom", "grammar-custom", "mixed"}) {
    json body = responses_body();
    if (offered == "empty") body["tools"].clear();
    if (offered == "functions") body["tools"].erase(1);
    if (offered == "text-custom") body["tools"][1].erase("format");
    if (offered == "grammar-custom") body["tools"].erase(0);
    for (const std::string form : {"auto", "none", "required", "named", "single", "object", "schema"}) {
      json b = body;
      if (form == "named") {
        if (b["tools"].empty()) continue;
        const json& t = b["tools"][0];
        b["tool_choice"] = {{"type", t["type"]}, {"name", t["name"]}};
      }
      if (form == "required" || form == "none") b["tool_choice"] = form;
      if (form == "single") b["parallel_tool_calls"] = false;
      if (form == "object") b["text"]["format"] = {{"type", "json_object"}};
      if (form == "schema") b["text"]["format"] = {{"type", "json_schema"}, {"name", "answer"},
                                                  {"schema", {{"type", "string"}}}};
      const Request r = parse_responses_request(b);
      for (const bool on : {false, true}) {
        const auto actual = request_grammar(*g_comp, r, on ? AutoToolGrammar::On : AutoToolGrammar::Off);
        std::optional<grammar::Grammar> want;
        if (form != "none" && offered != "empty" &&
            (on || form != "auto" || offered == "grammar-custom" || offered == "mixed")) {
          auto spec = tool_spec(r.tools, form == "named" ? Choice::kNamed :
                                form == "required" ? Choice::kRequired : Choice::kAuto, r.custom_formats);
          spec.named = r.tool_choice_named;
          spec.parallel = form != "single";
          spec.json_object = form == "object";
          if (form == "schema") spec.json_schema = b["text"]["format"]["schema"];
          want = g_comp->tool_calls(spec);
        } else if (form == "object" || form == "schema") {
          want = g_comp->response_format(form == "schema" ? std::optional<json>(b["text"]["format"]["schema"]) :
                                         std::nullopt, r.response_format_param);
        }
        EXPECT(bool(actual) == bool(want) && (!actual || actual->ebnf() == want->ebnf()));
        if (form != "auto") {
          for (const char* value : {"custom", "names"}) {
            AutoToolGrammar mode = AutoToolGrammar::Off;
            Switch option{"--auto-tool-grammar", "RAGON_AUTO_TOOL_GRAMMAR", &mode};
            EXPECT(option.set(value));
            const auto other = request_grammar(*g_comp, r, mode);
            EXPECT(bool(other) == bool(want) && (!other || other->ebnf() == want->ebnf()));
          }
        }
      }
    }
  }
}

// An ordinary request (tools, tool_choice auto, no response_format, no custom grammar, parallel calls on) takes no
// grammar unless the setting is on. The requests that ask for one take it whatever the setting.
void test_ordinary() {
  json b = chat_body();
  b["tools"] = json::parse(kTools);
  EXPECT(!request_grammar(*g_comp, parse_request(b, true), AutoToolGrammar::Off));
  EXPECT(request_grammar(*g_comp, parse_request(b, true), AutoToolGrammar::On));
  json rb = responses_body();
  rb["tools"][1].erase("format");  // a custom tool without a grammar asks for none either
  EXPECT(!request_grammar(*g_comp, parse_responses_request(rb), AutoToolGrammar::Off));
  EXPECT(request_grammar(*g_comp, parse_responses_request(rb), AutoToolGrammar::On));
  for (auto mode : {AutoToolGrammar::Off, AutoToolGrammar::On}) {
    json q = b;
    q["response_format"] = {{"type", "json_object"}};
    EXPECT(request_grammar(*g_comp, parse_request(q, true), mode));
    q = b;
    q["tool_choice"] = "required";
    EXPECT(request_grammar(*g_comp, parse_request(q, true), mode));
    q["tool_choice"] = {{"type", "function"}, {"function", {{"name", "get_weather"}}}};
    EXPECT(request_grammar(*g_comp, parse_request(q, true), mode));
    q = b;
    q["parallel_tool_calls"] = false;  // Codex's compaction request
    EXPECT(request_grammar(*g_comp, parse_request(q, true), mode));
    EXPECT(request_grammar(*g_comp, parse_responses_request(responses_body()), mode));  // apply_patch in its Lark grammar
    EXPECT(!request_grammar(*g_comp, parse_request(chat_body(), true), mode));          // no tools
  }
}

// Stage 4: tool_choice named, parallel_tool_calls, the Responses route's text.format and custom-tool grammars.
void test_routes() {
  const std::string weather = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
                              "</tool_call>";
  // Chat, named: calls only, the name fixed; a name that is not offered is the stage 1 400.
  json b = chat_body();
  b["tools"] = json::parse(kTools);
  b["tools"].push_back({{"type", "function"}, {"function", {{"name", "get_time"}, {"parameters", {{"type", "object"}}}}}});
  // Auto, function tools only, with the setting on: free text and calls of offered tools, several at once; a name that
  // is not offered never completes, an offered tool's code-mode alias included.
  std::optional<grammar::Grammar> g = request_grammar(*g_comp, parse_request(b, true), AutoToolGrammar::On);
  std::string alias = weather;
  alias.replace(alias.find("get_weather"), 11, "mcp__w__get_weather");
  EXPECT(g && complete(*g, "No call needed.") && complete(*g, "Let me look.\n\n" + weather) &&
         complete(*g, weather + "\n" + weather) && !complete(*g, alias) && !complete(*g, "Let me look.\n\n" + alias));
  // A function that declares no parameter names (get_time's open schema, ping's none) is called with or without
  // arguments: only its name is checked.
  b["tools"].push_back({{"type", "function"}, {"function", {{"name", "ping"}}}});
  g = request_grammar(*g_comp, parse_request(b, true), AutoToolGrammar::On);
  const std::string time_call =
      "<tool_call>\n<function=get_time>\n<parameter=zone>\nUTC\n</parameter>\n</function>\n</tool_call>";
  const std::string ping_call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
  EXPECT(g && complete(*g, time_call) && complete(*g, ping_call) && complete(*g, weather + "\n" + ping_call) &&
         !complete(*g, "<tool_call>\n<function=pong>\n</function>\n</tool_call>"));
  b["tools"].erase(b["tools"].size() - 1);
  b["tool_choice"] = {{"type", "function"}, {"function", {{"name", "get_weather"}}}};
  Request r = parse_request(b, true);
  EXPECT(r.tool_choice_named == "get_weather" && r.tools.size() == 1);
  g = request_grammar(*g_comp, r, AutoToolGrammar::Off);
  EXPECT(g && complete(*g, weather) && !complete(*g, "Sure.\n" + weather));
  b["tool_choice"] = {{"type", "function"}, {"function", {{"name", "get_stock"}}}};
  EXPECT(refusal(parse_request(b, true)) == "invalid_tools|tool_choice: the function 'get_stock' is not in tools");
  // parallel_tool_calls false: one call. Under required no second call; under auto free text and at most one call.
  b["tool_choice"] = "required";
  g = request_grammar(*g_comp, parse_request(b, true), AutoToolGrammar::Off);
  EXPECT(g && complete(*g, weather + "\n" + weather));
  b["parallel_tool_calls"] = false;
  g = request_grammar(*g_comp, parse_request(b, true), AutoToolGrammar::Off);
  EXPECT(g && complete(*g, weather) && !complete(*g, weather + "\n" + weather));
  b["tool_choice"] = "auto";
  g = request_grammar(*g_comp, parse_request(b, true), AutoToolGrammar::Off);
  EXPECT(g && complete(*g, "Let me look.\n\n" + weather) && complete(*g, "No call needed.") &&
         !complete(*g, weather + "\n" + weather));

  // Responses: a custom tool with a Lark format is enforced under auto; free text and function calls stay allowed.
  json rb = responses_body();
  r = parse_responses_request(rb);
  EXPECT(r.custom_formats.size() == 1 && r.custom_formats[0].index == 1 && r.custom_formats[0].syntax == "lark");
  g = request_grammar(*g_comp, r, AutoToolGrammar::Off);
  const std::string patch = "*** Begin Patch\n*** Add File: a.txt\n+hello\n*** End Patch";
  const std::string patch_call = grammar::custom_tool_prefix("apply_patch") + patch + kCallEnd;
  const std::string shell_call = "<tool_call>\n<function=shell>\n<parameter=command>\nls -la\n</parameter>\n</function>\n"
                                 "</tool_call>";
  EXPECT(g && complete(*g, "I will add the file.\n\n" + patch_call) && complete(*g, shell_call) &&
         complete(*g, "Done.") && complete(*g, shell_call + "\n" + patch_call));
  EXPECT(g && !complete(*g, grammar::custom_tool_prefix("apply_patch") + "--- a/a.txt\n+++ b/a.txt\n" + kCallEnd));
  EXPECT(g && !complete(*g, grammar::custom_tool_prefix("apply_patch") + "*** Begin Patch\n" + kCallEnd));
  // Code Mode's `exec` beside apply_patch, as the launcher offers both: its grammar compiles and takes any source.
  json eb = responses_body();
  eb["tools"].push_back({{"type", "custom"}, {"name", "exec"}, {"description", "Run JavaScript"},
                         {"format", {{"type", "grammar"}, {"syntax", "lark"},
                                     {"definition", "start: pragma_source | plain_source\n"
                                                    "pragma_source: PRAGMA_LINE NEWLINE SOURCE\nplain_source: SOURCE\n\n"
                                                    "PRAGMA_LINE: /[ \\t]*\\/\\/ @exec:[^\\r\\n]*/\nNEWLINE: /\\r?\\n/\n"
                                                    "SOURCE: /[\\s\\S]+/\n"}}}});
  r = parse_responses_request(eb);
  EXPECT(r.custom_formats.size() == 2);
  g = request_grammar(*g_comp, r, AutoToolGrammar::Off);
  const std::string exec_pre = grammar::custom_tool_prefix("exec");
  EXPECT(g && complete(*g, exec_pre + "const r = await tools.exec_command({cmd: \"ls\"});\ntext(r);" + kCallEnd) &&
         complete(*g, exec_pre + "// @exec: {\"yield_time_ms\": 1000}\ntext(\"hi\");" + kCallEnd) &&
         complete(*g, "Checking.\n\n" + exec_pre + "text(1)" + kCallEnd + "\n" + patch_call) &&
         !complete(*g, exec_pre + kCallEnd));
  // Named custom tool, in the Responses shape.
  rb["tool_choice"] = {{"type", "custom"}, {"name", "apply_patch"}};
  g = request_grammar(*g_comp, parse_responses_request(rb), AutoToolGrammar::Off);
  EXPECT(g && complete(*g, patch_call) && !complete(*g, shell_call));
  rb["tool_choice"] = {{"type", "function"}, {"name", "shell"}};
  g = request_grammar(*g_comp, parse_responses_request(rb), AutoToolGrammar::Off);
  EXPECT(g && complete(*g, shell_call) && !complete(*g, patch_call));
  rb["tool_choice"] = "required";
  rb["parallel_tool_calls"] = false;
  g = request_grammar(*g_comp, parse_responses_request(rb), AutoToolGrammar::Off);
  EXPECT(g && complete(*g, patch_call) && !complete(*g, shell_call + "\n" + patch_call) && !complete(*g, "Done."));
  rb["tool_choice"] = "none";
  EXPECT(!request_grammar(*g_comp, parse_responses_request(rb), AutoToolGrammar::Off));
  // The 400s name the tool by its index in the body.
  rb = responses_body();
  rb["tools"][1]["format"]["definition"] = "start: \"a\"i\n";
  EXPECT(refusal(parse_responses_request(rb)).rfind("unsupported_grammar|tools[1].format: ", 0) == 0);
  rb["tools"][1]["format"]["syntax"] = "ebnf";
  EXPECT(refusal(parse_responses_request(rb)) ==
         "unsupported_grammar|tools[1].format: the syntax 'ebnf' is not supported (supported: lark, regex)");
  rb["tools"][1]["format"] = {{"type", "grammar"}, {"syntax", "regex"}, {"definition", "[a-z]+(?=x)"}};
  EXPECT(refusal(parse_responses_request(rb)).rfind("unsupported_grammar|tools[1].format: ", 0) == 0);
  rb["tools"][1]["format"] = {{"type", "grammar"}, {"syntax", "regex"}, {"definition", "[0-9]{3}"}};
  g = request_grammar(*g_comp, parse_responses_request(rb), AutoToolGrammar::Off);
  EXPECT(g && complete(*g, grammar::custom_tool_prefix("apply_patch") + "123" + kCallEnd) &&
         !complete(*g, grammar::custom_tool_prefix("apply_patch") + "12a" + kCallEnd));
  rb["tools"][1]["format"] = {{"type", "grammar"}, {"syntax", "lark"}, {"definition", ""}};
  EXPECT(refusal(parse_responses_request(rb)) == "invalid_grammar|tools[1].format: the definition is missing or empty");
  rb["tools"][1]["format"]["definition"] = "start: missing_rule\n";
  EXPECT(refusal(parse_responses_request(rb)).rfind("invalid_grammar|", 0) == 0);
  // With the setting on, a custom tool in the text format, or without one, constrains only the name: its input is free text, and a call
  // to a tool that is not offered never completes.
  const std::string free_call = grammar::custom_tool_prefix("apply_patch") + "--- a/a.txt\n+++ b/a.txt\n" + kCallEnd;
  std::string alias_call = shell_call;
  alias_call.replace(alias_call.find("=shell"), 6, "=mcp__x__shell");
  rb["tools"][1]["format"] = {{"type", "text"}};
  g = request_grammar(*g_comp, parse_responses_request(rb), AutoToolGrammar::On);
  EXPECT(g && complete(*g, free_call) && complete(*g, shell_call) && complete(*g, "Done.") && !complete(*g, alias_call));
  rb["tools"][1].erase("format");
  g = request_grammar(*g_comp, parse_responses_request(rb), AutoToolGrammar::On);
  EXPECT(g && complete(*g, free_call) && !complete(*g, alias_call));

  // text.format: json_schema (flat), json_object, text; its 400s name text.format.
  json tb = {{"model", "m"}, {"input", "hi"}};
  EXPECT(!request_grammar(*g_comp, parse_responses_request(tb), AutoToolGrammar::Off));
  tb["text"] = {{"format", {{"type", "text"}}}};
  EXPECT(!request_grammar(*g_comp, parse_responses_request(tb), AutoToolGrammar::Off));
  tb["text"]["format"] = {{"type", "json_schema"}, {"name", "x"}, {"strict", true}, {"schema", json::parse(kSchema)}};
  g = request_grammar(*g_comp, parse_responses_request(tb), AutoToolGrammar::Off);
  EXPECT(g && complete(*g, R"({"name": "a", "n": 1, "tags": [], "ok": true})") && !complete(*g, "{}"));
  tb["text"]["format"] = {{"type", "json_object"}};
  g = request_grammar(*g_comp, parse_responses_request(tb), AutoToolGrammar::Off);
  EXPECT(g && complete(*g, "{}") && !complete(*g, "hello"));
  tb["text"]["format"] = {{"type", "json_schema"}, {"name", "x"}, {"schema", {{"type", "string"}, {"pattern", "a+"}}}};
  EXPECT(refusal(parse_responses_request(tb)).rfind(
             "unsupported_json_schema|text.format.schema: the keyword 'pattern' at \"\" is not supported (supported: ", 0) == 0);
  tb["text"]["format"] = {{"type", "json_schema"}, {"name", "x"}};
  EXPECT(refusal(parse_responses_request(tb)) == "invalid_request_error|text.format.schema must be an object");
}

// The arguments the output parser reads from an answer that is one call, in no order; null when it reads none or more.
nlohmann::json parsed_arguments(const Request& r, const std::string& text) {
  OutputParser parser(false, r.tools);
  std::vector<ToolCall> calls = parser.push(text).tool_calls;
  std::string why = "stop";
  for (ToolCall& c : parser.finish(why).tool_calls) calls.push_back(std::move(c));
  return calls.size() == 1 ? nlohmann::json::parse(calls[0].arguments) : nlohmann::json();
}

// `additionalProperties` true, or a schema, lets a call write a parameter the tool does not declare, wherever a
// grammar is built. false, or no such keyword, keeps the declared names only, with the grammar's text unchanged.
void test_auto_open_tool_extra_key() {
  const auto call = [](const std::string& body) {
    return "<tool_call>\n<function=annotate>\n" + body + "</function>\n</tool_call>";
  };
  const auto arg = [](const std::string& key, const std::string& value) {
    return "<parameter=" + key + ">\n" + value + "\n</parameter>\n";
  };
  const std::string path = arg("path", "a"), color = arg("color", "blue");
  const nlohmann::json both = {{"path", "a"}, {"color", "blue"}};
  const json choices = {"auto", "required", {{"type", "function"}, {"function", {{"name", "annotate"}}}}};
  const auto body = [](const json& additional, const json& choice, json properties) {
    json b = chat_body();
    b["tools"] = json::array({json{{"type", "function"}, {"function", {{"name", "annotate"},
        {"parameters", {{"type", "object"}, {"properties", std::move(properties)}}}}}}});
    if (!additional.is_null()) b["tools"][0]["function"]["parameters"]["additionalProperties"] = additional;
    b["tool_choice"] = choice;
    return b;
  };
  const json one = {{"path", {{"type", "string"}}}};
  const json two = {{"line", {{"type", "integer"}}}, {"path", {{"type", "string"}}}};
  for (const json& choice : choices) {
    for (const json& properties : {one, two}) {
      for (const json& open : {json(true), json::object(), json{{"type", "string"}}}) {
        const Request r = parse_request(body(open, choice, properties), true);
        const auto g = request_grammar(*g_comp, r, AutoToolGrammar::On);
        EXPECT(g && complete(*g, call(path)) && complete(*g, call("")));
        for (const std::string& text : {call(path + color), call(color + path)}) {
          EXPECT(g && complete(*g, text));
          EXPECT(parsed_arguments(r, text) == both);
        }
        EXPECT(g && complete(*g, call(color)) &&
               complete(*g, call(arg("data-x.y z", "1") + arg("\u00e9t\u00e9", "2"))));
        // A name ends at its `>`, on its own line, and holds no markup; a block ends at its own close.
        for (const char* key : {"", " ", "a\nb", "a\rb", "a<b", "a>b", "a\tb", "a\x7f"})
          EXPECT(g && !complete(*g, call(arg(key, "blue"))));
        // The output parser trims a name, so a padded one would take the place of the name without the blanks.
        for (const char* key : {"path ", " path", "color ", " color", "  color  ", "\u00e9 "}) {
          EXPECT(g && !complete(*g, call(arg(key, "blue"))));
          EXPECT(g && !complete(*g, call(path + arg(key, "blue"))));
        }
        for (const char* key : {"x", "x y", "x  y", "path 2", "\u00e9", "\u00a0x\u00a0"}) {
          const std::string text = call(path + arg(key, "blue"));
          EXPECT(g && complete(*g, text));
          EXPECT(parsed_arguments(r, text) == nlohmann::json({{"path", "a"}, {key, "blue"}}));
        }
        EXPECT(g && !complete(*g, call("<parameter=color\nblue\n</parameter>\n")) &&
               !complete(*g, call("<parameter=color>\nblue\n")) &&
               !complete(*g, call("<parameter=color>blue\n</parameter>\n")) &&
               !complete(*g, call("color: blue\n")) && !complete(*g, call(path + "color: blue\n")));
      }
      const auto absent = request_grammar(*g_comp, parse_request(body(json(), choice, properties), true), AutoToolGrammar::On);
      const auto closed = request_grammar(*g_comp, parse_request(body(false, choice, properties), true), AutoToolGrammar::On);
      EXPECT(absent && closed && absent->ebnf() == closed->ebnf());
      for (const auto& g : {absent, closed})
        EXPECT(g && complete(*g, call(path)) && !complete(*g, call(path + color)) && !complete(*g, call(color + path)));
    }
    // No declared name: any body, whatever the keyword says.
    const auto absent = request_grammar(*g_comp, parse_request(body(json(), choice, json::object()), true), AutoToolGrammar::On);
    for (const json& additional : {json(true), json(false), json::object()}) {
      const auto g = request_grammar(*g_comp, parse_request(body(additional, choice, json::object()), true), AutoToolGrammar::On);
      EXPECT(g && absent && g->ebnf() == absent->ebnf() && complete(*g, call(color)));
    }
  }
  // The text of a grammar of closed tools, with one declared name and with two.
  const std::string value = R"("content":{"type":"any_text"},"end":"\n</parameter>\n"})";
  const std::string line = R"({"type":"tag","begin":"<parameter=line>\n",)" + value;
  const std::string file = R"({"type":"tag","begin":"<parameter=path>\n",)" + value;
  for (const bool pair : {false, true}) {
    const std::string params = pair ? R"({"type":"or","elements":[)" + line + "," + file + "]}" : file;
    const std::string want =
        R"({"type":"structural_tag","format":{"type":"triggered_tags","triggers":["<tool_call>"],"tags":[{"type":"tag",)"
        R"("begin":"<tool_call>\n<function=annotate>\n","content":{"type":"star","content":)" + params +
        R"(},"end":"</function>\n</tool_call>"}],"at_least_one":false,"stop_after_first":false}})";
    const auto g = request_grammar(*g_comp, parse_request(body(json(), "auto", pair ? two : one), true), AutoToolGrammar::On);
    EXPECT(g && g->ebnf() == want);
  }
  // Beside a custom tool with a grammar, as the launcher offers them, and with one call at most: no setting needed.
  json rb = responses_body();
  rb["tools"][0]["parameters"]["additionalProperties"] = true;
  auto g = request_grammar(*g_comp, parse_responses_request(rb), AutoToolGrammar::Off);
  const std::string shell = "<tool_call>\n<function=shell>\n" + arg("command", "ls") + arg("workdir", "/tmp") +
                            "</function>\n</tool_call>";
  EXPECT(g && complete(*g, "Looking.\n\n" + shell) && complete(*g, shell + "\n" + shell));
  json single = body(true, "auto", one);
  single["parallel_tool_calls"] = false;
  g = request_grammar(*g_comp, parse_request(single, true), AutoToolGrammar::Off);
  EXPECT(g && complete(*g, call(path + color)) && !complete(*g, call(path + color) + "\n" + call(path)));
}

void test_refusals() {
  json b = chat_body();
  b["response_format"] = {{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", {{"type", "string"}, {"pattern", "a+"}}}}}};
  const std::string pat = refusal(parse_request(b, true));
  EXPECT(pat.rfind("unsupported_json_schema|response_format.json_schema.schema: the keyword 'pattern' at \"\"", 0) == 0);
  b["response_format"] = {{"type", "json_schema"}, {"json_schema", {{"name", "x"}}}};
  EXPECT(refusal(parse_request(b, true)) ==
         "invalid_request_error|response_format.json_schema.schema must be an object");
  b["response_format"] = {{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", "nope"}}}};
  EXPECT(refusal(parse_request(b, true)).rfind("invalid_request_error|", 0) == 0);
}

// The answer `drive` samples under the request's grammar: random logits with a bonus on the tokens that close
// things, so the walk ends; at most `cap` tokens. Returns the text before the stop token ("" if it did not stop).
std::string drive(const grammar::Grammar& g, std::mt19937_64& rng, float temperature, int cap, bool* stopped) {
  GrammarConstraint con(g, g_words);
  std::vector<int32_t> mask(g_words);
  std::vector<float> logits(g_vocab_size);
  static std::vector<int> bonus;
  if (bonus.empty())
    for (const char* s : {"\"", "}", "]", "1", "true", ",", "\"}", "\n</parameter>", "</tool_call>", "\n"})
      for (int id : g_tok->encode(s)) bonus.push_back(id);
  std::normal_distribution<float> n(0.f, 1.f);
  SamplingParams p;
  p.temperature = temperature;
  std::vector<int> out;
  *stopped = false;
  for (int step = 0; step < cap; ++step) {
    for (float& x : logits) x = n(rng);
    for (int id : bonus) logits[id] += 6.f;
    logits[g_im_end] += 6.f;
    con.fill(mask.data());
    const int t = sample_logits_masked(logits, p, out, rng, mask.data());
    EXPECT(con.accept(t));
    if (t == g_im_end) {
      EXPECT(con.terminated());
      *stopped = true;
      break;
    }
    out.push_back(t);
  }
  // Rollback: back to the start, the first mask is the fresh matcher's.
  std::vector<int32_t> fresh(g_words), back(g_words);
  GrammarConstraint(g, g_words).fill(fresh.data());
  con.rollback(int(out.size()) + (*stopped ? 1 : 0));
  con.fill(back.data());
  EXPECT(fresh == back && !con.terminated());
  return g_tok->decode(out);
}

bool valid(const json& v) {
  if (!v.is_object() || v.size() != 4) return false;
  if (!v.contains("name") || !v["name"].is_string()) return false;
  if (!v.contains("n") || !v["n"].is_number_integer()) return false;
  if (!v.contains("ok") || !v["ok"].is_boolean()) return false;
  if (!v.contains("tags") || !v["tags"].is_array()) return false;
  for (const json& t : v["tags"])
    if (!t.is_string()) return false;
  return true;
}

void test_drive_schema() {
  json b = chat_body();
  b["response_format"] = {{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", json::parse(kSchema)}}}};
  const auto g = request_grammar(*g_comp, parse_request(b, true), AutoToolGrammar::Off);
  EXPECT(g.has_value());
  std::mt19937_64 rng(3);
  int good = 0;
  for (int trial = 0; trial < 40; ++trial) {
    bool stopped = false;
    const std::string text = drive(*g, rng, trial % 2 ? 1.f : 0.f, 400, &stopped);
    EXPECT(stopped);
    if (!stopped) continue;
    json v;
    try {
      v = json::parse(text);
    } catch (const std::exception&) {
      std::fprintf(stderr, "does not parse: %s\n", text.c_str());
    }
    EXPECT(valid(v));
    good += valid(v);
  }
  std::printf("  %d of 40 sampled answers parse and validate\n", good);
}

void test_drive_required() {
  json b = chat_body();
  b["tool_choice"] = "required";
  b["tools"] = json::parse(kTools);
  const auto g = request_grammar(*g_comp, parse_request(b, true), AutoToolGrammar::Off);
  EXPECT(g.has_value());
  std::mt19937_64 rng(9);
  for (int trial = 0; trial < 20; ++trial) {
    bool stopped = false;
    const std::string text = drive(*g, rng, 1.f, 300, &stopped);
    size_t i = text.find_first_not_of('\n');
    const bool head = i != std::string::npos && text.compare(i, 35, "<tool_call>\n<function=get_weather>\n") == 0;  // s1: names, not `required`
    EXPECT(head);
    if (!head) std::fprintf(stderr, "starts: [%s]\n", text.substr(0, 80).c_str());
    if (stopped) EXPECT(text.size() >= 12 && text.compare(text.size() - 12, 12, "</tool_call>") == 0);
  }
  // Plain text is refused at the start.
  GrammarConstraint con(*g, g_words);
  EXPECT(!con.accept(g_tok->encode("Sure")[0]));
}

}  // namespace

int main(int argc, char** argv) {
  const std::string path = tokenizer_path(argc, argv);
  if (path.empty()) {
    std::printf("SKIP: no tokenizer.json (argv[1], RAGON_TOKENIZER_JSON or the Hugging Face cache)\n");
    return 77;
  }
  Tokenizer tok(path);
  Vocab vocab(tok);
  Compiler comp(vocab);
  g_tok = &tok;
  g_comp = &comp;
  g_words = vocab.words();
  g_vocab_size = vocab.size();
  g_im_end = tok.token_id("<|im_end|>");
  const std::pair<const char*, void (*)()> tests[] = {
      {"parse", test_parse},
      {"refusals", test_refusals},
      {"ordinary", test_ordinary},
      {"measurement_arms", test_measurement_arms},
      {"tool_offered_twice", test_tool_offered_twice},
      {"measurement_arm_names", test_measurement_arm_names},
      {"legacy_arms", test_legacy_arms},
      {"routes", test_routes},
      {"auto_open_tool_extra_key", test_auto_open_tool_extra_key},
      {"drive_schema", test_drive_schema},
      {"drive_required", test_drive_required},
  };
  for (const auto& [name, fn] : tests) {
    const int before = failures;
    try {
      fn();
    } catch (const std::exception& e) {
      ++failures;
      std::fprintf(stderr, "%s: exception: %s\n", name, e.what());
    }
    std::printf("%-16s %s\n", name, failures == before ? "ok" : "FAILED");
  }
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("all structured tests passed\n");
  return 0;
}
