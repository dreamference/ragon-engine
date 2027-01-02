#include "serve/api.hpp"

#include <cctype>

#include <algorithm>
#include <cmath>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>

#include "core/lora.hpp"
#include "tokenizer/chat_template.hpp"

namespace ragon::serve {
namespace {

const std::string kThinkEnd = "</think>";
const std::string kCallOpen = "<tool_call>";
const std::string kCallClose = "</tool_call>";
const std::string kFunctionOpen = "<function=";
const std::string kCallMark = "<tool_call";  // kCallOpen before its end
// Where `text` goes on after the whitespace it starts with: Unicode's White_Space, in UTF-8.
size_t blank_end(std::string_view text) {
  static constexpr std::string_view kBlanks[] = {
    " ", "\t", "\n", "\v", "\f", "\r", "\xc2\x85", "\xc2\xa0", "\xe1\x9a\x80", "\xe2\x80\x80", "\xe2\x80\x81",
    "\xe2\x80\x82", "\xe2\x80\x83", "\xe2\x80\x84", "\xe2\x80\x85", "\xe2\x80\x86", "\xe2\x80\x87", "\xe2\x80\x88",
    "\xe2\x80\x89", "\xe2\x80\x8a", "\xe2\x80\xa8", "\xe2\x80\xa9", "\xe2\x80\xaf", "\xe2\x81\x9f", "\xe3\x80\x80",
  };
  for (size_t at = 0;;) {
    const auto* blank = std::ranges::find_if(kBlanks, [&](std::string_view b) { return text.substr(at).starts_with(b); });
    if (blank == std::end(kBlanks)) return at;
    at += blank->size();
  }
}
const std::string kParameterOpen = "<parameter=";
const std::string kParameterClose = "</parameter>";
const std::string kFunctionClose = "</function>";

// Longest suffix of `s` that is a proper prefix of `tag` (text that might still become the tag).
size_t partial_tag(std::string_view s, std::string_view tag) {
  for (size_t n = std::min(s.size(), tag.size() - 1); n > 0; --n)
    if (s.compare(s.size() - n, n, tag, 0, n) == 0) return n;
  return 0;
}

// Whether `text` ends with `tag`, blanks aside.
bool ends_with_tag(std::string_view text, std::string_view tag) {
  return text.substr(0, text.find_last_not_of(" \t\r\n") + 1).ends_with(tag);
}

// Where the last value of a call's block ends when the model left it open: at the last `</function>`, for an earlier one
// is quoted.
size_t open_value_close(std::string_view block, size_t from) {
  const size_t end = block.rfind(kFunctionClose);
  return end == std::string_view::npos || end < from ? block.size() : end;
}

std::string strip(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return {};
  return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

template <typename T>
T get_or(const json& body, const char* key, T dflt) {
  if (!body.contains(key) || body[key].is_null()) return dflt;
  return body[key].get<T>();
}

// A final assistant message with string content is sent as a user message (SGLang's handling when
// continue_final_message is off).
void final_assistant_as_user(json& m) {
  if (m.is_object() && m.value("role", "") == "assistant" && m.contains("content") && m["content"].is_string())
    m = json{{"role", "user"}, {"content", m["content"]}};
}

// The messages as production's chat endpoint hands them to the template: a tool message whose content is
// a list of text parts becomes their text joined by spaces, and, unless it is continued, final_assistant_as_user.
json production_messages(const json& messages, bool continue_final) {
  if (!messages.is_array()) return messages;
  json out = messages;
  for (json& m : out) {
    if (!m.is_object() || m.value("role", "") != "tool" || !m.contains("content") || !m["content"].is_array()) continue;
    bool text_only = true;
    for (const json& p : m["content"]) text_only = text_only && (p.is_string() || (p.is_object() && p.value("type", "") == "text"));
    if (!text_only) continue;
    std::string joined;
    bool first = true;
    for (const json& p : m["content"]) {
      joined += (first ? "" : " ") + (p.is_string() ? p.get<std::string>() : p.contains("text") && p["text"].is_string() ? p["text"].get<std::string>() : "");
      first = false;
    }
    m["content"] = joined;
  }
  if (!continue_final && !out.empty()) final_assistant_as_user(out.back());
  return out;
}

// Release a block when the image limit is crossed: changing the oldest image invalidates
// the cached prompt after it. The next 15 appended images can then reuse that prefix.
std::string limit_history_images(json& messages) {
  constexpr size_t block = 16;
  std::vector<json*> images;
  for (json& message : messages) {
    // The leading system message forbids images; leave those for the renderer to reject.
    if (&message == &messages.front() && message.value("role", "") == "system") continue;
    auto content = message.find("content");
    if (content == message.end() || !content->is_array()) continue;
    for (json& part : *content)
      if (is_image_part(part)) images.push_back(&part);
  }
  if (images.size() <= kMaxRequestImages) return {};
  const size_t omit = ((images.size() - kMaxRequestImages + block - 1) / block) * block;
  for (size_t i = 0; i < omit; ++i)
    *images[i] = {{"type", "text"}, {"text", "[older image omitted]"}};
  return "Omitted " + std::to_string(omit) + " older images from this request.";
}

// The tools as production's server hands them to the chat template: each one validated into its
// `Tool`/`Function` models and dumped again, which fixes the keys and their order:
// {"type", "function": {"description", "name", "parameters", "strict"}, "defer_loading"}. A named
// tool_choice keeps only that tool. Only `function` tools are offered on this route: any other type (a
// Responses `custom` tool sent to chat completions) is dropped, as the vLLM-compatible surface has no
// other kind (the Responses route converts custom tools before reaching here).
// The tool a named `tool_choice` fixes: chat's `{"type": "function", "function": {"name"}}`, or the Responses
// shape `{"type": "function" | "custom", "name"}`; empty for "auto", "required", "none" and anything else.
std::string named_tool(const json& tool_choice) {
  if (!tool_choice.is_object()) return {};
  if (tool_choice.contains("function") && tool_choice["function"].is_object() &&
      tool_choice["function"].contains("name") && tool_choice["function"]["name"].is_string())
    return tool_choice["function"]["name"].get<std::string>();
  if (tool_choice.contains("name") && tool_choice["name"].is_string()) return tool_choice["name"].get<std::string>();
  return {};
}

// `continue_final_message`: whether the last message, an assistant turn, is continued rather than answered. A request it
// cannot hold for is refused, never answered as if the field were absent.
bool continues_final(const json& body) {
  if (!body.contains("continue_final_message") || body["continue_final_message"].is_null()) return false;
  if (!body["continue_final_message"].is_boolean()) throw std::invalid_argument("continue_final_message must be a boolean");
  if (!body["continue_final_message"].get<bool>()) return false;
  const json& messages = body["messages"];
  if (!messages.is_array() || messages.empty() || !messages.back().is_object() ||
      messages.back().value("role", "") != "assistant")
    throw std::invalid_argument("continue_final_message needs an assistant message as the last one");
  const json& last = messages.back();
  if (last.contains("tool_calls") && !last["tool_calls"].empty())
    throw std::invalid_argument("continue_final_message cannot continue a message with tool_calls");
  return true;
}

json canonical_tools(const json& tools, const json& tool_choice) {
  const std::string only = named_tool(tool_choice);
  json out = json::array();
  for (const json& t : tools) {
    if (!t.is_object()) continue;
    if (t.contains("type") && t["type"].is_string() && t["type"] != "function") continue;
    const json& f = t.contains("function") && t["function"].is_object() ? t["function"] : t;
    json fn = json::object();
    fn["description"] = f.contains("description") && f["description"].is_string() ? f["description"] : json();
    fn["name"] = f.value("name", "");
    fn["parameters"] = f.contains("parameters") ? f["parameters"] : json();
    fn["strict"] = f.contains("strict") && f["strict"].is_boolean() ? f["strict"].get<bool>() : false;
    const json defer = t.contains("defer_loading") && t["defer_loading"].is_boolean() ? t["defer_loading"] : json();
    if (!defer.is_null() || (f.contains("defer_loading") && f["defer_loading"].is_boolean()))
      fn["defer_loading"] = defer.is_null() ? f["defer_loading"] : defer;
    if (!only.empty() && fn["name"] != only) continue;
    out.push_back(json{{"type", "function"}, {"function", fn}, {"defer_loading", defer}});
  }
  return out;
}

// `response_format` when it asks for JSON (type json_object or json_schema); any other type (`text`) leaves none.
void read_response_format(const json& body, Request& r) {
  if (!body.contains("response_format") || !body["response_format"].is_object()) return;
  const json& rf = body["response_format"];
  const json type = rf.contains("type") ? rf["type"] : json();
  if (type == "json_object" || type == "json_schema") r.response_format = rf;
}

}  // namespace

uint64_t share_scope_of(const std::string& value) {
  if (value.empty()) return 0;
  uint64_t h = 0xcbf29ce484222325ull;
  for (unsigned char c : value) {
    h ^= c;
    h *= 0x100000001b3ull;
  }
  return h | 1;
}

RequestIdentity identity_of(const std::function<std::string(const char* name)>& header) {
  return {share_scope_of(header("X-Ragon-Share-Scope")), thread_session_key(header("thread-id"))};
}

void identify(Request& r, const RequestIdentity& from) {
  r.share_scope = from.share_scope;
  if (r.session_key.empty()) r.session_key = from.thread_key;
}

std::string adapter_of(const std::string& model, const std::string& base) {
  const size_t plus = model.find('+');
  if (plus == std::string::npos) return {};
  const std::string name = model.substr(plus + 1);
  if (!lora_name_ok(name))
    throw std::invalid_argument("model " + model + ": the adapter's name must be 1 to 64 of A-Z a-z 0-9 . _ -");
  if (model.compare(0, plus, base) != 0 || plus != base.size())
    throw ModelNotFound("the model " + model + " does not exist: this server serves " + base + " and its adapters");
  return name;
}

std::string base_model_of(const std::string& model, const std::string& base) {
  if (!adapter_of(model, base).empty()) throw std::invalid_argument("adapters are not supported on the Metal backend");
  return base;
}

std::string new_id(const std::string& prefix) {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  static const char* hex = "0123456789abcdef";
  std::string id = prefix;
  for (int i = 0; i < 24; ++i) id += hex[rng() & 15];
  return id;
}

bool exceeds_context(size_t prompt_tokens, int max_context) {
  return prompt_tokens >= static_cast<size_t>(std::max(max_context, 0));
}

std::string context_overflow_message(size_t prompt_tokens, int max_context) {
  return "This model's maximum context length is " + std::to_string(max_context) + " tokens. However, your request has " +
         std::to_string(prompt_tokens) + " input tokens. Please reduce the length of the messages.";
}

json version_answer(const char* release) {
  return json{{"version", release && *release ? json(release) : json(nullptr)}};
}

json context_overflow_error(size_t prompt_tokens, int max_context) {
  return json{{"error",
               {{"message", context_overflow_message(prompt_tokens, max_context)},
                {"type", "invalid_request_error"},
                {"code", kContextLengthExceeded}}}};
}

std::string stream_error_tail(const json& error, const json& finish_chunk) {
  return "data: " + dump_json(error) + "\n\ndata: " + dump_json(finish_chunk) + "\n\ndata: [DONE]\n\n";
}

namespace {

// The largest b <= end such that s[0, b) does not end inside a UTF-8 character (s starts on a boundary).
// An invalid sequence is left as it is; dump_json replaces it.
size_t utf8_cut(const std::string& s, size_t end) {
  size_t lead = end;  // back over continuation bytes to the first byte of the last character
  while (lead > 0 && end - lead < 4 && (static_cast<unsigned char>(s[lead - 1]) & 0xC0) == 0x80) --lead;
  if (lead == 0) return end;
  const unsigned char c = static_cast<unsigned char>(s[lead - 1]);
  const size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
  return end - (lead - 1) >= need ? end : lead - 1;
}

}  // namespace

StopScanner::StopScanner(const std::vector<std::string>& stops) {
  for (const std::string& s : stops) {
    if (s.empty()) continue;  // "" would match at once and end every answer before it starts
    stops_.push_back(s);
    hold_ = std::max(hold_, s.size() - 1);
  }
}

std::string StopScanner::push(const std::string& text) {
  if (stopped_) return {};
  pending_ += text;
  // A stop string never starts in text already emitted: it would have to end in the held-back bytes,
  // and they are fewer than its length. So the search covers pending_ alone.
  size_t stop_at = std::string::npos;
  for (const std::string& s : stops_) {
    const size_t at = pending_.find(s);
    if (at >= stop_at) continue;
    stop_at = at;
    matched_ = s;
  }
  if (stop_at != std::string::npos) {
    stopped_ = true;
    std::string out = pending_.substr(0, stop_at);
    pending_.clear();
    return out;
  }
  const size_t safe = utf8_cut(pending_, pending_.size() - std::min(pending_.size(), hold_));
  std::string out = pending_.substr(0, safe);
  pending_.erase(0, safe);
  return out;
}

std::string StopScanner::finish() {
  std::string out;
  if (!stopped_) out.swap(pending_);
  return out;
}

namespace {
// The request's workload hint (MULTI_DRAFTER §2.1). API §8: a known key's malformed value is a 400 naming the key.
std::string workload_of(const json& body) {
  if (body.contains("ragon") && body["ragon"].is_object() && body["ragon"].contains("workload") &&
      !body["ragon"]["workload"].is_string())
    throw std::invalid_argument("ragon.workload must be a string");
  return declared_workload(body);
}

// The text an image becomes on a build without image input when it is not the current turn's.
constexpr const char* kImageOmitted = "[image omitted: this build has no image input]";

// On a build without image input (HIP, Metal; `backend` names it): an image in the current user turn, the last item
// when it is a user message, is the 400, since an answer made up without the image is worse than none. Every other
// image (an earlier turn, a tool output) becomes kImageOmitted text: the agent replays its whole history every turn,
// so one refused screenshot or one view_image result would otherwise refuse all of that session's later turns.
// Returns the request with those images replaced, or nothing when it holds none (a text-only request parses as sent).
std::optional<json> omit_history_images(const json& body, bool responses, const char* backend) {
  const char* list = responses ? "input" : "messages";
  const auto items = body.find(list);
  if (items == body.end() || !items->is_array()) return std::nullopt;
  std::optional<json> out;
  for (size_t i = 0; i < items->size(); ++i) {
    const json& item = (*items)[i];
    if (!item.is_object()) continue;
    const char* field = "content";
    if (responses) {
      const auto type = item.find("type");
      if (type != item.end() && (*type == "function_call_output" || *type == "custom_tool_call_output"))
        field = "output";
      else if (type != item.end() && *type != "message") continue;
    }
    const auto parts = item.find(field);
    if (parts == item.end() || !parts->is_array() || std::none_of(parts->begin(), parts->end(), is_image_part)) continue;
    const auto role = item.find("role");  // a Responses message without one is the user's (normalize_item)
    if (i + 1 == items->size() && std::string(field) == "content" && (role == item.end() || *role == "user"))
      reject_backend_images(backend);
    if (!out) out = body;
    for (json& part : (*out)[list][i][field])
      if (is_image_part(part)) part = json{{"type", responses ? "input_text" : "text"}, {"text", kImageOmitted}};
  }
  return out;
}
}  // namespace

[[noreturn]] void reject_backend_images(const char* backend) {
  throw std::invalid_argument(std::string("images are not supported on the ") + backend + " backend");
}

Request parse_request(const json& sent, bool chat, bool vision, const char* unsupported_backend) {
  if (!sent.is_object()) throw std::invalid_argument("the request body must be a JSON object");
  const std::optional<json> omitted =
      chat && unsupported_backend ? omit_history_images(sent, false, unsupported_backend) : std::nullopt;
  const json& body = omitted ? *omitted : sent;
  Request r;
  r.chat = chat;
  r.stream = get_or(body, "stream", false);
  r.workload = workload_of(body);
  r.conversation = conversation_of(body);
  if (body.contains("messages")) r.last_item = last_item_of(body["messages"]);
  if (body.contains("model") && !body["model"].is_null()) {
    if (!body["model"].is_string()) throw std::invalid_argument("model must be a string");
    r.model = body["model"].get<std::string>();
  }
  if (body.contains("stream_options") && body["stream_options"].is_object())
    r.include_usage = body["stream_options"].value("include_usage", false);
  if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number())
    r.max_tokens = body["max_completion_tokens"];
  else if (body.contains("max_tokens") && body["max_tokens"].is_number())
    r.max_tokens = body["max_tokens"];
  // The checkpoint's generation_config defaults, which the production server also uses.
  r.sampling.temperature = get_or(body, "temperature", 1.0f);
  r.sampling.top_p = get_or(body, "top_p", 0.95f);
  r.sampling.top_k = get_or(body, "top_k", 20);
  r.sampling.min_p = get_or(body, "min_p", 0.0f);
  r.sampling.presence_penalty = get_or(body, "presence_penalty", 0.0f);
  r.sampling.repetition_penalty = get_or(body, "repetition_penalty", 1.0f);
  if (body.contains("seed") && body["seed"].is_number_integer()) r.sampling.seed = body["seed"].get<uint64_t>();
  if (body.contains("n") && !body["n"].is_null()) {
    if (!body["n"].is_number_integer()) throw std::invalid_argument("n must be an integer");
    const auto choices = body["n"].get<long long>();
    if (choices < 1 || choices > kMaxChoices)
      throw std::invalid_argument("n must be between 1 and " + std::to_string(kMaxChoices));
    r.n = static_cast<int>(choices);
  }
  if (body.contains("stop")) {
    if (body["stop"].is_string()) r.stop.push_back(body["stop"]);
    else if (body["stop"].is_array())
      for (const auto& s : body["stop"]) r.stop.push_back(s);
  }
  // Logprobs as vLLM validates them: on chat, a boolean `logprobs` and an integer `top_logprobs` that
  // needs `logprobs: true`; on completions, an integer `logprobs` (null or absent: none).
  if (chat) {
    if (body.contains("logprobs") && !body["logprobs"].is_null()) {
      if (!body["logprobs"].is_boolean()) throw std::invalid_argument("logprobs must be a boolean");
      r.logprobs = body["logprobs"].get<bool>();
    }
    if (body.contains("top_logprobs") && !body["top_logprobs"].is_null()) {
      if (!body["top_logprobs"].is_number_integer()) throw std::invalid_argument("top_logprobs must be an integer");
      const auto k = body["top_logprobs"].get<long long>();
      if (k < 0 || k > kMaxTopLogprobs)
        throw std::invalid_argument("top_logprobs must be between 0 and " + std::to_string(kMaxTopLogprobs));
      if (k > 0 && !r.logprobs) throw std::invalid_argument("when using top_logprobs, logprobs must be set to true");
      r.top_logprobs = static_cast<int>(k);
    }
  } else if (body.contains("logprobs") && !body["logprobs"].is_null()) {
    if (body["logprobs"].is_boolean()) {  // `true` asks for the chosen token's logprob alone
      r.logprobs = body["logprobs"].get<bool>();
    } else {
      if (!body["logprobs"].is_number_integer()) throw std::invalid_argument("logprobs must be an integer");
      const auto k = body["logprobs"].get<long long>();
      if (k < 0 || k > kMaxTopLogprobs)
        throw std::invalid_argument("logprobs must be between 0 and " + std::to_string(kMaxTopLogprobs));
      r.logprobs = true;
      r.top_logprobs = static_cast<int>(k);
    }
  }
  if (chat) {
    if (!body.contains("messages")) throw std::invalid_argument("messages is required");
    ChatOptions opts;
    const json kw = body.contains("chat_template_kwargs") ? body["chat_template_kwargs"] : json::object();
    if (kw.contains("enable_thinking")) opts.enable_thinking = kw["enable_thinking"].get<bool>();
    if (body.contains("enable_thinking")) opts.enable_thinking = body["enable_thinking"].get<bool>();
    if (kw.contains("preserve_thinking")) opts.preserve_thinking = kw["preserve_thinking"].get<bool>();
    if (body.contains("preserve_thinking")) opts.preserve_thinking = body["preserve_thinking"].get<bool>();
    if (kw.contains("reasoning_effort")) opts.reasoning_effort = kw["reasoning_effort"].get<std::string>();
    if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string())
      opts.reasoning_effort = body["reasoning_effort"].get<std::string>();
    // `none` means thinking off, as `reasoning.effort: "none"` does on /v1/responses (vllm#53284,
    // vllm#52738): the template knows no such effort and would refuse it.
    if (opts.reasoning_effort == "none") {
      opts.reasoning_effort.reset();
      if (!opts.enable_thinking.has_value()) opts.enable_thinking = false;
    }
    if (body.contains("tools") && body["tools"].is_array() && body.value("tool_choice", json("auto")) != "none")
      r.tools = canonical_tools(body["tools"], body.contains("tool_choice") ? body["tool_choice"] : json("auto"));
    read_response_format(body, r);
    const json tool_choice = body.contains("tool_choice") ? body["tool_choice"] : json("auto");
    r.tool_choice_required = tool_choice == "required";
    r.tool_choice_named = named_tool(tool_choice);
    if (body.contains("parallel_tool_calls") && body["parallel_tool_calls"].is_boolean())
      r.parallel_tool_calls = body["parallel_tool_calls"].get<bool>();
    if (vision) opts.images = &r.image_urls;
    opts.continue_final_message = continues_final(body);
    // A grammar starts with the answer, so it would ask for the whole JSON again after the part already written.
    if (opts.continue_final_message && !r.response_format.is_null())
      throw std::invalid_argument("continue_final_message cannot be combined with response_format");
    json messages = production_messages(body["messages"], opts.continue_final_message);
    if (vision && messages.is_array()) r.image_notice = limit_history_images(messages);
    r.prompt_text = render_chat(messages, r.tools, opts);
    r.reasoning = !opts.continue_final_message && (!opts.enable_thinking.has_value() || *opts.enable_thinking);
    r.thinking_off = !opts.continue_final_message && !r.reasoning;
  } else {
    if (!body.contains("prompt")) throw std::invalid_argument("prompt is required");
    const json& p = body["prompt"];
    if (p.is_string()) r.prompt_text = p;
    else if (p.is_array() && !p.empty() && p[0].is_number_integer()) r.prompt_ids = p.get<std::vector<int>>();
    else if (p.is_array() && p.size() == 1 && p[0].is_string()) r.prompt_text = p[0];
    else throw std::invalid_argument("prompt must be a string or a list of token ids");
    r.reasoning = false;
    read_response_format(body, r);
  }
  if (body.contains("prompt_cache_key") && body["prompt_cache_key"].is_string())
    r.session_key = body["prompt_cache_key"].get<std::string>();
  if (body.contains("repetition_detection") && !body["repetition_detection"].is_null()) {
    const json& d = body["repetition_detection"];
    if (d.is_boolean()) {
      if (!d.get<bool>()) r.repetition = {0, 0, 0, 0};  // `true`: the server's rule
    } else if (d.is_object()) {
      auto field = [&](const char* k, int& out) {
        if (!d.contains(k) || d[k].is_null()) return;
        if (!d[k].is_number_integer()) throw std::invalid_argument(std::string("repetition_detection.") + k + " must be an integer");
        const long long v = d[k].get<long long>();
        if (v < 0 || v > 1 << 20) throw std::invalid_argument(std::string("repetition_detection.") + k + " is out of range");
        out = static_cast<int>(v);
      };
      field("max_pattern_size", r.repetition.max_pattern_size);
      field("min_pattern_size", r.repetition.min_pattern_size);
      field("min_count", r.repetition.min_count);
      field("max_run", r.repetition.max_run);
    } else {
      throw std::invalid_argument("repetition_detection must be an object or a boolean");
    }
  }
  if (chat && body.contains("thinking_token_budget") && !body["thinking_token_budget"].is_null()) {
    const json& budget = body["thinking_token_budget"];
    if (!budget.is_number_integer() || budget.get<long long>() < 0)
      throw std::invalid_argument("thinking_token_budget must be an integer of at least 0");
    r.thinking_budget = static_cast<int>(std::min<long long>(budget.get<long long>(), std::numeric_limits<int>::max()));
  }
  if (body.contains("return_matched_stop") && !body["return_matched_stop"].is_null()) {
    if (!body["return_matched_stop"].is_boolean()) throw std::invalid_argument("return_matched_stop must be a boolean");
    r.return_matched_stop = body["return_matched_stop"].get<bool>();
  }
  if (chat && body.contains("tool_stream") && !body["tool_stream"].is_null()) {
    if (!body["tool_stream"].is_boolean()) throw std::invalid_argument("tool_stream must be a boolean");
    r.tool_stream = body["tool_stream"].get<bool>();
  }
  if (body.contains("ignore_eos") && !body["ignore_eos"].is_null()) {
    if (!body["ignore_eos"].is_boolean()) throw std::invalid_argument("ignore_eos must be a boolean");
    r.ignore_eos = body["ignore_eos"].get<bool>();
  }
  if (r.ignore_eos) {
    if (r.thinking_budget >= 0) throw std::invalid_argument("ignore_eos cannot be combined with thinking_token_budget");
    // Without a cap the output would run to the end of the context (65,536 tokens at --max-context's default).
    if (r.max_tokens <= 0)
      throw std::invalid_argument("ignore_eos needs max_tokens or max_completion_tokens above 0");
    // One constraint per request: a grammar's end is a stop the ban would refuse.
    if (!r.response_format.is_null() || r.tool_choice_required || !r.tool_choice_named.empty() ||
        (!r.parallel_tool_calls && !r.tools.empty()))
      throw std::invalid_argument("ignore_eos cannot be combined with structured output (response_format, a required "
                                  "or named tool_choice, or parallel_tool_calls: false)");
  }
  return r;
}

void validate(const RepetitionDetection& r) {
  if (r.max_pattern_size < 0 || r.min_pattern_size < 0 || r.min_count < 0 || r.max_run < 0 ||
      r.min_pattern_size > r.max_pattern_size)
    throw std::invalid_argument(
        "repetition_detection: max_pattern_size and min_pattern_size must be >= 0, with min_pattern_size <= "
        "max_pattern_size (both 0 turn the pattern test off)");
  if (r.max_pattern_size > 4096) throw std::invalid_argument("repetition_detection: max_pattern_size is at most 4096");
  if (r.max_pattern_size > 0 && r.min_count < 2)
    throw std::invalid_argument("repetition_detection: min_count must be >= 2 to detect repetitive patterns");
  if (r.max_run == 1) throw std::invalid_argument("repetition_detection: max_run must be 0 (off) or >= 2");
}

RepetitionDetection resolve_repetition(const Request& req, const RepetitionDetection& server) {
  const RepetitionDetection& q = req.repetition;
  RepetitionDetection r{q.max_pattern_size >= 0 ? q.max_pattern_size : server.max_pattern_size,
                        q.min_pattern_size >= 0 ? q.min_pattern_size : server.min_pattern_size,
                        q.min_count >= 0 ? q.min_count : server.min_count, q.max_run >= 0 ? q.max_run : server.max_run};
  // A request that sets max_pattern_size alone keeps the server's sizes only where they still fit.
  if (q.max_pattern_size >= 0 && q.min_pattern_size < 0) r.min_pattern_size = std::min(r.min_pattern_size, r.max_pattern_size);
  validate(r);
  return r;
}

RepetitionDetector::RepetitionDetector(const RepetitionDetection& r) : r_(r) {
  if (r_.max_pattern_size > 0) {
    if (r_.min_pattern_size <= 0) r_.min_pattern_size = 1;  // as vLLM: 0 means 1
    tail_.assign(r_.max_pattern_size, -1);
    run_.assign(r_.max_pattern_size + 1, 0);
  }
}

bool RepetitionDetector::push(int token) {
  bool hit = false;
  same_ = token == last_ ? same_ + 1 : 1;
  last_ = token;
  if (r_.max_run > 0) hit = same_ >= r_.max_run;
  const int Pmax = r_.max_pattern_size;
  if (Pmax > 0) {
    // run_[P] counts the trailing positions i (within the output) with token[i] == token[i - P]; the output ends in a
    // block of P tokens repeated min_count times exactly when (min_count - 1) * P of them do (vLLM's tail test).
    for (int P = 1; P <= Pmax; ++P) {
      const bool eq = n_ >= P && tail_[(n_ - P) % Pmax] == token;
      run_[P] = eq ? run_[P] + 1 : 0;
      // With max_run on, a run of one token (which is a block of any size P repeated) is max_run's to judge: the
      // block test sees it only when the window holds two different tokens.
      const bool one_token = r_.max_run > 0 && same_ >= static_cast<long>(r_.min_count) * P;
      if (P >= r_.min_pattern_size && !one_token && run_[P] >= static_cast<long>(r_.min_count - 1) * P) hit = true;
    }
    tail_[n_ % Pmax] = token;
  }
  ++n_;
  return hit;
}

std::vector<TokenLogprob> top_logprobs(std::span<const float> logits, int chosen, int k) {
  std::vector<TokenLogprob> out;
  if (logits.empty()) return out;
  // log p(i) = (x_i - m) - log(sum_j exp(x_j - m)) with m the row's maximum: the sum is at least 1 (the
  // maximum's own term), so the argmax's logprob is <= 0 in float as well.
  const float m = *std::max_element(logits.begin(), logits.end());
  double sum = 0;
  for (const float x : logits) sum += std::exp(double(x) - m);
  const double lse = std::log(sum);
  auto lp = [&](int i) { return static_cast<float>((double(logits[i]) - m) - lse); };
  // The k highest logits, by one pass over the row keeping a short list sorted by (logit desc, id asc).
  std::vector<int> top;
  top.reserve(size_t(k) + 1);
  for (int i = 0; i < static_cast<int>(logits.size()); ++i) {
    if (static_cast<int>(top.size()) == k && !(k > 0 && logits[i] > logits[top.back()])) continue;
    auto at = top.begin();
    while (at != top.end() && logits[*at] >= logits[i]) ++at;
    top.insert(at, i);
    if (static_cast<int>(top.size()) > k) top.pop_back();
  }
  if (chosen >= 0 && chosen < static_cast<int>(logits.size())) out.push_back({chosen, lp(chosen)});
  for (const int i : top)
    if (i != chosen) out.push_back({i, lp(i)});
  return out;
}

std::vector<AnswerToken> StrayThinkEnd::push(AnswerToken token, int room) {
  const bool tag = token.id >= 0 && token.id == think_end_ && visible_ && line_.empty();
  if (held_.empty() && !tag) {
    read(token.text);
    return {std::move(token)};
  }
  if (!held_.empty()) after_ += token.text;
  held_.push_back(std::move(token));
  after_.erase(0, blank_end(after_));
  const std::string_view after = after_;
  // after_ keeps the call, so every later tag comes back at once too.
  if (after.starts_with(kCallMark) || after.starts_with(kFunctionOpen)) return std::exchange(held_, {});
  ended_ = held() >= room || (after.empty() && held() >= kMaxHeld) ||
           !(kCallMark.starts_with(after) || kFunctionOpen.starts_with(after));
  return {};
}

void StrayThinkEnd::read(const std::string& text) {
  if (text.empty()) line_ += '?';  // the decoder holds the first bytes of a character: the line has begun
  if (!visible_) visible_ = text != kThinkEnd && blank_end(text) < text.size();
  for (const char c : text) {
    line_ += c;
    if (c == '\n') line_.clear();
    if (c == '`' || line_.ends_with("~~~") || line_.ends_with(kCallMark) || line_.ends_with(kFunctionOpen) ||
        ((c == '\t' || line_.size() == 4) && line_.find_first_not_of(" \t") == std::string::npos))
      think_end_ = -1;
  }
}

OutputParser::Delta OutputParser::push(const std::string& text) {
  buf_ += text;
  return drain(false, false);
}

OutputParser::Delta OutputParser::finish(std::string& why) {
  const bool stopped = why == "stop";
  Delta d = drain(true, stopped);
  if (stopped && unfinished_) why = kMalformedCall;
  else if (stopped && calls_ > 0) why = "tool_calls";
  return d;
}

// Keep possible code-span openers by delimiter width. A matching run closes its opener
// and consumes any intervening runs as literal code.
void OutputParser::FenceTracker::finish_ticks() {
  if (ticks_ == 0) return;
  auto match = std::find(unmatched_ticks_.begin(), unmatched_ticks_.end(), ticks_);
  if (match == unmatched_ticks_.end() && escaped_) {
    --ticks_;
    match = std::find(unmatched_ticks_.begin(), unmatched_ticks_.end(), ticks_);
  }
  if (match != unmatched_ticks_.end()) unmatched_ticks_.erase(match, unmatched_ticks_.end());
  else if (ticks_) unmatched_ticks_.push_back(ticks_);
  ticks_ = 0;
  escaped_ = false;
}

OutputParser::FenceTracker::Position OutputParser::FenceTracker::position(std::string_view candidate, bool final) {
  if (open_ || (!indent_ && !adjacent_)) return Text;
  if (unmatched_ticks_.empty() || probe_at_ == std::string_view::npos) return Call;
  auto closes_span = [&] {
    return probe_ticks_ && std::find(unmatched_ticks_.begin(), unmatched_ticks_.end(), probe_ticks_) != unmatched_ticks_.end();
  };
  // Only inspect newly arrived bytes while a possible span straddles the marker.
  for (; probe_at_ < candidate.size(); ++probe_at_) {
    const char c = candidate[probe_at_];
    if (c == '`') {
      ++probe_ticks_;
      probe_blank_ = false;
      continue;
    }
    if (closes_span()) return Text;
    probe_ticks_ = 0;
    if (c == '\n') {
      if (probe_blank_) {
        probe_at_ = std::string_view::npos;
        return Call;
      }
      probe_blank_ = true;
    } else if (c != ' ' && c != '\t' && c != '\r') probe_blank_ = false;
  }
  if (!final) return Pending;
  return closes_span() ? Text : Call;
}

void OutputParser::FenceTracker::after_call() {
  *this = FenceTracker{};
  indent_ = false;
  adjacent_ = true;
}

void OutputParser::FenceTracker::feed(const std::string& text) {
  if (text.empty()) return;
  adjacent_ = false;
  probe_at_ = probe_ticks_ = 0;
  probe_blank_ = false;
  for (char c : text) {
    if (!open_) {
      if (c == '`') ++ticks_;
      else {
        finish_ticks();
        escaped_ = c == '\\' && !escaped_;
      }
    }
    if (c == '\n') {
      end_line();
      continue;
    }
    if (indent_ && (c == ' ' || c == '\t')) continue;
    if (indent_) {
      indent_ = false;
      if (c == '`' || c == '~') {
        run_char_ = c;
        run_len_ = 1;
        in_run_ = true;
      } else {
        tail_ = true;
      }
      continue;
    }
    if (in_run_ && c == run_char_) {
      ++run_len_;
      continue;
    }
    in_run_ = false;
    if (c == '`') info_backtick_ = true;
    if (c != ' ' && c != '\t' && c != '\r') tail_ = true;
  }
}

void OutputParser::FenceTracker::end_line() {
  if (indent_ || open_) unmatched_ticks_.clear();
  if (run_len_ >= 3) {
    if (!open_ && (run_char_ != '`' || !info_backtick_)) {  // an opening fence may carry an info string ("```xml")
      open_ = true;
      unmatched_ticks_.clear();
      fence_char_ = run_char_;
      fence_len_ = run_len_;
    } else if (run_char_ == fence_char_ && run_len_ >= fence_len_ && !tail_) {
      open_ = false;
    }
  }
  indent_ = true;
  run_char_ = 0;
  run_len_ = 0;
  in_run_ = tail_ = info_backtick_ = false;
}

void OutputParser::emit_content(Delta& d, const std::string& text) {
  d.content += text;
  fence_.feed(text);
}

// Which parsed blocks go out as calls. A call to a function the request offered, and, as SGLang's qwen3_coder
// parser does, a well-formed call to one it did not (`ragon-search`, or `apply_patch` with the tool off: two A/B
// runs), so that the client answers it as an unsupported call and the model goes on; handed back as text, it was
// the turn's final answer and the task ended with an empty patch. What stays text: the chat template's own
// placeholder names (vllm#58147), a name no client could hold (empty, spaces, markup), and a block that named its
// function in a `<parameter=` tag, unless that name is offered.
bool OutputParser::callable(const ToolCall& call) const {
  if (offered(call.name)) return true;
  if (call.loose) return false;
  if (call.name.empty() || call.name == "function_name" || call.name == "example_function_name") return false;
  for (char c : call.name)
    if (std::isspace(static_cast<unsigned char>(c)) || c == '<' || c == '>' || c == '"' || c == '\'') return false;
  return true;
}

bool OutputParser::offered(const std::string& function) const {
  for (const json& t : tools_) {
    if (!t.is_object()) continue;
    const json& fn = t.contains("function") && t["function"].is_object() ? t["function"] : t;
    if (fn.value("name", "") == function) return true;
  }
  return false;
}

OutputParser::Delta OutputParser::drain(bool final, bool stopped) {
  Delta d;
  while (!buf_.empty()) {
    if (in_reasoning_) {
      size_t end = buf_.find(kThinkEnd);
      if (end != std::string::npos) {
        d.reasoning += buf_.substr(0, end);
        buf_.erase(0, end + kThinkEnd.size());
        in_reasoning_ = false;
        skip_newlines_ = 2;  // the template puts "\n\n" after </think>; it belongs to neither part
        continue;
      }
      const size_t hold = final ? 0 : partial_tag(buf_, kThinkEnd);
      d.reasoning += buf_.substr(0, buf_.size() - hold);
      buf_.erase(0, buf_.size() - hold);
      break;
    }
    while (skip_newlines_ > 0 && !buf_.empty() && buf_[0] == '\n') {
      buf_.erase(0, 1);
      --skip_newlines_;
    }
    if (!buf_.empty()) skip_newlines_ = 0;
    if (buf_.empty()) break;
    if (tools_.is_array() && !tools_.empty()) {
      const size_t open = buf_.find(kCallOpen);
      if (open == std::string::npos) {
        const size_t hold = final ? 0 : partial_tag(buf_, kCallOpen);
        emit_content(d, buf_.substr(0, buf_.size() - hold));
        buf_.erase(0, buf_.size() - hold);
        break;
      }
      emit_content(d, buf_.substr(0, open));
      buf_.erase(0, open);
      // A block the model opened with `<parameter=` where `<function=` belongs (SWE-bench, sympy-19040: the
      // function's name written as the first parameter's) is read as a call too; parse_call decides.
      const size_t after = buf_.find_first_not_of(" \t\r\n", kCallOpen.size());
      const std::string rest = after == std::string::npos ? std::string() : buf_.substr(after, kParameterOpen.size());
      auto opens = [&](const std::string& tag) { return rest.compare(0, tag.size(), tag) == 0 && rest.size() >= tag.size(); };
      auto may_open = [&](const std::string& tag) {
        return rest.size() < tag.size() && tag.compare(0, rest.size(), rest) == 0;
      };
      const bool call_follows = opens(kFunctionOpen) || opens(kParameterOpen);
      const bool may_follow = !call_follows && (may_open(kFunctionOpen) || may_open(kParameterOpen));
      const auto position = call_follows || may_follow ? fence_.position(buf_, final) : FenceTracker::Text;
      if (position == FenceTracker::Pending) break;
      if (position == FenceTracker::Text) {
        emit_content(d, kCallOpen);
        buf_.erase(0, kCallOpen.size());
        continue;
      }
      if (!call_follows) {  // too little text yet to tell
        if (stopped) emit_content(d, buf_);  // the model wrote the marker alone; cut, it may be a call's first tag
        if (final) buf_.clear();
        break;
      }
      const CallEnd end = call_end(buf_, stopped);
      if (end.kind != CallEnd::Closed) {
        if (stream_calls_ && !final) stream_call(d, std::string_view(buf_).substr(kCallOpen.size(), end.at - kCallOpen.size()), false);
        if (final) {
          // The answer ended inside the call. One whose `</function>` came before the end is a call the model
          // stopped short of closing (SWE-bench, sympy-13757: `</function>` and then the end of the turn), as
          // SGLang reads it. Anything shorter is dropped, and finish() says so: half a call is neither run nor an
          // answer. A name that is no call's (callable) stays text.
          const std::string block = buf_.substr(kCallOpen.size());
          const auto call = parse_call(block);
          if (call && !callable(*call)) emit_content(d, buf_);
          else if (call && end.kind == CallEnd::FunctionClosed) finish_call(d, block, *call);
          else unfinished_ = true;
          buf_.clear();
        }
        break;
      }
      const size_t close = end.at;
      const std::string block = buf_.substr(kCallOpen.size(), close - kCallOpen.size());
      buf_.erase(0, close + kCallClose.size());
      auto call = parse_call(block);
      if (call && callable(*call) && (!call->loose || block.find(kFunctionClose) != std::string::npos)) finish_call(d, block, *call);
      else emit_content(d, kCallOpen + block + kCallClose);  // the template's placeholder, or no call at all
      continue;
    }
    d.content += buf_;
    buf_.clear();
  }
  if (!d.tool_calls.empty() || !d.call_pieces.empty()) {
    // Text between or after calls is whitespace in practice; drop it rather than send stray newlines.
    if (strip(d.content).empty()) d.content.clear();
  }
  return d;
}

// A whole call, sent as one or, streamed, as what its pieces have not said yet.
void OutputParser::finish_call(Delta& d, const std::string& block, const ToolCall& call) {
  if (!stream_calls_) d.tool_calls.push_back(call);
  else if (call.loose) d.call_pieces.push_back({calls_, call.name, call.arguments, true});  // known as a call only now
  else stream_call(d, block, true);
  call_ = {};
  fence_.after_call();
  ++calls_;
}

namespace {

// Where the parameters' values of a call stand in its text, read as parse_call reads them. Asked for rising places, one
// pass over the text answers them all: a value may quote any number of tags, and each piece of the answer asks again.
class Values {
 public:
  explicit Values(std::string_view text) : text_(text), name_end_(text.find('>', kCallOpen.size())), past_(name_end_) { next(); }
  // Whether `place` stands inside a parameter's tag or value, or before the end of the function's own tag.
  bool hold(size_t place) {
    if (name_end_ >= place) return true;
    while (end_ < place) {
      past_ = parameter_closed_ ? end_ + kParameterClose.size() : end_;
      next();
    }
    return open_ < place;
  }
  size_t past() const { return past_; }  // the end of the last parameter before the place asked for

 private:
  void next() {
    static const std::string next_open = "\n" + kParameterOpen;
    open_ = text_.find(kParameterOpen, past_);
    const size_t tag = text_.find('>', open_), close = text_.find(kParameterClose, tag);
    end_ = std::min(close, text_.find(next_open, tag));
    parameter_closed_ = end_ == close;
  }
  std::string_view text_;
  size_t name_end_, past_, open_ = 0, end_ = 0;
  bool parameter_closed_ = false;
};

}  // namespace

// Where the call that `text` starts with ends. Outside a value `</tool_call>` ends it. Inside one it is quoted, unless
// the model left its last value open: then `</function>` stands right before it, as it also does where a value quotes
// the end of a call. What follows tells the two apart, and until it does the call waits.
OutputParser::CallEnd OutputParser::call_end(std::string_view text, bool stopped) {
  constexpr size_t npos = std::string_view::npos;
  Values values(text);
  for (size_t close = text.find(kCallClose); close != npos; close = text.find(kCallClose, close + 1)) {
    if (!values.hold(close)) return {CallEnd::Closed, close};
    if (!ends_with_tag(text.substr(0, close), kFunctionClose)) continue;
    const CallEnd::Kind kind = open_value_end(text.substr(close + kCallClose.size()), stopped);
    if (kind != CallEnd::Quoted) return {kind, close};
  }
  if (!values.hold(text.size()) && text.find(kFunctionClose, values.past()) != npos) return {CallEnd::FunctionClosed, text.size()};
  return {CallEnd::Open, text.size()};
}

// Whether a value left open ended at the `</function></tool_call>` that `rest` follows. It did when nothing but further
// calls follows, up to the answer's own stop (`stopped`) right after one or to one whose parameter closes: a `</parameter>` after
// anything else closes this value, which quoted the tags. An answer cut before that leaves it open.
OutputParser::CallEnd::Kind OutputParser::open_value_end(std::string_view rest, bool stopped) {
  constexpr size_t npos = std::string_view::npos;
  size_t at = 0;
  // Reads `tag` after blanks: Closed when it is there, Open while it may still come.
  auto take = [&](const std::string& tag) {
    at = std::min(rest.find_first_not_of(" \t\r\n", at), rest.size());
    const std::string_view left = rest.substr(at);
    if (left.starts_with(tag)) {
      at += tag.size();
      return CallEnd::Closed;
    }
    return std::string_view(tag).starts_with(left) ? CallEnd::Open : CallEnd::Quoted;
  };
  while (true) {
    CallEnd::Kind next = take(kCallOpen);
    if (stopped && at == rest.size() && next == CallEnd::Open) return CallEnd::Closed;
    if (next == CallEnd::Closed) next = take(kFunctionOpen);
    if (next != CallEnd::Closed) return next;
    at = rest.find_first_of("<>\n", at);
    if (at == npos) return CallEnd::Open;
    if (rest[at++] != '>') return CallEnd::Quoted;
    next = take(kParameterOpen);
    if (next == CallEnd::Closed) {
      at = rest.find_first_of("<>\r\n", at);
      if (at == npos) return CallEnd::Open;
      if (rest[at++] != '>') return CallEnd::Quoted;
      if (rest.find(kParameterClose, at) != npos) return CallEnd::Closed;
      // No value closes any more: the calls were all left open, if the answer stopped right after the end of one.
      const bool at_end = stopped && ends_with_tag(rest, kCallClose) && ends_with_tag(rest.substr(0, rest.rfind(kCallClose)), kFunctionClose);
      return at_end ? CallEnd::Closed : CallEnd::Open;
    }
    if (next == CallEnd::Quoted) next = take(kFunctionClose);
    if (next == CallEnd::Closed) next = take(kCallClose);
    if (next != CallEnd::Closed) return next;
  }
}

// The next piece of the call whose block (the text after `<tool_call>`) has come this far, read as parse_call reads the
// whole block. The first piece opens the arguments' object, so a call cut right after its name is no call without
// arguments. Text goes out once nothing that follows can change it: held back are the start of a tag that may end the
// value, the value's last newline (the template's, not the value's) and, from a `</function>` on, everything, since it
// ends a value the model left open unless a `</parameter>` still comes.
void OutputParser::stream_call(Delta& d, std::string_view block, bool complete) {
  constexpr size_t npos = std::string_view::npos;
  CallPiece piece;
  piece.index = calls_;
  if (!call_.open) {
    const size_t f = block.find_first_not_of(" \t\r\n");
    if (f == npos || block.compare(f, kFunctionOpen.size(), kFunctionOpen) != 0) return;
    const size_t end = block.find('>', f);
    if (end == npos) return;
    ToolCall call;
    call.name = strip(std::string(block.substr(f + kFunctionOpen.size(), end - f - kFunctionOpen.size())));
    if (!callable(call)) return;
    call_.open = true;
    call_.at = end + 1;
    call_.name = piece.name = call.name;
    piece.arguments = "{";
  }
  // JSON string text without its quotes; escaping is per character, so pieces join to the whole's.
  auto escaped = [](std::string_view s) {
    const std::string q = dump_json(json(std::string(s)));
    return q.substr(1, q.size() - 2);
  };
  const std::string next_open = "\n" + kParameterOpen;
  std::string& out = piece.arguments;
  // The value as the string the whole call has for a text that is not JSON, after what already went out of it.
  auto as_text = [&](std::string_view raw) {
    out += call_.json.close() + "," + dump_json(json(call_.param)) + ":\"" + escaped(raw);
    call_.sent = OpenCall::Text;
  };
  while (true) {
    if (!call_.in_value) {
      const size_t p = block.find(kParameterOpen, call_.at);
      const size_t end = p == npos ? npos : block.find('>', p);
      if (end == npos) break;
      call_.param = strip(std::string(block.substr(p + kParameterOpen.size(), end - p - kParameterOpen.size())));
      call_.sent = param_type(call_.name, call_.param) == "string" ? OpenCall::Text : OpenCall::Whole;
      out += (call_.any ? "," : "") + dump_json(json(call_.param)) + (call_.sent == OpenCall::Text ? ":\"" : ":");
      call_.any = call_.in_value = true;
      call_.started = false;
      call_.at = end + 1;
    }
    const size_t close = block.find(kParameterClose, call_.at);
    size_t end = std::min(close, block.find(next_open, call_.at));
    const size_t function_end = end == npos ? block.find(kFunctionClose, call_.at) : npos;
    if (end == npos && complete) end = open_value_close(block, call_.at);
    if (end == npos) {
      std::string_view ready = block.substr(call_.at, std::min(function_end, block.size()) - call_.at);
      if (function_end == npos)
        ready.remove_suffix(std::max({partial_tag(ready, kParameterClose), partial_tag(ready, next_open),
                                      partial_tag(ready, kFunctionClose), partial_tag(ready, kCallClose)}));
      if (ready.empty()) break;
      if (!call_.started && ready.front() == '\n') {
        ready.remove_prefix(1);
        ++call_.at;
      }
      if (!call_.started) call_.value_at = call_.at;
      call_.started = true;
      if (!ready.empty() && ready.back() == '\n') ready.remove_suffix(1);
      if (call_.sent == OpenCall::Whole) {
        const size_t first = ready.find_first_not_of(" \t\r\n");
        if (first == npos || (ready[first] != '[' && ready[first] != '{')) break;
        call_.sent = OpenCall::Json;
        call_.json = {};
      }
      call_.at += ready.size();
      if (call_.sent == OpenCall::Text) out += escaped(ready);
      else if (!call_.json.push(ready, out)) as_text(block.substr(call_.value_at, call_.at - call_.value_at));
      break;
    }
    std::string_view rest = block.substr(call_.at, end - call_.at);
    if (!call_.started && !rest.empty() && rest.front() == '\n') rest.remove_prefix(1);
    if (!rest.empty() && rest.back() == '\n') rest.remove_suffix(1);
    if (call_.sent == OpenCall::Whole) out += dump_json(value_of(call_.name, call_.param, std::string(rest)));
    else if (call_.sent == OpenCall::Text) out += escaped(rest);
    else {
      const std::string_view raw = block.substr(call_.value_at, call_.at + rest.size() - call_.value_at);
      if (!call_.json.push(rest, out) || value_of(call_.name, call_.param, std::string(raw)).is_string()) as_text(raw);
    }
    if (call_.sent == OpenCall::Text) out += "\"";
    call_.in_value = false;
    call_.at = end == close ? close + kParameterClose.size() : end;
  }
  if (complete) out += "}";
  piece.last = complete;
  if (!piece.name.empty() || !out.empty()) d.call_pieces.push_back(std::move(piece));
}

std::optional<ToolCall> OutputParser::parse_call(const std::string& block) const {
  const std::string fopen = "<function=";
  ToolCall call;
  size_t f = block.find(fopen);
  if (f == std::string::npos) {
    // `<tool_call>\n<parameter=NAME>`: the function's name in the wrong tag. A call only with `</function>` later.
    const size_t first = block.find_first_not_of(" \t\r\n");
    if (first == std::string::npos || block.compare(first, kParameterOpen.size(), kParameterOpen) != 0)
      return std::nullopt;
    f = first;
    call.loose = true;
  }
  size_t fend = block.find('>', f);
  if (fend == std::string::npos) return std::nullopt;
  const size_t name_at = f + (call.loose ? kParameterOpen.size() : fopen.size());
  call.name = strip(block.substr(name_at, fend - name_at));
  json args = json::object();
  size_t pos = fend + 1;
  const std::string popen = "<parameter=", pclose = "</parameter>";
  while (true) {
    size_t p = block.find(popen, pos);
    if (p == std::string::npos) break;
    size_t pend = block.find('>', p);
    if (pend == std::string::npos) break;
    const std::string name = strip(block.substr(p + popen.size(), pend - p - popen.size()));
    // A value ends at its </parameter>. One the model left open ends where the next parameter starts on
    // a line of its own, as the template writes them (vllm#57699), so it cannot swallow its neighbour;
    // markup inside a value that is not at a line start stays part of the value. A last value left open
    // ends at the call's own </function>, the last one.
    const size_t close = block.find(pclose, pend);
    const size_t next = block.find("\n" + popen, pend);
    size_t vend = std::min(close, next);
    if (vend == std::string::npos) vend = open_value_close(block, pend);
    std::string value = block.substr(pend + 1, vend - pend - 1);
    if (!value.empty() && value.front() == '\n') value.erase(0, 1);
    if (!value.empty() && value.back() == '\n') value.pop_back();
    args[name] = value_of(call.name, name, value);
    pos = vend == close ? close + pclose.size() : vend;
  }
  call.arguments = dump_json(args);  // a value may hold bytes that are no character
  return call;
}

// The type the tool's schema declares for a parameter; "string" for one it does not declare.
std::string OutputParser::param_type(const std::string& function, const std::string& param) const {
  std::string type = "string";
  for (const json& t : tools_) {
    const json& fn = t.contains("function") ? t["function"] : t;
    if (fn.value("name", "") != function) continue;
    if (fn.contains("parameters") && fn["parameters"].contains("properties") &&
        fn["parameters"]["properties"].contains(param)) {
      const json& prop = fn["parameters"]["properties"][param];
      if (prop.contains("type") && prop["type"].is_string()) type = prop["type"];
      else if (prop.contains("type") && prop["type"].is_array() && !prop["type"].empty()) type = prop["type"][0];
      else type = "object";
    }
  }
  return type;
}

// A parameter's text as its JSON value: a string as it is, another type parsed, or its text when that fails.
json OutputParser::value_of(const std::string& function, const std::string& param, const std::string& raw) const {
  if (param_type(function, param) == "string") return json(raw);
  json parsed = json::parse(strip(raw), nullptr, false);
  return parsed.is_discarded() ? json(raw) : parsed;
}

}  // namespace ragon::serve

namespace ragon::serve {
namespace {

std::string text_of_parts(const json& parts) {
  std::string out;
  if (parts.is_string()) return parts.get<std::string>();
  if (!parts.is_array()) return out;
  for (const json& p : parts)
    if (p.is_object() && p.contains("text") && p["text"].is_string()) out += p["text"].get<std::string>();
  return out;
}

std::string call_id_of(const json& item) {
  return item.contains("call_id") && item["call_id"].is_string() && !item["call_id"].get<std::string>().empty()
             ? item["call_id"].get<std::string>()
             : item.value("id", "");
}

// One Responses input item as a chat message, or null to drop it.
json normalize_item(const json& item, bool vision) {
  const std::string type = item.value("type", "message");
  if (type == "custom_tool_call") {
    // Replayed as the one-parameter function call it was offered as, so the turn renders as the model
    // wrote it and the prefix cache still matches.
    json args = json::object();
    args[kCustomToolInput] = item.contains("input") && item["input"].is_string() ? item["input"] : json("");
    return json{{"role", "assistant"},
                {"tool_calls", json::array({json{{"id", call_id_of(item)},
                                                 {"type", "function"},
                                                 {"function", {{"name", item.value("name", "")}, {"arguments", args.dump()}}}}})}};
  }
  if (type == "function_call") {
    std::string args = "{}";
    if (item.contains("arguments")) {
      const json& raw = item["arguments"];
      if (raw.is_string()) {
        json parsed = json::parse(raw.get<std::string>(), nullptr, false);
        if (!parsed.is_discarded() && parsed.is_object()) args = raw.get<std::string>();
      } else if (raw.is_object()) {
        args = raw.dump();
      }
    }
    return json{{"role", "assistant"},
                {"tool_calls", json::array({json{{"id", call_id_of(item)},
                                                 {"type", "function"},
                                                 {"function", {{"name", item.value("name", "")}, {"arguments", args}}}}})}};
  }
  if (type == "function_call_output" || type == "custom_tool_call_output") {
    const json& out = item.contains("output") ? item["output"] : json("");
    // With vision, a list holding images stays a list of parts, so the images render in the tool message
    // (VISION §20.6: production flattens it to its text and drops the images, so `view_image` never reaches the
    // model there). Without images, or without vision, the concatenated text as before.
    bool has_image = false;
    if (vision && out.is_array())
      for (const json& p : out)
        has_image = has_image || (p.is_object() && (p.value("type", "") == "input_image" || p.value("type", "") == "image_url"));
    if (has_image) {
      json parts = json::array();
      for (const json& p : out) {
        if (!p.is_object()) continue;
        const std::string pt = p.value("type", "");
        if (pt == "input_image" || pt == "image_url") parts.push_back(p);
        else if (p.contains("text") && p["text"].is_string()) parts.push_back({{"type", "text"}, {"text", p["text"]}});
      }
      return json{{"role", "tool"}, {"tool_call_id", item.value("call_id", "")}, {"content", parts}};
    }
    return json{{"role", "tool"}, {"tool_call_id", item.value("call_id", "")}, {"content", text_of_parts(out)}};
  }
  if (type == "reasoning") {
    std::string text;
    auto collect = [&](const char* key) {
      if (!item.contains(key) || !item[key].is_array()) return;
      for (const json& e : item[key]) {
        if (e.is_object() && e.contains("text") && e["text"].is_string() && !e["text"].get<std::string>().empty()) {
          if (!text.empty()) text += "\n";
          text += e["text"].get<std::string>();
        }
      }
    };
    collect("summary");
    if (text.empty()) collect("content");
    if (text.empty()) return json();
    return json{{"role", "assistant"}, {"reasoning_content", text}};
  }
  if (type != "message") return json();  // built-in tool calls this server never offered
  std::string role = item.value("role", "user");
  if (role == "developer") role = "system";
  json msg = {{"role", role}};
  // Content stays a list of parts when it is one (the template concatenates their text): input_text and
  // output_text parts become text parts, anything else is kept for the template to accept or refuse.
  if (item.contains("content") && !item["content"].is_null()) {
    const json& c = item["content"];
    if (!c.is_array()) {
      msg["content"] = c;
    } else {
      json parts = json::array();
      for (const json& p : c) {
        const std::string pt = p.is_object() ? p.value("type", "") : "";
        if (pt == "input_text" || pt == "output_text")
          parts.push_back({{"type", "text"}, {"text", p.contains("text") && p["text"].is_string() ? p["text"] : json("")}});
        else
          parts.push_back(p);
      }
      msg["content"] = parts;
    }
  }
  return msg;
}

bool empty_content(const json& m) {
  return !m.contains("content") || m["content"].is_null() || (m["content"].is_string() && m["content"].get<std::string>().empty());
}

json as_parts(const json& c) {
  if (c.is_array()) return c;
  if (c.is_string() && !c.get<std::string>().empty()) return json::array({json{{"type", "text"}, {"text", c}}});
  return json::array();
}

}  // namespace

Request parse_responses_request(const json& sent, bool vision, bool namespaces, const char* unsupported_backend,
                                bool late_reminders) {
  if (!sent.is_object()) throw std::invalid_argument("the request body must be a JSON object");
  const std::optional<json> omitted = unsupported_backend ? omit_history_images(sent, true, unsupported_backend) : std::nullopt;
  const json& body = omitted ? *omitted : sent;
  json messages = json::array();
  if (body.contains("instructions") && body["instructions"].is_string() && !body["instructions"].get<std::string>().empty())
    messages.push_back({{"role", "system"}, {"content", body["instructions"]}});
  if (!body.contains("input")) throw std::invalid_argument("input is required");
  if (body["input"].is_string()) {
    messages.push_back({{"role", "user"}, {"content", body["input"]}});
  } else if (body["input"].is_array()) {
    for (const json& item : body["input"]) {
      json m = normalize_item(item, vision);
      if (!m.is_null()) messages.push_back(std::move(m));
    }
  } else {
    throw std::invalid_argument("input must be a string or a list of items");
  }
  // One assistant turn arrives as several items (reasoning, message, function calls): merge them.
  json merged = json::array();
  for (json& m : messages) {
    if (m["role"] == "assistant" && !merged.empty() && merged.back()["role"] == "assistant") {
      json& prev = merged.back();
      // As production merges them: two strings join with a blank line, anything else as parts.
      if (!empty_content(m)) {
        if (empty_content(prev)) {
          prev["content"] = m["content"];
        } else if (prev["content"].is_string() && m["content"].is_string()) {
          prev["content"] = prev["content"].get<std::string>() + "\n\n" + m["content"].get<std::string>();
        } else {
          json parts = as_parts(prev["content"]);
          for (const json& p : as_parts(m["content"])) parts.push_back(p);
          prev["content"] = parts;
        }
      }
      if (m.contains("tool_calls")) {
        if (!prev.contains("tool_calls")) prev["tool_calls"] = json::array();
        for (const json& c : m["tool_calls"]) prev["tool_calls"].push_back(c);
      }
      if (m.contains("reasoning_content")) {
        const std::string nr = m["reasoning_content"];
        prev["reasoning_content"] = prev.contains("reasoning_content")
                                        ? prev["reasoning_content"].get<std::string>() + "\n" + nr
                                        : nr;
      }
      continue;
    }
    merged.push_back(std::move(m));
  }
  // A system message's text: a string content is one chunk (even an empty one), a list contributes each part's text
  // as a chunk of its own, and chunks are joined by blank lines; nothing when it has no text.
  const auto system_text = [](const json& m) -> std::optional<std::string> {
    const json c = m.contains("content") ? m["content"] : json();
    if (c.is_string()) return c.get<std::string>();
    std::optional<std::string> text;
    if (c.is_array())
      for (const json& p : c)
        if (p.is_object() && p.contains("text") && p["text"].is_string())
          text = (text ? *text + "\n\n" : std::string()) + p["text"].get<std::string>();
    return text;
  };
  // Without late_reminders no system message is a later one: all of them lead, in their order.
  if (!late_reminders)
    std::stable_partition(merged.begin(), merged.end(), [](const json& m) { return m["role"] == "system"; });
  // The system messages before the first other message are one leading system message. A later one stays where it is,
  // a message of its own, and the template renders it as a <system-reminder>: moved to the front, or joined to the
  // one before it, it would change text the last request already sent, and everything after that is read again (100 %
  // of the user turns with such a message re-read more than 5 % of the prompt before them, 2 % of those without).
  json final_messages = json::array();
  bool leading = true;
  for (json& m : merged) {
    if (m["role"] != "system") {
      leading = false;
      final_messages.push_back(std::move(m));
      continue;
    }
    const std::optional<std::string> text = system_text(m);
    if (!text) continue;
    if (leading && !final_messages.empty())
      final_messages[0]["content"] = final_messages[0]["content"].get<std::string>() + "\n\n" + *text;
    else
      final_messages.push_back({{"role", "system"}, {"content", *text}});
  }
  // The request's last item is the last one that is no such reminder: the drafter's rule reads it, and it is rendered
  // the same with a reminder after it as without one, or the reminder would change the turn before it.
  LastItem last_item = LastItem::kNone;
  for (size_t i = final_messages.size(); i-- > 0;) {
    json& m = final_messages[i];
    if (m["role"] == "system") continue;
    last_item = last_item_of(json::array({m}));
    final_assistant_as_user(m);
    break;
  }

  json chat = json::object();
  chat["messages"] = final_messages;
  json tools = json::array();
  std::vector<std::string> custom;
  std::vector<Request::CustomFormat> formats;
  std::map<std::string, std::string> tool_namespaces;
  if (body.contains("tools") && body["tools"].is_array()) {
    for (std::size_t i = 0; i < body["tools"].size(); ++i) {
      const json& t = body["tools"][i];
      if (!t.is_object()) continue;
      const std::string type = t.value("type", "");
      if (type == "custom") {
        // A custom (freeform) tool, as Codex offers apply_patch under some model families: the model has
        // no freeform format, so it is offered as a function with the one string parameter `input`. Its
        // description is rendered with the grammar from `format` appended (without it the model wrote a
        // unified diff where apply_patch's syntax was wanted, 2026-11-01). A `grammar` format (Lark or regex) is
        // also enforced on the input (serve/structured.hpp, API §4).
        json fn = {{"name", t.value("name", "")}};
        std::string description = t.contains("description") && t["description"].is_string() ? t["description"] : "";
        if (t.contains("format") && t["format"].is_object() && t["format"].value("type", "") == "grammar" &&
            t["format"].contains("definition") && t["format"]["definition"].is_string()) {
          const std::string syntax = t["format"].value("syntax", "");
          description += (description.empty() ? "" : "\n\n") + std::string("The input must follow this ") +
                         (syntax.empty() ? "" : syntax + " ") + "grammar:\n" + t["format"]["definition"].get<std::string>();
        }
        if (t.contains("format") && t["format"].is_object() && t["format"].value("type", "") == "grammar")
          formats.push_back({t.value("name", ""), t["format"].contains("syntax") && t["format"]["syntax"].is_string()
                                                      ? t["format"]["syntax"].get<std::string>() : std::string(),
                             t["format"].contains("definition") && t["format"]["definition"].is_string()
                                 ? t["format"]["definition"].get<std::string>() : std::string(),
                             static_cast<int>(i)});
        fn["description"] = description.empty() ? json() : json(description);
        json prop = json::object();
        prop["type"] = "string";
        prop["description"] = "The tool's input, as free text";
        json props = json::object();
        props[kCustomToolInput] = prop;
        fn["parameters"] = json::object();
        fn["parameters"]["type"] = "object";
        fn["parameters"]["properties"] = props;
        fn["parameters"]["required"] = json::array({kCustomToolInput});
        fn["strict"] = json();
        tools.push_back({{"type", "function"}, {"function", fn}});
        custom.push_back(fn["name"].get<std::string>());
        continue;
      }
      if (type == "namespace" && namespaces) {
        const std::string ns = t.value("name", "");
        if (t.contains("tools") && t["tools"].is_array())
          for (const json& f : t["tools"]) {
            if (!f.is_object() || f.value("type", "") != "function" || f.value("name", "").empty()) continue;
            json fn = {{"name", f.value("name", "")}};
            fn["description"] = f.contains("description") ? f["description"] : json();
            fn["parameters"] = f.contains("parameters") ? f["parameters"] : json();
            fn["strict"] = f.contains("strict") ? f["strict"] : json();
            tools.push_back({{"type", "function"}, {"function", fn}});
            tool_namespaces.emplace(f.value("name", ""), ns);
          }
        continue;
      }
      if (type != "function") continue;
      json fn = {{"name", t.value("name", "")}};
      fn["description"] = t.contains("description") ? t["description"] : json();
      fn["parameters"] = t.contains("parameters") ? t["parameters"] : json();
      fn["strict"] = t.contains("strict") ? t["strict"] : json();
      tools.push_back({{"type", "function"}, {"function", fn}});
    }
  }
  if (!tools.empty() && body.value("tool_choice", json("auto")) != "none") chat["tools"] = tools;
  // tool_choice in either shape (named_tool reads both) and parallel_tool_calls as chat reads them.
  for (const char* k : {"model", "stream", "temperature", "top_p", "top_k", "min_p", "presence_penalty",
                        "repetition_penalty", "seed", "stop", "chat_template_kwargs", "repetition_detection",
                        "tool_choice", "parallel_tool_calls", "thinking_token_budget"})
    if (body.contains(k)) chat[k] = body[k];
  // ignore_eos is a chat/completions extension. Validate its conflict when a Responses request opts into a budget.
  if (chat.contains("thinking_token_budget") && !chat["thinking_token_budget"].is_null() && body.contains("ignore_eos"))
    chat["ignore_eos"] = body["ignore_eos"];
  if (body.contains("max_output_tokens") && body["max_output_tokens"].is_number()) chat["max_tokens"] = body["max_output_tokens"];
  if (body.contains("reasoning") && body["reasoning"].is_object() && body["reasoning"].contains("effort") &&
      body["reasoning"]["effort"].is_string()) {
    const std::string effort = body["reasoning"]["effort"];
    if (effort == "none") {
      if (!chat.contains("chat_template_kwargs")) chat["chat_template_kwargs"] = json::object();
      if (!chat["chat_template_kwargs"].contains("enable_thinking")) chat["chat_template_kwargs"]["enable_thinking"] = false;
    } else {
      chat["reasoning_effort"] = effort;
    }
  }
  Request r = parse_request(chat, true, vision);
  r.last_item = last_item;
  r.conversation = conversation_of(body);  // this and the workload sit on the Responses body, which `chat` does not copy
  r.workload = workload_of(body);
  r.custom_tools = std::move(custom);
  r.tool_namespaces = std::move(tool_namespaces);
  if (!r.tools.empty()) r.custom_formats = std::move(formats);
  // `text.format` (json_schema with a flat `schema`, json_object; `text` asks for nothing) as a response_format.
  if (body.contains("text") && body["text"].is_object() && body["text"].contains("format") &&
      body["text"]["format"].is_object()) {
    const json& f = body["text"]["format"];
    const std::string type = f.contains("type") && f["type"].is_string() ? f["type"].get<std::string>() : "";
    if (type == "json_object") {
      r.response_format = json{{"type", "json_object"}};
    } else if (type == "json_schema") {
      json js = json::object();
      if (f.contains("schema")) js["schema"] = f["schema"];
      if (f.contains("name")) js["name"] = f["name"];
      if (f.contains("strict")) js["strict"] = f["strict"];
      r.response_format = json{{"type", "json_schema"}, {"json_schema", js}};
    }
    r.response_format_param = "text.format.schema";
  }
  if (body.contains("prompt_cache_key") && body["prompt_cache_key"].is_string())
    r.session_key = body["prompt_cache_key"].get<std::string>();
  return r;
}

std::string custom_tool_input(const std::string& arguments) {
  const json args = json::parse(arguments, nullptr, false);
  if (args.is_object()) {
    if (args.contains(kCustomToolInput) && args[kCustomToolInput].is_string()) return args[kCustomToolInput];
    if (args.empty()) return "";  // a call with no parameters: an empty input, not the text "{}"
    if (args.size() == 1 && args.begin()->is_string()) return args.begin().value();
  }
  return arguments;
}

bool ResponseItems::custom(const std::string& name) const {
  return std::find(custom_tools_.begin(), custom_tools_.end(), name) != custom_tools_.end();
}

void ResponseItems::close_reasoning() {
  if (!reasoning_open_) return;
  reasoning_open_ = false;
  json item = {{"type", "reasoning"}, {"id", reasoning_id_}, {"summary", json::array()},
               {"content", json::array({json{{"type", "reasoning_text"}, {"text", reasoning_}}})}};
  output_.push_back(item);
  emit_("response.output_item.done", {{"output_index", reasoning_index_}, {"item", item}});
}

void ResponseItems::close_message() {
  if (!message_open_) return;
  message_open_ = false;
  json item = {{"type", "message"}, {"id", message_id_}, {"role", "assistant"}, {"status", "completed"},
               {"content", json::array({json{{"type", "output_text"}, {"text", content_}, {"annotations", json::array()}}})}};
  output_.push_back(item);
  emit_("response.output_item.done", {{"output_index", message_index_}, {"item", item}});
}

void ResponseItems::close() {
  close_reasoning();
  close_message();
}

std::string end_response(json& response, const std::string& finish, bool repetition_completed) {
  const bool repeated = finish == "repetition", malformed = finish == kMalformedCall,
             cut = finish == "length" || malformed || (repeated && !repetition_completed);
  response["status"] = cut ? "incomplete" : "completed";
  if (cut) response["incomplete_details"] = {{"reason", repeated || malformed ? finish : "max_output_tokens"}};
  if (repeated) response["stop_reason"] = "repetition";
  return cut ? "response.incomplete" : "response.completed";
}

void ResponseItems::deliver(const OutputParser::Delta& d) {
  if (!d.reasoning.empty()) {
    close_message();
    if (!reasoning_open_) {
      reasoning_open_ = true;
      reasoning_.clear();
      reasoning_id_ = new_id("rs_");
      reasoning_index_ = static_cast<int>(output_.size());
      emit_("response.output_item.added",
            {{"output_index", reasoning_index_},
             {"item", {{"type", "reasoning"}, {"id", reasoning_id_}, {"summary", json::array()}, {"content", json::array()}}}});
    }
    reasoning_ += d.reasoning;
    emit_("response.reasoning_text.delta",
          {{"item_id", reasoning_id_}, {"output_index", reasoning_index_}, {"content_index", 0}, {"delta", d.reasoning}});
  }
  // Whitespace after a tool call separates calls (SGLang's rule): no item, no delta.
  const bool after_call = !output_.empty() && !message_open_ && !reasoning_open_ &&
                          (output_.back()["type"] == "function_call" || output_.back()["type"] == "custom_tool_call");
  if (!d.content.empty() && !(after_call && strip(d.content).empty())) {
    close_reasoning();
    if (!message_open_) {
      message_open_ = true;
      content_.clear();
      message_id_ = new_id("msg_");
      message_index_ = static_cast<int>(output_.size());
      emit_("response.output_item.added",
            {{"output_index", message_index_},
             {"item", {{"type", "message"}, {"id", message_id_}, {"role", "assistant"}, {"status", "in_progress"}, {"content", json::array()}}}});
    }
    content_ += d.content;
    emit_("response.output_text.delta",
          {{"item_id", message_id_}, {"output_index", message_index_}, {"content_index", 0}, {"delta", d.content}});
  }
  for (const ToolCall& c : d.tool_calls) {
    close();
    const int index = static_cast<int>(output_.size());
    if (custom(c.name)) {
      // A custom (freeform) tool call: the item is added with its `input` present and empty (Codex parses the item
      // only with that field), the whole input is one custom_tool_call_input.delta keyed by item_id and call_id,
      // then the done events.
      const std::string input = custom_tool_input(c.arguments);
      json item = {{"type", "custom_tool_call"}, {"id", new_id("ctc_")}, {"call_id", new_id("call_")},
                   {"name", c.name}, {"input", ""}, {"status", "in_progress"}};
      emit_("response.output_item.added", {{"output_index", index}, {"item", item}});
      emit_("response.custom_tool_call_input.delta",
            {{"item_id", item["id"]}, {"output_index", index}, {"call_id", item["call_id"]}, {"delta", input}});
      emit_("response.custom_tool_call_input.done",
            {{"item_id", item["id"]}, {"output_index", index}, {"call_id", item["call_id"]}, {"input", input}});
      item["input"] = input;
      item["status"] = "completed";
      output_.push_back(item);
      emit_("response.output_item.done", {{"output_index", index}, {"item", item}});
      continue;
    }
    json item = {{"type", "function_call"}, {"id", new_id("fc_")}, {"call_id", new_id("call_")},
                 {"name", c.name}, {"arguments", c.arguments}, {"status", "completed"}};
    if (auto ns = namespaces_.find(c.name); ns != namespaces_.end()) item["namespace"] = ns->second;
    emit_("response.output_item.added", {{"output_index", index}, {"item", item}});
    output_.push_back(item);
    emit_("response.output_item.done", {{"output_index", index}, {"item", item}});
  }
}

}  // namespace ragon::serve
