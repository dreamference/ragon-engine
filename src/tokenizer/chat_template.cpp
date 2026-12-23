#include "tokenizer/chat_template.hpp"

#include <algorithm>
#include <stdexcept>

namespace ragon {
namespace {

using json = nlohmann::ordered_json;

std::string trim(const std::string& s) {
  const char* ws = " \t\n\r\f\v";
  size_t a = s.find_first_not_of(ws);
  if (a == std::string::npos) return {};
  size_t b = s.find_last_not_of(ws);
  return s.substr(a, b - a + 1);
}

bool starts_with(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }
bool ends_with(const std::string& s, const std::string& p) {
  return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

// The URL an image part carries: `image_url` as an object with `url` or as a string, or `image` as a string.
std::string image_url_of(const json& item) {
  if (item.contains("image_url")) {
    const json& u = item["image_url"];
    if (u.is_string()) return u.get<std::string>();
    if (u.is_object() && u.contains("url") && u["url"].is_string()) return u["url"].get<std::string>();
  }
  if (item.contains("image") && item["image"].is_string()) return item["image"].get<std::string>();
  if (item.contains("file_id")) throw std::invalid_argument("input_image with file_id is not supported: send the image as a data: URL");
  throw std::invalid_argument("an image part has no image_url");
}

// `images`: with vision (ChatOptions::images set), each image part renders production's placeholder and its URL is
// appended here, in the order the placeholders appear; without it, the part renders as the text `[image]`.
// Text a user wrote that quotes the image placeholder: the tokenizer would read it as the special token and the
// request would fail the placeholder count (400). With vision on, a zero-width space after the `|` keeps it ordinary
// text; only the placeholders this renderer writes are tokens.
std::string quoted_text(std::string text, bool vision) {
  if (!vision) return text;
  static const std::string pad = "<|image_pad|>", safe = "<|image_pad|\xE2\x80\x8B>";
  for (size_t at = text.find(pad); at != std::string::npos; at = text.find(pad, at + safe.size()))
    text.replace(at, pad.size(), safe);
  return text;
}

std::string render_content(const json& content, bool is_system, std::vector<std::string>* images = nullptr,
                           bool vision = false) {
  if (content.is_null()) return {};
  if (content.is_string()) return quoted_text(content.get<std::string>(), vision);
  if (content.is_array()) {
    std::string out;
    for (const json& item : content) {
      const std::string type = item.value("type", "");
      if (is_image_part(item)) {
        if (!vision) {
          // No vision encoder (--vision off): the image is stood in for by a placeholder, so the turn goes on. A
          // 400 here ends the turn in Codex (API §7).
          out += "[image]";
          continue;
        }
        if (is_system) throw std::invalid_argument("System message cannot contain images.");
        const std::string url = image_url_of(item);
        if (images) images->push_back(url);
        out += "<|vision_start|><|image_pad|><|vision_end|>";
        continue;
      }
      if (item.contains("video") || type == "video") {
        throw std::invalid_argument(is_system ? "System message cannot contain video."
                                              : "ragon-engine v0 does not accept video");
      }
      if (item.contains("text")) out += quoted_text(item["text"].get<std::string>(), vision);
      else throw std::invalid_argument("Unexpected item type in content.");
    }
    return out;
  }
  throw std::invalid_argument("Unexpected content type.");
}

void dump(const json& v, std::string& out) {
  switch (v.type()) {
    case json::value_t::object: {
      out += '{';
      bool first = true;
      for (auto it = v.begin(); it != v.end(); ++it) {
        if (!first) out += ", ";
        first = false;
        out += json(it.key()).dump(-1, ' ', false, json::error_handler_t::replace);
        out += ": ";
        dump(it.value(), out);
      }
      out += '}';
      break;
    }
    case json::value_t::array: {
      out += '[';
      for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += ", ";
        dump(v[i], out);
      }
      out += ']';
      break;
    }
    default:
      out += v.dump(-1, ' ', false, json::error_handler_t::replace);
  }
}

}  // namespace

bool is_image_part(const json& part) {
  if (!part.is_object()) return false;
  const auto type = part.find("type");
  return part.contains("image") || part.contains("image_url") ||
         (type != part.end() && (*type == "image" || *type == "image_url" || *type == "input_image"));
}

std::string python_json(const json& v) {
  std::string out;
  dump(v, out);
  return out;
}

std::string render_chat(const json& messages, const json& tools, const ChatOptions& opts) {
  if (!messages.is_array() || messages.empty()) throw std::invalid_argument("No messages provided.");
  const bool vision = opts.images != nullptr;
  std::string out;
  std::string reasoning;
  const bool thinking = !opts.enable_thinking.has_value() || *opts.enable_thinking;
  if (thinking) {
    // As production serves the template (Ragon's ChatTemplatePatcher): the default is medium, not the
    // checkpoint's xhigh, max and high mean xhigh, and minimal means low.
    std::string effort = opts.reasoning_effort.value_or("medium");
    if (effort == "high" || effort == "max") effort = "xhigh";
    if (effort == "minimal") effort = "low";
    if (effort == "xhigh") {
      reasoning =
          "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
          "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final "
          "answer.";
    } else if (effort == "low") {
      reasoning =
          "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
          "conclusion without unnecessary elaboration.";
    } else if (effort != "medium") {
      throw std::invalid_argument("Unexpected reasoning effort " + effort +
                                  ". Supported types are max, xhigh, high, medium (default), low and minimal.");
    }
  }
  const bool has_system = messages[0].value("role", "") == "system";
  if (tools.is_array() && !tools.empty()) {
    out += "<|im_start|>system\n";
    if (!reasoning.empty()) out += reasoning + "\n\n";
    out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (const json& t : tools) out += "\n" + python_json(t);
    out += "\n</tools>";
    out +=
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
        "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple "
        "lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow "
        "the specified format: an inner <function=...></function> block must be nested within "
        "<tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional "
        "reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If "
        "there is no function call available, answer the question like normal with your current knowledge and "
        "do not tell the user about function calls\n</IMPORTANT>";
    if (has_system) {
      const std::string content = trim(render_content(messages[0]["content"], true, nullptr, vision));
      if (!content.empty()) out += "\n\n" + content;
    }
    out += "<|im_end|>\n";
  } else if (has_system) {
    const std::string content = trim(render_content(messages[0]["content"], true, nullptr, vision));
    if (!content.empty()) {
      out += "<|im_start|>system\n" + (reasoning.empty() ? std::string() : reasoning + "\n\n") + content +
             "<|im_end|>\n";
    } else if (!reasoning.empty()) {
      out += "<|im_start|>system\n" + reasoning + "<|im_end|>\n";
    }
  } else if (!reasoning.empty()) {
    out += "<|im_start|>system\n" + reasoning + "<|im_end|>\n";
  }

  // The last user message that is not just tool responses.
  long last_query = -1;
  for (long i = static_cast<long>(messages.size()) - 1; i >= 0; --i) {
    const json& m = messages[i];
    if (m.value("role", "") == "user") {
      const std::string c = trim(render_content(m.contains("content") ? m["content"] : json(), false, nullptr, vision));
      if (!(starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>"))) {
        last_query = i;
        break;
      }
    }
  }
  if (last_query < 0) throw std::invalid_argument("No user query found in messages.");

  for (size_t i = 0; i < messages.size(); ++i) {
    const json& m = messages[i];
    const std::string role = m.value("role", "");
    // Images are collected where the content is written: every message but the first system message (written above).
    const bool written = !(role == "system" && i == 0);
    const std::string content =
        trim(render_content(m.contains("content") ? m["content"] : json(), false, written ? opts.images : nullptr, vision));
    if (role == "system") {
      // Production's second patch: a later system message becomes a reminder in the conversation.
      if (i != 0) out += "<|im_start|>user\n<system-reminder>\n" + content + "\n</system-reminder><|im_end|>\n";
    } else if (role == "user") {
      out += "<|im_start|>user\n" + content + "<|im_end|>\n";
    } else if (role == "assistant") {
      std::string rc;
      if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) rc = trim(m["reasoning_content"]);
      if (opts.continue_final_message && i + 1 == messages.size()) {
        out += "<|im_start|>assistant\n<think>\n" + rc + "\n</think>\n\n" +
               render_content(m.contains("content") ? m["content"] : json(), false, nullptr, vision);
        return out;
      }
      const bool keep = !opts.preserve_thinking.has_value() || *opts.preserve_thinking ||
                        static_cast<long>(i) > last_query;
      if (keep) out += "<|im_start|>assistant\n<think>\n" + rc + "\n</think>\n\n" + content;
      else out += "<|im_start|>assistant\n" + content;
      if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
        bool first = true;
        for (json call : m["tool_calls"]) {
          if (call.contains("function")) call = call["function"];
          const std::string name = call.value("name", "");
          if (first) out += (trim(content).empty() ? "" : "\n\n") + std::string("<tool_call>\n<function=") + name + ">\n";
          else out += "\n<tool_call>\n<function=" + name + ">\n";
          first = false;
          json args = call.contains("arguments") ? call["arguments"] : json();
          std::string raw;  // a string that is not a JSON object, rendered verbatim
          if (args.is_string()) {
            raw = args.get<std::string>();
            args = raw.empty() ? json() : json::parse(raw, nullptr, false);
          }
          if (args.is_object()) {
            for (auto it = args.begin(); it != args.end(); ++it) {
              out += "<parameter=" + it.key() + ">\n";
              out += it.value().is_string() ? it.value().get<std::string>() : python_json(it.value());
              out += "\n</parameter>\n";
            }
          } else if (!raw.empty()) {
            // The owner's decision (2026-11-01), the one place ragon-serve knowingly renders a prompt
            // production would not. The broken arguments are what the model itself emitted on an earlier
            // turn; clients replay history unchanged and Codex ends the turn on a 400, so the
            // conversation must go on. ragon-serve's own parser never emits invalid arguments, so only
            // histories from other servers reach this path. Production (SGLang's chat path,
            // parse_tool_call_arguments) answers 400 "Assistant tool call function.arguments must be
            // valid JSON." before the template, whose `items` filter could not render a string anyway.
            out += raw;
            if (raw.back() != '\n') out += '\n';
          }
          out += "</function>\n</tool_call>";
        }
      }
      out += "<|im_end|>\n";
    } else if (role == "tool") {
      if (i > 0 && messages[i - 1].value("role", "") != "tool") out += "<|im_start|>user";
      out += "\n<tool_response>\n" + content + "\n</tool_response>";
      const bool last = i + 1 == messages.size();
      if (last || messages[i + 1].value("role", "") != "tool") out += "<|im_end|>\n";
    } else {
      throw std::invalid_argument("Unexpected message role.");
    }
  }
  if (opts.add_generation_prompt) {
    out += "<|im_start|>assistant\n";
    out += (opts.enable_thinking.has_value() && !*opts.enable_thinking) ? "<think>\n\n</think>\n\n" : "<think>\n";
  }
  return out;
}

ChatFormat chat_format_of(const nlohmann::json& config) {
  const nlohmann::json& t = config.contains("text_config") ? config["text_config"] : config;
  return t.value("model_type", "") == "glm5_next_text" ? ChatFormat::Glm : ChatFormat::ChatML;
}

namespace {

// Jinja's truth value of a JSON value: null, false, 0, "" and empty containers are false.
bool truthy(const json& v) {
  switch (v.type()) {
    case json::value_t::null: return false;
    case json::value_t::boolean: return v.get<bool>();
    case json::value_t::string: return !v.get_ref<const std::string&>().empty();
    case json::value_t::array:
    case json::value_t::object: return !v.empty();
    case json::value_t::number_float: return v.get<double>() != 0.0;
    default: return v.get<long long>() != 0;
  }
}

const json& field(const json& obj, const char* key) {
  static const json null_value;
  if (!obj.is_object()) return null_value;
  auto it = obj.find(key);
  return it == obj.end() ? null_value : *it;
}

// Jinja's str() of a scalar as the template prints it (ids, names): a string as it is, anything else as JSON.
std::string str_of(const json& v) { return v.is_string() ? v.get<std::string>() : python_json(v); }

// Python's str.strip(): every character str.isspace() accepts, ASCII and Unicode (U+00A0, U+3000, ...).
bool py_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
uint32_t cp_at(const std::string& s, size_t i, size_t& n) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
  if (i + n > s.size()) return n = 1, 0xFFFD;
  uint32_t cp = n == 1 ? c : n == 2 ? c & 0x1F : n == 3 ? c & 0x0F : c & 0x07;
  for (size_t k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
  return cp;
}
std::string py_strip(const std::string& s) {
  size_t a = 0, n = 0;
  while (a < s.size() && py_space(cp_at(s, a, n))) a += n;
  size_t b = s.size();
  while (b > a) {
    size_t k = b - 1;
    while (k > a && (static_cast<unsigned char>(s[k]) & 0xC0) == 0x80) --k;
    if (!py_space(cp_at(s, k, n))) break;
    b = k;
  }
  return s.substr(a, b - a);
}

// The template's visible_text(content): a string as it is, a list's text parts and strings joined, other parts
// skipped. Null is empty text. Image, video and audio parts are refused: the advisor model is served text only.
std::string glm_text(const json& content) {
  if (content.is_null()) return {};
  if (content.is_string()) return content.get<std::string>();
  if (!content.is_array()) throw std::invalid_argument("Unexpected content type.");
  std::string out;
  for (const json& item : content) {
    if (item.is_string()) {
      out += item.get<std::string>();
    } else if (item.is_object()) {
      const std::string type = str_of(field(item, "type"));
      if (type == "text") {
        const json& t = field(item, "text");
        if (!t.is_string()) throw std::invalid_argument("a text part has no text");
        out += t.get<std::string>();
      } else if (type == "image" || type == "image_url" || type == "video" || type == "video_url" ||
                 type == "audio" || type == "audio_url" || type == "input_audio") {
        throw std::invalid_argument("this model takes text only: " + type + " parts are not accepted");
      }
    }
  }
  return out;
}

// The template's id_of(obj): tool_call_id, else id, else empty.
std::string glm_id(const json& obj) {
  if (truthy(field(obj, "tool_call_id"))) return str_of(field(obj, "tool_call_id"));
  if (truthy(field(obj, "id"))) return str_of(field(obj, "id"));
  return {};
}

// One tool message's result: `<tool_response>text</tool_response>`. The Responses shapes the template also knows
// (a list of {output} entries, tool references) are refused.
std::string glm_tool_response(const json& m) {
  const json& c = field(m, "content");
  if (c.is_array() && !c.empty() && c[0].is_object() &&
      (field(c[0], "type") == "tool_reference" || c[0].contains("output")))
    throw std::invalid_argument("tool results as lists of outputs or tool references are not accepted: send text");
  return "<tool_response>" + glm_text(c) + "</tool_response>";
}

}  // namespace

std::string render_glm_chat(const json& messages, const json& tools, const ChatOptions& opts) {
  if (!messages.is_array() || messages.empty()) throw std::invalid_argument("No messages provided.");
  const std::string effort = opts.reasoning_effort.value_or("");
  std::string out = "[gMASK]<sop><|system|>Reasoning Effort: ";
  out += effort == "low" ? "Low" : effort == "high" ? "High" : "Max";
  if (truthy(tools)) {
    if (!tools.is_array()) throw std::invalid_argument("tools must be an array");
    out += "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are "
           "provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (json tool : tools) {
      if (tool.is_object() && tool.contains("function")) tool = tool["function"];
      if (!tool.is_object()) throw std::invalid_argument("a tool must be an object");
      if (truthy(field(tool, "defer_loading"))) continue;
      // The template's tool_to_json: the keys as written (not escaped), values as json.dumps, `strict` and
      // `defer_loading` left out.
      std::string j = "{";
      bool first = true;
      for (auto it = tool.begin(); it != tool.end(); ++it) {
        if (it.key() == "defer_loading" || it.key() == "strict") continue;
        if (!first) j += ", ";
        first = false;
        j += "\"" + it.key() + "\": " + python_json(it.value());
      }
      out += j + "}\n";
    }
    out += "</tools>\n\nFor each function call, output the function name and arguments within the following XML "
           "format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
           "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>";
  }

  long last_user = -1;
  for (size_t i = 0; i < messages.size(); ++i)
    if (field(messages[i], "role") == "user") last_user = static_cast<long>(i);
  const bool clear_thinking = opts.clear_thinking.value_or(false);

  for (size_t i = 0; i < messages.size(); ++i) {
    const json& m = messages[i];
    if (!m.is_object()) throw std::invalid_argument("a message must be an object");
    const std::string role = str_of(field(m, "role"));
    if (role == "user") {
      out += "<|user|>" + glm_text(field(m, "content"));
    } else if (role == "system") {
      out += "<|system|>" + glm_text(field(m, "content"));
    } else if (role == "assistant") {
      out += "<|assistant|>";
      std::string content = glm_text(field(m, "content"));
      std::optional<std::string> reasoning;
      if (field(m, "reasoning_content").is_string()) {
        reasoning = field(m, "reasoning_content").get<std::string>();
      } else if (const size_t end = content.find("</think>"); end != std::string::npos) {
        // content.split('</think>')[0].split('<think>')[-1], then content.split('</think>')[-1]
        const std::string head = content.substr(0, end);
        const size_t open = head.rfind("<think>");
        reasoning = open == std::string::npos ? head : head.substr(open + 7);
        content = content.substr(content.rfind("</think>") + 8);
      }
      if ((!clear_thinking || static_cast<long>(i) > last_user) && reasoning) out += "<think>" + *reasoning + "</think>";
      else out += "<think></think>";
      out += py_strip(content);
      const json& calls = field(m, "tool_calls");
      if (truthy(calls)) {
        if (!calls.is_array()) throw std::invalid_argument("tool_calls must be an array");
        for (const json& outer : calls) {
          const json& call = truthy(field(outer, "function")) ? field(outer, "function") : outer;
          const json& name = field(call, "name");
          if (!name.is_string()) throw std::invalid_argument("a tool call has no name");
          json args = field(call, "arguments");
          // The template iterates a mapping; clients send the OpenAI shape, a JSON string, which is parsed here.
          if (args.is_string()) args = json::parse(args.get<std::string>(), nullptr, false);
          if (!args.is_object())
            throw std::invalid_argument("Assistant tool call function.arguments must be a JSON object.");
          out += "<tool_call>" + name.get<std::string>();
          for (auto it = args.begin(); it != args.end(); ++it)
            out += "<arg_key>" + it.key() + "</arg_key><arg_value>" +
                   (it.value().is_string() ? it.value().get<std::string>() : python_json(it.value())) + "</arg_value>";
          out += "</tool_call>";
        }
      }
    } else if (role == "tool") {
      if (i > 0 && field(messages[i - 1], "role") == "tool") continue;  // written with its block
      // A block of consecutive tool messages follows one `<|observation|>`. When the assistant turn before it called
      // tools and every result names a distinct call by id (every call id present and distinct too), the results
      // are written in the calls' order; otherwise in the messages' order.
      out += "<|observation|>";
      size_t end = i;
      while (end + 1 < messages.size() && field(messages[end + 1], "role") == "tool") ++end;
      for (size_t k = i; k <= end; ++k) glm_tool_response(messages[k]);  // refuse unsupported shapes in any order
      const json* calls = nullptr;
      if (i > 0 && field(messages[i - 1], "role") == "assistant" && truthy(field(messages[i - 1], "tool_calls")))
        calls = &messages[i - 1]["tool_calls"];
      bool sorted = calls != nullptr && calls->is_array();
      std::vector<std::string> call_ids;
      if (sorted)
        for (const json& c : *calls) call_ids.push_back(glm_id(c));
      for (size_t k = i; sorted && k <= end; ++k) {
        const std::string id = glm_id(messages[k]);
        size_t same = 0;
        for (size_t q = i; q <= end; ++q) same += glm_id(messages[q]) == id;
        if (id.empty() || same > 1 || std::find(call_ids.begin(), call_ids.end(), id) == call_ids.end()) sorted = false;
      }
      for (size_t a = 0; sorted && a < call_ids.size(); ++a) {
        if (call_ids[a].empty()) sorted = false;
        for (size_t b = a + 1; b < call_ids.size(); ++b)
          if (call_ids[b] == call_ids[a]) sorted = false;
      }
      if (sorted) {
        for (const std::string& id : call_ids)
          for (size_t k = i; k <= end; ++k)
            if (glm_id(messages[k]) == id) out += glm_tool_response(messages[k]);
      } else {
        for (size_t k = i; k <= end; ++k) out += glm_tool_response(messages[k]);
      }
    }
    // Other roles are not rendered, as in the template.
  }
  if (opts.add_generation_prompt) {
    out += "<|assistant|><think>";
    if (opts.enable_thinking.has_value() && !*opts.enable_thinking) out += "</think>";
  }
  return out;
}

}  // namespace ragon
