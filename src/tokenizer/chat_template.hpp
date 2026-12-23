// The chat templates written out in C++: Qwen3.8's ChatML (the checkpoint's chat_template.jinja, with the two
// patches Ragon's production server applies) for text messages, tools and tool calls, and images
// (specs/DREAMFERENCE_RAGON_ENGINE_VISION.md §20.6), video not supported; and GLM-5.3-Flash's, text only.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace ragon {

struct ChatOptions {
  bool add_generation_prompt = true;
  // The last message, an assistant turn, is left open for the model to write on (render_chat): its thinking span closed,
  // its content as given (the template trims it, which would lose the space a continuation starts after), no end-of-turn
  // marker and no generation prompt.
  bool continue_final_message = false;
  std::optional<bool> enable_thinking;          // undefined = thinking on
  std::optional<std::string> reasoning_effort;  // max/xhigh/high, medium (default), low/minimal
  std::optional<bool> preserve_thinking;        // undefined = keep reasoning of earlier turns
  std::optional<bool> clear_thinking;           // GLM: true = drop the reasoning of turns before the last user turn
  // Vision on: an image part renders `<|vision_start|><|image_pad|><|vision_end|>` and its URL is appended here, in
  // the order of the placeholders in the prompt (one <|image_pad|> each, which the server expands). Null: an image
  // part renders as the text `[image]` (no vision tower).
  std::vector<std::string>* images = nullptr;
};

// Image parts recognized by both admission and the chat template.
bool is_image_part(const nlohmann::ordered_json& part);

// `messages` and `tools` are the request's JSON (chat-completions shape). Throws std::invalid_argument
// with a message for the client on malformed input.
std::string render_chat(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                        const ChatOptions& opts);

// Which template a model's prompts are rendered with, decided by the model's own config.json (its `text_config` when
// there is one): model_type "glm5_next_text" is GLM-5.3-Flash; every other model is Qwen's ChatML.
enum class ChatFormat { ChatML, Glm };
ChatFormat chat_format_of(const nlohmann::json& config);

// GLM-5.3-Flash's chat_template.jinja as transformers renders it (trim_blocks and lstrip_blocks, the environment the
// rented servers use): `[gMASK]<sop>`, a `<|system|>Reasoning Effort: Low|High|Max` line (reasoning_effort low or
// high, anything else Max), the tools block, `<|system|>`/`<|user|>`/`<|assistant|>` turns with `<think>...</think>`,
// tool calls as `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`, tool results after
// `<|observation|>` (in the calls' order when every id matches), and the generation prompt `<|assistant|><think>`.
// Where the template has no answer the engine decides: thinking off (enable_thinking false) ends the prompt with
// the template's empty span `<think></think>`; null content is empty text (the template would print "None"); string
// tool-call arguments are parsed as a JSON object; image, video and audio parts and the Responses shapes of tool
// results (lists of outputs, tool references) are refused. Throws std::invalid_argument for the client.
std::string render_glm_chat(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                            const ChatOptions& opts);

// Python's json.dumps(value, ensure_ascii=False): ", " and ": " separators, insertion order.
std::string python_json(const nlohmann::ordered_json& v);

}  // namespace ragon
