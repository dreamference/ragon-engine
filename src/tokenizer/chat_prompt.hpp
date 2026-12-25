// A conversation as the token ids the model reads: the chat template of `format`, then the tokenizer.json with its own
// pre-tokenizer pattern. What the advisor's stage tools hand to their engine half as PromptIds (advisor/pair_run.hpp).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tokenizer/chat_template.hpp"
#include "tokenizer/tokenizer.hpp"

namespace ragon {

inline auto chat_prompts(const std::string& tokenizer_json, ChatFormat format) {
  return [tok = std::make_shared<const Tokenizer>(tokenizer_json), format](
             const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools, const std::string& effort) {
    ChatOptions o;
    o.reasoning_effort = effort;
    const auto ids = tok->encode(format == ChatFormat::Glm ? render_glm_chat(messages, tools, o) : render_chat(messages, tools, o));
    return std::vector<uint32_t>(ids.begin(), ids.end());
  };
}

}  // namespace ragon
