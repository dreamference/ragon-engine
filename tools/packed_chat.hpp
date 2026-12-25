// A chat for the packed pair, by the model's own tokenizer.json.
#pragma once
#include <algorithm>
#include <memory>

#include "advisor/packed_chain.hpp"
#include "tokenizer/chat_template.hpp"
#include "tokenizer/tokenizer.hpp"

namespace ragon::advisor::packed {
inline ChatText chat_text(const std::string& file) {
  const auto tokenizer = std::make_shared<const Tokenizer>(file);
  const int answer = tokenizer->token_id("</think>");
  check(answer >= 0, "not the model's tokenizer: " + file);
  return {[tokenizer](const nlohmann::ordered_json& messages) {
            ChatOptions options;
            options.reasoning_effort = "low";
            return tokenizer->encode(render_glm_chat(messages, {}, options));
          },
          // The prompt ends inside the reasoning, which is no part of the answer.
          [tokenizer, answer](const std::vector<int>& ids) {
            auto from = std::find(ids.begin(), ids.end(), answer);
            check(from != ids.end(), "the answer ended inside its reasoning");
            std::vector<int> kept;
            std::copy_if(++from, ids.end(), std::back_inserter(kept), [&](int id) { return !tokenizer->is_special(id); });
            return tokenizer->decode(kept);
          }};
}
}  // namespace ragon::advisor::packed
