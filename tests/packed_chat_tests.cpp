// packed_chat_tests TOKENIZER_JSON WORK: how the packed pair reads a chat and its answer, and the pack's stop tokens.
#include "../tools/packed_chat.hpp"

int main(int argc, char** argv) try {
  using namespace ragon::advisor;
  using namespace packed;
  check(argc == 3, "usage: packed_chat_tests TOKENIZER_JSON WORK");
  const ragon::Tokenizer tokenizer(argv[1]);
  const ChatText text = chat_text(argv[1]);
  const auto prompt = tokenizer.decode(text.render(Json::parse(R"([{"role":"user","content":"Is it safe?"}])")));
  check(prompt.find("Reasoning Effort: Low") != prompt.npos && prompt.find("Is it safe?") != prompt.npos &&
            prompt.ends_with("<think>"),
        "the prompt is not the model's: " + prompt);
  auto answer = tokenizer.encode("It writes a file.</think>Yes, it is.");
  answer.push_back(tokenizer.token_id("<|im_end|>"));
  check(text.read(answer) == "Yes, it is.", "the answer is \"" + text.read(answer) + "\"");
  bool refused = false;
  try {
    text.read(tokenizer.encode("It writes"));
  } catch (const std::runtime_error&) {
    refused = true;
  }
  check(refused, "an unfinished reasoning is given as the answer");

  const fs::path pack = argv[2];
  fs::remove_all(pack);
  fs::create_directories(pack);
  using Ids = std::vector<uint32_t>;
  check(stop_set(pack.string()).empty(), "a stop token without a file");
  std::ofstream(pack / "config.json") << R"({"text_config":{"eos_token_id":7}})";
  check(stop_set(pack.string()) == Ids{7}, "config.json's stop token");
  std::ofstream(pack / "generation_config.json") << R"({"eos_token_id":[3,5]})";
  check(stop_set(pack.string()) == Ids{3, 5}, "generation_config.json comes first");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
