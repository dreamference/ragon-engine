// ragon-tokenize TOKENIZER_JSON [--production] < lines: reads JSON strings, one per line, and prints each one's token
// ids as a JSON array on its own line (the tokenizer test compares them with the reference tokenizer).
// --production splits with ragon-serve's default pattern (kProductionPretokenizer) instead of the checkpoint's.
#include <iostream>
#include <string>

#include <nlohmann/json.hpp>

#include "tokenizer/tokenizer.hpp"

int main(int argc, char** argv) {
  const bool production = argc == 3 && std::string(argv[2]) == "--production";
  if (argc != 2 && !production) {
    std::cerr << "usage: ragon-tokenize tokenizer.json [--production] < strings.jsonl\n";
    return 2;
  }
  try {
    ragon::Tokenizer tok(argv[1], production ? ragon::kProductionPretokenizer : "");
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      const std::string text = nlohmann::json::parse(line).get<std::string>();
      std::cout << nlohmann::json(tok.encode(text)).dump() << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
