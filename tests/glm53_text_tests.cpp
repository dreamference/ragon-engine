// GLM-5.3-Flash's text side without weights: the chat template and the tokenizer against the reference
// implementations' own output (tests/glm53/text, written by tests/glm53/text_refs.py from jinja2 and the Hugging Face
// tokenizers library). One line per case, `ok` or `FAIL` with the first difference.
//
//   ragon-glm53-text-tests template GLM53_DIR                    renderings byte for byte, refusals, template choice
//   ragon-glm53-text-tests tokenizer GLM53_DIR [TOKENIZER_JSON]  ids of texts and of the rendered chats, detokenizing
//   ragon-glm53-text-tests render TOKENIZER_JSON < cases.jsonl   prints {"text", "ids"} per {"messages", "tools",
//                                                                "kwargs"} line (cross-checks with other prompt sets)
// The tokenizer is the checkpoint's tokenizer.json (sha256 in tests/glm53/PROVENANCE.md): the argument, else the first
// Hugging Face cache snapshot of nvidia/GLM-5.3-Flash-NVFP4; without one the tokenizer mode exits 77 (skipped).
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tokenizer/chat_template.hpp"
#include "tokenizer/tokenizer.hpp"

namespace {

using json = nlohmann::ordered_json;
int failures = 0;

void report(const std::string& name, bool ok, const std::string& detail = "") {
  std::printf("%-44s %s%s%s\n", name.c_str(), ok ? "ok" : "FAIL", detail.empty() ? "" : "  ", detail.c_str());
  if (!ok) ++failures;
}

std::vector<json> read_jsonl(const std::filesystem::path& p) {
  std::ifstream f(p);
  if (!f) throw std::runtime_error("cannot read " + p.string());
  std::vector<json> out;
  for (std::string line; std::getline(f, line);)
    if (!line.empty()) out.push_back(json::parse(line));
  return out;
}

ragon::ChatOptions options(const json& kw) {
  ragon::ChatOptions o;
  if (kw.contains("add_generation_prompt")) o.add_generation_prompt = kw["add_generation_prompt"].get<bool>();
  if (kw.contains("enable_thinking")) o.enable_thinking = kw["enable_thinking"].get<bool>();
  if (kw.contains("clear_thinking")) o.clear_thinking = kw["clear_thinking"].get<bool>();
  if (kw.contains("reasoning_effort")) o.reasoning_effort = kw["reasoning_effort"].get<std::string>();
  return o;
}

std::string render(const json& c) {
  return ragon::render_glm_chat(c["messages"], c.contains("tools") ? c["tools"] : json(), options(c.value("kwargs", json::object())));
}

std::string first_diff(const std::string& got, const std::string& want) {
  size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
  const size_t from = i > 20 ? i - 20 : 0;
  return "byte " + std::to_string(i) + ": got " + json(got.substr(from, 60)).dump(-1, ' ', false, json::error_handler_t::replace) +
         " want " + json(want.substr(from, 60)).dump(-1, ' ', false, json::error_handler_t::replace);
}

std::string ids_diff(const std::vector<int>& got, const std::vector<int>& want) {
  size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
  return "token " + std::to_string(i) + " of " + std::to_string(want.size()) + " (got " + std::to_string(got.size()) + ")";
}

int run_template(const std::filesystem::path& dir) {
  for (const json& c : read_jsonl(dir / "text/chat.jsonl")) {
    const std::string name = c["name"];
    if (c.contains("error")) {
      std::string what;
      try {
        render(c);
      } catch (const std::invalid_argument& e) {
        what = e.what();
      }
      report("refuse " + name, what.find(c["error"].get<std::string>()) != std::string::npos, what);
      continue;
    }
    const std::string got = render(c), want = c["expected"];
    report("render " + name, got == want, got == want ? "" : first_diff(got, want));
  }
  // The template is chosen by the model's config.json: this checkpoint's (a copy in tests/glm53) is GLM; a model
  // without GLM's text model_type keeps ChatML.
  std::ifstream f(dir / "config.json");
  report("choose GLM for this checkpoint's config.json", ragon::chat_format_of(nlohmann::json::parse(f)) == ragon::ChatFormat::Glm);
  report("choose ChatML for another model", ragon::chat_format_of(nlohmann::json::parse(R"({"model_type": "qwen3_5"})")) ==
                                                ragon::ChatFormat::ChatML);
  return failures ? 1 : 0;
}

std::string find_tokenizer() {
  const char* home = std::getenv("HOME");
  const std::filesystem::path snaps = std::filesystem::path(home ? home : "") /
                                      ".cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-NVFP4/snapshots";
  std::string out;
  std::error_code ec;
  for (const auto& d : std::filesystem::directory_iterator(snaps, ec)) {
    const std::string f = (d.path() / "tokenizer.json").string();
    if (std::filesystem::exists(f, ec) && (out.empty() || f < out)) out = f;
  }
  return out;
}

int run_tokenizer(const std::filesystem::path& dir, std::string path) {
  if (path.empty()) path = find_tokenizer();
  if (path.empty()) {
    std::printf("SKIP: no GLM-5.3-Flash tokenizer.json (pass it, or fetch the checkpoint's tokenizer files)\n");
    return 77;
  }
  const ragon::Tokenizer tok(path);
  int n = 0;
  for (const json& c : read_jsonl(dir / "text/tokens.jsonl")) {
    const std::vector<int> got = tok.encode(c["text"].get<std::string>()), want = c["ids"];
    report("encode text " + std::to_string(n++), got == want, got == want ? "" : ids_diff(got, want) + " " + c["text"].dump());
  }
  // The whole prompt: the rendering, tokenized, against the reference tokenizer's ids of the template's rendering.
  for (const json& c : read_jsonl(dir / "text/chat.jsonl")) {
    if (c.contains("error")) continue;
    const std::vector<int> got = tok.encode(render(c)), want = c["ids"];
    report("prompt ids " + c["name"].get<std::string>(), got == want, got == want ? "" : ids_diff(got, want));
  }
  // Detokenizing as the rented API shows text: its servers decode with special tokens skipped, so the three EOS ids
  // (special) never appear and the thinking tags (not special) come back as text, which the reasoning parser then
  // splits off. token_bytes keeps every token's text (logprobs show it); is_special says which ones a reply drops.
  for (const json& c : read_jsonl(dir / "text/decode.jsonl")) {
    const std::vector<int> ids = c["ids"];
    std::string text, shown;
    for (int id : ids) {
      text += tok.token_bytes(id);
      if (!tok.is_special(id)) shown += tok.token_bytes(id);
    }
    const bool ok = text == c["text"].get<std::string>() && shown == c["skip_special"].get<std::string>();
    report("decode " + c["ids"].dump(), ok, ok ? "" : first_diff(text, c["text"]) + " / " + first_diff(shown, c["skip_special"]));
    if (c.contains("eos"))
      for (int id : c["eos"].get<std::vector<int>>()) report("EOS id " + std::to_string(id) + " is special", tok.is_special(id));
  }
  // Invalid UTF-8 never reaches the reference (it takes Unicode strings): without a normalizer the bytes go to the
  // byte-level BPE as they are, so they come back unchanged and nothing throws.
  for (const std::string bad : {std::string("ab\xff\xfe" "cd"), std::string("caf\xc3"), std::string("\xe6\x97 [gMASK]\x80x")}) {
    std::string back;
    try {
      back = tok.decode(tok.encode(bad));
    } catch (const std::exception& e) {
      back = e.what();
    }
    report("invalid UTF-8 round trip " + std::to_string(bad.size()) + " bytes", back == bad);
  }
  return failures ? 1 : 0;
}

int run_render(const std::string& path) {
  const ragon::Tokenizer tok(path);
  for (std::string line; std::getline(std::cin, line);) {
    if (line.empty()) continue;
    const json c = json::parse(line);
    try {
      const std::string text = render(c);
      std::cout << json{{"text", text}, {"ids", tok.encode(text)}}.dump() << "\n";
    } catch (const std::exception& e) {
      std::cout << json{{"error", e.what()}}.dump() << "\n";
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  try {
    if (mode == "template" && argc == 3) return run_template(argv[2]);
    if (mode == "tokenizer" && (argc == 3 || argc == 4)) return run_tokenizer(argv[2], argc == 4 ? argv[3] : "");
    if (mode == "render" && argc == 3) return run_render(argv[2]);
  } catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
  }
  std::fprintf(stderr, "usage: ragon-glm53-text-tests template|tokenizer GLM53_DIR [TOKENIZER_JSON] | render TOKENIZER_JSON\n");
  return 2;
}
