// GLM-5.3-Flash split over two stage processes joined by the stage link, greedy text (advisor milestone 1).
//
//   ragon-glm53-pair --ckpt DIR --stage 1 --layers K+1-L --listen [ADDR:]PORT --link-key FILE --link-peers FILE
//   ragon-glm53-pair --ckpt DIR --stage 0 --layers 0-K --peer HOST:PORT --link-key FILE --link-peers FILE INPUT
//   ragon-glm53-pair --ckpt DIR --stage 0 --layers 0-L INPUT          (one process with every layer: the comparison)
//
// INPUT is either --tokens IDS[;IDS...] --max-new N (comma-separated prompt ids; prompts t0, t1, ...) or
// --prompts prompts.jsonl --tokenizer tokenizer.json [--efforts low,high] [--only ID,...] [--max-new N]: each
// prompt's messages and tools rendered with GLM's chat template at each reasoning effort and tokenized
// (tests/tools/glm53_ref/build_prompts.py's way; its ids_sha256 is checked). --max-new defaults to the rented
// reference's max_tokens: 2,048 at low, 4,096 at high.
// Stage 0 prints one JSON line per answer to --out (default stdout) in the shape tests/tools/glm53_ref/compare.py
// reads, {"prompt_id", "effort", "ids"} (the stop token included), with the pick's gap and logit digest per token,
// "end" ("stop" or "max_new") and timings. A failed answer (the link lost, stage 1's ERROR) goes to stderr as a
// JSON line with "error" instead and the run goes on with the next prompt once the link is back (at most --up-wait
// seconds, default 900: stage 1 reloads its weights after a restart); the exit code is then 3. Answers already in
// --out are skipped and new ones appended, so a run resumes; --max-seconds S starts no answer after S seconds (exit
// code 4 while answers are left): runs in blocks that fit a GPU hold.
// Options: --max-chunk N (prefill rows per run, default 512), --max-context N (default 65,536: the longest reference
// prompt, 31,331 tokens, and a high-effort answer of 4,096).
//   ragon-glm53-pair --check-render --prompts FILE --tokenizer FILE [--efforts E]   checks the renders only (no model)
#include <openssl/evp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "advisor/glm53_stage.hpp"
#include "advisor/pair.hpp"
#include "link/link.hpp"
#include "link/secure.hpp"
#include "tokenizer/chat_template.hpp"
#include "tokenizer/tokenizer.hpp"

namespace {

using ragon::advisor::Answer;
using ragon::advisor::Driver;
using ragon::advisor::GenerateConfig;
using ragon::advisor::Glm53StageModel;
using ragon::advisor::StageServer;
namespace link = ragon::link;

[[noreturn]] void usage() {
  std::fprintf(stderr,
               "usage: ragon-glm53-pair --ckpt DIR --stage 1 --layers A-B --listen [ADDR:]PORT --link-key F --link-peers F\n"
               "       ragon-glm53-pair --ckpt DIR --stage 0 --layers 0-K [--peer HOST:PORT --link-key F --link-peers F]\n"
               "         (--tokens IDS[;IDS...] --max-new N | --prompts FILE --tokenizer FILE [--efforts low,high]\n"
               "          [--only ID,...] [--max-new N]) [--out FILE] [--max-chunk N] [--max-context N] [--up-wait S]\n"
               "         [--max-seconds S]\n"
               "       ragon-glm53-pair --check-render --prompts FILE --tokenizer FILE [--efforts low,high]\n");
  std::exit(64);
}

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, sep);) {
    if (!t.empty()) out.push_back(t);
  }
  return out;
}

void host_port(const std::string& s, std::string* host, uint16_t* port) {
  const size_t colon = s.rfind(':');
  *host = colon == std::string::npos ? "" : s.substr(0, colon);
  *port = uint16_t(std::stoi(colon == std::string::npos ? s : s.substr(colon + 1)));
}

std::string hex64(uint64_t v) {
  char b[17];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
  return b;
}

std::string sha256_hex(const std::string& s) {
  unsigned char md[32];
  unsigned int n = 0;
  EVP_Digest(s.data(), s.size(), md, &n, EVP_sha256(), nullptr);
  std::string out;
  for (unsigned i = 0; i < n; ++i) {
    char b[3];
    std::snprintf(b, sizeof b, "%02x", md[i]);
    out += b;
  }
  return out;
}

// The layer range "A-B", inclusive.
void layer_range(const std::string& s, int* a, int* b) {
  const size_t dash = s.find('-');
  if (dash == std::string::npos) throw std::invalid_argument("--layers A-B");
  *a = std::stoi(s.substr(0, dash));
  *b = std::stoi(s.substr(dash + 1));
}

// The stop set: generation_config.json's eos_token_id (GLM-5.3-Flash: 154820, 154827, 154829), else config.json's.
std::vector<uint32_t> stop_set(const std::string& dir) {
  for (const char* f : {"/generation_config.json", "/config.json"}) {
    std::ifstream in(dir + f);
    if (!in) continue;
    const nlohmann::json j = nlohmann::json::parse(in);
    const nlohmann::json* e = j.contains("eos_token_id") ? &j["eos_token_id"] : nullptr;
    if (!e && j.contains("text_config") && j["text_config"].contains("eos_token_id")) e = &j["text_config"]["eos_token_id"];
    if (!e || e->is_null()) continue;
    std::vector<uint32_t> out;
    if (e->is_array()) {
      for (const auto& v : *e) out.push_back(v.get<uint32_t>());
    } else {
      out.push_back(e->get<uint32_t>());
    }
    return out;
  }
  return {};
}

link::LinkConfig link_config(const std::map<std::string, std::string>& a, const Glm53StageModel& st, int cut,
                             uint32_t stage) {
  if (!a.count("--link-key") || !a.count("--link-peers")) usage();
  link::LinkConfig c;
  c.key = link::load_own_key(a.at("--link-key"));
  c.pinned = link::load_pinned_keys(a.at("--link-peers"));
  c.me.build = "ragon-glm53-pair-1";
  // Both stages must hold the same checkpoint split at the same layer: HELLO refuses anything else.
  const std::string config = read_file(a.at("--ckpt") + "/config.json");
  c.me.manifest = "glm53 config " + hex64(ragon::advisor::fnv1a(config.data(), config.size())) + " cut " +
                  std::to_string(cut) + " of " + std::to_string(st.layers());
  c.me.row_bytes = st.row_bytes();
  c.me.stage = stage;
  c.me.stages = 2;
  return c;
}

struct Job {
  std::string id, effort;
  std::vector<uint32_t> tokens;
  uint32_t max_new = 0;
  std::string render_check;  // "" (no reference hash), "ok" or "mismatch"
};

std::vector<Job> jobs_from(const std::map<std::string, std::string>& a) {
  std::vector<Job> jobs;
  const uint32_t max_new = a.count("--max-new") ? uint32_t(std::stoul(a.at("--max-new"))) : 0;
  if (a.count("--tokens")) {
    if (!max_new) usage();
    int k = 0;
    for (const std::string& p : split(a.at("--tokens"), ';')) {
      Job j{"t" + std::to_string(k++), "", {}, max_new, ""};
      for (const std::string& t : split(p, ',')) j.tokens.push_back(uint32_t(std::stoul(t)));
      jobs.push_back(std::move(j));
    }
    return jobs;
  }
  if (!a.count("--prompts") || !a.count("--tokenizer")) usage();
  const ragon::Tokenizer tok(a.at("--tokenizer"));  // tokenizer.json's own pattern (GLM's), never production's Qwen one
  const std::vector<std::string> efforts = split(a.count("--efforts") ? a.at("--efforts") : "low,high", ',');
  const std::vector<std::string> only = a.count("--only") ? split(a.at("--only"), ',') : std::vector<std::string>{};
  std::ifstream in(a.at("--prompts"));
  if (!in) throw std::runtime_error("cannot read " + a.at("--prompts"));
  for (std::string line; std::getline(in, line);) {
    if (line.empty()) continue;
    const auto p = nlohmann::ordered_json::parse(line);
    const std::string id = p.at("id").get<std::string>();
    if (!only.empty() && std::find(only.begin(), only.end(), id) == only.end()) continue;
    for (const std::string& eff : efforts) {
      ragon::ChatOptions o;
      o.reasoning_effort = eff;
      const std::string text = ragon::render_glm_chat(p.at("messages"), p.value("tools", nlohmann::ordered_json()), o);
      Job j{id, eff, {}, max_new ? max_new : (eff == "low" ? 2048u : 4096u), ""};
      std::string dumped = "[";  // Python's json.dumps(ids), whose sha256 build_prompts.py stored
      for (int t : tok.encode(text)) {
        if (j.tokens.size()) dumped += ", ";
        dumped += std::to_string(t);
        j.tokens.push_back(uint32_t(t));
      }
      dumped += "]";
      if (p.contains("render") && p["render"].contains(eff)) {
        j.render_check = sha256_hex(dumped) == p["render"][eff].value("ids_sha256", "") ? "ok" : "mismatch";
      }
      jobs.push_back(std::move(j));
    }
  }
  return jobs;
}

// --check-render: the prompts rendered and tokenized against build_prompts.py's hashes, without the model.
int check_render(const std::map<std::string, std::string>& a) {
  int bad = 0, n = 0;
  for (const Job& j : jobs_from(a)) {
    ++n;
    bad += j.render_check != "ok";
    std::printf("%s %s %s: %zu tokens\n", j.render_check.empty() ? "no-hash" : j.render_check.c_str(), j.id.c_str(),
                j.effort.c_str(), j.tokens.size());
  }
  std::printf("%d of %d renders equal the reference's token ids\n", n - bad, n);
  return bad ? 1 : 0;
}

int serve(const std::map<std::string, std::string>& a, Glm53StageModel& st, int first) {
  if (!a.count("--listen") || st.has_embed() || !st.has_head()) usage();
  link::LinkConfig c = link_config(a, st, first, 1);
  c.listen = true;
  host_port(a.at("--listen"), &c.host, &c.port);
  link::Link l(c);
  std::fprintf(stderr, "stage 1 listening on port %u\n", unsigned(l.port()));
  StageServer server(st, l);
  server.run();
  return 0;
}

int drive(const std::map<std::string, std::string>& a, Glm53StageModel& st, int last) {
  const std::vector<Job> jobs = jobs_from(a);
  std::unique_ptr<link::Link> l;
  if (!st.has_head()) {
    if (!a.count("--peer")) usage();
    link::LinkConfig c = link_config(a, st, last + 1, 0);
    host_port(a.at("--peer"), &c.host, &c.port);
    l = std::make_unique<link::Link>(c);
  }
  const auto up_wait = std::chrono::seconds(a.count("--up-wait") ? std::stoi(a.at("--up-wait")) : 900);
  // Answers already in --out are kept and skipped: a run stopped by --max-seconds or a failure resumes.
  std::set<std::pair<std::string, std::string>> done;
  if (a.count("--out")) {
    std::ifstream prev(a.at("--out"));
    for (std::string line; std::getline(prev, line);) {
      if (line.empty()) continue;
      const auto o = nlohmann::json::parse(line);
      done.insert({o.at("prompt_id").get<std::string>(), o.at("effort").get<std::string>()});
    }
  }
  FILE* out = a.count("--out") ? std::fopen(a.at("--out").c_str(), "a") : stdout;
  if (!out) throw std::runtime_error("cannot write " + a.at("--out"));
  const auto start = std::chrono::steady_clock::now();
  const double max_seconds = a.count("--max-seconds") ? std::stod(a.at("--max-seconds")) : 0;
  Driver d(st, l.get());
  GenerateConfig g;
  g.stop = stop_set(a.at("--ckpt"));
  std::fprintf(stderr, "stop set:");
  for (uint32_t s : g.stop) std::fprintf(stderr, " %u", s);
  std::fprintf(stderr, "%s\n", g.stop.empty() ? " none (every answer runs to --max-new)" : "");
  int failed = 0;
  int left = 0;
  for (const Job& j : jobs) {
    if (done.count({j.id, j.effort})) continue;
    if (max_seconds > 0 &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > max_seconds) {
      ++left;
      continue;
    }
    if (l && !l->wait_up(up_wait)) std::fprintf(stderr, "the link is still down after %llds\n", (long long)up_wait.count());
    g.max_new = j.max_new;
    const Answer r = d.generate(j.tokens, g);
    nlohmann::ordered_json o;
    o["prompt_id"] = j.id;
    o["effort"] = j.effort;
    if (!j.render_check.empty()) o["render"] = j.render_check;
    o["n_prompt"] = j.tokens.size();
    if (r.end == Answer::End::kFailed) {
      o["error"] = link::code_name(r.code);
      o["why"] = r.why;
      o["generated"] = r.tokens.size();
      std::fprintf(stderr, "%s\n", o.dump().c_str());
      ++failed;
      continue;
    }
    o["ids"] = r.tokens;
    o["end"] = r.end == Answer::End::kStop ? "stop" : "max_new";
    auto& gaps = o["gaps"] = nlohmann::ordered_json::array();
    auto& digests = o["digests"] = nlohmann::ordered_json::array();
    for (const auto& p : r.picks) {
      gaps.push_back(p.gap);
      digests.push_back(hex64(p.digest));
    }
    o["prefill_ms"] = r.prefill_ms;
    o["decode_ms"] = r.decode_ms;
    std::fprintf(out, "%s\n", o.dump().c_str());
    std::fflush(out);
    std::fprintf(stderr, "%s %s: %zu prompt tokens, %zu generated (%s), prefill %.0f ms, decode %.1f tok/s\n",
                 j.id.c_str(), j.effort.c_str(), j.tokens.size(), r.tokens.size(), o["end"].get<std::string>().c_str(),
                 r.prefill_ms, r.tokens.size() > 1 ? (r.tokens.size() - 1) * 1000.0 / r.decode_ms : 0.0);
  }
  if (out != stdout) std::fclose(out);
  if (left) std::fprintf(stderr, "--max-seconds reached: %d answers left for the next run\n", left);
  return failed ? 3 : left ? 4 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k.rfind("--", 0) != 0) usage();
    const bool value = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
    a[k] = value ? argv[++i] : "";
  }
  try {
    if (a.count("--check-render")) return check_render(a);
    if (!a.count("--ckpt") || !a.count("--stage") || !a.count("--layers")) usage();
    int first = 0, last = 0;
    layer_range(a.at("--layers"), &first, &last);
    const int stage = std::stoi(a.at("--stage"));
    if ((stage == 0) != (first == 0)) throw std::invalid_argument("stage 0 starts at layer 0, stage 1 after it");
    const auto t0 = std::chrono::steady_clock::now();
    Glm53StageModel st(a.at("--ckpt"), first, last,
                       a.count("--max-chunk") ? std::stoi(a.at("--max-chunk")) : 512,
                       a.count("--max-context") ? std::stoi(a.at("--max-context")) : 65536);
    std::fprintf(stderr, "stage %d: layers %d-%d of %d%s%s loaded in %.1f s, %.2f GB per conversation\n", stage, first,
                 last, st.layers(), st.has_embed() ? ", embedding" : "", st.has_head() ? ", head" : "",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                 st.session_bytes() / 1e9);
    return stage == 0 ? drive(a, st, last) : serve(a, st, first);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ragon-glm53-pair: %s\n", e.what());
    return 2;
  }
}
