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
// seconds, default 900: stage 1 reloads its weights after a restart); the exit code is then 3. Every line carries
// the run identity (advisor/pair_run.hpp: this binary's sha256, the checkpoint, the cut, the stop set, the chunk)
// with the prompt ids' sha256 and max_new; answers already in --out are skipped and new ones appended, so a run
// resumes, but only into an --out of the same identity: any other (a rebuilt binary, another cut, checkpoint or
// --max-new, a file from before the record) is refused before the model loads, exit code 5. So is a prompt whose
// render differs from the reference's ids_sha256. An --out that cannot be read is refused then too, exit code 2: its
// answers may be another run's. --max-seconds S starts no answer after S seconds (exit code 4
// while answers are left): runs in blocks that fit a GPU hold. Both stages must run the same binary on the same
// checkpoint at the same cut: HELLO refuses anything else.
// A stage refuses to load, and exits while running, with code 75 when its box's memory is short: what it plans to
// hold must leave 10 GiB available, and it goes at once below 8 GiB (advisor/memory_guard.hpp).
// On Windows the plan must fit the adapter's dedicated memory with 12 GiB left, and host memory and system commit each
// keep 10 GiB. --preflight-only (with --stage-cuts) stops after that check, before any weight loads: exit code 0 when
// the stage may load here, 75 with the reason when not. Run each stage's command with it on its box before the first loads.
// --force FILE (with --prompts) is the forced-prefix probe of rung f's f5: each line {"prompt_id", "effort",
// "prefix": [ids]} runs that job with the prefix fed as decode steps in place of the picks (advisor/pair.hpp's
// GenerateConfig::forced) and one free step after it (an empty prefix: the one free step); --max-new is ignored. Its lines add "forced" (the prefix length)
// and "picks" (the pick at every position; the last is the engine's choice after the prefix), and its run identity
// adds the force file's sha256, so a probe never resumes into a rung f answer file or one of another prefix list.
// Shared stages can pass --stage-manifest FILE when ModelStore keeps the pack manifest outside --ckpt.
// Its file list and hashes identify the full checkpoint while each stage needs only its assigned shards.
// Options: --max-chunk N (prefill rows per run, default 512), --max-context N (default 65,536: the longest reference
// prompt, 31,331 tokens, and a high-effort answer of 4,096).
// --reuse-mb N (both stages; default 0 = off): context reuse (advisor/reuse.hpp) in a store of N MiB taken at load and
// counted in the stage's memory plan; a prompt resumes from the longest prefix both stages hold, on a grid of
// PrefixReuse::kStride tokens. The link manifest names it and the chunk, so a pair whose stages differ in either does
// not connect. With it (only), each answer line adds "reused" (the prompt positions not computed) and the run identity
// names the budget, so the answers of an arm with reuse never resume a file of an arm without it.
// --weights bf16|w8 (both stages; default bf16): how a stage holds the checkpoint's BF16 matrices, as stored or at 8
// bits a weight (core/glm53/w8.cuh). w8 pays off for long answers after short prompts and takes 2.6 to 3 GiB less
// memory a box, but reads long prompts slower (docs/glm53-advisor-seq.md section 6). The answers differ, so the link
// manifest and the run identity name it: a pair whose stages differ does not connect, and neither arm resumes the
// other's --out.
//   ragon-glm53-pair --check-render --prompts FILE --tokenizer FILE [--efforts E]   checks the renders only (no model)
#include <algorithm>
#include <chrono>
#include <charconv>
#include <cstdlib>
#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#include <cstdio>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "advisor/glm53_stage.hpp"
#include "advisor/memory_guard.hpp"
#include "advisor/pair.hpp"
#include "advisor/pair_run.hpp"
#include "advisor/reuse.hpp"
#include "link/link.hpp"
#include "link/secure.hpp"
#include "tokenizer/chat_template.hpp"
#include "tokenizer/tokenizer.hpp"

namespace {

using ragon::advisor::Answer;
using ragon::advisor::Driver;
using ragon::advisor::GenerateConfig;
using ragon::advisor::Glm53StageModel;
using ragon::advisor::PairJob;
using ragon::advisor::StageServer;
namespace link = ragon::link;

void print_usage(std::FILE* to) {
  std::fprintf(to,
               "usage: ragon-glm53-pair --ckpt DIR --stage 1 --layers A-B --listen [ADDR:]PORT --link-key F --link-peers F\n"
               "       ragon-glm53-pair --ckpt DIR --stage 0 --layers 0-K [--peer HOST:PORT --link-key F --link-peers F]\n"
               "         (--tokens IDS[;IDS...] --max-new N | --prompts FILE --tokenizer FILE [--efforts low,high]\n"
               "          [--only ID,...] [--max-new N]) [--out FILE] [--max-chunk N] [--max-context N] [--up-wait S]\n"
               "         [--max-seconds S] [--force FILE] [--reuse-mb N] [--weights bf16|w8] [--conversations N]\n"
               "         (stage 1 too: [--reuse-mb N] [--weights bf16|w8], the same on both)\n"
               "         [--stage-cuts N[,N...] [--preflight-only]]\n"
               "       both stages: [--draft K] (speculation: K drafted tokens a step from the draft layer; 0 = off;\n"
               "         not with --reuse-mb or --stage-cuts)\n"
               "       ragon-glm53-pair --check-render --prompts FILE --tokenizer FILE [--efforts low,high]\n"
               "--conversations: questions answered at the same time, 1 (default) to %zu, by turns: every answer is\n"
               "  the one it is alone. Not with --stage-cuts.\n"
               "--weights: how both stages hold the checkpoint's BF16 matrices, bf16 as stored or w8 at 8 bits a weight;\n"
               "  default %s. w8 pays off for long answers after short prompts and takes 2.6 to 3 GiB less memory a box,\n"
               "  but reads long prompts slower.\n",
               StageServer::kMaxSessions, ragon::glm53_weight_format_name(ragon::kGlm53DefaultWeights));
}

[[noreturn]] void usage() {
  print_usage(stderr);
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

// The decoder layers in the checkpoint's config.json (text_config's when it has one).
int config_layers(const std::string& dir) {
  const nlohmann::json c = nlohmann::json::parse(read_file(dir + "/config.json"));
  return (c.contains("text_config") ? c["text_config"] : c).at("num_hidden_layers").get<int>();
}

// --reuse-mb in bytes, 0 without it (throws on anything but a whole number of MiB that fits).
size_t reuse_bytes(const std::map<std::string, std::string>& a) {
  return a.count("--reuse-mb") ? ragon::advisor::reuse_budget_bytes(a.at("--reuse-mb")) : 0;
}

// --weights, or the default without it. The one place it is read, on either stage.
ragon::Glm53WeightFormat weight_format(const std::map<std::string, std::string>& a) {
  return a.count("--weights") ? ragon::glm53_weight_format(a.at("--weights")) : ragon::kGlm53DefaultWeights;
}

// The stage's reuse store, or none without --reuse-mb.
std::unique_ptr<ragon::advisor::PrefixReuse> reuse_for(const std::map<std::string, std::string>& a,
                                                       Glm53StageModel& st) {
  const size_t bytes = reuse_bytes(a);
  if (bytes == 0) return nullptr;
  auto r = std::make_unique<ragon::advisor::PrefixReuse>(st, bytes);
  std::fprintf(stderr, "context reuse: %zu MiB, a state every %u tokens (%.1f MB each, %zu bytes a position)\n",
               bytes >> 20, r->stride(), st.reuse_state_bytes() / 1e6, st.reuse_kv_bytes());
  return r;
}

// The driver records the running image and peers compare the same digest at HELLO.
std::filesystem::path image_path() {
#ifdef _WIN32
  std::vector<wchar_t> path(32768);
  DWORD n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
  if (!n || n >= path.size()) throw std::runtime_error("cannot locate the engine image");
  return std::wstring(path.data(), n);
#elif defined(__APPLE__)
  uint32_t n = 0;
  _NSGetExecutablePath(nullptr, &n);
  std::vector<char> path(n);
  if (_NSGetExecutablePath(path.data(), &n) != 0) throw std::runtime_error("cannot locate the engine image");
  return path.data();
#else
  return "/proc/self/exe";
#endif
}

std::vector<int> stage_cuts(const std::string& value) {
  std::vector<int> cuts;
  size_t at = 0;
  for (;;) {
    size_t comma = value.find(',', at);
    const char* end = value.data() + (comma == std::string::npos ? value.size() : comma);
    int cut = 0;
    auto parsed = std::from_chars(value.data() + at, end, cut);
    if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::invalid_argument("invalid stage cuts");
    cuts.push_back(cut);
    if (comma == std::string::npos) return cuts;
    at = comma + 1;
  }
}

// The settings both stages must share; `cut` is stage 1's first layer.
ragon::advisor::PairSettings pair_settings(const std::map<std::string, std::string>& a, int cut, int max_chunk,
                                           const nlohmann::ordered_json& checkpoint) {
  ragon::advisor::PairSettings s;
  s.ckpt = checkpoint;
  s.cut = cut;
  s.layers = config_layers(a.at("--ckpt"));
  if (a.count("--stage-cuts")) s.stage_cuts = stage_cuts(a.at("--stage-cuts"));
  s.weights = weight_format(a);
  s.chunk = uint32_t(max_chunk);
  s.reuse_bytes = reuse_bytes(a);
  return s;
}

link::LinkConfig link_config(const std::map<std::string, std::string>& a, const Glm53StageModel& st, int cut,
                             uint32_t stage, const nlohmann::ordered_json& checkpoint, bool next_peer = false) {
  if (!a.count("--link-key") || !a.count("--link-peers")) usage();
  link::LinkConfig c;
  c.key = link::load_own_key(a.at("--link-key"));
  c.pinned = link::load_pinned_keys(a.at(next_peer ? "--next-link-peers" : "--link-peers"));
  // Both stages must run the same binary with the same settings: HELLO refuses anything else.
  c.me.build = "ragon-glm53-pair " + ragon::advisor::file_sha256(image_path()).substr(0, 16);
  const auto settings = pair_settings(a, cut, int(st.max_rows()), checkpoint);
  c.me.manifest = ragon::advisor::link_manifest(settings);
  if (!settings.stage_cuts.empty()) c.me.stages = uint32_t(settings.stage_cuts.size() + 1);
  c.me.row_bytes = st.row_bytes();
  c.me.stage = stage;
  return c;
}

std::vector<PairJob> jobs_from(const std::map<std::string, std::string>& a) {
  std::vector<PairJob> jobs;
  const uint32_t max_new = a.count("--max-new") ? uint32_t(std::stoul(a.at("--max-new"))) : 0;
  if (a.count("--tokens")) {
    if (!max_new) usage();
    int k = 0;
    for (const std::string& p : split(a.at("--tokens"), ';')) {
      PairJob j{"t" + std::to_string(k++), "", {}, max_new, "", std::nullopt};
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
      PairJob j{id, eff, {}, max_new ? max_new : (eff == "low" ? 2048u : 4096u), "", std::nullopt};
      for (int t : tok.encode(text)) j.tokens.push_back(uint32_t(t));
      if (p.contains("render") && p["render"].contains(eff)) j.want_sha256 = p["render"][eff].value("ids_sha256", "");
      jobs.push_back(std::move(j));
    }
  }
  return jobs;
}

// --check-render: the prompts rendered and tokenized against build_prompts.py's hashes, without the model.
int check_render(const std::map<std::string, std::string>& a) {
  int bad = 0, n = 0;
  for (const PairJob& j : jobs_from(a)) {
    ++n;
    const char* r = j.want_sha256.empty()                             ? "no-hash"
                    : ragon::advisor::render_mismatches({j}).empty() ? "ok"
                                                                      : "mismatch";
    bad += std::string(r) != "ok";
    std::printf("%s %s %s: %zu tokens\n", r, j.id.c_str(), j.effort.c_str(), j.tokens.size());
  }
  std::printf("%d of %d renders equal the reference's token ids\n", n - bad, n);
  return bad ? 1 : 0;
}

// Stage 0 before the model loads: the jobs, every render against its reference hash, the run identity and the
// answers already in --out of that identity. Throws RunMismatch (exit 5) on a render mismatch or another run's --out.
struct Plan {
  std::vector<PairJob> jobs;
  nlohmann::ordered_json run;
  ragon::advisor::AnsweredMap done;
  std::shared_ptr<FILE> out;  // --out, locked for the whole run; none: stdout
};

Plan plan_for(const std::map<std::string, std::string>& a, int last, int max_chunk, const nlohmann::ordered_json& checkpoint) {
  Plan p;
  p.jobs = jobs_from(a);
  const auto bad = ragon::advisor::render_mismatches(p.jobs);
  if (!bad.empty()) {
    throw ragon::advisor::RunMismatch(std::to_string(bad.size()) + " renders differ from the reference's ids_sha256, " +
                                      "first " + bad[0] + " (--check-render lists them)");
  }
  if (a.count("--force")) {
    if (!a.count("--prompts")) usage();
    std::ifstream force(a.at("--force"));
    if (!force) throw std::runtime_error("cannot read " + a.at("--force"));
    p.jobs = ragon::advisor::forced_jobs(p.jobs, force);
  }
  p.run = ragon::advisor::run_identity(pair_settings(a, last + 1, max_chunk, checkpoint),
                                       ragon::advisor::file_sha256(image_path()));
  p.run["stop"] = stop_set(a.at("--ckpt"));
  if (a.count("--force")) p.run["force"] = ragon::advisor::file_sha256(a.at("--force"));
  if (a.count("--draft") && std::stoi(a.at("--draft")) > 0) p.run["draft"] = std::stoi(a.at("--draft"));
  if (a.count("--out")) {
    const auto out = ragon::advisor::open_answers(a.at("--out"));
    p.out = out.file;
    try {
      std::istringstream prev(out.text);
      p.done = ragon::advisor::read_answered(prev, p.run);
      for (const PairJob& j : p.jobs) ragon::advisor::already_answered(p.done, j);
    } catch (const ragon::advisor::RunMismatch& e) {
      throw ragon::advisor::RunMismatch(a.at("--out") + " holds another run's answers: " + e.what() +
                                        "; move it away or write to another --out");
    }
  }
  return p;
}

std::chrono::seconds startup_wait(const std::map<std::string, std::string>& a) {
  return std::chrono::seconds(a.count("--up-wait") ? std::stoi(a.at("--up-wait")) : 900);
}

int serve(const std::map<std::string, std::string>& a, Glm53StageModel& st, int first, int stage, int sessions,
          const nlohmann::ordered_json& checkpoint) {
  if (!a.count("--listen") || st.has_embed()) usage();
  link::LinkConfig c = link_config(a, st, first, stage, checkpoint);
  std::unique_ptr<link::Link> next;
  if (!st.has_head()) {
    if (!a.count("--stage-cuts") || !a.count("--peer") || !a.count("--next-link-peers")) usage();
    auto d = link_config(a, st, first, stage, checkpoint, true);
    host_port(a.at("--peer"), &d.host, &d.port);
    next = std::make_unique<link::Link>(d);
    // Binding upstream advertises the entire remaining chain as ready for OPEN.
    if (!next->wait_up(startup_wait(a))) {
      std::fprintf(stderr, "stage %d: downstream stage %d unavailable: %s\n", stage, stage + 1,
                   next->stats().last_failure.c_str());
      return 3;
    }
  }
  c.listen = true;
  host_port(a.at("--listen"), &c.host, &c.port);
  link::Link l(c);
  std::fprintf(stderr, "stage %d listening on port %u\n", stage, unsigned(l.port()));
  const auto reuse = reuse_for(a, st);
  StageServer server(st, l, sessions, reuse.get(), next.get());
  server.run();
  return 0;
}

int drive(const std::map<std::string, std::string>& a, Glm53StageModel& st, int last, const Plan& plan,
          int conversations) {
  std::unique_ptr<link::Link> l;
  if (!st.has_head()) {
    if (!a.count("--peer")) usage();
    link::LinkConfig c = link_config(a, st, last + 1, 0, plan.run.at("ckpt"));
    host_port(a.at("--peer"), &c.host, &c.port);
    l = std::make_unique<link::Link>(c);
  }
  const auto up_wait = startup_wait(a);
  FILE* out = plan.out ? plan.out.get() : stdout;
  const auto start = std::chrono::steady_clock::now();
  const double max_seconds = a.count("--max-seconds") ? std::stod(a.at("--max-seconds")) : 0;
  const auto reuse = reuse_for(a, st);
  Driver d(st, l.get(), reuse.get(), uint32_t(conversations));
  GenerateConfig g;
  g.confirm_admission = a.count("--stage-cuts") != 0;
  g.stop = plan.run.at("stop").get<std::vector<uint32_t>>();
  std::fprintf(stderr, "stop set:");
  for (uint32_t s : g.stop) std::fprintf(stderr, " %u", s);
  std::fprintf(stderr, "%s\n", g.stop.empty() ? " none (every answer runs to --max-new)" : "");
  int failed = 0;
  int left = 0;
  size_t next = 0;
  std::mutex mu;  // next, failed, left and the two output files
  // Each conversation takes the next question in the file's order; the answers are written as they end.
  const auto converse = [&](GenerateConfig g) {
    std::unique_lock lk(mu);
    while (next < plan.jobs.size()) {
      const PairJob& j = plan.jobs[next++];
      // Answers already in --out (of this run's identity: plan_for) are kept: a run stopped by --max-seconds or a
      // failure resumes.
      if (ragon::advisor::already_answered(plan.done, j)) continue;
      if (max_seconds > 0 &&
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > max_seconds) {
        ++left;
        continue;
      }
      lk.unlock();
      if (l && !l->wait_up(up_wait)) {
        std::fprintf(stderr, "the link is still down after %llds: %s\n", (long long)up_wait.count(),
                     l->stats().last_failure.c_str());
      }
      g.max_new = j.max_new;
      g.draft = a.count("--draft") ? uint32_t(std::stoul(a.at("--draft"))) : 0;
      g.forced = j.forced.value_or(std::vector<uint32_t>{});
      const std::chrono::duration<double, std::milli> started = std::chrono::steady_clock::now() - start;
      const Answer r = d.generate(j.tokens, g);
      lk.lock();
      nlohmann::ordered_json o;
      o["prompt_id"] = j.id;
      o["effort"] = j.effort;
      o["run"] = plan.run;
      o["prompt_sha256"] = ragon::advisor::ids_sha256(j.tokens);
      o["max_new"] = j.max_new;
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
      std::vector<uint32_t> picks;
      for (const auto& p : r.picks) picks.push_back(p.token);
      ragon::advisor::add_probe_fields(o, j, picks);
      auto& gaps = o["gaps"] = nlohmann::ordered_json::array();
      auto& digests = o["digests"] = nlohmann::ordered_json::array();
      for (const auto& p : r.picks) {
        gaps.push_back(p.gap);
        digests.push_back(hex64(p.digest));
      }
      o["prefill_ms"] = r.prefill_ms;
      o["decode_ms"] = r.decode_ms;
      if (conversations > 1) o["start_ms"] = started.count();  // which answers overlapped, and the time of all
      if (reuse) o["reused"] = r.reused;
      if (g.draft) {
        o["steps"] = r.steps;
        o["drafted"] = r.drafted;
        o["accepted"] = r.accepted;
      }
      std::fprintf(out, "%s\n", o.dump().c_str());
      std::fflush(out);
      std::fprintf(stderr, "%s %s: %zu prompt tokens, %zu generated (%s), prefill %.0f ms, decode %.1f tok/s\n",
                   j.id.c_str(), j.effort.c_str(), j.tokens.size(), r.tokens.size(),
                   o["end"].get<std::string>().c_str(), r.prefill_ms,
                   r.tokens.size() > 1 ? (r.tokens.size() - 1) * 1000.0 / r.decode_ms : 0.0);
    }
  };
  std::vector<std::future<void>> others;
  for (int i = 1; i < conversations; ++i) others.push_back(std::async(std::launch::async, converse, g));
  converse(g);
  for (auto& other : others) other.get();
  if (reuse) {
    std::fprintf(stderr, "context reuse: %llu resumes, %llu prompt positions not computed, store %.2f of %.2f GiB\n",
                 (unsigned long long)reuse->restores(), (unsigned long long)reuse->restored_tokens(),
                 reuse->bytes() / double(1 << 30), reuse->budget() / double(1 << 30));
  }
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
  if (a.count("--help")) {
    print_usage(stdout);
    return 0;
  }
  // Every option is one this tool reads: decoding is greedy only, so a sampling option (--temperature, --top-p) would
  // be dropped and the answer silently greedy; it is refused like any other unknown option, before anything loads.
  static const std::set<std::string> kOptions{
      "--check-render", "--ckpt", "--conversations", "--draft", "--efforts", "--force", "--layers", "--link-key",
      "--link-peers", "--listen", "--max-chunk", "--max-context", "--max-new", "--max-seconds", "--next-link-peers",
      "--only", "--out", "--peer", "--preflight-only", "--prompts", "--reuse-mb", "--stage", "--stage-cuts",
      "--stage-manifest", "--tokenizer", "--tokens", "--up-wait", "--weights"};
  for (const auto& [k, v] : a) {
    if (kOptions.count(k)) continue;
    std::fprintf(stderr, "ragon-glm53-pair: unknown option %s (decoding is greedy only: no sampling options)\n",
                 k.c_str());
    return 64;
  }
  try {
    // Speculation does not resume a reused prefix (the store keeps no draft-layer cache): either option, not both,
    // refused on either stage before anything loads.
    if (a.count("--draft") && std::stoi(a.at("--draft")) > 0 && reuse_bytes(a) > 0) {
      std::fprintf(stderr, "ragon-glm53-pair: --draft with --reuse-mb is refused: speculation does not resume a "
                           "reused prefix\n");
      return 64;
    }
    if (a.count("--check-render")) return check_render(a);
    if (!a.count("--ckpt") || !a.count("--stage") || !a.count("--layers")) usage();
    int first = 0, last = 0;
    layer_range(a.at("--layers"), &first, &last);
    const int stage = std::stoi(a.at("--stage"));
    if ((stage == 0) != (first == 0)) throw std::invalid_argument("stage 0 starts at layer 0, stage 1 after it");
    const auto enabled = [](const char* name) {
      const char* value = std::getenv(name);
      return value && std::string(value) == "1";
    };
    if (a.count("--stage-cuts")) {
      const auto cuts = stage_cuts(a.at("--stage-cuts"));
      // A split's admission is confirmed by a RESUME OPEN, which speculation cannot use.
      if (a.count("--draft") && std::stoi(a.at("--draft")) > 0)
        throw std::invalid_argument("--draft with --stage-cuts is refused: a split does not speculate");
      // The Mac chain is a preview of three or more stages with its own switch and its own endpoint rule below. With
      // that switch off, or with one cut, a split runs under the shared switch alone.
      const bool mac_chain = cuts.size() > 1 && enabled("RAGON_ADVISOR_MAC_CHAIN");
      if (!mac_chain && !enabled("RAGON_ADVISOR_WINDOWS_PAIR"))
        throw std::invalid_argument("stage cuts require [features] advisor_windows_pair = true (or advisor_mac_chain "
                                    "= true for more than two stages)");
      Glm53StageModel::check_split(config_layers(a.at("--ckpt")), cuts, stage, first, last);
      const bool has_previous = stage != 0;
      const bool has_next = size_t(stage) < cuts.size();
      if (!a.count("--link-key") || !a.count("--link-peers") || (has_previous && !a.count("--listen")) ||
          (has_next && !a.count("--peer")) || (has_previous && has_next && !a.count("--next-link-peers")))
        throw std::invalid_argument("each stage needs an endpoint and pinned peer file for each neighbor");
      // Replies return through the predecessor, so the ends of the Mac chain have one neighbor and no direct link.
      // Every other split ignores an endpoint it does not use.
      if (mac_chain && ((!has_previous && a.count("--listen")) ||
                        (!has_next && (a.count("--peer") || a.count("--next-link-peers")))))
        throw std::invalid_argument("the last stage of the Mac chain answers through its predecessor: "
                                    "stage 0 takes no --listen and the last stage no --peer");
      if (cuts.size() > 1 && reuse_bytes(a) != 0)
        throw std::invalid_argument("prefix reuse requires a two-stage split");
    } else if (stage != 0 && stage != 1) {
      throw std::invalid_argument("the Spark pair has stages zero and one");
    }
    const int max_chunk = a.count("--max-chunk") ? std::stoi(a.at("--max-chunk")) : 512;
    if (a.count("--preflight-only") && !a.count("--stage-cuts"))
      throw std::invalid_argument("--preflight-only needs shared stage cuts");
    if (a.count("--stage-manifest") && (!a.count("--stage-cuts") || a.at("--stage-manifest").empty()))
      throw std::invalid_argument("--stage-manifest needs a file and shared stage cuts");
    const auto checkpoint = ragon::advisor::stage_checkpoint(a.at("--ckpt"), a.count("--stage-cuts") ? stage : -1,
        a.count("--stage-manifest") ? a.at("--stage-manifest") : "");
    Plan plan;
    if (stage == 0) {
      try {
        plan = plan_for(a, last, max_chunk, checkpoint.identity);
      } catch (const ragon::advisor::RunMismatch& e) {
        std::fprintf(stderr, "ragon-glm53-pair: refused: %s\n", e.what());
        return 5;
      }
    }
    const int max_context = a.count("--max-context") ? std::stoi(a.at("--max-context")) : 65536;
    // The shared split budgets one full-context conversation on every box. The original
    // pair keeps its receiving stage's four-slot plan. Admission uses this same count.
    const int conversations = a.count("--conversations") ? std::stoi(a.at("--conversations")) : 1;
    if (a.count("--conversations")) {
      if (stage != 0) throw std::invalid_argument("--conversations is stage 0's option");
      if (conversations < 1 || conversations > int(StageServer::kMaxSessions))
        throw std::invalid_argument("--conversations takes 1 to " + std::to_string(StageServer::kMaxSessions));
      if (conversations > 1 && a.count("--stage-cuts"))
        throw std::invalid_argument("--conversations with --stage-cuts is refused: a split holds one conversation");
      if (conversations > 1 && !enabled("RAGON_ADVISOR_BATCHING"))
        throw std::invalid_argument("--conversations above 1 requires [features] advisor_batching = true");
    }
    const int sessions = stage == 0                ? conversations
                         : a.count("--stage-cuts") ? 1
                                                   : int(StageServer::kMaxSessions);
    const int draft = a.count("--draft") ? std::stoi(a.at("--draft")) : 0;
    const ragon::Glm53WeightFormat weights = weight_format(a);
    size_t planned = Glm53StageModel::plan_bytes(a.at("--ckpt"), first, last, max_chunk, max_context, sessions, weights,
                                                 stage, checkpoint.shards, draft);
    if (const size_t reuse = reuse_bytes(a)) planned = ragon::advisor::plan_with_reuse(planned, reuse);
    const auto memory = ragon::advisor::stage_memory_policy();
    const std::string why = memory.refuse_stage_load(planned);
    if (!why.empty()) {
      std::fprintf(stderr, "ragon-glm53-pair: refused: %s\n", why.c_str());
      return ragon::advisor::kLowMemoryExit;
    }
    std::fprintf(stderr, "stage %d: plans %.2f GiB (%d conversations, %s weights)\n", stage,
                 planned / double(1 << 30), sessions, ragon::glm53_weight_format_name(weights));
    if (a.count("--preflight-only")) return 0;
    const ragon::advisor::MemoryWatchdog guard(memory);  // from before the first weight load to the end of the run
    const auto t0 = std::chrono::steady_clock::now();
    Glm53StageModel st(a.at("--ckpt"), first, last, max_chunk, max_context, weights, stage, checkpoint.shards, draft);
    std::fprintf(stderr, "stage %d: layers %d-%d of %d%s%s loaded in %.1f s, %.2f GB per conversation\n", stage, first,
                 last, st.layers(), st.has_embed() ? ", embedding" : "", st.has_head() ? ", head" : "",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                 st.session_bytes() / 1e9);
    if (stage == 0) return drive(a, st, last, plan, conversations);
    return serve(a, st, first, stage, sessions, checkpoint.identity);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ragon-glm53-pair: %s\n", e.what());
    return 2;
  }
}
