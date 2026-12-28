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
// JSON line with "error" instead. Before an answer, --question-wait bounds a question's wait for the link
// (default 30 seconds, or --up-wait if that is shorter). The exit code is 3 if any answer fails. The last
// of three or more stages ends with 3 too when the one before it has not come within --up-wait. Every line carries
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
// With RAGON_ADVISOR_STREAM_IDS=1 and no --out, each token's id is a line of its own on stdout as soon as it is chosen,
// before its answer's line. A failed answer then ends the run with exit code 3.
// Asked for ids or not, a caller of stdout that has closed its end ends the run with exit code 3 at the next line written,
// and so does one that keeps it open and takes not one byte for 5 minutes while something waits for it. A caller that
// reads on, however slowly, gets every line; when all is computed the model and the link go before the program waits for
// it. Messages on stderr that nobody reads hold up nothing (advisor/stage_output.hpp).
// Options: --max-chunk N (prefill rows per run, default 2,048), --max-context N (default 65,536: the longest reference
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
#include <chrono>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <climits>
#include <cstdarg>
#include <cstdlib>
#include <cstdio>
#include <iostream>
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
#include "advisor/stage_output.hpp"
#include "advisor/stage_start.hpp"
#include "link/link.hpp"
#include "link/secure.hpp"
#include "tokenizer/chat_prompt.hpp"

namespace {

using ragon::advisor::Answer;
using ragon::advisor::Driver;
using ragon::advisor::GenerateConfig;
using ragon::advisor::PairSettings;
using ragon::advisor::Glm53StageModel;
using ragon::advisor::PairJob;
using ragon::advisor::StageOutput;
using ragon::advisor::StageServer;
namespace link = ragon::link;

// As printf writes it.
#ifdef __GNUC__
__attribute__((format(printf, 1, 2)))
#endif
std::string text(const char* format, ...) {
  va_list args, again;
  va_start(args, format);
  va_copy(again, args);
  std::string s(size_t(std::max(0, std::vsnprintf(nullptr, 0, format, args))), '\0');
  std::vsnprintf(s.data(), s.size() + 1, format, again);
  va_end(again);
  va_end(args);
  return s;
}

std::string usage_text() {
  return text(
               "usage: ragon-glm53-pair --ckpt DIR --stage 1 --layers A-B --listen [ADDR:]PORT --link-key F --link-peers F\n"
               "       ragon-glm53-pair --ckpt DIR --stage 0 --layers 0-K [--peer HOST:PORT --link-key F --link-peers F]\n"
               "         (--tokens IDS[;IDS...] --max-new N | --prompts FILE --tokenizer FILE [--efforts low,high]\n"
               "          [--only ID,...] [--max-new N]) [--out FILE] [--max-chunk N] [--max-context N] [--up-wait S]\n"
               "         [--question-wait S] [--max-seconds S] [--force FILE] [--reuse-mb N] [--weights bf16|w8] [--conversations N]\n"
               "         (stage 1 too: [--reuse-mb N] [--weights bf16|w8] [--conversations N], the same on both)\n"
               "         [--stage-cuts N[,N...] [--preflight-only]]\n"
               "       both stages: [--draft K] (speculation: K drafted tokens a step from the draft layer; 0 = off;\n"
               "         not with --stage-cuts). With --reuse-mb too, stage 1 holds two conversations at a time instead of four\n"
               "       ragon-glm53-pair --check-render --prompts FILE --tokenizer FILE [--efforts low,high]\n"
               "--conversations: questions answered at the same time, 1 (default) to %zu, by turns: every answer is\n"
               "  the one it is alone. Not with --stage-cuts. Stage 1 needs it only above the conversations it holds by itself:\n"
               "  four, or two with --draft and --reuse-mb.\n"
               "--question-wait: seconds a question can wait for its peer before answering\n"
               "  (default 30, or --up-wait if that is shorter).\n"
               "--weights: how both stages hold the checkpoint's BF16 matrices, bf16 as stored or w8 at 8 bits a weight;\n"
               "  default %s. w8 pays off for long answers after short prompts and takes 2.6 to 3 GiB less memory a box,\n"
               "  but reads long prompts slower.",
               StageServer::kMaxSessions, ragon::glm53_weight_format_name(ragon::kGlm53DefaultWeights));
}

// The arguments do not make a command: the usage goes to stderr, exit code 64.
struct BadArguments {};
[[noreturn]] void usage() { throw BadArguments{}; }

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// The layer range "A-B", inclusive.
void layer_range(const std::string& s, int* a, int* b) {
  const size_t dash = s.find('-');
  if (dash == std::string::npos) throw ragon::advisor::Usage("--layers takes A-B");
  *a = int(ragon::advisor::whole_number("--layers", s.substr(0, dash), INT_MAX - 1));
  *b = int(ragon::advisor::whole_number("--layers", s.substr(dash + 1), INT_MAX - 1));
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

// --draft, 0 without it. The one place it is read, on either stage.
int draft_tokens(const std::map<std::string, std::string>& a) {
  return a.count("--draft") ? int(ragon::advisor::whole_number("--draft", a.at("--draft"), ragon::advisor::kMaxDraft)) : 0;
}

// --weights, or the default without it. The one place it is read, on either stage.
ragon::Glm53WeightFormat weight_format(const std::map<std::string, std::string>& a) {
  return a.count("--weights") ? ragon::glm53_weight_format(a.at("--weights")) : ragon::kGlm53DefaultWeights;
}

// What the stage's runtime says. It is called by the thread that computes, and a note never waits for its reader.
ragon::advisor::Say say_to(StageOutput& output) {
  return [&output](std::string_view line) { output.note(line); };
}

// The stage's reuse store, or none without --reuse-mb.
std::unique_ptr<ragon::advisor::PrefixReuse> reuse_for(const std::map<std::string, std::string>& a,
                                                       Glm53StageModel& st, StageOutput& output) {
  const size_t bytes = reuse_bytes(a);
  if (bytes == 0) return nullptr;
  auto r = std::make_unique<ragon::advisor::PrefixReuse>(
      st, bytes, ragon::advisor::PrefixReuse::kStride, say_to(output));
  output.note(text("context reuse: %zu MiB, a state every %u tokens (%.1f MB each, %zu bytes a position)",
               bytes >> 20, r->stride(), st.reuse_state_bytes() / 1e6, st.reuse_kv_bytes()));
  return r;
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
PairSettings pair_settings(const std::map<std::string, std::string>& a, int cut, int max_chunk,
                           const nlohmann::ordered_json& checkpoint, int draft) {
  PairSettings s;
  s.ckpt = checkpoint;
  s.cut = cut;
  s.layers = config_layers(a.at("--ckpt"));
  if (a.count("--stage-cuts")) s.stage_cuts = stage_cuts(a.at("--stage-cuts"));
  s.weights = weight_format(a);
  s.chunk = uint32_t(max_chunk);
  s.reuse_bytes = reuse_bytes(a);
  s.draft = draft;
  if (a.count("--conversations"))
    s.conversations = int(ragon::advisor::whole_number(
        "--conversations", a.at("--conversations"), StageServer::kMaxSessions, 1));
  return s;
}

link::LinkConfig link_config(const std::map<std::string, std::string>& a, uint32_t stage,
                             const PairSettings& settings, uint32_t row_bytes, bool next_peer = false) {
  if (!a.count("--link-key") || !a.count("--link-peers")) usage();
  link::LinkConfig c;
  c.key = link::load_own_key(a.at("--link-key"));
  c.pinned = link::load_pinned_keys(a.at(next_peer ? "--next-link-peers" : "--link-peers"));
  // Both stages must run the same binary with the same settings: HELLO refuses anything else.
  c.me.build = "ragon-glm53-pair " + ragon::advisor::file_sha256(ragon::advisor::image_path()).substr(0, 16);
  c.me.manifest = ragon::advisor::link_manifest(settings);
  if (!settings.stage_cuts.empty()) c.me.stages = uint32_t(settings.stage_cuts.size() + 1);
  c.me.row_bytes = row_bytes;
  c.me.stage = stage;
  return c;
}

std::vector<PairJob> jobs_from(const std::map<std::string, std::string>& a) {
  const uint32_t max_new = a.count("--max-new") ? ragon::advisor::whole_number("--max-new", a.at("--max-new"), UINT32_MAX) : 0;
  if (a.count("--tokens")) {
    if (!max_new) usage();
    return ragon::advisor::token_jobs(a.at("--tokens"), max_new);
  }
  if (!a.count("--prompts") || !a.count("--tokenizer")) usage();
  const std::vector<std::string> only = a.count("--only") ? ragon::advisor::split(a.at("--only"), ',') : std::vector<std::string>{};
  return ragon::advisor::prompt_jobs(a.at("--prompts"),
                                     ragon::advisor::split(a.count("--efforts") ? a.at("--efforts") : "low,high", ','), only,
                                     max_new, ragon::chat_prompts(a.at("--tokenizer"), ragon::ChatFormat::Glm));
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

Plan plan_for(const std::map<std::string, std::string>& a, const PairSettings& settings) {
  Plan p;
  p.jobs = jobs_from(a);
  ragon::advisor::check_renders(p.jobs, " (--check-render lists them)");
  if (a.count("--force")) {
    if (!a.count("--prompts")) usage();
    std::ifstream force(a.at("--force"));
    if (!force) throw std::runtime_error("cannot read " + a.at("--force"));
    p.jobs = ragon::advisor::forced_jobs(p.jobs, force);
  }
  p.run = ragon::advisor::run_identity(settings, ragon::advisor::file_sha256(ragon::advisor::image_path()));
  p.run["stop"] = ragon::advisor::stop_set(a.at("--ckpt"));
  if (a.count("--force")) p.run["force"] = ragon::advisor::file_sha256(a.at("--force"));
  if (settings.draft) p.run["draft"] = settings.draft;
  if (a.count("--out")) {
    auto out = ragon::advisor::resume_answers(a.at("--out"), p.run, p.jobs);
    p.out = std::move(out.file);
    p.done = std::move(out.done);
  }
  return p;
}

std::chrono::seconds startup_wait(const std::map<std::string, std::string>& a) {
  return std::chrono::seconds(a.count("--up-wait") ? ragon::advisor::whole_number("--up-wait", a.at("--up-wait"), INT_MAX) : 900);
}

// --max-seconds, 0 (no limit) without it. A plain conversion takes 5x as 5, and nan as no limit.
double time_limit(const std::map<std::string, std::string>& a) {
  if (!a.count("--max-seconds")) return 0;
  const std::string& value = a.at("--max-seconds");
  try {
    size_t end = 0;
    const double seconds = std::stod(value, &end);
    if (end == value.size() && std::isfinite(seconds) && seconds >= 0) return seconds;
  } catch (const std::logic_error&) {  // no number, or one a double does not hold
  }
  throw ragon::advisor::Usage("--max-seconds takes a finite number of seconds from 0, not " + value);
}

// Where a stage listens (all but stage 0) and where the next one does. Read before the load: a wrong port costs none.
struct Address {
  std::string host;
  uint16_t port = 0;
};
struct Addresses {
  Address listen, peer;
  std::shared_ptr<link::HeldPort> held;  // listen, taken before the load
};

Addresses addresses(const std::map<std::string, std::string>& a, bool listens, bool dials) {
  Addresses at;
  if (listens && !a.count("--listen")) usage();
  if (listens) ragon::advisor::host_port("--listen", a.at("--listen"), &at.listen.host, &at.listen.port);
  if (dials && a.count("--peer")) ragon::advisor::host_port("--peer", a.at("--peer"), &at.peer.host, &at.peer.port);
  return at;
}

int serve(const std::map<std::string, std::string>& a, Glm53StageModel& st, int stage, int sessions,
          const PairSettings& settings, const Addresses& at, std::chrono::seconds up_wait,
          std::unique_ptr<link::Link> next, StageOutput& output) {
  link::LinkConfig c = link_config(a, stage, settings, st.row_bytes());
  if (!st.has_head()) {
    if (!next) usage();
    ragon::advisor::check_row_bytes(st.row_bytes(), next->identity().row_bytes);
    // Binding upstream advertises the entire remaining chain as ready for OPEN.
    if (!next->wait_up(up_wait)) {
      output.note(text("stage %d: downstream stage %d unavailable: %s", stage, stage + 1,
                   next->stats().last_failure.c_str()));
      return 3;
    }
  }
  c.listen = true;
  c.host = at.listen.host, c.port = at.listen.port, c.held = at.held;
  link::Link l(c);
  output.note(text("stage %d listening on port %u", stage, unsigned(l.port())));
  const auto reuse = reuse_for(a, st, output);
  StageServer server(st, l, sessions, reuse.get(), next.get(), say_to(output));
  // Stage 0 comes and goes with its questions, and a stage with one behind it was dialed for: only the last of three or
  // more ends when the stage before it never came.
  return server.run(st.has_head() && stage > 1 ? std::optional<link::Ms>(up_wait) : std::nullopt) ? 0 : 3;
}

int drive(const std::map<std::string, std::string>& a, Glm53StageModel& st, const Plan& plan,
          const PairSettings& settings, const Addresses& at, std::chrono::seconds question_wait, double max_seconds,
          StageOutput& output) {
  const int conversations = settings.conversations;
  std::unique_ptr<link::Link> l;
  if (!st.has_head()) {
    if (!a.count("--peer")) usage();
    link::LinkConfig c = link_config(a, 0, settings, st.row_bytes());
    c.host = at.peer.host, c.port = at.peer.port;
    l = std::make_unique<link::Link>(c);
  }
  const auto start = std::chrono::steady_clock::now();
  const auto reuse = reuse_for(a, st, output);
  Driver d(st, l.get(), reuse.get(), say_to(output), uint32_t(conversations));
  GenerateConfig g;
  g.confirm_admission = a.count("--stage-cuts") != 0;
  g.stop = plan.run.at("stop").get<std::vector<uint32_t>>();
  const bool stream = StageOutput::ids_asked(plan.out != nullptr);
  if (conversations > 1 && !plan.out) g.cancel = &output.reader_gone();
  g.draft = uint32_t(settings.draft);
  if (stream) g.on_token = [&](uint32_t id) { output.token(id); };
  std::string stops;
  for (uint32_t t : g.stop) stops += " " + std::to_string(t);
  output.note("stop set:" + (stops.empty() ? " none (every answer runs to --max-new)" : stops));
  int failed = 0;
  int left = 0;
  size_t next = 0;
  std::mutex mu;  // next, failed, left and the lines of the answers
  std::optional<ragon::advisor::OutageWait> outage;
  if (l) outage.emplace(*l, question_wait);
  using QuestionLink = ragon::advisor::OutageWait::QuestionLink;
  // Each conversation takes the next question in the file's order; the answers are written as they end.
  const auto converse = [&](GenerateConfig g) {
    std::unique_lock lk(mu);
    while (next < plan.jobs.size() && !(g.cancel && *g.cancel)) {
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
      const auto peer = outage ? outage->wait_for_question() : QuestionLink::kReady;
      if (peer == QuestionLink::kReportDown) {
        output.note(text("the link is still down after %llds: %s", (long long)question_wait.count(),
                         l->stats().last_failure.c_str()));
      }
      g.max_new = j.max_new;
      g.forced = j.forced.value_or(std::vector<uint32_t>{});
      const std::chrono::duration<double, std::milli> started = std::chrono::steady_clock::now() - start;
      const Answer r = peer == QuestionLink::kReady
          ? d.generate(j.tokens, g)
          : Answer{.code = link::Code::kPeerLost, .why = "the pair is not connected"};
      lk.lock();
      auto o = ragon::advisor::answer_line(j, plan.run, r);
      if (r.end == Answer::End::kFailed) {
        output.note(o.dump());
        ++failed;
        if (stream) break;
        continue;
      }
      if (conversations > 1) o["start_ms"] = started.count();  // which answers overlapped, and the time of all
      if (reuse) o["reused"] = r.reused;
      if (g.draft) {
        o["steps"] = r.steps;
        o["drafted"] = r.drafted;
        o["accepted"] = r.accepted;
        o["proposed"] = r.proposed;
      }
      if (plan.out) {
        std::fprintf(plan.out.get(), "%s\n", o.dump().c_str());
        std::fflush(plan.out.get());
      } else if (!output.answer(o.dump())) {
        break;
      }
      output.note(text("%s %s: %zu prompt tokens, %zu generated (%s), prefill %.0f ms, decode %.1f tok/s",
                   j.id.c_str(), j.effort.c_str(), j.tokens.size(), r.tokens.size(),
                   o["end"].get<std::string>().c_str(), r.prefill_ms,
                   r.tokens.size() > 1 ? (r.tokens.size() - 1) * 1000.0 / r.decode_ms : 0.0));
    }
  };
  std::vector<std::future<void>> others;
  for (int i = 1; i < conversations; ++i) others.push_back(std::async(std::launch::async, converse, g));
  converse(g);
  for (auto& other : others) other.get();
  if (reuse) {
    output.note(text("context reuse: %llu resumes, %llu prompt positions not computed, store %.2f of %.2f GiB",
                 (unsigned long long)reuse->restores(), (unsigned long long)reuse->restored_tokens(),
                 reuse->bytes() / double(1 << 30), reuse->budget() / double(1 << 30)));
  }
  if (left) output.note(text("--max-seconds reached: %d answers left for the next run", left));
  return failed ? 3 : left ? 4 : 0;
}

int run(int argc, char** argv, StageOutput& output) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k.rfind("--", 0) != 0) return output.note(usage_text()), 64;
    const bool value = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
    a[k] = value ? argv[++i] : "";
  }
  if (a.count("--help")) {
    std::printf("%s\n", usage_text().c_str());
    return 0;
  }
  // Every option is one this tool reads: decoding is greedy only, so a sampling option (--temperature, --top-p) would
  // be dropped and the answer silently greedy; it is refused like any other unknown option, before anything loads.
  static const std::set<std::string> kOptions{
      "--check-render", "--ckpt", "--conversations", "--draft", "--efforts", "--force", "--layers", "--link-key",
      "--link-peers", "--listen", "--max-chunk", "--max-context", "--max-new", "--max-seconds", "--next-link-peers",
      "--only", "--out", "--peer", "--preflight-only", "--prompts", "--question-wait", "--reuse-mb", "--stage",
      "--stage-cuts",
      "--stage-manifest", "--tokenizer", "--tokens", "--up-wait", "--weights"};
  for (const auto& [k, v] : a) {
    if (kOptions.count(k)) continue;
    output.note(text("ragon-glm53-pair: unknown option %s (decoding is greedy only: no sampling options)",
                 k.c_str()));
    return 64;
  }
  try {
    if (a.count("--check-render")) return check_render(a);
    if (!a.count("--ckpt") || !a.count("--stage") || !a.count("--layers")) usage();
    int first = 0, last = 0;
    layer_range(a.at("--layers"), &first, &last);
    const int stage = int(ragon::advisor::whole_number("--stage", a.at("--stage"), INT_MAX));
    if ((stage == 0) != (first == 0)) throw std::invalid_argument("stage 0 starts at layer 0, stage 1 after it");
    const auto enabled = [](const char* name) {
      const char* value = std::getenv(name);
      return value && std::string(value) == "1";
    };
    const int draft = draft_tokens(a);
    const double max_seconds = time_limit(a);  // before a split reads the checkpoint's config.json
    bool dials = stage == 0;
    if (a.count("--stage-cuts")) {
      const auto cuts = stage_cuts(a.at("--stage-cuts"));
      // A split confirms its admission before it computes, and the driver confirms none with drafts.
      if (draft > 0)
        throw std::invalid_argument("--draft with --stage-cuts is refused: a split does not speculate");
      // The Mac chain is a preview of three or more stages with its own switch and its own endpoint rule below. With
      // that switch off, or with one cut, a split runs under the shared switch alone.
      const bool mac_chain = cuts.size() > 1 && enabled("RAGON_ADVISOR_MAC_CHAIN");
      if (!mac_chain && !enabled("RAGON_ADVISOR_WINDOWS_PAIR"))
        throw std::invalid_argument("stage cuts require [features] advisor_windows_pair = true (or advisor_mac_chain "
                                    "= true for more than two stages)");
      Glm53StageModel::check_split(config_layers(a.at("--ckpt")), cuts, stage, first, last);
      const bool has_previous = stage != 0;
      const bool has_next = dials = size_t(stage) < cuts.size();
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
    const auto up_wait = startup_wait(a);
    const auto question_wait = std::chrono::seconds(a.count("--question-wait")
        ? ragon::advisor::whole_number("--question-wait", a.at("--question-wait"), INT_MAX)
        : std::min<int64_t>(up_wait.count(), 30));
    const int max_context = a.count("--max-context")
        ? int(ragon::advisor::whole_number("--max-context", a.at("--max-context"), INT_MAX, 1)) : 0;
    Addresses at = addresses(a, stage != 0, dials);
    const int max_chunk = a.count("--max-chunk") ? int(ragon::advisor::whole_number("--max-chunk", a.at("--max-chunk"), INT_MAX, 1)) : ragon::advisor::kPromptChunk;
    if (a.count("--preflight-only") && !a.count("--stage-cuts"))
      throw std::invalid_argument("--preflight-only needs shared stage cuts");
    if (a.count("--stage-manifest") && (!a.count("--stage-cuts") || a.at("--stage-manifest").empty()))
      throw std::invalid_argument("--stage-manifest needs a file and shared stage cuts");
    const auto checkpoint = ragon::advisor::stage_checkpoint(a.at("--ckpt"), a.count("--stage-cuts") ? stage : -1,
        a.count("--stage-manifest") ? a.at("--stage-manifest") : "");
    auto settings = pair_settings(a, stage == 0 ? last + 1 : first, max_chunk, checkpoint.identity, draft);
    const int conversations = settings.conversations;
    Plan plan;
    if (stage == 0) {
      try {
        plan = plan_for(a, settings);
      } catch (const ragon::advisor::RunMismatch& e) {
        output.note(text("ragon-glm53-pair: refused: %s", e.what()));
        return 5;
      }
    }
    if (a.count("--conversations")) {
      if (conversations > 1 && a.count("--stage-cuts"))
        throw std::invalid_argument("--conversations with --stage-cuts is refused: a split holds one conversation");
      if (conversations > 1 && !enabled("RAGON_ADVISOR_BATCHING"))
        throw std::invalid_argument("--conversations above 1 requires [features] advisor_batching = true");
      if (conversations > 1 && stage == 0 && StageOutput::ids_asked(a.count("--out") != 0))
        throw std::invalid_argument("--conversations with RAGON_ADVISOR_STREAM_IDS=1 is refused without --out: the ids of several answers would be mixed");
    }
    ragon::advisor::StageStart start{.dir = a.at("--ckpt"), .stage = stage, .first = first, .last = last,
                                     .max_chunk = max_chunk, .weights = settings.weights, .shards = checkpoint.shards,
                                     .draft = draft,
                                     .reuse_bytes = settings.reuse_bytes, .split = a.count("--stage-cuts") != 0};
    if (max_context) start.max_context = max_context;
    start.conversations = conversations;
    const int sessions = start.sessions();
    const auto memory = ragon::advisor::stage_memory_policy();
    start.cpu_lists = memory.sample().cpu_lists;
    const size_t planned = start.plan();
    const std::string why = memory.refuse_stage_load(planned, memory.one_second, [&](long boost_mb) {
      if (boost_mb > 0) {
        output.note(text("memory guard: the kernel holds %ld MiB back for now (a raised low watermark); the start "
                         "waits up to %d s for it", boost_mb, ragon::advisor::kBoostWaitS));
      } else {
        output.note(text("memory guard: waiting up to %d s for pages in the per-CPU free lists to become available",
                         ragon::advisor::kBoostWaitS));
      }
    });
    if (!why.empty()) {
      output.note(text("ragon-glm53-pair: refused: %s", why.c_str()));
      return ragon::advisor::kLowMemoryExit;
    }
    output.note(text("stage %d: plans %.2f GiB (%d conversations, %s weights)", stage,
                 planned / double(1 << 30), sessions, ragon::glm53_weight_format_name(start.weights)));
    if (a.count("--preflight-only")) return 0;
    if (stage != 0) at.held = std::make_shared<link::HeldPort>(at.listen.host, at.listen.port, "--listen",
                                                              link::Addresses::every);
    // A middle stage dials the next one before its load, which takes minutes: the last one ends when it never comes.
    std::unique_ptr<link::Link> next;
    if (stage != 0 && dials) {
      auto c = link_config(a, stage, settings, Glm53StageModel::row_bytes_of(start.dir), true);
      c.host = at.peer.host, c.port = at.peer.port;
      next = std::make_unique<link::Link>(c);
    }
    const ragon::advisor::MemoryWatchdog guard(memory);  // from before the first weight load to the end of the run
    const auto t0 = std::chrono::steady_clock::now();
    Glm53StageModel st(start.dir, first, last, max_chunk, start.max_context, start.weights, stage, start.shards,
                       start.draft, start.reuse_bytes > 0, sessions);
    output.note(text("stage %d: layers %d-%d of %d%s%s loaded in %.1f s, %.2f GB per conversation", stage, first,
                 last, st.layers(), st.has_embed() ? ", embedding" : "", st.has_head() ? ", head" : "",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                 st.session_bytes() / 1e9));
    return stage == 0 ? drive(a, st, plan, settings, at, question_wait, max_seconds, output)
                      : serve(a, st, stage, sessions, settings, at, up_wait, std::move(next), output);
  } catch (const BadArguments&) {
    output.note(usage_text());
    return 64;
  } catch (const ragon::advisor::Usage& e) {
    output.note(text("ragon-glm53-pair: %s", e.what()));
    return 64;
  } catch (const std::exception& e) {
    output.note(text("ragon-glm53-pair: %s", e.what()));
    return 2;
  }
}

}  // namespace

int main(int argc, char** argv) {
  StageOutput output("ragon-glm53-pair", std::cout, std::cerr);
  return output.end(run(argc, argv, output));  // end() waits for a reader, with the model and the link gone
}
