// The two packed halves over the stage link: who may meet, and the loop that answers one job a line on stage 0.
#pragma once
#include <iostream>

#include "advisor/pair.hpp"
#include "advisor/packed_plan.hpp"

namespace ragon::advisor::packed {
// HELLO refuses a peer that differs in the program, the pack or the plan.
inline link::Identity chain_identity(const StageModel& stage, const std::string& build, const std::string& pack) {
  link::Identity me;
  me.build = "ragon-advisor-packed " + build;
  me.manifest = "pack=" + pack + " cut=24 chunk=" + std::to_string(stage.max_rows()) +
                " context=" + std::to_string(stage.max_context());
  me.row_bytes = stage.row_bytes();
  me.stage = stage.has_head() ? 1 : 0;
  return me;
}

// {"id":..., "tokens":[...], "max_new":N}
struct ChainJob {
  std::string id;
  std::vector<uint32_t> tokens;
  GenerateConfig config;
  ChainJob(const Json& line, uint32_t vocabulary, std::vector<uint32_t> stop) : id(line.at("id").get<std::string>()) {
    const auto& prompt = line.at("tokens");
    const auto& most = line.at("max_new");
    check(prompt.is_array() && !prompt.empty() && most.is_number_unsigned() && most > 0 && most <= UINT32_MAX,
          "a job holds a prompt and at least one new token");
    for (const auto& t : prompt) {
      check(t.is_number_unsigned() && t < vocabulary, "token outside vocabulary");
      tokens.push_back(t.get<uint32_t>());
    }
    config.max_new = most.get<uint32_t>();
    config.stop = std::move(stop);
  }
};

// Answers each line of `in` by one line on `out` until `in` ends: {"id","ids","digests","end",...}, or {"id","error",
// "why"} when the answer failed. A lost peer fails its answer only; the next job waits up to `up_wait` for the link.
// `link` is null when the stage holds the whole model.
inline void answer_jobs(StageModel& stage, link::Link* link, const std::vector<uint32_t>& stop, std::istream& in,
                        std::ostream& out, link::Ms up_wait) {
  Driver driver(stage, link);
  for (std::string line; std::getline(in, line);) {
    Json said;
    try {
      const auto request = Json::parse(line);
      said["id"] = request.at("id");
      const ChainJob job(request, stage.vocab(), stop);
      if (link) link->wait_up(up_wait);
      const Answer a = driver.generate(job.tokens, job.config);
      if (a.end == Answer::End::kFailed) {
        said["error"] = link::code_name(a.code), said["why"] = a.why;
      } else {
        said["ids"] = a.tokens;
        said["digests"] = Json::array();
        for (const auto& p : a.picks) said["digests"].push_back(p.digest);
        said["end"] = a.end == Answer::End::kStop ? "stop" : "max_new";
        said["prefill_ms"] = a.prefill_ms, said["decode_ms"] = a.decode_ms;
      }
    } catch (const std::exception& e) {
      said["error"] = "bad_job", said["why"] = e.what();
    }
    check(bool(out << said.dump(-1, ' ', false, Json::error_handler_t::replace) << std::endl), "the answer has no reader");
  }
}
}  // namespace ragon::advisor::packed
