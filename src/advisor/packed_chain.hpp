// The two packed halves over the stage link: who may meet, and the lines a stage reads and writes while it is loaded.
#pragma once
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <mutex>
#include <optional>
#include <thread>

#include "advisor/last_words.hpp"
#include "advisor/packed_plan.hpp"
#include "advisor/pair.hpp"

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

// One JSON object a line, from any thread.
class ChainLines {
 public:
  explicit ChainLines(std::ostream& out) : out_(out) {}
  void say(const Json& line) {
    std::lock_guard lock(mu_);
    out_ << line.dump(-1, ' ', false, Json::error_handler_t::replace) << std::endl;
    check(bool(out_), "nobody reads the stage's lines");
  }

 private:
  std::mutex mu_;
  std::ostream& out_;
};

// Says {"state":"up"} or {"state":"down","why":...} at once and at every change of the link.
class LinkWatch {
 public:
  LinkWatch(const link::Link& link, ChainLines& lines)
      : thread_([this, &link, &lines] {
          std::optional<bool> said;
          std::unique_lock lock(mu_);
          do {
            const bool up = link.epoch() != 0;
            if (said == up) continue;
            said = up;
            Json line{{"state", up ? "up" : "down"}};
            if (!up) line["why"] = link.stats().last_failure;
            try {
              lines.say(line);
            } catch (const std::exception&) {
              return;  // the stage goes on without a reader
            }
          } while (!stop_.wait_for(lock, link::Ms(200), [this] { return stopped_; }));
        }) {}
  ~LinkWatch() {
    {
      std::lock_guard lock(mu_);
      stopped_ = true;
    }
    stop_.notify_all();
    thread_.join();
  }

 private:
  std::mutex mu_;
  std::condition_variable stop_;
  bool stopped_ = false;
  std::thread thread_;
};

// Stage 1 until `in` ends: the process that started the stage ends it by closing its input, also when it dies.
inline void serve_until_closed(StageModel& stage, link::Link& link, std::istream& in) {
  StageServer server(stage, link, 1);
  std::thread serving([&server] {
    try {
      server.run();
    } catch (const std::exception& e) {
      last_words(std::string("packed advisor: ") + e.what() + "\n", 1);  // the reader below cannot be woken
    }
  });
  while (in.get() != std::istream::traits_type::eof()) {
  }
  server.stop();
  serving.join();
}

// How a chat becomes tokens and an answer's tokens become text. A stage without a tokenizer takes token jobs alone.
struct ChatText {
  std::function<std::vector<int>(const nlohmann::ordered_json& messages)> render;
  std::function<std::string(const std::vector<int>& answer)> read;
};

// The next line of `in`, none at its end. Of a line longer than `most` bytes only the first `most` + 1 are kept.
inline std::optional<std::string> next_line(std::istream& in, size_t most) {
  constexpr int kEnd = std::istream::traits_type::eof();
  std::streambuf& from = *in.rdbuf();
  int c = from.sbumpc();
  if (c == kEnd) return std::nullopt;
  std::string line;
  for (; c != kEnd && c != '\n'; c = from.sbumpc()) {
    if (line.size() <= most) line.push_back(char(c));
  }
  return line;
}

// {"id":text or number, "tokens":[...] or "messages":[...], "max_new":N}
struct ChainJob {
  std::vector<uint32_t> tokens;
  GenerateConfig config;
  bool chat = false;
  ChainJob(const nlohmann::ordered_json& line, const StageModel& stage, const ChatText* text, std::vector<uint32_t> stop)
      : chat(line.contains("messages")) {
    const auto& most = line.at("max_new");
    check(most.is_number_unsigned() && most > 0 && most <= UINT32_MAX, "a job asks for at least one new token");
    check(!chat || text, "this stage was started without a tokenizer");
    const auto prompt = chat ? nlohmann::ordered_json(text->render(line.at("messages"))) : line.at("tokens");
    check(prompt.is_array() && !prompt.empty(), "a job holds a prompt");
    check(prompt.size() <= stage.max_context(), "the prompt is longer than the stage's context");
    for (const auto& t : prompt) {
      check(t.is_number_integer() && t >= 0 && t < stage.vocab(), "token outside vocabulary");
      tokens.push_back(t.get<uint32_t>());
    }
    config.max_new = most.get<uint32_t>();
    config.stop = std::move(stop);
  }
};

// Answers each line of `in` by one line until `in` ends: {"id","ids","digests","end",...}, with "text" for a chat, or
// {"id","error","why"} when the answer failed, with a null id for a line that names none. A lost peer fails its answer only; the next job waits up to `up_wait` for
// the link. `link` is null when the stage holds the whole model.
inline void answer_jobs(StageModel& stage, link::Link* link, const std::vector<uint32_t>& stop, const ChatText* text,
                        std::istream& in, ChainLines& lines, link::Ms up_wait) {
  Driver driver(stage, link);
  // A line's memory is not part of the stage's admission, so a line is at most 64 bytes for each token of a full context,
  // 4 MiB at 65,536. A token's number takes at most eight, a chat's text about four.
  const size_t most = 64 * stage.max_context();
  for (std::optional<std::string> line; (line = next_line(in, most));) {
    Json said{{"id", nullptr}};
    try {
      check(line->size() <= most, "a job line is longer than " + std::to_string(most) + " bytes");
      const auto request = nlohmann::ordered_json::parse(*line);
      const auto& id = request.at("id");
      check(id.is_string() || id.is_number_integer(), "an id is a text or a number");
      said["id"] = id;
      const ChainJob job(request, stage, text, stop);
      if (link) link->wait_up(up_wait);
      const Answer a = driver.generate(job.tokens, job.config);
      if (a.end == Answer::End::kFailed) {
        said["error"] = link::code_name(a.code), said["why"] = a.why;
      } else {
        if (job.chat) said["text"] = text->read({a.tokens.begin(), a.tokens.end()});
        said["ids"] = a.tokens;
        said["digests"] = Json::array();
        for (const auto& p : a.picks) said["digests"].push_back(p.digest);
        said["end"] = a.end == Answer::End::kStop ? "stop" : "max_new";
        said["prefill_ms"] = a.prefill_ms, said["decode_ms"] = a.decode_ms;
      }
    } catch (const std::exception& e) {
      said = Json{{"id", said["id"]}, {"error", "bad_job"}, {"why", e.what()}};
    }
    lines.say(said);
  }
}
}  // namespace ragon::advisor::packed
