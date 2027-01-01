// The two packed halves over the stage link: who may meet, and the lines a stage reads and writes while it is loaded.
#pragma once
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <list>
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

// The reader owns stdin. The calling thread owns the model and takes one request at a time.
class ChainQueue {
 public:
  struct Request {
    Json id;
    std::string line;
    std::atomic<bool> cancelled{false};

    // The string object includes its inline buffer. Only separately allocated capacity adds to the node's size.
    static size_t storage(const std::string& value) {
      std::less<const void*> before;
      if (!before(value.data(), &value) && before(value.data(), &value + 1)) return 0;
      return value.capacity() + 1;
    }

    size_t bytes() const {
      return sizeof(Request) + 2 * sizeof(void*) + storage(line) +
             (id.is_string() ? sizeof(std::string) + storage(id.get_ref<const std::string&>()) : 0);
    }
  };

  ChainQueue(size_t most, link::Link* link) : most_(most), link_(link) {}

  void read(std::istream& in, ChainLines& lines) {
    try {
      while (auto line = next_line(in, most_)) {
        Json id = nullptr;
        try {
          check(line->size() <= most_, "a job line is longer than " + std::to_string(most_) + " bytes");
          if (const auto request = nlohmann::ordered_json::parse(*line); request.contains("cancel")) {
            const Json target = request.at("cancel");
            check(request.size() == 1 && (target.is_string() || target.is_number_integer()),
                  "a cancel names one text or integer id");
            cancel(target);
            continue;
          } else {
            const auto& key = request.at("id");
            check(key.is_string() || key.is_number_integer(), "an id is a text or a number");
            id = key;
          }
          submit(id, std::move(*line));
        } catch (const std::exception& e) {
          lines.say({{"id", id}, {"error", "bad_job"}, {"why", e.what()}});
        }
      }
    } catch (...) {
      read_error_ = std::current_exception();
    }
    std::lock_guard lock(mu_);
    closed_ = true;
    ready_.notify_one();
  }

  Request* next() {
    std::unique_lock lock(mu_);
    ready_.wait(lock, [&] { return !jobs_.empty() || closed_; });
    return jobs_.empty() ? nullptr : &jobs_.front();
  }

  void finish(Json& reply) {
    std::lock_guard lock(mu_);
    if (jobs_.front().cancelled) {
      reply = {{"id", jobs_.front().id}, {"error", "cancelled"}, {"why", "cancelled"}};
    }
    jobs_.pop_front();
    if (!jobs_.empty()) waiting_bytes_ -= jobs_.front().bytes();
    room_.notify_one();
  }

  void check_input() const {
    if (read_error_) std::rethrow_exception(read_error_);
  }

 private:
  void submit(Json& id, std::string&& line) {
    line.shrink_to_fit();
    std::list<Request> incoming;
    incoming.emplace_back(std::move(id), std::move(line));
    const size_t cost = incoming.front().bytes();
    std::unique_lock lock(mu_);
    // Even a legal line larger than the waiting budget including overhead can run when it reaches the front.
    room_.wait(lock, [&] { return jobs_.empty() || cost <= most_ - waiting_bytes_; });
    if (!jobs_.empty()) waiting_bytes_ += cost;
    jobs_.splice(jobs_.end(), incoming);
    ready_.notify_one();
    if (waiting_bytes_ == most_) room_.wait(lock, [&] { return waiting_bytes_ < most_; });
  }

  void cancel(const Json& id) {
    // JSON's mixed signed/unsigned comparison can wrap. Keep a negative id distinct from a large unsigned id.
    auto negative = [](const Json& key) {
      return key.type() == Json::value_t::number_integer && key.get<int64_t>() < 0;
    };
    const bool sign = negative(id);
    std::lock_guard lock(mu_);
    for (auto& job : jobs_) {
      if (job.id != id || negative(job.id) != sign) continue;
      if (link_ && &job == &jobs_.front()) link_->cancel_wait_up(job.cancelled);
      else job.cancelled = true;
    }
  }

  const size_t most_;
  link::Link* link_;
  std::mutex mu_;
  std::condition_variable ready_, room_;
  std::list<Request> jobs_;  // the front belongs to the worker, the rest share one input line's byte limit
  size_t waiting_bytes_ = 0;
  bool closed_ = false;
  std::exception_ptr read_error_;
};

inline Json answer_job(const ChainQueue::Request& request, StageModel& stage, Driver& driver, link::Link* link,
                       const std::vector<uint32_t>& stop, const ChatText* text, link::Ms up_wait) {
  Json said{{"id", request.id}};
  if (request.cancelled) return said;  // finish() writes the cancellation, including one racing the final pick
  try {
    ChainJob job(nlohmann::ordered_json::parse(request.line), stage, text, stop);
    job.config.cancel = &request.cancelled;
    if (link) link->wait_up(up_wait, nullptr, job.config.cancel);
    if (request.cancelled) return said;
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
    said = {{"id", request.id}, {"error", "bad_job"}, {"why", e.what()}};
  }
  return said;
}

// A lost peer fails its answer only. The next job waits up to up_wait for the link.
inline void answer_jobs(StageModel& stage, link::Link* link, const std::vector<uint32_t>& stop, const ChatText* text,
                        std::istream& in, ChainLines& lines, link::Ms up_wait) {
  Driver driver(stage, link);
  ChainQueue queue(64 * stage.max_context(), link);
  std::thread reader([&] { queue.read(in, lines); });
  try {
    while (auto* request = queue.next()) {
      Json said = answer_job(*request, stage, driver, link, stop, text, up_wait);
      queue.finish(said);
      lines.say(said);
    }
  } catch (const std::exception& e) {
    last_words(std::string("packed advisor: ") + e.what() + "\n", 1);  // stdin can still be open
  }
  reader.join();
  queue.check_input();
}
}  // namespace ragon::advisor::packed
