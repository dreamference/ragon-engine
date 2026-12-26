// What a stage's program says, on stdout (answers) and stderr (messages): ragon-glm53-pair and ragon-mac-stage.
//
// One rule: nothing that is written stands between a reader that is lost and the release of the model and the link. So no
// line is written by the thread that computes. Each output has a queue of limited size, a thread that writes it and a
// thread that watches the reader, and the program ends by itself when the reader of its answers takes nothing for
// StreamLimits::stall. At the end the model and the link go first and only then is a slow reader waited for.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <string_view>
#include <thread>

namespace ragon::advisor {

// How long a stage's program puts up with a caller that is there but does not read.
struct StreamLimits {
  // What may wait for the caller; only one message that is larger than this by itself may wait on top of it (offer). The
  // largest answer at the default 65,536-token context is under 4 MiB, ids and record together, so one whole answer
  // always fits, read or not.
  size_t bytes = 0;
  // How long the caller may take not one byte while something waits for it.
  std::chrono::milliseconds stall{};
};
// 8 MiB and 5 minutes. In a file of its own (stream_limits.cpp): the commands' tests link a shorter wait in its place.
StreamLimits stream_limits();

// What the system tells about the far end of an output. Without either, a reader is seen to read when a write returns.
struct ReaderView {
  // The bytes written that the reader has not taken. A pipe on Linux has room again only when a whole page is read, so a
  // reader that takes 100 bytes at a time shows here and not in the writes.
  std::function<size_t()> unread;
  // The most to write at once so that the write returns as soon as the reader has taken something.
  std::function<size_t()> piece;
};
// For std::cout and std::cerr where they are pipes. Linux counts the unread bytes. macOS and Windows do not tell them, but
// there a write of one byte returns when one byte is read, so a full pipe gets single bytes.
ReaderView reader_view(const std::ostream& out);

// The queue of one output. Its lines arrive whole and in order at a reader that reads at all, however little at a time.
class AnswerStream {
 public:
  // `give_up` is called once, by the watching thread, when the reader took nothing for a stall. For the destructor to
  // return, the write that is stuck must have come to an end by then.
  AnswerStream(std::ostream& out, std::function<void()> give_up, StreamLimits limits = stream_limits(), ReaderView view = {});
  ~AnswerStream();
  AnswerStream(const AnswerStream&) = delete;
  AnswerStream& operator=(const AnswerStream&) = delete;

  // GenerateConfig::on_token: the id on a line of its own. Throws std::runtime_error when nobody reads any more, by which
  // the driver fails the answer and the next stage drops the conversation.
  void token(uint32_t id);
  // Waits for room where the queue is full. False: nobody reads any more.
  bool line(std::string_view text);
  // The same without waiting: a line that finds no room is left out, and false. One that is larger than the limit would
  // never find room, so it is taken unless more than the limit waits already: at most the limit and one such line wait.
  // Only such a line needs memory; without it the line is left out too. Throws nothing.
  bool offer(std::string_view text) noexcept;
  // How many lines offer() left out.
  size_t left_out();
  // Returns when all is written, or false: the reader was gone or given up before the end.
  bool finish();
  const std::atomic<bool>& reader_gone() const { return gone_; }

 private:
  bool put(std::string_view text, bool wait);
  bool grow(size_t size);  // false: no memory, and nothing changed
  void write();
  void watch();
  std::ostream& out_;
  const std::function<void()> give_up_;
  const StreamLimits limits_;
  const ReaderView view_;
  std::mutex mu_;
  std::condition_variable changed_;
  size_t size_;                         // of the ring: limits_.bytes, or more once a larger line was offered
  std::unique_ptr<char[]> ring_;        // never touched before it is needed
  size_t head_ = 0, waiting_ = 0;       // the bytes not yet written: where they start in the ring, and how many
  uint64_t written_ = 0;                // writes that returned
  size_t left_out_ = 0;
  std::atomic<bool> gone_{false};
  bool ended_ = false, lost_ = false, given_up_ = false;
  std::thread writer_, watcher_;
};

// Both outputs of a stage's program.
class StageOutput {
 public:
  static constexpr int kLostExit = 3;

  StageOutput(std::string program, std::ostream& out, std::ostream& err);

  // Whether the caller asked for each token's id as it is chosen (RAGON_ADVISOR_STREAM_IDS=1). A file is for whole answers.
  static bool ids_asked(bool to_file);
  void token(uint32_t id) { out_.token(id); }
  const std::atomic<bool>& reader_gone() const { return out_.reader_gone(); }
  // An answer's line on stdout. False: nobody reads any more, and the run must end.
  bool answer(const std::string& line) { return out_.line(line); }
  // A line on stderr. It never waits and never throws: with 8 MiB of messages unread, or without memory for a line larger
  // than that, it is left out, and end() says how many were. A failed answer's record, which holds the prompt's id of any
  // length, reaches a caller that reads.
  void note(std::string_view line) noexcept { err_.offer(line); }
  // The last call, when the model and the link are gone: waits until all is read. Returns the program's exit code, kLostExit
  // in place of `code` when an answer did not reach its reader. What it says itself needs no memory.
  int end(int code);

 private:
  const std::string program_;
  AnswerStream out_, err_;
};

}  // namespace ragon::advisor
