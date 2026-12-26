// The pair tool's run record (tools/ragon_glm53_pair.cpp): every answer line carries the identity of the run that
// made it, and a run resumes only into an --out written by the same identity. Engine layer, host only, so the
// rules are tested without weights (tests/pair_tests.cpp).
//
// The identity is what decides the tokens: the binary (sha256 of the executable: a rebuild after a fix changes it),
// the checkpoint (its revision file and a digest of its configs, index and weight file sizes), the cut and layer
// count, how the BF16 matrices are held, the stop set and the prefill chunk. Per answer: max_new and the sha256 of the
// prompt's token ids (the chat template's render, build_prompts.py's ids_sha256). A rerun after a fix, a new cut, another checkpoint or another
// --max-new is refused instead of keeping the old answers, which rung f would otherwise judge.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <istream>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "advisor/pair.hpp"
#include "core/glm53_config.hpp"

namespace ragon::advisor {

struct PairJob {
  std::string id, effort;
  std::vector<uint32_t> tokens;
  uint32_t max_new = 0;
  std::string want_sha256;  // the reference's ids_sha256 of this render; "" when the prompt file has none
  // The probe's forced answer prefix (forced_jobs), possibly empty (a divergence at the answer's first token: the
  // probe is then one free step); none in a free run.
  std::optional<std::vector<uint32_t>> forced;
};

// The forced-prefix probe's jobs (ragon-glm53-pair --force FILE, rung f's f5): each line {"prompt_id", "effort",
// "prefix": [ids]} keeps the job it names with forced = prefix and max_new = prefix + 1, so the answer's last pick is
// the engine's choice after the prefix; jobs no line names are dropped. An empty prefix is one free step (7 of the 54
// provisional f5 items diverge at the answer's first token). Throws std::invalid_argument naming a line that names no
// job or names one twice.
std::vector<PairJob> forced_jobs(const std::vector<PairJob>& jobs, std::istream& force);

// A probe job's answer line also carries "forced" (the prefix length) and "picks" (the pick at every position; the
// last is the engine's choice after the prefix), whatever the prefix length; a free run's line gets neither.
void add_probe_fields(nlohmann::ordered_json& line, const PairJob& job, const std::vector<uint32_t>& picks);

// An argument no stage tool takes: exit 64, before anything loads.
struct Usage : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The value of `option` as a whole number from 0 to `most`; throws Usage for any other text, where a plain conversion
// takes 4294967297 as 1 and 5x as 5.
uint32_t whole_number(const std::string& option, const std::string& value, uint32_t most);

// The arguments both stage tools read (ragon-glm53-pair, ragon-mac-stage): the non-empty parts of `s` between `sep`;
// [HOST:]PORT; and --tokens "IDS[;IDS...]" as the prompts t0, t1, ... token_jobs throws Usage for an id that 32 bits do
// not hold (4294967297 would be answered as id 1), for a prompt without ids and for no prompt.
std::vector<std::string> split(const std::string& s, char sep);
void host_port(const std::string& s, std::string* host, uint16_t* port);
std::vector<PairJob> token_jobs(const std::string& prompts, uint32_t max_new);

// A conversation's token ids at a reasoning effort, by the model's chat template and tokenizer. They are the frontend's,
// a layer above this one, so the programs hand them in (tokenizer/chat_prompt.hpp).
using PromptIds = std::function<std::vector<uint32_t>(
    const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools, const std::string& effort)>;

// The prompts of a --prompts file, {"id", "messages"[, "tools"][, "render"]} a line, each at every one of `efforts`; with
// `only` those ids alone. max_new 0 is the reference's max_tokens: 2,048 at low, 4,096 at any other.
std::vector<PairJob> prompt_jobs(const std::string& path, const std::vector<std::string>& efforts,
                                 const std::vector<std::string>& only, uint32_t max_new, const PromptIds& ids);

// The stop set: generation_config.json's eos_token_id (GLM-5.3-Flash: 154820, 154827, 154829), else config.json's.
std::vector<uint32_t> stop_set(const std::string& dir);

// The running program's file: the driver records its digest and peers compare it at HELLO.
std::filesystem::path image_path();

// The JSON line of one answer: the job, its run and the prompt's hash, then the tokens with each pick's gap and digest and
// the timings; for a failed answer "error" (the link's code) and "why" instead.
nlohmann::ordered_json answer_line(const PairJob& job, const nlohmann::ordered_json& run, const Answer& r);

// How long a streaming stage 0 puts up with a caller that is there but does not read.
struct StreamLimits {
  // What may wait for the caller. The largest answer at the default 65,536-token context is under 4 MiB, ids and record
  // together, so one whole answer always fits, read or not.
  size_t bytes = 0;
  // How long the caller may take nothing at all while the program can do nothing but wait for it. A page is 1,000 ids,
  // so a caller is cut only below 4 ids a second: slower than people read.
  std::chrono::milliseconds stall{};
};
// 8 MiB and 5 minutes. In a file of its own (stream_limits.cpp): the commands' tests link a shorter wait in its place.
StreamLimits stream_limits();

// Stage 0's stdout for a caller that reads an answer while it is computed (RAGON_ADVISOR_STREAM_IDS=1 and no --out):
// each token's id on a line of its own as soon as it is chosen, then the answer's line, whose ids are exactly those.
//
// The lines are written by a thread of their own, a page at a time, so a caller that reads slowly holds up no token: they
// wait here, a few bytes an id. The program waits for the caller in two places only: in finish(), when every conversation
// is closed, and before a line when StreamLimits::bytes wait already. Either wait lasts as long as the caller goes on
// taking pages, so one that reads at all gets every line in order. One that takes none for StreamLimits::stall is given
// up: the run is over, and what is not written is lost.
//
// When the caller is gone or given up, token() throws, by which the driver fails the answer and the next stage drops the
// conversation, and line() returns false. After a failed answer the run must end: its ids are out without a line, and the
// next answer's would read as more of them.
class AnswerStream {
 public:
  // The stream on `out` if the caller asked for one, else none: then nothing here runs and the program writes as ever.
  // A caller given up ends the process with the reason on stderr and exit code 3, whatever is still alive in it: a write
  // to a full pipe cannot be called back, and returning from main would wait for it. The system frees the model and
  // closes the link.
  static std::unique_ptr<AnswerStream> asked(std::ostream& out, bool to_file, const std::string& program);
  // `give_up` is called by finish() while the writer is stuck in a write. If it returns, that write must come to an end.
  AnswerStream(std::ostream& out, std::function<void()> give_up, StreamLimits limits = stream_limits());
  ~AnswerStream() { finish(); }
  void token(uint32_t id);  // GenerateConfig::on_token; throws std::runtime_error when nobody reads any more
  bool line(const std::string& text);  // false: nobody reads any more
  bool finish();  // returns when all is written, or false: the caller was gone or given up before the end

 private:
  void write();
  // Waits until at most `most` bytes wait, or the caller is gone. False: it took nothing for the length of a stall.
  bool down_to(size_t most, std::unique_lock<std::mutex>& lock);
  std::ostream& out_;
  const std::function<void()> give_up_;
  const StreamLimits limits_;
  std::mutex mu_;
  std::condition_variable ready_, taken_;
  std::string pending_;
  size_t waiting_ = 0;    // bytes not yet taken: pending_ and the rest of what the writer holds
  uint64_t written_ = 0;  // pages taken
  bool ended_ = false, gone_ = false, given_up_ = false;
  std::thread writer_;
};

std::string sha256_hex(const std::string& bytes);

// sha256 (hex) of the ids as Python's json.dumps writes them ("[1, 2, 3]"), build_prompts.py's ids_sha256.
std::string ids_sha256(const std::vector<uint32_t>& ids);

// sha256 (hex) of a file's bytes; throws if it cannot be read.
std::string file_sha256(const std::filesystem::path& path);

// "id effort" of every job whose render differs from the reference's hash (jobs without a hash are not judged).
std::vector<std::string> render_mismatches(const std::vector<PairJob>& jobs);

// Throws RunMismatch if there is one: the count, the first and `advice`.
void check_renders(const std::vector<PairJob>& jobs, const std::string& advice = "");

// The checkpoint as the run identity names it: {"revision": the first line of DIR.revision or "", "digest": FNV-1a
// 64 over config.json, generation_config.json, model.safetensors.index.json and every *.safetensors file's name and
// size}. Cheap (no weight is read) and equal on two boxes that hold the same download.
nlohmann::ordered_json checkpoint_identity(const std::string& dir);

struct StageCheckpoint {
  nlohmann::ordered_json identity;
  // Empty selects the ordinary full-checkpoint loader. Partial stores map only their own shards.
  std::vector<std::string> shards;
};

// A pack manifest may live outside the stage store. The whole-model metadata identifies the run.
StageCheckpoint stage_checkpoint(const std::string& dir, int stage, const std::filesystem::path& manifest = {});

// What both stages of a pair must agree on besides the binary, one value each from the same option on both boxes.
struct PairSettings {
  nlohmann::ordered_json ckpt;  // checkpoint_identity
  int cut = 0, layers = 0;      // stage 1's first layer; the model's layer count
  std::vector<int> stage_cuts;  // --stage-cuts: every stage's first layer from stage 1 on; empty for the Spark pair
  Glm53WeightFormat weights = kGlm53DefaultWeights;
  uint32_t chunk = 0;           // the prefill chunk
  size_t reuse_bytes = 0;       // context reuse's budget, 0 without it
};

// HELLO's manifest: the link refuses a peer whose manifest differs, so a pair with mixed settings never starts. The
// weights are always named. With reuse (it changes the OPEN's exchange, pair.hpp) its stride is too, and the chunk: a
// stored point is only right for runs with its chunk history. The budget may differ. With --stage-cuts every cut is
// named, and the chunk, which the stages must share before the driver pipelines the prefill.
std::string link_manifest(const PairSettings& s);

// The run identity's settings: every key a resumed --out must match (the tool adds its stop set and force file).
nlohmann::ordered_json run_identity(const PairSettings& s, const std::string& build_sha256);

// A line of an earlier --out that the current run refuses to resume from.
struct RunMismatch : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The run's --out: `file` appends to it and keeps it locked until the last copy of the pointer goes, `text` is all it
// held when it was locked.
struct AnswerFile {
  std::shared_ptr<std::FILE> file;
  std::string text;
};

// Taken before the model loads. Throws RunMismatch when another run holds the file: that run's answers would be appended
// after this run read it, so the two would mix. Throws when the file cannot be read to its end, also if it could be
// written: its answers may be another run's.
AnswerFile open_answers(const std::string& path);

struct Answered {
  std::string prompt_sha256;
  uint32_t max_new = 0;
};
using AnsweredMap = std::map<std::pair<std::string, std::string>, Answered>;

// A run's --out with the answers it already has.
struct ResumedAnswers {
  std::shared_ptr<std::FILE> file;
  AnsweredMap done;
};

// open_answers for `run`, before the model loads. Throws RunMismatch when the file holds an answer of another run, or one
// of these jobs with another prompt or limit.
ResumedAnswers resume_answers(const std::string& path, const nlohmann::ordered_json& run, const std::vector<PairJob>& jobs);

// The answers of an earlier --out. Throws RunMismatch at the first line whose "run" differs from `run` (or has none:
// a file from before the run record), naming the differing key.
AnsweredMap read_answered(std::istream& in, const nlohmann::ordered_json& run);

// True if `job` is already in `done` with the same prompt ids and max_new; throws RunMismatch if it is there with
// other ones (the prompt file or --max-new changed between the runs).
bool already_answered(const AnsweredMap& done, const PairJob& job);

}  // namespace ragon::advisor
