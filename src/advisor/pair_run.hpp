// The pair tool's run record (tools/ragon_glm53_pair.cpp): every answer line carries the identity of the run that
// made it, and a run resumes only into an --out written by the same identity. Engine layer, host only, so the
// rules are tested without weights (tests/pair_tests.cpp).
//
// The identity is what decides the tokens: the binary (sha256 of the executable: a rebuild after a fix changes it),
// the checkpoint (its revision file and a digest of its configs, index and weight file sizes), the cut and layer
// count, the stop set and the prefill chunk. Per answer: max_new and the sha256 of the prompt's token ids (the chat
// template's render, build_prompts.py's ids_sha256). A rerun after a fix, a new cut, another checkpoint or another
// --max-new is refused instead of keeping the old answers, which rung f would otherwise judge.
#pragma once

#include <cstdint>
#include <istream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace ragon::advisor {

struct PairJob {
  std::string id, effort;
  std::vector<uint32_t> tokens;
  uint32_t max_new = 0;
  std::string want_sha256;  // the reference's ids_sha256 of this render; "" when the prompt file has none
};

// sha256 (hex) of the ids as Python's json.dumps writes them ("[1, 2, 3]"), build_prompts.py's ids_sha256.
std::string ids_sha256(const std::vector<uint32_t>& ids);

// sha256 (hex) of a file's bytes; throws if it cannot be read.
std::string file_sha256(const std::string& path);

// "id effort" of every job whose render differs from the reference's hash (jobs without a hash are not judged).
std::vector<std::string> render_mismatches(const std::vector<PairJob>& jobs);

// The checkpoint as the run identity names it: {"revision": the first line of DIR.revision or "", "digest": FNV-1a
// 64 over config.json, generation_config.json, model.safetensors.index.json and every *.safetensors file's name and
// size}. Cheap (no weight is read) and equal on two boxes that hold the same download.
nlohmann::ordered_json checkpoint_identity(const std::string& dir);

// A line of an earlier --out that the current run refuses to resume from.
struct RunMismatch : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Answered {
  std::string prompt_sha256;
  uint32_t max_new = 0;
};
using AnsweredMap = std::map<std::pair<std::string, std::string>, Answered>;

// The answers of an earlier --out. Throws RunMismatch at the first line whose "run" differs from `run` (or has none:
// a file from before the run record), naming the differing key.
AnsweredMap read_answered(std::istream& in, const nlohmann::ordered_json& run);

// True if `job` is already in `done` with the same prompt ids and max_new; throws RunMismatch if it is there with
// other ones (the prompt file or --max-new changed between the runs).
bool already_answered(const AnsweredMap& done, const PairJob& job);

}  // namespace ragon::advisor
