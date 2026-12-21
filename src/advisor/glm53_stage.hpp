// GLM-5.3-Flash as one stage of the advisor pair (advisor/pair.hpp): a stage's weights and model on this box's GPU,
// one Glm53Session per conversation. A row is the stream tensor of one position, [4][4096] BF16 (32,768 bytes), sent
// as is. The head runs on the last row of a run only, or on every row of a drafted batch: the logits of the other
// prefill rows decide nothing, and one row of 154,880 F32 logits is 0.6 MB where a 1,024-row chunk's would be 634 MB.
// With `draft` > 0 (speculation) every stage keeps what dropping a drafted batch's rejected rows needs, and the last
// stage also loads the draft layer and drafts `draft` tokens after each answer.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "advisor/pair.hpp"

namespace ragon {
class Glm53Model;
class Glm53Weights;
struct Glm53Session;
}  // namespace ragon

namespace ragon::advisor {

class Glm53StageModel final : public StageModel {
 public:
  // Loads layers [first, last] (inclusive, as the tool's --layers) of the checkpoint in `dir`: the embedding when
  // first is 0, the head when last is the model's last layer.
  Glm53StageModel(const std::string& dir, int first, int last, int max_chunk, int max_context, int draft = 0);
  // The device bytes the same stage plans to hold with `sessions` conversations open, from the checkpoint's headers
  // before anything loads: the weights' blocks and the load's staging, the model's scratch, the sessions, the rows.
  static size_t plan_bytes(const std::string& dir, int first, int last, int max_chunk, int max_context, int sessions,
                           int draft = 0);
  ~Glm53StageModel() override;

  uint32_t row_bytes() const override { return row_bytes_; }
  uint32_t max_rows() const override { return max_rows_; }
  bool has_embed() const override { return embed_; }
  bool has_head() const override { return head_; }
  uint64_t max_context() const override { return uint64_t(max_context_); }
  void open(uint32_t session) override;
  void close(uint32_t session) override;
  bool knows(uint32_t session) const override { return sessions_.count(session) != 0; }
  uint64_t position(uint32_t session) const override;
  void run_tokens(uint32_t session, const uint32_t* tokens, uint32_t n) override;
  void run_rows(uint32_t session, const uint8_t* rows, uint32_t n) override;
  void read_rows(uint8_t* rows) override;
  std::vector<Pick> picks(uint32_t n) override;
  void rewind(uint32_t session, uint64_t pos) override;
  void draft(uint32_t session, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) override;

  int layers() const;  // the model's layer count
  size_t session_bytes() const;

 private:
  Glm53Session& session(uint32_t id);
  void check_room(const Glm53Session& s, uint32_t n) const;
  std::unique_ptr<Glm53Weights> w_;
  std::unique_ptr<Glm53Model> m_;
  std::map<uint32_t, std::unique_ptr<Glm53Session>> sessions_;
  uint32_t row_bytes_ = 0, max_rows_ = 0;
  int max_context_ = 0, vocab_ = 0;
  bool embed_ = false, head_ = false;
  void* streams_ = nullptr;  // [max_rows][4][4096] BF16
  int* tokens_ = nullptr;    // [max_rows]
  float* logits_ = nullptr;  // [draft + 1][vocab]
  void* hidden_ = nullptr;   // [max_rows][4096] BF16: the final hidden the draft layer reads
  int draft_ = 0;
  uint32_t last_n_ = 0;
  std::vector<float> host_logits_;
};

}  // namespace ragon::advisor
