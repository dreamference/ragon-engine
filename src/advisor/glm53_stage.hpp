// GLM-5.3-Flash as one stage of the advisor pair (advisor/pair.hpp): a stage's weights and model on this box's GPU,
// one Glm53Session per conversation. A row is the stream tensor of one position, [4][4096] BF16 (32,768 bytes), sent
// as is. The head runs on the last row of a run only: the logits of the other prefill rows decide nothing, and one
// row of 154,880 F32 logits is 0.6 MB where a 1,024-row chunk's would be 634 MB.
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
  Glm53StageModel(const std::string& dir, int first, int last, int max_chunk, int max_context);
  // The device bytes the same stage plans to hold with `sessions` conversations open, from the checkpoint's headers
  // before anything loads: the weights' blocks and the load's staging, the model's scratch, the sessions, the rows,
  // and the context reuse store's region (`reuse_bytes`, 0 without reuse).
  static size_t plan_bytes(const std::string& dir, int first, int last, int max_chunk, int max_context, int sessions,
                           size_t reuse_bytes = 0);
  ~Glm53StageModel() override;

  uint32_t row_bytes() const override { return row_bytes_; }
  uint32_t max_rows() const override { return max_rows_; }
  bool has_embed() const override { return embed_; }
  bool has_head() const override { return head_; }
  void open(uint32_t session) override;
  void close(uint32_t session) override;
  bool knows(uint32_t session) const override { return sessions_.count(session) != 0; }
  uint64_t position(uint32_t session) const override;
  void run_tokens(uint32_t session, const uint32_t* tokens, uint32_t n) override;
  void run_rows(uint32_t session, const uint8_t* rows, uint32_t n) override;
  void read_rows(uint8_t* rows) override;
  Pick pick() override;

  // Context reuse (advisor/reuse.hpp). A position's cache: per DSA layer its latent [512] and, at the last position of
  // a group of index_kpool, the group's pooled indexer key [128] (a restore takes each group's key from the node that
  // holds the group's last position, so a prefix that ends inside a group never mixes two prompts' keys). The state:
  // per KDA layer its state and conv windows, per DSA layer its unfinished group's tail. Taken only at multiples of
  // index_kpool, where no group is unfinished.
  size_t reuse_kv_bytes() const override { return size_t(dsa_layers_) * (latent_row_ + key_row_); }
  size_t reuse_state_bytes() const override {
    return size_t(kda_layers_) * (kda_state_ + kda_conv_) + size_t(dsa_layers_) * dsa_tail_;
  }
  uint32_t reuse_align() const override { return kpool_; }
  void* reuse_region(size_t bytes) override;
  void reuse_store_kv(uint32_t session, void* buf, int buf_start, int buf_len, int from, int to) override;
  void reuse_store_state(uint32_t session, void* dst) override;
  void reuse_restore(uint32_t session, const std::vector<PrefixKvTree::Segment>& segments, int n,
                     const void* state) override;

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
  float* logits_ = nullptr;  // [vocab]
  uint32_t last_n_ = 0;
  std::vector<float> host_logits_;
  // Context reuse: the layer counts and byte sizes above, and the region (freed with the stage).
  int kda_layers_ = 0, dsa_layers_ = 0;
  uint32_t kpool_ = 1;
  size_t latent_row_ = 0, key_row_ = 0, kda_state_ = 0, kda_conv_ = 0, dsa_tail_ = 0;
  void* reuse_region_ = nullptr;
};

}  // namespace ragon::advisor
