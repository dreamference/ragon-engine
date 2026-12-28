// GLM-5.3-Flash as one stage of the advisor pair (advisor/pair.hpp): a stage's weights and model on this box's GPU,
// one Glm53Session per conversation. A row is the stream tensor of one position, [4][4096] BF16 (32,768 bytes), sent
// as is. The head runs on the last row of a run only, or on every row of a drafted batch: the logits of the other
// prefill rows decide nothing, and one row of 154,880 F32 logits is 0.6 MB where a 2,048-row chunk's would be 1.3 GB.
// With `draft` > 0 (speculation) every stage keeps what dropping a drafted batch's rejected rows needs, and the last
// stage also loads the draft layer and drafts `draft` tokens after each answer.
#pragma once

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "advisor/pair.hpp"
#include "backend/device_blocks.hpp"
#include "backend/runtime.hpp"
#include "core/glm53_config.hpp"

namespace ragon {
class Glm53Model;
class Glm53Weights;
struct Glm53Session;
}  // namespace ragon

namespace ragon::advisor {

class Glm53StageModel : public StageModel {
 public:
  // Loads layers [first, last] (inclusive, as the tool's --layers) of the checkpoint in `dir`: the embedding when
  // first is 0, the head when last is the model's last layer; its BF16 matrices in `format`.
  // `reuse`: a context reuse store will be made on it; a drafting stage then keeps what a restore replays.
  // `sessions`: the conversations it can hold open. Rule: the stage takes their memory here, once, and an OPEN takes
  // none: 0.7 GB asked of a full box while it serves can make the kernel hold back 3 GiB more for a time (a raised low
  // watermark), which MemAvailable shows as used. An OPEN past them is refused as memory that ran out.
  Glm53StageModel(const std::string& dir, int first, int last, int max_chunk, int max_context,
                  Glm53WeightFormat format, int index = -1, const std::vector<std::string>& local_shards = {},
                  int draft = 0, bool reuse = false, int sessions = 1);
  // Check that this process owns exactly its declared slice of the shared manifest.
  static void check_split(int layers, const std::vector<int>& cuts, int stage, int first, int last);
  // The device bytes the same stage plans to hold with `sessions` conversations open, from the checkpoint's headers
  // before anything loads: the weights' blocks and the load's staging, the model's scratch, the sessions, the rows.
  // A context reuse store's region is added by the caller (StageStart::plan).
  static size_t plan_bytes(const std::string& dir, int first, int last, int max_chunk, int max_context, int sessions,
                           Glm53WeightFormat format, int index = -1, const std::vector<std::string>& local_shards = {},
                           int draft = 0, bool reuse = false);
  // What the GPU runtime takes beside `device` bytes of the stage's allocations (gpu::runtime_bytes).
  static size_t runtime_bytes(size_t device);
#ifdef _WIN32
  // The adapter's dedicated memory in MiB, free of every process's use and in total; -1 when it cannot be read.
  static void dedicated_memory(long* free_mb, long* total_mb);
#endif
  ~Glm53StageModel() override;

  uint32_t row_bytes() const override { return row_bytes_; }
  uint32_t max_rows() const override { return max_rows_; }
  // Six pieces, two of each of three other conversations, can stand before a decode step, whose answer is due in 30 s.
  uint32_t shared_rows() const override { return std::min(max_rows_, 512u); }
  bool has_embed() const override { return embed_; }
  bool has_head() const override { return head_; }
  // The drafts a step it was loaded for (--draft): the logits and rewind room are sized for draft + 1 rows, and only
  // the last stage with draft > 0 loads the draft layer.
  uint32_t max_draft() const override { return head_ && draft_ > 0 ? uint32_t(draft_) : 0; }
  uint64_t max_context() const override { return uint64_t(max_context_); }
  uint32_t vocab() const override { return uint32_t(vocab_); }
  void open(uint32_t session) override;
  const char* close(uint32_t session) override;
  void settle() override;
  void end(uint32_t session) override;
  bool knows(uint32_t session) const override { return sessions_.count(session) != 0; }
  uint64_t position(uint32_t session) const override;
  void run_tokens(uint32_t session, const uint32_t* tokens, uint32_t n) override;
  void run_rows(uint32_t session, const uint8_t* rows, uint32_t n) override;
  void read_rows(uint8_t* rows) override;
  std::vector<Pick> picks(uint32_t n) override;
  void rewind(uint32_t session, uint64_t pos) override;
  void draft(uint32_t session, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) override;

  // Context reuse (advisor/reuse.hpp). A position's cache: per DSA layer its latent [512] and, at the last position of
  // a group of index_kpool, the group's pooled indexer key [128] (a restore takes each group's key from the node that
  // holds the group's last position, so a prefix that ends inside a group never mixes two prompts' keys). The state:
  // per KDA layer its state and conv windows, per DSA layer its unfinished group's tail. Taken only at multiples of
  // index_kpool, where no group is unfinished.
  // With the draft layer its cache is stored like a DSA layer's, but row p under position p + index_kpool: the row also
  // reads the token at p + 1, so under p it could serve a prompt that parts from the stored one right there. The shift
  // is a whole group, so the groups' keys keep their place. The state then ends with the final hidden of the last
  // index_kpool rows; a restore runs the draft layer over them with the new prompt's tokens.
  // A stage cut inside the KDA layers keeps no per-position cache (0 bytes): its states carry everything.
  // The sizes are worked out from the config when reuse asks for them, so a stage without reuse does no reuse work.
  size_t reuse_kv_bytes() const override;
  size_t reuse_state_bytes() const override;
  uint32_t reuse_align() const override;
  void* reuse_region(size_t bytes) override;
  void reuse_store_kv(uint32_t session, void* buf, int buf_start, int buf_len, int from, int to) override;
  bool reuse_complete(uint32_t session) const override;
  void reuse_store_state(uint32_t session, void* dst) override;
  void reuse_restore(uint32_t session, const std::vector<PrefixKvTree::Segment>& segments, int n, const void* state,
                     const std::vector<uint32_t>& prompt) override;

  int layers() const;  // the model's layer count
  size_t session_bytes() const;

 protected:
  Glm53Session& session(uint32_t id);

 private:
  void put_back(uint32_t id);  // the conversation ends and its memory is idle; an unknown one is ignored
  // The same for one that nobody waits for: waits for its work as well and takes what that failed with, or the next
  // request would meet it.
  gpu::Error release(uint32_t id);
  void check_room(const Glm53Session& s, uint32_t n) const;
  std::unique_ptr<Glm53Weights> w_;
  std::unique_ptr<Glm53Model> m_;
  std::map<uint32_t, std::unique_ptr<Glm53Session>> sessions_;  // the open ones
  std::vector<std::unique_ptr<Glm53Session>> idle_;              // the others' memory; room for all of them
  uint32_t row_bytes_ = 0, max_rows_ = 0;
  int max_context_ = 0, vocab_ = 0;
  bool embed_ = false, head_ = false;
  gpu::DeviceBlocks rows_;  // holds the four below
  void* streams_ = nullptr;  // [max_rows][4][4096] BF16
  int* tokens_ = nullptr;    // [max_rows]
  float* logits_ = nullptr;  // [draft + 1][vocab]
  void* hidden_ = nullptr;   // [max_rows][4096] BF16: the final hidden the draft layer reads
  int draft_ = 0;
  uint32_t last_n_ = 0;
  std::vector<float> host_logits_;
  // Context reuse: the layer counts and byte sizes of this stage's cache and state.
  struct ReuseSizes {
    int kda = 0, dsa = 0, draft = 0;  // draft: 1 with the draft layer, whose cache follows the DSA layers'
    uint32_t kpool = 1;
    size_t latent_row = 0, key_row = 0, kda_state = 0, kda_conv = 0, dsa_tail = 0, hidden = 0;
  };
  ReuseSizes reuse_sizes() const;
  // Copies what `buf` (buf_len positions from buf_start) holds of positions [from, to), every cached layer's rows and
  // group keys: out of the session's caches (store) or into them.
  void reuse_copy(const ReuseSizes& z, Glm53Session& s, uint8_t* buf, int buf_start, int buf_len, int from, int to,
                  bool store);
  void* reuse_region_ = nullptr;  // the reuse store's region, freed with the stage
};

}  // namespace ragon::advisor
