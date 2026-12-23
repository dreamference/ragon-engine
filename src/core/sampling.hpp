// Sampling on the host: one row of logits to one token, with the finiteness guard. No CUDA here, so it is
// tested without a GPU (tests/sampling_tests.cpp).
#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>

namespace ragon {

struct SamplingParams {
  float temperature = 1.0f;  // 0 = greedy
  int top_k = 20;
  float top_p = 0.95f;
  float min_p = 0.f;
  float presence_penalty = 0.f;
  float repetition_penalty = 1.f;
  uint64_t seed = 0;  // 0 = random
};

// Logits that are not all finite (NaN or inf) mean the forward pass went wrong. Sampled anyway, they gave
// token 0 ('!') over and over, or a uniform draw streamed as a healthy answer (sglang#33187, vllm#53305);
// the request must end with an error instead.
class NonFiniteLogits : public std::runtime_error {
 public:
  NonFiniteLogits() : std::runtime_error("the model produced non-finite logits (NaN or inf); the request was stopped") {}
};

bool all_finite(std::span<const float> values);
// Throws NonFiniteLogits unless every logit is finite.
void require_finite(std::span<const float> logits);
// The same for topk_rows' result copied to the host (`vals` and `ids`, row by row). The kernel skips NaN,
// so a row with no finite logit comes back as -FLT_MAX with an id past the vocabulary; an inf is kept.
// Both are caught here. A row with only some NaN logits is not: that needs a scan on the device.
void require_finite_topk(std::span<const float> vals, std::span<const int> ids, int vocab);
// The same for one row of kernels::topk_rows_masked: its valid entries come first, then empty ones
// (-FLT_MAX, 0x7fffffff) where the mask allowed fewer than K ids. Returns how many are valid (at least one).
int require_finite_topk_masked(std::span<const float> vals, std::span<const int> ids, int vocab);
// A token the grammar refuses, or a mask that allows none: the request ends with an error.
class ConstraintError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Banned ids: tokens a request's output never holds (with thinking off, the two reasoning tags). Every choice skips
// them, so the best allowed token takes their place and the answer goes on. Only the ids are banned: the model can
// still spell the same letters from other tokens. Logprobs come from the raw row and never see the ban.
constexpr size_t kMaxBanned = 2;
// Takes the banned ids out of a top-K result on the host: each of the `rows` rows holds `fetched` entries (descending),
// and its first K allowed ones move to row r's place at r * K, in the same arrays. With `fetched` at least K plus the
// number of banned ids that is the top K of the row without them, so the GPU's kernel and the draw stay the same with
// and without a ban. A row that runs short (a grammar allowed fewer ids) ends in topk_rows_masked's empty entries. A
// banned id with a non-finite logit stays, for the finiteness checks to find.
void drop_banned(float* vals, int* ids, int rows, int fetched, int K, std::span<const int> banned);

// Picks the next token from one row of logits. Presence and repetition penalties apply once to each
// distinct token of `output`, the tokens the request has generated so far: like production, they never
// count the prompt (sglang#41124). Then greedy (temperature <= 0, ties to the lower id), or temperature,
// top-k, top-p and min-p and a draw from `rng`. Throws NonFiniteLogits if any logit is NaN or inf.
// Never one of the `banned` ids.
int sample_logits(std::span<const float> logits, const SamplingParams& p, std::span<const int> output,
                  std::mt19937_64& rng, std::span<const int> banned = {});
// The same under a token mask (structured output): bit id%32 of mask[id/32] set means the grammar allows id. The
// others are skipped while the top k is selected, after the penalties, so the draw is sample_logits' draw over the
// allowed ids only. Throws ConstraintError when the mask allows no id. Logprobs never see the mask.
int sample_logits_masked(std::span<const float> logits, const SamplingParams& p, std::span<const int> output,
                         std::mt19937_64& rng, const int32_t* mask, std::span<const int> banned = {});
inline bool mask_allows(const int32_t* mask, int id) { return (uint32_t(mask[id >> 5]) >> (id & 31)) & 1u; }

// sample_logits' draw, from a row's top k values (descending) and their ids, for a temperature above zero and no
// penalties: the same token from the same generator, so a row sampled from its top k on the GPU is one sampled from
// all its logits (Engine::step_batch), unless values are equal: the two orders of equal values differ, and with them
// which ids top-k and top-p keep.
int sample_topk(std::span<const float> vals, std::span<const int> ids, const SamplingParams& p, std::mt19937_64& rng);

}  // namespace ragon
