// Qwen3.8-Flash-Next's DeltaNet block on one of the advisor's Macs: the four residual streams of a token are normed and
// mixed into one row, the DeltaNet runs on it, and each stream takes its own share of the output. Below the block, one
// function an operator. All values are f32; the weights are read where the checkpoint's file puts them.
// Objective-C++ only: include it from .mm files.
#pragma once

#include <string>

#include "backend/metal/device.hpp"
#include "backend/metal/stage_buffers.hpp"

namespace ragon::metal::flash_next {

struct Shape {
  uint32_t D = 0, S = 0;         // a stream's width, streams a token
  uint32_t L = 0;                // rank of the mixing gate
  uint32_t Hk = 0, Hv = 0;       // key and value heads: Hv / Hk value heads read one key head
  uint32_t Dk = 128, Dv = 0;
  uint32_t conv() const { return 2 * Hk * Dk + Hv * Dv; }  // a row of q, k and v
  uint32_t values() const { return Hv * Dv; }
};

struct Matrix {
  View w, scales;  // scales: MXFP8 only
  uint32_t N = 0, K = 0;
  std::string name = "a matrix";  // for a refusal
};

// A session's state of one block, zero at its start.
struct State {
  View conv;  // [3][conv()], the last inputs of the taps, oldest first
  View S;     // [values()][Dk]
};

// The rows between the operators, for `rows` tokens a pass; one serves every block of a stage.
struct Scratch {
  Scratch(Queue& q, const Shape& s, uint32_t rows);
  View normed, low, up, inject, mixed, rounded, x, z, a, b, y, out;
};

constexpr uint32_t kStreams = 4;

// What stands around every block of a layer: before it, the streams' norm and the gate that mixes them into one row;
// after it, each stream's share of the output. Once more, without the shares, before the head.
class GatedResidual {
 public:
  // `prefix` as "model.language_model.layers.0.attn_hyper_connection.". Throws as DeltaNetBlock does.
  GatedResidual(const StageWeights& w, const MetalStageBuffers& buffers, const std::string& prefix, bool injects = true);
  const Shape& shape() const { return shape_; }
  // h [T][S][D] to scratch.mixed [T][D], and the shares to scratch.inject. Throws std::length_error, with nothing
  // encoded, when h or the scratch rows are too small.
  void mix(Queue& q, View h, const Scratch& scratch, uint32_t T) const;
  // Adds out [T][D] to the streams, by the shares the last mix() wrote.
  void inject(Queue& q, View out, View h, const Scratch& scratch, uint32_t T) const;

 private:
  Shape shape_;
  View norm_;
  Matrix down_, up_, inject_;
};

class DeltaNetBlock {
 public:
  // `layer` is the tensors' prefix, "model.language_model.layers.0.". Throws std::runtime_error for a tensor that is
  // missing or not of the format and shape the kernels read. The buffers must outlive the block.
  DeltaNetBlock(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& layer);
  const Shape& shape() const { return shape_; }
  State state(Queue& q) const;
  // Encodes the block on h [T][S][D], in place, and moves the state on by T tokens. Throws std::length_error, with
  // nothing encoded, when h, the state or a view of the scratch (of another shape, or fewer rows) is too small.
  void encode(Queue& q, View h, const State& state, const Scratch& scratch, uint32_t T) const;
  void check(const State& state) const;  // throws std::length_error for a state too small, as encode() does

 private:
  GatedResidual residual_;
  Shape shape_;
  View conv_w_, A_log_, dt_bias_, out_norm_;
  Matrix qkv_, z_, a_, b_, out_;
};

// h [T][S][D]: each token's row of the embedding matrix in all its streams. Writes S ids a token into `ids`, which no
// pass in flight may read. Throws std::out_of_range for a token past the matrix, std::length_error for ids, h or the
// matrix's view too small; nothing is written or encoded then.
void encode_embedding(Queue& q, const Shape& s, const Matrix& embedding, const uint32_t* tokens, uint32_t T, View ids, View h);
// Rows gathered from the n-gram table (TableWindows) to f32 [rows][K]; `scale` is the table's, in the range
// of stage_ranges.hpp. Throws with nothing encoded: std::length_error for a view too small, std::runtime_error for a
// scale outside that range.
void encode_table_rows(Queue& q, View packed, View scales, float scale, uint32_t rows, uint32_t K, View out);
// The operators, on views the caller has sized.
void encode_stream_norm(Queue& q, const Shape& s, View w, View h, View out, uint32_t T);
// y [rows][N] = scale * W x for a BF16 matrix.
void encode_bf16(Queue& q, const Matrix& m, View x, View y, uint32_t rows, float scale);
// x [rows][K] at MXFP8 precision, as the product with an MXFP8 matrix reads it.
void encode_round(Queue& q, View x, View y, uint32_t rows, uint32_t K);
// Of rounded rows. Exact for the scales and activations of stage_ranges.hpp; a weight that is not a number gives NaN.
// Throws std::runtime_error, with nothing encoded, for rows check_mxfp8_row refuses.
void encode_mxfp8(Queue& q, const Matrix& m, View rounded, View y, uint32_t rows);
void encode_silu(Queue& q, View x, uint32_t n);
void encode_stream_mean(Queue& q, const Shape& s, View gate, View normed, View out, uint32_t T);
void encode_conv(Queue& q, const Shape& s, View w, View x, View state, uint32_t T);
void encode_gates(Queue& q, const Shape& s, View A_log, View dt_bias, View a, View b, uint32_t T);
void encode_recurrence(Queue& q, const Shape& s, View x, View a, View b, View S, View y, uint32_t T);
void encode_gated_norm(Queue& q, const Shape& s, View w, View y, View z, uint32_t T);
void encode_stream_inject(Queue& q, const Shape& s, View gate, View y, View h, uint32_t T);

}  // namespace ragon::metal::flash_next
