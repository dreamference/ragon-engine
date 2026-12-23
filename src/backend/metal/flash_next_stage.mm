#include "backend/metal/flash_next_stage.hpp"

#include "backend/metal/flash_next_encode.hpp"

namespace ragon::metal::flash_next {

LayerRange::LayerRange(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& root, uint32_t first,
                       uint32_t last, uint32_t rows, uint32_t capacity, uint32_t budget)
    : first_(first), rows_(rows), capacity_(capacity) {
  if (last <= first || !rows || !capacity) throw std::runtime_error("a range of layers needs a layer, a row and a token");
  for (uint32_t i = first; i < last; ++i) {
    const std::string at = root + "layers." + std::to_string(i) + ".";
    Layer l{{}, {}, {}, {}, GatedResidual(w, buffers, at + "mlp_hyper_connection."), MoeBlock(q, w, buffers, at + "mlp.")};
    // Any part of the injection stands for all of it: with one left out the layer is refused, not run without the table.
    const char* const parts[] = {"key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d"};
    if (std::any_of(std::begin(parts), std::end(parts), [&](const char* p) { return w.has(at + "ple." + p + ".weight"); }))
      l.table.emplace(q, w, buffers, at + "ple.");
    if (w.has(at + "linear_attn.A_log")) l.delta.emplace(q, w, buffers, at);
    else l.residual.emplace(w, buffers, at + "attn_hyper_connection."), l.sparse.emplace(q, w, buffers, at + "self_attn.", budget);
    layers_.push_back(std::move(l));
  }
  // The layers share their scratch rows, so parts of one kind have one shape.
  const TableInjection* table = nullptr;
  const SparseAttention* sparse = nullptr;
  const MoeShape& m = layers_[0].experts.shape();
  shape_ = layers_[0].before_experts.shape();
  const uint32_t D = shape_.D, L = shape_.L;
  for (const Layer& l : layers_) {
    const MoeShape& e = l.experts.shape();
    bool same = l.before_experts.shape().D == D && l.before_experts.shape().L == L && e.D == D && e.M == m.M && e.E == m.E;
    if (l.table) same = same && !table && l.table->shape().D == D && l.table->shape().S == shape_.S, table = &*l.table;
    if (l.delta) {
      const Shape& s = l.delta->shape();
      same = same && s.D == D && s.L == L && (!shape_.Hv || (s.conv() == shape_.conv() && s.values() == shape_.values() && s.Hv == shape_.Hv)), shape_ = s;
    } else {
      const SparseShape& s = l.sparse->shape();
      same = same && l.residual->shape().D == D && l.residual->shape().L == L && s.D == D;
      if (sparse) same = same && s.H == sparse->shape().H && s.KV == sparse->shape().KV && s.IH == sparse->shape().IH;
      sparse = &*l.sparse;
    }
    if (!same) throw std::runtime_error(root + "layers: parts of one kind differ in shape, or two layers read the table");
  }
  scratch_ = std::make_unique<Scratch>(q, shape_, rows), moe_scratch_ = std::make_unique<MoeScratch>(q, m, rows);
  if (table) table_scratch_ = std::make_unique<TableInjection::Scratch>(q, table->shape(), rows), table_width_ = table->width();
  if (sparse) sparse_scratch_ = std::make_unique<SparseScratch>(q, sparse->shape(), rows, capacity), turn_ = std::make_unique<Rotation>(q, capacity);
}

RangeState LayerRange::state(Queue& q) const {
  RangeState s;
  s.range = this;
  for (const Layer& l : layers_)
    s.layers.push_back({l.delta ? l.delta->state(q) : State{}, l.sparse ? l.sparse->state(q, capacity_) : SparseState{}, l.table ? l.table->history(q) : View{}});
  return s;
}

void RangeState::unwire() const {
  for (const Layer& l : layers)
    for (const View& v : {l.delta.conv, l.delta.S, l.sparse.k, l.sparse.v, l.sparse.index, l.sparse.tail, l.history}) Queue::unwire(v);
}

void LayerRange::encode(Queue& q, View h, View table, RangeState& state, uint32_t T, const std::function<void(uint32_t)>& after) const {
  if (!T || T > rows_) throw std::length_error("a pass is 1 to " + std::to_string(rows_) + " tokens");
  if (T > capacity_ || state.pos > capacity_ - T) throw std::length_error("the session is full: " + std::to_string(capacity_) + " tokens");
  if (state.range != this) throw std::length_error("the state is of another range, or a pass over it failed");
  need(h, uint64_t(T) * shape_.S * shape_.D * 4, "the streams' buffer");
  if (table_width_) need(table, uint64_t(T) * table_width_ * 4, "the table rows' buffer");
  // Every layer's state before any of them moves on.
  if (state.layers.size() != layers_.size()) throw std::length_error("the state is not of this range's layers");
  for (size_t i = 0; i < layers_.size(); ++i) {
    const Layer& l = layers_[i];
    if (l.table) l.table->check(state.layers[i].history);
    if (l.delta) l.delta->check(state.layers[i].delta);
    else l.sparse->check(state.layers[i].sparse, state.pos, T);
  }
  state.range = nullptr;
  for (size_t i = 0; i < layers_.size(); ++i) {
    const Layer& l = layers_[i];
    const RangeState::Layer& s = state.layers[i];
    if (l.table) l.table->encode(q, h, table, s.history, *table_scratch_, T);
    if (l.delta) {
      l.delta->encode(q, h, s.delta, *scratch_, T);
    } else {
      l.residual->mix(q, h, *scratch_, T);
      l.sparse->encode(q, scratch_->mixed, scratch_->out, s.sparse, *turn_, *sparse_scratch_, state.pos, T);
      l.residual->inject(q, scratch_->out, h, *scratch_, T);
    }
    l.before_experts.mix(q, h, *scratch_, T);
    l.experts.encode(q, scratch_->mixed, scratch_->out, *moe_scratch_, T);
    l.before_experts.inject(q, scratch_->out, h, *scratch_, T);
    if (after) after(first_ + uint32_t(i));
    else if (T > 1) q.flush();  // a prompt's pass over 16 layers takes seconds, and macOS stops a buffer that runs too long
  }
  state.pos += T, state.range = this;
}

Head::Head(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& mixer, const std::string& head, uint32_t rows)
    : mixer_(w, buffers, mixer, false), head_(bf16(w, buffers, head, dimension(w, head, 0), mixer_.shape().D)), scratch_(q, mixer_.shape(), rows) {}

void Head::encode(Queue& q, View h, View logits, uint32_t T) const {
  need(logits, uint64_t(T) * head_.N * 4, "the logits' buffer");
  mixer_.mix(q, h, scratch_, T);
  encode_bf16(q, head_, scratch_.mixed, logits, T, 1);
}

}  // namespace ragon::metal::flash_next
